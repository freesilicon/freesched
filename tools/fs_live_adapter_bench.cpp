/*
 * fs_live_adapter_bench - Live FreePVR Vulkan & FreeTPU Adapter ABBA Benchmark
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Benchmarks matched-arm ABBA execution between:
 *   Arm A: Direct FreePVR Vulkan compute (embedded fs_vk_gemm_f32_spv)
 *   Arm B: FreeSched adapter (fs_plan_create + fs_execute_plan + fs_plan_destroy)
 * over DMA-BUF buffers allocated once outside the timed loop.
 *
 * Also verifies:
 *   - Strict fail-closed hardware probing (zero silent CPU fallback)
 *   - Explicit graceful Vulkan-only degradation for Q8_0 / I8 / F32 when TPU is
 *     unavailable (e.g. unrooted Android EACCES on /dev/edgetpu-soc)
 *   - 3-stage GPU -> TPU -> GPU co-execution routing & parity (--mode coexec)
 *   - Real GPU timestamp observability and parity against FP64 CPU reference
 */
#include "freesched.h"
#include "fs_iova_pool.h"
#include "fs_vk_volcanic_spirv_embed.h"
#include "volcanic_token_loop_util.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#if __has_include(<vulkan/vulkan.h>)
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan.h>
#define FS_LIVE_HAVE_VK_HEADERS 1
#else
#define FS_LIVE_HAVE_VK_HEADERS 0
#endif
#else
#define FS_LIVE_HAVE_VK_HEADERS 0
#endif

namespace {

struct BenchOptions {
  std::string     mode;
  std::string     vk_loader;
  std::string     vk_driver;
  std::string     freetpu_lib;
  std::string     odpm_root;
  fs_hw_profile_t profile;
  uint32_t        requests;
  uint32_t        warmup;
  uint32_t        decode_ops;
  int             decode_ops_set;
  uint32_t        m;
  uint32_t        k;
  uint32_t        n;
  uint32_t        decode_k;
  uint32_t        decode_n;
  int             require_dmabuf;
  int             allow_vulkan_only_degrade;
  int             allow_vulkan_only_degrade_set;
  int             mock;
  int             smoke;
  int             negative_control;
  int             json;
  double          max_overhead_pct;
  double          odpm_unit_j;
};

struct DistStats {
  double min_us;
  double p50_us;
  double mean_us;
  double p95_us;
  double max_us;
  double iqr_us;
};

struct GemmPushConsts {
  uint32_t m;
  uint32_t k;
  uint32_t n;
  uint32_t act;
  uint32_t reserved;
};

uint64_t now_ns() {
  const auto t = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}

float fp16_bits_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        e -= 1;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

uint16_t f32_to_fp16_bits(float x) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  if (exp > 15) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exp >= -14) {
    uint32_t m = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    int32_t  e = exp + 15;
    if (m & 0x00800000u) {
      m = 0u;
      e += 1;
    }
    if (e >= 31) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (m >> 13));
  }
  if (exp >= -24) {
    const uint32_t m     = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    const uint32_t half  = 1u << (shift - 1u);
    const uint32_t rem   = m & ((1u << shift) - 1u);
    uint32_t       q     = m >> shift;
    if (rem > half || (rem == half && (q & 1u))) {
      q += 1u;
    }
    return static_cast<uint16_t>(sign | q);
  }
  return static_cast<uint16_t>(sign);
}

void compute_ref_gemm_f32(uint32_t m, uint32_t k, uint32_t n,
                          const float* a, const float* b, float* out) {
  for (uint32_t i = 0u; i < m; ++i) {
    const float* row_a = a + static_cast<size_t>(i) * k;
    for (uint32_t j = 0u; j < n; ++j) {
      const float* row_b = b + static_cast<size_t>(j) * k;
      double acc = 0.0;
      for (uint32_t p = 0u; p < k; ++p) {
        acc += static_cast<double>(row_a[p]) * static_cast<double>(row_b[p]);
      }
      out[static_cast<size_t>(i) * n + j] = static_cast<float>(acc);
    }
  }
}

void compute_ref_gemm_i8(uint32_t m, uint32_t k, uint32_t n,
                         const float* a, const int8_t* b, float* out) {
  for (uint32_t i = 0u; i < m; ++i) {
    const float* row_a = a + static_cast<size_t>(i) * k;
    for (uint32_t j = 0u; j < n; ++j) {
      const int8_t* row_b = b + static_cast<size_t>(j) * k;
      double acc = 0.0;
      for (uint32_t p = 0u; p < k; ++p) {
        acc += static_cast<double>(row_a[p]) * static_cast<double>(row_b[p]);
      }
      out[static_cast<size_t>(i) * n + j] = static_cast<float>(acc);
    }
  }
}

void compute_ref_gemm_q8_0(uint32_t m, uint32_t k, uint32_t n,
                           const float* a, const fs_block_q8_0_t* b, float* out) {
  const uint32_t blocks_per_row = k / FS_QK8_0;
  for (uint32_t i = 0u; i < m; ++i) {
    const float* row_a = a + static_cast<size_t>(i) * k;
    for (uint32_t j = 0u; j < n; ++j) {
      const fs_block_q8_0_t* row_b = b + static_cast<size_t>(j) * blocks_per_row;
      double acc = 0.0;
      for (uint32_t blk = 0u; blk < blocks_per_row; ++blk) {
        const float d = fp16_bits_to_f32(row_b[blk].d);
        const uint32_t base = blk * FS_QK8_0;
        for (uint32_t e = 0u; e < FS_QK8_0; ++e) {
          acc += static_cast<double>(row_a[base + e]) *
                 (static_cast<double>(d) * static_cast<double>(row_b[blk].qs[e]));
        }
      }
      out[static_cast<size_t>(i) * n + j] = static_cast<float>(acc);
    }
  }
}

int verify_parity(const float* actual, const float* ref, size_t count,
                  float max_err_tol, double min_cos,
                  float* out_max_abs, double* out_cos_sim) {
  double max_abs = 0.0;
  double dot = 0.0;
  double na = 0.0;
  double nr = 0.0;
  int finite_ok = 1;
  for (size_t i = 0u; i < count; ++i) {
    const double av = static_cast<double>(actual[i]);
    const double rv = static_cast<double>(ref[i]);
    if (!std::isfinite(av) || !std::isfinite(rv)) {
      finite_ok = 0;
    }
    const double diff = std::fabs(av - rv);
    if (diff > max_abs) {
      max_abs = diff;
    }
    dot += av * rv;
    na += av * av;
    nr += rv * rv;
  }
  const double denom = std::sqrt(na) * std::sqrt(nr);
  const double cos_sim = (denom > 1e-12) ? (dot / denom) : (max_abs < 1e-6 ? 1.0 : 0.0);
  if (out_max_abs) *out_max_abs = static_cast<float>(max_abs);
  if (out_cos_sim) *out_cos_sim = cos_sim;
  return finite_ok && (max_abs <= static_cast<double>(max_err_tol)) && (cos_sim >= min_cos);
}

DistStats summarize_us(std::vector<double> samples) {
  DistStats s{};
  if (samples.empty()) return s;
  std::sort(samples.begin(), samples.end());
  const size_t n = samples.size();
  auto pct = [&](double q) -> double {
    if (n == 1u) return samples[0];
    const double idx = q * static_cast<double>(n - 1u);
    const size_t lo  = static_cast<size_t>(idx);
    const size_t hi  = std::min(n - 1u, lo + 1u);
    const double frac = idx - static_cast<double>(lo);
    return samples[lo] * (1.0 - frac) + samples[hi] * frac;
  };
  double sum = 0.0;
  for (double v : samples) sum += v;
  s.min_us  = samples.front();
  s.max_us  = samples.back();
  s.mean_us = sum / static_cast<double>(n);
  s.p50_us  = pct(0.50);
  s.p95_us  = pct(0.95);
  s.iqr_us  = pct(0.75) - pct(0.25);
  return s;
}

double read_max_thermal_c() {
#if defined(__linux__)
  DIR* dir = opendir("/sys/class/thermal");
  if (!dir) return -1.0;
  double max_c = -1.0;
  struct dirent* ent = nullptr;
  while ((ent = readdir(dir)) != nullptr) {
    if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
    char path[512];
    std::snprintf(path, sizeof(path), "/sys/class/thermal/%s/temp", ent->d_name);
    FILE* f = std::fopen(path, "r");
    if (!f) continue;
    long raw = 0;
    if (std::fscanf(f, "%ld", &raw) == 1 && raw >= 1000 && raw < 200000) {
      const double deg_c = static_cast<double>(raw) / 1000.0;
      if (deg_c > max_c) max_c = deg_c;
    }
    std::fclose(f);
  }
  closedir(dir);
  return max_c;
#else
  return -1.0;
#endif
}

double read_named_thermal_c(const char* target_type) {
#if defined(__linux__)
  if (!target_type || !target_type[0]) return -1.0;
  DIR* dir = opendir("/sys/class/thermal");
  if (!dir) return -1.0;
  double found_c = -1.0;
  struct dirent* ent = nullptr;
  while ((ent = readdir(dir)) != nullptr) {
    if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
    char tpath[512];
    std::snprintf(tpath, sizeof(tpath), "/sys/class/thermal/%s/type", ent->d_name);
    FILE* tf = std::fopen(tpath, "r");
    if (!tf) continue;
    char tbuf[128]{};
    if (!std::fgets(tbuf, sizeof(tbuf), tf)) {
      std::fclose(tf);
      continue;
    }
    std::fclose(tf);
    size_t len = std::strlen(tbuf);
    while (len > 0u && (tbuf[len - 1u] == '\n' || tbuf[len - 1u] == '\r')) {
      tbuf[--len] = '\0';
    }
    if (std::strcmp(tbuf, target_type) != 0) continue;

    char path[512];
    std::snprintf(path, sizeof(path), "/sys/class/thermal/%s/temp", ent->d_name);
    FILE* f = std::fopen(path, "r");
    if (!f) continue;
    long raw = 0;
    if (std::fscanf(f, "%ld", &raw) == 1 && raw >= 1000 && raw < 200000) {
      found_c = static_cast<double>(raw) / 1000.0;
    }
    std::fclose(f);
    break;
  }
  closedir(dir);
  return found_c;
#else
  (void)target_type;
  return -1.0;
#endif
}

struct CoexecEnergy {
  bool   available;
  double gpu_j;
  double tpu_j;
  double vsys_j;
  int    rails;
};

CoexecEnergy compute_coexec_energy(const fs_tokloop::OdpmSnapshot& before,
                                   const fs_tokloop::OdpmSnapshot& after,
                                   double unit_j) {
  CoexecEnergy ce{};
  const fs_tokloop::OdpmDelta dl = fs_tokloop::odpm_delta(before, after, unit_j);
  ce.available = dl.available;
  ce.rails     = dl.rails;
  ce.gpu_j     = dl.gpu_j;
  ce.tpu_j     = dl.tpu_j;
  double vsys_all = std::numeric_limits<double>::quiet_NaN();
  for (const auto& ar : after) {
    const fs_tokloop::OdpmReading* br = nullptr;
    for (const auto& b : before) {
      if (b.device == ar.device) {
        br = &b;
        break;
      }
    }
    if (!br || !ar.has_timestamp || !br->has_timestamp || ar.timestamp_ms <= br->timestamp_ms) {
      continue;
    }
    for (const auto& rail : ar.rails) {
      if (rail.name != "VSYS_ALL") continue;
      for (const auto& brail : br->rails) {
        if (brail.name == "VSYS_ALL") {
          vsys_all = static_cast<double>(rail.energy - brail.energy) * unit_j;
          break;
        }
      }
    }
  }
  ce.vsys_j = std::isfinite(vsys_all) ? vsys_all : dl.total_j;
  return ce;
}

void fill_f32_pattern(float* dst, size_t count, float scale, float phase) {
  for (size_t i = 0u; i < count; ++i) {
    dst[i] = scale * std::sin(static_cast<float>((i % 97u) + 1u) * 0.13f + phase);
  }
}

void fill_i8_pattern(int8_t* dst, size_t count) {
  for (size_t i = 0u; i < count; ++i) {
    const int v = static_cast<int>((i * 37u + 11u) % 29u) - 14;
    dst[i] = static_cast<int8_t>(v);
  }
}

void fill_q8_0_pattern(fs_block_q8_0_t* dst, size_t blocks) {
  for (size_t b = 0u; b < blocks; ++b) {
    const float sc = 0.02f + 0.005f * static_cast<float>((b % 7u) + 1u);
    dst[b].d = f32_to_fp16_bits(sc);
    for (uint32_t j = 0u; j < FS_QK8_0; ++j) {
      const int q = static_cast<int>((b * 19u + j * 7u) % 25u) - 12;
      dst[b].qs[j] = static_cast<int8_t>(q);
    }
  }
}

std::string json_escape(const char* s) {
  if (!s) return "";
  std::string out;
  for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
    if (*p == '"' || *p == '\\') {
      out.push_back('\\');
      out.push_back(static_cast<char>(*p));
    } else if (*p >= 0x20u) {
      out.push_back(static_cast<char>(*p));
    }
  }
  return out;
}

#if FS_LIVE_HAVE_VK_HEADERS

class DirectVkRunner {
 public:
  DirectVkRunner() = default;
  ~DirectVkRunner() { shutdown(); }
  DirectVkRunner(const DirectVkRunner&) = delete;
  DirectVkRunner& operator=(const DirectVkRunner&) = delete;

  int init(const std::string& loader_path,
           const std::string& preferred_driver,
           int require_dmabuf,
           std::string* out_err) {
    shutdown();
    const char* candidates[3] = {
        !loader_path.empty() ? loader_path.c_str() : nullptr,
        "libvulkan.so.1",
        "libvulkan.so",
    };
    for (int i = 0; i < 3; ++i) {
      if (!candidates[i]) continue;
      dl_ = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
      if (dl_) break;
    }
    if (!dl_) {
      const char* env_loader = std::getenv("FREESCHED_VULKAN_LOADER");
      if (env_loader && env_loader[0] != '\0') {
        dl_ = dlopen(env_loader, RTLD_NOW | RTLD_LOCAL);
      }
    }
    if (!dl_) {
      if (out_err) *out_err = "dlopen failed for direct Vulkan loader/ICD";
      return 0;
    }

    auto vk_gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(dl_, "vkGetInstanceProcAddr"));
    if (!vk_gipa) {
      using NegotiateFn = VkResult(VKAPI_PTR*)(uint32_t*);
      auto negotiate = reinterpret_cast<NegotiateFn>(
          dlsym(dl_, "vk_icdNegotiateLoaderICDInterfaceVersion"));
      if (negotiate) {
        uint32_t ver = 5u;
        (void)negotiate(&ver);
      }
      vk_gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
          dlsym(dl_, "vk_icdGetInstanceProcAddr"));
    }
    if (!vk_gipa) {
      if (out_err) *out_err = "no vkGetInstanceProcAddr or vk_icdGetInstanceProcAddr";
      shutdown();
      return 0;
    }
    gipa_ = vk_gipa;

    auto fn_create_inst = reinterpret_cast<PFN_vkCreateInstance>(
        gipa_(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!fn_create_inst) {
      if (out_err) *out_err = "vkCreateInstance missing";
      shutdown();
      return 0;
    }

    VkApplicationInfo app{};
    app.sType      = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "fs_live_adapter_bench";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    if (fn_create_inst(&ici, nullptr, &instance_) != VK_SUCCESS || instance_ == VK_NULL_HANDLE) {
      app.apiVersion = VK_API_VERSION_1_0;
      if (fn_create_inst(&ici, nullptr, &instance_) != VK_SUCCESS || instance_ == VK_NULL_HANDLE) {
        if (out_err) *out_err = "vkCreateInstance failed";
        shutdown();
        return 0;
      }
    }

    auto fn_enum_pd = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        gipa_(instance_, "vkEnumeratePhysicalDevices"));
    auto fn_pd_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        gipa_(instance_, "vkGetPhysicalDeviceProperties"));
    auto fn_pd_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        gipa_(instance_, "vkGetPhysicalDeviceMemoryProperties"));
    auto fn_pd_qf = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        gipa_(instance_, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto fn_pd_exts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        gipa_(instance_, "vkEnumerateDeviceExtensionProperties"));
    auto fn_create_dev = reinterpret_cast<PFN_vkCreateDevice>(
        gipa_(instance_, "vkCreateDevice"));
    auto fn_get_dev_proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        gipa_(instance_, "vkGetDeviceProcAddr"));

    if (!fn_enum_pd || !fn_pd_props || !fn_pd_mem || !fn_pd_qf ||
        !fn_pd_exts || !fn_create_dev || !fn_get_dev_proc) {
      if (out_err) *out_err = "missing Vulkan instance functions";
      shutdown();
      return 0;
    }

    uint32_t pd_count = 0u;
    if (fn_enum_pd(instance_, &pd_count, nullptr) != VK_SUCCESS || pd_count == 0u) {
      if (out_err) *out_err = "no Vulkan physical devices";
      shutdown();
      return 0;
    }
    std::vector<VkPhysicalDevice> pds(pd_count);
    if (fn_enum_pd(instance_, &pd_count, pds.data()) != VK_SUCCESS) {
      if (out_err) *out_err = "vkEnumeratePhysicalDevices failed";
      shutdown();
      return 0;
    }

    int best_score = -100000;
    uint32_t best_qf = UINT32_MAX;
    int best_ext_fd = 0;
    int best_ext_dmabuf = 0;
    for (VkPhysicalDevice pd : pds) {
      VkPhysicalDeviceProperties props{};
      fn_pd_props(pd, &props);

      uint32_t qf_count = 0u;
      fn_pd_qf(pd, &qf_count, nullptr);
      std::vector<VkQueueFamilyProperties> qfs(qf_count);
      if (qf_count > 0u) fn_pd_qf(pd, &qf_count, qfs.data());
      uint32_t comp_qf = UINT32_MAX;
      for (uint32_t q = 0u; q < qf_count; ++q) {
        if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
          comp_qf = q;
          break;
        }
      }
      if (comp_qf == UINT32_MAX) continue;

      uint32_t ext_count = 0u;
      fn_pd_exts(pd, nullptr, &ext_count, nullptr);
      std::vector<VkExtensionProperties> exts(ext_count);
      if (ext_count > 0u) fn_pd_exts(pd, nullptr, &ext_count, exts.data());
      int has_fd = 0;
      int has_dmabuf = 0;
      for (const auto& ep : exts) {
        if (std::strcmp(ep.extensionName, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) == 0) {
          has_fd = 1;
        } else if (std::strcmp(ep.extensionName,
                               VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME) == 0) {
          has_dmabuf = 1;
        }
      }
      if (require_dmabuf && (!has_fd || !has_dmabuf)) continue;

      int score = 0;
      if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 100;
      else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 90;
      else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_OTHER) score += 50;
      else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score -= 50;
      if (!preferred_driver.empty() &&
          std::strstr(props.deviceName, preferred_driver.c_str()) != nullptr) {
        score += 200;
      }
      if (has_dmabuf) score += 20;
      if (score > best_score) {
        best_score      = score;
        phys_dev_       = pd;
        best_qf         = comp_qf;
        best_ext_fd     = has_fd;
        best_ext_dmabuf = has_dmabuf;
        std::snprintf(driver_name_, sizeof(driver_name_), "%.255s", props.deviceName);
      }
    }

    if (phys_dev_ == VK_NULL_HANDLE || best_qf == UINT32_MAX) {
      if (out_err) *out_err = "no suitable compute Vulkan physical device";
      shutdown();
      return 0;
    }

    queue_family_ = best_qf;
    has_ext_fd_   = best_ext_fd;
    has_dmabuf_   = best_ext_dmabuf;
    fn_pd_mem(phys_dev_, &mem_props_);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount       = 1u;
    qci.pQueuePriorities = &prio;

    std::vector<const char*> dev_exts;
    if (has_ext_fd_) dev_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    if (has_dmabuf_) dev_exts.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);

    VkDeviceCreateInfo dci{};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount    = 1u;
    dci.pQueueCreateInfos       = &qci;
    dci.enabledExtensionCount   = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

    if (fn_create_dev(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS ||
        device_ == VK_NULL_HANDLE) {
      if (out_err) *out_err = "vkCreateDevice failed";
      shutdown();
      return 0;
    }

#define LOAD_DEV_FN(field, sym)                                                 \
  field = reinterpret_cast<decltype(field)>(fn_get_dev_proc(device_, sym));     \
  if (!(field)) {                                                               \
    if (out_err) *out_err = std::string("missing device proc ") + sym;          \
    shutdown();                                                                 \
    return 0;                                                                   \
  }
    LOAD_DEV_FN(fn_destroy_dev_, "vkDestroyDevice");
    LOAD_DEV_FN(fn_get_queue_, "vkGetDeviceQueue");
    LOAD_DEV_FN(fn_create_buf_, "vkCreateBuffer");
    LOAD_DEV_FN(fn_destroy_buf_, "vkDestroyBuffer");
    LOAD_DEV_FN(fn_get_buf_reqs_, "vkGetBufferMemoryRequirements");
    LOAD_DEV_FN(fn_alloc_mem_, "vkAllocateMemory");
    LOAD_DEV_FN(fn_free_mem_, "vkFreeMemory");
    LOAD_DEV_FN(fn_bind_buf_mem_, "vkBindBufferMemory");
    LOAD_DEV_FN(fn_map_mem_, "vkMapMemory");
    LOAD_DEV_FN(fn_unmap_mem_, "vkUnmapMemory");
    LOAD_DEV_FN(fn_create_shader_, "vkCreateShaderModule");
    LOAD_DEV_FN(fn_destroy_shader_, "vkDestroyShaderModule");
    LOAD_DEV_FN(fn_create_dsl_, "vkCreateDescriptorSetLayout");
    LOAD_DEV_FN(fn_destroy_dsl_, "vkDestroyDescriptorSetLayout");
    LOAD_DEV_FN(fn_create_pl_, "vkCreatePipelineLayout");
    LOAD_DEV_FN(fn_destroy_pl_, "vkDestroyPipelineLayout");
    LOAD_DEV_FN(fn_create_pipe_, "vkCreateComputePipelines");
    LOAD_DEV_FN(fn_destroy_pipe_, "vkDestroyPipeline");
    LOAD_DEV_FN(fn_create_dp_, "vkCreateDescriptorPool");
    LOAD_DEV_FN(fn_destroy_dp_, "vkDestroyDescriptorPool");
    LOAD_DEV_FN(fn_alloc_ds_, "vkAllocateDescriptorSets");
    LOAD_DEV_FN(fn_update_ds_, "vkUpdateDescriptorSets");
    LOAD_DEV_FN(fn_create_cp_, "vkCreateCommandPool");
    LOAD_DEV_FN(fn_destroy_cp_, "vkDestroyCommandPool");
    LOAD_DEV_FN(fn_alloc_cb_, "vkAllocateCommandBuffers");
    LOAD_DEV_FN(fn_begin_cb_, "vkBeginCommandBuffer");
    LOAD_DEV_FN(fn_end_cb_, "vkEndCommandBuffer");
    LOAD_DEV_FN(fn_cmd_bind_pipe_, "vkCmdBindPipeline");
    LOAD_DEV_FN(fn_cmd_bind_ds_, "vkCmdBindDescriptorSets");
    LOAD_DEV_FN(fn_cmd_push_const_, "vkCmdPushConstants");
    LOAD_DEV_FN(fn_cmd_dispatch_, "vkCmdDispatch");
    LOAD_DEV_FN(fn_create_fence_, "vkCreateFence");
    LOAD_DEV_FN(fn_destroy_fence_, "vkDestroyFence");
    LOAD_DEV_FN(fn_reset_fences_, "vkResetFences");
    LOAD_DEV_FN(fn_wait_fences_, "vkWaitForFences");
    LOAD_DEV_FN(fn_queue_submit_, "vkQueueSubmit");
#undef LOAD_DEV_FN

    fn_get_mem_fd_props_ = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
        fn_get_dev_proc(device_, "vkGetMemoryFdPropertiesKHR"));

    fn_get_queue_(device_, queue_family_, 0u, &queue_);
    if (queue_ == VK_NULL_HANDLE) {
      if (out_err) *out_err = "vkGetDeviceQueue returned null";
      shutdown();
      return 0;
    }

    if (!create_pipeline(out_err)) {
      shutdown();
      return 0;
    }
    return 1;
  }

  int prepare_gemm_f32(const fs_dmabuf_t* buf_a,
                       const fs_dmabuf_t* buf_b,
                       const fs_dmabuf_t* buf_c,
                       uint32_t m,
                       uint32_t k,
                       uint32_t n,
                       int require_dmabuf,
                       std::string* out_err) {
    destroy_buffers();
    if (!import_or_alloc_buf(buf_a, 0, require_dmabuf, out_err) ||
        !import_or_alloc_buf(buf_b, 1, require_dmabuf, out_err) ||
        !import_or_alloc_buf(buf_c, 2, require_dmabuf, out_err)) {
      return 0;
    }

    VkDescriptorBufferInfo dbis[3]{};
    VkWriteDescriptorSet   writes[3]{};
    const fs_dmabuf_t* src_bufs[3] = {buf_a, buf_b, buf_c};
    for (int i = 0; i < 3; ++i) {
      dbis[i].buffer = bufs_[i].buf;
      dbis[i].offset = bufs_[i].bind_offset;
      dbis[i].range  = src_bufs[i]->size;

      writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet          = desc_set_;
      writes[i].dstBinding      = static_cast<uint32_t>(i);
      writes[i].descriptorCount = 1u;
      writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo     = &dbis[i];
    }
    fn_update_ds_(device_, 3u, writes, 0u, nullptr);

    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (fn_begin_cb_(cmd_buf_, &cbbi) != VK_SUCCESS) {
      if (out_err) *out_err = "vkBeginCommandBuffer failed";
      return 0;
    }
    fn_cmd_bind_pipe_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    fn_cmd_bind_ds_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_,
                    0u, 1u, &desc_set_, 0u, nullptr);
    GemmPushConsts pc{m, k, n, static_cast<uint32_t>(FS_ACT_NONE), 0u};
    fn_cmd_push_const_(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                       0u, static_cast<uint32_t>(sizeof(pc)), &pc);
    const uint32_t gx = (n + 15u) / 16u;
    const uint32_t gy = (m + 3u) / 4u;
    fn_cmd_dispatch_(cmd_buf_, gx, gy, 1u);
    if (fn_end_cb_(cmd_buf_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkEndCommandBuffer failed";
      return 0;
    }
    return 1;
  }

  int dispatch(std::string* out_err) {
    if (fn_reset_fences_(device_, 1u, &fence_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkResetFences failed";
      return 0;
    }
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &cmd_buf_;
    if (fn_queue_submit_(queue_, 1u, &si, fence_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkQueueSubmit failed";
      return 0;
    }
    if (fn_wait_fences_(device_, 1u, &fence_, VK_TRUE, 5000000000ULL) != VK_SUCCESS) {
      if (out_err) *out_err = "vkWaitForFences failed";
      return 0;
    }
    return 1;
  }

  int copy_staging_to_host(int idx, void* dst, size_t bytes) {
    if (!bufs_[idx].is_staging || bufs_[idx].mem == VK_NULL_HANDLE) return 0;
    void* ptr = nullptr;
    if (fn_map_mem_(device_, bufs_[idx].mem, 0u, bytes, 0u, &ptr) != VK_SUCCESS || !ptr) {
      return 0;
    }
    std::memcpy(dst, ptr, bytes);
    fn_unmap_mem_(device_, bufs_[idx].mem);
    return 1;
  }

  void shutdown() {
    destroy_buffers();
    if (device_ != VK_NULL_HANDLE) {
      if (fence_ != VK_NULL_HANDLE && fn_destroy_fence_) fn_destroy_fence_(device_, fence_, nullptr);
      if (cmd_pool_ != VK_NULL_HANDLE && fn_destroy_cp_) fn_destroy_cp_(device_, cmd_pool_, nullptr);
      if (desc_pool_ != VK_NULL_HANDLE && fn_destroy_dp_) fn_destroy_dp_(device_, desc_pool_, nullptr);
      if (pipeline_ != VK_NULL_HANDLE && fn_destroy_pipe_) fn_destroy_pipe_(device_, pipeline_, nullptr);
      if (pipe_layout_ != VK_NULL_HANDLE && fn_destroy_pl_) fn_destroy_pl_(device_, pipe_layout_, nullptr);
      if (desc_layout_ != VK_NULL_HANDLE && fn_destroy_dsl_) fn_destroy_dsl_(device_, desc_layout_, nullptr);
      if (fn_destroy_dev_) fn_destroy_dev_(device_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE && gipa_) {
      auto fn_di = reinterpret_cast<PFN_vkDestroyInstance>(gipa_(instance_, "vkDestroyInstance"));
      if (fn_di) fn_di(instance_, nullptr);
    }
    if (dl_) {
      dlclose(dl_);
    }
    dl_          = nullptr;
    gipa_        = nullptr;
    instance_    = VK_NULL_HANDLE;
    phys_dev_    = VK_NULL_HANDLE;
    device_      = VK_NULL_HANDLE;
    queue_       = VK_NULL_HANDLE;
    desc_layout_ = VK_NULL_HANDLE;
    pipe_layout_ = VK_NULL_HANDLE;
    pipeline_    = VK_NULL_HANDLE;
    desc_pool_   = VK_NULL_HANDLE;
    desc_set_    = VK_NULL_HANDLE;
    cmd_pool_    = VK_NULL_HANDLE;
    cmd_buf_     = VK_NULL_HANDLE;
    fence_       = VK_NULL_HANDLE;
  }

 private:
  struct ImportedBuf {
    VkBuffer       buf         = VK_NULL_HANDLE;
    VkDeviceMemory mem         = VK_NULL_HANDLE;
    VkDeviceSize   bind_offset = 0u;
    int            is_staging  = 0;
  };

  uint32_t find_mem_type(uint32_t mask, VkMemoryPropertyFlags required) const {
    for (uint32_t i = 0u; i < mem_props_.memoryTypeCount; ++i) {
      if ((mask & (1u << i)) != 0u &&
          (mem_props_.memoryTypes[i].propertyFlags & required) == required) {
        return i;
      }
    }
    return UINT32_MAX;
  }

  int create_pipeline(std::string* out_err) {
    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0u; i < 3u; ++i) {
      bindings[i].binding         = i;
      bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1u;
      bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 3u;
    dslci.pBindings    = bindings;
    if (fn_create_dsl_(device_, &dslci, nullptr, &desc_layout_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkCreateDescriptorSetLayout failed";
      return 0;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset     = 0u;
    pcr.size       = static_cast<uint32_t>(sizeof(GemmPushConsts));

    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1u;
    plci.pSetLayouts            = &desc_layout_;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges    = &pcr;
    if (fn_create_pl_(device_, &plci, nullptr, &pipe_layout_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkCreatePipelineLayout failed";
      return 0;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = fs_vk_gemm_f32_spv_words * sizeof(uint32_t);
    smci.pCode    = fs_vk_gemm_f32_spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (fn_create_shader_(device_, &smci, nullptr, &sm) != VK_SUCCESS || sm == VK_NULL_HANDLE) {
      if (out_err) *out_err = "vkCreateShaderModule failed";
      return 0;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType              = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType        = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage        = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module       = sm;
    cpci.stage.pName        = "main";
    cpci.layout             = pipe_layout_;
    const VkResult pr = fn_create_pipe_(device_, VK_NULL_HANDLE, 1u, &cpci, nullptr, &pipeline_);
    fn_destroy_shader_(device_, sm, nullptr);
    if (pr != VK_SUCCESS || pipeline_ == VK_NULL_HANDLE) {
      if (out_err) *out_err = "vkCreateComputePipelines failed";
      return 0;
    }

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3u};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets       = 1u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes    = &dps;
    if (fn_create_dp_(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkCreateDescriptorPool failed";
      return 0;
    }
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool     = desc_pool_;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts        = &desc_layout_;
    if (fn_alloc_ds_(device_, &dsai, &desc_set_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkAllocateDescriptorSets failed";
      return 0;
    }

    VkCommandPoolCreateInfo cpi{};
    cpi.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = queue_family_;
    if (fn_create_cp_(device_, &cpi, nullptr, &cmd_pool_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkCreateCommandPool failed";
      return 0;
    }
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = cmd_pool_;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (fn_alloc_cb_(device_, &cbai, &cmd_buf_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkAllocateCommandBuffers failed";
      return 0;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (fn_create_fence_(device_, &fci, nullptr, &fence_) != VK_SUCCESS) {
      if (out_err) *out_err = "vkCreateFence failed";
      return 0;
    }
    return 1;
  }

  int import_or_alloc_buf(const fs_dmabuf_t* buf, int idx, int require_dmabuf,
                          std::string* out_err) {
    if (!buf || buf->size == 0u) {
      if (out_err) *out_err = "invalid fs_dmabuf_t for direct Vulkan import";
      return 0;
    }
    if (has_ext_fd_ && has_dmabuf_ && buf->dmabuf_fd >= 0 && fn_get_mem_fd_props_) {
      const off_t fd_len = lseek(buf->dmabuf_fd, 0, SEEK_END);
      const size_t backing_sz = (fd_len > 0 && static_cast<size_t>(fd_len) >= buf->size)
                                    ? static_cast<size_t>(fd_len)
                                    : buf->size;
      const size_t aligned4 = (buf->size + 3u) & ~size_t(3u);
      const size_t vk_sz = (backing_sz >= buf->offset + aligned4) ? aligned4 : buf->size;
      const size_t vk_off = (backing_sz >= buf->offset + vk_sz) ? buf->offset : 0u;

      VkExternalMemoryBufferCreateInfo ext_bci{};
      ext_bci.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
      ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

      VkBufferCreateInfo bci{};
      bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      bci.pNext       = &ext_bci;
      bci.size        = static_cast<VkDeviceSize>(vk_off + vk_sz);
      bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

      if (fn_create_buf_(device_, &bci, nullptr, &bufs_[idx].buf) != VK_SUCCESS) {
        if (out_err) *out_err = "direct vkCreateBuffer failed for DMA-BUF";
        return 0;
      }
      VkMemoryRequirements reqs{};
      fn_get_buf_reqs_(device_, bufs_[idx].buf, &reqs);
      VkMemoryFdPropertiesKHR fd_props{};
      fd_props.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
      if (fn_get_mem_fd_props_(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                               buf->dmabuf_fd, &fd_props) != VK_SUCCESS) {
        if (out_err) *out_err = "direct vkGetMemoryFdPropertiesKHR failed";
        return 0;
      }
      const uint32_t valid = reqs.memoryTypeBits & fd_props.memoryTypeBits;
      uint32_t mt = find_mem_type(valid, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (mt == UINT32_MAX) mt = find_mem_type(valid, 0u);
      if (mt == UINT32_MAX) {
        if (out_err) *out_err = "no compatible Vulkan memory type for DMA-BUF";
        return 0;
      }
      const int dup_fd = fcntl(buf->dmabuf_fd, F_DUPFD_CLOEXEC, 0);
      if (dup_fd < 0) {
        if (out_err) *out_err = "fcntl(F_DUPFD_CLOEXEC) failed";
        return 0;
      }
      VkImportMemoryFdInfoKHR imp{};
      imp.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
      imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
      imp.fd         = dup_fd;

      VkMemoryAllocateInfo mai{};
      mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      mai.pNext           = &imp;
      mai.allocationSize  = std::max(reqs.size, static_cast<VkDeviceSize>(vk_off + vk_sz));
      mai.memoryTypeIndex = mt;
      if (fn_alloc_mem_(device_, &mai, nullptr, &bufs_[idx].mem) != VK_SUCCESS) {
        close(dup_fd);
        if (out_err) *out_err = "direct vkAllocateMemory DMA-BUF import failed";
        return 0;
      }
      if (fn_bind_buf_mem_(device_, bufs_[idx].buf, bufs_[idx].mem, 0u) != VK_SUCCESS) {
        if (out_err) *out_err = "direct vkBindBufferMemory failed";
        return 0;
      }
      bufs_[idx].bind_offset = static_cast<VkDeviceSize>(vk_off);
      bufs_[idx].is_staging  = 0;
      return 1;
    }

    if (require_dmabuf) {
      if (out_err) *out_err = "direct Vulkan requires DMA-BUF ext but unavailable";
      return 0;
    }

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = static_cast<VkDeviceSize>(buf->size);
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (fn_create_buf_(device_, &bci, nullptr, &bufs_[idx].buf) != VK_SUCCESS) {
      if (out_err) *out_err = "direct staging vkCreateBuffer failed";
      return 0;
    }
    VkMemoryRequirements reqs{};
    fn_get_buf_reqs_(device_, bufs_[idx].buf, &reqs);
    const uint32_t mt = find_mem_type(
        reqs.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) {
      if (out_err) *out_err = "no HOST_VISIBLE|COHERENT Vulkan memory type";
      return 0;
    }
    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize  = reqs.size;
    mai.memoryTypeIndex = mt;
    if (fn_alloc_mem_(device_, &mai, nullptr, &bufs_[idx].mem) != VK_SUCCESS) {
      if (out_err) *out_err = "direct staging vkAllocateMemory failed";
      return 0;
    }
    if (fn_bind_buf_mem_(device_, bufs_[idx].buf, bufs_[idx].mem, 0u) != VK_SUCCESS) {
      if (out_err) *out_err = "direct staging vkBindBufferMemory failed";
      return 0;
    }
    if (buf->host_ptr) {
      void* mapped = nullptr;
      if (fn_map_mem_(device_, bufs_[idx].mem, 0u, buf->size, 0u, &mapped) == VK_SUCCESS && mapped) {
        std::memcpy(mapped, buf->host_ptr, buf->size);
        fn_unmap_mem_(device_, bufs_[idx].mem);
      }
    }
    bufs_[idx].bind_offset = 0u;
    bufs_[idx].is_staging  = 1;
    return 1;
  }

  void destroy_buffers() {
    if (device_ == VK_NULL_HANDLE) return;
    for (int i = 0; i < 3; ++i) {
      if (bufs_[i].buf != VK_NULL_HANDLE && fn_destroy_buf_) {
        fn_destroy_buf_(device_, bufs_[i].buf, nullptr);
      }
      if (bufs_[i].mem != VK_NULL_HANDLE && fn_free_mem_) {
        fn_free_mem_(device_, bufs_[i].mem, nullptr);
      }
      bufs_[i] = ImportedBuf{};
    }
  }

  void*                        dl_          = nullptr;
  PFN_vkGetInstanceProcAddr    gipa_        = nullptr;
  VkInstance                   instance_    = VK_NULL_HANDLE;
  VkPhysicalDevice             phys_dev_    = VK_NULL_HANDLE;
  VkDevice                     device_      = VK_NULL_HANDLE;
  VkQueue                      queue_       = VK_NULL_HANDLE;
  uint32_t                     queue_family_ = 0u;
  int                          has_ext_fd_  = 0;
  int                          has_dmabuf_  = 0;
  VkPhysicalDeviceMemoryProperties mem_props_{};
  char                         driver_name_[256]{};

  VkDescriptorSetLayout        desc_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout             pipe_layout_ = VK_NULL_HANDLE;
  VkPipeline                   pipeline_    = VK_NULL_HANDLE;
  VkDescriptorPool             desc_pool_   = VK_NULL_HANDLE;
  VkDescriptorSet              desc_set_    = VK_NULL_HANDLE;
  VkCommandPool                cmd_pool_    = VK_NULL_HANDLE;
  VkCommandBuffer              cmd_buf_     = VK_NULL_HANDLE;
  VkFence                      fence_       = VK_NULL_HANDLE;
  ImportedBuf                  bufs_[3]{};

  PFN_vkDestroyDevice                fn_destroy_dev_       = nullptr;
  PFN_vkGetDeviceQueue               fn_get_queue_         = nullptr;
  PFN_vkCreateBuffer                 fn_create_buf_        = nullptr;
  PFN_vkDestroyBuffer                fn_destroy_buf_       = nullptr;
  PFN_vkGetBufferMemoryRequirements  fn_get_buf_reqs_      = nullptr;
  PFN_vkAllocateMemory               fn_alloc_mem_         = nullptr;
  PFN_vkFreeMemory                   fn_free_mem_          = nullptr;
  PFN_vkBindBufferMemory             fn_bind_buf_mem_      = nullptr;
  PFN_vkMapMemory                    fn_map_mem_           = nullptr;
  PFN_vkUnmapMemory                  fn_unmap_mem_         = nullptr;
  PFN_vkCreateShaderModule           fn_create_shader_     = nullptr;
  PFN_vkDestroyShaderModule          fn_destroy_shader_    = nullptr;
  PFN_vkCreateDescriptorSetLayout    fn_create_dsl_        = nullptr;
  PFN_vkDestroyDescriptorSetLayout   fn_destroy_dsl_       = nullptr;
  PFN_vkCreatePipelineLayout         fn_create_pl_         = nullptr;
  PFN_vkDestroyPipelineLayout        fn_destroy_pl_        = nullptr;
  PFN_vkCreateComputePipelines       fn_create_pipe_       = nullptr;
  PFN_vkDestroyPipeline              fn_destroy_pipe_      = nullptr;
  PFN_vkCreateDescriptorPool         fn_create_dp_         = nullptr;
  PFN_vkDestroyDescriptorPool        fn_destroy_dp_        = nullptr;
  PFN_vkAllocateDescriptorSets       fn_alloc_ds_          = nullptr;
  PFN_vkUpdateDescriptorSets         fn_update_ds_         = nullptr;
  PFN_vkCreateCommandPool            fn_create_cp_         = nullptr;
  PFN_vkDestroyCommandPool           fn_destroy_cp_        = nullptr;
  PFN_vkAllocateCommandBuffers       fn_alloc_cb_          = nullptr;
  PFN_vkBeginCommandBuffer           fn_begin_cb_          = nullptr;
  PFN_vkEndCommandBuffer             fn_end_cb_            = nullptr;
  PFN_vkCmdBindPipeline              fn_cmd_bind_pipe_     = nullptr;
  PFN_vkCmdBindDescriptorSets        fn_cmd_bind_ds_       = nullptr;
  PFN_vkCmdPushConstants             fn_cmd_push_const_    = nullptr;
  PFN_vkCmdDispatch                  fn_cmd_dispatch_      = nullptr;
  PFN_vkCreateFence                  fn_create_fence_      = nullptr;
  PFN_vkDestroyFence                 fn_destroy_fence_     = nullptr;
  PFN_vkResetFences                  fn_reset_fences_      = nullptr;
  PFN_vkWaitForFences                fn_wait_fences_       = nullptr;
  PFN_vkQueueSubmit                  fn_queue_submit_      = nullptr;
  PFN_vkGetMemoryFdPropertiesKHR     fn_get_mem_fd_props_  = nullptr;
};

#endif /* FS_LIVE_HAVE_VK_HEADERS */

void print_usage(const char* argv0) {
  std::printf(
      "Usage: %s [options]\n"
      "  --mode <vulkan-only|coexec>    Execution mode (default: vulkan-only)\n"
      "  --profile <auto|laguna|malibu|host_mock> Hardware topology profile (default: auto)\n"
      "  --requests <N>                 Measured requests per arm (default: 40, >=30)\n"
      "  --warmup <W>                   Warmup requests per arm (default: 5)\n"
      "  --decode-ops <D>               Decode GEMVs paired per request in coexec (default: 8)\n"
      "  --m <M> --k <K> --n <N>        GEMM dimensions (default: 64 512 512)\n"
      "  --decode-k <K> --decode-n <N>  Coexec decode GEMV dimensions (default: 512 512)\n"
      "  --vk-loader <path>             Vulkan loader or direct ICD .so path\n"
      "  --vk-driver <substr>           Preferred Vulkan ICD substring\n"
      "  --freetpu-lib <path>           Optional libfreetpu shared library path\n"
      "  --odpm-root <dir>              IIO ODPM root (default: /sys/bus/iio/devices)\n"
      "  --odpm-unit-j <x>              Joules per ODPM energy unit (default: 1e-6)\n"
      "  --require-dmabuf <0|1>         Require VK_EXT_external_memory_dma_buf (default: 1)\n"
      "  --allow-vulkan-only-degrade    Explicitly degrade offline TPU onto FreePVR Vulkan\n"
      "  --mock                         Run offline host mock validation\n"
      "  --smoke                        Allow <30 requests for fast smoke checks\n"
      "  --negative-control             Verify strict fail-closed error paths\n"
      "  --max-overhead-pct <pct>       Max allowed median adapter overhead %% (default: 5.0)\n"
      "  --json                         Emit single-line structured JSON report\n",
      argv0);
}

int parse_args(int argc, char** argv, BenchOptions* opt) {
  opt->mode                          = "vulkan-only";
  opt->odpm_root                     = "/sys/bus/iio/devices";
  opt->profile                       = FS_PROFILE_AUTO;
  opt->requests                      = 40u;
  opt->warmup                        = 5u;
  opt->decode_ops                    = 8u;
  opt->decode_ops_set                = 0;
  opt->m                             = 64u;
  opt->k                             = 512u;
  opt->n                             = 512u;
  opt->decode_k                      = 512u;
  opt->decode_n                      = 512u;
  opt->require_dmabuf                = 1;
  opt->allow_vulkan_only_degrade     = 1;
  opt->allow_vulkan_only_degrade_set = 0;
  opt->mock                          = 0;
  opt->smoke                         = 0;
  opt->negative_control              = 0;
  opt->json                          = 0;
  opt->max_overhead_pct              = 5.0;
  opt->odpm_unit_j                   = 1e-6;

  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing argument for %s\n", flag);
        return nullptr;
      }
      return argv[++i];
    };
    if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
      print_usage(argv[0]);
      return 1;
    } else if (std::strcmp(a, "--mode") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->mode = v;
    } else if (std::strcmp(a, "--profile") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      if (std::strcmp(v, "auto") == 0) opt->profile = FS_PROFILE_AUTO;
      else if (std::strcmp(v, "laguna") == 0) opt->profile = FS_PROFILE_PIXEL10_LAGUNA;
      else if (std::strcmp(v, "malibu") == 0) opt->profile = FS_PROFILE_PIXEL11_MALIBU;
      else if (std::strcmp(v, "host_mock") == 0) opt->profile = FS_PROFILE_HOST_MOCK;
      else {
        std::fprintf(stderr, "Invalid --profile '%s'\n", v);
        return -1;
      }
    } else if (std::strcmp(a, "--requests") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->requests = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (std::strcmp(a, "--warmup") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->warmup = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (std::strcmp(a, "--decode-ops") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->decode_ops     = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
      opt->decode_ops_set = 1;
    } else if (std::strcmp(a, "--m") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->m = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (std::strcmp(a, "--k") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->k = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (std::strcmp(a, "--n") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->n = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (std::strcmp(a, "--decode-k") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->decode_k = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (std::strcmp(a, "--decode-n") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->decode_n = static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
    } else if (std::strcmp(a, "--vk-loader") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->vk_loader = v;
    } else if (std::strcmp(a, "--vk-driver") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->vk_driver = v;
    } else if (std::strcmp(a, "--freetpu-lib") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->freetpu_lib = v;
    } else if (std::strcmp(a, "--odpm-root") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->odpm_root = v;
    } else if (std::strcmp(a, "--odpm-unit-j") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->odpm_unit_j = std::strtod(v, nullptr);
    } else if (std::strcmp(a, "--require-dmabuf") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->require_dmabuf = std::atoi(v) ? 1 : 0;
    } else if (std::strcmp(a, "--allow-vulkan-only-degrade") == 0) {
      opt->allow_vulkan_only_degrade     = 1;
      opt->allow_vulkan_only_degrade_set = 1;
    } else if (std::strcmp(a, "--mock") == 0) {
      opt->mock = 1;
    } else if (std::strcmp(a, "--smoke") == 0) {
      opt->smoke = 1;
    } else if (std::strcmp(a, "--negative-control") == 0) {
      opt->negative_control = 1;
    } else if (std::strcmp(a, "--max-overhead-pct") == 0) {
      const char* v = need_val(a);
      if (!v) return -1;
      opt->max_overhead_pct = std::strtod(v, nullptr);
    } else if (std::strcmp(a, "--json") == 0) {
      opt->json = 1;
    } else {
      std::fprintf(stderr, "Unknown option: %s\n", a);
      return -1;
    }
  }

  if (opt->mode != "vulkan-only" && opt->mode != "coexec") {
    std::fprintf(stderr, "Invalid --mode '%s' (expected vulkan-only or coexec)\n",
                 opt->mode.c_str());
    return -1;
  }
  if (!opt->allow_vulkan_only_degrade_set && opt->mode == "coexec") {
    opt->allow_vulkan_only_degrade = 0;
  }
  if (!opt->decode_ops_set && opt->smoke) {
    opt->decode_ops = 2u;
  }
  if (opt->m == 0u || opt->k == 0u || opt->n == 0u || opt->requests == 0u ||
      opt->decode_ops == 0u || opt->decode_k == 0u || opt->decode_n == 0u) {
    std::fprintf(stderr, "Dimensions, --decode-ops, and --requests must be positive\n");
    return -1;
  }
  if (!opt->smoke && opt->requests < 30u) {
    std::fprintf(stderr, "--requests=%u rejected (<30 without --smoke)\n", opt->requests);
    return -1;
  }
  if ((opt->k % FS_QK8_0) != 0u || (opt->decode_k % FS_QK8_0) != 0u) {
    std::fprintf(stderr, "--k=%u and --decode-k=%u must be divisible by %u\n",
                 opt->k, opt->decode_k, FS_QK8_0);
    return -1;
  }
  if (!std::isfinite(opt->odpm_unit_j) || opt->odpm_unit_j <= 0.0) {
    std::fprintf(stderr, "--odpm-unit-j must be finite and > 0\n");
    return -1;
  }
  return 0;
}

int run_negative_controls(const BenchOptions& opt, std::string* out_err) {
  /* 1. Missing Vulkan loader with allow_mock_fallback=0 must fail closed. */
  {
    fs_config_t cfg = fs_config_default();
    cfg.mock_mode   = 0;
    cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;
    fs_context_t* nc_ctx = nullptr;
    if (fs_context_create(&cfg, &nc_ctx) != FS_OK || !nc_ctx) {
      if (out_err) *out_err = "negctrl1: fs_context_create failed";
      return 0;
    }
    fs_vulkan_dmabuf_config_t vcfg = fs_vulkan_dmabuf_config_default();
    vcfg.loader_path         = "/nonexistent/libvulkan_missing_d13.so";
    vcfg.allow_mock_fallback = 0;
    const fs_status_t rc = fs_backend_register_vulkan_dmabuf(nc_ctx, &vcfg);
    fs_context_destroy(nc_ctx);
    if (rc == FS_OK) {
      if (out_err) *out_err = "negctrl1: missing Vulkan loader succeeded unexpectedly";
      return 0;
    }
  }

  /* 2. Inaccessible EdgeTPU device with allow_mock_fallback=0 must fail closed & mark offline. */
  {
    fs_config_t cfg = fs_config_default();
    cfg.mock_mode   = 0;
    cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;
    fs_context_t* nc_ctx = nullptr;
    if (fs_context_create(&cfg, &nc_ctx) != FS_OK || !nc_ctx) {
      if (out_err) *out_err = "negctrl2: fs_context_create failed";
      return 0;
    }
    fs_freetpu_config_t fcfg = fs_freetpu_config_default();
    fcfg.device_path         = "/nonexistent/edgetpu-soc-d13";
    fcfg.allow_mock_fallback = 0;
    const fs_status_t rc = fs_backend_register_freetpu(nc_ctx, &fcfg);
    const fs_topology_t* topo = fs_context_topology(nc_ctx);
    const int avail = topo ? fs_topology_has_device(topo, FS_DEV_TPU) : -1;
    fs_context_destroy(nc_ctx);
    if (rc == FS_OK || avail != 0) {
      if (out_err) *out_err = "negctrl2: inaccessible FreeTPU did not fail closed offline";
      return 0;
    }
  }

  /* 3. Forcing an offline device must return FS_ERR_NO_BACKEND. */
  {
    fs_config_t cfg = fs_config_default();
    cfg.mock_mode   = 1;
    cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;
    fs_context_t* nc_ctx = nullptr;
    if (fs_context_create(&cfg, &nc_ctx) != FS_OK || !nc_ctx) {
      if (out_err) *out_err = "negctrl3: fs_context_create failed";
      return 0;
    }
    (void)fs_context_set_device_enabled(nc_ctx, FS_DEV_TPU, 0);
    fs_op_desc_t bad_op{};
    bad_op.type          = FS_OP_DECODE_GEMV;
    bad_op.phase         = FS_PHASE_DECODE;
    bad_op.m_dim         = 1u;
    bad_op.k_dim         = 32u;
    bad_op.n_dim         = 16u;
    bad_op.act_dtype     = FS_DTYPE_F32;
    bad_op.weight_dtype  = FS_DTYPE_Q8_0;
    bad_op.route_flags   = FS_ROUTE_FORCE_DEVICE;
    bad_op.preferred_dev = FS_DEV_TPU;
    fs_plan_t* plan      = nullptr;
    const fs_status_t rc = fs_plan_create(nc_ctx, &bad_op, 1u, &plan);
    fs_plan_destroy(plan);
    fs_context_destroy(nc_ctx);
    if (rc != FS_ERR_NO_BACKEND) {
      if (out_err) *out_err = "negctrl3: forcing offline TPU did not return FS_ERR_NO_BACKEND";
      return 0;
    }
  }

  /* 4. Live FreePVR DMA-BUF require_dmabuf=1 guard when live environment checks run. */
  (void)opt;
  return 1;
}

} /* namespace */

int main(int argc, char** argv) {
  BenchOptions opt{};
  const int parse_rc = parse_args(argc, argv, &opt);
  if (parse_rc > 0) return 0;
  if (parse_rc < 0) return 2;

  const double temp_pre_c = read_max_thermal_c();

  if (opt.mock) {
    setenv("FREESCHED_MOCK", "1", 1);
  }

  std::string err;
  int neg_ctrl_pass = 1;
  if (opt.negative_control) {
    neg_ctrl_pass = run_negative_controls(opt, &err);
    if (!neg_ctrl_pass) {
      std::fprintf(stderr, "FAIL negative control: %s\n", err.c_str());
      return 1;
    }
  }

  /* Check strict FreeTPU probe independently to verify zero silent fallback. */
  fs_status_t strict_tpu_probe_rc = FS_OK;
  int tpu_hw_accessible = opt.mock ? 1 : 0;
  if (!opt.mock) {
    fs_config_t pcfg = fs_config_default();
    pcfg.mock_mode   = 0;
    pcfg.profile     = opt.profile;
    fs_context_t* probe_ctx = nullptr;
    if (fs_context_create(&pcfg, &probe_ctx) == FS_OK && probe_ctx) {
      fs_freetpu_config_t ft_probe = fs_freetpu_config_default();
      ft_probe.library_path        = opt.freetpu_lib.empty() ? nullptr : opt.freetpu_lib.c_str();
      ft_probe.allow_mock_fallback = 0;
      strict_tpu_probe_rc = fs_backend_register_freetpu(probe_ctx, &ft_probe);
      tpu_hw_accessible   = (strict_tpu_probe_rc == FS_OK) ? 1 : 0;
      const fs_topology_t* ptopo = fs_context_topology(probe_ctx);
      if (!tpu_hw_accessible && (!ptopo || fs_topology_has_device(ptopo, FS_DEV_TPU) != 0)) {
        std::fprintf(stderr, "FAIL: offline FreeTPU remained online in topology\n");
        fs_context_destroy(probe_ctx);
        return 1;
      }
      fs_context_destroy(probe_ctx);
    }
  }

  if (opt.mode == "coexec" && !opt.mock && !tpu_hw_accessible && !opt.allow_vulkan_only_degrade) {
    std::fprintf(stderr,
                 "FAIL: --mode coexec requires accessible /dev/edgetpu-soc "
                 "(strict probe status=%s); pass --allow-vulkan-only-degrade for Vulkan-only fallback\n",
                 fs_status_string(strict_tpu_probe_rc));
    return 1;
  }

  /* Create primary FreeSched adapter context. */
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = opt.mock ? 1 : 0;
  cfg.profile     = opt.profile;

  fs_context_t* ctx = nullptr;
  fs_status_t rc = fs_context_create(&cfg, &ctx);
  if (rc != FS_OK || !ctx) {
    std::fprintf(stderr, "FAIL: fs_context_create failed (%s)\n", fs_status_string(rc));
    return 1;
  }

  fs_vulkan_dmabuf_config_t vk_cfg = fs_vulkan_dmabuf_config_default();
  vk_cfg.loader_path               = opt.vk_loader.empty() ? nullptr : opt.vk_loader.c_str();
  vk_cfg.preferred_driver          = opt.vk_driver.empty() ? nullptr : opt.vk_driver.c_str();
  vk_cfg.require_dmabuf_ext        = opt.require_dmabuf;
  vk_cfg.allow_mock_fallback       = opt.mock ? 1 : 0;
  rc = fs_backend_register_vulkan_dmabuf(ctx, &vk_cfg);
  if (rc != FS_OK) {
    std::fprintf(stderr, "FAIL: fs_backend_register_vulkan_dmabuf failed (%s): %s\n",
                 fs_status_string(rc), fs_context_last_error(ctx));
    fs_context_destroy(ctx);
    return 1;
  }

  int tpu_registered = 0;
  if (opt.mode == "coexec") {
    fs_freetpu_config_t ft_cfg = fs_freetpu_config_default();
    ft_cfg.library_path        = opt.freetpu_lib.empty() ? nullptr : opt.freetpu_lib.c_str();
    ft_cfg.allow_mock_fallback = opt.mock ? 1 : 0;
    const fs_status_t ft_rc = fs_backend_register_freetpu(ctx, &ft_cfg);
    if (ft_rc == FS_OK) {
      tpu_registered = 1;
    } else if (!opt.allow_vulkan_only_degrade) {
      std::fprintf(stderr, "FAIL: fs_backend_register_freetpu failed (%s)\n", fs_status_string(ft_rc));
      fs_context_destroy(ctx);
      return 1;
    } else {
      (void)fs_context_set_device_enabled(ctx, FS_DEV_TPU, 0);
    }
  } else {
    /* Vulkan-only mode explicitly takes TPU offline to exercise graceful GPU degradation. */
    (void)fs_context_set_device_enabled(ctx, FS_DEV_TPU, 0);
  }

  /* Prepare input/output buffers and reference data. */
  const size_t mk = static_cast<size_t>(opt.m) * opt.k;
  const size_t nk = static_cast<size_t>(opt.n) * opt.k;
  const size_t mn = static_cast<size_t>(opt.m) * opt.n;

  fs_buf_attr_t attrs[2];
  uint32_t      attr_count = 1u;
  attrs[0] = fs_buf_attr_default(FS_DEV_GPU_VK);
  if (tpu_registered) {
    attrs[1]   = fs_buf_attr_default(FS_DEV_TPU);
    attr_count = 2u;
  }

  fs_context_t* direct_mock_ctx = nullptr;
  if (opt.mock) {
    fs_config_t dcfg = fs_config_default();
    dcfg.mock_mode   = 1;
    dcfg.profile     = opt.profile;
    if (fs_context_create(&dcfg, &direct_mock_ctx) != FS_OK || !direct_mock_ctx) {
      std::fprintf(stderr, "FAIL: direct mock ctx failed\n");
      fs_context_destroy(ctx);
      return 1;
    }
    fs_vulkan_dmabuf_config_t dvk = fs_vulkan_dmabuf_config_default();
    dvk.allow_mock_fallback       = 1;
    (void)fs_backend_register_vulkan_dmabuf(direct_mock_ctx, &dvk);
  }
  fs_context_t* const dir_ctx = opt.mock ? direct_mock_ctx : ctx;

  fs_dmabuf_t* fs_a = nullptr;
  fs_dmabuf_t* fs_b = nullptr;
  fs_dmabuf_t* fs_c = nullptr;
  fs_dmabuf_t* dir_a = nullptr;
  fs_dmabuf_t* dir_b = nullptr;
  fs_dmabuf_t* dir_c = nullptr;
  fs_buf_reconciled_t rec{};

  rc = fs_buffer_alloc_reconciled(ctx, mk * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, 0u, &fs_a, &rec);
  if (rc == FS_OK) rc = fs_buffer_alloc_reconciled(ctx, nk * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, 0u, &fs_b, &rec);
  if (rc == FS_OK) rc = fs_buffer_alloc_reconciled(ctx, mn * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &fs_c, &rec);
  if (rc == FS_OK) rc = fs_buffer_alloc_reconciled(dir_ctx, mk * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, 0u, &dir_a, &rec);
  if (rc == FS_OK) rc = fs_buffer_alloc_reconciled(dir_ctx, nk * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, 0u, &dir_b, &rec);
  if (rc == FS_OK) rc = fs_buffer_alloc_reconciled(dir_ctx, mn * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &dir_c, &rec);
  if (rc != FS_OK) {
    std::fprintf(stderr, "FAIL: buffer allocation failed (%s)\n", fs_status_string(rc));
    if (direct_mock_ctx) fs_context_destroy(direct_mock_ctx);
    fs_context_destroy(ctx);
    return 1;
  }

  fill_f32_pattern(static_cast<float*>(fs_a->host_ptr), mk, 0.25f, 0.1f);
  fill_f32_pattern(static_cast<float*>(fs_b->host_ptr), nk, 0.25f, 0.7f);
  std::memcpy(dir_a->host_ptr, fs_a->host_ptr, mk * sizeof(float));
  std::memcpy(dir_b->host_ptr, fs_b->host_ptr, nk * sizeof(float));

  for (fs_dmabuf_t* b : {fs_a, fs_b}) {
    (void)fs_buffer_dma_sync(ctx, b, FS_DMA_SYNC_START | FS_DMA_SYNC_WRITE);
    (void)fs_buffer_dma_sync(ctx, b, FS_DMA_SYNC_END | FS_DMA_SYNC_WRITE);
  }
  for (fs_dmabuf_t* b : {dir_a, dir_b}) {
    (void)fs_buffer_dma_sync(dir_ctx, b, FS_DMA_SYNC_START | FS_DMA_SYNC_WRITE);
    (void)fs_buffer_dma_sync(dir_ctx, b, FS_DMA_SYNC_END | FS_DMA_SYNC_WRITE);
  }

  std::vector<float> ref_f32(mn, 0.0f);
  compute_ref_gemm_f32(opt.m, opt.k, opt.n,
                       static_cast<const float*>(fs_a->host_ptr),
                       static_cast<const float*>(fs_b->host_ptr),
                       ref_f32.data());

#if FS_LIVE_HAVE_VK_HEADERS
  DirectVkRunner direct_vk;
#endif
  if (!opt.mock) {
#if FS_LIVE_HAVE_VK_HEADERS
    if (!direct_vk.init(opt.vk_loader, opt.vk_driver, opt.require_dmabuf, &err) ||
        !direct_vk.prepare_gemm_f32(dir_a, dir_b, dir_c, opt.m, opt.k, opt.n,
                                    opt.require_dmabuf, &err)) {
      std::fprintf(stderr, "FAIL: DirectVkRunner setup failed: %s\n", err.c_str());
      fs_buffer_release(ctx, fs_a); fs_buffer_release(ctx, fs_b); fs_buffer_release(ctx, fs_c);
      fs_buffer_release(dir_ctx, dir_a); fs_buffer_release(dir_ctx, dir_b); fs_buffer_release(dir_ctx, dir_c);
      fs_context_destroy(ctx);
      return 1;
    }
#else
    std::fprintf(stderr, "FAIL: live Vulkan headers unavailable at compile time\n");
    fs_context_destroy(ctx);
    return 1;
#endif
  }

  fs_op_desc_t abba_op{};
  abba_op.type          = FS_OP_PREFILL_GEMM;
  abba_op.phase         = FS_PHASE_PREFILL;
  abba_op.m_dim         = opt.m;
  abba_op.k_dim         = opt.k;
  abba_op.n_dim         = opt.n;
  abba_op.act_dtype     = FS_DTYPE_F32;
  abba_op.weight_dtype  = FS_DTYPE_F32;
  abba_op.activation    = FS_ACT_NONE;
  abba_op.preferred_dev = FS_DEV_GPU_VK;
  abba_op.route_flags   = FS_ROUTE_FORCE_DEVICE;
  abba_op.input_a       = fs_a;
  abba_op.input_b       = fs_b;
  abba_op.output        = fs_c;

  fs_op_desc_t direct_op = abba_op;
  direct_op.input_a      = dir_a;
  direct_op.input_b      = dir_b;
  direct_op.output       = dir_c;

  std::vector<double> direct_us;
  std::vector<double> adapter_us;
  direct_us.reserve(opt.requests);
  adapter_us.reserve(opt.requests);

  auto run_direct = [&](int record) -> int {
    const uint64_t t0 = now_ns();
    if (opt.mock) {
      fs_plan_step_t step{};
      const fs_status_t drc = fs_execute_op(direct_mock_ctx, &direct_op, &step);
      if (drc != FS_OK) {
        err = std::string("direct fs_execute_op failed: ") + fs_status_string(drc) + " (" +
              fs_context_last_error(direct_mock_ctx) + ")";
        return 0;
      }
    } else {
#if FS_LIVE_HAVE_VK_HEADERS
      if (!direct_vk.dispatch(&err)) return 0;
#else
      return 0;
#endif
    }
    const uint64_t t1 = now_ns();
    if (record) direct_us.push_back(static_cast<double>(t1 - t0) / 1000.0);
    return 1;
  };

  auto cleanup_abba = [&]() {
    fs_buffer_release(ctx, fs_a); fs_buffer_release(ctx, fs_b); fs_buffer_release(ctx, fs_c);
    fs_buffer_release(dir_ctx, dir_a); fs_buffer_release(dir_ctx, dir_b); fs_buffer_release(dir_ctx, dir_c);
    if (direct_mock_ctx) fs_context_destroy(direct_mock_ctx);
#if FS_LIVE_HAVE_VK_HEADERS
    direct_vk.shutdown();
#endif
    fs_context_destroy(ctx);
  };

  fs_plan_t* abba_plan = nullptr;
  rc = fs_plan_create(ctx, &abba_op, 1u, &abba_plan);
  if (rc != FS_OK || !abba_plan) {
    std::fprintf(stderr, "FAIL: abba fs_plan_create failed (%s: %s)\n",
                 fs_status_string(rc), fs_context_last_error(ctx));
    cleanup_abba();
    return 1;
  }

  auto run_adapter = [&](int record) -> int {
    const uint64_t t0 = now_ns();
    const fs_status_t erc = fs_execute_plan(ctx, abba_plan, &abba_op, 1u);
    if (erc != FS_OK) {
      err = std::string("fs_execute_plan failed: ") + fs_status_string(erc);
      return 0;
    }
    const uint64_t t1 = now_ns();
    if (record) adapter_us.push_back(static_cast<double>(t1 - t0) / 1000.0);
    return 1;
  };

  const uint32_t total_iters = opt.warmup + opt.requests;
  for (uint32_t i = 0u; i < total_iters; ++i) {
    const int record = (i >= opt.warmup) ? 1 : 0;
    const int b_first = ((i % 2u) == 1u) ? 1 : 0;
    const int step_ok = b_first ? (run_adapter(record) && run_direct(record))
                                : (run_direct(record) && run_adapter(record));
    if (!step_ok) {
      std::fprintf(stderr, "FAIL: ABBA iter %u failed (%s: %s)\n",
                   i, err.c_str(), fs_context_last_error(ctx));
      fs_plan_destroy(abba_plan);
      cleanup_abba();
      return 1;
    }
  }
  fs_plan_destroy(abba_plan);

  /* Parity verification on both Direct and Adapter outputs. */
  if (fs_c->owner_dev != FS_DEV_CPU_NEON) {
    (void)fs_buffer_handoff(ctx, fs_c, fs_c->owner_dev, FS_DEV_CPU_NEON, nullptr);
  }
  (void)fs_buffer_dma_sync(ctx, fs_c, FS_DMA_SYNC_START | FS_DMA_SYNC_READ);
  float fs_max_err = 0.0f;
  double fs_cos = 0.0;
  const int fs_parity_ok = verify_parity(static_cast<const float*>(fs_c->host_ptr),
                                         ref_f32.data(), mn, 1e-3f, 0.99999,
                                         &fs_max_err, &fs_cos);
  (void)fs_buffer_dma_sync(ctx, fs_c, FS_DMA_SYNC_END | FS_DMA_SYNC_READ);

  std::vector<float> dir_out_copy(mn, 0.0f);
  const float* dir_ptr = nullptr;
  if (!opt.mock && !opt.require_dmabuf) {
#if FS_LIVE_HAVE_VK_HEADERS
    if (direct_vk.copy_staging_to_host(2, dir_out_copy.data(), mn * sizeof(float))) {
      dir_ptr = dir_out_copy.data();
    }
#endif
  }
  if (!dir_ptr) {
    if (dir_c->owner_dev != FS_DEV_CPU_NEON) {
      (void)fs_buffer_handoff(dir_ctx, dir_c, dir_c->owner_dev, FS_DEV_CPU_NEON, nullptr);
    }
    (void)fs_buffer_dma_sync(dir_ctx, dir_c, FS_DMA_SYNC_START | FS_DMA_SYNC_READ);
    dir_ptr = static_cast<const float*>(dir_c->host_ptr);
  }
  float dir_max_err = 0.0f;
  double dir_cos = 0.0;
  const int dir_parity_ok = verify_parity(dir_ptr, ref_f32.data(), mn,
                                          1e-3f, 0.99999, &dir_max_err, &dir_cos);
  if (dir_ptr == static_cast<const float*>(dir_c->host_ptr)) {
    (void)fs_buffer_dma_sync(dir_ctx, dir_c, FS_DMA_SYNC_END | FS_DMA_SYNC_READ);
  }

  /* Query backend profile + telemetry immediately after ABBA phase. */
  fs_vulkan_dmabuf_profile_t vk_prof{};
  fs_telemetry_t             tel{};
  (void)fs_backend_vulkan_dmabuf_get_profile(ctx, &vk_prof);
  (void)fs_context_get_telemetry(ctx, &tel);

  const DistStats dir_stats = summarize_us(direct_us);
  const DistStats fs_stats  = summarize_us(adapter_us);
  const double overhead_pct =
      ((fs_stats.p50_us - dir_stats.p50_us) / std::max(dir_stats.p50_us, 1e-6)) * 100.0;

  /* Verify graceful Vulkan-only Q8_0 and I8 decode degradation when TPU is offline. */
  int degraded_q8_ok = 1;
  int degraded_i8_ok = 1;
  if (!tpu_registered && opt.allow_vulkan_only_degrade) {
    const uint32_t dm = 1u;
    const uint32_t dk = opt.k;
    const uint32_t dn = 128u;
    const uint32_t blk_per_row = dk / FS_QK8_0;

    fs_dmabuf_t* da = nullptr;
    fs_dmabuf_t* dq = nullptr;
    fs_dmabuf_t* di = nullptr;
    fs_dmabuf_t* d_out_q = nullptr;
    fs_dmabuf_t* d_out_i = nullptr;
    const size_t q_bytes = static_cast<size_t>(dn) * blk_per_row * sizeof(fs_block_q8_0_t);
    const size_t i_bytes = static_cast<size_t>(dn) * dk * sizeof(int8_t);
    fs_status_t drc = fs_buffer_alloc_reconciled(ctx, dk * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, 0u, &da, &rec);
    if (drc == FS_OK) drc = fs_buffer_alloc_reconciled(ctx, q_bytes, attrs, 1u, FS_DEV_CPU_NEON, 0u, &dq, &rec);
    if (drc == FS_OK) drc = fs_buffer_alloc_reconciled(ctx, i_bytes, attrs, 1u, FS_DEV_CPU_NEON, 0u, &di, &rec);
    if (drc == FS_OK) drc = fs_buffer_alloc_reconciled(ctx, dn * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &d_out_q, &rec);
    if (drc == FS_OK) drc = fs_buffer_alloc_reconciled(ctx, dn * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &d_out_i, &rec);
    if (drc != FS_OK) {
      degraded_q8_ok = 0;
      degraded_i8_ok = 0;
    } else {
      fill_f32_pattern(static_cast<float*>(da->host_ptr), dk, 0.5f, 0.3f);
      fill_q8_0_pattern(static_cast<fs_block_q8_0_t*>(dq->host_ptr), static_cast<size_t>(dn) * blk_per_row);
      fill_i8_pattern(static_cast<int8_t*>(di->host_ptr), static_cast<size_t>(dn) * dk);
      for (fs_dmabuf_t* b : {da, dq, di}) {
        (void)fs_buffer_dma_sync(ctx, b, FS_DMA_SYNC_START | FS_DMA_SYNC_WRITE);
        (void)fs_buffer_dma_sync(ctx, b, FS_DMA_SYNC_END | FS_DMA_SYNC_WRITE);
      }
      std::vector<float> ref_q(dn, 0.0f);
      std::vector<float> ref_i(dn, 0.0f);
      compute_ref_gemm_q8_0(dm, dk, dn, static_cast<const float*>(da->host_ptr),
                            static_cast<const fs_block_q8_0_t*>(dq->host_ptr), ref_q.data());
      compute_ref_gemm_i8(dm, dk, dn, static_cast<const float*>(da->host_ptr),
                          static_cast<const int8_t*>(di->host_ptr), ref_i.data());

      fs_op_desc_t qop{};
      qop.type = FS_OP_DECODE_GEMV; qop.phase = FS_PHASE_DECODE;
      qop.m_dim = dm; qop.k_dim = dk; qop.n_dim = dn;
      qop.act_dtype = FS_DTYPE_F32; qop.weight_dtype = FS_DTYPE_Q8_0;
      qop.activation = FS_ACT_NONE;
      qop.input_a = da; qop.input_b = dq; qop.output = d_out_q;
      fs_plan_t* qplan = nullptr;
      if (fs_plan_create(ctx, &qop, 1u, &qplan) != FS_OK || !qplan ||
          qplan->steps[0].assigned_dev != FS_DEV_GPU_VK ||
          qplan->steps[0].degraded != 1 ||
          std::strcmp(qplan->steps[0].reason, "degraded_fallback") != 0 ||
          fs_execute_plan(ctx, qplan, &qop, 1u) != FS_OK) {
        degraded_q8_ok = 0;
      } else {
        if (d_out_q->owner_dev != FS_DEV_CPU_NEON) {
          (void)fs_buffer_handoff(ctx, d_out_q, d_out_q->owner_dev, FS_DEV_CPU_NEON, nullptr);
        }
        (void)fs_buffer_dma_sync(ctx, d_out_q, FS_DMA_SYNC_START | FS_DMA_SYNC_READ);
        degraded_q8_ok = verify_parity(static_cast<const float*>(d_out_q->host_ptr),
                                       ref_q.data(), dn, 2e-2f, 0.9999, nullptr, nullptr);
        (void)fs_buffer_dma_sync(ctx, d_out_q, FS_DMA_SYNC_END | FS_DMA_SYNC_READ);
      }
      fs_plan_destroy(qplan);

      fs_op_desc_t iop = qop;
      iop.weight_dtype = FS_DTYPE_I8;
      iop.input_b = di; iop.output = d_out_i;
      fs_plan_t* iplan = nullptr;
      if (fs_plan_create(ctx, &iop, 1u, &iplan) != FS_OK || !iplan ||
          iplan->steps[0].assigned_dev != FS_DEV_GPU_VK ||
          iplan->steps[0].degraded != 1 ||
          std::strcmp(iplan->steps[0].reason, "degraded_fallback") != 0 ||
          fs_execute_plan(ctx, iplan, &iop, 1u) != FS_OK) {
        degraded_i8_ok = 0;
      } else {
        if (d_out_i->owner_dev != FS_DEV_CPU_NEON) {
          (void)fs_buffer_handoff(ctx, d_out_i, d_out_i->owner_dev, FS_DEV_CPU_NEON, nullptr);
        }
        (void)fs_buffer_dma_sync(ctx, d_out_i, FS_DMA_SYNC_START | FS_DMA_SYNC_READ);
        degraded_i8_ok = verify_parity(static_cast<const float*>(d_out_i->host_ptr),
                                       ref_i.data(), dn, 1e-2f, 0.9999, nullptr, nullptr);
        (void)fs_buffer_dma_sync(ctx, d_out_i, FS_DMA_SYNC_END | FS_DMA_SYNC_READ);
      }
      fs_plan_destroy(iplan);
    }
    fs_buffer_release(ctx, da);
    fs_buffer_release(ctx, dq);
    fs_buffer_release(ctx, di);
    fs_buffer_release(ctx, d_out_q);
    fs_buffer_release(ctx, d_out_i);
  }

  /* Mode: coexec 3-stage Stage0(GPU)->Stage1(TPU/degraded GPU)->Stage2(GPU) verification
   * plus simultaneous dual-engine vs single-engine baseline comparison. */
  int coexec_ok = 1;
  uint64_t coexec_zc_handoffs = 0u;
  uint64_t coexec_tpu_hw_us = 0u;
  uint64_t coexec_tpu_calls = 0u;
  uint64_t coexec_w8a16_dmabuf_calls = 0u;

  struct ArmBenchMetrics {
    int      ran = 0;
    DistStats lat{};
    double   total_ms = 0.0;
    double   gpu_j_per_req = std::numeric_limits<double>::quiet_NaN();
    double   tpu_j_per_req = std::numeric_limits<double>::quiet_NaN();
    double   accel_j_per_req = std::numeric_limits<double>::quiet_NaN();
    double   vsys_j_per_req = std::numeric_limits<double>::quiet_NaN();
    uint32_t energy_reqs = 0u;
  };
  ArmBenchMetrics arm_gpu_only{};
  ArmBenchMetrics arm_gpu_dec_only{};
  ArmBenchMetrics arm_tpu_only{};
  ArmBenchMetrics arm_coexec_sim{};
  uint32_t coexec_overlap_requests = 0u;
  double coexec_overlap_us_mean = 0.0;
  double coexec_p95_delta_pct = std::numeric_limits<double>::quiet_NaN();
  double coexec_vsys_j_delta_pct = std::numeric_limits<double>::quiet_NaN();
  double coexec_accel_j_delta_pct = std::numeric_limits<double>::quiet_NaN();
  double tpu_vs_gpu_dec_p95_delta_pct = std::numeric_limits<double>::quiet_NaN();
  double tpu_vs_gpu_dec_j_delta_pct = std::numeric_limits<double>::quiet_NaN();
  int sim_parity_ok = 1;

  if (opt.mode == "coexec") {
    const uint32_t cm = 1u, ck = 128u, cn = 128u, cn2 = 64u;
    const uint32_t c_blks = ck / FS_QK8_0;
    fs_dmabuf_t* bx = nullptr;
    fs_dmabuf_t* bw0 = nullptr;
    fs_dmabuf_t* bh0 = nullptr;
    fs_dmabuf_t* bw1 = nullptr;
    fs_dmabuf_t* bh1 = nullptr;
    fs_dmabuf_t* bw2 = nullptr;
    fs_dmabuf_t* bz = nullptr;
    fs_status_t crc = FS_OK;
    crc = fs_buffer_alloc_reconciled(ctx, cm * ck * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, 0u, &bx, &rec);
    if (crc == FS_OK) crc = fs_buffer_alloc_reconciled(ctx, ck * ck * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, FS_BUF_IMMUTABLE_WEIGHT, &bw0, &rec);
    if (crc == FS_OK) crc = fs_buffer_alloc_reconciled(ctx, cm * ck * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &bh0, &rec);
    if (crc == FS_OK) crc = fs_buffer_alloc_reconciled(ctx, cn * c_blks * sizeof(fs_block_q8_0_t), attrs, attr_count, FS_DEV_CPU_NEON, FS_BUF_IMMUTABLE_WEIGHT, &bw1, &rec);
    if (crc == FS_OK) crc = fs_buffer_alloc_reconciled(ctx, cm * cn * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &bh1, &rec);
    if (crc == FS_OK) crc = fs_buffer_alloc_reconciled(ctx, cn2 * cn * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, FS_BUF_IMMUTABLE_WEIGHT, &bw2, &rec);
    if (crc == FS_OK) crc = fs_buffer_alloc_reconciled(ctx, cm * cn2 * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &bz, &rec);
    if (crc != FS_OK) {
      coexec_ok = 0;
    } else {
      fill_f32_pattern(static_cast<float*>(bx->host_ptr), cm * ck, 0.1f, 0.2f);
      fill_f32_pattern(static_cast<float*>(bw0->host_ptr), ck * ck, 0.1f, 0.5f);
      fill_q8_0_pattern(static_cast<fs_block_q8_0_t*>(bw1->host_ptr), cn * c_blks);
      fill_f32_pattern(static_cast<float*>(bw2->host_ptr), cn2 * cn, 0.1f, 0.9f);
      for (fs_dmabuf_t* b : {bx, bw0, bw1, bw2}) {
        (void)fs_buffer_dma_sync(ctx, b, FS_DMA_SYNC_START | FS_DMA_SYNC_WRITE);
        (void)fs_buffer_dma_sync(ctx, b, FS_DMA_SYNC_END | FS_DMA_SYNC_WRITE);
      }

      std::vector<float> r0(cm * ck, 0.0f), r1(cm * cn, 0.0f), r2(cm * cn2, 0.0f);
      compute_ref_gemm_f32(cm, ck, ck, static_cast<const float*>(bx->host_ptr),
                           static_cast<const float*>(bw0->host_ptr), r0.data());
      compute_ref_gemm_q8_0(cm, ck, cn, r0.data(),
                            static_cast<const fs_block_q8_0_t*>(bw1->host_ptr), r1.data());
      compute_ref_gemm_f32(cm, cn, cn2, r1.data(),
                           static_cast<const float*>(bw2->host_ptr), r2.data());

      fs_op_desc_t cops[3]{};
      cops[0].type = FS_OP_PREFILL_GEMM; cops[0].phase = FS_PHASE_PREFILL;
      cops[0].m_dim = cm; cops[0].k_dim = ck; cops[0].n_dim = ck;
      cops[0].act_dtype = FS_DTYPE_F32; cops[0].weight_dtype = FS_DTYPE_F32;
      cops[0].activation = FS_ACT_NONE;
      cops[0].preferred_dev = FS_DEV_GPU_VK; cops[0].route_flags = FS_ROUTE_FORCE_DEVICE;
      cops[0].input_a = bx; cops[0].input_b = bw0; cops[0].output = bh0;

      cops[1].type = FS_OP_DECODE_GEMV; cops[1].phase = FS_PHASE_DECODE;
      cops[1].m_dim = cm; cops[1].k_dim = ck; cops[1].n_dim = cn;
      cops[1].act_dtype = FS_DTYPE_F32; cops[1].weight_dtype = FS_DTYPE_Q8_0;
      cops[1].activation = FS_ACT_NONE;
      cops[1].preferred_dev = FS_DEV_TPU;
      cops[1].input_a = bh0; cops[1].input_b = bw1; cops[1].output = bh1;

      cops[2].type = FS_OP_GEMM; cops[2].phase = FS_PHASE_PREFILL;
      cops[2].m_dim = cm; cops[2].k_dim = cn; cops[2].n_dim = cn2;
      cops[2].act_dtype = FS_DTYPE_F32; cops[2].weight_dtype = FS_DTYPE_F32;
      cops[2].activation = FS_ACT_NONE;
      cops[2].preferred_dev = FS_DEV_GPU_VK; cops[2].route_flags = FS_ROUTE_FORCE_DEVICE;
      cops[2].input_a = bh1; cops[2].input_b = bw2; cops[2].output = bz;

      fs_plan_t* cplan = nullptr;
      if (fs_plan_create(ctx, cops, 3u, &cplan) != FS_OK || !cplan) {
        coexec_ok = 0;
        std::fprintf(stderr, "coexec fs_plan_create failed: %s\n", fs_context_last_error(ctx));
      } else {
        fs_telemetry_t before_t{}, after_t{};
        (void)fs_context_get_telemetry(ctx, &before_t);
        /* Warmup pass pins buffers onto their assigned devices before hot-loop pinning. */
        const fs_status_t wrc = fs_execute_plan(ctx, cplan, cops, 3u);
        if (wrc != FS_OK) {
          coexec_ok = 0;
          std::fprintf(stderr, "coexec warmup failed (%s): %s [devs=%s,%s,%s]\n",
                       fs_status_string(wrc), fs_context_last_error(ctx),
                       fs_dev_name(cplan->steps[0].assigned_dev),
                       fs_dev_name(cplan->steps[1].assigned_dev),
                       fs_dev_name(cplan->steps[2].assigned_dev));
        } else if (tpu_registered) {
          if (fs_context_set_hot_loop_mode(ctx, 1) != FS_OK ||
              fs_execute_plan(ctx, cplan, cops, 3u) != FS_OK) {
            coexec_ok = 0;
            std::fprintf(stderr, "coexec hot-loop failed: %s\n", fs_context_last_error(ctx));
          }
          (void)fs_context_set_hot_loop_mode(ctx, 0);
        }
        (void)fs_context_get_telemetry(ctx, &after_t);
        coexec_zc_handoffs = after_t.zero_copy_handoffs - before_t.zero_copy_handoffs;
        if (coexec_ok) {
          if (bz->owner_dev != FS_DEV_CPU_NEON) {
            (void)fs_buffer_handoff(ctx, bz, bz->owner_dev, FS_DEV_CPU_NEON, nullptr);
          }
          (void)fs_buffer_dma_sync(ctx, bz, FS_DMA_SYNC_START | FS_DMA_SYNC_READ);
          float c_err = 0.0f;
          double c_cos = 0.0;
          coexec_ok = verify_parity(static_cast<const float*>(bz->host_ptr),
                                    r2.data(), cm * cn2, 5e-2f, 0.9999, &c_err, &c_cos);
          if (!coexec_ok) {
            std::fprintf(stderr, "coexec parity failed: max_abs_err=%g cos=%g [devs=%s,%s,%s]\n",
                         static_cast<double>(c_err), c_cos,
                         fs_dev_name(cplan->steps[0].assigned_dev),
                         fs_dev_name(cplan->steps[1].assigned_dev),
                         fs_dev_name(cplan->steps[2].assigned_dev));
          }
          (void)fs_buffer_dma_sync(ctx, bz, FS_DMA_SYNC_END | FS_DMA_SYNC_READ);
        }
      }
      fs_plan_destroy(cplan);
    }
    fs_buffer_release(ctx, bx); fs_buffer_release(ctx, bw0); fs_buffer_release(ctx, bh0);
    fs_buffer_release(ctx, bw1); fs_buffer_release(ctx, bh1); fs_buffer_release(ctx, bw2);
    fs_buffer_release(ctx, bz);

    /* Simultaneous Dual-Engine vs Single-Engine Baseline Comparison when TPU is active. */
    if (coexec_ok && tpu_registered) {
      const uint32_t dm = 1u, dk = opt.decode_k, dn = opt.decode_n;
      fs_dmabuf_t* sg_a = nullptr;
      fs_dmabuf_t* sg_b = nullptr;
      fs_dmabuf_t* sg_c = nullptr;
      fs_dmabuf_t* sd_a = nullptr;
      fs_dmabuf_t* sd_b = nullptr;
      fs_dmabuf_t* sd_cg = nullptr;
      fs_dmabuf_t* sd_ct = nullptr;

      fs_status_t src = FS_OK;
      src = fs_buffer_alloc_reconciled(ctx, mk * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, 0u, &sg_a, &rec);
      if (src == FS_OK) src = fs_buffer_alloc_reconciled(ctx, nk * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, FS_BUF_IMMUTABLE_WEIGHT, &sg_b, &rec);
      if (src == FS_OK) src = fs_buffer_alloc_reconciled(ctx, mn * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &sg_c, &rec);
      if (src == FS_OK) src = fs_buffer_alloc_reconciled(ctx, dk * sizeof(float), attrs, attr_count, FS_DEV_CPU_NEON, 0u, &sd_a, &rec);
      if (src == FS_OK) src = fs_buffer_alloc_reconciled(ctx, static_cast<size_t>(dn) * dk * sizeof(int8_t), attrs, attr_count, FS_DEV_CPU_NEON, FS_BUF_IMMUTABLE_WEIGHT, &sd_b, &rec);
      if (src == FS_OK) src = fs_buffer_alloc_reconciled(ctx, dn * sizeof(float), attrs, 1u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &sd_cg, &rec);
      if (src == FS_OK) src = fs_buffer_alloc_reconciled(ctx, dn * sizeof(float), &attrs[1], 1u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &sd_ct, &rec);

      if (src != FS_OK) {
        coexec_ok = 0;
        std::fprintf(stderr, "coexec sim buffer alloc failed (%s)\n", fs_status_string(src));
      } else {
        fill_f32_pattern(static_cast<float*>(sg_a->host_ptr), mk, 0.25f, 0.1f);
        fill_f32_pattern(static_cast<float*>(sg_b->host_ptr), nk, 0.25f, 0.7f);
        fill_f32_pattern(static_cast<float*>(sd_a->host_ptr), dk, 0.25f, 0.3f);
        fill_i8_pattern(static_cast<int8_t*>(sd_b->host_ptr), static_cast<size_t>(dn) * dk);
        for (fs_dmabuf_t* b : {sg_a, sg_b, sd_a, sd_b}) {
          (void)fs_buffer_dma_sync(ctx, b, FS_DMA_SYNC_START | FS_DMA_SYNC_WRITE);
          (void)fs_buffer_dma_sync(ctx, b, FS_DMA_SYNC_END | FS_DMA_SYNC_WRITE);
        }

        std::vector<float> ref_dec(dn, 0.0f);
        compute_ref_gemm_i8(dm, dk, dn, static_cast<const float*>(sd_a->host_ptr),
                            static_cast<const int8_t*>(sd_b->host_ptr), ref_dec.data());

        fs_op_desc_t op_gpu_pre{};
        op_gpu_pre.type = FS_OP_PREFILL_GEMM; op_gpu_pre.phase = FS_PHASE_PREFILL;
        op_gpu_pre.m_dim = opt.m; op_gpu_pre.k_dim = opt.k; op_gpu_pre.n_dim = opt.n;
        op_gpu_pre.act_dtype = FS_DTYPE_F32; op_gpu_pre.weight_dtype = FS_DTYPE_F32;
        op_gpu_pre.activation = FS_ACT_NONE;
        op_gpu_pre.preferred_dev = FS_DEV_GPU_VK; op_gpu_pre.route_flags = FS_ROUTE_FORCE_DEVICE;
        op_gpu_pre.input_a = sg_a; op_gpu_pre.input_b = sg_b; op_gpu_pre.output = sg_c;

        fs_op_desc_t op_gpu_dec{};
        op_gpu_dec.type = FS_OP_DECODE_GEMV; op_gpu_dec.phase = FS_PHASE_DECODE;
        op_gpu_dec.m_dim = dm; op_gpu_dec.k_dim = dk; op_gpu_dec.n_dim = dn;
        op_gpu_dec.act_dtype = FS_DTYPE_F32; op_gpu_dec.weight_dtype = FS_DTYPE_I8;
        op_gpu_dec.activation = FS_ACT_NONE;
        op_gpu_dec.preferred_dev = FS_DEV_GPU_VK; op_gpu_dec.route_flags = FS_ROUTE_FORCE_DEVICE;
        op_gpu_dec.input_a = sd_a; op_gpu_dec.input_b = sd_b; op_gpu_dec.output = sd_cg;

        fs_op_desc_t op_tpu_dec = op_gpu_dec;
        op_tpu_dec.preferred_dev = FS_DEV_TPU;
        op_tpu_dec.output = sd_ct;

        fs_plan_t* p_gpu_pre = nullptr;
        fs_plan_t* p_gpu_dec = nullptr;
        fs_plan_t* p_tpu_dec = nullptr;
        if (fs_plan_create(ctx, &op_gpu_pre, 1u, &p_gpu_pre) != FS_OK ||
            fs_plan_create(ctx, &op_gpu_dec, 1u, &p_gpu_dec) != FS_OK ||
            fs_plan_create(ctx, &op_tpu_dec, 1u, &p_tpu_dec) != FS_OK) {
          coexec_ok = 0;
          std::fprintf(stderr, "coexec sim fs_plan_create failed: %s\n", fs_context_last_error(ctx));
        } else {
          auto run_arm_with_odpm = [&](ArmBenchMetrics* out_m, auto&& fn_warmup, auto&& fn_one_req) -> int {
            out_m->ran = 1;
            for (uint32_t w = 0u; w < opt.warmup; ++w) {
              if (!fn_warmup()) return 0;
            }
            std::vector<double> req_us;
            req_us.reserve(opt.requests);
            fs_tokloop::OdpmSnapshot e0{}, e1{};
            if (!opt.mock) (void)fs_tokloop::odpm_read_all(opt.odpm_root.c_str(), &e0);
            const uint64_t wall_t0 = now_ns();
            for (uint32_t r = 0u; r < opt.requests; ++r) {
              const uint64_t rt0 = now_ns();
              if (!fn_one_req()) return 0;
              const uint64_t rt1 = now_ns();
              req_us.push_back(static_cast<double>(rt1 - rt0) / 1000.0);
            }
            uint32_t total_reqs = opt.requests;
            if (!opt.mock) {
              (void)fs_tokloop::odpm_read_all(opt.odpm_root.c_str(), &e1);
              CoexecEnergy ce = compute_coexec_energy(e0, e1, opt.odpm_unit_j);
              while (ce.available && !std::isfinite(ce.vsys_j) &&
                     (now_ns() - wall_t0) < 500000000ULL) {
                for (uint32_t ex = 0u; ex < 4u; ++ex) {
                  if (!fn_one_req()) return 0;
                  total_reqs++;
                }
                (void)fs_tokloop::odpm_read_all(opt.odpm_root.c_str(), &e1);
                ce = compute_coexec_energy(e0, e1, opt.odpm_unit_j);
              }
              if (ce.available && std::isfinite(ce.vsys_j) && total_reqs > 0u) {
                const double denom = static_cast<double>(total_reqs);
                if (std::isfinite(ce.gpu_j)) out_m->gpu_j_per_req = ce.gpu_j / denom;
                if (std::isfinite(ce.tpu_j)) out_m->tpu_j_per_req = ce.tpu_j / denom;
                if (std::isfinite(ce.gpu_j) || std::isfinite(ce.tpu_j)) {
                  const double gj = std::isfinite(ce.gpu_j) ? ce.gpu_j : 0.0;
                  const double tj = std::isfinite(ce.tpu_j) ? ce.tpu_j : 0.0;
                  out_m->accel_j_per_req = (gj + tj) / denom;
                }
                out_m->vsys_j_per_req = ce.vsys_j / denom;
              }
            }
            const uint64_t wall_t1 = now_ns();
            out_m->energy_reqs = total_reqs;
            out_m->total_ms    = static_cast<double>(wall_t1 - wall_t0) / 1e6;
            out_m->lat         = summarize_us(req_us);
            return 1;
          };

          /* Arm 1: GPU-only (Prefill + DecodeOps on FreePVR Vulkan) */
          if (!run_arm_with_odpm(
                  &arm_gpu_only,
                  [&]() -> int {
                    if (fs_execute_plan(ctx, p_gpu_pre, &op_gpu_pre, 1u) != FS_OK) return 0;
                    for (uint32_t d = 0u; d < opt.decode_ops; ++d) {
                      if (fs_execute_plan(ctx, p_gpu_dec, &op_gpu_dec, 1u) != FS_OK) return 0;
                    }
                    return 1;
                  },
                  [&]() -> int {
                    if (fs_execute_plan(ctx, p_gpu_pre, &op_gpu_pre, 1u) != FS_OK) return 0;
                    for (uint32_t d = 0u; d < opt.decode_ops; ++d) {
                      if (fs_execute_plan(ctx, p_gpu_dec, &op_gpu_dec, 1u) != FS_OK) return 0;
                    }
                    return 1;
                  })) {
            coexec_ok = 0;
            std::fprintf(stderr, "coexec arm gpu_only failed: %s\n", fs_context_last_error(ctx));
          }

          /* Arm 1b: GPU decode-only (1:1 comparison vs TPU decode-only) */
          if (coexec_ok && !run_arm_with_odpm(
                  &arm_gpu_dec_only,
                  [&]() -> int {
                    for (uint32_t d = 0u; d < opt.decode_ops; ++d) {
                      if (fs_execute_plan(ctx, p_gpu_dec, &op_gpu_dec, 1u) != FS_OK) return 0;
                    }
                    return 1;
                  },
                  [&]() -> int {
                    for (uint32_t d = 0u; d < opt.decode_ops; ++d) {
                      if (fs_execute_plan(ctx, p_gpu_dec, &op_gpu_dec, 1u) != FS_OK) return 0;
                    }
                    return 1;
                  })) {
            coexec_ok = 0;
            std::fprintf(stderr, "coexec arm gpu_dec_only failed: %s\n", fs_context_last_error(ctx));
          }

          /* Arm 2: TPU-only decode (FreeTPU W8A16 DMA-BUF on /dev/edgetpu-soc) */
          if (coexec_ok) {
            if (sd_a->owner_dev != FS_DEV_TPU) {
              (void)fs_buffer_handoff(ctx, sd_a, sd_a->owner_dev, FS_DEV_TPU, nullptr);
            }
            if (!run_arm_with_odpm(
                    &arm_tpu_only,
                    [&]() -> int {
                      for (uint32_t d = 0u; d < opt.decode_ops; ++d) {
                        if (fs_execute_plan(ctx, p_tpu_dec, &op_tpu_dec, 1u) != FS_OK) return 0;
                      }
                      return 1;
                    },
                    [&]() -> int {
                      for (uint32_t d = 0u; d < opt.decode_ops; ++d) {
                        if (fs_execute_plan(ctx, p_tpu_dec, &op_tpu_dec, 1u) != FS_OK) return 0;
                      }
                      return 1;
                    })) {
              coexec_ok = 0;
              std::fprintf(stderr, "coexec arm tpu_only failed: %s\n", fs_context_last_error(ctx));
            }
          }

          /* Arm 3: Simultaneous Dual-Engine Co-Execution (GPU prefill || TPU decode) */
          if (coexec_ok) {
            std::mutex              sync_mu;
            std::condition_variable sync_cv;
            uint64_t                gen = 0u;
            bool                    stop = false;
            int                     done_mask = 0;
            int                     gpu_err = 0, tpu_err = 0;
            uint64_t                g_t0 = 0u, g_t1 = 0u, t_t0 = 0u, t_t1 = 0u;

            std::thread gpu_thr([&]() {
              uint64_t seen = 0u;
              for (;;) {
                {
                  std::unique_lock<std::mutex> lk(sync_mu);
                  sync_cv.wait(lk, [&]() { return stop || gen > seen; });
                  if (stop) break;
                  seen = gen;
                }
                const uint64_t s0 = now_ns();
                const int ok = (fs_execute_plan(ctx, p_gpu_pre, &op_gpu_pre, 1u) == FS_OK) ? 1 : 0;
                const uint64_t s1 = now_ns();
                {
                  std::lock_guard<std::mutex> lk(sync_mu);
                  g_t0 = s0; g_t1 = s1;
                  if (!ok) gpu_err = 1;
                  done_mask |= 1;
                }
                sync_cv.notify_all();
              }
            });

            std::thread tpu_thr([&]() {
              uint64_t seen = 0u;
              for (;;) {
                {
                  std::unique_lock<std::mutex> lk(sync_mu);
                  sync_cv.wait(lk, [&]() { return stop || gen > seen; });
                  if (stop) break;
                  seen = gen;
                }
                const uint64_t s0 = now_ns();
                int ok = 1;
                for (uint32_t d = 0u; d < opt.decode_ops; ++d) {
                  if (fs_execute_plan(ctx, p_tpu_dec, &op_tpu_dec, 1u) != FS_OK) {
                    ok = 0;
                    break;
                  }
                }
                const uint64_t s1 = now_ns();
                {
                  std::lock_guard<std::mutex> lk(sync_mu);
                  t_t0 = s0; t_t1 = s1;
                  if (!ok) tpu_err = 1;
                  done_mask |= 2;
                }
                sync_cv.notify_all();
              }
            });

            auto run_one_sim = [&](double* out_overlap_us) -> int {
              {
                std::lock_guard<std::mutex> lk(sync_mu);
                done_mask = 0;
                gpu_err = 0;
                tpu_err = 0;
                gen++;
              }
              sync_cv.notify_all();
              {
                std::unique_lock<std::mutex> lk(sync_mu);
                sync_cv.wait(lk, [&]() { return done_mask == 3; });
              }
              if (gpu_err || tpu_err) return 0;
              if (out_overlap_us) {
                const uint64_t lo = std::max(g_t0, t_t0);
                const uint64_t hi = std::min(g_t1, t_t1);
                *out_overlap_us = (hi > lo) ? static_cast<double>(hi - lo) / 1000.0 : 0.0;
              }
              return 1;
            };

            double overlap_sum_us = 0.0;
            uint32_t measured_idx = 0u;
            if (!run_arm_with_odpm(
                    &arm_coexec_sim,
                    [&]() -> int { return run_one_sim(nullptr); },
                    [&]() -> int {
                      double ov = 0.0;
                      if (!run_one_sim(&ov)) return 0;
                      if (measured_idx < opt.requests) {
                        if (ov > 0.0) coexec_overlap_requests++;
                        overlap_sum_us += ov;
                      }
                      measured_idx++;
                      return 1;
                    })) {
              coexec_ok = 0;
              std::fprintf(stderr, "coexec arm simultaneous failed: %s\n", fs_context_last_error(ctx));
            }
            if (opt.requests > 0u) {
              coexec_overlap_us_mean = overlap_sum_us / static_cast<double>(opt.requests);
            }

            {
              std::lock_guard<std::mutex> lk(sync_mu);
              stop = true;
            }
            sync_cv.notify_all();
            gpu_thr.join();
            tpu_thr.join();
          }

          /* Verify parity of both GPU decode and TPU decode outputs */
          if (coexec_ok) {
            if (sd_cg->owner_dev != FS_DEV_CPU_NEON) {
              (void)fs_buffer_handoff(ctx, sd_cg, sd_cg->owner_dev, FS_DEV_CPU_NEON, nullptr);
            }
            if (sd_ct->owner_dev != FS_DEV_CPU_NEON) {
              (void)fs_buffer_handoff(ctx, sd_ct, sd_ct->owner_dev, FS_DEV_CPU_NEON, nullptr);
            }
            (void)fs_buffer_dma_sync(ctx, sd_cg, FS_DMA_SYNC_START | FS_DMA_SYNC_READ);
            (void)fs_buffer_dma_sync(ctx, sd_ct, FS_DMA_SYNC_START | FS_DMA_SYNC_READ);
            float g_err = 0.0f, t_err = 0.0f;
            double g_cos = 0.0, t_cos = 0.0;
            const int g_ok = verify_parity(static_cast<const float*>(sd_cg->host_ptr),
                                           ref_dec.data(), dn, 0.25f, 0.9995, &g_err, &g_cos);
            const int t_ok = verify_parity(static_cast<const float*>(sd_ct->host_ptr),
                                           ref_dec.data(), dn, 0.25f, 0.9995, &t_err, &t_cos);
            (void)fs_buffer_dma_sync(ctx, sd_cg, FS_DMA_SYNC_END | FS_DMA_SYNC_READ);
            (void)fs_buffer_dma_sync(ctx, sd_ct, FS_DMA_SYNC_END | FS_DMA_SYNC_READ);
            if (!g_ok || !t_ok) {
              sim_parity_ok = 0;
              coexec_ok = 0;
              std::fprintf(stderr, "coexec sim decode parity failed: gpu(ok=%d err=%g cos=%g) tpu(ok=%d err=%g cos=%g)\n",
                           g_ok, static_cast<double>(g_err), g_cos,
                           t_ok, static_cast<double>(t_err), t_cos);
            }
          }

          if (arm_gpu_only.ran && arm_coexec_sim.ran && arm_gpu_only.lat.p95_us > 0.0) {
            coexec_p95_delta_pct =
                ((arm_coexec_sim.lat.p95_us - arm_gpu_only.lat.p95_us) / arm_gpu_only.lat.p95_us) * 100.0;
          }
          if (std::isfinite(arm_gpu_only.vsys_j_per_req) && std::isfinite(arm_coexec_sim.vsys_j_per_req) &&
              arm_gpu_only.vsys_j_per_req > 0.0) {
            coexec_vsys_j_delta_pct =
                ((arm_coexec_sim.vsys_j_per_req - arm_gpu_only.vsys_j_per_req) / arm_gpu_only.vsys_j_per_req) * 100.0;
          }
          if (std::isfinite(arm_gpu_only.accel_j_per_req) && std::isfinite(arm_coexec_sim.accel_j_per_req) &&
              arm_gpu_only.accel_j_per_req > 0.0) {
            coexec_accel_j_delta_pct =
                ((arm_coexec_sim.accel_j_per_req - arm_gpu_only.accel_j_per_req) / arm_gpu_only.accel_j_per_req) * 100.0;
          }
          if (arm_gpu_dec_only.ran && arm_tpu_only.ran && arm_gpu_dec_only.lat.p95_us > 0.0) {
            tpu_vs_gpu_dec_p95_delta_pct =
                ((arm_tpu_only.lat.p95_us - arm_gpu_dec_only.lat.p95_us) / arm_gpu_dec_only.lat.p95_us) * 100.0;
          }
          if (std::isfinite(arm_gpu_dec_only.accel_j_per_req) && std::isfinite(arm_tpu_only.accel_j_per_req) &&
              arm_gpu_dec_only.accel_j_per_req > 0.0) {
            tpu_vs_gpu_dec_j_delta_pct =
                ((arm_tpu_only.accel_j_per_req - arm_gpu_dec_only.accel_j_per_req) / arm_gpu_dec_only.accel_j_per_req) * 100.0;
          }
        }
        fs_plan_destroy(p_gpu_pre);
        fs_plan_destroy(p_gpu_dec);
        fs_plan_destroy(p_tpu_dec);
      }

      fs_buffer_release(ctx, sg_a); fs_buffer_release(ctx, sg_b); fs_buffer_release(ctx, sg_c);
      fs_buffer_release(ctx, sd_a); fs_buffer_release(ctx, sd_b);
      fs_buffer_release(ctx, sd_cg); fs_buffer_release(ctx, sd_ct);
    }
  }

  /* Refresh final profiles after all phases. */
  fs_freetpu_profile_t ft_prof{};
  (void)fs_backend_vulkan_dmabuf_get_profile(ctx, &vk_prof);
  (void)fs_backend_freetpu_get_profile(ctx, &ft_prof);
  (void)fs_context_get_telemetry(ctx, &tel);
  coexec_tpu_hw_us = ft_prof.hw_us;
  coexec_tpu_calls = ft_prof.calls;
  coexec_w8a16_dmabuf_calls = ft_prof.dmabuf_w8a16_calls;

  const double temp_post_c = read_max_thermal_c();
  const double temp_gpu_c = read_named_thermal_c("GPU");
  const double temp_tpu_c = read_named_thermal_c("TPU");
  const double temp_soc_c = read_named_thermal_c("soc_therm");

  int overall_pass = fs_parity_ok && dir_parity_ok && degraded_q8_ok && degraded_i8_ok &&
                     coexec_ok && sim_parity_ok && neg_ctrl_pass;
  if (!opt.mock) {
    overall_pass = overall_pass &&
                   (vk_prof.device_active == 1) &&
                   (vk_prof.mock_fallbacks == 0u) &&
                   (vk_prof.gpu_dispatches >= total_iters) &&
                   (vk_prof.gpu_timestamp_deltas >= total_iters) &&
                   (vk_prof.gpu_hw_us > 0u) &&
                   (!opt.require_dmabuf ||
                    (vk_prof.has_ext_memory_dmabuf == 1 && vk_prof.staging_copies == 0u)) &&
                   (tel.fallback_copies == 0u) &&
                   (overhead_pct < opt.max_overhead_pct);
    if (opt.mode == "coexec" && tpu_registered) {
      overall_pass = overall_pass &&
                     (ft_prof.hw_active == 1) &&
                     (ft_prof.mock_fallbacks == 0u) &&
                     (ft_prof.cpu_fallback_rejections == 0u) &&
                     (ft_prof.hw_us > 0u) &&
                     (coexec_overlap_requests > 0u);
    }
  }

  if (opt.json) {
    std::printf(
        "{\"mode\":\"%s\",\"mock\":%d,\"requests\":%u,\"warmup\":%u,\"decode_ops\":%u,"
        "\"m\":%u,\"k\":%u,\"n\":%u,\"decode_k\":%u,\"decode_n\":%u,"
        "\"driver\":\"%s\",\"is_freepvr\":%d,"
        "\"dmabuf_ext\":%d,\"tpu_registered\":%d,\"strict_tpu_probe_status\":\"%s\","
        "\"direct_p50_us\":%.3f,\"direct_p95_us\":%.3f,\"direct_iqr_us\":%.3f,"
        "\"adapter_p50_us\":%.3f,\"adapter_p95_us\":%.3f,\"adapter_iqr_us\":%.3f,"
        "\"median_overhead_pct\":%.3f,\"max_overhead_pct\":%.3f,"
        "\"fs_max_abs_err\":%.6g,\"fs_cos_sim\":%.8f,"
        "\"dir_max_abs_err\":%.6g,\"dir_cos_sim\":%.8f,"
        "\"gpu_dispatches\":%llu,\"gpu_timestamp_deltas\":%llu,\"gpu_hw_us\":%llu,"
        "\"tpu_hw_active\":%d,\"tpu_calls\":%llu,\"tpu_dmabuf_w8a16_calls\":%llu,\"tpu_hw_us\":%llu,"
        "\"staging_copies\":%llu,\"vk_mock_fallbacks\":%llu,\"fallback_copies\":%llu,"
        "\"degraded_q8_ok\":%d,\"degraded_i8_ok\":%d,\"coexec_ok\":%d,"
        "\"coexec_zero_copy_handoffs\":%llu,\"negative_control_ok\":%d,"
        "\"coexec_overlap_requests\":%u,\"coexec_overlap_us_mean\":%.3f,"
        "\"gpu_only_p50_us\":%.3f,\"gpu_only_p95_us\":%.3f,\"gpu_only_total_ms\":%.3f,"
        "\"gpu_only_vsys_j_per_req\":%s,\"gpu_only_accel_j_per_req\":%s,\"gpu_only_gpu_j_per_req\":%s,"
        "\"gpu_dec_p50_us\":%.3f,\"gpu_dec_p95_us\":%.3f,\"gpu_dec_vsys_j_per_req\":%s,\"gpu_dec_accel_j_per_req\":%s,"
        "\"tpu_only_p50_us\":%.3f,\"tpu_only_p95_us\":%.3f,\"tpu_only_total_ms\":%.3f,"
        "\"tpu_only_vsys_j_per_req\":%s,\"tpu_only_accel_j_per_req\":%s,\"tpu_only_tpu_j_per_req\":%s,"
        "\"coexec_sim_p50_us\":%.3f,\"coexec_sim_p95_us\":%.3f,\"coexec_sim_total_ms\":%.3f,"
        "\"coexec_sim_vsys_j_per_req\":%s,\"coexec_sim_accel_j_per_req\":%s,"
        "\"coexec_sim_gpu_j_per_req\":%s,\"coexec_sim_tpu_j_per_req\":%s,"
        "\"coexec_vs_gpu_only_p95_delta_pct\":%s,\"coexec_vs_gpu_only_vsys_j_delta_pct\":%s,"
        "\"coexec_vs_gpu_only_accel_j_delta_pct\":%s,"
        "\"tpu_vs_gpu_dec_p95_delta_pct\":%s,\"tpu_vs_gpu_dec_accel_j_delta_pct\":%s,"
        "\"temp_pre_c\":%.2f,\"temp_post_c\":%.2f,\"temp_gpu_c\":%.2f,\"temp_tpu_c\":%.2f,\"temp_soc_c\":%.2f,"
        "\"pass\":%d}\n",
        json_escape(opt.mode.c_str()).c_str(),
        opt.mock, opt.requests, opt.warmup, opt.decode_ops,
        opt.m, opt.k, opt.n, opt.decode_k, opt.decode_n,
        json_escape(vk_prof.driver_name).c_str(),
        vk_prof.is_freepvr, vk_prof.has_ext_memory_dmabuf,
        tpu_registered, json_escape(fs_status_string(strict_tpu_probe_rc)).c_str(),
        dir_stats.p50_us, dir_stats.p95_us, dir_stats.iqr_us,
        fs_stats.p50_us, fs_stats.p95_us, fs_stats.iqr_us,
        overhead_pct, opt.max_overhead_pct,
        static_cast<double>(fs_max_err), fs_cos,
        static_cast<double>(dir_max_err), dir_cos,
        static_cast<unsigned long long>(vk_prof.gpu_dispatches),
        static_cast<unsigned long long>(vk_prof.gpu_timestamp_deltas),
        static_cast<unsigned long long>(vk_prof.gpu_hw_us),
        ft_prof.hw_active,
        static_cast<unsigned long long>(coexec_tpu_calls),
        static_cast<unsigned long long>(coexec_w8a16_dmabuf_calls),
        static_cast<unsigned long long>(coexec_tpu_hw_us),
        static_cast<unsigned long long>(vk_prof.staging_copies),
        static_cast<unsigned long long>(vk_prof.mock_fallbacks),
        static_cast<unsigned long long>(tel.fallback_copies),
        degraded_q8_ok, degraded_i8_ok, coexec_ok,
        static_cast<unsigned long long>(coexec_zc_handoffs),
        neg_ctrl_pass,
        coexec_overlap_requests, coexec_overlap_us_mean,
        arm_gpu_only.lat.p50_us, arm_gpu_only.lat.p95_us, arm_gpu_only.total_ms,
        fs_tokloop::json_finite_or_null(arm_gpu_only.vsys_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(arm_gpu_only.accel_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(arm_gpu_only.gpu_j_per_req).c_str(),
        arm_gpu_dec_only.lat.p50_us, arm_gpu_dec_only.lat.p95_us,
        fs_tokloop::json_finite_or_null(arm_gpu_dec_only.vsys_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(arm_gpu_dec_only.accel_j_per_req).c_str(),
        arm_tpu_only.lat.p50_us, arm_tpu_only.lat.p95_us, arm_tpu_only.total_ms,
        fs_tokloop::json_finite_or_null(arm_tpu_only.vsys_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(arm_tpu_only.accel_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(arm_tpu_only.tpu_j_per_req).c_str(),
        arm_coexec_sim.lat.p50_us, arm_coexec_sim.lat.p95_us, arm_coexec_sim.total_ms,
        fs_tokloop::json_finite_or_null(arm_coexec_sim.vsys_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(arm_coexec_sim.accel_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(arm_coexec_sim.gpu_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(arm_coexec_sim.tpu_j_per_req).c_str(),
        fs_tokloop::json_finite_or_null(coexec_p95_delta_pct, "%.3f").c_str(),
        fs_tokloop::json_finite_or_null(coexec_vsys_j_delta_pct, "%.3f").c_str(),
        fs_tokloop::json_finite_or_null(coexec_accel_j_delta_pct, "%.3f").c_str(),
        fs_tokloop::json_finite_or_null(tpu_vs_gpu_dec_p95_delta_pct, "%.3f").c_str(),
        fs_tokloop::json_finite_or_null(tpu_vs_gpu_dec_j_delta_pct, "%.3f").c_str(),
        temp_pre_c, temp_post_c, temp_gpu_c, temp_tpu_c, temp_soc_c, overall_pass);
  } else {
    std::printf(
        "[%s] fs_live_adapter_bench mode=%s mock=%d driver=%s req=%u shape=%ux%ux%u "
        "direct_p50=%.2fus adapter_p50=%.2fus overhead=%.2f%% "
        "ts_deltas=%llu gpu_hw_us=%llu tpu_hw_us=%llu err=%.3e neg=%d deg_q8=%d deg_i8=%d coexec=%d "
        "overlap=%u/%u gpu_only_p95=%.2fus coexec_p95=%.2fus\n",
        overall_pass ? "PASS" : "FAIL",
        opt.mode.c_str(), opt.mock, vk_prof.driver_name, opt.requests,
        opt.m, opt.k, opt.n, dir_stats.p50_us, fs_stats.p50_us, overhead_pct,
        static_cast<unsigned long long>(vk_prof.gpu_timestamp_deltas),
        static_cast<unsigned long long>(vk_prof.gpu_hw_us),
        static_cast<unsigned long long>(coexec_tpu_hw_us),
        static_cast<double>(fs_max_err),
        neg_ctrl_pass, degraded_q8_ok, degraded_i8_ok, coexec_ok,
        coexec_overlap_requests, opt.requests,
        arm_gpu_only.lat.p95_us, arm_coexec_sim.lat.p95_us);
  }

  cleanup_abba();
  return overall_pass ? 0 : 1;
}
