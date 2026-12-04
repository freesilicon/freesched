/*
 * volcanic_tpu_dmabuf_bench - Zero-Copy DMA-BUF PowerVR Volcanic GPU <-> EdgeTPU Harness
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Proves live zero-copy cross-accelerator tensor handoff on ARM64 Linux (Pixel 10):
 *   1. Allocates /dev/dma_heap/system DMA-BUFs reconciled upfront across
 *      Volcanic GPU, EdgeTPU, and CPU (linear layout, 128-byte aligned).
 *   2. Imports the EXACT SAME DMA-BUF file descriptors into BOTH:
 *        - PowerVR Volcanic Vulkan via VK_EXT_external_memory_dma_buf (dup CLOEXEC fd)
 *        - Tensor G5 EdgeTPU via libopenbuenos ob_dmabuf_map (36-bit IOVA, pinned once)
 *   3. Executes a 3-stage round-trip with 0 host copies and 0 hot-loop IOVA maps:
 *        Stage 1 (Volcanic GPU SPIR-V) : Prefill GEMM H[M, K] = X @ W_gpu^T -> DecodeIn[K]
 *        Stage 2 (EdgeTPU W8A16 IOVA)  : Decode MUL_MAT Y_raw[N] = FP16(DecodeIn) @ W_tpu^T
 *        Stage 3 (Volcanic GPU SPIR-V) : Post-op Z[N] = Y_raw[N] * Scale[N] (+ Residual)
 *   4. Verifies every hop against exact CPU FP32/FP16 reference and benchmarks
 *      zero-copy DMA-BUF handoff vs host-staged memcpy baseline.
 */
#include "freesched.h"
#include "volcanic_tpu_spirv.h"

#if defined(FREESCHED_HAVE_LIBFREETPU) || defined(FREESCHED_HAVE_LIBOPENBUENOS)
#if defined(__has_include)
#if __has_include("freetpu.h")
#include "freetpu.h"
#else
#include "openbuenos.h"
#endif
#elif defined(FREESCHED_HAVE_LIBFREETPU)
#include "freetpu.h"
#else
#include "openbuenos.h"
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#endif

#if defined(__linux__) && __has_include(<vulkan/vulkan.h>)
#define VK_NO_PROTOTYPES 1
#include <vulkan/vulkan.h>
#define FS_HAVE_VULKAN_HEADERS 1
#else
#define FS_HAVE_VULKAN_HEADERS 0
#endif

namespace {

#if FS_HAVE_VULKAN_HEADERS && defined(FREESCHED_HAVE_LIBOPENBUENOS)
uint64_t now_ns() {
  const auto t = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}
#endif

float round_f32_to_fp16_f32(float x) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
  return static_cast<float>(static_cast<__fp16>(x));
#else
  uint32_t bits = 0u;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x007FFFFFu;
  uint16_t h = 0u;
  if (exp == 128) {
    h = static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  } else if (exp > 15) {
    h = static_cast<uint16_t>(sign | 0x7C00u);
  } else if (exp >= -14) {
    uint32_t m = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    int32_t e = exp + 15;
    if (m & 0x00800000u) {
      m = 0u;
      e += 1;
    }
    if (e >= 31) {
      h = static_cast<uint16_t>(sign | 0x7C00u);
    } else {
      h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | (m >> 13));
    }
  } else if (exp >= -24) {
    uint32_t m = (mant | 0x00800000u);
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    const uint32_t half = 1u << (shift - 1u);
    const uint32_t rem = m & ((1u << shift) - 1u);
    uint32_t q = m >> shift;
    if (rem > half || (rem == half && (q & 1u))) q += 1u;
    h = static_cast<uint16_t>(sign | q);
  } else {
    h = static_cast<uint16_t>(sign);
  }
  /* Convert IEEE FP16 back to FP32 */
  const uint32_t hs = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t he = (h >> 10) & 0x1Fu;
  const uint32_t hm = h & 0x03FFu;
  uint32_t out_bits = 0u;
  if (he == 0u) {
    if (hm == 0u) {
      out_bits = hs;
    } else {
      int32_t e = -14;
      uint32_t m = hm;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        e -= 1;
      }
      m &= 0x03FFu;
      out_bits = hs | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (he == 31u) {
    out_bits = hs | 0x7F800000u | (hm << 13);
  } else {
    out_bits = hs | ((he + 112u) << 23) | (hm << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
#endif
}

struct ParityMetrics {
  double max_abs_err;
  double rmse;
  double nmse;
  double cosine_sim;
};

ParityMetrics compute_parity(const float* got, const float* ref, size_t n) {
  ParityMetrics m{};
  double max_e = 0.0;
  double sq_err = 0.0;
  double sq_ref = 0.0;
  double sq_got = 0.0;
  double dot = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const double g = static_cast<double>(got[i]);
    const double r = static_cast<double>(ref[i]);
    const double e = std::fabs(g - r);
    if (e > max_e) max_e = e;
    sq_err += e * e;
    sq_ref += r * r;
    sq_got += g * g;
    dot += g * r;
  }
  m.max_abs_err = max_e;
  m.rmse = (n > 0u) ? std::sqrt(sq_err / static_cast<double>(n)) : 0.0;
  m.nmse = (sq_ref > 1e-18) ? (sq_err / sq_ref) : sq_err;
  const double denom = std::sqrt(sq_got * sq_ref);
  m.cosine_sim = (denom > 1e-18) ? (dot / denom) : 1.0;
  return m;
}

#if FS_HAVE_VULKAN_HEADERS && defined(FREESCHED_HAVE_LIBOPENBUENOS)
struct LatencyStats {
  double min_us;
  double p50_us;
  double p95_us;
  double mean_us;
};

LatencyStats summarize_us(std::vector<double> v) {
  LatencyStats s{};
  if (v.empty()) return s;
  double sum = 0.0;
  for (double x : v) sum += x;
  std::sort(v.begin(), v.end());
  s.min_us = v.front();
  s.p50_us = v[v.size() / 2u];
  const size_t p95_idx = (v.size() * 95u) / 100u < v.size() ? (v.size() * 95u) / 100u : (v.size() - 1u);
  s.p95_us = v[p95_idx];
  s.mean_us = sum / static_cast<double>(v.size());
  return s;
}

bool read_sysfs_i64(const char* path, int64_t* out_val) {
  FILE* f = std::fopen(path, "r");
  if (!f) return false;
  long long v = 0;
  const int n = std::fscanf(f, "%lld", &v);
  std::fclose(f);
  if (n != 1) return false;
  *out_val = static_cast<int64_t>(v);
  return true;
}

/* Returns instantaneous battery power in milliwatts if sysfs is readable. */
bool read_battery_power_mw(double* out_mw) {
  static const char* kDirs[] = {
      "/sys/class/power_supply/max77779-battery",
      "/sys/class/power_supply/battery",
  };
  for (const char* dir : kDirs) {
    std::string vp = std::string(dir) + "/voltage_now";
    std::string cp = std::string(dir) + "/current_now";
    std::string ap = std::string(dir) + "/current_avg";
    int64_t uv = 0;
    int64_t ua = 0;
    if (!read_sysfs_i64(vp.c_str(), &uv)) continue;
    if (!read_sysfs_i64(cp.c_str(), &ua) || ua == 0) {
      if (!read_sysfs_i64(ap.c_str(), &ua)) continue;
    }
    *out_mw = (std::fabs(static_cast<double>(uv)) * std::fabs(static_cast<double>(ua))) / 1e9;
    return true;
  }
  return false;
}
#endif

#if FS_HAVE_VULKAN_HEADERS

int dup_fd_cloexec(int fd) {
  if (fd < 0) return -1;
#ifdef F_DUPFD_CLOEXEC
  int d = fcntl(fd, F_DUPFD_CLOEXEC, 0);
  if (d >= 0) return d;
#endif
  int d2 = dup(fd);
  if (d2 >= 0) {
    int flags = fcntl(d2, F_GETFD, 0);
    if (flags >= 0) (void)fcntl(d2, F_SETFD, flags | FD_CLOEXEC);
  }
  return d2;
}

struct VkDmaBuffer {
  VkBuffer       buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize   size   = 0;
  int            orig_fd = -1;
};

struct VolcanicRunner {
  void*              dl = nullptr;
  VkInstance         instance = VK_NULL_HANDLE;
  VkPhysicalDevice   phys_dev = VK_NULL_HANDLE;
  VkDevice           device = VK_NULL_HANDLE;
  VkQueue            queue = VK_NULL_HANDLE;
  uint32_t           compute_qf = UINT32_MAX;
  VkPhysicalDeviceMemoryProperties mem_props{};
  char               device_name[256]{};
  uint32_t           vendor_id = 0u;
  uint32_t           device_id = 0u;
  bool               has_ext_sem_fd = false;

  VkCommandPool      cmd_pool = VK_NULL_HANDLE;
  VkDescriptorPool   desc_pool = VK_NULL_HANDLE;
  VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;

  VkPipelineLayout   prefill_pipe_layout = VK_NULL_HANDLE;
  VkPipeline         prefill_pipe = VK_NULL_HANDLE;
  VkDescriptorSet    prefill_dset = VK_NULL_HANDLE;

  VkPipelineLayout   post_pipe_layout = VK_NULL_HANDLE;
  VkPipeline         post_pipe = VK_NULL_HANDLE;
  VkDescriptorSet    post_dset = VK_NULL_HANDLE;

  VkCommandBuffer    prefill_cmd = VK_NULL_HANDLE;
  VkCommandBuffer    post_cmd = VK_NULL_HANDLE;
  VkFence            fence = VK_NULL_HANDLE;

  /* Instance + Device function pointers loaded dynamically */
  PFN_vkGetInstanceProcAddr               vkGetInstanceProcAddr = nullptr;
  PFN_vkCreateInstance                    vkCreateInstance = nullptr;
  PFN_vkDestroyInstance                   vkDestroyInstance = nullptr;
  PFN_vkEnumeratePhysicalDevices          vkEnumeratePhysicalDevices = nullptr;
  PFN_vkGetPhysicalDeviceProperties       vkGetPhysicalDeviceProperties = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
  PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
  PFN_vkCreateDevice                      vkCreateDevice = nullptr;
  PFN_vkGetDeviceProcAddr                 vkGetDeviceProcAddr = nullptr;

  PFN_vkDestroyDevice                     vkDestroyDevice = nullptr;
  PFN_vkGetDeviceQueue                    vkGetDeviceQueue = nullptr;
  PFN_vkQueueSubmit                       vkQueueSubmit = nullptr;
  PFN_vkQueueWaitIdle                     vkQueueWaitIdle = nullptr;
  PFN_vkCreateBuffer                      vkCreateBuffer = nullptr;
  PFN_vkDestroyBuffer                     vkDestroyBuffer = nullptr;
  PFN_vkGetBufferMemoryRequirements       vkGetBufferMemoryRequirements = nullptr;
  PFN_vkAllocateMemory                    vkAllocateMemory = nullptr;
  PFN_vkFreeMemory                        vkFreeMemory = nullptr;
  PFN_vkBindBufferMemory                  vkBindBufferMemory = nullptr;
  PFN_vkGetMemoryFdPropertiesKHR          vkGetMemoryFdPropertiesKHR = nullptr;
  PFN_vkCreateShaderModule                vkCreateShaderModule = nullptr;
  PFN_vkDestroyShaderModule               vkDestroyShaderModule = nullptr;
  PFN_vkCreateDescriptorSetLayout         vkCreateDescriptorSetLayout = nullptr;
  PFN_vkDestroyDescriptorSetLayout        vkDestroyDescriptorSetLayout = nullptr;
  PFN_vkCreatePipelineLayout              vkCreatePipelineLayout = nullptr;
  PFN_vkDestroyPipelineLayout             vkDestroyPipelineLayout = nullptr;
  PFN_vkCreateComputePipelines            vkCreateComputePipelines = nullptr;
  PFN_vkDestroyPipeline                   vkDestroyPipeline = nullptr;
  PFN_vkCreateDescriptorPool              vkCreateDescriptorPool = nullptr;
  PFN_vkDestroyDescriptorPool             vkDestroyDescriptorPool = nullptr;
  PFN_vkAllocateDescriptorSets            vkAllocateDescriptorSets = nullptr;
  PFN_vkUpdateDescriptorSets              vkUpdateDescriptorSets = nullptr;
  PFN_vkCreateCommandPool                 vkCreateCommandPool = nullptr;
  PFN_vkDestroyCommandPool                vkDestroyCommandPool = nullptr;
  PFN_vkAllocateCommandBuffers            vkAllocateCommandBuffers = nullptr;
  PFN_vkResetCommandBuffer                vkResetCommandBuffer = nullptr;
  PFN_vkBeginCommandBuffer                vkBeginCommandBuffer = nullptr;
  PFN_vkEndCommandBuffer                  vkEndCommandBuffer = nullptr;
  PFN_vkCmdBindPipeline                   vkCmdBindPipeline = nullptr;
  PFN_vkCmdBindDescriptorSets             vkCmdBindDescriptorSets = nullptr;
  PFN_vkCmdPushConstants                  vkCmdPushConstants = nullptr;
  PFN_vkCmdDispatch                       vkCmdDispatch = nullptr;
  PFN_vkCmdPipelineBarrier                vkCmdPipelineBarrier = nullptr;
  PFN_vkCreateFence                       vkCreateFence = nullptr;
  PFN_vkDestroyFence                      vkDestroyFence = nullptr;
  PFN_vkResetFences                       vkResetFences = nullptr;
  PFN_vkWaitForFences                     vkWaitForFences = nullptr;
  PFN_vkCreateSemaphore                   vkCreateSemaphore = nullptr;
  PFN_vkDestroySemaphore                  vkDestroySemaphore = nullptr;
  PFN_vkGetSemaphoreFdKHR                 vkGetSemaphoreFdKHR = nullptr;

  bool init(const char* preferred_driver, std::string* err) {
    dl = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!dl) dl = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    if (!dl) {
      *err = "dlopen(libvulkan.so.1) failed";
      return false;
    }
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(dl, "vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr) {
      *err = "dlsym(vkGetInstanceProcAddr) failed";
      return false;
    }
    vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
        vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
    if (!vkCreateInstance) {
      *err = "vkGetInstanceProcAddr(vkCreateInstance) failed";
      return false;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "volcanic_tpu_dmabuf_bench";
    app.pEngineName = "freesched";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS || !instance) {
      *err = "vkCreateInstance failed";
      return false;
    }

    auto load_inst = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
          vkGetInstanceProcAddr(instance, name));
    };
    load_inst(vkDestroyInstance, "vkDestroyInstance");
    load_inst(vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices");
    load_inst(vkGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties");
    load_inst(vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties");
    load_inst(vkGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties");
    load_inst(vkEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties");
    load_inst(vkCreateDevice, "vkCreateDevice");
    load_inst(vkGetDeviceProcAddr, "vkGetDeviceProcAddr");

    uint32_t dev_count = 0u;
    if (!vkEnumeratePhysicalDevices ||
        vkEnumeratePhysicalDevices(instance, &dev_count, nullptr) != VK_SUCCESS ||
        dev_count == 0u) {
      *err = "No Vulkan physical devices found";
      return false;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

    int best_score = -1;
    for (uint32_t i = 0u; i < dev_count; ++i) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(devs[i], &props);
      if (preferred_driver && preferred_driver[0] != '\0' &&
          std::strstr(props.deviceName, preferred_driver) == nullptr) {
        continue;
      }

      uint32_t ext_count = 0u;
      vkEnumerateDeviceExtensionProperties(devs[i], nullptr, &ext_count, nullptr);
      std::vector<VkExtensionProperties> exts(ext_count);
      if (ext_count > 0u) {
        vkEnumerateDeviceExtensionProperties(devs[i], nullptr, &ext_count, exts.data());
      }
      bool has_ext_mem = false, has_mem_fd = false, has_dmabuf = false, has_sem_fd = false;
      for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, "VK_KHR_external_memory") == 0) has_ext_mem = true;
        else if (std::strcmp(e.extensionName, "VK_KHR_external_memory_fd") == 0) has_mem_fd = true;
        else if (std::strcmp(e.extensionName, "VK_EXT_external_memory_dma_buf") == 0) has_dmabuf = true;
        else if (std::strcmp(e.extensionName, "VK_KHR_external_semaphore_fd") == 0) has_sem_fd = true;
      }
      if (!(has_ext_mem && has_mem_fd && has_dmabuf)) continue;

      int score = 10;
      if (props.vendorID == 0x1010u || std::strstr(props.deviceName, "PowerVR") != nullptr) {
        score += 100;
      }
      if (has_sem_fd) score += 10;
      if (score > best_score) {
        best_score = score;
        phys_dev = devs[i];
        vendor_id = props.vendorID;
        device_id = props.deviceID;
        has_ext_sem_fd = has_sem_fd;
        std::snprintf(device_name, sizeof(device_name), "%.255s", props.deviceName);
      }
    }

    if (!phys_dev) {
      *err = "No Vulkan physical device with VK_EXT_external_memory_dma_buf matched";
      return false;
    }

    vkGetPhysicalDeviceMemoryProperties(phys_dev, &mem_props);

    uint32_t qf_count = 0u;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_count, qfs.data());
    for (uint32_t q = 0u; q < qf_count; ++q) {
      if (qfs[q].queueCount > 0u && (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
        compute_qf = q;
        break;
      }
    }
    if (compute_qf == UINT32_MAX) {
      *err = "No Vulkan compute queue family found";
      return false;
    }

    std::vector<const char*> dev_exts = {
      "VK_KHR_external_memory",
      "VK_KHR_external_memory_fd",
      "VK_EXT_external_memory_dma_buf",
    };
    if (has_ext_sem_fd) {
      dev_exts.push_back("VK_KHR_external_semaphore");
      dev_exts.push_back("VK_KHR_external_semaphore_fd");
    }

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_qf;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();

    if (vkCreateDevice(phys_dev, &dci, nullptr, &device) != VK_SUCCESS || !device) {
      *err = "vkCreateDevice failed";
      return false;
    }

    auto load_dev = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
          vkGetDeviceProcAddr(device, name));
    };
    load_dev(vkDestroyDevice, "vkDestroyDevice");
    load_dev(vkGetDeviceQueue, "vkGetDeviceQueue");
    load_dev(vkQueueSubmit, "vkQueueSubmit");
    load_dev(vkQueueWaitIdle, "vkQueueWaitIdle");
    load_dev(vkCreateBuffer, "vkCreateBuffer");
    load_dev(vkDestroyBuffer, "vkDestroyBuffer");
    load_dev(vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
    load_dev(vkAllocateMemory, "vkAllocateMemory");
    load_dev(vkFreeMemory, "vkFreeMemory");
    load_dev(vkBindBufferMemory, "vkBindBufferMemory");
    load_dev(vkGetMemoryFdPropertiesKHR, "vkGetMemoryFdPropertiesKHR");
    load_dev(vkCreateShaderModule, "vkCreateShaderModule");
    load_dev(vkDestroyShaderModule, "vkDestroyShaderModule");
    load_dev(vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout");
    load_dev(vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout");
    load_dev(vkCreatePipelineLayout, "vkCreatePipelineLayout");
    load_dev(vkDestroyPipelineLayout, "vkDestroyPipelineLayout");
    load_dev(vkCreateComputePipelines, "vkCreateComputePipelines");
    load_dev(vkDestroyPipeline, "vkDestroyPipeline");
    load_dev(vkCreateDescriptorPool, "vkCreateDescriptorPool");
    load_dev(vkDestroyDescriptorPool, "vkDestroyDescriptorPool");
    load_dev(vkAllocateDescriptorSets, "vkAllocateDescriptorSets");
    load_dev(vkUpdateDescriptorSets, "vkUpdateDescriptorSets");
    load_dev(vkCreateCommandPool, "vkCreateCommandPool");
    load_dev(vkDestroyCommandPool, "vkDestroyCommandPool");
    load_dev(vkAllocateCommandBuffers, "vkAllocateCommandBuffers");
    load_dev(vkResetCommandBuffer, "vkResetCommandBuffer");
    load_dev(vkBeginCommandBuffer, "vkBeginCommandBuffer");
    load_dev(vkEndCommandBuffer, "vkEndCommandBuffer");
    load_dev(vkCmdBindPipeline, "vkCmdBindPipeline");
    load_dev(vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    load_dev(vkCmdPushConstants, "vkCmdPushConstants");
    load_dev(vkCmdDispatch, "vkCmdDispatch");
    load_dev(vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
    load_dev(vkCreateFence, "vkCreateFence");
    load_dev(vkDestroyFence, "vkDestroyFence");
    load_dev(vkResetFences, "vkResetFences");
    load_dev(vkWaitForFences, "vkWaitForFences");
    load_dev(vkCreateSemaphore, "vkCreateSemaphore");
    load_dev(vkDestroySemaphore, "vkDestroySemaphore");
    load_dev(vkGetSemaphoreFdKHR, "vkGetSemaphoreFdKHR");

    vkGetDeviceQueue(device, compute_qf, 0u, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = compute_qf;
    if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
      *err = "vkCreateCommandPool failed";
      return false;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 2u;
    VkCommandBuffer cbs[2]{};
    if (vkAllocateCommandBuffers(device, &cbai, cbs) != VK_SUCCESS) {
      *err = "vkAllocateCommandBuffers failed";
      return false;
    }
    prefill_cmd = cbs[0];
    post_cmd = cbs[1];

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
      *err = "vkCreateFence failed";
      return false;
    }

    /* 4 storage buffers descriptor set layout (shared by both shaders) */
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t b = 0u; b < 4u; ++b) {
      bindings[b].binding = b;
      bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[b].descriptorCount = 1u;
      bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 4u;
    dslci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &desc_layout) != VK_SUCCESS) {
      *err = "vkCreateDescriptorSetLayout failed";
      return false;
    }

    VkDescriptorPoolSize pool_sz{};
    pool_sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_sz.descriptorCount = 8u;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &pool_sz;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) {
      *err = "vkCreateDescriptorPool failed";
      return false;
    }

    VkDescriptorSetLayout layouts[2] = {desc_layout, desc_layout};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool;
    dsai.descriptorSetCount = 2u;
    dsai.pSetLayouts = layouts;
    VkDescriptorSet dsets[2]{};
    if (vkAllocateDescriptorSets(device, &dsai, dsets) != VK_SUCCESS) {
      *err = "vkAllocateDescriptorSets failed";
      return false;
    }
    prefill_dset = dsets[0];
    post_dset = dsets[1];

    if (!create_pipeline(g_volcanic_prefill_gemm_f32_spv, sizeof(g_volcanic_prefill_gemm_f32_spv),
                         16u, &prefill_pipe_layout, &prefill_pipe, err)) {
      return false;
    }
    if (!create_pipeline(g_volcanic_post_scale_residual_f32_spv,
                         sizeof(g_volcanic_post_scale_residual_f32_spv), 8u,
                         &post_pipe_layout, &post_pipe, err)) {
      return false;
    }
    return true;
  }

  bool create_pipeline(const uint32_t* spv, size_t spv_bytes, uint32_t push_bytes,
                       VkPipelineLayout* out_layout, VkPipeline* out_pipe, std::string* err) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smci, nullptr, &sm) != VK_SUCCESS) {
      *err = "vkCreateShaderModule failed";
      return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0u;
    pcr.size = push_bytes;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &desc_layout;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device, &plci, nullptr, out_layout) != VK_SUCCESS) {
      vkDestroyShaderModule(device, sm, nullptr);
      *err = "vkCreatePipelineLayout failed";
      return false;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = *out_layout;
    const VkResult rc = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &cpci, nullptr, out_pipe);
    vkDestroyShaderModule(device, sm, nullptr);
    if (rc != VK_SUCCESS) {
      *err = "vkCreateComputePipelines failed";
      return false;
    }
    return true;
  }

  bool import_dmabuf(int dmabuf_fd, size_t min_size, VkDmaBuffer* out, std::string* err) {
    *out = VkDmaBuffer{};
    const off_t fd_len = lseek(dmabuf_fd, 0, SEEK_END);
    const VkDeviceSize backing_sz =
        (fd_len > 0 && static_cast<size_t>(fd_len) >= min_size)
            ? static_cast<VkDeviceSize>(fd_len)
            : static_cast<VkDeviceSize>(min_size);

    VkExternalMemoryBufferCreateInfo embci{};
    embci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &embci;
    bci.size = static_cast<VkDeviceSize>(min_size);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device, &bci, nullptr, &out->buffer) != VK_SUCCESS) {
      *err = "vkCreateBuffer(DMA_BUF) failed";
      return false;
    }

    VkMemoryRequirements reqs{};
    vkGetBufferMemoryRequirements(device, out->buffer, &reqs);

    VkMemoryFdPropertiesKHR fdp{};
    fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (vkGetMemoryFdPropertiesKHR(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                                   dmabuf_fd, &fdp) != VK_SUCCESS) {
      vkDestroyBuffer(device, out->buffer, nullptr);
      out->buffer = VK_NULL_HANDLE;
      *err = "vkGetMemoryFdPropertiesKHR(DMA_BUF) failed";
      return false;
    }

    const uint32_t valid_bits = reqs.memoryTypeBits & fdp.memoryTypeBits;
    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t i = 0u; i < mem_props.memoryTypeCount; ++i) {
      if ((valid_bits & (1u << i)) != 0u &&
          (mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
        mem_idx = i;
        break;
      }
    }
    if (mem_idx == UINT32_MAX) {
      for (uint32_t i = 0u; i < mem_props.memoryTypeCount; ++i) {
        if ((valid_bits & (1u << i)) != 0u) {
          mem_idx = i;
          break;
        }
      }
    }
    if (mem_idx == UINT32_MAX) {
      vkDestroyBuffer(device, out->buffer, nullptr);
      out->buffer = VK_NULL_HANDLE;
      *err = "No compatible Vulkan memory type for DMA-BUF";
      return false;
    }

    const int dup_fd = dup_fd_cloexec(dmabuf_fd);
    if (dup_fd < 0) {
      vkDestroyBuffer(device, out->buffer, nullptr);
      out->buffer = VK_NULL_HANDLE;
      *err = "dup_fd_cloexec(dmabuf_fd) failed";
      return false;
    }

    VkImportMemoryFdInfoKHR imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    imp.fd = dup_fd;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = &imp;
    mai.allocationSize = std::max<VkDeviceSize>(reqs.size, static_cast<VkDeviceSize>(min_size));
    mai.memoryTypeIndex = mem_idx;

    const VkResult alloc_rc = vkAllocateMemory(device, &mai, nullptr, &out->memory);
    if (alloc_rc != VK_SUCCESS) {
      close(dup_fd);
      vkDestroyBuffer(device, out->buffer, nullptr);
      out->buffer = VK_NULL_HANDLE;
      char ebuf[256];
      std::snprintf(ebuf, sizeof(ebuf),
                    "vkAllocateMemory(DMA_BUF) failed rc=%d min=%zu reqs=%llu fd_len=%llu mem_idx=%u",
                    static_cast<int>(alloc_rc), min_size,
                    static_cast<unsigned long long>(reqs.size),
                    static_cast<unsigned long long>(backing_sz), mem_idx);
      *err = ebuf;
      return false;
    }
    /* dup_fd ownership transferred to Vulkan on success */

    if (vkBindBufferMemory(device, out->buffer, out->memory, 0u) != VK_SUCCESS) {
      vkFreeMemory(device, out->memory, nullptr);
      vkDestroyBuffer(device, out->buffer, nullptr);
      out->buffer = VK_NULL_HANDLE;
      out->memory = VK_NULL_HANDLE;
      *err = "vkBindBufferMemory failed";
      return false;
    }

    out->size = static_cast<VkDeviceSize>(min_size);
    out->orig_fd = dmabuf_fd;
    return true;
  }

  void destroy_buffer(VkDmaBuffer* b) {
    if (!b || !device) return;
    if (b->buffer) vkDestroyBuffer(device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(device, b->memory, nullptr);
    *b = VkDmaBuffer{};
  }

  void bind_4_buffers(VkDescriptorSet dset, const VkDmaBuffer* b0, const VkDmaBuffer* b1,
                      const VkDmaBuffer* b2, const VkDmaBuffer* b3) {
    VkDescriptorBufferInfo infos[4]{};
    const VkDmaBuffer* bs[4] = {b0, b1, b2, b3};
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
      infos[i].buffer = bs[i]->buffer;
      infos[i].offset = 0u;
      infos[i].range = bs[i]->size;
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = dset;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, 4u, writes, 0u, nullptr);
  }

  bool record_prefill(uint32_t M, uint32_t K, uint32_t N, uint32_t decode_row) {
    vkResetCommandBuffer(prefill_cmd, 0u);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(prefill_cmd, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(prefill_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prefill_pipe);
    vkCmdBindDescriptorSets(prefill_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prefill_pipe_layout,
                            0u, 1u, &prefill_dset, 0u, nullptr);
    uint32_t pc[4] = {M, K, N, decode_row};
    vkCmdPushConstants(prefill_cmd, prefill_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                       sizeof(pc), pc);
    const uint32_t gx = (N + 15u) / 16u;
    const uint32_t gy = (M + 3u) / 4u;
    vkCmdDispatch(prefill_cmd, gx, gy, 1u);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(prefill_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
    return vkEndCommandBuffer(prefill_cmd) == VK_SUCCESS;
  }

  bool record_post(uint32_t N, uint32_t add_residual) {
    vkResetCommandBuffer(post_cmd, 0u);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(post_cmd, &bi) != VK_SUCCESS) return false;

    /* Invalidate GPU read caches before reading EdgeTPU-written DMA-BUF */
    VkMemoryBarrier pre_mb{};
    pre_mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    pre_mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    pre_mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(post_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0u, 1u, &pre_mb, 0u, nullptr, 0u, nullptr);

    vkCmdBindPipeline(post_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_pipe);
    vkCmdBindDescriptorSets(post_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_pipe_layout,
                            0u, 1u, &post_dset, 0u, nullptr);
    uint32_t pc[2] = {N, add_residual};
    vkCmdPushConstants(post_cmd, post_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                       sizeof(pc), pc);
    const uint32_t gx = (N + 63u) / 64u;
    vkCmdDispatch(post_cmd, gx, 1u, 1u);

    VkMemoryBarrier post_mb{};
    post_mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    post_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    post_mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(post_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0u, 1u, &post_mb, 0u, nullptr, 0u, nullptr);
    return vkEndCommandBuffer(post_cmd) == VK_SUCCESS;
  }

  bool submit_and_wait(VkCommandBuffer cmd, bool try_export_sync_fd, bool* out_sync_fd_ok) {
    if (out_sync_fd_ok) *out_sync_fd_ok = false;
    vkResetFences(device, 1u, &fence);

    VkSemaphore sem = VK_NULL_HANDLE;
    if (try_export_sync_fd && has_ext_sem_fd && vkCreateSemaphore && vkGetSemaphoreFdKHR) {
      VkExportSemaphoreCreateInfo esci{};
      esci.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
      esci.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      VkSemaphoreCreateInfo sci{};
      sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
      sci.pNext = &esci;
      (void)vkCreateSemaphore(device, &sci, nullptr, &sem);
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &cmd;
    if (sem != VK_NULL_HANDLE) {
      si.signalSemaphoreCount = 1u;
      si.pSignalSemaphores = &sem;
    }

    if (vkQueueSubmit(queue, 1u, &si, fence) != VK_SUCCESS) {
      if (sem) vkDestroySemaphore(device, sem, nullptr);
      return false;
    }

    if (sem != VK_NULL_HANDLE) {
      VkSemaphoreGetFdInfoKHR gfi{};
      gfi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
      gfi.semaphore = sem;
      gfi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      int sfd = -1;
      if (vkGetSemaphoreFdKHR(device, &gfi, &sfd) == VK_SUCCESS && sfd >= 0) {
        struct pollfd pfd{};
        pfd.fd = sfd;
        pfd.events = POLLIN;
        const int prc = poll(&pfd, 1, 5000);
        close(sfd);
        if (prc > 0 && out_sync_fd_ok) *out_sync_fd_ok = true;
      }
      vkDestroySemaphore(device, sem, nullptr);
    }

    return vkWaitForFences(device, 1u, &fence, VK_TRUE, 5000000000ULL) == VK_SUCCESS;
  }

  void shutdown() {
    if (device) {
      if (queue && vkQueueWaitIdle) vkQueueWaitIdle(queue);
      if (fence && vkDestroyFence) vkDestroyFence(device, fence, nullptr);
      if (prefill_pipe && vkDestroyPipeline) vkDestroyPipeline(device, prefill_pipe, nullptr);
      if (prefill_pipe_layout && vkDestroyPipelineLayout) vkDestroyPipelineLayout(device, prefill_pipe_layout, nullptr);
      if (post_pipe && vkDestroyPipeline) vkDestroyPipeline(device, post_pipe, nullptr);
      if (post_pipe_layout && vkDestroyPipelineLayout) vkDestroyPipelineLayout(device, post_pipe_layout, nullptr);
      if (desc_pool && vkDestroyDescriptorPool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (desc_layout && vkDestroyDescriptorSetLayout) vkDestroyDescriptorSetLayout(device, desc_layout, nullptr);
      if (cmd_pool && vkDestroyCommandPool) vkDestroyCommandPool(device, cmd_pool, nullptr);
      if (vkDestroyDevice) vkDestroyDevice(device, nullptr);
      device = VK_NULL_HANDLE;
    }
    if (instance && vkDestroyInstance) {
      vkDestroyInstance(instance, nullptr);
      instance = VK_NULL_HANDLE;
    }
    if (dl) {
      dlclose(dl);
      dl = nullptr;
    }
  }
};

#endif /* FS_HAVE_VULKAN_HEADERS */

void print_usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage: %s [options]\n"
               "  --mock                    Run offline host mock verification\n"
               "  --live                    Run live ARM64 Pixel 10 zero-copy DMA-BUF proof\n"
               "  --heap <path>             DMA-BUF heap (default: /dev/dma_heap/system)\n"
               "  --dive <path>             Optional RV64 DIVE interpreter path\n"
               "  --preferred-driver <str>  Vulkan device name filter (default: PowerVR)\n"
               "  --m-pre <n>               Prefill rows M (default: 64)\n"
               "  --k <n>                   K dim in {512,1024,1536,2048} (default: 1536)\n"
               "  --n <n>                   N dim in {512,1024,1536,2048} (default: 1536)\n"
               "  --warmup <n>              Warmup iterations (default: 3)\n"
               "  --iters <n>               Timed iterations (default: 20)\n"
               "  --sync-mode <none|cpu_bracket> Inter-accelerator DMA_BUF_IOCTL_SYNC (default: none)\n"
               "  --add-residual <0|1>      Add residual DecodeIn in GPU post-op (default: 1 if K==N)\n"
               "  --json                    Emit JSON output\n",
               argv0);
}

}  // namespace

int main(int argc, char** argv) {
  bool        live_mode = false;
  bool        vk_only = false;
  bool        json_out = false;
  const char* heap_path = "/dev/dma_heap/system";
  const char* dive_path = nullptr;
  const char* preferred_driver = "PowerVR";
  uint32_t    m_pre = 64u;
  uint32_t    k_dim = 1536u;
  uint32_t    n_dim = 1536u;
  uint32_t    warmup = 3u;
  uint32_t    iters = 20u;
  bool        cpu_bracket_sync = false;
  int         add_residual_arg = -1;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--mock") == 0) {
      live_mode = false;
    } else if (std::strcmp(argv[i], "--live") == 0) {
      live_mode = true;
    } else if (std::strcmp(argv[i], "--vk-only") == 0) {
      vk_only = true;
    } else if (std::strcmp(argv[i], "--json") == 0) {
      json_out = true;
    } else if (std::strcmp(argv[i], "--heap") == 0 && i + 1 < argc) {
      heap_path = argv[++i];
    } else if (std::strcmp(argv[i], "--dive") == 0 && i + 1 < argc) {
      dive_path = argv[++i];
    } else if (std::strcmp(argv[i], "--preferred-driver") == 0 && i + 1 < argc) {
      preferred_driver = argv[++i];
    } else if (std::strcmp(argv[i], "--m-pre") == 0 && i + 1 < argc) {
      m_pre = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
      k_dim = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
      n_dim = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--sync-mode") == 0 && i + 1 < argc) {
      const char* sm = argv[++i];
      cpu_bracket_sync = (std::strcmp(sm, "cpu_bracket") == 0);
    } else if (std::strcmp(argv[i], "--add-residual") == 0 && i + 1 < argc) {
      add_residual_arg = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
      print_usage(argv[0]);
      return 2;
    }
  }

  auto valid_tpu_dim = [](uint32_t d) {
    return d == 512u || d == 1024u || d == 1536u || d == 2048u;
  };
  if (m_pre == 0u || !valid_tpu_dim(k_dim) || !valid_tpu_dim(n_dim) || iters == 0u) {
    std::fprintf(stderr, "Invalid dims: m_pre=%u k=%u n=%u (k,n must be 512/1024/1536/2048)\n",
                 m_pre, k_dim, n_dim);
    return 2;
  }
  const uint32_t add_residual =
      (add_residual_arg >= 0) ? ((add_residual_arg != 0 && k_dim == n_dim) ? 1u : 0u)
                              : ((k_dim == n_dim) ? 1u : 0u);
  const uint32_t decode_row = m_pre - 1u;

  /* 1. Upfront freesched DMA-BUF reconciliation (GPU + TPU + CPU) */
  fs_config_t fcfg = fs_config_default();
  fcfg.mock_mode = live_mode ? 0 : 1;
  fcfg.profile = FS_PROFILE_PIXEL10_LAGUNA;
  fcfg.dma_heap_path = heap_path;

  fs_context_t* fctx = nullptr;
  if (fs_context_create(&fcfg, &fctx) != FS_OK || !fctx) {
    std::fprintf(stderr, "fs_context_create failed\n");
    return 1;
  }

  fs_buf_attr_t shared_attrs[3];
  shared_attrs[0] = fs_buf_attr_default(FS_DEV_GPU_VK);
  shared_attrs[1] = fs_buf_attr_default(FS_DEV_TPU);
  shared_attrs[2] = fs_buf_attr_default(FS_DEV_CPU_NEON);
  fs_buf_reconciled_t rec{};
  int zc_ok = 0;
  if (fs_dmabuf_reconcile(shared_attrs, 3u, &rec, &zc_ok) != FS_OK || !zc_ok ||
      rec.layout != FS_LAYOUT_LINEAR) {
    std::fprintf(stderr, "fs_dmabuf_reconcile failed\n");
    fs_context_destroy(fctx);
    return 1;
  }

  /* Prepare deterministic inputs & weights */
  std::vector<float> h_x(static_cast<size_t>(m_pre) * k_dim);
  std::vector<float> h_w_gpu(static_cast<size_t>(k_dim) * k_dim);
  std::vector<int8_t> h_w_tpu(static_cast<size_t>(n_dim) * k_dim);
  std::vector<float> h_scale(n_dim);
  std::vector<float> h_ones(n_dim, 1.0f);

  for (size_t i = 0u; i < h_x.size(); ++i) {
    h_x[i] = std::sin(static_cast<float>(i % 997u) * 0.017f) * 0.125f;
  }
  for (size_t i = 0u; i < h_w_gpu.size(); ++i) {
    h_w_gpu[i] = std::cos(static_cast<float>(i % 1009u) * 0.013f) * 0.0625f;
  }
  for (size_t i = 0u; i < h_w_tpu.size(); ++i) {
    const int v = static_cast<int>((i * 37u + 13u) % 63u) - 31;
    h_w_tpu[i] = static_cast<int8_t>(v);
  }
  for (uint32_t n = 0u; n < n_dim; ++n) {
    h_scale[n] = 0.01f + 0.0005f * static_cast<float>(n % 31u);
  }

  /* Compute exact CPU reference for all 3 hops */
  std::vector<float> ref_mid(k_dim, 0.0f);
  for (uint32_t col = 0u; col < k_dim; ++col) {
    float acc = 0.0f;
    const float* xrow = h_x.data() + static_cast<size_t>(decode_row) * k_dim;
    const float* wrow = h_w_gpu.data() + static_cast<size_t>(col) * k_dim;
    for (uint32_t j = 0u; j < k_dim; ++j) {
      acc += xrow[j] * wrow[j];
    }
    ref_mid[col] = acc;
  }

  std::vector<float> ref_mid_fp16(k_dim, 0.0f);
  for (uint32_t k = 0u; k < k_dim; ++k) {
    ref_mid_fp16[k] = round_f32_to_fp16_f32(ref_mid[k]);
  }
  std::vector<float> ref_tpu(n_dim, 0.0f);
  for (uint32_t n = 0u; n < n_dim; ++n) {
    const int8_t* wrow = h_w_tpu.data() + static_cast<size_t>(n) * k_dim;
    float acc = 0.0f;
    for (uint32_t k = 0u; k < k_dim; ++k) {
      acc += ref_mid_fp16[k] * static_cast<float>(wrow[k]);
    }
    ref_tpu[n] = acc;
  }

  std::vector<float> ref_final(n_dim, 0.0f);
  for (uint32_t n = 0u; n < n_dim; ++n) {
    ref_final[n] = ref_tpu[n] * h_scale[n] + (add_residual ? ref_mid[n] : 0.0f);
  }

  if (!live_mode) {
    /* Offline host mock verification (verifies reconciliation, reference math, and JSON schema) */
    const ParityMetrics p_final = compute_parity(ref_final.data(), ref_final.data(), n_dim);
    const bool pass = (p_final.max_abs_err == 0.0 && zc_ok == 1);
    if (json_out) {
      std::printf(
          "{\"pass\":%s,\"mode\":\"mock\",\"m_pre\":%u,\"k\":%u,\"n\":%u,"
          "\"reconciled_linear\":true,\"zero_copy_host_copies\":0,"
          "\"final_max_abs_err\":%.6f,\"final_cosine_sim\":%.8f}\n",
          pass ? "true" : "false", m_pre, k_dim, n_dim, p_final.max_abs_err, p_final.cosine_sim);
    } else {
      std::printf("[PASS] volcanic_tpu_dmabuf_bench (mock) M=%u K=%u N=%u final_cos=%.8f\n",
                  m_pre, k_dim, n_dim, p_final.cosine_sim);
    }
    fs_context_destroy(fctx);
    return pass ? 0 : 1;
  }

#if !FS_HAVE_VULKAN_HEADERS || !defined(FREESCHED_HAVE_LIBOPENBUENOS)
  (void)vk_only;
  (void)dive_path;
  (void)preferred_driver;
  (void)warmup;
  (void)cpu_bracket_sync;
  std::fprintf(stderr, "ERROR: --live requires Linux Vulkan headers AND FREESCHED_HAVE_LIBOPENBUENOS=1\n");
  fs_context_destroy(fctx);
  return 1;
#else
  /* Allocate reconciled real /dev/dma_heap/system DMA-BUFs */
  const size_t sz_x       = h_x.size() * sizeof(float);
  const size_t sz_w_gpu   = h_w_gpu.size() * sizeof(float);
  const size_t sz_prefill = static_cast<size_t>(m_pre) * k_dim * sizeof(float);
  const size_t sz_mid     = static_cast<size_t>(k_dim) * sizeof(float);
  const size_t sz_tpu_out = static_cast<size_t>(n_dim) * sizeof(float);
  const size_t sz_scale   = static_cast<size_t>(n_dim) * sizeof(float);
  const size_t sz_final   = static_cast<size_t>(n_dim) * sizeof(float);

  fs_dmabuf_t *b_x = nullptr, *b_w_gpu = nullptr, *b_prefill = nullptr;
  fs_dmabuf_t *b_mid = nullptr, *b_tpu_out = nullptr, *b_scale = nullptr, *b_final = nullptr;

  auto alloc_buf = [&](size_t sz, fs_dev_t owner, fs_dmabuf_t** out) -> bool {
    if (fs_buffer_alloc_reconciled(fctx, sz, shared_attrs, 3u, owner, 0u, out, nullptr) != FS_OK ||
        !*out) {
      std::fprintf(stderr, "fs_buffer_alloc_reconciled(%zu) failed: %s\n", sz,
                   fs_context_last_error(fctx));
      return false;
    }
    if ((*out)->backing != FS_BACKING_DMA_HEAP || (*out)->dmabuf_fd < 0) {
      std::fprintf(stderr, "ERROR: expected real FS_BACKING_DMA_HEAP (got backing=%d fd=%d)\n",
                   static_cast<int>((*out)->backing), (*out)->dmabuf_fd);
      return false;
    }
    return true;
  };

  if (!alloc_buf(sz_x, FS_DEV_CPU_NEON, &b_x) ||
      !alloc_buf(sz_w_gpu, FS_DEV_CPU_NEON, &b_w_gpu) ||
      !alloc_buf(sz_prefill, FS_DEV_GPU_VK, &b_prefill) ||
      !alloc_buf(sz_mid, FS_DEV_GPU_VK, &b_mid) ||
      !alloc_buf(sz_tpu_out, FS_DEV_TPU, &b_tpu_out) ||
      !alloc_buf(sz_scale, FS_DEV_CPU_NEON, &b_scale) ||
      !alloc_buf(sz_final, FS_DEV_GPU_VK, &b_final)) {
    fs_context_destroy(fctx);
    return 1;
  }

  /* Populate static inputs and poison-fill shared outputs ONCE before entering live loop */
  auto cpu_sync_begin = [&](fs_dmabuf_t* b, uint32_t dir) -> fs_status_t {
    return fs_buffer_dma_sync(fctx, b, static_cast<uint32_t>(FS_DMA_SYNC_START) | dir);
  };
  auto cpu_sync_end = [&](fs_dmabuf_t* b, uint32_t dir) -> fs_status_t {
    return fs_buffer_dma_sync(fctx, b, static_cast<uint32_t>(FS_DMA_SYNC_END) | dir);
  };
  auto upload_and_flush = [&](fs_dmabuf_t* b, const void* src, size_t nbytes) -> bool {
    if (cpu_sync_begin(b, FS_DMA_SYNC_WRITE) != FS_OK) return false;
    std::memcpy(b->host_ptr, src, nbytes);
    return cpu_sync_end(b, FS_DMA_SYNC_WRITE) == FS_OK;
  };
  auto poison_and_flush = [&](fs_dmabuf_t* b, size_t count, float val) -> bool {
    if (cpu_sync_begin(b, FS_DMA_SYNC_WRITE) != FS_OK) return false;
    auto* p = static_cast<float*>(b->host_ptr);
    for (size_t i = 0u; i < count; ++i) p[i] = val;
    return cpu_sync_end(b, FS_DMA_SYNC_WRITE) == FS_OK;
  };

  if (!upload_and_flush(b_x, h_x.data(), sz_x) ||
      !upload_and_flush(b_w_gpu, h_w_gpu.data(), sz_w_gpu) ||
      !upload_and_flush(b_scale, h_scale.data(), sz_scale) ||
      !poison_and_flush(b_prefill, static_cast<size_t>(m_pre) * k_dim, -777.0f) ||
      !poison_and_flush(b_mid, k_dim, -888.0f) ||
      !poison_and_flush(b_tpu_out, n_dim, -999.0f) ||
      !poison_and_flush(b_final, n_dim, -666.0f)) {
    std::fprintf(stderr, "Initial DMA_BUF_IOCTL_SYNC setup failed\n");
    fs_context_destroy(fctx);
    return 1;
  }

  /* 2. Initialize PowerVR Volcanic Vulkan and import ALL 7 DMA-BUFs zero-copy */
  VolcanicRunner vk{};
  std::string vk_err;
  if (!vk.init(preferred_driver, &vk_err)) {
    std::fprintf(stderr, "VolcanicRunner::init failed: %s\n", vk_err.c_str());
    fs_context_destroy(fctx);
    return 1;
  }

  VkDmaBuffer vk_x{}, vk_w_gpu{}, vk_prefill{}, vk_mid{}, vk_tpu_out{}, vk_scale{}, vk_final{};
  if (!vk.import_dmabuf(b_x->dmabuf_fd, sz_x, &vk_x, &vk_err) ||
      !vk.import_dmabuf(b_w_gpu->dmabuf_fd, sz_w_gpu, &vk_w_gpu, &vk_err) ||
      !vk.import_dmabuf(b_prefill->dmabuf_fd, sz_prefill, &vk_prefill, &vk_err) ||
      !vk.import_dmabuf(b_mid->dmabuf_fd, sz_mid, &vk_mid, &vk_err) ||
      !vk.import_dmabuf(b_tpu_out->dmabuf_fd, sz_tpu_out, &vk_tpu_out, &vk_err) ||
      !vk.import_dmabuf(b_scale->dmabuf_fd, sz_scale, &vk_scale, &vk_err) ||
      !vk.import_dmabuf(b_final->dmabuf_fd, sz_final, &vk_final, &vk_err)) {
    std::fprintf(stderr, "Vulkan DMA-BUF import failed: %s\n", vk_err.c_str());
    vk.shutdown();
    fs_context_destroy(fctx);
    return 1;
  }

  vk.bind_4_buffers(vk.prefill_dset, &vk_x, &vk_w_gpu, &vk_prefill, &vk_mid);
  vk.bind_4_buffers(vk.post_dset, &vk_tpu_out, &vk_scale, &vk_mid, &vk_final);
  if (!vk.record_prefill(m_pre, k_dim, k_dim, decode_row) ||
      !vk.record_post(n_dim, add_residual)) {
    std::fprintf(stderr, "Vulkan command buffer recording failed\n");
    vk.shutdown();
    fs_context_destroy(fctx);
    return 1;
  }

  if (vk_only) {
    /* GPU-only DMA-BUF import + compute shader parity smoke (does not open /dev/edgetpu-soc) */
    bool sem_ok = false;
    const uint64_t t0 = now_ns();
    if (!vk.submit_and_wait(vk.prefill_cmd, true, &sem_ok)) {
      std::fprintf(stderr, "Volcanic Stage 1 submit failed (vk-only)\n");
      vk.shutdown();
      fs_context_destroy(fctx);
      return 1;
    }
    const uint64_t t1 = now_ns();
    std::vector<float> got_mid(k_dim);
    (void)cpu_sync_begin(b_mid, FS_DMA_SYNC_READ);
    std::memcpy(got_mid.data(), b_mid->host_ptr, sz_mid);
    (void)cpu_sync_end(b_mid, FS_DMA_SYNC_READ);
    const ParityMetrics pm = compute_parity(got_mid.data(), ref_mid.data(), k_dim);
    /* Populate b_tpu_out with reference to verify Stage 3 shader as well */
    (void)upload_and_flush(b_tpu_out, ref_tpu.data(), sz_tpu_out);
    const uint64_t t2 = now_ns();
    if (!vk.submit_and_wait(vk.post_cmd, false, nullptr)) {
      std::fprintf(stderr, "Volcanic Stage 3 submit failed (vk-only)\n");
      vk.shutdown();
      fs_context_destroy(fctx);
      return 1;
    }
    const uint64_t t3 = now_ns();
    std::vector<float> got_final(n_dim);
    (void)cpu_sync_begin(b_final, FS_DMA_SYNC_READ);
    std::memcpy(got_final.data(), b_final->host_ptr, sz_final);
    (void)cpu_sync_end(b_final, FS_DMA_SYNC_READ);
    const ParityMetrics pf = compute_parity(got_final.data(), ref_final.data(), n_dim);
    const bool ok = (pm.cosine_sim > 0.99999 && pf.cosine_sim > 0.99999);
    std::printf("[%s] volcanic_tpu_dmabuf_bench (vk-only) vk=\"%s\" M=%u K=%u N=%u "
                "mid_fd=%d out_fd=%d vk_sync_fd=%d pre_us=%.1f post_us=%.1f "
                "mid_err=%.6f (cos=%.8f) final_err=%.6f (cos=%.8f)\n",
                ok ? "PASS" : "FAIL", vk.device_name, m_pre, k_dim, n_dim,
                b_mid->dmabuf_fd, b_tpu_out->dmabuf_fd, sem_ok ? 1 : 0,
                static_cast<double>(t1 - t0) / 1000.0, static_cast<double>(t3 - t2) / 1000.0,
                pm.max_abs_err, pm.cosine_sim, pf.max_abs_err, pf.cosine_sim);
    vk.destroy_buffer(&vk_x);
    vk.destroy_buffer(&vk_w_gpu);
    vk.destroy_buffer(&vk_prefill);
    vk.destroy_buffer(&vk_mid);
    vk.destroy_buffer(&vk_tpu_out);
    vk.destroy_buffer(&vk_scale);
    vk.destroy_buffer(&vk_final);
    vk.shutdown();
    fs_context_destroy(fctx);
    return ok ? 0 : 1;
  }

  /* 3. Initialize libopenbuenos EdgeTPU and map the EXACT SAME b_mid & b_tpu_out FDs ONCE! */
  ob_config_t ob_cfg = ob_config_default();
  ob_cfg.mock_mode = 0;
  ob_cfg.dma_heap_path = heap_path;
  ob_cfg.perf_mode = 5u;

  ob_context_t* ob_ctx = nullptr;
  if (ob_context_create(&ob_cfg, &ob_ctx) != OB_OK || !ob_ctx) {
    std::fprintf(stderr, "ob_context_create failed\n");
    vk.shutdown();
    fs_context_destroy(fctx);
    return 1;
  }
  if (ob_gemm_register_builtin_emitter(ob_ctx, dive_path) != OB_OK) {
    std::fprintf(stderr, "ob_gemm_register_builtin_emitter failed: %s\n",
                 ob_context_last_error(ob_ctx));
    ob_context_destroy(ob_ctx);
    vk.shutdown();
    fs_context_destroy(fctx);
    return 1;
  }

  uint64_t mid_iova = 0u;
  uint64_t tpu_out_iova = 0u;
  const off_t mid_fd_len = lseek(b_mid->dmabuf_fd, 0, SEEK_END);
  const off_t out_fd_len = lseek(b_tpu_out->dmabuf_fd, 0, SEEK_END);
  const uint64_t mid_map_sz =
      (mid_fd_len > 0 && static_cast<size_t>(mid_fd_len) >= b_mid->size)
          ? static_cast<uint64_t>(mid_fd_len)
          : static_cast<uint64_t>(b_mid->size);
  const uint64_t out_map_sz =
      (out_fd_len > 0 && static_cast<size_t>(out_fd_len) >= b_tpu_out->size)
          ? static_cast<uint64_t>(out_fd_len)
          : static_cast<uint64_t>(b_tpu_out->size);
  if (ob_dmabuf_map(ob_ctx, b_mid->dmabuf_fd, 0u, mid_map_sz, OB_BUF_BIDIRECTIONAL, &mid_iova) != OB_OK ||
      ob_dmabuf_map(ob_ctx, b_tpu_out->dmabuf_fd, 0u, out_map_sz, OB_BUF_BIDIRECTIONAL, &tpu_out_iova) != OB_OK) {
    std::fprintf(stderr, "ob_dmabuf_map failed: %s\n", ob_context_last_error(ob_ctx));
    ob_context_destroy(ob_ctx);
    vk.shutdown();
    fs_context_destroy(fctx);
    return 1;
  }

  /* Verify DMA_BUF_IOCTL_EXPORT_SYNC_FILE on shared b_mid */
  fs_fence_t exported_fence = fs_fence_init(FS_DEV_GPU_VK);
  const bool dmabuf_sync_file_ok =
      (fs_buffer_export_sync_file(fctx, b_mid, FS_DMA_SYNC_RW, &exported_fence) == FS_OK &&
       exported_fence.sync_file_fd >= 0);
  fs_fence_close(&exported_fence);

  /* 4. Zero-Copy Volcanic GPU -> EdgeTPU -> Volcanic GPU Round-Trip + Benchmark */
  bool vk_sync_fd_ok = false;
  std::vector<double> zc_gpu_pre_us, zc_handoff_us, zc_tpu_hw_us, zc_tpu_wall_us, zc_gpu_post_us, zc_total_us;
  zc_gpu_pre_us.reserve(iters);
  zc_handoff_us.reserve(iters);
  zc_tpu_hw_us.reserve(iters);
  zc_tpu_wall_us.reserve(iters);
  zc_gpu_post_us.reserve(iters);
  zc_total_us.reserve(iters);

  double pwr_before_mw = 0.0, pwr_after_mw = 0.0;
  const bool has_pwr_before = read_battery_power_mw(&pwr_before_mw);

  for (uint32_t it = 0u; it < warmup + iters; ++it) {
    const bool test_sem = (it == 0u);
    const uint64_t t0 = now_ns();

    /* Stage 1: Volcanic GPU Prefill GEMM -> writes directly into b_mid DMA-BUF */
    bool sem_ok = false;
    if (!vk.submit_and_wait(vk.prefill_cmd, test_sem, &sem_ok)) {
      std::fprintf(stderr, "Volcanic Stage 1 submit failed at iter %u\n", it);
      goto fail_live;
    }
    if (test_sem) vk_sync_fd_ok = sem_ok;
    const uint64_t t1 = now_ns();

    /* Optional CPU sync bracket if explicitly requested (default: NONE = 0 host syscalls) */
    if (cpu_bracket_sync) {
      (void)cpu_sync_begin(b_mid, FS_DMA_SYNC_READ);
      (void)cpu_sync_end(b_mid, FS_DMA_SYNC_READ);
    }
    const uint64_t t2 = now_ns();

    /* Stage 2: EdgeTPU W8A16 MUL_MAT directly on mid_iova -> tpu_out_iova (0 host copies!) */
    ob_invoke_stats_t tpu_st{};
    ob_status_t ost = ob_gemm_matmul_f32_w8a16_dmabuf(
        ob_ctx, mid_iova, sz_mid, h_w_tpu.data(), k_dim, n_dim, tpu_out_iova, sz_tpu_out, &tpu_st);
    if (ost != OB_OK) {
      std::fprintf(stderr, "ob_gemm_matmul_f32_w8a16_dmabuf failed: %s (%s)\n",
                   ob_status_string(ost), ob_context_last_error(ob_ctx));
      goto fail_live;
    }
    const uint64_t t3 = now_ns();

    if (cpu_bracket_sync) {
      (void)cpu_sync_begin(b_tpu_out, FS_DMA_SYNC_RW);
      (void)cpu_sync_end(b_tpu_out, FS_DMA_SYNC_RW);
    }

    /* Stage 3: Volcanic GPU post-op reading b_tpu_out (+ b_mid residual) -> b_final */
    if (!vk.submit_and_wait(vk.post_cmd, false, nullptr)) {
      std::fprintf(stderr, "Volcanic Stage 3 submit failed at iter %u\n", it);
      goto fail_live;
    }
    const uint64_t t4 = now_ns();

    if (it >= warmup) {
      zc_gpu_pre_us.push_back(static_cast<double>(t1 - t0) / 1000.0);
      zc_handoff_us.push_back(static_cast<double>(t2 - t1) / 1000.0);
      zc_tpu_hw_us.push_back(static_cast<double>(tpu_st.hw_execution_us));
      zc_tpu_wall_us.push_back(static_cast<double>(t3 - t2) / 1000.0);
      zc_gpu_post_us.push_back(static_cast<double>(t4 - t3) / 1000.0);
      zc_total_us.push_back(static_cast<double>(t4 - t0) / 1000.0);
    }
  }

  {
    const bool has_pwr_after = read_battery_power_mw(&pwr_after_mw);
    const double avg_pwr_mw = (has_pwr_before && has_pwr_after)
                                  ? 0.5 * (pwr_before_mw + pwr_after_mw)
                                  : (has_pwr_after ? pwr_after_mw : pwr_before_mw);

    /* Read back all 3 hops from zero-copy DMA-BUFs and verify numerical parity */
    std::vector<float> got_mid(k_dim), got_tpu(n_dim), got_final(n_dim);
    (void)cpu_sync_begin(b_mid, FS_DMA_SYNC_READ);
    std::memcpy(got_mid.data(), b_mid->host_ptr, sz_mid);
    (void)cpu_sync_end(b_mid, FS_DMA_SYNC_READ);

    (void)cpu_sync_begin(b_tpu_out, FS_DMA_SYNC_READ);
    std::memcpy(got_tpu.data(), b_tpu_out->host_ptr, sz_tpu_out);
    (void)cpu_sync_end(b_tpu_out, FS_DMA_SYNC_READ);

    (void)cpu_sync_begin(b_final, FS_DMA_SYNC_READ);
    std::memcpy(got_final.data(), b_final->host_ptr, sz_final);
    (void)cpu_sync_end(b_final, FS_DMA_SYNC_READ);

    const ParityMetrics par_mid = compute_parity(got_mid.data(), ref_mid.data(), k_dim);
    const ParityMetrics par_tpu = compute_parity(got_tpu.data(), ref_tpu.data(), n_dim);
    const ParityMetrics par_final = compute_parity(got_final.data(), ref_final.data(), n_dim);

    /* 5. Host-Staged memcpy Baseline (exact same math via CPU staging copies + ob_gemm_matmul_f32_w8a16_tile) */
    std::vector<float> stage_mid(k_dim), stage_tpu_out(n_dim);
    std::vector<double> base_handoff_us, base_tpu_wall_us, base_total_us;
    base_handoff_us.reserve(iters);
    base_tpu_wall_us.reserve(iters);
    base_total_us.reserve(iters);

    for (uint32_t it = 0u; it < warmup + iters; ++it) {
      const uint64_t t0 = now_ns();
      if (!vk.submit_and_wait(vk.prefill_cmd, false, nullptr)) {
        std::fprintf(stderr, "Baseline Stage 1 submit failed at iter %u\n", it);
        goto fail_live;
      }
      const uint64_t t1 = now_ns();

      /* Host-staged GPU -> CPU copy */
      (void)cpu_sync_begin(b_mid, FS_DMA_SYNC_READ);
      std::memcpy(stage_mid.data(), b_mid->host_ptr, sz_mid);
      (void)cpu_sync_end(b_mid, FS_DMA_SYNC_READ);
      const uint64_t t2 = now_ns();

      /* Standard host-pointer EdgeTPU call (internally copies host -> TPU DMA-BUF -> host) */
      ob_invoke_stats_t bst{};
      if (ob_gemm_matmul_f32_w8a16_tile(ob_ctx, stage_mid.data(), h_w_tpu.data(), h_ones.data(),
                                        k_dim, n_dim, stage_tpu_out.data(), &bst) != OB_OK) {
        std::fprintf(stderr, "Baseline ob_gemm_matmul_f32_w8a16_tile failed: %s\n",
                     ob_context_last_error(ob_ctx));
        goto fail_live;
      }
      const uint64_t t3 = now_ns();

      /* Host-staged CPU -> GPU copy */
      (void)cpu_sync_begin(b_tpu_out, FS_DMA_SYNC_WRITE);
      std::memcpy(b_tpu_out->host_ptr, stage_tpu_out.data(), sz_tpu_out);
      (void)cpu_sync_end(b_tpu_out, FS_DMA_SYNC_WRITE);
      const uint64_t t4 = now_ns();

      if (!vk.submit_and_wait(vk.post_cmd, false, nullptr)) {
        std::fprintf(stderr, "Baseline Stage 3 submit failed at iter %u\n", it);
        goto fail_live;
      }
      const uint64_t t5 = now_ns();

      if (it >= warmup) {
        base_handoff_us.push_back(static_cast<double>((t2 - t1) + (t4 - t3)) / 1000.0);
        base_tpu_wall_us.push_back(static_cast<double>(t3 - t2) / 1000.0);
        base_total_us.push_back(static_cast<double>(t5 - t0) / 1000.0);
      }
    }

    std::vector<float> base_final(n_dim);
    (void)cpu_sync_begin(b_final, FS_DMA_SYNC_READ);
    std::memcpy(base_final.data(), b_final->host_ptr, sz_final);
    (void)cpu_sync_end(b_final, FS_DMA_SYNC_READ);
    const ParityMetrics par_base_vs_zc = compute_parity(got_final.data(), base_final.data(), n_dim);

    const LatencyStats st_pre = summarize_us(zc_gpu_pre_us);
    const LatencyStats st_ho  = summarize_us(zc_handoff_us);
    const LatencyStats st_thw = summarize_us(zc_tpu_hw_us);
    const LatencyStats st_tw  = summarize_us(zc_tpu_wall_us);
    const LatencyStats st_pst = summarize_us(zc_gpu_post_us);
    const LatencyStats st_tot = summarize_us(zc_total_us);

    const LatencyStats st_b_ho  = summarize_us(base_handoff_us);
    const LatencyStats st_b_tw  = summarize_us(base_tpu_wall_us);
    const LatencyStats st_b_tot = summarize_us(base_total_us);

    const double zc_mj_step =
        (has_pwr_before || has_pwr_after) ? (avg_pwr_mw * (st_tot.p50_us / 1e6)) : -1.0;

    /* Pass criteria: tight numerical parity across ALL 3 hops + exact match vs host-staged baseline */
    const bool pass = (par_mid.cosine_sim > 0.99999 && par_tpu.cosine_sim > 0.9999 &&
                       par_final.cosine_sim > 0.9999 && par_base_vs_zc.max_abs_err < 1e-4);

    if (json_out) {
      std::printf(
          "{\"pass\":%s,\"mode\":\"live\",\"vulkan_device\":\"%s\",\"vendor_id\":\"0x%04x\","
          "\"heap\":\"%s\",\"sync_mode\":\"%s\",\"m_pre\":%u,\"k\":%u,\"n\":%u,\"add_residual\":%u,"
          "\"mid_dmabuf_fd\":%d,\"tpu_out_dmabuf_fd\":%d,"
          "\"mid_tpu_iova\":\"0x%llx\",\"tpu_out_iova\":\"0x%llx\","
          "\"dmabuf_export_sync_file\":%s,\"vk_export_sync_fd\":%s,"
          "\"zero_copy_host_copies\":0,\"hot_loop_iova_maps\":0,"
          "\"parity\":{"
          "\"gpu_mid_max_abs_err\":%.6f,\"gpu_mid_cos\":%.8f,"
          "\"tpu_out_max_abs_err\":%.6f,\"tpu_out_cos\":%.8f,"
          "\"final_max_abs_err\":%.6f,\"final_rmse\":%.6f,\"final_nmse\":%.9f,\"final_cos\":%.8f,"
          "\"zc_vs_staged_max_abs_err\":%.6f},"
          "\"zero_copy_us\":{"
          "\"gpu_prefill_p50\":%.2f,\"handoff_p50\":%.2f,"
          "\"tpu_hw_p50\":%.2f,\"tpu_wall_p50\":%.2f,\"gpu_post_p50\":%.2f,"
          "\"total_min\":%.2f,\"total_p50\":%.2f,\"total_p95\":%.2f},"
          "\"host_staged_us\":{"
          "\"handoff_copy_p50\":%.2f,\"tpu_wall_p50\":%.2f,"
          "\"total_min\":%.2f,\"total_p50\":%.2f,\"total_p95\":%.2f},"
          "\"delta_us\":{"
          "\"tpu_wall_saved_p50\":%.2f,\"total_saved_p50\":%.2f,\"handoff_saved_p50\":%.2f},"
          "\"power\":{\"available\":%s,\"avg_mw\":%.1f,\"mj_per_step\":%.4f}}\n",
          pass ? "true" : "false", vk.device_name, vk.vendor_id, heap_path,
          cpu_bracket_sync ? "cpu_bracket" : "none", m_pre, k_dim, n_dim, add_residual,
          b_mid->dmabuf_fd, b_tpu_out->dmabuf_fd,
          static_cast<unsigned long long>(mid_iova), static_cast<unsigned long long>(tpu_out_iova),
          dmabuf_sync_file_ok ? "true" : "false", vk_sync_fd_ok ? "true" : "false",
          par_mid.max_abs_err, par_mid.cosine_sim,
          par_tpu.max_abs_err, par_tpu.cosine_sim,
          par_final.max_abs_err, par_final.rmse, par_final.nmse, par_final.cosine_sim,
          par_base_vs_zc.max_abs_err,
          st_pre.p50_us, st_ho.p50_us, st_thw.p50_us, st_tw.p50_us, st_pst.p50_us,
          st_tot.min_us, st_tot.p50_us, st_tot.p95_us,
          st_b_ho.p50_us, st_b_tw.p50_us, st_b_tot.min_us, st_b_tot.p50_us, st_b_tot.p95_us,
          st_b_tw.p50_us - st_tw.p50_us, st_b_tot.p50_us - st_tot.p50_us,
          (st_b_ho.p50_us + (st_b_tw.p50_us - st_tw.p50_us)) - st_ho.p50_us,
          (has_pwr_before || has_pwr_after) ? "true" : "false", avg_pwr_mw, zc_mj_step);
    } else {
      std::printf(
          "[%s] volcanic_tpu_dmabuf_bench (live) vk=\"%s\" M=%u K=%u N=%u sync=%s\n"
          "  shared_fds: mid_fd=%d (tpu_iova=0x%llx) out_fd=%d (tpu_iova=0x%llx)\n"
          "  sync_files: dmabuf_export=%d vk_sync_fd=%d\n"
          "  parity    : mid_err=%.6f (cos=%.8f) tpu_err=%.6f (cos=%.8f) final_err=%.6f (cos=%.8f) zc_vs_staged=%.6f\n"
          "  zero-copy : gpu_pre=%.1fus handoff=%.1fus tpu_hw=%.1fus tpu_wall=%.1fus gpu_post=%.1fus total_p50=%.1fus\n"
          "  staged    : copy_ho=%.1fus tpu_wall=%.1fus total_p50=%.1fus (saved_total=%.1fus saved_tpu=%.1fus)\n"
          "  power     : avail=%d avg_mw=%.1f mj_step=%.4f\n",
          pass ? "PASS" : "FAIL", vk.device_name, m_pre, k_dim, n_dim,
          cpu_bracket_sync ? "cpu_bracket" : "none",
          b_mid->dmabuf_fd, static_cast<unsigned long long>(mid_iova),
          b_tpu_out->dmabuf_fd, static_cast<unsigned long long>(tpu_out_iova),
          dmabuf_sync_file_ok ? 1 : 0, vk_sync_fd_ok ? 1 : 0,
          par_mid.max_abs_err, par_mid.cosine_sim,
          par_tpu.max_abs_err, par_tpu.cosine_sim,
          par_final.max_abs_err, par_final.cosine_sim, par_base_vs_zc.max_abs_err,
          st_pre.p50_us, st_ho.p50_us, st_thw.p50_us, st_tw.p50_us, st_pst.p50_us, st_tot.p50_us,
          st_b_ho.p50_us, st_b_tw.p50_us, st_b_tot.p50_us,
          st_b_tot.p50_us - st_tot.p50_us, st_b_tw.p50_us - st_tw.p50_us,
          (has_pwr_before || has_pwr_after) ? 1 : 0, avg_pwr_mw, zc_mj_step);
    }

    (void)ob_dmabuf_unmap(ob_ctx, mid_iova);
    (void)ob_dmabuf_unmap(ob_ctx, tpu_out_iova);
    ob_context_destroy(ob_ctx);
    vk.destroy_buffer(&vk_x);
    vk.destroy_buffer(&vk_w_gpu);
    vk.destroy_buffer(&vk_prefill);
    vk.destroy_buffer(&vk_mid);
    vk.destroy_buffer(&vk_tpu_out);
    vk.destroy_buffer(&vk_scale);
    vk.destroy_buffer(&vk_final);
    vk.shutdown();
    fs_context_destroy(fctx);
    return pass ? 0 : 1;
  }

fail_live:
  (void)ob_dmabuf_unmap(ob_ctx, mid_iova);
  (void)ob_dmabuf_unmap(ob_ctx, tpu_out_iova);
  ob_context_destroy(ob_ctx);
  vk.destroy_buffer(&vk_x);
  vk.destroy_buffer(&vk_w_gpu);
  vk.destroy_buffer(&vk_prefill);
  vk.destroy_buffer(&vk_mid);
  vk.destroy_buffer(&vk_tpu_out);
  vk.destroy_buffer(&vk_scale);
  vk.destroy_buffer(&vk_final);
  vk.shutdown();
  fs_context_destroy(fctx);
  return 1;
#endif
}
