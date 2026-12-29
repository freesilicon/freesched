/*
 * freesched topology probing and static SoC hardware cost profiles.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_internal.h"
#include "fs_sme2_kernels.h"
#include "fs_vk_adreno.h"

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#ifdef __linux__
#include <unistd.h>
#endif
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

uint64_t fs_now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000ULL +
         static_cast<uint64_t>(ts.tv_nsec) / 1000ULL;
}

void fs_set_error(fs_context_t* ctx, const char* fmt, ...) {
  if (!ctx || !fmt) {
    return;
  }
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(ctx->last_error, sizeof(ctx->last_error), fmt, args);
  va_end(args);
}

int fs_dev_is_valid(fs_dev_t dev) {
  return dev > FS_DEV_NONE && dev < FS_DEV_COUNT;
}

int fs_dev_is_cpu(fs_dev_t dev) {
  return dev == FS_DEV_CPU_NEON || dev == FS_DEV_CPU_SME2;
}

size_t fs_align_up(size_t value, size_t alignment) {
  if (alignment <= 1u) {
    return value;
  }
  const size_t rem = value % alignment;
  if (rem == 0u) {
    return value;
  }
  const size_t pad = alignment - rem;
  if (value > static_cast<size_t>(-1) - pad) {
    return 0u; /* Signals overflow to callers */
  }
  return value + pad;
}

static void fs_copy_str(char* dst, size_t dst_size, const char* src) {
  if (!dst || dst_size == 0u) {
    return;
  }
  if (!src) {
    dst[0] = '\0';
    return;
  }
  size_t len = std::strlen(src);
  if (len >= dst_size) {
    len = dst_size - 1u;
  }
  if (len > 0u) {
    std::memcpy(dst, src, len);
  }
  dst[len] = '\0';
}

static void fs_mark_htp_offline(fs_topology_t* topo) {
  fs_dev_info_t& htp0 = topo->devices[FS_DEV_HTP0];
  htp0.dev            = FS_DEV_HTP0;
  htp0.available      = 0;
  fs_copy_str(htp0.name, sizeof(htp0.name), "Hexagon HTP0 (unavailable)");

  fs_dev_info_t& htp1 = topo->devices[FS_DEV_HTP1];
  htp1.dev            = FS_DEV_HTP1;
  htp1.available      = 0;
  fs_copy_str(htp1.name, sizeof(htp1.name), "Hexagon HTP1 (unavailable)");
}

static void fs_fill_htp(fs_dev_info_t* htp, fs_dev_t dev, const char* name, uint32_t caps) {
  htp->dev                  = dev;
  htp->available            = 1;
  htp->caps                 = caps;
  fs_copy_str(htp->name, sizeof(htp->name), name);
  /* Per-engine cost model. The public IQ-9075 pair is 100 dense INT8 TOPS. */
  htp->peak_gflops_fp16     = 4000.0f;
  htp->peak_tops_int8       = 50.0f;
  htp->mem_bw_gbps          = 76.8f;
  htp->launch_overhead_us   = 7.0f;
  htp->handoff_overhead_us  = 6.0f;
  htp->typical_watts        = 1.7f;
  htp->sram_kb              = 4096u;
  htp->max_inflight         = 4u;
}

static void fs_fill_profile_laguna(fs_topology_t* topo, int is_mock) {
  const uint32_t mock_bit = is_mock ? static_cast<uint32_t>(FS_CAP_MOCK) : 0u;
  const uint32_t base_mem = FS_CAP_UNIFIED_MEMORY | FS_CAP_DMABUF | FS_CAP_SYNC_FILE | mock_bit;

  topo->profile             = FS_PROFILE_PIXEL10_LAGUNA;
  fs_copy_str(topo->soc_name, sizeof(topo->soc_name), "laguna");
  topo->unified_ram_bytes   = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  topo->global_caps         = base_mem | FS_CAP_VK_EXT_MEMORY_FD | FS_CAP_EDGETPU_MAP_DMABUF;
  topo->prefill_m_threshold = FS_DEFAULT_PREFILL_M;

  /* EdgeTPU: Tensor G5 BUENOS_A0 */
  fs_dev_info_t& tpu        = topo->devices[FS_DEV_TPU];
  tpu.dev                   = FS_DEV_TPU;
  tpu.available             = 1;
  tpu.caps                  = base_mem | FS_CAP_EDGETPU_MAP_DMABUF | FS_CAP_TPU_SPLINE_0X640 |
                              FS_CAP_TPU_SWIGLU_CHAIN | FS_CAP_FP16 | FS_CAP_INT8 | FS_CAP_Q8_0 |
                              FS_CAP_Q4_0;
  fs_copy_str(tpu.name, sizeof(tpu.name), "BUENOS_A0 EdgeTPU");
  tpu.peak_gflops_fp16      = 6000.0f;
  tpu.peak_tops_int8        = 12.0f;
  tpu.mem_bw_gbps           = 48.0f;
  tpu.launch_overhead_us    = 18.0f;
  tpu.handoff_overhead_us   = 8.0f;
  tpu.typical_watts         = 1.8f;
  tpu.sram_kb               = 2048u;
  tpu.max_inflight          = 16u;

  /* Vulkan GPU: PowerVR Volcanic DXT-48-1536 */
  fs_dev_info_t& gpu        = topo->devices[FS_DEV_GPU_VK];
  gpu.dev                   = FS_DEV_GPU_VK;
  gpu.available             = 1;
  gpu.caps                  = base_mem | FS_CAP_VK_EXT_MEMORY_FD | FS_CAP_FP16 | FS_CAP_INT8 |
                              FS_CAP_Q8_0 | FS_CAP_Q4_0;
  fs_copy_str(gpu.name, sizeof(gpu.name), "PowerVR DXT-48-1536 (Vulkan)");
  gpu.peak_gflops_fp16      = 2400.0f;
  gpu.peak_tops_int8        = 4.8f;
  gpu.mem_bw_gbps           = 54.0f;
  gpu.launch_overhead_us    = 65.0f;
  gpu.handoff_overhead_us   = 10.0f;
  gpu.typical_watts         = 4.5f;
  gpu.sram_kb               = 1024u;
  gpu.max_inflight          = 8u;

  /* ARMv9 NEON CPU */
  fs_dev_info_t& neon       = topo->devices[FS_DEV_CPU_NEON];
  neon.dev                  = FS_DEV_CPU_NEON;
  neon.available            = 1;
  neon.caps                 = base_mem | FS_CAP_FP16 | FS_CAP_INT8 | FS_CAP_Q8_0 | FS_CAP_Q4_0 |
                              FS_CAP_Q4_K | FS_CAP_Q6_K;
  fs_copy_str(neon.name, sizeof(neon.name), "ARMv9 NEON CPU");
  neon.peak_gflops_fp16     = 240.0f;
  neon.peak_tops_int8       = 0.96f;
  neon.mem_bw_gbps          = 42.0f;
  neon.launch_overhead_us   = 3.0f;
  neon.handoff_overhead_us  = 4.0f;
  neon.typical_watts        = 2.6f;
  neon.sram_kb              = 4096u;
  neon.max_inflight         = 4u;

  /* SME2 unavailable on laguna */
  fs_dev_info_t& sme2       = topo->devices[FS_DEV_CPU_SME2];
  sme2.dev                  = FS_DEV_CPU_SME2;
  sme2.available            = 0;
  sme2.caps                 = mock_bit;
  fs_copy_str(sme2.name, sizeof(sme2.name), "ARMv9 SME2 CPU (unavailable)");
  sme2.peak_gflops_fp16     = 0.0f;
  sme2.peak_tops_int8       = 0.0f;
  sme2.mem_bw_gbps          = 0.0f;
  sme2.launch_overhead_us   = 0.0f;
  sme2.handoff_overhead_us  = 0.0f;
  sme2.typical_watts        = 0.0f;
  sme2.sram_kb              = 0u;
  sme2.max_inflight         = 0u;

  fs_mark_htp_offline(topo);
}

static void fs_fill_profile_malibu(fs_topology_t* topo, int is_mock) {
  const uint32_t mock_bit = is_mock ? static_cast<uint32_t>(FS_CAP_MOCK) : 0u;
  const uint32_t base_mem = FS_CAP_UNIFIED_MEMORY | FS_CAP_DMABUF | FS_CAP_SYNC_FILE | mock_bit;

  topo->profile             = FS_PROFILE_PIXEL11_MALIBU;
  fs_copy_str(topo->soc_name, sizeof(topo->soc_name), "malibu");
  topo->unified_ram_bytes   = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  topo->global_caps         = base_mem | FS_CAP_VK_EXT_MEMORY_FD | FS_CAP_EDGETPU_MAP_DMABUF |
                              FS_CAP_SME2_MATMUL;
  topo->prefill_m_threshold = FS_DEFAULT_PREFILL_M;

  /* EdgeTPU: Tensor G6 malibu TPU */
  fs_dev_info_t& tpu        = topo->devices[FS_DEV_TPU];
  tpu.dev                   = FS_DEV_TPU;
  tpu.available             = 1;
  tpu.caps                  = base_mem | FS_CAP_EDGETPU_MAP_DMABUF | FS_CAP_TPU_SPLINE_0X640 |
                              FS_CAP_TPU_SWIGLU_CHAIN | FS_CAP_FP16 | FS_CAP_INT8 | FS_CAP_Q8_0 |
                              FS_CAP_Q4_0;
  fs_copy_str(tpu.name, sizeof(tpu.name), "malibu EdgeTPU");
  tpu.peak_gflops_fp16      = 12000.0f;
  tpu.peak_tops_int8        = 24.0f;
  tpu.mem_bw_gbps           = 68.0f;
  tpu.launch_overhead_us    = 14.0f;
  tpu.handoff_overhead_us   = 6.0f;
  tpu.typical_watts         = 1.6f;
  tpu.sram_kb               = 4096u;
  tpu.max_inflight          = 16u;

  /* Vulkan GPU: PowerVR CXTP-48-1536 */
  fs_dev_info_t& gpu        = topo->devices[FS_DEV_GPU_VK];
  gpu.dev                   = FS_DEV_GPU_VK;
  gpu.available             = 1;
  gpu.caps                  = base_mem | FS_CAP_VK_EXT_MEMORY_FD | FS_CAP_FP16 | FS_CAP_INT8 |
                              FS_CAP_Q8_0 | FS_CAP_Q4_0;
  fs_copy_str(gpu.name, sizeof(gpu.name), "PowerVR CXTP-48-1536 (Vulkan)");
  gpu.peak_gflops_fp16      = 3600.0f;
  gpu.peak_tops_int8        = 7.2f;
  gpu.mem_bw_gbps           = 68.0f;
  gpu.launch_overhead_us    = 55.0f;
  gpu.handoff_overhead_us   = 8.0f;
  gpu.typical_watts         = 4.2f;
  gpu.sram_kb               = 2048u;
  gpu.max_inflight          = 12u;

  /* ARMv9 NEON CPU */
  fs_dev_info_t& neon       = topo->devices[FS_DEV_CPU_NEON];
  neon.dev                  = FS_DEV_CPU_NEON;
  neon.available            = 1;
  neon.caps                 = base_mem | FS_CAP_FP16 | FS_CAP_INT8 | FS_CAP_Q8_0 | FS_CAP_Q4_0 |
                              FS_CAP_Q4_K | FS_CAP_Q6_K;
  fs_copy_str(neon.name, sizeof(neon.name), "ARMv9 NEON CPU");
  neon.peak_gflops_fp16     = 320.0f;
  neon.peak_tops_int8       = 1.28f;
  neon.mem_bw_gbps          = 56.0f;
  neon.launch_overhead_us   = 2.5f;
  neon.handoff_overhead_us  = 3.5f;
  neon.typical_watts        = 2.4f;
  neon.sram_kb              = 6144u;
  neon.max_inflight         = 4u;

  /* ARMv9 SME2 CPU */
  fs_dev_info_t& sme2       = topo->devices[FS_DEV_CPU_SME2];
  sme2.dev                  = FS_DEV_CPU_SME2;
  sme2.available            = 1;
  sme2.caps                 = base_mem | FS_CAP_SME2_MATMUL | FS_CAP_FP16 | FS_CAP_INT8 |
                              FS_CAP_Q8_0 | FS_CAP_Q4_0 | FS_CAP_Q4_K | FS_CAP_Q6_K;
  fs_copy_str(sme2.name, sizeof(sme2.name), "ARMv9 SME2 CPU");
  sme2.peak_gflops_fp16     = 1200.0f;
  sme2.peak_tops_int8       = 4.8f;
  sme2.mem_bw_gbps          = 68.0f;
  sme2.launch_overhead_us   = 3.5f;
  sme2.handoff_overhead_us  = 3.5f;
  sme2.typical_watts        = 2.2f;
  sme2.sram_kb              = 6144u;
  sme2.max_inflight         = 4u;

  fs_mark_htp_offline(topo);
}

static void fs_fill_profile_iq9075(fs_topology_t* topo, int is_mock) {
  const uint32_t mock_bit = is_mock ? static_cast<uint32_t>(FS_CAP_MOCK) : 0u;
  const uint32_t base_mem =
      FS_CAP_UNIFIED_MEMORY | FS_CAP_DMABUF | FS_CAP_SYNC_FILE | FS_CAP_INLINE_ECC | mock_bit;
  const uint32_t htp_caps = base_mem | FS_CAP_FP16 | FS_CAP_INT8 | FS_CAP_Q8_0 | FS_CAP_Q4_0 | FS_CAP_HTP_VLUT4;

  topo->profile             = FS_PROFILE_QCOM_IQ9075;
  fs_copy_str(topo->soc_name, sizeof(topo->soc_name), "iq9075");
  topo->unified_ram_bytes   = FS_QCOM_IQ9075_RAM_BYTES;
  topo->global_caps         = base_mem | FS_CAP_VK_EXT_MEMORY_FD;
  topo->prefill_m_threshold = FS_DEFAULT_PREFILL_M;

  /* No EdgeTPU and no vendor HTP runtime. Decode uses the built-in HTP vtable. */
  fs_dev_info_t& tpu        = topo->devices[FS_DEV_TPU];
  tpu.dev                   = FS_DEV_TPU;
  tpu.available             = 0;
  tpu.caps                  = mock_bit;
  fs_copy_str(tpu.name, sizeof(tpu.name), "EdgeTPU (unavailable)");

  /* Vulkan GPU: Adreno 663 prefill accelerator (calibrated to QCS9075 silicon:
   * subgroup64, DP4A 4x8 int8 dot, 16-bit storage, packed 32-bit SSBO for 8-bit). */
  fs_dev_info_t& gpu        = topo->devices[FS_DEV_GPU_VK];
  gpu.dev                   = FS_DEV_GPU_VK;
  gpu.available             = 1;
  gpu.caps                  = base_mem | FS_CAP_VK_EXT_MEMORY_FD | FS_CAP_FP16 | FS_CAP_INT8 |
                              FS_CAP_Q8_0 | FS_CAP_Q4_0 | FS_CAP_VK_SUBGROUP_OPS |
                              FS_CAP_VK_INT8_DOT;
  fs_copy_str(gpu.name, sizeof(gpu.name), "Adreno 663 (Vulkan)");
  gpu.peak_gflops_fp16      = 1536.0f;
  gpu.peak_tops_int8        = 3.072f;
  gpu.mem_bw_gbps           = 76.8f;
  gpu.launch_overhead_us    = 48.0f;
  gpu.handoff_overhead_us   = 8.0f;
  gpu.typical_watts         = 4.8f;
  gpu.sram_kb               = 512u;
  gpu.max_inflight          = 8u;

  /* Octa-core Kryo Gen 6. No SME2 on this SoC. */
  fs_dev_info_t& neon       = topo->devices[FS_DEV_CPU_NEON];
  neon.dev                  = FS_DEV_CPU_NEON;
  neon.available            = 1;
  neon.caps                 = base_mem | FS_CAP_FP16 | FS_CAP_INT8 | FS_CAP_Q8_0 | FS_CAP_Q4_0 |
                              FS_CAP_Q4_K | FS_CAP_Q6_K;
  fs_copy_str(neon.name, sizeof(neon.name), "Kryo Gen 6 NEON CPU");
  neon.peak_gflops_fp16     = 480.0f;
  neon.peak_tops_int8       = 1.92f;
  neon.mem_bw_gbps          = 48.0f;
  neon.launch_overhead_us   = 2.5f;
  neon.handoff_overhead_us  = 4.0f;
  neon.typical_watts        = 3.0f;
  neon.sram_kb              = 8192u;
  neon.max_inflight         = 8u;

  fs_dev_info_t& sme2       = topo->devices[FS_DEV_CPU_SME2];
  sme2.dev                  = FS_DEV_CPU_SME2;
  sme2.available            = 0;
  sme2.caps                 = mock_bit;
  fs_copy_str(sme2.name, sizeof(sme2.name), "SME2 CPU (unavailable)");

  fs_fill_htp(&topo->devices[FS_DEV_HTP0], FS_DEV_HTP0, "Hexagon HTP0", htp_caps);
  fs_fill_htp(&topo->devices[FS_DEV_HTP1], FS_DEV_HTP1, "Hexagon HTP1", htp_caps);
}

static void fs_fill_profile_host_mock(fs_topology_t* topo) {
  fs_fill_profile_malibu(topo, 1);
  topo->profile = FS_PROFILE_HOST_MOCK;
  fs_copy_str(topo->soc_name, sizeof(topo->soc_name), "host_mock");
  fs_copy_str(topo->devices[FS_DEV_TPU].name, sizeof(topo->devices[FS_DEV_TPU].name),
              "Mock EdgeTPU (BUENOS/malibu)");
  fs_copy_str(topo->devices[FS_DEV_GPU_VK].name, sizeof(topo->devices[FS_DEV_GPU_VK].name),
              "Mock Vulkan GPU (PowerVR)");
  fs_copy_str(topo->devices[FS_DEV_CPU_NEON].name, sizeof(topo->devices[FS_DEV_CPU_NEON].name),
              "Host Reference CPU (NEON)");
  fs_copy_str(topo->devices[FS_DEV_CPU_SME2].name, sizeof(topo->devices[FS_DEV_CPU_SME2].name),
              "Host Reference CPU (SME2)");
}

static fs_hw_profile_t fs_detect_profile_from_env_or_os(int* out_is_mock) {
  const char* mock_env = std::getenv("FREESCHED_MOCK");
  const int   env_mock = (mock_env && std::strcmp(mock_env, "0") != 0) ? 1 : 0;
  const char* prof_env = std::getenv("FREESCHED_PROFILE");

  if (prof_env) {
    if (std::strcmp(prof_env, "laguna") == 0) {
      *out_is_mock = env_mock;
      return FS_PROFILE_PIXEL10_LAGUNA;
    }
    if (std::strcmp(prof_env, "malibu") == 0) {
      *out_is_mock = env_mock;
      return FS_PROFILE_PIXEL11_MALIBU;
    }
    if (std::strcmp(prof_env, "host_mock") == 0) {
      *out_is_mock = 1;
      return FS_PROFILE_HOST_MOCK;
    }
    if (std::strcmp(prof_env, "iq9075") == 0 || std::strcmp(prof_env, "iq-9075") == 0 ||
        std::strcmp(prof_env, "qcom_iq9075") == 0 || std::strcmp(prof_env, "qcom-iq9075") == 0 ||
        std::strcmp(prof_env, "qcs9075") == 0) {
      *out_is_mock = env_mock;
      return FS_PROFILE_QCOM_IQ9075;
    }
  }

  if (env_mock) {
    *out_is_mock = 1;
    return FS_PROFILE_HOST_MOCK;
  }

#ifdef __linux__
  {
    FILE* f = std::fopen("/proc/device-tree/compatible", "rb");
    if (f) {
      char   buf[256];
      size_t n = std::fread(buf, 1, sizeof(buf) - 1u, f);
      std::fclose(f);
      for (size_t i = 0; i < n; ++i) {
        if (buf[i] == '\0') {
          buf[i] = ' ';
        }
      }
      buf[n] = '\0';
      if (std::strstr(buf, "iq9075") != nullptr || std::strstr(buf, "iq-9075") != nullptr ||
          std::strstr(buf, "qcs9075") != nullptr) {
        *out_is_mock = 0;
        return FS_PROFILE_QCOM_IQ9075;
      }
      if (std::strstr(buf, "malibu") != nullptr) {
        *out_is_mock = 0;
        return FS_PROFILE_PIXEL11_MALIBU;
      }
      if (std::strstr(buf, "laguna") != nullptr || std::strstr(buf, "rango") != nullptr) {
        *out_is_mock = 0;
        return FS_PROFILE_PIXEL10_LAGUNA;
      }
    }
  }
#ifdef __ANDROID__
  {
    /* Android app sandbox (SELinux) denies /proc/device-tree/compatible; use standard ro.* props. */
    const char* prop_keys[] = {"ro.soc.model", "ro.hardware", "ro.product.model"};
    for (const char* key : prop_keys) {
      char val[PROP_VALUE_MAX] = {};
      if (__system_property_get(key, val) > 0) {
        if (std::strstr(val, "Tensor G6") != nullptr || std::strstr(val, "malibu") != nullptr ||
            std::strstr(val, "Pixel 11") != nullptr) {
          *out_is_mock = 0;
          return FS_PROFILE_PIXEL11_MALIBU;
        }
        if (std::strstr(val, "Tensor G5") != nullptr || std::strstr(val, "laguna") != nullptr ||
            std::strstr(val, "Pixel 10") != nullptr) {
          *out_is_mock = 0;
          return FS_PROFILE_PIXEL10_LAGUNA;
        }
        if (std::strstr(val, "IQ9075") != nullptr || std::strstr(val, "iq9075") != nullptr ||
            std::strstr(val, "QCS9075") != nullptr) {
          *out_is_mock = 0;
          return FS_PROFILE_QCOM_IQ9075;
        }
      }
    }
  }
#endif
#endif

  *out_is_mock = 1;
  return FS_PROFILE_HOST_MOCK;
}

fs_status_t fs_topology_probe_mode(fs_hw_profile_t profile_hint,
                                   int             force_mock,
                                   fs_topology_t*  out_topo) {
  if (!out_topo) {
    return FS_ERR_INVALID_ARG;
  }
  if (profile_hint < FS_PROFILE_AUTO || profile_hint > FS_PROFILE_QCOM_IQ9075) {
    return FS_ERR_INVALID_ARG;
  }

  std::memset(out_topo, 0, sizeof(*out_topo));
  out_topo->struct_size = static_cast<uint32_t>(sizeof(fs_topology_t));

  int             is_mock = 0;
  fs_hw_profile_t profile = profile_hint;

  if (profile == FS_PROFILE_AUTO) {
    profile = fs_detect_profile_from_env_or_os(&is_mock);
  } else if (profile == FS_PROFILE_HOST_MOCK) {
    is_mock = 1;
  } else {
    const char* mock_env = std::getenv("FREESCHED_MOCK");
#ifndef __linux__
    is_mock = 1;
    (void)mock_env;
#else
    is_mock = (mock_env && std::strcmp(mock_env, "0") != 0) ? 1 : 0;
#endif
  }

  if (force_mock > 0) {
    is_mock = 1;
  }

  switch (profile) {
    case FS_PROFILE_PIXEL10_LAGUNA:
      fs_fill_profile_laguna(out_topo, is_mock);
      break;
    case FS_PROFILE_PIXEL11_MALIBU:
      fs_fill_profile_malibu(out_topo, is_mock);
      break;
    case FS_PROFILE_QCOM_IQ9075:
      fs_fill_profile_iq9075(out_topo, is_mock);
      break;
    case FS_PROFILE_HOST_MOCK:
    default:
      fs_fill_profile_host_mock(out_topo);
      break;
  }

#ifdef __linux__
  if (!is_mock) {
    if (access("/dev/edgetpu-soc", R_OK | W_OK) != 0) {
      out_topo->devices[FS_DEV_TPU].available = 0;
    }
    if (access("/dev/dri/renderD128", F_OK) != 0 && access("/dev/kgsl-3d0", F_OK) != 0 &&
        access("/dev/pvrsrvkm", F_OK) != 0 && access("/dev/pvr_sync", F_OK) != 0) {
      out_topo->devices[FS_DEV_GPU_VK].available = 0;
    }
    if (access("/dev/dma_heap/system", F_OK) != 0) {
      out_topo->global_caps &= ~FS_CAP_DMABUF;
    }
    if (out_topo->profile == FS_PROFILE_QCOM_IQ9075) {
      if (access("/dev/fastrpc-cdsp", F_OK) != 0 && access("/dev/fastrpc-cdsp-secure", F_OK) != 0) {
        out_topo->devices[FS_DEV_HTP0].available = 0;
      }
      if (access("/dev/fastrpc-cdsp1", F_OK) != 0) {
        out_topo->devices[FS_DEV_HTP1].available = 0;
      }
    }
    fs_dev_info_t& sme2 = out_topo->devices[FS_DEV_CPU_SME2];
    if (fs_sme2_probe().usable) {
      sme2.available = 1;
      sme2.caps |= FS_CAP_SME2_MATMUL;
    } else {
      sme2.available = 0;
      sme2.caps &= ~static_cast<uint32_t>(FS_CAP_SME2_MATMUL);
      out_topo->global_caps &= ~static_cast<uint32_t>(FS_CAP_SME2_MATMUL);
    }
  }
#endif

  return FS_OK;
}

bool fs_opp_point_valid(const fs_opp_point_t& point) {
  if (point.freq_mhz == 0u || point.serial_bus_count > FS_MAX_SERIAL_BUSES ||
      (point.serial_bus_count != 0u &&
       fs_eval_serial_bus_bw_gbps(point.serial_bus_bw_gbps, point.serial_bus_count) == 0.0f)) {
    return false;
  }
  for (float value : {point.fp16_gflops, point.int8_gops, point.mem_bw_gbps,
                      point.watts, point.fabric_watts}) {
    if (!std::isfinite(value) || value < 0.0f) {
      return false;
    }
  }
  return true;
}

int fs_select_opp_point_internal(const fs_dev_info_t* dev, fs_opp_policy_t policy,
                                 int is_memory_bound, float inherited_watts,
                                 fs_opp_point_t* out_opp) {
  if (!dev || !out_opp || dev->opp_count > FS_MAX_OPP_POINTS ||
      policy < FS_OPP_POLICY_PEAK || policy > FS_OPP_POLICY_BALANCED) {
    return -1;
  }
  uint32_t max_mhz = 0u;
  for (uint32_t i = 0; i < dev->opp_count; ++i) {
    if (!fs_opp_point_valid(dev->opp_table[i])) {
      return -1;
    }
    if (dev->opp_table[i].freq_mhz > max_mhz) {
      max_mhz = dev->opp_table[i].freq_mhz;
    }
  }

  int best_index = -1;
  double best_score = 0.0;
  for (uint32_t i = 0; i < dev->opp_count; ++i) {
    fs_opp_point_t point = dev->opp_table[i];
    const float scale = static_cast<float>(point.freq_mhz) / static_cast<float>(max_mhz);
    if (point.fp16_gflops == 0.0f) point.fp16_gflops = dev->peak_gflops_fp16 * scale;
    if (point.int8_gops == 0.0f) point.int8_gops = (dev->peak_tops_int8 * scale) * 1000.0f;
    if (point.watts == 0.0f) point.watts = inherited_watts;
    if (point.serial_bus_count != 0u) {
      const float ceiling = fs_eval_serial_bus_bw_gbps(point.serial_bus_bw_gbps,
                                                       point.serial_bus_count);
      if (point.mem_bw_gbps == 0.0f || point.mem_bw_gbps > ceiling) point.mem_bw_gbps = ceiling;
    } else if (point.mem_bw_gbps == 0.0f) {
      point.mem_bw_gbps = dev->mem_bw_gbps;
    }
    const double rate = is_memory_bound ? point.mem_bw_gbps : point.fp16_gflops;
    if (!(rate > 0.0) || !std::isfinite(rate)) continue;
    double score = rate;
    if (policy != FS_OPP_POLICY_PEAK) {
      const double watts = static_cast<double>(point.watts) + point.fabric_watts;
      if (!(watts > 0.0) || !std::isfinite(watts)) continue;
      score = policy == FS_OPP_POLICY_BALANCED ? rate * rate / watts : rate / watts;
    }
    if (score > best_score) {
      best_index = static_cast<int>(i);
      best_score = score;
      *out_opp = point;
    }
  }
  return best_index;
}

extern "C" {

fs_status_t fs_topology_probe(fs_hw_profile_t profile_hint, fs_topology_t* out_topo) {
  return fs_topology_probe_mode(profile_hint, -1, out_topo);
}

fs_status_t fs_topology_set_device_enabled(fs_topology_t* topo, fs_dev_t dev, int enabled) {
  if (!topo || !fs_dev_is_valid(dev)) {
    return FS_ERR_INVALID_ARG;
  }
  topo->devices[dev].available = enabled ? 1 : 0;
  return FS_OK;
}

int fs_topology_has_device(const fs_topology_t* topo, fs_dev_t dev) {
  if (!topo || !fs_dev_is_valid(dev)) {
    return 0;
  }
  return topo->devices[dev].available ? 1 : 0;
}

float fs_eval_device_watts(const fs_dev_info_t* dev, float junction_temp_c) {
  if (!dev) {
    return 0.0f;
  }
  const fs_thermal_power_model_t& m = dev->thermal_model;
  if (m.kind == FS_THERMAL_NONE) {
    return dev->typical_watts;
  }
  float t = (junction_temp_c == 0.0f || std::isnan(junction_temp_c)) ? m.ref_temp_c : junction_temp_c;
  if (m.tj_ceiling_c > 0.0f && t > m.tj_ceiling_c) {
    t = m.tj_ceiling_c;
  }
  const float dt = t - m.ref_temp_c;
  float       w  = dev->typical_watts;
  if (m.kind == FS_THERMAL_LINEAR) {
    w = m.p_dyn_w + m.p_leak0_w + m.coeff * dt;
  } else if (m.kind == FS_THERMAL_EXP) {
    float arg = m.coeff * dt;
    if (arg > 20.0f) {
      arg = 20.0f;
    } else if (arg < -20.0f) {
      arg = -20.0f;
    }
    w = m.p_dyn_w + m.p_leak0_w * std::exp(arg);
  } else {
    return dev->typical_watts;
  }
  if (std::isnan(w) || std::isinf(w)) {
    return dev->typical_watts;
  }
  return (w < 0.0f) ? 0.0f : w;
}

float fs_eval_serial_bus_bw_gbps(const float* bus_bw_gbps, uint32_t bus_count) {
  if (!bus_bw_gbps || bus_count == 0u) return 0.0f;
  float ceiling = bus_bw_gbps[0];
  for (uint32_t i = 0; i < bus_count; ++i) {
    const float bw = bus_bw_gbps[i];
    if (!(bw > 0.0f) || !std::isfinite(bw)) return 0.0f;
    if (bw < ceiling) ceiling = bw;
  }
  return ceiling;
}

int fs_select_opp_point(const fs_dev_info_t* dev, fs_opp_policy_t policy,
                        int is_memory_bound, fs_opp_point_t* out_opp) {
  return fs_select_opp_point_internal(dev, policy, is_memory_bound,
                                      dev ? fs_eval_device_watts(dev, dev->junction_temp_c) : 0.0f,
                                      out_opp);
}

fs_sync_bridge_mode_t fs_select_sync_bridge(const fs_topology_t* topo, fs_dev_t src, fs_dev_t dst) {
  if (!topo || !fs_dev_is_valid(src) || !fs_dev_is_valid(dst) || src == dst) {
    return FS_SYNC_BRIDGE_SYNC_FILE;
  }
  const fs_handoff_policy_t& policy = topo->handoff_policy;
  if (policy.sync_bridge_mode >= FS_SYNC_BRIDGE_SYNC_FILE &&
      policy.sync_bridge_mode <= FS_SYNC_BRIDGE_IIF_TIMER) {
    return policy.sync_bridge_mode;
  }
  return policy.iif_kthread_quirk ? FS_SYNC_BRIDGE_SYNC_FILE : FS_SYNC_BRIDGE_IIF_TIMER;
}

float fs_topology_handoff_us(const fs_topology_t* topo, fs_dev_t src, fs_dev_t dst) {
  if (!topo || !fs_dev_is_valid(dst) || src == FS_DEV_NONE || src == dst) {
    return 0.0f;
  }
  float base_us = topo->devices[dst].handoff_overhead_us;
  if (fs_dev_is_valid(src) && topo->handoff_policy.directional_us[src][dst] > 0.0f) {
    base_us = topo->handoff_policy.directional_us[src][dst];
  }
  /* AUTO preserves the calibrated handoff estimate. Explicit modes can bypass the penalty. */
  const fs_sync_bridge_mode_t mode = topo->handoff_policy.sync_bridge_mode;
  if (topo->handoff_policy.iif_kthread_quirk != 0 && dst == FS_DEV_TPU && src != FS_DEV_TPU &&
      (mode == FS_SYNC_BRIDGE_AUTO || mode == FS_SYNC_BRIDGE_IIF_KTHREAD)) {
    const float pen = (topo->handoff_policy.iif_kthread_penalty_us > 0.0f)
                          ? topo->handoff_policy.iif_kthread_penalty_us
                          : FS_DEFAULT_IIF_KTHREAD_PENALTY_US;
    base_us += pen;
  }
  return (base_us < 0.0f) ? 0.0f : base_us;
}

fs_status_t fs_topology_set_handoff_us(fs_topology_t* topo,
                                       fs_dev_t       src,
                                       fs_dev_t       dst,
                                       float          handoff_us) {
  if (!topo || !fs_dev_is_valid(src) || !fs_dev_is_valid(dst) ||
      handoff_us < 0.0f || std::isnan(handoff_us) || std::isinf(handoff_us)) {
    return FS_ERR_INVALID_ARG;
  }
  topo->handoff_policy.directional_us[src][dst] = handoff_us;
  return FS_OK;
}

fs_status_t fs_topology_set_handoff_policy(fs_topology_t*             topo,
                                           const fs_handoff_policy_t* policy) {
  if (!topo || !policy || policy->sync_bridge_mode < FS_SYNC_BRIDGE_AUTO ||
      policy->sync_bridge_mode > FS_SYNC_BRIDGE_IIF_TIMER ||
      !std::isfinite(policy->iif_kthread_penalty_us)) {
    return FS_ERR_INVALID_ARG;
  }
  for (int s = 0; s < FS_DEV_COUNT; ++s) {
    for (int d = 0; d < FS_DEV_COUNT; ++d) {
      const float v = policy->directional_us[s][d];
      if (!std::isfinite(v) || v < 0.0f) {
        return FS_ERR_INVALID_ARG;
      }
    }
  }
  topo->handoff_policy = *policy;
  return FS_OK;
}

fs_status_t fs_topology_set_device_thermal_model(fs_topology_t*                  topo,
                                                 fs_dev_t                        dev,
                                                 const fs_thermal_power_model_t* model,
                                                 float                           junction_temp_c) {
  if (!topo || !fs_dev_is_valid(dev) || !model) {
    return FS_ERR_INVALID_ARG;
  }
  if (model->kind < FS_THERMAL_NONE || model->kind > FS_THERMAL_EXP) {
    return FS_ERR_INVALID_ARG;
  }
  topo->devices[dev].thermal_model   = *model;
  topo->devices[dev].junction_temp_c = junction_temp_c;
  return FS_OK;
}

const char* fs_status_string(fs_status_t status) {
  switch (status) {
    case FS_OK:              return "FS_OK";
    case FS_ERR_INVALID_ARG: return "FS_ERR_INVALID_ARG";
    case FS_ERR_NO_MEMORY:   return "FS_ERR_NO_MEMORY";
    case FS_ERR_DEVICE:      return "FS_ERR_DEVICE";
    case FS_ERR_IOCTL:       return "FS_ERR_IOCTL";
    case FS_ERR_TIMEOUT:     return "FS_ERR_TIMEOUT";
    case FS_ERR_OWNERSHIP:   return "FS_ERR_OWNERSHIP";
    case FS_ERR_BUSY:        return "FS_ERR_BUSY";
    case FS_ERR_NOT_FOUND:   return "FS_ERR_NOT_FOUND";
    case FS_ERR_UNSUPPORTED: return "FS_ERR_UNSUPPORTED";
    case FS_ERR_OVERFLOW:    return "FS_ERR_OVERFLOW";
    case FS_ERR_IO:          return "FS_ERR_IO";
    case FS_ERR_FENCE:       return "FS_ERR_FENCE";
    case FS_ERR_NO_BACKEND:  return "FS_ERR_NO_BACKEND";
    default:                 return "FS_ERR_UNKNOWN";
  }
}

const char* fs_dev_name(fs_dev_t dev) {
  switch (dev) {
    case FS_DEV_NONE:     return "NONE";
    case FS_DEV_TPU:      return "TPU";
    case FS_DEV_GPU_VK:   return "GPU_VK";
    case FS_DEV_CPU_NEON: return "CPU_NEON";
    case FS_DEV_CPU_SME2: return "CPU_SME2";
    case FS_DEV_HTP0:     return "HTP0";
    case FS_DEV_HTP1:     return "HTP1";
    default:              return "UNKNOWN";
  }
}

const char* fs_profile_name(fs_hw_profile_t profile) {
  switch (profile) {
    case FS_PROFILE_AUTO:           return "auto";
    case FS_PROFILE_HOST_MOCK:      return "host_mock";
    case FS_PROFILE_PIXEL10_LAGUNA: return "laguna";
    case FS_PROFILE_PIXEL11_MALIBU: return "malibu";
    case FS_PROFILE_QCOM_IQ9075:    return "iq9075";
    default:                        return "unknown";
  }
}

const char* fs_op_type_name(fs_op_type_t type) {
  switch (type) {
    case FS_OP_GEMM:         return "GEMM";
    case FS_OP_PREFILL_GEMM: return "PREFILL_GEMM";
    case FS_OP_DECODE_GEMV:  return "DECODE_GEMV";
    case FS_OP_SWIGLU:       return "SWIGLU";
    case FS_OP_ATTN_SOFTMAX: return "ATTN_SOFTMAX";
    case FS_OP_ROPE:         return "ROPE";
    case FS_OP_RMS_NORM:     return "RMS_NORM";
    case FS_OP_VISION_CONV:  return "VISION_CONV";
    case FS_OP_ELEMENTWISE:  return "ELEMENTWISE";
    default:                 return "UNKNOWN_OP";
  }
}

/* Uncalibrated GPU peak/handoff for a known profile. A repeat apply must not
 * compound the previous call's fp16 peak or no-DMA-BUF handoff penalty. */
static void fs_profile_gpu_baseline(fs_hw_profile_t profile,
                                    float*          fp16,
                                    float*          handoff,
                                    int*            known) {
  switch (profile) {
    case FS_PROFILE_PIXEL10_LAGUNA:
      *fp16    = 2400.0f;
      *handoff = 10.0f;
      *known   = 1;
      break;
    case FS_PROFILE_PIXEL11_MALIBU:
    case FS_PROFILE_HOST_MOCK:
      *fp16    = 3600.0f;
      *handoff = 8.0f;
      *known   = 1;
      break;
    case FS_PROFILE_QCOM_IQ9075:
      *fp16    = 1536.0f;
      *handoff = 8.0f;
      *known   = 1;
      break;
    default:
      *fp16    = 0.0f;
      *handoff = 0.0f;
      *known   = 0;
      break;
  }
}

fs_status_t fs_topology_apply_vk_caps(fs_topology_t* topo, const fs_vk_gpu_caps_t* caps) {
  if (!topo || !caps) {
    return FS_ERR_INVALID_ARG;
  }
  fs_dev_info_t& gpu = topo->devices[FS_DEV_GPU_VK];

  const uint32_t managed_mask = FS_CAP_VK_SUBGROUP_OPS | FS_CAP_VK_COOP_MATRIX |
                                FS_CAP_VK_INT8_DOT | FS_CAP_VK_STORAGE_8_16 |
                                FS_CAP_VK_EXT_MEMORY_FD | FS_CAP_FP16 | FS_CAP_INT8 |
                                FS_CAP_DMABUF | FS_CAP_SYNC_FILE;
  const uint32_t mapped = fs_vk_caps_to_fs_cap_flags(caps);
  gpu.caps              = (gpu.caps & ~managed_mask) | (mapped & managed_mask);

  if (caps->device_name[0] != '\0' && !caps->is_mock) {
    fs_copy_str(gpu.name, sizeof(gpu.name), caps->device_name);
  }

  float base_fp16    = 0.0f;
  float base_handoff = 0.0f;
  int   profile_known = 0;
  fs_profile_gpu_baseline(topo->profile, &base_fp16, &base_handoff, &profile_known);
  if (!profile_known) {
    base_fp16 = gpu.peak_gflops_fp16;
  }

  if ((mapped & FS_CAP_VK_COOP_MATRIX) != 0u) {
    gpu.peak_gflops_fp16      = base_fp16 * 1.5f;
    gpu.peak_tops_int8        = 3.072f;
    topo->prefill_m_threshold = 16u;
  } else if ((mapped & FS_CAP_VK_INT8_DOT) != 0u) {
    gpu.peak_gflops_fp16      = base_fp16;
    gpu.peak_tops_int8        = 3.072f;
    topo->prefill_m_threshold = FS_DEFAULT_PREFILL_M;
  } else {
    gpu.peak_gflops_fp16      = base_fp16;
    gpu.peak_tops_int8        = 1.536f;
    topo->prefill_m_threshold = 48u;
  }

  if (caps->fence_handoff_p50_us > 0.0f) {
    gpu.handoff_overhead_us = caps->fence_handoff_p50_us;
  } else if (profile_known) {
    gpu.handoff_overhead_us = base_handoff;
  }

  if ((mapped & FS_CAP_DMABUF) == 0u) {
    gpu.caps &= ~(FS_CAP_DMABUF | FS_CAP_VK_EXT_MEMORY_FD);
    topo->global_caps &= ~FS_CAP_VK_EXT_MEMORY_FD;
    gpu.handoff_overhead_us += 18.0f;
  } else {
    topo->global_caps |= FS_CAP_VK_EXT_MEMORY_FD;
  }
  return FS_OK;
}

} /* extern "C" */
