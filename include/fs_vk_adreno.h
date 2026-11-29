/*
 * freesched - Adreno 663 Vulkan Compute & Zero-Copy DMA-BUF Capability API
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 clean-room public header with zero Vulkan SDK or vendor
 * library dependencies. Provides:
 *   - Portable Adreno 663 / Vulkan compute capability snapshot (subgroups,
 *     VK_KHR_cooperative_matrix, VK_KHR_shader_integer_dot_product / DP4A,
 *     8/16-bit storage, FP16/INT8, DMA-BUF & sync_file zero-copy latency).
 *   - Calibrated mock capability fixtures for offline CI & router testing.
 *   - Live Linux dlopen(libvulkan.so.1) + /dev/dma_heap/system micro-probe.
 *   - Topology & context calibration hooks for FS_PROFILE_QCOM_IQ9075.
 */
#ifndef FS_VK_ADRENO_H_
#define FS_VK_ADRENO_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standard PCI/Khronos GPU vendor IDs */
#define FS_VK_VENDOR_ID_IMAGINATION 0x1010u
#define FS_VK_VENDOR_ID_QUALCOMM    0x5143u

#define FS_VK_MAX_COOP_MATRIX_PROPS 8u

/* Khronos VkSubgroupFeatureFlagBits mirrors */
#define FS_VK_SUBGROUP_FEATURE_BASIC_BIT            (1u << 0)
#define FS_VK_SUBGROUP_FEATURE_VOTE_BIT             (1u << 1)
#define FS_VK_SUBGROUP_FEATURE_ARITHMETIC_BIT       (1u << 2)
#define FS_VK_SUBGROUP_FEATURE_BALLOT_BIT           (1u << 3)
#define FS_VK_SUBGROUP_FEATURE_SHUFFLE_BIT          (1u << 4)
#define FS_VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT (1u << 5)
#define FS_VK_SUBGROUP_FEATURE_CLUSTERED_BIT        (1u << 6)
#define FS_VK_SUBGROUP_FEATURE_QUAD_BIT             (1u << 7)

#define FS_VK_SHADER_STAGE_COMPUTE_BIT              0x00000020u

/* Khronos VkComponentTypeKHR mirrors (subset used for ML compute tiles) */
typedef enum fs_vk_component_type {
  FS_VK_COMP_FLOAT16 = 0,
  FS_VK_COMP_FLOAT32 = 1,
  FS_VK_COMP_FLOAT64 = 2,
  FS_VK_COMP_SINT8   = 3,
  FS_VK_COMP_SINT16  = 4,
  FS_VK_COMP_SINT32  = 5,
  FS_VK_COMP_SINT64  = 6,
  FS_VK_COMP_UINT8   = 7,
  FS_VK_COMP_UINT16  = 8,
  FS_VK_COMP_UINT32  = 9,
  FS_VK_COMP_UINT64  = 10
} fs_vk_component_type_t;

typedef struct fs_vk_coop_matrix_prop {
  uint32_t m_size;
  uint32_t n_size;
  uint32_t k_size;
  uint32_t a_type;
  uint32_t b_type;
  uint32_t c_type;
  uint32_t result_type;
  int      saturating_accumulation;
  uint32_t scope;
} fs_vk_coop_matrix_prop_t;

typedef enum fs_vk_adreno_fixture {
  FS_ADRENO663_FIXTURE_FULL        = 0, /* Subgroup64 + DP4A/u8dot + 8/16b + DMA-BUF + sync_fd */
  FS_ADRENO663_FIXTURE_COOP_MATRIX = 1, /* FULL + VK_KHR_cooperative_matrix FP16/INT8 tiles */
  FS_ADRENO663_FIXTURE_MINIMAL     = 2, /* Subgroup64 + FP16 + DMA-BUF, no DP4A/coop-matrix */
  FS_ADRENO663_FIXTURE_NO_DMABUF   = 3, /* Compute only, missing DMA-BUF/sync_fd (fail-closed) */
  FS_ADRENO663_FIXTURE_QCS9075_EVK = 4  /* Calibrated to measured QCS9075 EVK Adreno 663 silicon */
} fs_vk_adreno_fixture_t;

typedef struct fs_vk_gpu_caps {
  uint32_t struct_size;
  int      is_mock;
  int      hw_probe_ok;
  uint32_t vendor_id;
  uint32_t device_id;
  uint32_t api_version;
  uint32_t driver_version;
  uint32_t driver_id;
  char     driver_name[256];
  char     device_name[256];

  /* Subgroup compute properties */
  uint32_t subgroup_size;
  uint32_t subgroup_stages;
  uint32_t subgroup_ops;

  /* Cooperative matrix (VK_KHR_cooperative_matrix) */
  int                      has_coop_matrix;
  uint32_t                 coop_matrix_count;
  fs_vk_coop_matrix_prop_t coop_matrix_props[FS_VK_MAX_COOP_MATRIX_PROPS];

  /* Integer dot product (VK_KHR_shader_integer_dot_product / DP4A / u8dot) */
  int has_int8_dot_ext;
  int has_int8_dot_4x8_signed;
  int has_int8_dot_4x8_unsigned;
  int has_int8_dot_4x8_mixed;

  /* 8/16-bit storage & FP16/INT8 arithmetic */
  int has_storage_8bit;
  int has_storage_16bit;
  int has_shader_float16;
  int has_shader_int8;

  /* External memory & explicit sync extensions */
  int      has_ext_memory_fd;
  int      has_ext_memory_dmabuf;
  int      has_ext_semaphore_fd;
  int      has_buffer_device_address;
  int      dmabuf_import_ok;
  int      sync_file_ok;
  uint32_t dmabuf_memory_type_bits;

  /* Linux kernel device-node presence (read-only access() checks) */
  int has_kgsl_node;
  int has_dri_render_node;
  int has_dma_heap_system;
  int has_fastrpc_cdsp0;
  int has_fastrpc_cdsp1;

  /* Measured zero-copy sync & fence round-trip latency (microseconds) */
  float    dma_sync_latency_us;
  float    fence_handoff_min_us;
  float    fence_handoff_p50_us;
  float    fence_handoff_p95_us;
  float    fence_handoff_max_us;
  uint32_t measured_iters;
} fs_vk_gpu_caps_t;

/* Deterministic mock Adreno 663 capability fixture generator (for CI / offline calibration). */
fs_vk_gpu_caps_t fs_vk_adreno663_mock_caps(fs_vk_adreno_fixture_t fixture);

/* Maps structured Vulkan capabilities onto freesched enum fs_cap_flags bits. */
uint32_t fs_vk_caps_to_fs_cap_flags(const fs_vk_gpu_caps_t* caps);

/*
 * Live Linux Adreno 663 Vulkan compute & DMA-BUF micro-probe.
 *   - loader_path: NULL -> "libvulkan.so.1" (fallback "libvulkan.so")
 *   - heap_path:   NULL -> "/dev/dma_heap/system"
 *   - iters:       timed fence/sync round-trip iterations (0 -> default 16)
 *   - allow_mock_fallback: 1 -> return FS_ADRENO663_FIXTURE_FULL when Vulkan/DMA-BUF unavailable
 */
fs_status_t fs_vk_adreno663_probe_live(const char*       loader_path,
                                       const char*       heap_path,
                                       uint32_t          iters,
                                       int               allow_mock_fallback,
                                       fs_vk_gpu_caps_t* out_caps);

/* Formats a compact, deterministic JSON object describing `caps`. */
fs_status_t fs_vk_gpu_caps_format_json(const fs_vk_gpu_caps_t* caps,
                                       char*                   buf,
                                       size_t                  buf_size);

/*
 * Calibrates FS_DEV_GPU_VK and global DMA-BUF/sync caps in `topo` or `ctx`
 * from live probe or mock Adreno 663 capability results.
 */
fs_status_t fs_topology_apply_vk_caps(fs_topology_t*          topo,
                                      const fs_vk_gpu_caps_t* caps);

fs_status_t fs_context_calibrate_vk_caps(fs_context_t*           ctx,
                                         const fs_vk_gpu_caps_t* caps);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_VK_ADRENO_H_ */
