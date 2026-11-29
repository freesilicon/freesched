/*
 * fs_solar_selector - SOLAR-Calibrated CPU vs GPU Unpack/Staging Selector
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 header (zero external dependencies).
 *
 * Implements freesilicon/freesched#3: a cost-based heterogeneous backend
 * selector for MoE expert unpacking/staging and compute routing into shared
 * DMA-BUF buffers.
 *
 * Invariants:
 *   1. ARMv9 CPU (NEON on aarch64, scalar portable fallback otherwise) is
 *      ALWAYS the default backend and the permanent fallback. The CPU path
 *      has zero GPU dependency and works cleanly on headless/no-GPU boots.
 *   2. GPU (FS_UNPACK_BACKEND_GPU_VK) is selected ONLY when ALL of the
 *      following hold:
 *        - GPU backend is available and healthy,
 *        - gpu_compute_us + submit_overhead_us < cpu_time_us for the target
 *          payload/batch shape (M=1 decode vs M>=64 prefill/attention/vision),
 *        - compositor contention is strictly below the calibrated threshold.
 *      Otherwise the selector falls back automatically to CPU with an
 *      explicit reason (fs_solar_reason_t).
 *   3. Per-SoC calibration (fs_solar_calibration_t) captures CPU/GPU
 *      throughput, GPU submit + sync_file fence launch overhead
 *      (submit_overhead_us), and the compositor contention threshold, with
 *      clean-room defaults for Tensor G5 (laguna) and Tensor G6 (malibu).
 *
 * This header is additive: it does not modify the frozen freesched ABI.
 */
#ifndef FS_SOLAR_SELECTOR_H_
#define FS_SOLAR_SELECTOR_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Clean-room profile aliases (same values as fs_hw_profile_t entries). */
#define FS_PROFILE_GOOGLE_LAGUNA FS_PROFILE_PIXEL10_LAGUNA
#define FS_PROFILE_GOOGLE_MALIBU  FS_PROFILE_PIXEL11_MALIBU

/* =========================================================================
 * Backend & Reason Enums
 * ========================================================================= */

typedef enum fs_unpack_backend {
  FS_UNPACK_BACKEND_CPU     = 0, /* ARMv9 CPU NEON / scalar (default + fallback) */
  FS_UNPACK_BACKEND_GPU_VK  = 1  /* Vulkan GPU staged path (gated, never default) */
} fs_unpack_backend_t;

typedef enum fs_solar_reason {
  FS_SOLAR_REASON_CPU_DEFAULT       = 0, /* CPU is default (no work / zero payload) */
  FS_SOLAR_REASON_GPU_SELECTED      = 1, /* GPU won the cost comparison */
  FS_SOLAR_REASON_CPU_FASTER        = 2, /* gpu_compute + submit_overhead >= cpu_time */
  FS_SOLAR_REASON_COMPOSITOR_BUSY   = 3, /* contention >= threshold (frame pressure) */
  FS_SOLAR_REASON_GPU_UNAVAILABLE   = 4, /* GPU not online (headless / no-GPU boot) */
  FS_SOLAR_REASON_GPU_UNHEALTHY     = 5  /* GPU online but faulted / errored fence */
} fs_solar_reason_t;

/* =========================================================================
 * Per-SoC SOLAR Calibration Profile
 * ========================================================================= */

/*
 * Clean-room calibration constants. Throughputs are peak steady-state rates
 * used by the roofline estimator; submit_overhead_us is the measured GPU
 * command-submit + sync_file fence launch overhead; compositor_threshold is
 * the maximum tolerable display/compositor contention fraction (0..1) for
 * which a GPU dispatch is still allowed.
 */
typedef struct fs_solar_calibration {
  uint32_t         struct_size;           /* Optional: sizeof(fs_solar_calibration_t) or 0 */
  fs_hw_profile_t  profile;               /* SoC profile this calibration targets */
  char             soc_name[FS_MAX_NAME_LEN];
  float            cpu_gflops_fp16;       /* CPU peak FP16 throughput (GFLOP/s) */
  float            cpu_mem_bw_gbps;       /* CPU sustained staging bandwidth (GB/s) */
  float            cpu_launch_overhead_us;/* CPU dispatch overhead (us) */
  float            gpu_gflops_fp16;       /* GPU peak FP16 throughput (GFLOP/s) */
  float            gpu_mem_bw_gbps;       /* GPU staging bandwidth (GB/s) */
  float            submit_overhead_us;    /* GPU submit + sync_file fence overhead (us) */
  float            compositor_threshold;  /* Max contention fraction for GPU dispatch (0,1] */
} fs_solar_calibration_t;

/* =========================================================================
 * Selector Request & Decision
 * ========================================================================= */

typedef struct fs_solar_request {
  uint32_t   m_dim;                 /* Batch rows M (1 = decode, >=64 = prefill/vision) */
  uint32_t   k_dim;                 /* Inner dimension K (ignored when payload_bytes != 0) */
  uint32_t   n_dim;                 /* Output dimension N (ignored when payload_bytes != 0) */
  uint64_t   payload_bytes;         /* Exact staging payload bytes; 0 -> derive from dims */
  fs_dtype_t weight_dtype;          /* Weight dtype for bytes-per-elem estimate */
  int        gpu_available;         /* exactly 1 = GPU online; any other value fails closed */
  int        gpu_healthy;           /* exactly 1 = fault-free; any other value fails closed */
  float      compositor_contention; /* Contention fraction; must be finite and in [0,threshold) */
} fs_solar_request_t;

typedef struct fs_solar_decision {
  fs_unpack_backend_t backend;            /* Selected backend (CPU unless GPU gate passes) */
  fs_solar_reason_t   reason;             /* Why the backend was selected */
  float               cpu_time_us;        /* Estimated CPU unpack/staging time */
  float               gpu_compute_us;     /* Estimated GPU compute/staging time (no overhead) */
  float               gpu_time_us;        /* gpu_compute_us + submit_overhead_us */
  float               submit_overhead_us; /* Overhead added to the GPU estimate */
  float               compositor_contention;
  float               compositor_threshold;
} fs_solar_decision_t;

/* =========================================================================
 * Calibration API
 * ========================================================================= */

/* Returns clean-room defaults; profiles laguna/malibu/host_mock are supported. */
fs_solar_calibration_t fs_solar_calibration_default(fs_hw_profile_t profile);
fs_solar_calibration_t fs_solar_calibration_host_mock(void);

/* Validates a calibration profile (throughputs > 0, threshold in (0,1]). */
fs_status_t fs_solar_calibration_validate(const fs_solar_calibration_t* cal);

/*
 * Host-runnable micro-benchmark: times the CPU scalar unpack/staging helper
 * on this host and fills cpu_gflops_fp16 / cpu_mem_bw_gbps (and keeps the
 * profile defaults for the GPU-side constants). Returns FS_ERR_INVALID_ARG
 * when out_cal is NULL. Deterministic and safe on headless hosts; it never
 * touches a device, so it runs identically in CI.
 */
fs_status_t fs_solar_microbench_calibrate(fs_solar_calibration_t* out_cal,
                                          fs_hw_profile_t         profile_hint,
                                          uint32_t                iters);

/* Serializes a calibration profile as canonical JSON (newline-terminated). */
fs_status_t fs_solar_calibration_format_json(const fs_solar_calibration_t* cal,
                                             char*                         out_buf,
                                             size_t                        buf_size,
                                             size_t*                       out_written);

/* =========================================================================
 * Cost Estimators & Selector
 * ========================================================================= */

fs_solar_request_t fs_solar_request_default(void);

float fs_solar_estimate_cpu_us(const fs_solar_calibration_t* cal,
                               const fs_solar_request_t*     req);
float fs_solar_estimate_gpu_compute_us(const fs_solar_calibration_t* cal,
                                       const fs_solar_request_t*     req);

/*
 * Applies the dynamic dispatch rule. Never fails closed to a GPU dispatch:
 * any unmet gate yields FS_UNPACK_BACKEND_CPU with the matching reason.
 */
fs_status_t fs_solar_select(const fs_solar_calibration_t* cal,
                            const fs_solar_request_t*     req,
                            fs_solar_decision_t*          out_decision);

const char* fs_unpack_backend_name(fs_unpack_backend_t backend);
const char* fs_solar_reason_name(fs_solar_reason_t reason);

/* =========================================================================
 * CPU Unpack / Staging Helpers (DMA-BUF staging buffer destination)
 * =========================================================================
 *
 * Dequantize packed Q4_0/Q8_0 blocks into a contiguous FP32 staging buffer
 * (typically the host-mapped view of a DMA-BUF staging buffer). The aarch64
 * build uses NEON intrinsics; every other target uses the scalar reference.
 * Both paths are bit-exact with each other.
 */

/* Dequantizes num_blocks Q8_0 blocks into dst_f32 (num_blocks * FS_QK8_0 floats). */
fs_status_t fs_solar_cpu_unpack_q8_0(const fs_block_q8_0_t* src_blocks,
                                     uint32_t               num_blocks,
                                     float*                 dst_f32);

/* Dequantizes num_blocks Q4_0 blocks into dst_f32 (num_blocks * FS_QK8_0 floats). */
fs_status_t fs_solar_cpu_unpack_q4_0(const fs_block_q4_0_t* src_blocks,
                                     uint32_t               num_blocks,
                                     float*                 dst_f32);

/*
 * Generic staging helper: dequantizes into a bounded staging buffer.
 * dst_capacity_bytes must be >= num_blocks * FS_QK8_0 * sizeof(float).
 * For FS_DTYPE_Q8_0 / FS_DTYPE_Q4_0 the payload is dequantized; for
 * FS_DTYPE_F32 the payload is copied verbatim; anything else is rejected
 * with FS_ERR_UNSUPPORTED. src_packed must point to num_blocks packed blocks.
 */
fs_status_t fs_solar_cpu_unpack_staging(const void*    src_packed,
                                        fs_dtype_t     dtype,
                                        uint32_t       num_blocks,
                                        void*          dst_staging,
                                        size_t         dst_capacity_bytes);

/*
 * Stages num_blocks Q8_0/Q4_0 blocks directly into a DMA-BUF descriptor's
 * host-mapped staging buffer at byte_offset. Returns FS_ERR_INVALID_ARG when
 * the buffer is not CPU-mapped or the range exceeds the buffer size.
 */
fs_status_t fs_solar_stage_into_dmabuf(fs_dmabuf_t*    dst_buf,
                                       size_t          byte_offset,
                                       const void*     src_packed,
                                       fs_dtype_t      dtype,
                                       uint32_t        num_blocks);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_SOLAR_SELECTOR_H_ */
