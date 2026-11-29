/*
 * SOLAR-calibrated CPU vs GPU unpack/staging selector.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * CPU (ARMv9 NEON on aarch64 / scalar portable fallback) is the default and
 * permanent fallback with zero GPU dependency. GPU is selected only when
 * available + healthy, affordable (gpu_compute + submit_overhead < cpu_time),
 * and below the compositor contention threshold.
 */
#include "fs_solar_selector.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "fs_internal.h" /* fs_now_us() microsecond clock for the micro-benchmark */

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

fs_solar_calibration_t make_calibration(fs_hw_profile_t profile,
                                        const char*     soc,
                                        float           cpu_gflops,
                                        float           cpu_bw,
                                        float           cpu_launch,
                                        float           gpu_gflops,
                                        float           gpu_bw,
                                        float           submit_overhead,
                                        float           threshold) {
  fs_solar_calibration_t cal;
  std::memset(&cal, 0, sizeof(cal));
  cal.struct_size = static_cast<uint32_t>(sizeof(cal));
  cal.profile     = profile;
  std::snprintf(cal.soc_name, sizeof(cal.soc_name), "%s", soc);
  cal.cpu_gflops_fp16        = cpu_gflops;
  cal.cpu_mem_bw_gbps        = cpu_bw;
  cal.cpu_launch_overhead_us = cpu_launch;
  cal.gpu_gflops_fp16        = gpu_gflops;
  cal.gpu_mem_bw_gbps        = gpu_bw;
  cal.submit_overhead_us     = submit_overhead;
  cal.compositor_threshold   = threshold;
  return cal;
}

/* Returns a device-free fail-safe estimate when rates are degenerate
 * (non-finite/non-positive): the payload is treated as arbitrarily slow
 * instead of propagating NaN/negative times into the dispatch rule. */
constexpr float kEstimateFailSafeUs = 1.0e30f;

double dtype_bytes_per_elem(uint32_t raw) {
  switch (raw) {
    case FS_DTYPE_F32:  return 4.0;
    case FS_DTYPE_I32:  return 4.0;
    case FS_DTYPE_F16:  return 2.0;
    case FS_DTYPE_I8:   return 1.0;
    case FS_DTYPE_Q8_0: return 34.0 / 32.0;
    case FS_DTYPE_Q4_0: return 18.0 / 32.0;
    default:            return 4.0;
  }
}

/* Roofline estimate: max(compute_time, memory_time) + dispatch overhead.
 * Always returns a finite, non-negative time (kEstimateFailSafeUs when the
 * calibration rates or overhead are degenerate). */
float estimate_us(const fs_solar_calibration_t* cal,
                  const fs_solar_request_t*     req,
                  int                           gpu) {
  double flops = 0.0;
  double bytes = 0.0;
  if (req->payload_bytes > 0u) {
    bytes = static_cast<double>(req->payload_bytes);
    flops = bytes * 16.0; /* unpack/staging work scales with payload size */
  } else {
    const double m = static_cast<double>(req->m_dim > 0u ? req->m_dim : 1u);
    const double k = static_cast<double>(req->k_dim > 0u ? req->k_dim : 1u);
    const double n = static_cast<double>(req->n_dim > 0u ? req->n_dim : 1u);
    /* Copy raw bytes so an out-of-range caller dtype never load-UBs. */
    uint32_t dtype_raw = 0u;
    static_assert(sizeof(dtype_raw) == sizeof(req->weight_dtype),
                  "fs_dtype_t must be 32-bit");
    std::memcpy(&dtype_raw, &req->weight_dtype, sizeof(dtype_raw));
    const double wb = dtype_bytes_per_elem(dtype_raw);
    flops = 2.0 * m * k * n;
    bytes = (m * k + n * k) * wb + 2.0 * m * n * 4.0;
  }
  const double peak_gops = gpu ? static_cast<double>(cal->gpu_gflops_fp16)
                               : static_cast<double>(cal->cpu_gflops_fp16);
  const double bw_gbps   = gpu ? static_cast<double>(cal->gpu_mem_bw_gbps)
                               : static_cast<double>(cal->cpu_mem_bw_gbps);
  const double overhead   = gpu ? static_cast<double>(cal->submit_overhead_us)
                                : static_cast<double>(cal->cpu_launch_overhead_us);
  if (!(peak_gops > 0.0) || !std::isfinite(peak_gops) ||
      !(bw_gbps > 0.0) || !std::isfinite(bw_gbps) ||
      !(overhead >= 0.0) || !std::isfinite(overhead)) {
    return kEstimateFailSafeUs;
  }
  const double compute_us = (flops / (peak_gops * 1e9)) * 1e6;
  const double mem_us     = (bytes / (bw_gbps * 1e9)) * 1e6;
  const double base       = compute_us > mem_us ? compute_us : mem_us;
  const double total      = base + overhead;
  /* Anything beyond the fail-safe bound (or non-finite/negative) collapses
   * to it, so the float result can never be Inf/NaN/negative. */
  if (!std::isfinite(total) || !(total >= 0.0) || total > kEstimateFailSafeUs) {
    return kEstimateFailSafeUs;
  }
  return static_cast<float>(total);
}

/* ---- Scalar reference unpack kernels (always available, bit-exact) ---- */

__attribute__((unused)) void unpack_q8_0_scalar(const fs_block_q8_0_t* src,
                                                  uint32_t               num_blocks,
                                                  float*                 dst) {
  for (uint32_t b = 0; b < num_blocks; ++b) {
    const float scale = fs_f16_to_f32(src[b].d);
    float*      out   = dst + static_cast<size_t>(b) * FS_QK8_0;
    for (uint32_t i = 0; i < FS_QK8_0; ++i) {
      out[i] = scale * static_cast<float>(src[b].qs[i]);
    }
  }
}

__attribute__((unused)) void unpack_q4_0_scalar(const fs_block_q4_0_t* src,
                                                  uint32_t               num_blocks,
                                                  float*                 dst) {
  for (uint32_t b = 0; b < num_blocks; ++b) {
    const float scale = fs_f16_to_f32(src[b].d);
    float*      out   = dst + static_cast<size_t>(b) * FS_QK8_0;
    for (uint32_t j = 0; j < FS_QK8_0 / 2u; ++j) {
      const int lo = static_cast<int>(src[b].qs[j] & 0x0fu) - 8;
      const int hi = static_cast<int>(src[b].qs[j] >> 4u) - 8;
      out[j]       = scale * static_cast<float>(lo);
      out[j + 16u] = scale * static_cast<float>(hi);
    }
  }
}

#if defined(__aarch64__)
/* ---- NEON unpack kernels; bit-exact with the scalar references above ---- */

void unpack_q8_0_neon(const fs_block_q8_0_t* src, uint32_t num_blocks, float* dst) {
  for (uint32_t b = 0; b < num_blocks; ++b) {
    const float       scale = fs_f16_to_f32(src[b].d);
    const float32x4_t scale4 = vdupq_n_f32(scale);
    float*            out   = dst + static_cast<size_t>(b) * FS_QK8_0;
    /* Four 8-lane chunks: each int8x8 widens to 8 floats (two int32x4 groups). */
    for (uint32_t i = 0; i < FS_QK8_0; i += 8u) {
      const int8x8_t  q8  = vld1_s8(src[b].qs + i);
      const int16x8_t q16 = vmovl_s8(q8);
      vst1q_f32(out + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), scale4));
      vst1q_f32(out + i + 4u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), scale4));
    }
  }
}

void unpack_q4_0_neon(const fs_block_q4_0_t* src, uint32_t num_blocks, float* dst) {
  const uint8x16_t mask0f = vdupq_n_u8(0x0fu);
  const int16x8_t  bias8  = vdupq_n_s16(8);
  for (uint32_t b = 0; b < num_blocks; ++b) {
    const float       scale = fs_f16_to_f32(src[b].d);
    const float32x4_t scale4 = vdupq_n_f32(scale);
    float*            out   = dst + static_cast<size_t>(b) * FS_QK8_0;
    const uint8x16_t  q     = vld1q_u8(src[b].qs);
    const uint8x16_t  lo    = vandq_u8(q, mask0f);
    const uint8x16_t  hi    = vshrq_n_u8(q, 4);
    /* Two 8-byte halves; each widens to 8 int16 lanes (vmovl_u8 is portable
     * across Apple/LLVM NEON headers, unlike the vcvt_u8 spelling). */
    for (uint32_t c = 0; c < 2u; ++c) {
      const int16x8_t lo16 = vsubq_s16(vreinterpretq_s16_u16(
          vmovl_u8(c == 0u ? vget_low_u8(lo) : vget_high_u8(lo))), bias8);
      const int16x8_t hi16 = vsubq_s16(vreinterpretq_s16_u16(
          vmovl_u8(c == 0u ? vget_low_u8(hi) : vget_high_u8(hi))), bias8);
      /* Scalar layout: out[c*8 .. c*8+7] = lo, out[16 + c*8 ..] = hi. */
      vst1q_f32(out + c * 8u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), scale4));
      vst1q_f32(out + c * 8u + 4u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), scale4));
      vst1q_f32(out + 16u + c * 8u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), scale4));
      vst1q_f32(out + 16u + c * 8u + 4u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), scale4));
    }
  }
}
#endif /* __aarch64__ */

} /* namespace */

extern "C" {

fs_solar_calibration_t fs_solar_calibration_default(fs_hw_profile_t profile) {
  switch (profile) {
    case FS_PROFILE_PIXEL10_LAGUNA: /* Tensor G5: DXT-48-1536 + NEON */
      return make_calibration(FS_PROFILE_PIXEL10_LAGUNA, "laguna", 240.0f, 42.0f, 3.0f,
                             2400.0f, 54.0f, 75.0f, 0.6f);
    case FS_PROFILE_PIXEL11_MALIBU: /* Tensor G6: CXTP-48-1536 + NEON/SME2 */
      return make_calibration(FS_PROFILE_PIXEL11_MALIBU, "malibu", 320.0f, 56.0f, 2.5f,
                             3600.0f, 68.0f, 63.0f, 0.6f);
    case FS_PROFILE_HOST_MOCK:
    default:
      return make_calibration(FS_PROFILE_HOST_MOCK, "host_mock", 320.0f, 56.0f, 2.5f,
                             3600.0f, 68.0f, 63.0f, 0.6f);
  }
}

fs_solar_calibration_t fs_solar_calibration_host_mock(void) {
  return fs_solar_calibration_default(FS_PROFILE_HOST_MOCK);
}

fs_status_t fs_solar_calibration_validate(const fs_solar_calibration_t* cal) {
  if (!cal) {
    return FS_ERR_INVALID_ARG;
  }
  /* All six fields must be finite: NaN/Inf must never survive validation,
   * since the roofline estimator would otherwise emit Inf/NaN times. */
  if (!std::isfinite(cal->cpu_gflops_fp16) || !(cal->cpu_gflops_fp16 > 0.0f) ||
      !std::isfinite(cal->cpu_mem_bw_gbps) || !(cal->cpu_mem_bw_gbps > 0.0f) ||
      !std::isfinite(cal->gpu_gflops_fp16) || !(cal->gpu_gflops_fp16 > 0.0f) ||
      !std::isfinite(cal->gpu_mem_bw_gbps) || !(cal->gpu_mem_bw_gbps > 0.0f) ||
      !std::isfinite(cal->submit_overhead_us) || !(cal->submit_overhead_us >= 0.0f) ||
      !std::isfinite(cal->cpu_launch_overhead_us) || !(cal->cpu_launch_overhead_us >= 0.0f) ||
      !std::isfinite(cal->compositor_threshold) ||
      !(cal->compositor_threshold > 0.0f) || !(cal->compositor_threshold <= 1.0f)) {
    return FS_ERR_INVALID_ARG;
  }
  return FS_OK;
}

fs_status_t fs_solar_microbench_calibrate(fs_solar_calibration_t* out_cal,
                                          fs_hw_profile_t         profile_hint,
                                          uint32_t                iters) {
  if (!out_cal) {
    return FS_ERR_INVALID_ARG;
  }
  if (iters == 0u) {
    iters = 64u;
  }
  /* Bound the host benchmark so absurd iteration counts can't hang CI. */
  if (iters > 1000000u) {
    iters = 1000000u;
  }
  fs_solar_calibration_t cal = fs_solar_calibration_default(profile_hint);

  const uint32_t num_blocks = 4096u;
  const size_t   elems      = static_cast<size_t>(num_blocks) * FS_QK8_0;
  fs_block_q8_0_t* blocks   = static_cast<fs_block_q8_0_t*>(
      std::calloc(num_blocks, sizeof(fs_block_q8_0_t)));
  float* staging = static_cast<float*>(std::calloc(elems, sizeof(float)));
  if (!blocks || !staging) {
    std::free(blocks);
    std::free(staging);
    return FS_ERR_NO_MEMORY;
  }
  for (uint32_t b = 0; b < num_blocks; ++b) {
    blocks[b].d = 0x3c00u; /* FP16 1.0 scale */
    for (uint32_t i = 0; i < FS_QK8_0; ++i) {
      blocks[b].qs[i] = static_cast<int8_t>(static_cast<int>(i % 17u) - 8);
    }
  }

  const uint64_t t0 = fs_now_us();
  for (uint32_t it = 0; it < iters; ++it) {
    (void)fs_solar_cpu_unpack_q8_0(blocks, num_blocks, staging);
  }
  const uint64_t t1 = fs_now_us();
  const uint64_t elapsed_us = t1 > t0 ? (t1 - t0) : 1u;

  const double total_elems  = static_cast<double>(elems) * static_cast<double>(iters);
  const double elems_per_us = total_elems / static_cast<double>(elapsed_us);
  const double gb_s         = (elems_per_us * static_cast<double>(sizeof(float))) / 1e3;
  if (gb_s > 0.05) {
    cal.cpu_mem_bw_gbps = static_cast<float>(gb_s);
    /* Rough FP16 peak proxy: 16 FP32 elems per cycle-equivalent at 2 GHz. */
    cal.cpu_gflops_fp16 = static_cast<float>((elems_per_us / 1e3) * 2.0);
    if (!(cal.cpu_gflops_fp16 > 1.0f)) {
      cal.cpu_gflops_fp16 = 64.0f;
    }
  }

  std::free(blocks);
  std::free(staging);
  *out_cal = cal;
  return FS_OK;
}

fs_status_t fs_solar_calibration_format_json(const fs_solar_calibration_t* cal,
                                             char*                         out_buf,
                                             size_t                        buf_size,
                                             size_t*                       out_written) {
  if (!cal || !out_buf || buf_size == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const int n = std::snprintf(
      out_buf, buf_size,
      "{\"profile\":\"%s\",\"soc_name\":\"%s\",\"cpu_gflops_fp16\":%.4f,"
      "\"cpu_mem_bw_gbps\":%.4f,\"cpu_launch_overhead_us\":%.4f,"
      "\"gpu_gflops_fp16\":%.4f,\"gpu_mem_bw_gbps\":%.4f,"
      "\"submit_overhead_us\":%.4f,\"compositor_threshold\":%.4f}\n",
      fs_profile_name(cal->profile), cal->soc_name,
      static_cast<double>(cal->cpu_gflops_fp16), static_cast<double>(cal->cpu_mem_bw_gbps),
      static_cast<double>(cal->cpu_launch_overhead_us), static_cast<double>(cal->gpu_gflops_fp16),
      static_cast<double>(cal->gpu_mem_bw_gbps), static_cast<double>(cal->submit_overhead_us),
      static_cast<double>(cal->compositor_threshold));
  if (n < 0 || static_cast<size_t>(n) >= buf_size) {
    return FS_ERR_OVERFLOW;
  }
  if (out_written) {
    *out_written = static_cast<size_t>(n);
  }
  return FS_OK;
}

fs_solar_request_t fs_solar_request_default(void) {
  fs_solar_request_t req;
  std::memset(&req, 0, sizeof(req));
  req.m_dim                 = 1u;
  req.k_dim                 = 1024u;
  req.n_dim                 = 1024u;
  req.payload_bytes         = 0u;
  req.weight_dtype          = FS_DTYPE_Q8_0;
  req.gpu_available         = 0;
  req.gpu_healthy           = 0;
  req.compositor_contention = 0.0f;
  return req;
}

float fs_solar_estimate_cpu_us(const fs_solar_calibration_t* cal,
                               const fs_solar_request_t*     req) {
  if (!cal || !req) {
    return 0.0f;
  }
  return estimate_us(cal, req, 0);
}

float fs_solar_estimate_gpu_compute_us(const fs_solar_calibration_t* cal,
                                       const fs_solar_request_t*     req) {
  if (!cal || !req) {
    return 0.0f;
  }
  const double wrapped = static_cast<double>(estimate_us(cal, req, 1)) -
                         static_cast<double>(cal->submit_overhead_us);
  if (!std::isfinite(wrapped) || !(wrapped >= 0.0)) {
    return 0.0f;
  }
  return static_cast<float>(wrapped);
}

fs_status_t fs_solar_select(const fs_solar_calibration_t* cal,
                            const fs_solar_request_t*     req,
                            fs_solar_decision_t*          out_decision) {
  if (!cal || !req || !out_decision) {
    return FS_ERR_INVALID_ARG;
  }
  if (fs_solar_calibration_validate(cal) != FS_OK) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_decision, 0, sizeof(*out_decision));
  out_decision->cpu_time_us          = estimate_us(cal, req, 0);
  /* Clamp the derived compute time below at 0: with a fail-safe/saturated
   * GPU estimate and a very large overhead the subtraction must never
   * produce a negative compute time. */
  const double gpu_compute = static_cast<double>(estimate_us(cal, req, 1)) -
                             static_cast<double>(cal->submit_overhead_us);
  out_decision->gpu_compute_us       = static_cast<float>(
      gpu_compute > 0.0 ? gpu_compute : 0.0);
  out_decision->gpu_time_us          = out_decision->gpu_compute_us + cal->submit_overhead_us;
  out_decision->submit_overhead_us   = cal->submit_overhead_us;
  out_decision->compositor_contention = req->compositor_contention;
  out_decision->compositor_threshold  = cal->compositor_threshold;

  /* CPU is the default; only an explicit GPU win can override it. */
  out_decision->backend = FS_UNPACK_BACKEND_CPU;
  out_decision->reason  = FS_SOLAR_REASON_CPU_DEFAULT;

  if (req->m_dim == 0u && req->payload_bytes == 0u) {
    return FS_OK; /* No work: stay on CPU. */
  }
  /* GPU flags are a strict ==1 contract: any other value (0, 2, -1, ...)
   * means the caller did not positively confirm availability/health. */
  if (req->gpu_available != 1) {
    out_decision->reason = FS_SOLAR_REASON_GPU_UNAVAILABLE;
    return FS_OK;
  }
  if (req->gpu_healthy != 1) {
    out_decision->reason = FS_SOLAR_REASON_GPU_UNHEALTHY;
    return FS_OK;
  }
  /* Contention must be a well-formed fraction strictly below the threshold:
   * NaN, negative, or >= threshold all fail closed to CPU. */
  if (!(req->compositor_contention >= 0.0f) ||
      !(req->compositor_contention < cal->compositor_threshold)) {
    out_decision->reason = FS_SOLAR_REASON_COMPOSITOR_BUSY;
    return FS_OK;
  }
  /* Belt-and-braces: degenerate estimates never permit a GPU dispatch. */
  if (!std::isfinite(out_decision->cpu_time_us) ||
      !std::isfinite(out_decision->gpu_time_us)) {
    out_decision->reason = FS_SOLAR_REASON_CPU_FASTER;
    return FS_OK;
  }
  if (!(out_decision->gpu_time_us < out_decision->cpu_time_us)) {
    out_decision->reason = FS_SOLAR_REASON_CPU_FASTER;
    return FS_OK;
  }
  out_decision->backend = FS_UNPACK_BACKEND_GPU_VK;
  out_decision->reason  = FS_SOLAR_REASON_GPU_SELECTED;
  return FS_OK;
}

const char* fs_unpack_backend_name(fs_unpack_backend_t backend) {
  switch (backend) {
    case FS_UNPACK_BACKEND_CPU:    return "CPU";
    case FS_UNPACK_BACKEND_GPU_VK: return "GPU_VK";
    default:                       return "UNKNOWN_BACKEND";
  }
}

const char* fs_solar_reason_name(fs_solar_reason_t reason) {
  switch (reason) {
    case FS_SOLAR_REASON_CPU_DEFAULT:     return "CPU_DEFAULT";
    case FS_SOLAR_REASON_GPU_SELECTED:    return "GPU_SELECTED";
    case FS_SOLAR_REASON_CPU_FASTER:      return "CPU_FASTER";
    case FS_SOLAR_REASON_COMPOSITOR_BUSY: return "COMPOSITOR_BUSY";
    case FS_SOLAR_REASON_GPU_UNAVAILABLE: return "GPU_UNAVAILABLE";
    case FS_SOLAR_REASON_GPU_UNHEALTHY:   return "GPU_UNHEALTHY";
    default:                              return "UNKNOWN_REASON";
  }
}

fs_status_t fs_solar_cpu_unpack_q8_0(const fs_block_q8_0_t* src_blocks,
                                     uint32_t               num_blocks,
                                     float*                 dst_f32) {
  if (!src_blocks || !dst_f32 || num_blocks == 0u) {
    return FS_ERR_INVALID_ARG;
  }
#if defined(__aarch64__)
  unpack_q8_0_neon(src_blocks, num_blocks, dst_f32);
#else
  unpack_q8_0_scalar(src_blocks, num_blocks, dst_f32);
#endif
  return FS_OK;
}

fs_status_t fs_solar_cpu_unpack_q4_0(const fs_block_q4_0_t* src_blocks,
                                     uint32_t               num_blocks,
                                     float*                 dst_f32) {
  if (!src_blocks || !dst_f32 || num_blocks == 0u) {
    return FS_ERR_INVALID_ARG;
  }
#if defined(__aarch64__)
  unpack_q4_0_neon(src_blocks, num_blocks, dst_f32);
#else
  unpack_q4_0_scalar(src_blocks, num_blocks, dst_f32);
#endif
  return FS_OK;
}

fs_status_t fs_solar_cpu_unpack_staging(const void*    src_packed,
                                        fs_dtype_t     dtype,
                                        uint32_t       num_blocks,
                                        void*          dst_staging,
                                        size_t         dst_capacity_bytes) {
  if (!src_packed || !dst_staging || num_blocks == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  /* Overflow guard: on 32-bit size_t the byte count could wrap. */
  constexpr size_t kBlockBytes = FS_QK8_0 * sizeof(float);
  if (static_cast<size_t>(num_blocks) > SIZE_MAX / kBlockBytes) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t need = static_cast<size_t>(num_blocks) * kBlockBytes;
  if (dst_capacity_bytes < need) {
    return FS_ERR_INVALID_ARG;
  }
  /* Compare raw dtype bytes: an out-of-range dtype must never load-UB. */
  uint32_t dtype_raw = 0u;
  std::memcpy(&dtype_raw, &dtype, sizeof(dtype_raw));
  if (dtype_raw == FS_DTYPE_Q8_0) {
    return fs_solar_cpu_unpack_q8_0(static_cast<const fs_block_q8_0_t*>(src_packed),
                                    num_blocks,
                                    static_cast<float*>(dst_staging));
  }
  if (dtype_raw == FS_DTYPE_Q4_0) {
    return fs_solar_cpu_unpack_q4_0(static_cast<const fs_block_q4_0_t*>(src_packed),
                                    num_blocks,
                                    static_cast<float*>(dst_staging));
  }
  if (dtype_raw == FS_DTYPE_F32) {
    std::memcpy(dst_staging, src_packed, need);
    return FS_OK;
  }
  return FS_ERR_UNSUPPORTED;
}

fs_status_t fs_solar_stage_into_dmabuf(fs_dmabuf_t* dst_buf,
                                       size_t       byte_offset,
                                       const void*  src_packed,
                                       fs_dtype_t   dtype,
                                       uint32_t     num_blocks) {
  if (!dst_buf || !dst_buf->host_ptr || !src_packed || num_blocks == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  constexpr size_t kBlockBytes = FS_QK8_0 * sizeof(float);
  if (static_cast<size_t>(num_blocks) > SIZE_MAX / kBlockBytes) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t need = static_cast<size_t>(num_blocks) * kBlockBytes;
  if (byte_offset > dst_buf->size || need > dst_buf->size - byte_offset) {
    return FS_ERR_INVALID_ARG;
  }
  uint8_t* staging = static_cast<uint8_t*>(dst_buf->host_ptr) + byte_offset;
  return fs_solar_cpu_unpack_staging(src_packed, dtype, num_blocks, staging, need);
}

} /* extern "C" */
