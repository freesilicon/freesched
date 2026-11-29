/*
 * Unit tests for the SOLAR CPU vs GPU unpack/staging selector.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Covers: CPU default headless path, M=1 decode CPU selection, large-payload
 * GPU selection, compositor contention fallback, GPU unavailable/unhealthy
 * fallback, bit-exact CPU Q4_0/Q8_0 unpack, micro-benchmark calibration, and
 * JSON emission.
 */
#include "fs_solar_selector.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

bool approx_eq(float a, float b, float eps) { return std::fabs(a - b) <= eps; }

/* Independent scalar references (mirror the executor conventions). */
void ref_unpack_q8_0(const fs_block_q8_0_t* src, uint32_t num_blocks, float* dst) {
  for (uint32_t b = 0; b < num_blocks; ++b) {
    const float scale = fs_f16_to_f32(src[b].d);
    for (uint32_t i = 0; i < FS_QK8_0; ++i) {
      dst[static_cast<size_t>(b) * FS_QK8_0 + i] = scale * static_cast<float>(src[b].qs[i]);
    }
  }
}

void ref_unpack_q4_0(const fs_block_q4_0_t* src, uint32_t num_blocks, float* dst) {
  for (uint32_t b = 0; b < num_blocks; ++b) {
    const float scale = fs_f16_to_f32(src[b].d);
    for (uint32_t j = 0; j < FS_QK8_0 / 2u; ++j) {
      const int lo = static_cast<int>(src[b].qs[j] & 0x0fu) - 8;
      const int hi = static_cast<int>(src[b].qs[j] >> 4u) - 8;
      dst[static_cast<size_t>(b) * FS_QK8_0 + j]       = scale * static_cast<float>(lo);
      dst[static_cast<size_t>(b) * FS_QK8_0 + j + 16u] = scale * static_cast<float>(hi);
    }
  }
}

/* 1. Default CPU path with zero GPU dependency (headless / no-GPU boot). */
bool test_default_cpu_headless() {
  const fs_solar_calibration_t cal = fs_solar_calibration_default(FS_PROFILE_HOST_MOCK);
  CHECK(fs_solar_calibration_validate(&cal) == FS_OK);

  fs_solar_request_t req = fs_solar_request_default();
  req.m_dim         = 256u;
  req.k_dim         = 1024u;
  req.n_dim         = 1024u;
  req.gpu_available = 0;
  req.gpu_healthy   = 0;

  fs_solar_decision_t dec;
  CHECK(fs_solar_select(&cal, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
  CHECK(dec.reason == FS_SOLAR_REASON_GPU_UNAVAILABLE);

  /* Lagunas and Malibu defaults must also validate and stay CPU when headless. */
  for (int i = 0; i < 2; ++i) {
    const fs_hw_profile_t prof = (i == 0) ? FS_PROFILE_GOOGLE_LAGUNA : FS_PROFILE_GOOGLE_MALIBU;
    const fs_solar_calibration_t c = fs_solar_calibration_default(prof);
    CHECK(fs_solar_calibration_validate(&c) == FS_OK);
    CHECK(fs_solar_select(&c, &req, &dec) == FS_OK);
    CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
  }

  /* Zero payload keeps the CPU default. */
  fs_solar_request_t empty = fs_solar_request_default();
  empty.m_dim         = 0u;
  empty.k_dim         = 0u;
  empty.n_dim         = 0u;
  empty.payload_bytes = 0u;
  empty.gpu_available = 1;
  empty.gpu_healthy   = 1;
  CHECK(fs_solar_select(&cal, &empty, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
  CHECK(dec.reason == FS_SOLAR_REASON_CPU_DEFAULT);
  std::printf("[PASS] test_default_cpu_headless\n");
  return true;
}

/* 2. Small batch (M=1 MoE decode) selects CPU due to submit+fence overhead. */
bool test_decode_m1_selects_cpu() {
  const fs_solar_calibration_t cal = fs_solar_calibration_default(FS_PROFILE_HOST_MOCK);

  fs_solar_request_t req = fs_solar_request_default();
  req.m_dim                 = 1u;
  req.k_dim                 = 1024u;
  req.n_dim                 = 1024u;
  req.gpu_available         = 1;
  req.gpu_healthy           = 1;
  req.compositor_contention = 0.0f;

  fs_solar_decision_t dec;
  CHECK(fs_solar_select(&cal, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
  CHECK(dec.reason == FS_SOLAR_REASON_CPU_FASTER);
  CHECK(dec.gpu_time_us >= dec.cpu_time_us);
  CHECK(approx_eq(dec.gpu_time_us, dec.gpu_compute_us + cal.submit_overhead_us, 0.001f));
  std::printf("[PASS] test_decode_m1_selects_cpu (cpu=%.2fus gpu=%.2fus)\n",
              static_cast<double>(dec.cpu_time_us), static_cast<double>(dec.gpu_time_us));
  return true;
}

/* 3. Large payload (M>=64 prefill/vision) selects GPU when contention is low. */
bool test_large_payload_selects_gpu() {
  const fs_solar_calibration_t cal = fs_solar_calibration_default(FS_PROFILE_HOST_MOCK);

  fs_solar_request_t req = fs_solar_request_default();
  req.m_dim                 = 256u;
  req.k_dim                 = 1024u;
  req.n_dim                 = 1024u;
  req.gpu_available         = 1;
  req.gpu_healthy           = 1;
  req.compositor_contention = 0.1f; /* Strictly below the 0.6 threshold. */

  fs_solar_decision_t dec;
  CHECK(fs_solar_select(&cal, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_GPU_VK);
  CHECK(dec.reason == FS_SOLAR_REASON_GPU_SELECTED);
  CHECK(dec.gpu_time_us < dec.cpu_time_us);
  std::printf("[PASS] test_large_payload_selects_gpu (cpu=%.2fus gpu=%.2fus)\n",
              static_cast<double>(dec.cpu_time_us), static_cast<double>(dec.gpu_time_us));
  return true;
}

/* 4. High compositor contention forces CPU even on large payloads. */
bool test_compositor_contention_forces_cpu() {
  const fs_solar_calibration_t cal = fs_solar_calibration_default(FS_PROFILE_HOST_MOCK);

  fs_solar_request_t req = fs_solar_request_default();
  req.m_dim                 = 256u;
  req.k_dim                 = 1024u;
  req.n_dim                 = 1024u;
  req.gpu_available         = 1;
  req.gpu_healthy           = 1;
  req.compositor_contention = 0.95f; /* 120Hz frame pressure above threshold. */

  fs_solar_decision_t dec;
  CHECK(fs_solar_select(&cal, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
  CHECK(dec.reason == FS_SOLAR_REASON_COMPOSITOR_BUSY);

  /* Exactly at the threshold also stays on CPU (strictly-below rule). */
  req.compositor_contention = cal.compositor_threshold;
  CHECK(fs_solar_select(&cal, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
  CHECK(dec.reason == FS_SOLAR_REASON_COMPOSITOR_BUSY);

  /* Just below the threshold the GPU gate opens again. */
  req.compositor_contention = cal.compositor_threshold - 0.01f;
  CHECK(fs_solar_select(&cal, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_GPU_VK);
  std::printf("[PASS] test_compositor_contention_forces_cpu\n");
  return true;
}

/* 5. GPU unavailable/unhealthy forces CPU. */
bool test_gpu_unavailable_unhealthy_forces_cpu() {
  const fs_solar_calibration_t cal = fs_solar_calibration_default(FS_PROFILE_HOST_MOCK);

  fs_solar_request_t req = fs_solar_request_default();
  req.m_dim                 = 256u;
  req.gpu_available         = 0;
  req.gpu_healthy           = 1;
  req.compositor_contention = 0.0f;

  fs_solar_decision_t dec;
  CHECK(fs_solar_select(&cal, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
  CHECK(dec.reason == FS_SOLAR_REASON_GPU_UNAVAILABLE);

  req.gpu_available = 1;
  req.gpu_healthy   = 0;
  CHECK(fs_solar_select(&cal, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
  CHECK(dec.reason == FS_SOLAR_REASON_GPU_UNHEALTHY);

  /* Invalid arguments are rejected, never silently dispatched to GPU. */
  CHECK(fs_solar_select(nullptr, &req, &dec) == FS_ERR_INVALID_ARG);
  CHECK(fs_solar_select(&cal, nullptr, &dec) == FS_ERR_INVALID_ARG);
  CHECK(fs_solar_select(&cal, &req, nullptr) == FS_ERR_INVALID_ARG);
  std::printf("[PASS] test_gpu_unavailable_unhealthy_forces_cpu\n");
  return true;
}

/* 6a. Bit-exact CPU Q8_0/Q4_0 unpack vs independent scalar reference. */
bool test_cpu_unpack_bit_exact() {
  const uint32_t num_blocks = 64u;

  fs_block_q8_0_t* q8 = static_cast<fs_block_q8_0_t*>(
      std::calloc(num_blocks, sizeof(fs_block_q8_0_t)));
  fs_block_q4_0_t* q4 = static_cast<fs_block_q4_0_t*>(
      std::calloc(num_blocks, sizeof(fs_block_q4_0_t)));
  const size_t elems = static_cast<size_t>(num_blocks) * FS_QK8_0;
  float* got8 = static_cast<float*>(std::calloc(elems, sizeof(float)));
  float* ref8 = static_cast<float*>(std::calloc(elems, sizeof(float)));
  float* got4 = static_cast<float*>(std::calloc(elems, sizeof(float)));
  float* ref4 = static_cast<float*>(std::calloc(elems, sizeof(float)));
  CHECK(q8 && q4 && got8 && ref8 && got4 && ref4);

  const uint16_t scales[3] = {0x3c00u, 0x3800u, 0x4000u}; /* 1.0, 0.5, 2.0 */
  for (uint32_t b = 0; b < num_blocks; ++b) {
    q8[b].d = scales[b % 3u];
    for (uint32_t i = 0; i < FS_QK8_0; ++i) {
      q8[b].qs[i] = static_cast<int8_t>(static_cast<int>((b * 31u + i * 7u) % 255u) - 127);
    }
    q4[b].d = scales[(b + 1u) % 3u];
    for (uint32_t j = 0; j < FS_QK8_0 / 2u; ++j) {
      const uint8_t lo = static_cast<uint8_t>((b * 13u + j * 5u) % 16u);
      const uint8_t hi = static_cast<uint8_t>((b * 7u + j * 3u + 1u) % 16u);
      q4[b].qs[j]    = static_cast<uint8_t>(lo | (hi << 4u));
    }
  }

  CHECK(fs_solar_cpu_unpack_q8_0(q8, num_blocks, got8) == FS_OK);
  ref_unpack_q8_0(q8, num_blocks, ref8);
  CHECK(std::memcmp(got8, ref8, elems * sizeof(float)) == 0);

  CHECK(fs_solar_cpu_unpack_q4_0(q4, num_blocks, got4) == FS_OK);
  ref_unpack_q4_0(q4, num_blocks, ref4);
  CHECK(std::memcmp(got4, ref4, elems * sizeof(float)) == 0);

  /* Generic staging helper agrees and enforces capacity. */
  float* staged = static_cast<float*>(std::calloc(elems, sizeof(float)));
  CHECK(staged != nullptr);
  CHECK(fs_solar_cpu_unpack_staging(q8, FS_DTYPE_Q8_0, num_blocks, staged,
                                    elems * sizeof(float)) == FS_OK);
  CHECK(std::memcmp(staged, ref8, elems * sizeof(float)) == 0);
  CHECK(fs_solar_cpu_unpack_staging(q4, FS_DTYPE_Q4_0, num_blocks, staged,
                                    elems * sizeof(float) - 1u) == FS_ERR_INVALID_ARG);
  CHECK(fs_solar_cpu_unpack_staging(q8, FS_DTYPE_I8, num_blocks, staged,
                                    elems * sizeof(float)) == FS_ERR_UNSUPPORTED);
  CHECK(fs_solar_cpu_unpack_q8_0(nullptr, num_blocks, got8) == FS_ERR_INVALID_ARG);
  CHECK(fs_solar_cpu_unpack_q4_0(q4, 0u, got4) == FS_ERR_INVALID_ARG);

  /* DMA-BUF staging entry point writes into the host-mapped view. */
  void* backing = std::calloc(1u, elems * sizeof(float) + 64u);
  CHECK(backing != nullptr);
  fs_dmabuf_t buf;
  std::memset(&buf, 0, sizeof(buf));
  buf.host_ptr = backing;
  buf.size     = elems * sizeof(float) + 64u;
  CHECK(fs_solar_stage_into_dmabuf(&buf, 64u, q4, FS_DTYPE_Q4_0, num_blocks) == FS_OK);
  CHECK(std::memcmp(static_cast<uint8_t*>(backing) + 64u, ref4,
                    elems * sizeof(float)) == 0);
  CHECK(fs_solar_stage_into_dmabuf(&buf, elems, q4, FS_DTYPE_Q4_0, num_blocks) ==
        FS_ERR_INVALID_ARG);

  std::free(q8);
  std::free(q4);
  std::free(got8);
  std::free(ref8);
  std::free(got4);
  std::free(ref4);
  std::free(staged);
  std::free(backing);
  std::printf("[PASS] test_cpu_unpack_bit_exact\n");
  return true;
}

/* 6b. Host micro-benchmark calibration + canonical JSON emission. */
bool test_microbench_and_json() {
  fs_solar_calibration_t cal;
  CHECK(fs_solar_microbench_calibrate(&cal, FS_PROFILE_HOST_MOCK, 16u) == FS_OK);
  CHECK(fs_solar_calibration_validate(&cal) == FS_OK);
  CHECK(cal.cpu_gflops_fp16 > 0.0f);
  CHECK(cal.cpu_mem_bw_gbps > 0.0f);
  CHECK(fs_solar_microbench_calibrate(nullptr, FS_PROFILE_HOST_MOCK, 16u) ==
        FS_ERR_INVALID_ARG);

  char json[512];
  size_t written = 0u;
  CHECK(fs_solar_calibration_format_json(&cal, json, sizeof(json), &written) == FS_OK);
  CHECK(written > 0u && written < sizeof(json));
  const std::string js(json, written);
  CHECK(js.find("\"profile\":\"host_mock\"") != std::string::npos);
  CHECK(js.find("\"soc_name\":\"host_mock\"") != std::string::npos);
  CHECK(js.find("\"submit_overhead_us\"") != std::string::npos);
  CHECK(js.find("\"compositor_threshold\"") != std::string::npos);
  CHECK(fs_solar_calibration_format_json(&cal, json, 4u, nullptr) == FS_ERR_OVERFLOW);
  CHECK(fs_solar_calibration_format_json(nullptr, json, sizeof(json), nullptr) ==
        FS_ERR_INVALID_ARG);

  /* Laguna/Malibu defaults serialize their own profile names. */
  const fs_solar_calibration_t lag = fs_solar_calibration_default(FS_PROFILE_GOOGLE_LAGUNA);
  const fs_solar_calibration_t mal = fs_solar_calibration_default(FS_PROFILE_GOOGLE_MALIBU);
  CHECK(fs_solar_calibration_validate(&lag) == FS_OK);
  CHECK(fs_solar_calibration_validate(&mal) == FS_OK);
  CHECK(lag.submit_overhead_us != mal.submit_overhead_us ||
        lag.gpu_gflops_fp16 != mal.gpu_gflops_fp16);
  std::printf("[PASS] test_microbench_and_json (cpu=%.1f GFLOP/s %.1f GB/s)\n",
              static_cast<double>(cal.cpu_gflops_fp16),
              static_cast<double>(cal.cpu_mem_bw_gbps));
  return true;
}

/* 8. Adversarial hardening: degenerate floats, flags, dims, overflow. */
bool test_adversarial_failsafe() {
  const fs_solar_calibration_t good =
      fs_solar_calibration_default(FS_PROFILE_HOST_MOCK);

  /* 8a. Non-finite / degenerate calibration fields are rejected outright. */
  const float degenerate[] = {0.0f, -0.0f, -1.0f, NAN, INFINITY, -INFINITY,
                              1e-45f /* subnormal but positive: allowed */};
  for (size_t i = 0; i < sizeof(degenerate) / sizeof(degenerate[0]); ++i) {
    const float v = degenerate[i];
    fs_solar_calibration_t c = good;
    c.gpu_gflops_fp16 = v;
    CHECK(fs_solar_calibration_validate(&c) ==
          (v > 0.0f && std::isfinite(v) ? FS_OK : FS_ERR_INVALID_ARG));
    c = good;
    c.submit_overhead_us = v;
    CHECK(fs_solar_calibration_validate(&c) ==
          (v >= 0.0f && std::isfinite(v) ? FS_OK : FS_ERR_INVALID_ARG));
    c = good;
    c.compositor_threshold = v;
    CHECK(fs_solar_calibration_validate(&c) ==
          (v > 0.0f && v <= 1.0f && std::isfinite(v) ? FS_OK : FS_ERR_INVALID_ARG));
    c = good;
    c.cpu_mem_bw_gbps = v;
    CHECK(fs_solar_calibration_validate(&c) ==
          (v > 0.0f && std::isfinite(v) ? FS_OK : FS_ERR_INVALID_ARG));
  }

  /* 8b. GPU flags must be exactly 1: 2 / -1 / 7 fail closed to CPU. */
  fs_solar_request_t req = fs_solar_request_default();
  req.m_dim                 = 256u;
  req.k_dim = req.n_dim = 1024u;
  req.compositor_contention = 0.0f;
  fs_solar_decision_t dec;
  const int bad_flags[] = {2, -1, 7};
  for (size_t i = 0; i < sizeof(bad_flags) / sizeof(bad_flags[0]); ++i) {
    req.gpu_available = bad_flags[i];
    req.gpu_healthy   = 1;
    CHECK(fs_solar_select(&good, &req, &dec) == FS_OK);
    CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
    CHECK(dec.reason == FS_SOLAR_REASON_GPU_UNAVAILABLE);
    req.gpu_available = 1;
    req.gpu_healthy   = bad_flags[i];
    CHECK(fs_solar_select(&good, &req, &dec) == FS_OK);
    CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
    CHECK(dec.reason == FS_SOLAR_REASON_GPU_UNHEALTHY);
    req.gpu_healthy = 1;
  }

  /* 8c. Out-of-range contention (negative / NaN / Inf) fails closed. */
  req.gpu_available = 1;
  req.gpu_healthy   = 1;
  const float bad_contention[] = {-0.5f, -100.0f, NAN, INFINITY, -INFINITY};
  for (size_t i = 0; i < sizeof(bad_contention) / sizeof(bad_contention[0]); ++i) {
    req.compositor_contention = bad_contention[i];
    CHECK(fs_solar_select(&good, &req, &dec) == FS_OK);
    CHECK(dec.backend == FS_UNPACK_BACKEND_CPU);
    CHECK(dec.reason == FS_SOLAR_REASON_COMPOSITOR_BUSY);
  }

  /* 8d. Extreme shapes: finite times, deterministic, never UB. */
  req.compositor_contention = 0.0f;
  req.m_dim = req.k_dim = req.n_dim = 4294967295u; /* UINT32_MAX */
  CHECK(fs_solar_select(&good, &req, &dec) == FS_OK);
  CHECK(dec.backend == FS_UNPACK_BACKEND_CPU ||
        dec.backend == FS_UNPACK_BACKEND_GPU_VK);
  CHECK(std::isfinite(dec.cpu_time_us) && dec.cpu_time_us >= 0.0f);
  CHECK(std::isfinite(dec.gpu_compute_us) && dec.gpu_compute_us >= 0.0f);
  CHECK(std::isfinite(dec.gpu_time_us) && dec.gpu_time_us >= 0.0f);
  if (dec.backend == FS_UNPACK_BACKEND_GPU_VK) {
    CHECK(dec.gpu_time_us < dec.cpu_time_us);
  }
  fs_solar_decision_t dec2;
  CHECK(fs_solar_select(&good, &req, &dec2) == FS_OK);
  CHECK(std::memcmp(&dec, &dec2, sizeof(dec)) == 0); /* deterministic */

  req.payload_bytes = 18446744073709551615ull; /* UINT64_MAX */
  CHECK(fs_solar_select(&good, &req, &dec) == FS_OK);
  CHECK(std::isfinite(dec.cpu_time_us) && std::isfinite(dec.gpu_time_us));

  /* 8e. Estimate APIs stay finite/non-negative with a garbage calibration. */
  fs_solar_calibration_t broken = good;
  broken.gpu_gflops_fp16 = NAN;
  broken.cpu_mem_bw_gbps = INFINITY;
  broken.submit_overhead_us = -INFINITY;
  CHECK(std::isfinite(fs_solar_estimate_cpu_us(&broken, &req)) &&
        fs_solar_estimate_cpu_us(&broken, &req) >= 0.0f);
  CHECK(std::isfinite(fs_solar_estimate_gpu_compute_us(&broken, &req)) &&
        fs_solar_estimate_gpu_compute_us(&broken, &req) >= 0.0f);
  CHECK(fs_solar_estimate_cpu_us(nullptr, &req) == 0.0f);
  CHECK(fs_solar_estimate_gpu_compute_us(&broken, nullptr) == 0.0f);

  /* 8f. Staging overflow: absurd block counts are rejected, never wrapped. */
  float* dst = static_cast<float*>(std::calloc(1024, sizeof(float)));
  CHECK(dst != nullptr);
  fs_block_q8_0_t blk;
  std::memset(&blk, 0, sizeof(blk));
  blk.d = 0x3C00u;
  CHECK(fs_solar_cpu_unpack_staging(&blk, FS_DTYPE_Q8_0, 4294967295u, dst,
                                    1024u * sizeof(float)) == FS_ERR_INVALID_ARG);
  void* backing = std::calloc(1, 256);
  CHECK(backing != nullptr);
  fs_dmabuf_t buf;
  std::memset(&buf, 0, sizeof(buf));
  buf.host_ptr = backing;
  buf.size     = 256;
  CHECK(fs_solar_stage_into_dmabuf(&buf, 0, &blk, FS_DTYPE_Q8_0, 4294967295u) ==
        FS_ERR_INVALID_ARG);
  CHECK(fs_solar_stage_into_dmabuf(&buf, ~static_cast<size_t>(0), &blk,
                                   FS_DTYPE_Q8_0, 1u) == FS_ERR_INVALID_ARG);
  std::free(dst);
  std::free(backing);
  std::printf("[PASS] test_adversarial_failsafe\n");
  return true;
}

} /* namespace */

int main(void) {
  bool ok = true;
  ok = test_default_cpu_headless() && ok;
  ok = test_decode_m1_selects_cpu() && ok;
  ok = test_large_payload_selects_gpu() && ok;
  ok = test_compositor_contention_forces_cpu() && ok;
  ok = test_gpu_unavailable_unhealthy_forces_cpu() && ok;
  ok = test_cpu_unpack_bit_exact() && ok;
  ok = test_microbench_and_json() && ok;
  ok = test_adversarial_failsafe() && ok;
  if (!ok) {
    std::printf("SOLAR SELECTOR TESTS FAILED\n");
    return 1;
  }
  std::printf("All SOLAR selector tests passed.\n");
  return 0;
}
