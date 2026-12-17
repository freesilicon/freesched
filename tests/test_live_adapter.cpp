/*
 * Unit and contract tests for the live FreePVR Vulkan & FreeTPU adapter.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freesched.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

namespace {

int test_strict_fail_closed_when_mock_disallowed() {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 0;
  cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;

  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);
  CHECK(ctx != nullptr);

  /* Bad Vulkan loader path must fail closed with allow_mock_fallback=0. */
  fs_vulkan_dmabuf_config_t vk_cfg = fs_vulkan_dmabuf_config_default();
  vk_cfg.loader_path               = "/nonexistent/libvulkan_fail_closed.so";
  vk_cfg.allow_mock_fallback       = 0;
  CHECK(fs_backend_register_vulkan_dmabuf(ctx, &vk_cfg) != FS_OK);

  /* Missing EdgeTPU device node must fail closed and disable FS_DEV_TPU in topology. */
  fs_freetpu_config_t ft_cfg = fs_freetpu_config_default();
  ft_cfg.device_path         = "/nonexistent/edgetpu-soc-fail-closed";
  ft_cfg.allow_mock_fallback = 0;
  CHECK(fs_backend_register_freetpu(ctx, &ft_cfg) != FS_OK);
  const fs_topology_t* topo = fs_context_topology(ctx);
  CHECK(topo != nullptr);
  CHECK(fs_topology_has_device(topo, FS_DEV_TPU) == 0);

  fs_context_destroy(ctx);
  std::printf("[PASS] strict_fail_closed_when_mock_disallowed\n");
  return 0;
}

int test_graceful_vulkan_only_degradation_q8_i8_f32() {
  setenv("FREESCHED_MOCK", "1", 1);

  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;

  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

  fs_vulkan_dmabuf_config_t vk_cfg = fs_vulkan_dmabuf_config_default();
  vk_cfg.allow_mock_fallback       = 1;
  CHECK(fs_backend_register_vulkan_dmabuf(ctx, &vk_cfg) == FS_OK);

  /* Flip TPU offline explicitly (mirrors EACCES on unrooted /dev/edgetpu-soc). */
  CHECK(fs_context_set_device_enabled(ctx, FS_DEV_TPU, 0) == FS_OK);
  CHECK(fs_topology_has_device(fs_context_topology(ctx), FS_DEV_TPU) == 0);

  const uint32_t m = 1u, k = 64u, n = 16u;
  const uint32_t blocks_per_row = k / FS_QK8_0;

  fs_dmabuf_t* a = nullptr;
  fs_dmabuf_t* b_q8 = nullptr;
  fs_dmabuf_t* b_i8 = nullptr;
  fs_dmabuf_t* b_f32 = nullptr;
  fs_dmabuf_t* c_q8 = nullptr;
  fs_dmabuf_t* c_i8 = nullptr;
  fs_dmabuf_t* c_f32 = nullptr;

  CHECK(fs_buffer_alloc(ctx, k * sizeof(float), FS_DEV_CPU_NEON, 0u, &a) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, n * blocks_per_row * sizeof(fs_block_q8_0_t), FS_DEV_CPU_NEON, 0u, &b_q8) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, n * k * sizeof(int8_t), FS_DEV_CPU_NEON, 0u, &b_i8) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, n * k * sizeof(float), FS_DEV_CPU_NEON, 0u, &b_f32) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, m * n * sizeof(float), FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &c_q8) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, m * n * sizeof(float), FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &c_i8) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, m * n * sizeof(float), FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &c_f32) == FS_OK);

  auto* ap = static_cast<float*>(a->host_ptr);
  for (uint32_t i = 0u; i < k; ++i) ap[i] = 0.25f;
  auto* qp = static_cast<fs_block_q8_0_t*>(b_q8->host_ptr);
  for (uint32_t i = 0u; i < n * blocks_per_row; ++i) {
    qp[i].d = 0x3C00u; /* FP16 1.0 */
    for (uint32_t j = 0u; j < FS_QK8_0; ++j) qp[i].qs[j] = 2;
  }
  auto* ip = static_cast<int8_t*>(b_i8->host_ptr);
  std::memset(ip, 3, n * k);
  auto* fp = static_cast<float*>(b_f32->host_ptr);
  for (uint32_t i = 0u; i < n * k; ++i) fp[i] = 1.5f;

  fs_op_desc_t ops[3]{};
  ops[0].type = FS_OP_DECODE_GEMV; ops[0].phase = FS_PHASE_DECODE;
  ops[0].m_dim = m; ops[0].k_dim = k; ops[0].n_dim = n;
  ops[0].act_dtype = FS_DTYPE_F32; ops[0].weight_dtype = FS_DTYPE_Q8_0;
  ops[0].input_a = a; ops[0].input_b = b_q8; ops[0].output = c_q8;

  ops[1].type = FS_OP_DECODE_GEMV; ops[1].phase = FS_PHASE_DECODE;
  ops[1].m_dim = m; ops[1].k_dim = k; ops[1].n_dim = n;
  ops[1].act_dtype = FS_DTYPE_F32; ops[1].weight_dtype = FS_DTYPE_I8;
  ops[1].input_a = a; ops[1].input_b = b_i8; ops[1].output = c_i8;

  ops[2].type = FS_OP_PREFILL_GEMM; ops[2].phase = FS_PHASE_PREFILL;
  ops[2].m_dim = m; ops[2].k_dim = k; ops[2].n_dim = n;
  ops[2].act_dtype = FS_DTYPE_F32; ops[2].weight_dtype = FS_DTYPE_F32;
  ops[2].input_a = a; ops[2].input_b = b_f32; ops[2].output = c_f32;

  fs_plan_t* plan = nullptr;
  CHECK(fs_plan_create(ctx, ops, 3u, &plan) == FS_OK);
  CHECK(plan != nullptr);
  CHECK(plan->steps[0].assigned_dev == FS_DEV_GPU_VK);
  CHECK(plan->steps[0].degraded == 1);
  CHECK(std::strcmp(plan->steps[0].reason, "degraded_fallback") == 0);
  CHECK(plan->steps[1].assigned_dev == FS_DEV_GPU_VK);
  CHECK(plan->steps[1].degraded == 1);
  CHECK(std::strcmp(plan->steps[1].reason, "degraded_fallback") == 0);
  CHECK(plan->steps[2].assigned_dev == FS_DEV_GPU_VK);

  CHECK(fs_execute_plan(ctx, plan, ops, 3u) == FS_OK);

  const float exp_q8 = 0.25f * 2.0f * static_cast<float>(k);
  const float exp_i8 = 0.25f * 3.0f * static_cast<float>(k);
  const float exp_f32 = 0.25f * 1.5f * static_cast<float>(k);
  for (uint32_t j = 0u; j < n; ++j) {
    CHECK(std::fabs(static_cast<const float*>(c_q8->host_ptr)[j] - exp_q8) < 1e-4f);
    CHECK(std::fabs(static_cast<const float*>(c_i8->host_ptr)[j] - exp_i8) < 1e-4f);
    CHECK(std::fabs(static_cast<const float*>(c_f32->host_ptr)[j] - exp_f32) < 1e-4f);
  }

  fs_vulkan_dmabuf_profile_t vk_prof{};
  CHECK(fs_backend_vulkan_dmabuf_get_profile(ctx, &vk_prof) == FS_OK);
  CHECK(vk_prof.mock_fallbacks == 3u);
  CHECK(vk_prof.staging_copies == 0u);
  CHECK(fs_backend_vulkan_dmabuf_get_profile(nullptr, &vk_prof) == FS_ERR_INVALID_ARG);
  CHECK(fs_backend_vulkan_dmabuf_get_profile(ctx, nullptr) == FS_ERR_INVALID_ARG);

  fs_plan_destroy(plan);
  fs_buffer_release(ctx, a); fs_buffer_release(ctx, b_q8); fs_buffer_release(ctx, b_i8);
  fs_buffer_release(ctx, b_f32); fs_buffer_release(ctx, c_q8); fs_buffer_release(ctx, c_i8);
  fs_buffer_release(ctx, c_f32);
  fs_context_destroy(ctx);
  std::printf("[PASS] graceful_vulkan_only_degradation_q8_i8_f32\n");
  return 0;
}

int test_freetpu_profile_fields_mock() {
  setenv("FREESCHED_MOCK", "1", 1);

  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;

  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

  fs_freetpu_config_t ft_cfg = fs_freetpu_config_default();
  ft_cfg.allow_mock_fallback = 1;
  CHECK(fs_backend_register_freetpu(ctx, &ft_cfg) == FS_OK);

  fs_dmabuf_t* a = nullptr;
  fs_dmabuf_t* b = nullptr;
  fs_dmabuf_t* c = nullptr;
  const uint32_t k = 64u, n = 16u;
  CHECK(fs_buffer_alloc(ctx, k * sizeof(float), FS_DEV_TPU, 0u, &a) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, n * (k / FS_QK8_0) * sizeof(fs_block_q8_0_t),
                        FS_DEV_TPU, 0u, &b) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, n * sizeof(float), FS_DEV_TPU, FS_BUF_ZERO_INIT, &c) == FS_OK);

  fs_op_desc_t op{};
  op.type = FS_OP_DECODE_GEMV; op.phase = FS_PHASE_DECODE;
  op.m_dim = 1u; op.k_dim = k; op.n_dim = n;
  op.act_dtype = FS_DTYPE_F32; op.weight_dtype = FS_DTYPE_Q8_0;
  op.preferred_dev = FS_DEV_TPU;
  op.input_a = a; op.input_b = b; op.output = c;

  fs_plan_t* plan = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &plan) == FS_OK);
  CHECK(fs_execute_plan(ctx, plan, &op, 1u) == FS_OK);

  fs_freetpu_profile_t ft_prof{};
  CHECK(fs_backend_freetpu_get_profile(ctx, &ft_prof) == FS_OK);
  CHECK(ft_prof.hw_active == 0);
  CHECK((ft_prof.calls == 0u && ft_prof.mock_fallbacks == 1u) ||
        (ft_prof.calls <= 1u && ft_prof.mock_fallbacks == 0u));
  CHECK(ft_prof.cpu_fallback_rejections == 0u);
  CHECK(ft_prof.dmabuf_w8a16_calls == 0u);
  CHECK(fs_backend_freetpu_get_profile(nullptr, &ft_prof) == FS_ERR_INVALID_ARG);
  CHECK(fs_backend_freetpu_get_profile(ctx, nullptr) == FS_ERR_INVALID_ARG);

  fs_plan_destroy(plan);
  fs_buffer_release(ctx, a); fs_buffer_release(ctx, b); fs_buffer_release(ctx, c);
  fs_context_destroy(ctx);
  std::printf("[PASS] freetpu_profile_fields_mock\n");
  return 0;
}

} /* namespace */

int main() {
  if (test_strict_fail_closed_when_mock_disallowed() != 0) return 1;
  if (test_graceful_vulkan_only_degradation_q8_i8_f32() != 0) return 1;
  if (test_freetpu_profile_fields_mock() != 0) return 1;
  std::printf("All 3 live adapter test suites PASSED.\n");
  return 0;
}
