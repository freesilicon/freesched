/*
 * freesched Adreno 663 + Dual Hexagon HTP heterogeneous IQ-9075 test suite.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freesched.h"
#include "fs_vk_adreno.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                                         \
  do {                                                                                      \
    if (!(cond)) {                                                                          \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
      g_fail++;                                                                             \
      return false;                                                                         \
    }                                                                                       \
    g_pass++;                                                                               \
  } while (0)

static void fill_q8_0_matrix(fs_block_q8_0_t* dst, uint32_t rows, uint32_t k_dim) {
  const uint32_t nblocks = k_dim / FS_QK8_0;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < nblocks; ++b) {
      fs_block_q8_0_t& blk = dst[static_cast<size_t>(r) * nblocks + b];
      blk.d                = fs_f32_to_f16(0.0625f);
      for (uint32_t j = 0; j < FS_QK8_0; ++j) {
        blk.qs[j] = static_cast<int8_t>(((r + j) % 7u) - 3);
      }
    }
  }
}

static void fill_q4_0_matrix(fs_block_q4_0_t* dst, uint32_t rows, uint32_t k_dim) {
  const uint32_t nblocks = k_dim / FS_QK8_0;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < nblocks; ++b) {
      fs_block_q4_0_t& blk = dst[static_cast<size_t>(r) * nblocks + b];
      blk.d                = fs_f32_to_f16(0.125f);
      for (uint32_t j = 0; j < FS_QK8_0 / 2u; ++j) {
        const uint8_t lo = static_cast<uint8_t>((r + j + 6u) & 0x0fu);
        const uint8_t hi = static_cast<uint8_t>((r + j + 10u) & 0x0fu);
        blk.qs[j]        = static_cast<uint8_t>(lo | (hi << 4u));
      }
    }
  }
}

static void ref_gemm_f32(const float* a, const float* b, float* c, uint32_t m, uint32_t k,
                         uint32_t n) {
  for (uint32_t mi = 0; mi < m; ++mi) {
    for (uint32_t ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (uint32_t ki = 0; ki < k; ++ki) {
        acc += static_cast<double>(a[static_cast<size_t>(mi) * k + ki]) *
               static_cast<double>(b[static_cast<size_t>(ni) * k + ki]);
      }
      c[static_cast<size_t>(mi) * n + ni] = static_cast<float>(acc);
    }
  }
}

static bool test_three_domain_iq9075_pipeline() {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_QCOM_IQ9075;
  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

  const uint32_t M = 64u;
  const uint32_t D = 32u;
  const size_t   act_bytes  = static_cast<size_t>(M) * D * sizeof(float);
  const size_t   vec_bytes  = static_cast<size_t>(D) * sizeof(float);
  const size_t   q8_bytes   = static_cast<size_t>(D) * (D / FS_QK8_0) * sizeof(fs_block_q8_0_t);
  const size_t   q4_bytes   = static_cast<size_t>(D) * (D / FS_QK8_0) * sizeof(fs_block_q4_0_t);

  fs_buf_attr_t shared_attrs[4] = {
      fs_buf_attr_default(FS_DEV_GPU_VK),
      fs_buf_attr_default(FS_DEV_HTP0),
      fs_buf_attr_default(FS_DEV_HTP1),
      fs_buf_attr_default(FS_DEV_CPU_NEON),
  };
  fs_buf_reconciled_t rec;
  int                 zc_ok = 0;
  CHECK(fs_dmabuf_reconcile(shared_attrs, 4u, &rec, &zc_ok) == FS_OK);
  CHECK(zc_ok == 1);
  CHECK(rec.min_align == 128u);
  CHECK(rec.layout == FS_LAYOUT_LINEAR);
  CHECK(rec.requires_dma_sync == 1);

  fs_dmabuf_t *b_in = nullptr, *b_wq8 = nullptr, *b_pre = nullptr, *b_attn = nullptr;
  fs_dmabuf_t *b_rms = nullptr, *b_rope = nullptr, *b_rope_shard1 = nullptr;
  fs_dmabuf_t *b_wq4 = nullptr, *b_gate = nullptr, *b_up = nullptr, *b_down = nullptr;
  fs_dmabuf_t *b_dec0 = nullptr, *b_dec1 = nullptr, *b_mlp = nullptr;

  CHECK(fs_buffer_alloc_reconciled(ctx, act_bytes, shared_attrs, 4u, FS_DEV_CPU_NEON,
                                   FS_BUF_ZERO_INIT, &b_in, nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, q8_bytes, shared_attrs, 4u, FS_DEV_GPU_VK,
                                   FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_ZERO_INIT, &b_wq8,
                                   nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, act_bytes, shared_attrs, 4u, FS_DEV_GPU_VK,
                                   FS_BUF_ZERO_INIT, &b_pre, nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, act_bytes, shared_attrs, 4u, FS_DEV_GPU_VK,
                                   FS_BUF_ZERO_INIT, &b_attn, nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, act_bytes, shared_attrs, 4u, FS_DEV_CPU_NEON,
                                   FS_BUF_ZERO_INIT, &b_rms, nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, act_bytes, shared_attrs, 4u, FS_DEV_CPU_NEON,
                                   FS_BUF_ZERO_INIT, &b_rope, nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, vec_bytes, shared_attrs, 4u, FS_DEV_CPU_NEON,
                                   FS_BUF_ZERO_INIT, &b_rope_shard1, nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, q4_bytes, shared_attrs, 4u, FS_DEV_HTP0,
                                   FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_ZERO_INIT, &b_wq4,
                                   nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, q4_bytes, shared_attrs, 4u, FS_DEV_HTP0,
                                   FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_ZERO_INIT, &b_gate,
                                   nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, q4_bytes, shared_attrs, 4u, FS_DEV_HTP0,
                                   FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_ZERO_INIT, &b_up,
                                   nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, q4_bytes, shared_attrs, 4u, FS_DEV_HTP1,
                                   FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_ZERO_INIT, &b_down,
                                   nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, vec_bytes, shared_attrs, 4u, FS_DEV_HTP0,
                                   FS_BUF_ZERO_INIT, &b_dec0, nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, vec_bytes, shared_attrs, 4u, FS_DEV_HTP1,
                                   FS_BUF_ZERO_INIT, &b_dec1, nullptr) == FS_OK);
  CHECK(fs_buffer_alloc_reconciled(ctx, vec_bytes, shared_attrs, 4u, FS_DEV_HTP0,
                                   FS_BUF_ZERO_INIT, &b_mlp, nullptr) == FS_OK);

  auto* pin = static_cast<float*>(b_in->host_ptr);
  for (uint32_t i = 0; i < M * D; ++i) {
    pin[i] = std::sin(static_cast<float>(i) * 0.05f) * 0.5f;
  }
  fill_q8_0_matrix(static_cast<fs_block_q8_0_t*>(b_wq8->host_ptr), D, D);
  fill_q4_0_matrix(static_cast<fs_block_q4_0_t*>(b_wq4->host_ptr), D, D);
  fill_q4_0_matrix(static_cast<fs_block_q4_0_t*>(b_gate->host_ptr), D, D);
  fill_q4_0_matrix(static_cast<fs_block_q4_0_t*>(b_up->host_ptr), D, D);
  fill_q4_0_matrix(static_cast<fs_block_q4_0_t*>(b_down->host_ptr), D, D);

  fs_op_desc_t ops[7];
  std::memset(ops, 0, sizeof(ops));

  /* 0: Adreno 663 Prefill GEMM (Q8_0 DP4A) */
  ops[0].type         = FS_OP_PREFILL_GEMM;
  ops[0].phase        = FS_PHASE_PREFILL;
  ops[0].m_dim        = M;
  ops[0].k_dim        = D;
  ops[0].n_dim        = D;
  ops[0].act_dtype    = FS_DTYPE_F32;
  ops[0].weight_dtype = FS_DTYPE_Q8_0;
  ops[0].route_flags  = FS_ROUTE_NO_CONTINUITY_BONUS;
  ops[0].input_a      = b_in;
  ops[0].input_b      = b_wq8;
  ops[0].output       = b_pre;

  /* 1: Adreno 663 Prefill Attention Softmax (subgroup reduction) */
  ops[1].type        = FS_OP_ATTN_SOFTMAX;
  ops[1].phase       = FS_PHASE_PREFILL;
  ops[1].m_dim       = M;
  ops[1].n_dim       = D;
  ops[1].aux_param   = 0.25f;
  ops[1].act_dtype   = FS_DTYPE_F32;
  ops[1].route_flags = FS_ROUTE_NO_CONTINUITY_BONUS;
  ops[1].input_a     = b_pre;
  ops[1].output      = b_attn;

  /* 2: ARMv9 CPU RMSNorm (zero-copy from Adreno 663) */
  ops[2].type        = FS_OP_RMS_NORM;
  ops[2].phase       = FS_PHASE_CONTROL;
  ops[2].m_dim       = M;
  ops[2].n_dim       = D;
  ops[2].aux_param   = 1e-5f;
  ops[2].act_dtype   = FS_DTYPE_F32;
  ops[2].route_flags = FS_ROUTE_NO_CONTINUITY_BONUS;
  ops[2].input_a     = b_attn;
  ops[2].output      = b_rms;

  /* 3: ARMv9 CPU RoPE */
  ops[3].type        = FS_OP_ROPE;
  ops[3].phase       = FS_PHASE_CONTROL;
  ops[3].m_dim       = M;
  ops[3].n_dim       = D;
  ops[3].h_dim       = D;
  ops[3].act_dtype   = FS_DTYPE_F32;
  ops[3].route_flags = FS_ROUTE_NO_CONTINUITY_BONUS;
  ops[3].input_a     = b_rms;
  ops[3].output      = b_rope;

  /* 4 & 5: Dual Hexagon HTP0 + HTP1 Q4_0 vlut decode GEMV */
  ops[4].type         = FS_OP_DECODE_GEMV;
  ops[4].phase        = FS_PHASE_DECODE;
  ops[4].m_dim        = 1u;
  ops[4].k_dim        = D;
  ops[4].n_dim        = D;
  ops[4].act_dtype    = FS_DTYPE_F32;
  ops[4].weight_dtype = FS_DTYPE_Q4_0;
  ops[4].route_flags  = FS_ROUTE_NO_CONTINUITY_BONUS;
  ops[4].input_a      = b_rope;
  ops[4].input_b      = b_wq4;
  ops[4].output       = b_dec0;

  ops[5]         = ops[4];
  ops[5].input_a = b_rope_shard1;
  ops[5].output  = b_dec1;

  /* 6: Hexagon HTP Q4_0 decode SwiGLU MLP */
  ops[6].type         = FS_OP_SWIGLU;
  ops[6].phase        = FS_PHASE_DECODE;
  ops[6].m_dim        = 1u;
  ops[6].k_dim        = D;
  ops[6].h_dim        = D;
  ops[6].n_dim        = D;
  ops[6].act_dtype    = FS_DTYPE_F32;
  ops[6].weight_dtype = FS_DTYPE_Q4_0;
  ops[6].route_flags  = FS_ROUTE_NO_CONTINUITY_BONUS;
  ops[6].input_a      = b_dec0;
  ops[6].input_b      = b_gate;
  ops[6].input_c      = b_up;
  ops[6].input_d      = b_down;
  ops[6].output       = b_mlp;

  fs_plan_t* plan = nullptr;
  CHECK(fs_plan_create(ctx, ops, 7u, &plan) == FS_OK);
  CHECK(plan->steps[0].assigned_dev == FS_DEV_GPU_VK);
  CHECK(std::strcmp(plan->steps[0].reason, "prefill_gpu") == 0);
  CHECK(plan->steps[1].assigned_dev == FS_DEV_GPU_VK);
  CHECK(std::strcmp(plan->steps[1].reason, "prefill_attn_gpu") == 0);
  CHECK(plan->steps[2].assigned_dev == FS_DEV_CPU_NEON);
  CHECK(std::strcmp(plan->steps[2].reason, "cpu_control_attn") == 0);
  CHECK(plan->steps[3].assigned_dev == FS_DEV_CPU_NEON);
  CHECK(plan->steps[4].assigned_dev == FS_DEV_HTP0);
  CHECK(std::strcmp(plan->steps[4].reason, "decode_htp") == 0);
  CHECK(plan->steps[5].assigned_dev == FS_DEV_HTP1);
  CHECK(std::strcmp(plan->steps[5].reason, "decode_htp") == 0);
  CHECK(plan->steps[6].assigned_dev == FS_DEV_HTP0);
  CHECK(std::strcmp(plan->steps[6].reason, "decode_htp") == 0);
  CHECK(plan->planned_fallback_copies == 0u);
  CHECK(plan->planned_zero_copy_handoffs >= 3u);

  /* Execute prefill + control steps 0..3, mirror token 0 to b_rope_shard1, then run dual-HTP decode */
  CHECK(fs_execute_plan(ctx, plan, ops, 7u) == FS_OK);

  /* Also verify bit-exact parity when both HTP0 and HTP1 execute the same Q4_0 vector */
  std::memcpy(b_rope_shard1->host_ptr, b_rope->host_ptr, vec_bytes);
  fs_op_desc_t htp0_op = ops[4];
  htp0_op.route_flags  = FS_ROUTE_FORCE_DEVICE;
  htp0_op.preferred_dev = FS_DEV_HTP0;
  fs_op_desc_t htp1_op = ops[5];
  htp1_op.route_flags  = FS_ROUTE_FORCE_DEVICE;
  htp1_op.preferred_dev = FS_DEV_HTP1;
  CHECK(fs_execute_op(ctx, &htp0_op, nullptr) == FS_OK);
  CHECK(fs_execute_op(ctx, &htp1_op, nullptr) == FS_OK);

  fs_parity_t htp_par;
  CHECK(fs_compute_parity_f32(static_cast<const float*>(b_dec0->host_ptr),
                              static_cast<const float*>(b_dec1->host_ptr), D, &htp_par) == FS_OK);
  CHECK(htp_par.exact_match == 1);

  fs_telemetry_t tel;
  CHECK(fs_context_get_telemetry(ctx, &tel) == FS_OK);
  CHECK(tel.gpu_ops == 2u);
  CHECK(tel.cpu_ops == 2u);
  CHECK(tel.htp_ops == 5u);
  CHECK(tel.tpu_ops == 0u);
  CHECK(tel.fallback_copies == 0u);
  CHECK(tel.zero_copy_handoffs >= 3u);

  fs_plan_destroy(plan);
  fs_context_destroy(ctx);
  return true;
}

static bool test_fixture_calibration_and_thresholds() {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_QCOM_IQ9075;
  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

  CHECK(fs_context_calibrate_vk_caps(nullptr, nullptr) == FS_ERR_INVALID_ARG);
  CHECK(fs_topology_apply_vk_caps(nullptr, nullptr) == FS_ERR_INVALID_ARG);

  fs_dmabuf_t *a = nullptr, *b = nullptr, *c = nullptr;
  CHECK(fs_buffer_alloc(ctx, 64u * 32u * sizeof(float), FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &a) ==
        FS_OK);
  CHECK(fs_buffer_alloc(ctx, 32u * 32u * sizeof(float), FS_DEV_CPU_NEON,
                        FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_ZERO_INIT, &b) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 64u * 32u * sizeof(float), FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &c) ==
        FS_OK);

  /* 1. COOP_MATRIX lowers prefill_m_threshold to 16 -> M=16 prefill GEMM routes to Adreno 663 */
  fs_vk_gpu_caps_t caps_coop = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_COOP_MATRIX);
  CHECK(fs_context_calibrate_vk_caps(ctx, &caps_coop) == FS_OK);
  const fs_topology_t* topo = fs_context_topology(ctx);
  CHECK(topo->prefill_m_threshold == 16u);
  CHECK((topo->devices[FS_DEV_GPU_VK].caps & FS_CAP_VK_COOP_MATRIX) != 0u);
  CHECK(topo->devices[FS_DEV_GPU_VK].peak_gflops_fp16 > 2000.0f);

  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type         = FS_OP_PREFILL_GEMM;
  op.phase        = FS_PHASE_PREFILL;
  op.m_dim        = 16u;
  op.k_dim        = 32u;
  op.n_dim        = 32u;
  op.act_dtype    = FS_DTYPE_F32;
  op.weight_dtype = FS_DTYPE_F32;
  op.route_flags  = FS_ROUTE_NO_CONTINUITY_BONUS;
  op.input_a      = a;
  op.input_b      = b;
  op.output       = c;

  fs_plan_t* p_coop = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p_coop) == FS_OK);
  CHECK(p_coop->steps[0].assigned_dev == FS_DEV_GPU_VK);
  fs_plan_destroy(p_coop);

  /* 2. MINIMAL raises prefill_m_threshold to 48 -> M=32 generic GEMM routes to Hexagon HTP */
  fs_vk_gpu_caps_t caps_min = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_MINIMAL);
  CHECK(fs_context_calibrate_vk_caps(ctx, &caps_min) == FS_OK);
  topo = fs_context_topology(ctx);
  CHECK(topo->prefill_m_threshold == 48u);
  CHECK((topo->devices[FS_DEV_GPU_VK].caps & FS_CAP_VK_COOP_MATRIX) == 0u);
  CHECK((topo->devices[FS_DEV_GPU_VK].caps & FS_CAP_VK_INT8_DOT) == 0u);
  CHECK(topo->devices[FS_DEV_GPU_VK].peak_gflops_fp16 == 1536.0f);

  fs_op_desc_t gemm32 = op;
  gemm32.type         = FS_OP_GEMM;
  gemm32.phase        = FS_PHASE_AUTO;
  gemm32.m_dim        = 32u;
  fs_plan_t* p_min    = nullptr;
  CHECK(fs_plan_create(ctx, &gemm32, 1u, &p_min) == FS_OK);
  CHECK(p_min->steps[0].assigned_dev == FS_DEV_HTP0 || p_min->steps[0].assigned_dev == FS_DEV_HTP1);
  fs_plan_destroy(p_min);

  /* 3. NO_DMABUF disables zero-copy GPU handoffs and prices bounce-copy cost */
  fs_vk_gpu_caps_t caps_no = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_NO_DMABUF);
  CHECK(fs_context_calibrate_vk_caps(ctx, &caps_no) == FS_OK);
  topo = fs_context_topology(ctx);
  CHECK((topo->devices[FS_DEV_GPU_VK].caps & FS_CAP_DMABUF) == 0u);
  CHECK((topo->global_caps & FS_CAP_VK_EXT_MEMORY_FD) == 0u);

  op.m_dim         = 64u;
  fs_plan_t* p_no  = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p_no) == FS_OK);
  CHECK(p_no->steps[0].assigned_dev == FS_DEV_GPU_VK);
  CHECK(p_no->steps[0].zero_copy == 0);
  CHECK(p_no->planned_fallback_copies == 1u);
  fs_plan_destroy(p_no);

  /* 4. Re-calibrating back to FULL restores threshold=32 and zero-copy DMA-BUF */
  fs_vk_gpu_caps_t caps_full = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_FULL);
  CHECK(fs_context_calibrate_vk_caps(ctx, &caps_full) == FS_OK);
  topo = fs_context_topology(ctx);
  CHECK(topo->prefill_m_threshold == 32u);
  CHECK((topo->devices[FS_DEV_GPU_VK].caps & FS_CAP_DMABUF) != 0u);
  CHECK((topo->global_caps & FS_CAP_VK_EXT_MEMORY_FD) != 0u);

  fs_plan_t* p_full = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p_full) == FS_OK);
  CHECK(p_full->steps[0].assigned_dev == FS_DEV_GPU_VK);
  CHECK(p_full->steps[0].zero_copy == 1);
  fs_plan_destroy(p_full);

  fs_context_destroy(ctx);
  return true;
}

static bool test_control_vs_prefill_attention() {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_QCOM_IQ9075;
  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

  fs_dmabuf_t *a = nullptr, *b = nullptr;
  CHECK(fs_buffer_alloc(ctx, 64u * 32u * sizeof(float), FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &a) ==
        FS_OK);
  CHECK(fs_buffer_alloc(ctx, 64u * 32u * sizeof(float), FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &b) ==
        FS_OK);

  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type        = FS_OP_ATTN_SOFTMAX;
  op.phase       = FS_PHASE_CONTROL;
  op.m_dim       = 64u;
  op.n_dim       = 32u;
  op.act_dtype   = FS_DTYPE_F32;
  op.route_flags = FS_ROUTE_NO_CONTINUITY_BONUS;
  op.input_a     = a;
  op.output      = b;

  fs_plan_t* p_ctrl = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p_ctrl) == FS_OK);
  CHECK(p_ctrl->steps[0].assigned_dev == FS_DEV_CPU_NEON);
  CHECK(std::strcmp(p_ctrl->steps[0].reason, "cpu_control_attn") == 0);
  fs_plan_destroy(p_ctrl);

  op.phase         = FS_PHASE_PREFILL;
  fs_plan_t* p_pre = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p_pre) == FS_OK);
  CHECK(p_pre->steps[0].assigned_dev == FS_DEV_GPU_VK);
  CHECK(std::strcmp(p_pre->steps[0].reason, "prefill_attn_gpu") == 0);
  fs_plan_destroy(p_pre);

  CHECK(fs_context_set_device_enabled(ctx, FS_DEV_GPU_VK, 0) == FS_OK);
  fs_plan_t* p_off = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p_off) == FS_OK);
  CHECK(p_off->steps[0].assigned_dev == FS_DEV_CPU_NEON);
  fs_plan_destroy(p_off);

  /* Re-enable GPU but strip subgroup ops via calibration -> degrades prefill attention to CPU */
  CHECK(fs_context_set_device_enabled(ctx, FS_DEV_GPU_VK, 1) == FS_OK);
  fs_vk_gpu_caps_t no_sg = fs_vk_adreno663_mock_caps(FS_ADRENO663_FIXTURE_FULL);
  no_sg.subgroup_ops     = 0u;
  CHECK(fs_context_calibrate_vk_caps(ctx, &no_sg) == FS_OK);
  fs_plan_t* p_nosg = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p_nosg) == FS_OK);
  CHECK(p_nosg->steps[0].assigned_dev == FS_DEV_CPU_NEON);
  fs_plan_destroy(p_nosg);

  fs_context_destroy(ctx);
  return true;
}

static bool test_vulkan_backend_profile_and_parity() {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_QCOM_IQ9075;
  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

  fs_vulkan_dmabuf_config_t vcfg = fs_vulkan_dmabuf_config_default();
  vcfg.allow_mock_fallback       = 1;
  vcfg.require_linear_layout     = 1;
  CHECK(fs_backend_register_vulkan_dmabuf(ctx, &vcfg) == FS_OK);

  fs_vulkan_dmabuf_profile_t prof;
  std::memset(&prof, 0, sizeof(prof));
  CHECK(fs_backend_vulkan_dmabuf_get_profile(ctx, &prof) == FS_OK);
  CHECK(prof.active_imports == 0u);
  CHECK(prof.total_imports == 0u);

  const uint32_t M = 32u;
  const uint32_t D = 32u;
  fs_dmabuf_t *a = nullptr, *w = nullptr, *o = nullptr;
  CHECK(fs_buffer_alloc(ctx, M * D * sizeof(float), FS_DEV_CPU_NEON, FS_BUF_NO_POOL, &a) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, D * D * sizeof(float), FS_DEV_GPU_VK,
                        FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_NO_POOL, &w) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, M * D * sizeof(float), FS_DEV_GPU_VK, FS_BUF_NO_POOL, &o) == FS_OK);

  auto* pa = static_cast<float*>(a->host_ptr);
  auto* pw = static_cast<float*>(w->host_ptr);
  for (uint32_t i = 0; i < M * D; ++i) pa[i] = static_cast<float>((i % 9u) - 4) * 0.25f;
  for (uint32_t i = 0; i < D * D; ++i) pw[i] = static_cast<float>((i % 5u) - 2) * 0.5f;

  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type         = FS_OP_PREFILL_GEMM;
  op.phase        = FS_PHASE_PREFILL;
  op.m_dim        = M;
  op.k_dim        = D;
  op.n_dim        = D;
  op.act_dtype    = FS_DTYPE_F32;
  op.weight_dtype = FS_DTYPE_F32;
  op.route_flags  = FS_ROUTE_NO_CONTINUITY_BONUS;
  op.input_a      = a;
  op.input_b      = w;
  op.output       = o;

  fs_plan_step_t step;
  CHECK(fs_execute_op(ctx, &op, &step) == FS_OK);
  CHECK(step.assigned_dev == FS_DEV_GPU_VK);

  std::vector<float> ref(M * D, 0.0f);
  ref_gemm_f32(pa, pw, ref.data(), M, D, D);
  fs_parity_t par;
  CHECK(fs_compute_parity_f32(static_cast<const float*>(o->host_ptr), ref.data(), M * D, &par) ==
        FS_OK);
  CHECK(par.exact_match == 1);

  CHECK(fs_backend_vulkan_dmabuf_get_profile(ctx, &prof) == FS_OK);
  CHECK(prof.total_imports >= 3u);
  CHECK(prof.active_imports >= 3u);

  /* Tiled GPU -> linear HTP0 handoff must fail closed */
  fs_buf_attr_t tiled = fs_buf_attr_default(FS_DEV_GPU_VK);
  tiled.layout        = FS_LAYOUT_TILED;
  tiled.layout_mask   = FS_LAYOUT_BIT(FS_LAYOUT_TILED);
  fs_dmabuf_t* bt     = nullptr;
  CHECK(fs_buffer_alloc_reconciled(ctx, 4096u, &tiled, 1u, FS_DEV_GPU_VK,
                                   FS_BUF_ZERO_INIT | FS_BUF_NO_POOL, &bt, nullptr) == FS_OK);
  CHECK(fs_buffer_handoff(ctx, bt, FS_DEV_GPU_VK, FS_DEV_HTP0, nullptr) == FS_ERR_UNSUPPORTED);

  fs_buffer_release(ctx, bt);
  fs_buffer_release(ctx, a);
  fs_buffer_release(ctx, w);
  fs_buffer_release(ctx, o);

  CHECK(fs_backend_vulkan_dmabuf_get_profile(ctx, &prof) == FS_OK);
  CHECK(prof.active_imports == 0u);
  CHECK(prof.total_releases == prof.total_imports);

  fs_context_destroy(ctx);
  return true;
}

static bool test_dual_htp_degradation_chain() {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_QCOM_IQ9075;
  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

  fs_dmabuf_t *a = nullptr, *w = nullptr, *o = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &a) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_HTP1, FS_BUF_IMMUTABLE_WEIGHT | FS_BUF_ZERO_INIT, &w) ==
        FS_OK);
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &o) == FS_OK);

  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type         = FS_OP_DECODE_GEMV;
  op.phase        = FS_PHASE_DECODE;
  op.m_dim        = 1u;
  op.k_dim        = 32u;
  op.n_dim        = 32u;
  op.act_dtype    = FS_DTYPE_F32;
  op.weight_dtype = FS_DTYPE_Q4_0;
  op.route_flags  = FS_ROUTE_NO_CONTINUITY_BONUS;
  op.input_a      = a;
  op.input_b      = w;
  op.output       = o;

  CHECK(fs_context_set_device_enabled(ctx, FS_DEV_HTP0, 0) == FS_OK);
  fs_plan_t* p1 = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p1) == FS_OK);
  CHECK(p1->steps[0].assigned_dev == FS_DEV_HTP1);
  fs_plan_destroy(p1);

  CHECK(fs_context_set_device_enabled(ctx, FS_DEV_HTP1, 0) == FS_OK);
  fs_plan_t* p2 = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p2) == FS_OK);
  CHECK(p2->steps[0].assigned_dev == FS_DEV_GPU_VK);
  CHECK(p2->steps[0].degraded == 1);
  fs_plan_destroy(p2);

  CHECK(fs_context_set_device_enabled(ctx, FS_DEV_GPU_VK, 0) == FS_OK);
  fs_plan_t* p3 = nullptr;
  CHECK(fs_plan_create(ctx, &op, 1u, &p3) == FS_OK);
  CHECK(p3->steps[0].assigned_dev == FS_DEV_CPU_NEON);
  CHECK(p3->steps[0].degraded == 1);
  fs_plan_destroy(p3);

  fs_context_destroy(ctx);
  return true;
}

int main() {
  bool ok = true;
  ok &= test_three_domain_iq9075_pipeline();
  ok &= test_fixture_calibration_and_thresholds();
  ok &= test_control_vs_prefill_attention();
  ok &= test_vulkan_backend_profile_and_parity();
  ok &= test_dual_htp_degradation_chain();
  if (ok) {
    std::printf("[PASS] test_adreno663_iq9075 (%d checks)\n", g_pass);
    return 0;
  }
  std::fprintf(stderr, "[FAIL] test_adreno663_iq9075 (%d passed, %d failed)\n", g_pass, g_fail);
  return 1;
}
