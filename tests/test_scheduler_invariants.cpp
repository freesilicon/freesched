/*
 * Standalone deterministic scheduler invariant tests for freesched.
 *
 * Covers admission invariants, starvation avoidance, malformed/zero-budget
 * requests, priority/load monotonicity, and boundary conditions across:
 *   - Cell prefix-affinity / KV-pressure / round-robin router
 *   - Thermal dispatch calendar hysteresis & queue/thread bounds
 *   - Core heterogeneous cost-model router & handoff policy validation
 *   - Speculative KV slack ring bounds & rollback invariants
 *   - MoE streamer overlap plan bounds & atomic speculative commits
 *   - LMKD governor admission overflow & fail-closed gating
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freesched.h"
#include "freesched/fs_cell_router.h"
#include "freesched/fs_governor.h"
#include "fs_moe_stream.h"
#include "fs_thermal_calendar.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
      return false;                                                                    \
    }                                                                                  \
  } while (0)

namespace {

fs_cell_node_desc_t make_cell_node(uint32_t id,
                                   fs_cell_role_t role,
                                   uint64_t used,
                                   uint64_t cap,
                                   uint32_t inflight,
                                   int healthy) {
  fs_cell_node_desc_t nd;
  std::memset(&nd, 0, sizeof(nd));
  nd.node_id            = id;
  nd.role               = role;
  nd.healthy            = healthy;
  nd.epoch_id           = 1ULL;
  nd.kv_used_blocks     = used;
  nd.kv_capacity_blocks = cap;
  nd.inflight_requests  = inflight;
  return nd;
}

/* 1. Cell router: malformed weights, tied-affinity hits, load monotonicity,
 *    zero-budget/boundary admission, round-robin starvation avoidance, offset saturation. */
bool test_cell_router_invariants() {
  /* 1a. Negative, NaN, and Inf penalty weights & malformed configs fail closed. */
  {
    fs_cell_router_t* r = reinterpret_cast<fs_cell_router_t*>(0x1);
    fs_cell_router_config_t bad = fs_cell_router_config_default();
    bad.kv_pressure_weight = -0.01f;
    CHECK(fs_cell_router_create(&bad, &r) == FS_ERR_INVALID_ARG);
    CHECK(r == nullptr);

    bad = fs_cell_router_config_default();
    bad.queue_depth_weight = -1.0f;
    CHECK(fs_cell_router_create(&bad, &r) == FS_ERR_INVALID_ARG);
    CHECK(r == nullptr);

    bad = fs_cell_router_config_default();
    bad.kv_pressure_weight = NAN;
    CHECK(fs_cell_router_create(&bad, &r) == FS_ERR_INVALID_ARG);

    bad = fs_cell_router_config_default();
    bad.queue_depth_weight = INFINITY;
    CHECK(fs_cell_router_create(&bad, &r) == FS_ERR_INVALID_ARG);

    bad = fs_cell_router_config_default();
    bad.kv_soft_watermark = 0.90f;
    bad.kv_hard_watermark = 0.80f;
    CHECK(fs_cell_router_create(&bad, &r) == FS_ERR_INVALID_ARG);

    bad = fs_cell_router_config_default();
    bad.struct_size = 1u;
    CHECK(fs_cell_router_create(&bad, &r) == FS_ERR_INVALID_ARG);

    CHECK(fs_cell_router_create(nullptr, nullptr) == FS_ERR_INVALID_ARG);
  }

  /* 1b. Tied-affinity cool replicas must report PREFIX_HIT (never false spillover/miss). */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
    cfg.kv_soft_watermark       = 0.75f;
    cfg.kv_hard_watermark       = 0.90f;
    cfg.queue_depth_weight      = 0.05f;

    fs_cell_router_t* r = nullptr;
    CHECK(fs_cell_router_create(&cfg, &r) == FS_OK);

    /* Node 0 has slightly lower KV pressure (0.10 vs 0.12) but deeper queue (10 vs 0). */
    const fs_cell_node_desc_t n0 = make_cell_node(0u, FS_CELL_ROLE_HYBRID, 10u, 100u, 10u, 1);
    const fs_cell_node_desc_t n1 = make_cell_node(1u, FS_CELL_ROLE_HYBRID, 12u, 100u, 0u, 1);
    CHECK(fs_cell_router_upsert_node(r, &n0) == FS_OK);
    CHECK(fs_cell_router_upsert_node(r, &n1) == FS_OK);

    const uint64_t hashes[4] = {0xA1ULL, 0xA2ULL, 0xA3ULL, 0xA4ULL};
    CHECK(fs_cell_router_record_warm_blocks(r, 0u, 1ULL, hashes, 4u, 1000ULL) == FS_OK);
    CHECK(fs_cell_router_record_warm_blocks(r, 1u, 1ULL, hashes, 4u, 1000ULL) == FS_OK);

    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id   = 1u;
    req.phase        = FS_CELL_PHASE_AUTO;
    req.block_hashes = hashes;
    req.num_blocks   = 4u;
    req.now_ms       = 1100ULL;

    fs_cell_decision_t dec;
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);
    CHECK(dec.matched_blocks == 4u);
    CHECK(dec.spilled_over == 0);
    CHECK(dec.reason == FS_CELL_REASON_PREFIX_HIT);
    CHECK(dec.miss_class == FS_CELL_MISS_NONE);

    fs_cell_stats_t st;
    CHECK(fs_cell_router_get_stats(r, &st) == FS_OK);
    CHECK(st.full_prefix_hits == 1ULL);
    CHECK(st.spillovers == 0ULL);
    CHECK(st.miss_server_eviction_or_spill == 0ULL);

    /* Queue-depth monotonicity: flip queues so node 0 is idle and node 1 is deep -> picks 0. */
    CHECK(fs_cell_router_update_node_telemetry(r, 0u, 1ULL, 12u, 0u, 1) == FS_OK);
    CHECK(fs_cell_router_update_node_telemetry(r, 1u, 1ULL, 10u, 10u, 1) == FS_OK);
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 0u);
    CHECK(dec.spilled_over == 0);
    CHECK(dec.reason == FS_CELL_REASON_PREFIX_HIT);

    /* True spillover: clear node 1 prefixes and push node 0 past hard watermark. */
    CHECK(fs_cell_router_clear_node_prefixes(r, 1u) == FS_OK);
    CHECK(fs_cell_router_update_node_telemetry(r, 0u, 1ULL, 92u, 0u, 1) == FS_OK);
    CHECK(fs_cell_router_update_node_telemetry(r, 1u, 1ULL, 10u, 0u, 1) == FS_OK);
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);
    CHECK(dec.matched_blocks == 0u);
    CHECK(dec.spilled_over == 1);
    CHECK(dec.reason == FS_CELL_REASON_KV_SPILLOVER);
    CHECK(dec.miss_class == FS_CELL_MISS_SERVER_EVICTION_OR_SPILL);

    fs_cell_router_destroy(r);
  }

  /* 1c. Zero-budget / boundary admission checks & over-capacity rejection. */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
    cfg.max_inflight_per_node   = 2u;

    fs_cell_router_t* r = nullptr;
    CHECK(fs_cell_router_create(&cfg, &r) == FS_OK);

    /* Node 0 already over KV capacity (105 > 100); node 1 at exact cap-1 inflight (1 < 2). */
    const fs_cell_node_desc_t n0 = make_cell_node(0u, FS_CELL_ROLE_HYBRID, 105u, 100u, 0u, 1);
    const fs_cell_node_desc_t n1 = make_cell_node(1u, FS_CELL_ROLE_HYBRID, 50u, 100u, 1u, 1);
    CHECK(fs_cell_router_upsert_node(r, &n0) == FS_OK);
    CHECK(fs_cell_router_upsert_node(r, &n1) == FS_OK);

    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id          = 10u;
    req.phase               = FS_CELL_PHASE_AUTO;
    req.num_blocks          = 0u;
    req.estimated_kv_blocks = 0ULL; /* Zero-budget request still respects over-capacity node. */
    req.now_ms              = 2000ULL;

    fs_cell_decision_t dec;
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);

    /* Exact capacity boundary: used=50 + est=50 == 100 -> admitted; est=51 -> FS_ERR_NO_MEMORY. */
    req.estimated_kv_blocks = 50ULL;
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);
    req.estimated_kv_blocks = 51ULL;
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_ERR_NO_MEMORY);

    /* Exact inflight boundary: node 1 hits cap (2 == 2) -> FS_ERR_NO_MEMORY because node 0 has q_ok. */
    req.estimated_kv_blocks = 1ULL;
    CHECK(fs_cell_router_update_node_telemetry(r, 1u, 1ULL, 50u, 2u, 1) == FS_OK);
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_ERR_NO_MEMORY);
    /* Both nodes at inflight cap -> FS_ERR_BUSY. */
    CHECK(fs_cell_router_update_node_telemetry(r, 0u, 1ULL, 50u, 2u, 1) == FS_OK);
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_ERR_BUSY);

    /* Malformed request: num_blocks > 0 with NULL block_hashes. */
    req.num_blocks   = 2u;
    req.block_hashes = nullptr;
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_ERR_INVALID_ARG);

    fs_cell_router_destroy(r);
  }

  /* 1d. Round-robin starvation avoidance across healthy/saturated/recovering nodes. */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_ROUND_ROBIN;
    cfg.max_inflight_per_node   = 1u;

    fs_cell_router_t* r = nullptr;
    CHECK(fs_cell_router_create(&cfg, &r) == FS_OK);
    for (uint32_t i = 0; i < 4u; ++i) {
      const fs_cell_node_desc_t nd = make_cell_node(i, FS_CELL_ROLE_HYBRID, 0u, 100u, 0u, 1);
      CHECK(fs_cell_router_upsert_node(r, &nd) == FS_OK);
    }

    uint32_t counts[4] = {0u, 0u, 0u, 0u};
    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.phase  = FS_CELL_PHASE_AUTO;
    req.now_ms = 3000ULL;

    /* Temporarily saturate node 2 for 6 requests, then restore it for 12 more. */
    CHECK(fs_cell_router_update_node_telemetry(r, 2u, 1ULL, 0u, 1u, 1) == FS_OK);
    for (uint32_t step = 0; step < 6u; ++step) {
      fs_cell_decision_t dec;
      CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
      CHECK(dec.selected_node_id != 2u);
      counts[dec.selected_node_id]++;
    }
    CHECK(counts[0] == 2u && counts[1] == 2u && counts[2] == 0u && counts[3] == 2u);

    CHECK(fs_cell_router_update_node_telemetry(r, 2u, 1ULL, 0u, 0u, 1) == FS_OK);
    for (uint32_t step = 0; step < 12u; ++step) {
      fs_cell_decision_t dec;
      CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
      counts[dec.selected_node_id]++;
    }
    /* Node 2 gets exactly 3 turns in the 12-request recovery window (zero starvation). */
    CHECK(counts[0] == 5u && counts[1] == 5u && counts[2] == 3u && counts[3] == 5u);
    fs_cell_router_destroy(r);
  }

  /* 1e. divergence_token_offset saturates cleanly instead of wrapping uint32_t. */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.block_tokens            = (1u << 30);

    fs_cell_router_t* r = nullptr;
    CHECK(fs_cell_router_create(&cfg, &r) == FS_OK);
    const fs_cell_node_desc_t n0 = make_cell_node(0u, FS_CELL_ROLE_HYBRID, 0u, 100u, 0u, 1);
    CHECK(fs_cell_router_upsert_node(r, &n0) == FS_OK);

    const uint64_t h1[5] = {1ULL, 2ULL, 3ULL, 4ULL, 5ULL};
    const uint64_t h2[5] = {1ULL, 2ULL, 3ULL, 4ULL, 99ULL}; /* Diverges at block 4 */

    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.session_id   = 42ULL;
    req.phase        = FS_CELL_PHASE_AUTO;
    req.block_hashes = h1;
    req.num_blocks   = 5u;
    req.now_ms       = 1000ULL;

    fs_cell_decision_t dec;
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);

    req.block_hashes = h2;
    req.now_ms       = 1100ULL;
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
    CHECK(dec.miss_class == FS_CELL_MISS_CLIENT_PREFIX_MUTATION);
    CHECK(dec.divergence_block_idx == 4u);
    CHECK(dec.divergence_token_offset == UINT32_MAX);
    fs_cell_router_destroy(r);
  }

  return true;
}

/* 2. Thermal calendar: upgrade hysteresis monotonicity, starvation avoidance on mixed/oscillating
 *    hot traces, queue-depth ramp monotonicity, and zero/malformed config bounds. */
bool test_thermal_calendar_invariants() {
  /* 2a. Mixed THROTTLED + SEVERE upgrade samples must not reset pending_count and starve in NORMAL. */
  {
    fs_thermal_calendar_config_t cfg = fs_thermal_calendar_config_default();
    cfg.enter_dwell_samples          = 2u;
    cfg.exit_dwell_samples           = 2u;
    cfg.min_state_dwell_ms           = 0u;

    fs_thermal_calendar_t* cal = nullptr;
    CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
    fs_thermal_decision_t d;

    /* (0.80, 0.97): hotter than (0.80, 0.80) -> must enter at least THROTTLED on sample 2. */
    CHECK(fs_thermal_calendar_observe(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, 1000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_NORMAL);
    CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 2000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_THROTTLED);

    /* Reverse order (0.97, 0.80): enters THROTTLED on sample 2 (no premature SEVERE, no starvation). */
    fs_thermal_calendar_reset(cal);
    CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 1000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_NORMAL);
    CHECK(fs_thermal_calendar_observe(cal, 0.80f, FS_THERMAL_STATUS_MODERATE, 2000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_THROTTLED);

    /* Two consecutive 0.97 samples still transition directly to SEVERE. */
    fs_thermal_calendar_reset(cal);
    CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 1000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_NORMAL);
    CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 2000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_SEVERE);

    /* Single noisy 0.97 spike followed by cool 0.30 still remains NORMAL. */
    fs_thermal_calendar_reset(cal);
    CHECK(fs_thermal_calendar_observe(cal, 0.97f, FS_THERMAL_STATUS_SEVERE, 1000u, &d) == FS_OK);
    CHECK(fs_thermal_calendar_observe(cal, 0.30f, FS_THERMAL_STATUS_NONE, 2000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_NORMAL && d.state_changes == 0u);

    /* Oscillating hot trace (0.80, 0.97, 0.80, 0.97...) never starves in NORMAL. */
    fs_thermal_calendar_reset(cal);
    for (uint32_t i = 0; i < 10u; ++i) {
      const float h = (i % 2u == 0u) ? 0.80f : 0.97f;
      CHECK(fs_thermal_calendar_observe(cal, h, FS_THERMAL_STATUS_MODERATE,
                                        (i + 1u) * 1000ULL, &d) == FS_OK);
      if (i >= 1u) {
        CHECK(d.pressure >= FS_PRESSURE_THROTTLED);
      }
    }
    fs_thermal_calendar_destroy(cal);
  }

  /* 2b. Rising 3-sample ramp with enter_dwell_samples = 3 transitions on sample 3. */
  {
    fs_thermal_calendar_config_t cfg = fs_thermal_calendar_config_default();
    cfg.enter_dwell_samples          = 3u;
    cfg.min_state_dwell_ms           = 0u;

    fs_thermal_calendar_t* cal = nullptr;
    CHECK(fs_thermal_calendar_create(&cfg, nullptr, &cal) == FS_OK);
    fs_thermal_decision_t d;

    CHECK(fs_thermal_calendar_observe(cal, 0.75f, FS_THERMAL_STATUS_MODERATE, 1000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_NORMAL);
    CHECK(fs_thermal_calendar_observe(cal, 0.85f, FS_THERMAL_STATUS_MODERATE, 2000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_NORMAL);
    CHECK(fs_thermal_calendar_observe(cal, 0.96f, FS_THERMAL_STATUS_SEVERE, 3000u, &d) == FS_OK);
    CHECK(d.pressure == FS_PRESSURE_THROTTLED);

    /* Queue-depth ramp monotonicity across [0.70, 0.95] while THROTTLED. */
    uint32_t prev_q = cfg.queue_depth_max;
    for (int step = 0; step <= 20; ++step) {
      const float h = 0.70f + (0.24f * static_cast<float>(step)) / 20.0f;
      CHECK(fs_thermal_calendar_observe(cal, h, FS_THERMAL_STATUS_MODERATE,
                                        4000u + static_cast<uint64_t>(step) * 1000u, &d) == FS_OK);
      CHECK(d.queue_depth_cap <= prev_q);
      CHECK(d.queue_depth_cap >= cfg.queue_depth_min);
      CHECK(d.queue_depth_cap <= cfg.queue_depth_max);
      prev_q = d.queue_depth_cap;
    }

    fs_thermal_calendar_destroy(cal);
  }

  /* 2c. Malformed queue bounds rejected fail-closed. */
  {
    fs_thermal_calendar_config_t bad = fs_thermal_calendar_config_default();
    bad.queue_depth_min              = 16u;
    bad.queue_depth_max              = 4u;
    fs_thermal_calendar_t* cal       = reinterpret_cast<fs_thermal_calendar_t*>(0x1);
    CHECK(fs_thermal_calendar_create(&bad, nullptr, &cal) == FS_ERR_INVALID_ARG);
    CHECK(cal == nullptr);
  }

  return true;
}

/* 3. Core heterogeneous router & topology: non-finite config/policy rejection, extreme
 *    cost score selection, error-path nulling, priority overrides, and dual-HTP fairness. */
bool test_core_router_invariants() {
  /* 3a. Non-finite continuity_bonus_us / iif_kthread_penalty_us rejected fail-closed. */
  {
    const float bad_vals[3] = {NAN, INFINITY, -INFINITY};
    for (float bv : bad_vals) {
      fs_config_t cfg = fs_config_default();
      cfg.mock_mode   = 1;
      cfg.continuity_bonus_us = bv;
      fs_context_t* ctx = reinterpret_cast<fs_context_t*>(0x1);
      CHECK(fs_context_create(&cfg, &ctx) == FS_ERR_INVALID_ARG);
      CHECK(ctx == nullptr);

      cfg = fs_config_default();
      cfg.mock_mode = 1;
      cfg.iif_kthread_penalty_us = bv;
      ctx = reinterpret_cast<fs_context_t*>(0x1);
      CHECK(fs_context_create(&cfg, &ctx) == FS_ERR_INVALID_ARG);
      CHECK(ctx == nullptr);
    }
  }

  /* 3b. Handoff policy validation rejects negative / NaN / Inf entries without mutation. */
  {
    fs_config_t cfg = fs_config_default();
    cfg.mock_mode   = 1;
    cfg.profile     = FS_PROFILE_PIXEL11_MALIBU;
    fs_context_t* ctx = nullptr;
    CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

    fs_handoff_policy_t pol;
    std::memset(&pol, 0, sizeof(pol));
    pol.directional_us[FS_DEV_GPU_VK][FS_DEV_TPU] = 12.0f;
    CHECK(fs_context_set_handoff_policy(ctx, &pol) == FS_OK);

    fs_handoff_policy_t bad = pol;
    bad.directional_us[FS_DEV_GPU_VK][FS_DEV_TPU] = -5.0f;
    CHECK(fs_context_set_handoff_policy(ctx, &bad) == FS_ERR_INVALID_ARG);

    bad = pol;
    bad.directional_us[FS_DEV_GPU_VK][FS_DEV_TPU] = NAN;
    CHECK(fs_context_set_handoff_policy(ctx, &bad) == FS_ERR_INVALID_ARG);

    bad = pol;
    bad.directional_us[FS_DEV_GPU_VK][FS_DEV_TPU] = INFINITY;
    CHECK(fs_context_set_handoff_policy(ctx, &bad) == FS_ERR_INVALID_ARG);

    bad = pol;
    bad.iif_kthread_penalty_us = INFINITY;
    CHECK(fs_context_set_handoff_policy(ctx, &bad) == FS_ERR_INVALID_ARG);

    /* Previous valid policy remains intact after rejected mutations. */
    CHECK(fs_topology_handoff_us(fs_context_topology(ctx), FS_DEV_GPU_VK, FS_DEV_TPU) == 12.0f);

    /* 3c. Extreme cost score (> 1e30f) still selects a valid online device cleanly. */
    fs_thermal_power_model_t extreme_tm;
    std::memset(&extreme_tm, 0, sizeof(extreme_tm));
    extreme_tm.kind       = FS_THERMAL_EXP;
    extreme_tm.p_dyn_w    = 10.0f;
    extreme_tm.p_leak0_w  = 1000.0f;
    extreme_tm.coeff      = 1.0f;
    extreme_tm.ref_temp_c = 25.0f;
    for (int d = FS_DEV_TPU; d < FS_DEV_COUNT; ++d) {
      CHECK(fs_context_set_device_thermal_model(ctx, static_cast<fs_dev_t>(d), &extreme_tm) == FS_OK);
      CHECK(fs_context_set_device_temp(ctx, static_cast<fs_dev_t>(d), 85.0f) == FS_OK);
    }

    fs_op_desc_t huge;
    std::memset(&huge, 0, sizeof(huge));
    huge.type         = FS_OP_GEMM;
    huge.m_dim        = UINT32_MAX;
    huge.k_dim        = UINT32_MAX;
    huge.n_dim        = UINT32_MAX;
    huge.act_dtype    = FS_DTYPE_F32;
    huge.weight_dtype = FS_DTYPE_F32;
    huge.route_flags  = FS_ROUTE_PREFER_LOW_POWER;

    fs_plan_t* plan = nullptr;
    CHECK(fs_plan_create(ctx, &huge, 1u, &plan) == FS_OK);
    CHECK(plan != nullptr);
    CHECK(plan->steps[0].assigned_dev != FS_DEV_NONE);
    fs_plan_destroy(plan);

    /* Malformed / empty plan request clears *out_plan to nullptr. */
    plan = reinterpret_cast<fs_plan_t*>(0x1);
    CHECK(fs_plan_create(ctx, &huge, 0u, &plan) == FS_ERR_INVALID_ARG);
    CHECK(plan == nullptr);

    /* Disabling all devices fails closed with FS_ERR_NO_BACKEND. */
    for (int d = FS_DEV_TPU; d < FS_DEV_COUNT; ++d) {
      CHECK(fs_context_set_device_enabled(ctx, static_cast<fs_dev_t>(d), 0) == FS_OK);
    }
    CHECK(fs_plan_create(ctx, &huge, 1u, &plan) == FS_ERR_NO_BACKEND);
    CHECK(plan == nullptr);

    fs_context_destroy(ctx);
  }

  /* 3d. Dual-HTP starvation avoidance on IQ-9075 across independent decode ops. */
  {
    fs_config_t cfg = fs_config_default();
    cfg.mock_mode   = 1;
    cfg.profile     = FS_PROFILE_QCOM_IQ9075;
    fs_context_t* ctx = nullptr;
    CHECK(fs_context_create(&cfg, &ctx) == FS_OK);

    fs_op_desc_t ops[8];
    std::memset(ops, 0, sizeof(ops));
    for (uint32_t i = 0; i < 8u; ++i) {
      ops[i].op_id        = i;
      ops[i].type         = FS_OP_DECODE_GEMV;
      ops[i].phase        = FS_PHASE_DECODE;
      ops[i].m_dim        = 1u;
      ops[i].k_dim        = 256u;
      ops[i].n_dim        = 256u;
      ops[i].act_dtype    = FS_DTYPE_F16;
      ops[i].weight_dtype = FS_DTYPE_Q4_0;
    }

    fs_plan_t* plan = nullptr;
    CHECK(fs_plan_create(ctx, ops, 8u, &plan) == FS_OK);
    uint32_t htp0 = 0u;
    uint32_t htp1 = 0u;
    for (uint32_t i = 0; i < 8u; ++i) {
      if (plan->steps[i].assigned_dev == FS_DEV_HTP0) ++htp0;
      if (plan->steps[i].assigned_dev == FS_DEV_HTP1) ++htp1;
    }
    CHECK(htp0 == 4u && htp1 == 4u);
    fs_plan_destroy(plan);
    fs_context_destroy(ctx);
  }

  return true;
}

/* 4. KV slack ring: UINT32_MAX sentinel/wraparound guard, zero-budget config rejection,
 *    and speculative slack boundary enforcement. */
bool test_kv_slack_ring_invariants() {
  /* Zero-budget / malformed configs rejected fail-closed. */
  fs_kv_slack_config_t bad = fs_kv_slack_config_default();
  bad.num_layers           = 0u;
  fs_kv_slack_ring_t* ring = nullptr;
  CHECK(fs_kv_slack_ring_create(&bad, &ring) == FS_ERR_INVALID_ARG);
  CHECK(ring == nullptr);

  bad        = fs_kv_slack_config_default();
  bad.kv_dim = 0u;
  CHECK(fs_kv_slack_ring_create(&bad, &ring) == FS_ERR_INVALID_ARG);

  bad             = fs_kv_slack_config_default();
  bad.window_size = UINT32_MAX - 4u;
  bad.slack_k     = 16u;
  CHECK(fs_kv_slack_ring_create(&bad, &ring) == FS_ERR_OVERFLOW);

  uint8_t full_layer[1] = {0u};
  bad                   = fs_kv_slack_config_default();
  bad.num_layers        = 1u;
  bad.kv_dim            = 4u;
  bad.max_full_ctx      = 0u;
  bad.is_sliding        = full_layer;
  CHECK(fs_kv_slack_ring_create(&bad, &ring) == FS_ERR_INVALID_ARG);

  /* Valid tiny sliding ring: W=4, slack=2 -> phys_rows=6. */
  fs_kv_slack_config_t cfg = fs_kv_slack_config_default();
  cfg.num_layers           = 1u;
  cfg.kv_dim               = 4u;
  cfg.window_size          = 4u;
  cfg.slack_k              = 2u;
  CHECK(fs_kv_slack_ring_create(&cfg, &ring) == FS_OK);

  const uint16_t kv[4] = {0x3C00u, 0x3C00u, 0x3C00u, 0x3C00u};
  /* UINT32_MAX collides with empty sentinel and wraps +1u -> must return FS_ERR_OVERFLOW. */
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, UINT32_MAX, kv, kv) == FS_ERR_OVERFLOW);
  CHECK(fs_kv_slack_ring_committed_pos(ring, 0u) == 0u);

  uint32_t out_n = 0u;
  CHECK(fs_kv_slack_ring_read_window_f32(ring, 0u, UINT32_MAX, 4u, nullptr, nullptr, nullptr,
                                         &out_n) == FS_ERR_OVERFLOW);

  /* Fill 4 committed tokens, enter speculative mode, verify strict [base, base + slack_k) bounds. */
  for (uint32_t pos = 0; pos < 4u; ++pos) {
    CHECK(fs_kv_slack_ring_append_f16(ring, 0u, pos, kv, kv) == FS_OK);
  }
  CHECK(fs_kv_slack_ring_begin_speculative(ring, 0u) == FS_OK);
  CHECK(fs_kv_slack_ring_begin_speculative(ring, 0u) == FS_ERR_BUSY);
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, 3u, kv, kv) == FS_ERR_OVERFLOW); /* < spec_base_pos */
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, 4u, kv, kv) == FS_OK);
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, 5u, kv, kv) == FS_OK);
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, 6u, kv, kv) == FS_ERR_OVERFLOW); /* >= base + slack */
  CHECK(fs_kv_slack_ring_commit_speculative(ring, 0u, 3u) == FS_ERR_INVALID_ARG); /* > written */
  CHECK(fs_kv_slack_ring_rollback_speculative(ring, 0u) == FS_OK);
  CHECK(fs_kv_slack_ring_committed_pos(ring, 0u) == 4u);

  /* Oldest live window token [0..3] must remain intact after rollback. */
  uint32_t positions[4] = {0u, 0u, 0u, 0u};
  CHECK(fs_kv_slack_ring_read_window_f32(ring, 0u, 3u, 4u, nullptr, nullptr, positions,
                                         &out_n) == FS_OK);
  CHECK(out_n == 4u && positions[0] == 0u && positions[3] == 3u);

  fs_kv_slack_ring_destroy(ring);
  return true;
}

fs_status_t synth_pack_read(uint32_t expert_idx,
                            uint32_t subtensor_idx,
                            void*    dst,
                            size_t   byte_size,
                            void*    user_data) {
  (void)subtensor_idx;
  (void)user_data;
  std::memset(dst, static_cast<int>(expert_idx & 0xFFu), byte_size);
  return FS_OK;
}

fs_status_t noop_expert_cb(const fs_dspark_union_entry_t* entry,
                           const fs_slot_lease_t*         lease,
                           void*                          user_data) {
  (void)entry;
  (void)lease;
  if (user_data) {
    (*static_cast<uint32_t*>(user_data))++;
  }
  return FS_OK;
}

/* 5. MoE streamer: malformed overlap plans fail closed without OOB, and speculative commits
 *    validate all accepted IDs atomically before mutating frequency/slot state. */
bool test_moe_stream_invariants() {
  char path_tpl[] = "/tmp/fs_sched_inv_XXXXXX";
  const int fd    = mkstemp(path_tpl);
  CHECK(fd >= 0);
  close(fd);

  fs_fspack_subtensor_desc_t sub;
  std::memset(&sub, 0, sizeof(sub));
  std::snprintf(sub.name, sizeof(sub.name), "w_gate");
  sub.role      = FS_SUBTENSOR_GATE;
  sub.ggml_type = FS_DTYPE_I8;
  sub.byte_size = 4096u;

  fs_fspack_pack_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.layer_idx      = 0u;
  spec.num_experts    = 8u;
  spec.num_subtensors = 1u;
  spec.subtensors     = &sub;

  fs_fspack_header_t hdr;
  const fs_status_t pack_rc = fs_fspack_pack_layer(path_tpl, &spec, synth_pack_read, nullptr, &hdr);
  fs_fspack_file_t* pack    = nullptr;
  const fs_status_t open_rc = (pack_rc == FS_OK) ? fs_fspack_open(path_tpl, &pack) : pack_rc;
  unlink(path_tpl);
  CHECK(pack_rc == FS_OK && open_rc == FS_OK && pack != nullptr);

  /* Invalid config: slot_count < miss_tile_max fails closed. */
  fs_moe_stream_config_t bad_cfg = fs_moe_stream_config_default();
  bad_cfg.slot_count             = 2u;
  bad_cfg.miss_tile_max          = 4u;
  fs_moe_streamer_t* s           = nullptr;
  CHECK(fs_moe_streamer_create(pack, &bad_cfg, &s) == FS_ERR_INVALID_ARG);
  CHECK(s == nullptr);

  fs_moe_stream_config_t cfg = fs_moe_stream_config_default();
  cfg.slot_count             = 4u;
  cfg.miss_tile_max          = 4u;
  cfg.io_threads             = 1u;
  CHECK(fs_moe_streamer_create(pack, &cfg, &s) == FS_OK);

  /* 5a. Malformed overlap plans fail closed before touching expert_freq or entries[]. */
  uint32_t cb_calls = 0u;
  fs_dspark_layer_plan_t bad_plan;
  std::memset(&bad_plan, 0, sizeof(bad_plan));
  bad_plan.hit_count = FS_MOE_MAX_EXPERTS + 1u;
  CHECK(fs_moe_execute_layer_overlap(s, &bad_plan, 0, nullptr, noop_expert_cb, &cb_calls) ==
        FS_ERR_INVALID_ARG);

  std::memset(&bad_plan, 0, sizeof(bad_plan));
  bad_plan.hit_count  = FS_MOE_MAX_EXPERTS - 1u;
  bad_plan.miss_count = 4u;
  CHECK(fs_moe_execute_layer_overlap(s, &bad_plan, 0, nullptr, noop_expert_cb, &cb_calls) ==
        FS_ERR_INVALID_ARG);

  std::memset(&bad_plan, 0, sizeof(bad_plan));
  bad_plan.hit_count            = 1u;
  bad_plan.entries[0].expert_id = 99u; /* >= num_experts (8) */
  bad_plan.entries[0].ref_count = 1u;
  CHECK(fs_moe_execute_layer_overlap(s, &bad_plan, 0, nullptr, noop_expert_cb, &cb_calls) ==
        FS_ERR_INVALID_ARG);
  CHECK(cb_calls == 0u);

  /* 5b. Atomic speculative commit: invalid ID at index 1 must not mutate expert_freq[0]. */
  CHECK(fs_moe_streamer_begin_speculative(s) == FS_OK);
  const uint32_t bad_accept[2] = {0u, 99u};
  CHECK(fs_moe_streamer_commit_speculative(s, bad_accept, 2u) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_expert_freq(s, 0u) == 0ULL);
  /* Streamer remains cleanly in speculative mode and rolls back without error. */
  CHECK(fs_moe_streamer_rollback_speculative(s) == FS_OK);

  fs_moe_streamer_destroy(s);
  fs_fspack_close(pack);
  return true;
}

/* 6. LMKD governor admission invariants: fail-closed gating and overflow-safe zram math. */
bool test_governor_lmkd_invariants() {
  fs_gov_config_t cfg;
  fs_gov_config_init_default(&cfg);

  fs_gov_meminfo_t mem;
  std::memset(&mem, 0, sizeof(mem));
  mem.mem_total_kb      = 16384000ULL;
  mem.mem_available_kb  = 12000000ULL;
  mem.active_file_kb    = 400000ULL;
  mem.inactive_file_kb  = 200000ULL;
  mem.swap_total_kb     = 4000000ULL;
  mem.swap_free_kb      = 0ULL;
  mem.has_mem_total     = true;
  mem.has_mem_available = true;
  mem.has_file_counters = true;

  fs_gov_vmstat_t vm;
  std::memset(&vm, 0, sizeof(vm));

  fs_gov_lmkd_policy_t pol;
  fs_gov_lmkd_policy_init_default(&pol);
  pol.app_zram_ratio = 1.0e-30f;

  fs_gov_lmkd_request_t req;
  std::memset(&req, 0, sizeof(req));
  req.model_bytes            = 0ULL;
  req.scratch_bytes          = 0ULL;
  req.pinned_mlock_or_dmabuf = true;

  fs_gov_lmkd_decision_t dec;
  /* Default config (opt-in false) must always fail closed. */
  CHECK(fs_gov_lmkd_evaluate_admission(&cfg, &pol, &mem, &vm, &req, &dec) ==
        FS_GOV_ERR_EXPERIMENTAL_DISABLED);

  cfg.experimental_opt_in = true;
  const int rc            = fs_gov_lmkd_evaluate_admission(&cfg, &pol, &mem, &vm, &req, &dec);
  if (!fs_gov_compiled_experimental()) {
    CHECK(rc == FS_GOV_ERR_EXPERIMENTAL_DISABLED);
  } else {
    CHECK(rc == FS_GOV_OK);
    CHECK(dec.admitted);
    CHECK(dec.estimated_zram_backing_kb == UINT64_MAX);

    /* Admission monotonicity: crossing safe_pinned_bytes transitions admitted true -> false. */
    req.model_bytes = dec.safe_pinned_bytes;
    CHECK(fs_gov_lmkd_evaluate_admission(&cfg, &pol, &mem, &vm, &req, &dec) == FS_GOV_OK);
    CHECK(dec.admitted);

    req.model_bytes = dec.safe_pinned_bytes + 1ULL;
    CHECK(fs_gov_lmkd_evaluate_admission(&cfg, &pol, &mem, &vm, &req, &dec) == FS_GOV_OK);
    CHECK(!dec.admitted);
    CHECK((dec.reason_flags & FS_GOV_LMKD_REASON_EXCEEDS_PINNED_CAP) != 0u);
  }
  return true;
}

} /* namespace */

int main(void) {
  struct {
    const char* name;
    bool (*fn)();
  } tests[] = {
      {"cell_router_invariants", &test_cell_router_invariants},
      {"thermal_calendar_invariants", &test_thermal_calendar_invariants},
      {"core_router_invariants", &test_core_router_invariants},
      {"kv_slack_ring_invariants", &test_kv_slack_ring_invariants},
      {"moe_stream_invariants", &test_moe_stream_invariants},
      {"governor_lmkd_invariants", &test_governor_lmkd_invariants},
  };

  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); ++i) {
    if (!tests[i].fn()) {
      std::fprintf(stderr, "test_scheduler_invariants: FAILED: %s\n", tests[i].name);
      return 1;
    }
    std::printf("[PASS] %s\n", tests[i].name);
  }
  std::printf("test_scheduler_invariants: ALL %zu SUITES PASSED\n",
              sizeof(tests) / sizeof(tests[0]));
  return 0;
}
