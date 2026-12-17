/*
 * Unit & adversarial tests for freesched/fs_cell_router.h.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freesched/fs_cell_router.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
      return false;                                                                    \
    }                                                                                  \
  } while (0)

static bool test_deterministic_prefix_hashing(void) {
  const uint32_t tok_a[48] = {
      1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
      17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
      33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48};
  uint32_t tok_b[48];
  std::memcpy(tok_b, tok_a, sizeof(tok_a));
  tok_b[35] = 9999u; /* Diverge in block 2; blocks 0 and 1 must match */

  size_t nb = 0u;
  CHECK(fs_cell_hash_tokens(tok_a, 48u, 16u, nullptr, 0u, &nb) == FS_OK);
  CHECK(nb == 3u);

  uint64_t ha[3] = {0, 0, 0};
  uint64_t hb[3] = {0, 0, 0};
  CHECK(fs_cell_hash_tokens(tok_a, 48u, 16u, ha, 2u, &nb) == FS_ERR_OVERFLOW);
  CHECK(fs_cell_hash_tokens(tok_a, 48u, 16u, ha, 3u, &nb) == FS_OK);
  CHECK(fs_cell_hash_tokens(tok_b, 48u, 16u, hb, 3u, &nb) == FS_OK);

  CHECK(ha[0] == hb[0]);
  CHECK(ha[1] == hb[1]);
  CHECK(ha[2] != hb[2]);

  /* Byte prompt hashing */
  const char* p1 = "0123456789abcdef0123456789abcdef";
  uint64_t    pb[2];
  size_t      pnb = 0u;
  CHECK(fs_cell_hash_prompt_bytes(p1, 32u, 16u, pb, 2u, &pnb) == FS_OK);
  CHECK(pnb == 2u);
  CHECK(pb[0] != pb[1]);
  CHECK(fs_cell_hash_tokens(nullptr, 16u, 16u, ha, 3u, &nb) == FS_ERR_INVALID_ARG);
  CHECK(fs_cell_hash_tokens(tok_a, 16u, 0u, ha, 3u, &nb) == FS_ERR_INVALID_ARG);
  return true;
}

static bool test_round_robin_and_offline_skip(void) {
  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = FS_CELL_POLICY_ROUND_ROBIN;

  fs_cell_router_t* router = nullptr;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

  for (uint32_t i = 0; i < 4u; ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = i;
    nd.role               = FS_CELL_ROLE_HYBRID;
    nd.healthy            = (i == 2u) ? 0 : 1; /* Node 2 offline */
    nd.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &nd) == FS_OK);
  }

  fs_cell_request_t req;
  std::memset(&req, 0, sizeof(req));
  req.request_id = 1u;
  req.phase      = FS_CELL_PHASE_AUTO;
  req.now_ms     = 1000u;

  uint32_t seen[6];
  for (int i = 0; i < 6; ++i) {
    fs_cell_decision_t dec;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
    CHECK(dec.reason == FS_CELL_REASON_ROUND_ROBIN);
    CHECK(dec.selected_node_id != 2u);
    seen[i] = dec.selected_node_id;
  }
  CHECK(seen[0] == 0u && seen[1] == 1u && seen[2] == 3u);
  CHECK(seen[3] == 0u && seen[4] == 1u && seen[5] == 3u);

  /* Mark all offline -> FS_ERR_NO_BACKEND */
  for (uint32_t i = 0; i < 4u; ++i) {
    CHECK(fs_cell_router_update_node_telemetry(router, i, 1ULL, 0u, 0u, 0) == FS_OK);
  }
  fs_cell_decision_t dec;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_NO_BACKEND);

  fs_cell_router_destroy(router);
  return true;
}

static bool test_prefix_affinity_ttl_and_kv_spillover(void) {
  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
  cfg.affinity_ttl_ms         = 5000ULL;
  cfg.kv_soft_watermark       = 0.70f;
  cfg.kv_hard_watermark       = 0.85f;
  cfg.max_inflight_per_node   = 4u;

  fs_cell_router_t* router = nullptr;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

  for (uint32_t i = 0; i < 4u; ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = i;
    nd.role               = FS_CELL_ROLE_HYBRID;
    nd.healthy            = 1;
    nd.kv_capacity_blocks = 100u;
    nd.kv_used_blocks     = (i == 3u) ? 5u : 20u;
    CHECK(fs_cell_router_upsert_node(router, &nd) == FS_OK);
  }

  const uint64_t hashes[4] = {101ULL, 202ULL, 303ULL, 404ULL};
  /* Warm blocks [0..2] on node 1 at t=1000ms */
  CHECK(fs_cell_router_record_warm_blocks(router, 1u, 1ULL, hashes, 3u, 1000ULL) == FS_OK);

  fs_cell_request_t req;
  std::memset(&req, 0, sizeof(req));
  req.request_id   = 10u;
  req.phase        = FS_CELL_PHASE_AUTO;
  req.block_hashes = hashes;
  req.num_blocks   = 4u;
  req.now_ms       = 2000ULL;

  fs_cell_decision_t dec;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.selected_node_id == 1u);
  CHECK(dec.selected_epoch_id == 1ULL);
  CHECK(dec.matched_blocks == 3u);
  CHECK(dec.spilled_over == 0);
  CHECK(dec.reason == FS_CELL_REASON_PREFIX_HIT);

  /* Push node 1 past kv_hard_watermark (88/100 = 0.88 >= 0.85) -> must spill over */
  CHECK(fs_cell_router_update_node_telemetry(router, 1u, 1ULL, 88u, 0u, 1) == FS_OK);
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.selected_node_id != 1u);
  CHECK(dec.selected_node_id == 3u); /* Lowest KV pressure (5/100) */
  CHECK(dec.spilled_over == 1);
  CHECK(dec.reason == FS_CELL_REASON_KV_SPILLOVER);

  /* Bring node 1 back cool, advance past TTL (1000 + 5000 < 7000) -> affinity expired */
  CHECK(fs_cell_router_update_node_telemetry(router, 1u, 1ULL, 10u, 0u, 1) == FS_OK);
  req.now_ms = 7000ULL;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.matched_blocks == 0u);
  CHECK(dec.reason == FS_CELL_REASON_PREFIX_MISS_LEAST_LOADED);

  fs_cell_stats_t st;
  CHECK(fs_cell_router_get_stats(router, &st) == FS_OK);
  CHECK(st.ttl_expirations == 3ULL);
  CHECK(st.spillovers == 1ULL);

  /* All nodes >= hard watermark: fail-safe chooses lowest pressure instead of failing */
  for (uint32_t i = 0; i < 4u; ++i) {
    CHECK(fs_cell_router_update_node_telemetry(router, i, 1ULL, 90u + i, 0u, 1) == FS_OK);
  }
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.selected_node_id == 0u);
  CHECK(dec.spilled_over == 1);

  fs_cell_router_destroy(router);
  return true;
}

static bool test_disaggregated_role_pinning_and_fallback(void) {
  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = FS_CELL_POLICY_DISAGGREGATED;
  cfg.allow_role_fallback     = 1;

  fs_cell_router_t* router = nullptr;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

  /* 2 Prefill (0,1) + 2 Decode (2,3) */
  for (uint32_t i = 0; i < 4u; ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = i;
    nd.role               = (i < 2u) ? FS_CELL_ROLE_PREFILL : FS_CELL_ROLE_DECODE;
    nd.healthy            = 1;
    nd.kv_capacity_blocks = 128u;
    nd.kv_used_blocks     = (i == 3u) ? 40u : 10u;
    CHECK(fs_cell_router_upsert_node(router, &nd) == FS_OK);
  }

  const uint64_t hashes[2] = {555ULL, 666ULL};
  CHECK(fs_cell_router_record_warm_blocks(router, 1u, 1ULL, hashes, 2u, 1000ULL) == FS_OK);

  /* Prefill must pick PREFILL pool (warm node 1) */
  fs_cell_request_t pre;
  std::memset(&pre, 0, sizeof(pre));
  pre.request_id        = 1u;
  pre.phase             = FS_CELL_PHASE_PREFILL;
  pre.block_hashes      = hashes;
  pre.num_blocks        = 2u;
  pre.now_ms            = 1100ULL;
  pre.preferred_node_id = FS_CELL_NODE_NONE;

  fs_cell_decision_t pre_dec;
  CHECK(fs_cell_router_select(router, &pre, &pre_dec) == FS_OK);
  CHECK(pre_dec.selected_node_id == 1u);
  CHECK(pre_dec.prefill_node_id == 1u);
  CHECK(pre_dec.role_pinned == 1);
  CHECK(pre_dec.kv_transfer_required == 0);

  /* Decode must pick DECODE pool (node 2 has lower KV pressure than node 3) */
  fs_cell_request_t dec_req = pre;
  dec_req.phase             = FS_CELL_PHASE_DECODE;
  dec_req.preferred_node_id = pre_dec.selected_node_id;

  fs_cell_decision_t dec_dec;
  CHECK(fs_cell_router_select(router, &dec_req, &dec_dec) == FS_OK);
  CHECK(dec_dec.selected_node_id == 2u);
  CHECK(dec_dec.prefill_node_id == 1u);
  CHECK(dec_dec.role_pinned == 1);
  CHECK(dec_dec.kv_transfer_required == 1);

  /* Take both PREFILL nodes offline -> graceful degraded fallback to DECODE pool */
  CHECK(fs_cell_router_update_node_telemetry(router, 0u, 1ULL, 10u, 0u, 0) == FS_OK);
  CHECK(fs_cell_router_update_node_telemetry(router, 1u, 1ULL, 10u, 0u, 0) == FS_OK);
  CHECK(fs_cell_router_select(router, &pre, &pre_dec) == FS_OK);
  CHECK(pre_dec.role_pinned == 0);
  CHECK(pre_dec.reason == FS_CELL_REASON_DEGRADED_FALLBACK);

  fs_cell_router_destroy(router);

  /* With allow_role_fallback=0, offline PREFILL pool fails closed */
  cfg.allow_role_fallback = 0;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);
  fs_cell_node_desc_t dec_only;
  std::memset(&dec_only, 0, sizeof(dec_only));
  dec_only.node_id            = 0u;
  dec_only.role               = FS_CELL_ROLE_DECODE;
  dec_only.healthy            = 1;
  dec_only.kv_capacity_blocks = 64u;
  CHECK(fs_cell_router_upsert_node(router, &dec_only) == FS_OK);
  CHECK(fs_cell_router_select(router, &pre, &pre_dec) == FS_ERR_NO_BACKEND);
  fs_cell_router_destroy(router);
  return true;
}

static bool test_concurrent_routing(void) {
  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
  cfg.max_affinity_entries    = 256u;
  fs_cell_router_t* router    = nullptr;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

  for (uint32_t i = 0; i < 4u; ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = i;
    nd.role               = FS_CELL_ROLE_HYBRID;
    nd.healthy            = 1;
    nd.kv_capacity_blocks = 200u;
    CHECK(fs_cell_router_upsert_node(router, &nd) == FS_OK);
  }

  std::atomic<int>         failures(0);
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t]() {
      uint64_t hs[4];
      for (int i = 0; i < 4; ++i) {
        hs[i] = static_cast<uint64_t>(t * 100 + i + 1);
      }
      for (int step = 0; step < 50; ++step) {
        fs_cell_request_t req;
        std::memset(&req, 0, sizeof(req));
        req.request_id   = static_cast<uint64_t>(t * 1000 + step);
        req.phase        = FS_CELL_PHASE_AUTO;
        req.block_hashes = hs;
        req.num_blocks   = 4u;
        req.now_ms       = static_cast<uint64_t>(1000 + step * 10);

        fs_cell_decision_t dec;
        if (fs_cell_router_select(router, &req, &dec) != FS_OK) {
          failures++;
        }
        if (fs_cell_router_record_warm_blocks(router, dec.selected_node_id, dec.selected_epoch_id,
                                              hs, 4u, req.now_ms) != FS_OK) {
          failures++;
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  CHECK(failures.load() == 0);

  fs_cell_stats_t st;
  CHECK(fs_cell_router_get_stats(router, &st) == FS_OK);
  CHECK(st.total_routes == 200ULL);
  fs_cell_router_destroy(router);
  return true;
}

static bool test_five_miss_classes_and_prefix_break_attribution(void) {
  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
  cfg.block_tokens            = 16u;
  cfg.kv_hard_watermark       = 0.85f;
  fs_cell_router_t* router    = nullptr;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

  for (uint32_t i = 0; i < 2u; ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = i;
    nd.role               = FS_CELL_ROLE_HYBRID;
    nd.healthy            = 1;
    nd.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &nd) == FS_OK);
  }

  /* 6 blocks = 96 tokens */
  uint32_t toks[96];
  for (uint32_t i = 0; i < 96u; ++i) toks[i] = 1000u + i;
  uint64_t h1[6];
  size_t   nh = 0u;
  CHECK(fs_cell_hash_tokens(toks, 96u, 16u, h1, 6u, &nh) == FS_OK);
  CHECK(nh == 6u);

  /* 1) Cold miss on Turn 0 */
  fs_cell_request_t req;
  std::memset(&req, 0, sizeof(req));
  req.request_id    = 1u;
  req.session_id    = 77u;
  req.phase         = FS_CELL_PHASE_AUTO;
  req.block_hashes  = h1;
  req.num_blocks    = 6u;
  req.prompt_tokens = 96u;
  req.now_ms        = 1000ULL;

  fs_cell_decision_t dec;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.miss_class == FS_CELL_MISS_COLD);
  CHECK(dec.divergence_block_idx == FS_CELL_NODE_NONE);
  CHECK(fs_cell_router_record_warm_blocks(router, dec.selected_node_id, dec.selected_epoch_id,
                                          h1, 6u, 1000ULL) == FS_OK);

  /* 2) Unaligned trailing tokens (prompt_tokens=101, 6 full blocks hit + 5 trailing tokens) */
  req.request_id    = 2u;
  req.prompt_tokens = 101u;
  req.now_ms        = 1100ULL;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.matched_blocks == 6u);
  CHECK(dec.miss_class == FS_CELL_MISS_SERVER_ALIGNMENT);

  /* 3) Client-side prefix mutation at block 2 (token offset 32): e.g. mid-chat tool-schema edit */
  toks[35] ^= 0x1234u;
  uint64_t h_mut[6];
  CHECK(fs_cell_hash_tokens(toks, 96u, 16u, h_mut, 6u, &nh) == FS_OK);
  req.request_id    = 3u;
  req.block_hashes  = h_mut;
  req.prompt_tokens = 96u;
  req.now_ms        = 1200ULL;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.miss_class == FS_CELL_MISS_CLIENT_PREFIX_MUTATION);
  CHECK(dec.divergence_block_idx == 2u);
  CHECK(dec.divergence_token_offset == 32u);
  CHECK(dec.client_invalidated_blocks == 4u); /* blocks [2..5] invalidated */
  CHECK(std::strcmp(fs_cell_miss_class_name(dec.miss_class), "client_prefix_mutation") == 0);

  /* Update warm blocks on node 0 for mutated prefix, then force KV spillover -> server_eviction_or_spill */
  CHECK(fs_cell_router_record_warm_blocks(router, dec.selected_node_id, dec.selected_epoch_id,
                                          h_mut, 6u, 1200ULL) == FS_OK);
  CHECK(fs_cell_router_update_node_telemetry(router, dec.selected_node_id, dec.selected_epoch_id,
                                             90u, 0u, 1) == FS_OK);
  req.request_id = 4u;
  req.now_ms     = 1300ULL;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.spilled_over == 1);
  CHECK(dec.miss_class == FS_CELL_MISS_SERVER_EVICTION_OR_SPILL);

  fs_cell_stats_t st;
  CHECK(fs_cell_router_get_stats(router, &st) == FS_OK);
  CHECK(st.miss_cold == 1ULL);
  CHECK(st.miss_server_alignment == 1ULL);
  CHECK(st.miss_client_prefix_mutation == 1ULL);
  CHECK(st.client_invalidated_blocks == 4ULL);
  CHECK(st.miss_server_eviction_or_spill == 1ULL);
  fs_cell_router_destroy(router);

  /* 4) Round-robin server_routing miss attribution */
  cfg.policy = FS_CELL_POLICY_ROUND_ROBIN;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);
  for (uint32_t i = 0; i < 2u; ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = i;
    nd.role               = FS_CELL_ROLE_HYBRID;
    nd.healthy            = 1;
    nd.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &nd) == FS_OK);
  }
  CHECK(fs_cell_router_record_warm_blocks(router, 0u, 1ULL, h1, 6u, 1000ULL) == FS_OK);
  req.session_id    = 88u;
  req.block_hashes  = h1;
  req.num_blocks    = 6u;
  req.prompt_tokens = 96u;
  req.now_ms        = 1100ULL;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK); /* Node 0 */
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK); /* Node 1 -> warm on 0! */
  CHECK(dec.selected_node_id == 1u);
  CHECK(dec.miss_class == FS_CELL_MISS_SERVER_ROUTING);
  fs_cell_router_destroy(router);
  return true;
}

static bool test_fenced_epoch_spot_failover(void) {
  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
  fs_cell_router_t* router    = nullptr;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

  for (uint32_t i = 0; i < 2u; ++i) {
    fs_cell_node_desc_t nd;
    std::memset(&nd, 0, sizeof(nd));
    nd.node_id            = i;
    nd.role               = FS_CELL_ROLE_HYBRID;
    nd.healthy            = 1;
    nd.epoch_id           = 1ULL;
    nd.kv_capacity_blocks = 128u;
    CHECK(fs_cell_router_upsert_node(router, &nd) == FS_OK);
  }

  const uint64_t hashes[3] = {11ULL, 22ULL, 33ULL};
  CHECK(fs_cell_router_record_warm_blocks(router, 0u, 1ULL, hashes, 3u, 1000ULL) == FS_OK);

  /* Advance epoch on node 0 (simulating Spot slice preemption + host-NIC/DRAM failover) */
  CHECK(fs_cell_router_advance_node_epoch(router, 0u, 1ULL) == FS_ERR_OWNERSHIP);
  CHECK(fs_cell_router_advance_node_epoch(router, 0u, 2ULL) == FS_OK);

  /* Stale pre-failover completions, telemetry updates, evictions, and upsert rollbacks must fail closed */
  CHECK(fs_cell_router_record_warm_blocks(router, 0u, 1ULL, hashes, 3u, 1050ULL) == FS_ERR_OWNERSHIP);
  CHECK(fs_cell_router_update_node_telemetry(router, 0u, 1ULL, 99u, 5u, 1) == FS_ERR_OWNERSHIP);
  CHECK(fs_cell_router_evict_node_blocks(router, 0u, 1ULL, hashes, 1u) == FS_ERR_OWNERSHIP);
  fs_cell_node_desc_t stale_up;
  std::memset(&stale_up, 0, sizeof(stale_up));
  stale_up.node_id            = 0u;
  stale_up.role               = FS_CELL_ROLE_HYBRID;
  stale_up.healthy            = 1;
  stale_up.epoch_id           = 1ULL;
  stale_up.kv_capacity_blocks = 128u;
  CHECK(fs_cell_router_upsert_node(router, &stale_up) == FS_ERR_OWNERSHIP);

  fs_cell_request_t req;
  std::memset(&req, 0, sizeof(req));
  req.request_id   = 50u;
  req.phase        = FS_CELL_PHASE_AUTO;
  req.block_hashes = hashes;
  req.num_blocks   = 3u;
  req.now_ms       = 1100ULL;

  fs_cell_decision_t dec;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.matched_blocks == 0u); /* Prior-epoch warm stamps were fenced out */
  fs_cell_router_destroy(router);
  return true;
}

static bool test_projected_kv_admission_and_contiguous_eviction(void) {
  fs_cell_router_config_t cfg = fs_cell_router_config_default();
  cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
  cfg.kv_soft_watermark       = 0.70f;
  cfg.kv_hard_watermark       = 0.90f;
  cfg.max_inflight_per_node   = 2u;
  fs_cell_router_t* router    = nullptr;
  CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

  /* Unterminated endpoint_url must not overread */
  fs_cell_node_desc_t n0, n1;
  std::memset(&n0, 0, sizeof(n0));
  n0.node_id            = 0u;
  n0.role               = FS_CELL_ROLE_HYBRID;
  n0.healthy            = 1;
  n0.epoch_id           = 1ULL;
  n0.kv_used_blocks     = 80u;
  n0.kv_capacity_blocks = 100u;
  std::memset(n0.endpoint_url, 'A', sizeof(n0.endpoint_url));
  CHECK(fs_cell_router_upsert_node(router, &n0) == FS_OK);
  fs_cell_node_desc_t got;
  CHECK(fs_cell_router_get_node(router, 0u, &got) == FS_OK);
  CHECK(got.endpoint_url[FS_CELL_ENDPOINT_MAX - 1u] == '\0');

  std::memset(&n1, 0, sizeof(n1));
  n1.node_id            = 1u;
  n1.role               = FS_CELL_ROLE_HYBRID;
  n1.healthy            = 1;
  n1.epoch_id           = 1ULL;
  n1.kv_used_blocks     = 20u;
  n1.kv_capacity_blocks = 100u;
  CHECK(fs_cell_router_upsert_node(router, &n1) == FS_OK);

  const uint64_t hashes[4] = {1001ULL, 1002ULL, 1003ULL, 1004ULL};
  CHECK(fs_cell_router_record_warm_blocks(router, 0u, 1ULL, hashes, 4u, 1000ULL) == FS_OK);

  /* Evict block 1 on node 0 -> contiguous match must drop from 4 to 1 (blocks 2,3 not credited) */
  CHECK(fs_cell_router_evict_node_blocks(router, 0u, 1ULL, &hashes[1], 1u) == FS_OK);
  CHECK(fs_cell_router_update_node_telemetry(router, 0u, 1ULL, 10u, 0u, 1) == FS_OK);

  fs_cell_request_t req;
  std::memset(&req, 0, sizeof(req));
  req.request_id   = 60u;
  req.phase        = FS_CELL_PHASE_AUTO;
  req.block_hashes = hashes;
  req.num_blocks   = 4u;
  req.now_ms       = 1100ULL;

  fs_cell_decision_t dec;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.selected_node_id == 0u);
  CHECK(dec.matched_blocks == 1u);

  /* Projected capacity admission: node 0 has 80/100, node 1 has 20/100; est_kv=30 -> must pick node 1 */
  CHECK(fs_cell_router_update_node_telemetry(router, 0u, 1ULL, 80u, 0u, 1) == FS_OK);
  req.estimated_kv_blocks = 30ULL;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
  CHECK(dec.selected_node_id == 1u);

  /* Both nodes cannot fit est_kv=90 -> fail closed with FS_ERR_NO_MEMORY */
  req.estimated_kv_blocks = 90ULL;
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_NO_MEMORY);

  /* Both nodes at max_inflight_per_node=2 -> fail closed with FS_ERR_BUSY */
  req.estimated_kv_blocks = 1ULL;
  CHECK(fs_cell_router_update_node_telemetry(router, 0u, 1ULL, 10u, 2u, 1) == FS_OK);
  CHECK(fs_cell_router_update_node_telemetry(router, 1u, 1ULL, 10u, 2u, 1) == FS_OK);
  CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_BUSY);

  fs_cell_router_destroy(router);
  return true;
}

static bool test_round2_hardening(void) {
  /* 1. Overflow-safe KV projection + extreme negative score selection */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
    cfg.kv_soft_watermark       = 0.50f;
    cfg.kv_hard_watermark       = 1.00f;
    cfg.kv_pressure_weight      = 1.0e20f;
    cfg.max_inflight_per_node   = 4u;

    fs_cell_router_t* router = nullptr;
    CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

    fs_cell_node_desc_t n0, n1;
    std::memset(&n0, 0, sizeof(n0));
    n0.node_id            = 0u;
    n0.role               = FS_CELL_ROLE_HYBRID;
    n0.healthy            = 1;
    n0.epoch_id           = 1ULL;
    n0.kv_used_blocks     = 99u;
    n0.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &n0) == FS_OK);

    std::memset(&n1, 0, sizeof(n1));
    n1.node_id            = 1u;
    n1.role               = FS_CELL_ROLE_HYBRID;
    n1.healthy            = 1;
    n1.epoch_id           = 1ULL;
    n1.kv_used_blocks     = 10u;
    n1.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &n1) == FS_OK);

    const uint64_t hashes[3] = {0x1111ULL, 0x2222ULL, 0x3333ULL};
    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id          = 101u;
    req.phase               = FS_CELL_PHASE_AUTO;
    req.block_hashes        = hashes;
    req.num_blocks          = 3u;
    req.now_ms              = 1000ULL;
    req.estimated_kv_blocks = UINT64_MAX / 2ULL;

    /* Overflow-safe projection must fail closed with FS_ERR_NO_MEMORY */
    fs_cell_decision_t dec;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_NO_MEMORY);

    /* Extreme negative score (< -1e18) on node 0 must still pick node 1 cleanly */
    req.estimated_kv_blocks = 1ULL;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);
    fs_cell_router_destroy(router);
  }

  /* 2. FS_CELL_POLICY_ROUND_ROBIN enforces kv_capacity_blocks & max_inflight_per_node */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_ROUND_ROBIN;
    cfg.max_inflight_per_node   = 2u;

    fs_cell_router_t* router = nullptr;
    CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

    fs_cell_node_desc_t n0, n1;
    std::memset(&n0, 0, sizeof(n0));
    n0.node_id            = 0u;
    n0.role               = FS_CELL_ROLE_HYBRID;
    n0.healthy            = 1;
    n0.epoch_id           = 1ULL;
    n0.kv_used_blocks     = 10u;
    n0.kv_capacity_blocks = 10u;
    CHECK(fs_cell_router_upsert_node(router, &n0) == FS_OK);

    std::memset(&n1, 0, sizeof(n1));
    n1.node_id            = 1u;
    n1.role               = FS_CELL_ROLE_HYBRID;
    n1.healthy            = 1;
    n1.epoch_id           = 1ULL;
    n1.kv_used_blocks     = 2u;
    n1.kv_capacity_blocks = 10u;
    CHECK(fs_cell_router_upsert_node(router, &n1) == FS_OK);

    const uint64_t hashes[2] = {0xAAAAULL, 0xBBBBULL};
    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id          = 102u;
    req.phase               = FS_CELL_PHASE_AUTO;
    req.block_hashes        = hashes;
    req.num_blocks          = 2u;
    req.now_ms              = 1000ULL;
    req.estimated_kv_blocks = 2ULL;

    fs_cell_decision_t dec;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);

    /* Both saturated by inflight -> FS_ERR_BUSY */
    CHECK(fs_cell_router_update_node_telemetry(router, 0u, 1ULL, 2u, 2u, 1) == FS_OK);
    CHECK(fs_cell_router_update_node_telemetry(router, 1u, 1ULL, 2u, 2u, 1) == FS_OK);
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_BUSY);
    fs_cell_router_destroy(router);
  }

  /* 3. Disaggregated decode with same preferred_node_id but stale preferred_epoch_id */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_DISAGGREGATED;
    cfg.max_inflight_per_node   = 4u;

    fs_cell_router_t* router = nullptr;
    CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

    fs_cell_node_desc_t n0, n1;
    std::memset(&n0, 0, sizeof(n0));
    n0.node_id            = 0u;
    n0.role               = FS_CELL_ROLE_PREFILL;
    n0.healthy            = 1;
    n0.epoch_id           = 1ULL;
    n0.kv_used_blocks     = 0u;
    n0.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &n0) == FS_OK);

    std::memset(&n1, 0, sizeof(n1));
    n1.node_id            = 1u;
    n1.role               = FS_CELL_ROLE_DECODE;
    n1.healthy            = 1;
    n1.epoch_id           = 2ULL;
    n1.kv_used_blocks     = 0u;
    n1.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &n1) == FS_OK);

    const uint64_t hashes[2] = {0xCCCCULL, 0xDDDDULL};
    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id          = 103u;
    req.phase               = FS_CELL_PHASE_DECODE;
    req.block_hashes        = hashes;
    req.num_blocks          = 2u;
    req.preferred_node_id   = 1u;
    req.preferred_epoch_id  = 1ULL; /* Stale epoch vs node 1's epoch 2 */
    req.now_ms              = 1000ULL;
    req.estimated_kv_blocks = 2ULL;

    fs_cell_decision_t dec;
    /* Stale source epoch must fail closed with FS_ERR_OWNERSHIP so caller retries prefill */
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_OWNERSHIP);

    /* Stale prefill node 0 (epoch advanced 1 -> 2) even when decode node 1 is at epoch 2 */
    CHECK(fs_cell_router_advance_node_epoch(router, 0u, 2ULL) == FS_OK);
    req.preferred_node_id  = 0u;
    req.preferred_epoch_id = 1ULL;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_OWNERSHIP);

    /* Current epoch on node 0 triggers cross-node KV transfer */
    req.preferred_epoch_id = 2ULL;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);
    CHECK(dec.prefill_epoch_id == 2ULL);
    CHECK(dec.kv_transfer_required == 1);

    /* Matching epoch on same node skips kv transfer */
    req.preferred_node_id  = 1u;
    req.preferred_epoch_id = 2ULL;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);
    CHECK(dec.kv_transfer_required == 0);

    fs_cell_router_destroy(router);
  }
  return true;
}

static bool test_round3_hardening(void) {
  /* 1. Generation KV blocks are NOT discounted by prompt hit ratio */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
    cfg.block_tokens            = 16u;

    fs_cell_router_t* router = nullptr;
    CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

    fs_cell_node_desc_t n0, n1;
    std::memset(&n0, 0, sizeof(n0));
    n0.node_id            = 0u;
    n0.role               = FS_CELL_ROLE_HYBRID;
    n0.healthy            = 1;
    n0.epoch_id           = 1ULL;
    n0.kv_used_blocks     = 99u;
    n0.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &n0) == FS_OK);

    std::memset(&n1, 0, sizeof(n1));
    n1.node_id            = 1u;
    n1.role               = FS_CELL_ROLE_HYBRID;
    n1.healthy            = 1;
    n1.epoch_id           = 1ULL;
    n1.kv_used_blocks     = 99u;
    n1.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &n1) == FS_OK);

    const uint64_t hashes[2] = {0x9001ULL, 0x9002ULL};
    CHECK(fs_cell_router_record_warm_blocks(router, 0u, 1ULL, hashes, 2u, 1000ULL) == FS_OK);

    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id          = 201u;
    req.phase               = FS_CELL_PHASE_AUTO;
    req.block_hashes        = hashes;
    req.num_blocks          = 2u;
    req.prompt_tokens       = 32u;
    req.gen_tokens          = 32u; /* 2 generation blocks */
    req.estimated_kv_blocks = 4ULL; /* 2 prompt + 2 gen */
    req.now_ms              = 1100ULL;

    /* Even with 100% prompt hit on node 0, 99 + 2 gen blocks = 101 > 100 -> FS_ERR_NO_MEMORY */
    fs_cell_decision_t dec;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_NO_MEMORY);

    /* Free space on node 1 -> admits node 1 */
    CHECK(fs_cell_router_update_node_telemetry(router, 1u, 1ULL, 10u, 0u, 1) == FS_OK);
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u);
    fs_cell_router_destroy(router);
  }

  /* 2. Session prefix history must not update when hard admission fails (retry keeps mutation signal) */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
    cfg.max_inflight_per_node   = 1u;

    fs_cell_router_t* router = nullptr;
    CHECK(fs_cell_router_create(&cfg, &router) == FS_OK);

    fs_cell_node_desc_t n0;
    std::memset(&n0, 0, sizeof(n0));
    n0.node_id            = 0u;
    n0.role               = FS_CELL_ROLE_HYBRID;
    n0.healthy            = 1;
    n0.epoch_id           = 1ULL;
    n0.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(router, &n0) == FS_OK);

    const uint64_t h1[3] = {11ULL, 22ULL, 33ULL};
    const uint64_t h2[3] = {11ULL, 99ULL, 33ULL}; /* Mutated at block 1 */

    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id          = 202u;
    req.session_id          = 77ULL;
    req.phase               = FS_CELL_PHASE_AUTO;
    req.block_hashes        = h1;
    req.num_blocks          = 3u;
    req.now_ms              = 1000ULL;

    fs_cell_decision_t dec;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);

    /* Node busy: mutated attempt rejected */
    CHECK(fs_cell_router_update_node_telemetry(router, 0u, 1ULL, 0u, 1u, 1) == FS_OK);
    req.block_hashes = h2;
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_ERR_BUSY);

    /* Clear busy and retry same mutated attempt -> must still attribute client_prefix_mutation */
    CHECK(fs_cell_router_update_node_telemetry(router, 0u, 1ULL, 0u, 0u, 1) == FS_OK);
    CHECK(fs_cell_router_select(router, &req, &dec) == FS_OK);
    CHECK(dec.miss_class == FS_CELL_MISS_CLIENT_PREFIX_MUTATION);
    CHECK(dec.divergence_block_idx == 1u);

    fs_cell_router_destroy(router);
  }
  return true;
}

static bool test_scheduler_invariant_regressions(void) {
  /* 1. Negative / non-finite penalty weights fail closed and clear *out_router. */
  {
    const float bad_vals[3] = {-0.01f, NAN, INFINITY};
    for (float bv : bad_vals) {
      fs_cell_router_t* r = reinterpret_cast<fs_cell_router_t*>(0x1);
      fs_cell_router_config_t bad = fs_cell_router_config_default();
      bad.kv_pressure_weight      = bv;
      CHECK(fs_cell_router_create(&bad, &r) == FS_ERR_INVALID_ARG);
      CHECK(r == nullptr);

      r                      = reinterpret_cast<fs_cell_router_t*>(0x1);
      bad                    = fs_cell_router_config_default();
      bad.queue_depth_weight = bv;
      CHECK(fs_cell_router_create(&bad, &r) == FS_ERR_INVALID_ARG);
      CHECK(r == nullptr);
    }
  }

  /* 2. Tied-affinity cool replica reports PREFIX_HIT (not false KV_SPILLOVER). */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.policy                  = FS_CELL_POLICY_PREFIX_AFFINITY;
    cfg.kv_soft_watermark       = 0.75f;
    cfg.kv_hard_watermark       = 0.90f;
    cfg.queue_depth_weight      = 0.05f;

    fs_cell_router_t* r = nullptr;
    CHECK(fs_cell_router_create(&cfg, &r) == FS_OK);

    fs_cell_node_desc_t n0, n1;
    std::memset(&n0, 0, sizeof(n0));
    n0.node_id            = 0u;
    n0.role               = FS_CELL_ROLE_HYBRID;
    n0.healthy            = 1;
    n0.epoch_id           = 1ULL;
    n0.kv_used_blocks     = 10u;
    n0.kv_capacity_blocks = 100u;
    n0.inflight_requests  = 10u;
    CHECK(fs_cell_router_upsert_node(r, &n0) == FS_OK);

    n1                   = n0;
    n1.node_id           = 1u;
    n1.kv_used_blocks    = 12u;
    n1.inflight_requests = 0u;
    CHECK(fs_cell_router_upsert_node(r, &n1) == FS_OK);

    const uint64_t hashes[4] = {0xA1ULL, 0xA2ULL, 0xA3ULL, 0xA4ULL};
    CHECK(fs_cell_router_record_warm_blocks(r, 0u, 1ULL, hashes, 4u, 1000ULL) == FS_OK);
    CHECK(fs_cell_router_record_warm_blocks(r, 1u, 1ULL, hashes, 4u, 1000ULL) == FS_OK);

    fs_cell_request_t req;
    std::memset(&req, 0, sizeof(req));
    req.request_id   = 301u;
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
    CHECK(st.full_prefix_hits == 1ULL && st.spillovers == 0ULL);

    /* True spillover still fires when chosen cool replica loses prefix match. */
    CHECK(fs_cell_router_clear_node_prefixes(r, 1u) == FS_OK);
    CHECK(fs_cell_router_update_node_telemetry(r, 0u, 1ULL, 92u, 0u, 1) == FS_OK);
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
    CHECK(dec.selected_node_id == 1u && dec.spilled_over == 1);
    CHECK(dec.reason == FS_CELL_REASON_KV_SPILLOVER);
    fs_cell_router_destroy(r);
  }

  /* 3. divergence_token_offset saturates at UINT32_MAX on mismatch and truncation. */
  {
    fs_cell_router_config_t cfg = fs_cell_router_config_default();
    cfg.block_tokens            = (1u << 30);

    fs_cell_router_t* r = nullptr;
    CHECK(fs_cell_router_create(&cfg, &r) == FS_OK);
    fs_cell_node_desc_t n0;
    std::memset(&n0, 0, sizeof(n0));
    n0.node_id            = 0u;
    n0.role               = FS_CELL_ROLE_HYBRID;
    n0.healthy            = 1;
    n0.epoch_id           = 1ULL;
    n0.kv_capacity_blocks = 100u;
    CHECK(fs_cell_router_upsert_node(r, &n0) == FS_OK);

    const uint64_t h1[5] = {1ULL, 2ULL, 3ULL, 4ULL, 5ULL};
    const uint64_t h2[5] = {1ULL, 2ULL, 3ULL, 4ULL, 99ULL};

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
    CHECK(dec.divergence_block_idx == 4u && dec.divergence_token_offset == UINT32_MAX);

    req.num_blocks = 4u; /* Truncation at block 4 also saturates cleanly */
    req.now_ms     = 1200ULL;
    CHECK(fs_cell_router_select(r, &req, &dec) == FS_OK);
    CHECK(dec.miss_class == FS_CELL_MISS_CLIENT_PREFIX_MUTATION);
    CHECK(dec.divergence_block_idx == 4u && dec.divergence_token_offset == UINT32_MAX);
    fs_cell_router_destroy(r);
  }
  return true;
}

int main(void) {
  if (!test_deterministic_prefix_hashing()) return 1;
  if (!test_round_robin_and_offline_skip()) return 1;
  if (!test_prefix_affinity_ttl_and_kv_spillover()) return 1;
  if (!test_disaggregated_role_pinning_and_fallback()) return 1;
  if (!test_concurrent_routing()) return 1;
  if (!test_five_miss_classes_and_prefix_break_attribution()) return 1;
  if (!test_fenced_epoch_spot_failover()) return 1;
  if (!test_projected_kv_admission_and_contiguous_eviction()) return 1;
  if (!test_round2_hardening()) return 1;
  if (!test_round3_hardening()) return 1;
  if (!test_scheduler_invariant_regressions()) return 1;
  std::printf("test_cell_router: ALL 11 TESTS PASSED\n");
  return 0;
}
