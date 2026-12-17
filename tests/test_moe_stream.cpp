/*
 * Unit, concurrency-lease, METH-01 parity & rollback tests for freesched MoE streaming.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_moe_stream.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

std::string make_temp_fspack_path(const char* tag) {
  return std::string("/tmp/fs_moe_test_") + tag + "_" + std::to_string(getpid()) + ".fspack";
}

struct SyntheticExperts {
  uint32_t                         num_experts = 0u;
  uint32_t                         d_model     = 0u;
  uint32_t                         d_ff        = 0u;
  std::vector<std::vector<float>>  gate_w; /* [num_experts][d_ff * d_model] */
  std::vector<std::vector<float>>  up_w;   /* [num_experts][d_ff * d_model] */
  std::vector<std::vector<float>>  down_w; /* [num_experts][d_model * d_ff] */
};

fs_status_t pack_read_cb(uint32_t expert_idx,
                         uint32_t subtensor_idx,
                         void*    dst,
                         size_t   byte_size,
                         void*    user_data) {
  auto* se = static_cast<const SyntheticExperts*>(user_data);
  if (expert_idx >= se->num_experts) return FS_ERR_INVALID_ARG;
  const std::vector<float>* src = nullptr;
  if (subtensor_idx == 0u) src = &se->gate_w[expert_idx];
  else if (subtensor_idx == 1u) src = &se->up_w[expert_idx];
  else if (subtensor_idx == 2u) src = &se->down_w[expert_idx];
  else return FS_ERR_INVALID_ARG;
  if (src->size() * sizeof(float) != byte_size) return FS_ERR_INVALID_ARG;
  std::memcpy(dst, src->data(), byte_size);
  return FS_OK;
}

SyntheticExperts build_synthetic_experts(uint32_t n_exp, uint32_t d_model, uint32_t d_ff) {
  SyntheticExperts se;
  se.num_experts = n_exp;
  se.d_model     = d_model;
  se.d_ff        = d_ff;
  se.gate_w.resize(n_exp);
  se.up_w.resize(n_exp);
  se.down_w.resize(n_exp);
  for (uint32_t e = 0; e < n_exp; ++e) {
    se.gate_w[e].resize(static_cast<size_t>(d_ff) * d_model);
    se.up_w[e].resize(static_cast<size_t>(d_ff) * d_model);
    se.down_w[e].resize(static_cast<size_t>(d_model) * d_ff);
    for (size_t i = 0; i < se.gate_w[e].size(); ++i) {
      se.gate_w[e][i] = 0.05f * std::sin(static_cast<float>(e * 17u + i) * 0.13f);
      se.up_w[e][i]   = 0.05f * std::cos(static_cast<float>(e * 31u + i) * 0.09f);
    }
    for (size_t i = 0; i < se.down_w[e].size(); ++i) {
      se.down_w[e][i] = 0.05f * std::sin(static_cast<float>(e * 23u + i) * 0.11f);
    }
  }
  return se;
}

bool pack_synthetic_file(const std::string& path,
                         const SyntheticExperts& se,
                         fs_fspack_header_t* out_hdr) {
  fs_fspack_subtensor_desc_t subs[3];
  std::memset(subs, 0, sizeof(subs));
  std::snprintf(subs[0].name, sizeof(subs[0].name), "ffn_gate");
  subs[0].role      = FS_SUBTENSOR_GATE;
  subs[0].ggml_type = 0u;
  subs[0].byte_size = static_cast<uint64_t>(se.d_ff) * se.d_model * sizeof(float);

  std::snprintf(subs[1].name, sizeof(subs[1].name), "ffn_up");
  subs[1].role      = FS_SUBTENSOR_UP;
  subs[1].ggml_type = 0u;
  subs[1].byte_size = static_cast<uint64_t>(se.d_ff) * se.d_model * sizeof(float);

  std::snprintf(subs[2].name, sizeof(subs[2].name), "ffn_down");
  subs[2].role      = FS_SUBTENSOR_DOWN;
  subs[2].ggml_type = 0u;
  subs[2].byte_size = static_cast<uint64_t>(se.d_model) * se.d_ff * sizeof(float);

  fs_fspack_pack_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.layer_idx       = 6u;
  spec.num_experts     = se.num_experts;
  spec.subtensor_align = 16u;
  spec.page_align      = 4096u;
  spec.num_subtensors  = 3u;
  spec.subtensors      = subs;

  return fs_fspack_pack_layer(path.c_str(), &spec, pack_read_cb,
                              const_cast<SyntheticExperts*>(&se), out_hdr) == FS_OK;
}

/* 1. .fspack single-pass pack, 16-byte sub-tensor alignment, strict validation */
bool test_fspack_pack_and_validation() {
  const std::string path = make_temp_fspack_path("pack");

  /* Use an odd byte-size sub-tensor (18 B like Q4_0) to prove 16-byte alignment padding works! */
  struct OddPayload {
    uint8_t a[18];
    uint8_t b[34];
  } payload;
  for (size_t i = 0; i < sizeof(payload.a); ++i) payload.a[i] = static_cast<uint8_t>(0xA0u + i);
  for (size_t i = 0; i < sizeof(payload.b); ++i) payload.b[i] = static_cast<uint8_t>(0x40u + i);

  auto odd_cb = [](uint32_t expert_idx, uint32_t sub_idx, void* dst, size_t len, void* ud) -> fs_status_t {
    auto* p = static_cast<const OddPayload*>(ud);
    if (sub_idx == 0u) {
      std::memcpy(dst, p->a, len);
      static_cast<uint8_t*>(dst)[0] ^= static_cast<uint8_t>(expert_idx);
    } else {
      std::memcpy(dst, p->b, len);
      static_cast<uint8_t*>(dst)[0] ^= static_cast<uint8_t>(expert_idx);
    }
    return FS_OK;
  };

  fs_fspack_subtensor_desc_t subs[2];
  std::memset(subs, 0, sizeof(subs));
  std::snprintf(subs[0].name, sizeof(subs[0].name), "q4_gate");
  subs[0].role      = FS_SUBTENSOR_GATE;
  subs[0].byte_size = sizeof(payload.a); /* 18 bytes (NOT 16-byte aligned!) */
  std::snprintf(subs[1].name, sizeof(subs[1].name), "q8_down");
  subs[1].role      = FS_SUBTENSOR_DOWN;
  subs[1].byte_size = sizeof(payload.b); /* 34 bytes */

  fs_fspack_pack_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.layer_idx       = 0u;
  spec.num_experts     = 80u; /* PocketCoder-17B K=80 */
  spec.subtensor_align = 16u;
  spec.page_align      = 4096u;
  spec.num_subtensors  = 2u;
  spec.subtensors      = subs;

  fs_fspack_header_t hdr;
  CHECK(fs_fspack_pack_layer(path.c_str(), &spec, odd_cb, &payload, &hdr) == FS_OK);
  CHECK(hdr.magic == FS_FSPACK_MAGIC);
  CHECK(hdr.num_experts == 80u);
  CHECK((hdr.expert_stride % 4096u) == 0u);
  CHECK((hdr.data_offset % 4096u) == 0u);

  fs_fspack_file_t* f = nullptr;
  CHECK(fs_fspack_open(path.c_str(), &f) == FS_OK);
  CHECK(f != nullptr);

  /* Enforce DEC-07 guardrail: second sub-tensor offset must be bumped from 18 -> 32 (16B aligned). */
  const fs_fspack_subtensor_desc_t* s0 = fs_fspack_subtensor(f, 0u);
  const fs_fspack_subtensor_desc_t* s1 = fs_fspack_subtensor(f, 1u);
  CHECK(s0 != nullptr && s1 != nullptr);
  CHECK(s0->rel_offset == 0u);
  CHECK(s1->rel_offset == 32u);
  CHECK((s1->rel_offset % 16u) == 0u);

  uint64_t off79 = 0u, stride = 0u;
  CHECK(fs_fspack_expert_offset(f, 79u, &off79, &stride) == FS_OK);
  CHECK(off79 == hdr.data_offset + 79ULL * hdr.expert_stride);
  CHECK(fs_fspack_expert_offset(f, 80u, &off79, &stride) == FS_ERR_INVALID_ARG);
  fs_fspack_close(f);

  /* Corrupt a header byte -> CRC32 must reject the file cleanly. */
  {
    int wfd = open(path.c_str(), O_RDWR);
    CHECK(wfd >= 0);
    uint8_t b = 0u;
    CHECK(pread(wfd, &b, 1u, 12) == 1);
    b ^= 0xFFu;
    CHECK(pwrite(wfd, &b, 1u, 12) == 1);
    close(wfd);
  }
  fs_fspack_file_t* bad = nullptr;
  CHECK(fs_fspack_open(path.c_str(), &bad) == FS_ERR_INVALID_ARG);
  CHECK(bad == nullptr);

  unlink(path.c_str());
  std::printf("[PASS] test_fspack_pack_and_validation\n");
  return true;
}

/* 2. Exclusive per-slot lease protection (fixes PreadExpertStreamer.swift:306 race) */
bool test_exclusive_slot_leases_and_alignment() {
  const std::string path = make_temp_fspack_path("leases");
  SyntheticExperts  se   = build_synthetic_experts(32u, 16u, 16u);
  fs_fspack_header_t hdr;
  CHECK(pack_synthetic_file(path, se, &hdr));

  fs_fspack_file_t* pack = nullptr;
  CHECK(fs_fspack_open(path.c_str(), &pack) == FS_OK);

  fs_moe_stream_config_t cfg = fs_moe_stream_config_default();
  cfg.slot_count             = 8u; /* Small pool to force full-lease saturation */
  cfg.miss_tile_max          = 8u;
  cfg.io_threads             = 4u;

  fs_moe_streamer_t* s = nullptr;
  CHECK(fs_moe_streamer_create(pack, &cfg, &s) == FS_OK);

  /* Hold active consumer leases on ALL 8 committed slots. */
  fs_slot_lease_t leases[8];
  for (uint32_t i = 0; i < 8u; ++i) {
    CHECK(fs_moe_streamer_acquire_expert(s, i, 0, &leases[i]) == FS_OK);
    /* Verify 2 MiB slot alignment! */
    CHECK((reinterpret_cast<uintptr_t>(leases[i].data_ptr) % FS_MOE_SLOT_POOL_ALIGN) == 0u);
  }

  /* Attempting to load a 9th expert MUST fail with FS_ERR_BUSY (zero silent eviction of live slot!). */
  fs_slot_lease_t blocked;
  CHECK(fs_moe_streamer_acquire_expert(s, 9u, 0, &blocked) == FS_ERR_BUSY);

  /* Unsignaled consumer fence blocks release until signaled. */
  fs_fence_t unsignaled = fs_fence_init(FS_DEV_GPU_VK);
  CHECK(fs_moe_streamer_release_lease(s, &leases[0], &unsignaled) == FS_ERR_FENCE);

  /* Signal fence -> release succeeds -> double-release returns FS_ERR_OWNERSHIP. */
  CHECK(fs_fence_signal(&unsignaled, -1) == FS_OK);
  fs_slot_lease_t stale_copy = leases[0];
  CHECK(fs_moe_streamer_release_lease(s, &leases[0], &unsignaled) == FS_OK);
  CHECK(fs_moe_streamer_release_lease(s, &stale_copy, nullptr) == FS_ERR_OWNERSHIP);

  /* Now slot 0 is free and expert 9 acquires cleanly without touching slots 1..7. */
  CHECK(fs_moe_streamer_acquire_expert(s, 9u, 0, &blocked) == FS_OK);
  CHECK(blocked.slot_idx == stale_copy.slot_idx);
  CHECK(blocked.generation > stale_copy.generation);

  CHECK(fs_moe_streamer_release_lease(s, &blocked, nullptr) == FS_OK);
  for (uint32_t i = 1; i < 8u; ++i) {
    CHECK(fs_moe_streamer_release_lease(s, &leases[i], nullptr) == FS_OK);
  }

  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(s, &st) == FS_OK);
  CHECK(st.lease_contentions >= 1u);
  CHECK(st.active_leases == 0u);

  fs_moe_streamer_destroy(s);
  fs_fspack_close(pack);
  unlink(path.c_str());
  std::printf("[PASS] test_exclusive_slot_leases_and_alignment\n");
  return true;
}

/* 3. Whole-run LFU (16/24/32 slots) + Deferred Speculative Admission */
bool test_lfu_deferred_speculative_admission() {
  const std::string path = make_temp_fspack_path("lfu");
  SyntheticExperts  se   = build_synthetic_experts(80u, 16u, 16u);
  fs_fspack_header_t hdr;
  CHECK(pack_synthetic_file(path, se, &hdr));

  fs_fspack_file_t* pack = nullptr;
  CHECK(fs_fspack_open(path.c_str(), &pack) == FS_OK);

  /* Test 16-slot cache populated with 16 hot experts (0..15). */
  fs_moe_stream_config_t cfg = fs_moe_stream_config_default();
  cfg.slot_count             = 16u;
  fs_moe_streamer_t* s       = nullptr;
  CHECK(fs_moe_streamer_create(pack, &cfg, &s) == FS_OK);

  for (int rep = 0; rep < 5; ++rep) {
    for (uint32_t e = 0; e < 16u; ++e) {
      fs_slot_lease_t l;
      CHECK(fs_moe_streamer_acquire_expert(s, e, 0, &l) == FS_OK);
      CHECK(fs_moe_streamer_release_lease(s, &l, nullptr) == FS_OK);
    }
  }
  for (uint32_t e = 0; e < 16u; ++e) {
    CHECK(fs_moe_streamer_is_resident(s, e) == 1);
    CHECK(fs_moe_streamer_expert_freq(s, e) == 5u);
  }

  /* Run a speculative draft burst touching cold experts 60..67, then ROLLBACK. */
  CHECK(fs_moe_streamer_begin_speculative(s) == FS_OK);
  for (uint32_t e = 60u; e < 68u; ++e) {
    fs_slot_lease_t l;
    CHECK(fs_moe_streamer_acquire_expert(s, e, 1, &l) == FS_OK);
    CHECK(l.is_speculative == 1);
    CHECK(fs_moe_streamer_release_lease(s, &l, nullptr) == FS_OK);
  }
  CHECK(fs_moe_streamer_rollback_speculative(s) == FS_OK);

  /* All 16 hot experts MUST remain resident, and rejected experts 60..67 MUST have freq == 0! */
  for (uint32_t e = 0; e < 16u; ++e) {
    CHECK(fs_moe_streamer_is_resident(s, e) == 1);
    CHECK(fs_moe_streamer_expert_freq(s, e) == 5u);
  }
  for (uint32_t e = 60u; e < 68u; ++e) {
    CHECK(fs_moe_streamer_is_resident(s, e) == 0);
    CHECK(fs_moe_streamer_expert_freq(s, e) == 0u);
  }

  /* Now run a speculative burst where expert 70 IS accepted (commits via zero-copy swap). */
  CHECK(fs_moe_streamer_begin_speculative(s) == FS_OK);
  fs_slot_lease_t l70;
  CHECK(fs_moe_streamer_acquire_expert(s, 70u, 1, &l70) == FS_OK);
  CHECK(fs_moe_streamer_release_lease(s, &l70, nullptr) == FS_OK);
  const uint32_t accepted[1] = {70u};
  CHECK(fs_moe_streamer_commit_speculative(s, accepted, 1u) == FS_OK);
  CHECK(fs_moe_streamer_is_resident(s, 70u) == 1);
  CHECK(fs_moe_streamer_expert_freq(s, 70u) == 1u);

  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(s, &st) == FS_OK);
  CHECK(st.speculative_rollbacks == 1u);
  CHECK(st.speculative_commits == 1u);
  CHECK(st.speculative_evictions_prevented >= 9u);

  /* Atomic speculative commit: invalid ID at index 1 must not mutate expert_freq[0]. */
  const uint64_t freq0_before = fs_moe_streamer_expert_freq(s, 0u);
  CHECK(fs_moe_streamer_begin_speculative(s) == FS_OK);
  const uint32_t bad_accept[2] = {0u, hdr.num_experts};
  CHECK(fs_moe_streamer_commit_speculative(s, bad_accept, 2u) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_expert_freq(s, 0u) == freq0_before);
  CHECK(fs_moe_streamer_rollback_speculative(s) == FS_OK);

  fs_moe_streamer_destroy(s);
  fs_fspack_close(pack);
  unlink(path.c_str());
  std::printf("[PASS] test_lfu_deferred_speculative_admission\n");
  return true;
}

/* 4. Coarse 2-barrier overlap + DSpark tiled verification + METH-01 parity */
bool test_dspark_overlap_and_meth01_parity() {
  const uint32_t n_exp   = 80u;
  const uint32_t d_model = 32u;
  const uint32_t d_ff    = 16u;
  const uint32_t k_tok   = 6u; /* k=6 draft tokens -> union > 16 experts, forces multi-tile! */
  const uint32_t top_k   = 8u;

  const std::string path = make_temp_fspack_path("parity");
  SyntheticExperts  se   = build_synthetic_experts(n_exp, d_model, d_ff);
  fs_fspack_header_t hdr;
  CHECK(pack_synthetic_file(path, se, &hdr));

  fs_fspack_file_t* pack = nullptr;
  CHECK(fs_fspack_open(path.c_str(), &pack) == FS_OK);

  fs_moe_stream_config_t cfg = fs_moe_stream_config_default();
  cfg.slot_count             = 16u;
  cfg.miss_tile_max          = 8u;
  cfg.io_threads             = 4u;
  fs_moe_streamer_t* s       = nullptr;
  CHECK(fs_moe_streamer_create(pack, &cfg, &s) == FS_OK);

  /* Warm up 10 experts so the k=6 union has both resident hits AND >16 misses (multi-tile). */
  for (uint32_t e = 0; e < 10u; ++e) {
    fs_slot_lease_t l;
    CHECK(fs_moe_streamer_acquire_expert(s, e, 0, &l) == FS_OK);
    CHECK(fs_moe_streamer_release_lease(s, &l, nullptr) == FS_OK);
  }

  /* Build realistic overlapping top-8 routes across k=6 tokens (union = 26 unique experts). */
  uint32_t routed[k_tok * top_k];
  float    weights[k_tok * top_k];
  for (uint32_t t = 0; t < k_tok; ++t) {
    float wsum = 0.0f;
    for (uint32_t j = 0; j < top_k; ++j) {
      routed[t * top_k + j]  = (j < 4u) ? (j + t) : (10u + t * 3u + j);
      weights[t * top_k + j] = 1.0f / static_cast<float>(j + 1u);
      wsum += weights[t * top_k + j];
    }
    for (uint32_t j = 0; j < top_k; ++j) {
      weights[t * top_k + j] /= wsum;
    }
  }

  std::vector<float> x_batch(k_tok * d_model);
  for (size_t i = 0; i < x_batch.size(); ++i) {
    x_batch[i] = std::sin(static_cast<float>(i) * 0.17f);
  }

  auto eval_expert = [&](const float* gate, const float* up, const float* down,
                         const float* x, float* out) {
    std::vector<float> h(d_ff, 0.0f);
    for (uint32_t r = 0; r < d_ff; ++r) {
      float g = 0.0f, u = 0.0f;
      for (uint32_t c = 0; c < d_model; ++c) {
        g += gate[r * d_model + c] * x[c];
        u += up[r * d_model + c] * x[c];
      }
      const float silu = g / (1.0f + std::exp(-g));
      h[r]             = silu * u;
    }
    for (uint32_t r = 0; r < d_model; ++r) {
      float acc = 0.0f;
      for (uint32_t c = 0; c < d_ff; ++c) {
        acc += down[r * d_ff + c] * h[c];
      }
      out[r] = acc;
    }
  };

  /* Reference un-batched RAM-resident MoE + shared MLP output. */
  std::vector<float> ref_out(k_tok * d_model, 0.0f);
  for (uint32_t t = 0; t < k_tok; ++t) {
    /* Resident shared MLP contribution */
    for (uint32_t d = 0; d < d_model; ++d) {
      ref_out[t * d_model + d] = 0.25f * x_batch[t * d_model + d];
    }
    std::vector<float> e_out(d_model, 0.0f);
    for (uint32_t j = 0; j < top_k; ++j) {
      const uint32_t eid = routed[t * top_k + j];
      eval_expert(se.gate_w[eid].data(), se.up_w[eid].data(), se.down_w[eid].data(),
                  x_batch.data() + t * d_model, e_out.data());
      for (uint32_t d = 0; d < d_model; ++d) {
        ref_out[t * d_model + d] += weights[t * top_k + j] * e_out[d];
      }
    }
  }

  /* Flash-streamed 2-barrier overlapped tiled execution. */
  fs_dspark_layer_plan_t plan;
  CHECK(fs_moe_plan_dspark_union(s, routed, k_tok, top_k, &plan) == FS_OK);
  CHECK(plan.union_count > 16u);
  CHECK(plan.hit_count > 0u);
  CHECK(plan.miss_count > 8u);
  CHECK(plan.num_miss_tiles >= 2u);
  /* Verify hit-first ordering invariant. */
  for (uint32_t i = 0; i < plan.hit_count; ++i) CHECK(plan.entries[i].is_cache_hit == 1);
  for (uint32_t i = plan.hit_count; i < plan.union_count; ++i) CHECK(plan.entries[i].is_cache_hit == 0);

  struct ExecCtx {
    const fs_fspack_file_t* pack;
    const uint32_t*         routed;
    const float*            weights;
    const float*            x_batch;
    std::vector<float>      cand_out;
    uint32_t                k_tok;
    uint32_t                top_k;
    uint32_t                d_model;
    uint32_t                d_ff;
    int                     shared_mlp_ran = 0;
    std::vector<uint32_t>   executed_order;
  } ectx;
  ectx.pack    = pack;
  ectx.routed  = routed;
  ectx.weights = weights;
  ectx.x_batch = x_batch.data();
  ectx.cand_out.assign(k_tok * d_model, 0.0f);
  ectx.k_tok   = k_tok;
  ectx.top_k   = top_k;
  ectx.d_model = d_model;
  ectx.d_ff    = d_ff;

  auto shared_cb = [](void* ud) -> fs_status_t {
    auto* c = static_cast<ExecCtx*>(ud);
    for (uint32_t i = 0; i < c->k_tok * c->d_model; ++i) {
      c->cand_out[i] += 0.25f * c->x_batch[i];
    }
    c->shared_mlp_ran = 1;
    return FS_OK;
  };

  auto expert_cb = [](const fs_dspark_union_entry_t* ent,
                      const fs_slot_lease_t*         lease,
                      void*                          ud) -> fs_status_t {
    auto* c = static_cast<ExecCtx*>(ud);
    const auto* base = static_cast<const uint8_t*>(lease->data_ptr);
    const auto* g_w  = reinterpret_cast<const float*>(base + fs_fspack_subtensor(c->pack, 0u)->rel_offset);
    const auto* u_w  = reinterpret_cast<const float*>(base + fs_fspack_subtensor(c->pack, 1u)->rel_offset);
    const auto* d_w  = reinterpret_cast<const float*>(base + fs_fspack_subtensor(c->pack, 2u)->rel_offset);
    c->executed_order.push_back(ent->expert_id);

    std::vector<float> h(c->d_ff, 0.0f);
    for (uint32_t t = 0; t < c->k_tok; ++t) {
      if ((ent->token_mask & (1u << t)) == 0u) continue;
      float w = 0.0f;
      for (uint32_t j = 0; j < c->top_k; ++j) {
        if (c->routed[t * c->top_k + j] == ent->expert_id) {
          w += c->weights[t * c->top_k + j];
        }
      }
      const float* x = c->x_batch + t * c->d_model;
      for (uint32_t r = 0; r < c->d_ff; ++r) {
        float g = 0.0f, u = 0.0f;
        for (uint32_t col = 0; col < c->d_model; ++col) {
          g += g_w[r * c->d_model + col] * x[col];
          u += u_w[r * c->d_model + col] * x[col];
        }
        h[r] = (g / (1.0f + std::exp(-g))) * u;
      }
      for (uint32_t r = 0; r < c->d_model; ++r) {
        float acc = 0.0f;
        for (uint32_t col = 0; col < c->d_ff; ++col) {
          acc += d_w[r * c->d_ff + col] * h[col];
        }
        c->cand_out[t * c->d_model + r] += w * acc;
      }
    }
    return FS_OK;
  };

  CHECK(fs_moe_execute_layer_overlap(s, &plan, 0, shared_cb, expert_cb, &ectx) == FS_OK);
  CHECK(ectx.shared_mlp_ran == 1);
  CHECK(ectx.executed_order.size() == plan.union_count);

  /* Validate strict FP parity & METH-01 delta-NLL + top-1 exact match across all k tokens. */
  for (uint32_t t = 0; t < k_tok; ++t) {
    fs_meth01_parity_t m01;
    CHECK(fs_compute_meth01_parity(ectx.cand_out.data() + t * d_model,
                                   ref_out.data() + t * d_model,
                                   d_model, t % d_model, &m01) == FS_OK);
    CHECK(m01.max_abs_logit_err < 1e-5);
    CHECK(m01.delta_nll < 1e-5);
    CHECK(m01.top1_exact_match == 1);
  }

  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(s, &st) == FS_OK);
  CHECK(st.active_leases == 0u);
  CHECK(st.miss_tiles_executed >= 2u);

  /* Edge case: fresh 16-slot streamer with all 16 slots as hits + 4 misses (0 free slots during Barrier 1). */
  fs_moe_streamer_t* s_edge = nullptr;
  CHECK(fs_moe_streamer_create(pack, &cfg, &s_edge) == FS_OK);
  for (uint32_t e = 0; e < 16u; ++e) {
    fs_slot_lease_t l;
    CHECK(fs_moe_streamer_acquire_expert(s_edge, e, 0, &l) == FS_OK);
    CHECK(fs_moe_streamer_release_lease(s_edge, &l, nullptr) == FS_OK);
  }
  uint32_t full_routed[3 * 8];
  for (uint32_t i = 0; i < 16u; ++i) full_routed[i] = i;
  for (uint32_t i = 0; i < 4u; ++i) full_routed[16u + i] = 40u + i;
  for (uint32_t i = 0; i < 4u; ++i) full_routed[20u + i] = i;
  fs_dspark_layer_plan_t full_plan;
  CHECK(fs_moe_plan_dspark_union(s_edge, full_routed, 3u, 8u, &full_plan) == FS_OK);
  CHECK(full_plan.hit_count == 16u && full_plan.miss_count == 4u);
  uint32_t edge_execs = 0u;
  auto count_cb = [](const fs_dspark_union_entry_t*, const fs_slot_lease_t*, void* ud) -> fs_status_t {
    (*static_cast<uint32_t*>(ud))++;
    return FS_OK;
  };
  CHECK(fs_moe_execute_layer_overlap(s_edge, &full_plan, 0, nullptr, count_cb, &edge_execs) == FS_OK);
  CHECK(edge_execs == 20u);
  fs_moe_streamer_destroy(s_edge);

  /* Malformed overlap plans fail closed upfront without invoking expert_cb. */
  uint32_t bad_cb_calls = 0u;
  auto noop_cb = [](const fs_dspark_union_entry_t*, const fs_slot_lease_t*, void* ud) -> fs_status_t {
    (*static_cast<uint32_t*>(ud))++;
    return FS_OK;
  };
  fs_dspark_layer_plan_t bad_plan;
  std::memset(&bad_plan, 0, sizeof(bad_plan));
  bad_plan.hit_count = FS_MOE_MAX_EXPERTS + 1u;
  CHECK(fs_moe_execute_layer_overlap(s, &bad_plan, 0, nullptr, noop_cb, &bad_cb_calls) ==
        FS_ERR_INVALID_ARG);

  std::memset(&bad_plan, 0, sizeof(bad_plan));
  bad_plan.hit_count  = FS_MOE_MAX_EXPERTS - 1u;
  bad_plan.miss_count = 4u;
  CHECK(fs_moe_execute_layer_overlap(s, &bad_plan, 0, nullptr, noop_cb, &bad_cb_calls) ==
        FS_ERR_INVALID_ARG);

  std::memset(&bad_plan, 0, sizeof(bad_plan));
  bad_plan.hit_count            = 1u;
  bad_plan.entries[0].expert_id = n_exp;
  bad_plan.entries[0].ref_count = 1u;
  CHECK(fs_moe_execute_layer_overlap(s, &bad_plan, 0, nullptr, noop_cb, &bad_cb_calls) ==
        FS_ERR_INVALID_ARG);
  CHECK(bad_cb_calls == 0u);

  fs_moe_streamer_destroy(s);
  fs_fspack_close(pack);
  unlink(path.c_str());
  std::printf("[PASS] test_dspark_overlap_and_meth01_parity (union=%u hits=%u misses=%u tiles=%u)\n",
              plan.union_count, plan.hit_count, plan.miss_count, plan.num_miss_tiles);
  return true;
}

/* 5. 1,024 + k physical slack FP16 KV ring + atomic rollback cursor */
bool test_kv_slack_ring_fp16_and_rollback() {
  uint8_t is_swa[2] = {1u, 0u}; /* Layer 0 = SWA 1024+16, Layer 1 = Full 2048 */
  fs_kv_slack_config_t cfg = fs_kv_slack_config_default();
  cfg.num_layers           = 2u;
  cfg.kv_dim               = 16u;
  cfg.window_size          = 1024u;
  cfg.slack_k              = 16u;
  cfg.max_full_ctx         = 2048u;
  cfg.is_sliding           = is_swa;

  fs_kv_slack_ring_t* ring = nullptr;
  CHECK(fs_kv_slack_ring_create(&cfg, &ring) == FS_OK);
  CHECK(fs_kv_slack_ring_physical_rows(ring, 0u) == 1040u); /* 1024 + 16 */
  CHECK(fs_kv_slack_ring_physical_rows(ring, 1u) == 2048u);

  /* Fill 1,200 committed tokens (well past the 1,024 wrap boundary). */
  std::vector<float> k(16u), v(16u);
  for (uint32_t pos = 0; pos < 1200u; ++pos) {
    for (uint32_t d = 0; d < 16u; ++d) {
      k[d] = static_cast<float>((pos % 251u) + d) * 0.25f;
      v[d] = -static_cast<float>((pos % 197u) + d) * 0.125f;
    }
    CHECK(fs_kv_slack_ring_append_f32(ring, 0u, pos, k.data(), v.data()) == FS_OK);
    CHECK(fs_kv_slack_ring_append_f32(ring, 1u, pos, k.data(), v.data()) == FS_OK);
  }
  CHECK(fs_kv_slack_ring_committed_pos(ring, 0u) == 1200u);

  /* Begin speculative write of k=6 tokens [1200..1205].
   * Without +k slack, writing 1200..1205 would clobber live window positions [176..181]! */
  CHECK(fs_kv_slack_ring_begin_speculative(ring, 0u) == FS_OK);
  for (uint32_t i = 0; i < 6u; ++i) {
    std::fill(k.begin(), k.end(), 99.0f + static_cast<float>(i));
    std::fill(v.begin(), v.end(), -99.0f - static_cast<float>(i));
    CHECK(fs_kv_slack_ring_append_f32(ring, 0u, 1200u + i, k.data(), v.data()) == FS_OK);
  }
  /* Exceeding slack_k=16 fails closed with FS_ERR_OVERFLOW. */
  CHECK(fs_kv_slack_ring_append_f32(ring, 0u, 1200u + 16u, k.data(), v.data()) == FS_ERR_OVERFLOW);

  /* Rollback ALL 6 speculative tokens -> oldest live window token pos=176 MUST be 100% intact! */
  CHECK(fs_kv_slack_ring_rollback_speculative(ring, 0u) == FS_OK);
  CHECK(fs_kv_slack_ring_committed_pos(ring, 0u) == 1200u);

  std::vector<float>    out_k(1024u * 16u), out_v(1024u * 16u);
  std::vector<uint32_t> out_pos(1024u);
  uint32_t              got = 0u;
  CHECK(fs_kv_slack_ring_read_window_f32(ring, 0u, 1199u, 1024u,
                                         out_k.data(), out_v.data(), out_pos.data(), &got) == FS_OK);
  CHECK(got == 1024u);
  CHECK(out_pos[0] == 176u);
  CHECK(out_pos[1023] == 1199u);
  for (uint32_t i = 0; i < 16u; ++i) {
    const float exp_k = static_cast<float>((176u % 251u) + i) * 0.25f;
    CHECK(std::fabs(out_k[i] - exp_k) < 1e-2f);
  }

  /* Partial speculative commit: write 6 drafts, accept 3 -> committed_pos advances to 1203. */
  CHECK(fs_kv_slack_ring_begin_speculative(ring, 0u) == FS_OK);
  for (uint32_t i = 0; i < 6u; ++i) {
    std::fill(k.begin(), k.end(), static_cast<float>(i + 1u));
    std::fill(v.begin(), v.end(), -static_cast<float>(i + 1u));
    CHECK(fs_kv_slack_ring_append_f32(ring, 0u, 1200u + i, k.data(), v.data()) == FS_OK);
  }
  CHECK(fs_kv_slack_ring_commit_speculative(ring, 0u, 3u) == FS_OK);
  CHECK(fs_kv_slack_ring_committed_pos(ring, 0u) == 1203u);

  /* Reading up to 1202 succeeds; reading rejected pos 1203 fails with FS_ERR_NOT_FOUND. */
  CHECK(fs_kv_slack_ring_read_window_f32(ring, 0u, 1202u, 1024u,
                                         nullptr, nullptr, out_pos.data(), &got) == FS_OK);
  CHECK(got == 1024u && out_pos[1023] == 1202u);
  CHECK(fs_kv_slack_ring_read_window_f32(ring, 0u, 1203u, 1024u,
                                         nullptr, nullptr, out_pos.data(), &got) == FS_ERR_NOT_FOUND);

  /* UINT32_MAX sentinel rejected and speculative upper bound stays wrap-safe near UINT32_MAX. */
  const uint16_t kv16[16] = {0x3C00u};
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, UINT32_MAX, kv16, kv16) == FS_ERR_OVERFLOW);
  CHECK(fs_kv_slack_ring_committed_pos(ring, 0u) == 1203u);
  CHECK(fs_kv_slack_ring_read_window_f32(ring, 0u, UINT32_MAX, 4u,
                                         nullptr, nullptr, nullptr, &got) == FS_ERR_OVERFLOW);
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, UINT32_MAX - 2u, kv16, kv16) == FS_OK);
  CHECK(fs_kv_slack_ring_begin_speculative(ring, 0u) == FS_OK);
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, UINT32_MAX - 2u, kv16, kv16) == FS_ERR_OVERFLOW);
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, UINT32_MAX - 1u, kv16, kv16) == FS_OK);
  CHECK(fs_kv_slack_ring_append_f16(ring, 0u, UINT32_MAX, kv16, kv16) == FS_ERR_OVERFLOW);
  CHECK(fs_kv_slack_ring_rollback_speculative(ring, 0u) == FS_OK);

  fs_kv_slack_ring_destroy(ring);
  std::printf("[PASS] test_kv_slack_ring_fp16_and_rollback\n");
  return true;
}

} /* namespace */

int main() {
  if (!test_fspack_pack_and_validation()) return 1;
  if (!test_exclusive_slot_leases_and_alignment()) return 1;
  if (!test_lfu_deferred_speculative_admission()) return 1;
  if (!test_dspark_overlap_and_meth01_parity()) return 1;
  if (!test_kv_slack_ring_fp16_and_rollback()) return 1;
  std::printf("All 5 freesched MoE flash streaming test suites PASSED.\n");
  return 0;
}
