/*
 * Route-Union DSpark admission tests and the public Route Replay Meter comparison.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_route_union.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

std::string temp_path(const char* name) {
  return std::string("/tmp/fs_ru_") + name + "_" + std::to_string(static_cast<long long>(getpid()));
}

fs_status_t fill_expert(uint32_t eid, uint32_t, void* dst, size_t len, void*) {
  auto* p = static_cast<uint8_t*>(dst);
  for (size_t i = 0; i < len; ++i) {
    p[i] = static_cast<uint8_t>((eid * 37u + static_cast<uint32_t>(i) * 13u + 7u) & 0xFFu);
  }
  return FS_OK;
}

bool pack_layer(const std::string& path, uint32_t n_experts, uint32_t expert_kib, uint32_t layer_id) {
  fs_fspack_subtensor_desc_t sub;
  std::memset(&sub, 0, sizeof(sub));
  std::snprintf(sub.name, sizeof(sub.name), "expert_blob");
  sub.role      = FS_SUBTENSOR_GATE_UP;
  sub.byte_size = static_cast<uint64_t>(expert_kib) * 1024ull;

  fs_fspack_pack_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.layer_idx       = layer_id;
  spec.num_experts     = n_experts;
  spec.subtensor_align = 16u;
  spec.page_align      = 4096u;
  spec.num_subtensors  = 1u;
  spec.subtensors      = &sub;

  fs_fspack_header_t hdr;
  return fs_fspack_pack_layer(path.c_str(), &spec, fill_expert, nullptr, &hdr) == FS_OK;
}

struct VisitAcc {
  uint32_t ids[16];
  uint32_t n;
  uint32_t banned;
  int      saw_banned;
};

void setup_layer(fs_route_union_layer_t* layer, uint32_t layer_id, uint64_t bytes, uint64_t base) {
  std::memset(layer, 0, sizeof(*layer));
  layer->layer_id          = layer_id;
  layer->num_experts       = 32u;
  layer->extent_bytes      = bytes;
  layer->base_file_offset  = base;
}

bool contains_id(const VisitAcc* acc, uint32_t id) {
  for (uint32_t i = 0u; i < acc->n; ++i) {
    if (acc->ids[i] == id) {
      return true;
    }
  }
  return false;
}

std::string find_fixture() {
  const char* env = std::getenv("FS_ROUTE_UNION_FIXTURE");
  const char* cands[] = {
      env,
      "tests/fixtures/route_union_dspark_public.txt",
      "../tests/fixtures/route_union_dspark_public.txt",
      "../../tests/fixtures/route_union_dspark_public.txt",
  };
  for (const char* c : cands) {
    if (c && c[0] != '\0' && access(c, R_OK) == 0) {
      return std::string(c);
    }
  }
  return "tests/fixtures/route_union_dspark_public.txt";
}

bool parse_u32_file(const std::string& text, const char* key, uint32_t* out) {
  const std::string prefix = std::string(key) + ":";
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    if (line.compare(0, prefix.size(), prefix) != 0) {
      continue;
    }
    const char* p = line.c_str() + prefix.size();
    while (*p == ' ' || *p == '\t') {
      ++p;
    }
    char* end = nullptr;
    const unsigned long v = std::strtoul(p, &end, 10);
    if (end == p) {
      return false;
    }
    *out = static_cast<uint32_t>(v);
    return true;
  }
  return false;
}

} /* namespace */

extern "C" fs_status_t ru_on_visit(const fs_route_union_extent_t* ext, void* user) {
  auto* acc = static_cast<VisitAcc*>(user);
  if (acc->n < 16u) {
    acc->ids[acc->n++] = ext->expert_id;
  }
  if (ext->expert_id == acc->banned) {
    acc->saw_banned = 1;
  }
  return FS_OK;
}

namespace {

bool test_union_dedup_and_budget_shrink() {
  const uint64_t S = 4096ull;
  fs_route_union_layer_t layer;
  setup_layer(&layer, 3u, S, 65536ull);

  const uint32_t shared[6] = {1u, 2u, 1u, 2u, 1u, 2u};
  fs_route_union_batch_t batch;
  std::memset(&batch, 0, sizeof(batch));
  batch.k_tokens   = 3u;
  batch.top_k      = 2u;
  batch.num_layers = 1u;
  batch.layers     = &layer;
  batch.expert_ids = shared;

  fs_route_union_config_t cfg = fs_route_union_config_default();
  CHECK(cfg.hard_cap == 1);
  CHECK(cfg.io_byte_budget == UINT64_MAX);
  cfg.io_byte_budget = 2u * S;

  fs_route_union_extent_t   extents[8];
  fs_route_union_decision_t dec;
  uint32_t                  next = 0u;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, extents, 8u, &next) == FS_OK);
  CHECK(dec.naive_miss_bytes == 6u * S);
  CHECK(dec.union_miss_bytes == 2u * S);
  CHECK(dec.dedup_bytes_saved == 4u * S);
  CHECK(dec.admitted_k == 3u);
  CHECK(dec.requested_k == 3u);
  CHECK(dec.admitted_extent_count == 2u);
  CHECK(dec.requested_extent_count == 2u);
  CHECK(next == 2u);
  CHECK(dec.discarded_speculative_bytes == 0u);
  CHECK(dec.single_token_fits == 1);
  CHECK(dec.admitted_k >= 1u);

  int saw1 = 0;
  int saw2 = 0;
  for (uint32_t i = 0u; i < dec.admitted_extent_count; ++i) {
    CHECK(extents[i].byte_size == S);
    CHECK(extents[i].layer_id == 3u);
    if (extents[i].expert_id == 1u) {
      saw1 = 1;
      CHECK(extents[i].file_offset == 65536ull + S);
    }
    if (extents[i].expert_id == 2u) {
      saw2 = 1;
      CHECK(extents[i].file_offset == 65536ull + 2u * S);
    }
  }
  CHECK(saw1 == 1 && saw2 == 1);

  /* A running per-token sum fits one token (2S) and rejects the next (4S). */
  uint32_t naive_k = 0u;
  uint64_t running = 0u;
  for (uint32_t k = 1u; k <= 3u; ++k) {
    running += 2u * S;
    if (running <= cfg.io_byte_budget) {
      naive_k = k;
    }
  }
  CHECK(naive_k == 1u);
  CHECK(dec.admitted_k > naive_k);

  const uint32_t cold[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
  batch.k_tokens         = 4u;
  batch.expert_ids       = cold;
  cfg.io_byte_budget     = 4u * S;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, extents, 8u, &next) == FS_OK);
  CHECK(dec.naive_miss_bytes == 8u * S);
  CHECK(dec.union_miss_bytes == 8u * S);
  CHECK(dec.dedup_bytes_saved == 0u);
  CHECK(dec.admitted_k == 2u);
  CHECK(dec.admitted_union_miss_bytes == 4u * S);
  CHECK(dec.discarded_speculative_bytes == 4u * S);
  CHECK(dec.admitted_extent_count == 4u);
  CHECK(dec.requested_extent_count == 8u);
  CHECK(extents[dec.admitted_extent_count].first_token >= dec.admitted_k);

  CHECK(fs_route_union_admit(nullptr, nullptr, &dec, nullptr, 0u, nullptr) == FS_ERR_INVALID_ARG);
  batch.k_tokens = 0u;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, nullptr, 0u, nullptr) == FS_ERR_INVALID_ARG);

  std::printf("[PASS] test_union_dedup_and_budget_shrink\n");
  return true;
}

bool test_hard_cap_and_no_discarded_reads() {
  const uint64_t S = 4096ull;
  fs_route_union_layer_t layer;
  setup_layer(&layer, 1u, S, 0u);

  const uint32_t ids[4] = {1u, 2u, 3u, 4u};
  fs_route_union_batch_t batch;
  std::memset(&batch, 0, sizeof(batch));
  batch.k_tokens   = 2u;
  batch.top_k      = 2u;
  batch.num_layers = 1u;
  batch.layers     = &layer;
  batch.expert_ids = ids;

  fs_route_union_config_t cfg = fs_route_union_config_default();
  cfg.io_byte_budget          = S;
  cfg.hard_cap                = 1;

  fs_route_union_extent_t   extents[8];
  fs_route_union_decision_t dec;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, extents, 8u, nullptr) == FS_OK);
  CHECK(dec.single_token_fits == 0);
  CHECK(dec.admitted_k == 0u);
  CHECK(dec.admitted_extent_count == 0u);
  CHECK(dec.union_miss_bytes == 4u * S);
  CHECK(dec.discarded_speculative_bytes == 4u * S);

  VisitAcc acc;
  std::memset(&acc, 0, sizeof(acc));
  acc.banned = 3u;
  uint32_t visits = 7u;
  CHECK(fs_route_union_visit_admitted(extents, dec.admitted_extent_count, dec.requested_extent_count,
                                     ru_on_visit, &acc, &visits) == FS_OK);
  CHECK(visits == 0u);
  CHECK(acc.n == 0u);
  CHECK(acc.saw_banned == 0);

  uint32_t loads = 7u;
  CHECK(fs_route_union_load_admitted(&batch, extents, 0u, dec.requested_extent_count, &loads) ==
        FS_OK);
  CHECK(loads == 0u);

  cfg.hard_cap = 0;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, extents, 8u, nullptr) == FS_OK);
  CHECK(dec.admitted_k == 1u);
  CHECK(dec.admitted_union_miss_bytes == 2u * S);
  CHECK(dec.admitted_union_miss_bytes > cfg.io_byte_budget);
  CHECK(dec.discarded_speculative_bytes == 2u * S);
  CHECK(dec.admitted_extent_count == 2u);

  std::memset(&acc, 0, sizeof(acc));
  acc.banned = 4u;
  CHECK(fs_route_union_visit_admitted(extents, dec.admitted_extent_count, dec.requested_extent_count,
                                     ru_on_visit, &acc, &visits) == FS_OK);
  CHECK(visits == 2u);
  CHECK(contains_id(&acc, 1u));
  CHECK(contains_id(&acc, 2u));
  CHECK(!contains_id(&acc, 3u));
  CHECK(!contains_id(&acc, 4u));
  CHECK(acc.saw_banned == 0);

  cfg.hard_cap       = 1;
  cfg.io_byte_budget = 2u * S;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, extents, 8u, nullptr) == FS_OK);
  CHECK(dec.single_token_fits == 1);
  CHECK(dec.admitted_k >= 1u);
  CHECK(dec.admitted_k == 1u);

  std::printf("[PASS] test_hard_cap_and_no_discarded_reads\n");
  return true;
}

bool test_resident_and_multilayer_spans() {
  const uint64_t S = 4096ull;
  fs_route_union_layer_t layers[2];
  setup_layer(&layers[0], 0u, S, 0u);
  setup_layer(&layers[1], 4u, S, 1ull << 20);

  uint8_t resident0[32];
  std::memset(resident0, 0, sizeof(resident0));
  resident0[3]       = 1u;
  layers[0].resident = resident0;

  /* layer-major: k=2, top_k=1. Layer 0 repeats expert 3. Layer 1 uses 3 then 4. */
  const uint32_t ids[4] = {3u, 3u, 3u, 4u};
  fs_route_union_batch_t batch;
  std::memset(&batch, 0, sizeof(batch));
  batch.k_tokens   = 2u;
  batch.top_k      = 1u;
  batch.num_layers = 2u;
  batch.layers     = layers;
  batch.expert_ids = ids;

  fs_route_union_config_t cfg = fs_route_union_config_default();
  cfg.io_byte_budget          = UINT64_MAX;

  fs_route_union_extent_t   extents[8];
  fs_route_union_decision_t dec;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, extents, 8u, nullptr) == FS_OK);
  /* Token 0 misses only layer 1 expert 3. Token 1 misses only layer 1 expert 4. */
  CHECK(dec.naive_miss_bytes == 2u * S);
  CHECK(dec.union_miss_bytes == 2u * S);
  CHECK(dec.admitted_extent_count == 2u);
  CHECK(dec.admitted_k == 2u);

  int saw_l1_e3 = 0;
  int saw_l1_e4 = 0;
  for (uint32_t i = 0u; i < dec.admitted_extent_count; ++i) {
    CHECK(extents[i].layer_id != 0u);
    if (extents[i].layer_id == 4u && extents[i].expert_id == 3u) {
      saw_l1_e3 = 1;
      CHECK(extents[i].file_offset == (1ull << 20) + 3u * S);
    }
    if (extents[i].layer_id == 4u && extents[i].expert_id == 4u) {
      saw_l1_e4 = 1;
      CHECK(extents[i].file_offset == (1ull << 20) + 4u * S);
    }
  }
  CHECK(saw_l1_e3 == 1 && saw_l1_e4 == 1);

  layers[0].resident = nullptr;
  const uint32_t dup[2] = {5u, 5u};
  batch.k_tokens        = 1u;
  batch.top_k           = 2u;
  batch.num_layers      = 1u;
  batch.layers          = &layers[0];
  batch.expert_ids      = dup;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, extents, 8u, nullptr) == FS_OK);
  CHECK(dec.naive_miss_bytes == S);
  CHECK(dec.union_miss_bytes == S);
  CHECK(dec.admitted_extent_count == 1u);
  CHECK(extents[0].expert_id == 5u);
  CHECK(extents[0].file_offset == 5u * S);

  const uint32_t bad[1] = {99u};
  batch.top_k           = 1u;
  batch.expert_ids      = bad;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, nullptr, 0u, nullptr) == FS_ERR_INVALID_ARG);

  std::printf("[PASS] test_resident_and_multilayer_spans\n");
  return true;
}

bool test_fspack_extent_and_streamer_load() {
  const std::string path = temp_path("small.fspack");
  CHECK(pack_layer(path, 8u, 4u, 2u));

  fs_fspack_file_t* pack = nullptr;
  CHECK(fs_fspack_open(path.c_str(), &pack) == FS_OK);
  const fs_fspack_header_t* hdr = fs_fspack_header(pack);
  CHECK(hdr != nullptr);
  CHECK(hdr->expert_stride == 4096u);

  fs_moe_stream_config_t mcfg = fs_moe_stream_config_default();
  mcfg.slot_count             = 8u;
  mcfg.io_threads             = 2u;
  fs_moe_streamer_t* streamer = nullptr;
  CHECK(fs_moe_streamer_create(pack, &mcfg, &streamer) == FS_OK);

  fs_slot_lease_t warm;
  CHECK(fs_moe_streamer_acquire_expert(streamer, 0u, 0, &warm) == FS_OK);
  CHECK(fs_moe_streamer_release_lease(streamer, &warm, nullptr) == FS_OK);
  fs_moe_streamer_reset_stats(streamer);

  fs_route_union_layer_t layer;
  std::memset(&layer, 0, sizeof(layer));
  layer.layer_id    = hdr->layer_idx;
  layer.num_experts = hdr->num_experts;
  layer.pack        = pack;
  layer.streamer    = streamer;

  /* Token 0: resident 0 plus miss 1. Token 1: cold 2 and 3. Budget fits token 0 only. */
  const uint32_t ids[4] = {0u, 1u, 2u, 3u};
  fs_route_union_batch_t batch;
  std::memset(&batch, 0, sizeof(batch));
  batch.k_tokens   = 2u;
  batch.top_k      = 2u;
  batch.num_layers = 1u;
  batch.layers     = &layer;
  batch.expert_ids = ids;

  fs_route_union_config_t cfg = fs_route_union_config_default();
  cfg.io_byte_budget          = hdr->expert_stride;
  cfg.hard_cap                = 1;

  fs_route_union_extent_t   extents[8];
  fs_route_union_decision_t dec;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, extents, 8u, nullptr) == FS_OK);
  CHECK(dec.admitted_k == 1u);
  CHECK(dec.naive_miss_bytes == 3u * hdr->expert_stride);
  CHECK(dec.union_miss_bytes == 3u * hdr->expert_stride);
  CHECK(dec.admitted_union_miss_bytes == hdr->expert_stride);
  CHECK(dec.admitted_extent_count == 1u);
  CHECK(extents[0].expert_id == 1u);

  uint64_t off = 0u;
  uint64_t stride = 0u;
  CHECK(fs_fspack_expert_offset(pack, 1u, &off, &stride) == FS_OK);
  CHECK(extents[0].file_offset == off);
  CHECK(extents[0].byte_size == stride);

  uint32_t loads = 0u;
  CHECK(fs_route_union_load_admitted(&batch, extents, dec.admitted_extent_count,
                                    dec.requested_extent_count, &loads) == FS_OK);
  CHECK(loads == 1u);

  fs_moe_stream_stats_t stats;
  CHECK(fs_moe_streamer_get_stats(streamer, &stats) == FS_OK);
  CHECK(stats.bytes_read == hdr->expert_stride);
  CHECK(stats.bytes_read != dec.naive_miss_bytes);
  CHECK(fs_moe_streamer_is_resident(streamer, 1u) == 1);
  CHECK(fs_moe_streamer_is_resident(streamer, 2u) == 0);
  CHECK(fs_moe_streamer_is_resident(streamer, 3u) == 0);

  fs_moe_streamer_destroy(streamer);
  fs_fspack_close(pack);
  unlink(path.c_str());
  std::printf("[PASS] test_fspack_extent_and_streamer_load\n");
  return true;
}

bool test_public_fixture_meter_comparison() {
  const fs_route_union_fixture_spec_t spec = fs_route_union_public_fixture_spec();
  const std::string                   fix  = find_fixture();
  std::ifstream                       in(fix.c_str());
  CHECK(in.good());
  std::stringstream buf;
  buf << in.rdbuf();
  const std::string text = buf.str();

  uint32_t v = 0u;
  CHECK(parse_u32_file(text, "num_experts", &v) && v == spec.num_experts);
  CHECK(parse_u32_file(text, "expert_kib", &v) && v == spec.expert_kib);
  CHECK(parse_u32_file(text, "num_groups", &v) && v == spec.num_groups);
  CHECK(parse_u32_file(text, "draft_k", &v) && v == spec.draft_k);
  CHECK(parse_u32_file(text, "top_k", &v) && v == spec.top_k);
  CHECK(parse_u32_file(text, "slot_count", &v) && v == spec.slot_count);
  CHECK(parse_u32_file(text, "accept_prefix", &v) && v == spec.accept_prefix);
  CHECK(parse_u32_file(text, "layer_id", &v) && v == spec.layer_id);
  CHECK(parse_u32_file(text, "seed", &v) && v == spec.seed);
  CHECK(parse_u32_file(text, "hard_cap", &v) && v == 1u);
  CHECK(parse_u32_file(text, "derive_cold_verified_budget", &v) && v == 1u);
  CHECK(parse_u32_file(text, "waste_gate_percent", &v) && v == FS_ROUTE_UNION_WASTE_GATE_PERCENT);
  CHECK(text.find("Route Replay Meter") != std::string::npos);

  fs_route_trace_t trace_a;
  fs_route_trace_t trace_b;
  std::memset(&trace_a, 0, sizeof(trace_a));
  std::memset(&trace_b, 0, sizeof(trace_b));
  CHECK(fs_route_union_generate_public_trace(&spec, &trace_a) == FS_OK);
  CHECK(fs_route_union_generate_public_trace(&spec, &trace_b) == FS_OK);
  CHECK(trace_a.num_tokens == spec.num_groups * spec.draft_k);
  CHECK(trace_a.top_k == spec.top_k);
  CHECK(std::strcmp(trace_a.sha256_hex, trace_b.sha256_hex) == 0);
  CHECK(std::memcmp(trace_a.expert_ids, trace_b.expert_ids,
                    static_cast<size_t>(trace_a.num_tokens) * trace_a.top_k * sizeof(uint32_t)) ==
        0);
  CHECK(trace_a.expert_ids[0] == 0u);
  CHECK(trace_a.expert_ids[1] == 1u);
  CHECK(trace_a.expert_ids[2] == 0u);
  CHECK(trace_a.expert_ids[3] == 1u);
  CHECK(trace_a.expert_ids[4] == 2u);
  CHECK(trace_a.expert_ids[5] == 3u);
  CHECK(trace_a.expert_ids[6] == 4u);
  CHECK(trace_a.expert_ids[7] == 5u);

  const std::string trace_path = temp_path("trace.txt");
  CHECK(fs_route_trace_save_file(trace_path.c_str(), &trace_a) == FS_OK);
  fs_route_trace_t loaded;
  std::memset(&loaded, 0, sizeof(loaded));
  CHECK(fs_route_trace_load_file(trace_path.c_str(), &loaded) == FS_OK);
  CHECK(std::strcmp(loaded.sha256_hex, trace_a.sha256_hex) == 0);
  fs_route_trace_free(&loaded);
  unlink(trace_path.c_str());
  fs_route_trace_free(&trace_b);

  const std::string pack_path = temp_path("public.fspack");
  CHECK(pack_layer(pack_path, spec.num_experts, spec.expert_kib, spec.layer_id));
  fs_fspack_file_t* pack = nullptr;
  CHECK(fs_fspack_open(pack_path.c_str(), &pack) == FS_OK);

  fs_route_union_compare_result_t cmp;
  std::memset(&cmp, 0, sizeof(cmp));
  CHECK(fs_route_union_compare_public(pack, &trace_a, &cmp) == FS_OK);

  const uint64_t stride = cmp.fixed_batch.expert_stride_bytes;
  CHECK(stride == 4096ull);
  CHECK(cmp.fixed_batch.useful_miss_bytes == 130ull * stride);
  CHECK(cmp.fixed_batch.discarded_meter_miss_bytes == 128ull * stride);
  CHECK(cmp.fixed_batch.cache_misses == 130u);
  CHECK(cmp.fixed_batch.cache_hits == 94u);
  CHECK(cmp.fixed_batch.tokens_replayed == 64u);
  CHECK(cmp.fixed_batch.useful_miss_bytes == cmp.fixed_batch.cache_misses * stride);
  CHECK(cmp.fixed_batch.planner_union_miss_bytes == cmp.fixed_batch.useful_miss_bytes);
  CHECK(cmp.fixed_batch.planner_naive_miss_bytes == 194ull * stride);
  CHECK(cmp.fixed_batch.planner_dedup_bytes_saved == 64ull * stride);
  CHECK(cmp.fixed_batch.planner_dedup_bytes_saved ==
        cmp.fixed_batch.planner_naive_miss_bytes - cmp.fixed_batch.planner_union_miss_bytes);
  CHECK(cmp.fixed_batch.io_uring_probed == 0);
  CHECK(cmp.fixed_batch.drain_violations == 0u);

  CHECK(cmp.route_union.useful_miss_bytes == 2ull * stride);
  CHECK(cmp.route_union.discarded_meter_miss_bytes == 0u);
  CHECK(cmp.route_union.cache_misses == 2u);
  CHECK(cmp.route_union.cache_hits == 30u);
  CHECK(cmp.route_union.tokens_replayed == 16u);
  CHECK(cmp.route_union.controller_admitted_tokens == 16u);
  CHECK(cmp.route_union.requested_tokens == 64u);
  CHECK(cmp.route_union.committed_tokens == 16u);
  CHECK(cmp.route_union.planner_admitted_union_miss_bytes == cmp.route_union.useful_miss_bytes);
  CHECK(cmp.route_union.planner_naive_miss_bytes == cmp.fixed_batch.planner_naive_miss_bytes);
  CHECK(cmp.route_union.planner_union_miss_bytes == cmp.fixed_batch.planner_union_miss_bytes);
  CHECK(cmp.route_union.planner_dedup_bytes_saved == cmp.fixed_batch.planner_dedup_bytes_saved);
  CHECK(cmp.route_union.useful_miss_bytes < cmp.fixed_batch.useful_miss_bytes);
  CHECK(cmp.route_union.io_uring_probed == 0);
  CHECK(cmp.route_union.drain_violations == 0u);
  CHECK(cmp.route_union.cache_hits > 0u);
  CHECK(cmp.fixed_batch.cache_hits > 0u);

  CHECK(cmp.waste_gate_met == 1);
  CHECK(cmp.union_reduced_flash == 1);
  CHECK(cmp.outputs_exact == 1);
  CHECK(cmp.waste_gate_percent == 20u);
  CHECK(cmp.fixed_batch.discarded_meter_miss_bytes * 5ull >= cmp.fixed_batch.useful_miss_bytes);
  CHECK(cmp.io_byte_budget_used == 2ull * stride);

  /* Independent oracle: replay only the committed prefix and rebuild fingerprints. */
  fs_route_replay_config_t rcfg = fs_route_replay_config_default();
  rcfg.slot_count               = spec.slot_count;
  rcfg.io_threads               = 2u;
  rcfg.verify_payload           = 1;
  fs_replay_session_t* oracle   = nullptr;
  CHECK(fs_replay_session_create(pack, &rcfg, &oracle) == FS_OK);

  uint64_t ref_hash  = FS_ROUTE_UNION_FNV_OFFSET;
  uint64_t id_hash   = FS_ROUTE_UNION_FNV_OFFSET;
  uint64_t mask_hash = FS_ROUTE_UNION_FNV_OFFSET;
  uint64_t oracle_miss = 0u;
  uint32_t global    = 0u;
  for (uint32_t g = 0u; g < spec.num_groups; ++g) {
    const uint32_t* row =
        trace_a.expert_ids + static_cast<size_t>(g) * spec.draft_k * spec.top_k;
    fs_route_replay_step_t step;
    std::memset(&step, 0, sizeof(step));
    CHECK(fs_replay_session_step_token(oracle, row, spec.top_k, &step) == FS_OK);
    for (uint32_t j = 0u; j < spec.top_k; ++j) {
      id_hash = fs_route_union_mix_u64(id_hash, row[j]);
    }
    const uint64_t mask = fs_route_union_causal_mask(0u);
    CHECK(mask == 1u);
    CHECK((mask & 2u) == 0u);
    mask_hash = fs_route_union_mix_u64(mask_hash, mask);
    const uint64_t out =
        fs_route_union_reference_output(global, 0u, row, spec.top_k, step.token_checksum, nullptr);
    ref_hash = fs_route_union_mix_u64(ref_hash, out);
    oracle_miss += step.miss_bytes;
    ++global;
  }
  fs_route_replay_result_t oracle_res;
  CHECK(fs_replay_session_finalize(oracle, trace_a.sha256_hex, spec.top_k, &oracle_res) == FS_OK);
  CHECK(oracle_res.io_uring_probed == 0);
  CHECK(oracle_res.drain_violations == 0u);
  CHECK(oracle_res.useful_miss_bytes == oracle_miss);
  CHECK(oracle_res.useful_miss_bytes == cmp.route_union.useful_miss_bytes);
  CHECK(ref_hash == cmp.route_union.reference_checksum);
  CHECK(ref_hash == cmp.fixed_batch.reference_checksum);
  CHECK(id_hash == cmp.route_union.expert_id_checksum);
  CHECK(id_hash == cmp.fixed_batch.expert_id_checksum);
  CHECK(mask_hash == cmp.route_union.causal_mask_checksum);
  CHECK(mask_hash == cmp.fixed_batch.causal_mask_checksum);
  CHECK(cmp.fixed_batch.committed_tokens == global);
  fs_replay_session_destroy(oracle);

  const unsigned waste_pct = static_cast<unsigned>(
      (cmp.fixed_batch.discarded_meter_miss_bytes * 100ull) / cmp.fixed_batch.useful_miss_bytes);
  std::printf(
      "[PASS] test_public_fixture_meter_comparison fixed_miss=%llu union_miss=%llu "
      "discarded=%llu waste_pct=%u dedup=%llu\n",
      static_cast<unsigned long long>(cmp.fixed_batch.useful_miss_bytes),
      static_cast<unsigned long long>(cmp.route_union.useful_miss_bytes),
      static_cast<unsigned long long>(cmp.fixed_batch.discarded_meter_miss_bytes), waste_pct,
      static_cast<unsigned long long>(cmp.fixed_batch.planner_dedup_bytes_saved));

  fs_fspack_close(pack);
  fs_route_trace_free(&trace_a);
  unlink(pack_path.c_str());
  return true;
}

bool test_contradictory_duplicate_layer_rejected() {
  const uint64_t S = 4096ull;
  fs_route_union_layer_t layers[2];
  std::memset(layers, 0, sizeof(layers));
  layers[0].layer_id          = 0u;
  layers[0].num_experts       = 32u;
  layers[0].extent_bytes      = S;
  layers[0].base_file_offset  = 0u;
  uint8_t res[32];
  std::memset(res, 0, sizeof(res));
  res[5]                = 1u;
  layers[0].resident    = res;
  layers[1].layer_id          = 0u;
  layers[1].num_experts       = 32u;
  layers[1].extent_bytes      = S;
  layers[1].base_file_offset  = 0u;
  layers[1].resident          = nullptr;
  const uint32_t ids[2] = {5u, 5u};
  fs_route_union_batch_t batch;
  std::memset(&batch, 0, sizeof(batch));
  batch.k_tokens   = 1u;
  batch.top_k      = 1u;
  batch.num_layers = 2u;
  batch.layers     = layers;
  batch.expert_ids = ids;
  fs_route_union_config_t cfg = fs_route_union_config_default();
  cfg.io_byte_budget          = UINT64_MAX;
  fs_route_union_extent_t     ext[8];
  fs_route_union_decision_t   dec;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, ext, 8u, nullptr) == FS_ERR_INVALID_ARG);
  /* Consistent duplicate (same residency) still dedups cleanly. */
  layers[1].resident = res;
  CHECK(fs_route_union_admit(&cfg, &batch, &dec, ext, 8u, nullptr) == FS_OK);
  CHECK(dec.union_miss_bytes == 0u);
  CHECK(dec.requested_extent_count == 0u);
  std::printf("[PASS] test_contradictory_duplicate_layer_rejected\n");
  return true;
}

bool test_huge_groups_rejected_without_touching_heap() {
  const uint32_t bad[] = {1073741824u, 4294967295u, 100001u};
  for (unsigned i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
    fs_route_union_fixture_spec_t spec = fs_route_union_public_fixture_spec();
    spec.num_groups                  = bad[i];
    fs_route_trace_t trace;
    std::memset(&trace, 0, sizeof(trace));
    CHECK(fs_route_union_generate_public_trace(&spec, &trace) == FS_ERR_INVALID_ARG);
    CHECK(trace.expert_ids == nullptr);
  }
  std::printf("[PASS] test_huge_groups_rejected_without_touching_heap\n");
  return true;
}

} /* namespace */

int main() {
  if (!test_union_dedup_and_budget_shrink()) {
    return 1;
  }
  if (!test_hard_cap_and_no_discarded_reads()) {
    return 1;
  }
  if (!test_resident_and_multilayer_spans()) {
    return 1;
  }
  if (!test_fspack_extent_and_streamer_load()) {
    return 1;
  }
  if (!test_public_fixture_meter_comparison()) {
    return 1;
  }
  if (!test_contradictory_duplicate_layer_rejected()) {
    return 1;
  }
  if (!test_huge_groups_rejected_without_touching_heap()) {
    return 1;
  }
  std::printf("All 7 freesched Route-Union admission test suites PASSED.\n");
  return 0;
}
