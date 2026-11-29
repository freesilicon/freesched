/*
 * Generation-safe expert slot reservation & retirement tests (#18).
 *
 * Deterministic fake-reader / fake-consumer tests that reorder read
 * completion, cancellation, eviction, and accelerator completion over the
 * LFU expert cache, plus a concurrent stress pass. Invariants asserted:
 *   - zero stale publications (a completion whose generation no longer
 *     matches the slot's current reservation never publishes bytes)
 *   - zero byte mutation while a slot is leased to an accelerator consumer
 *   - backing storage is recycled only after I/O AND every consumer retire
 *   - exact single retirement of every I/O and accelerator token
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_moe_stream.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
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

constexpr uint32_t kNumExperts  = 16u;
constexpr size_t   kPayloadBytes = 256u;

/* Deterministic per-expert byte pattern shared by the packed file, the fake
 * reader, and the fake consumer's expectations. */
uint8_t pat(uint32_t expert_id, size_t i) {
  return static_cast<uint8_t>((expert_id * 37u + static_cast<uint32_t>(i) * 11u + 5u) & 0xFFu);
}

fs_status_t pack_read_cb(uint32_t expert_idx, uint32_t subtensor_idx, void* dst,
                         size_t byte_size, void* user_data) {
  (void)user_data;
  if (subtensor_idx != 0u || byte_size != kPayloadBytes) return FS_ERR_INVALID_ARG;
  auto* p = static_cast<uint8_t*>(dst);
  for (size_t i = 0; i < byte_size; ++i) p[i] = pat(expert_idx, i);
  return FS_OK;
}

/* Fake reader: fills only the I/O token's staging buffer, never slot storage. */
void fake_read(const fs_io_token_t& tok) {
  auto* p = static_cast<uint8_t*>(tok.staging_ptr);
  for (size_t i = 0; i < tok.byte_size; ++i) p[i] = pat(tok.expert_id, i);
}

bool bytes_match(const void* data, uint64_t byte_size, uint32_t expert_id, size_t check_len) {
  const auto* p = static_cast<const uint8_t*>(data);
  const size_t n = std::min<size_t>(check_len, static_cast<size_t>(byte_size));
  for (size_t i = 0; i < n; ++i) {
    if (p[i] != pat(expert_id, i)) return false;
  }
  return true;
}

uint64_t checksum(const void* data, uint64_t byte_size) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ull;
  for (uint64_t i = 0; i < byte_size; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

struct Fixture {
  std::string        path;
  fs_fspack_file_t*  pack = nullptr;
  fs_moe_streamer_t* s    = nullptr;

  bool open_pack() {
    path = std::string("/tmp/fs_retire_test_") + std::to_string(getpid()) + ".fspack";
    fs_fspack_subtensor_desc_t sub;
    std::memset(&sub, 0, sizeof(sub));
    std::snprintf(sub.name, sizeof(sub.name), "ffn_gate");
    sub.role      = FS_SUBTENSOR_GATE;
    sub.byte_size = kPayloadBytes;
    fs_fspack_pack_spec_t spec;
    std::memset(&spec, 0, sizeof(spec));
    spec.layer_idx       = 0u;
    spec.num_experts     = kNumExperts;
    spec.subtensor_align = 16u;
    spec.page_align      = 4096u;
    spec.num_subtensors  = 1u;
    spec.subtensors      = &sub;
    fs_fspack_header_t hdr;
    if (fs_fspack_pack_layer(path.c_str(), &spec, pack_read_cb, nullptr, &hdr) != FS_OK) {
      return false;
    }
    return fs_fspack_open(path.c_str(), &pack) == FS_OK && pack != nullptr;
  }

  bool make_streamer(uint32_t slot_count, uint32_t miss_tile_max) {
    fs_moe_stream_config_t cfg = fs_moe_stream_config_default();
    cfg.slot_count             = slot_count;
    cfg.miss_tile_max          = miss_tile_max;
    cfg.io_threads             = 4u;
    return fs_moe_streamer_create(pack, &cfg, &s) == FS_OK && s != nullptr;
  }

  void close_streamer() {
    fs_moe_streamer_destroy(s);
    s = nullptr;
  }

  void close_all() {
    close_streamer();
    fs_fspack_close(pack);
    pack = nullptr;
    unlink(path.c_str());
  }
};

/* Reserve + fake-read + publish one expert, returning its reservation. */
bool publish_fake(Fixture& fx, uint32_t expert_id, fs_slot_reservation_t* out_res) {
  fs_io_token_t tok;
  if (fs_moe_streamer_reserve_expert(fx.s, expert_id, 0, out_res, &tok) != FS_OK) return false;
  if (out_res->needs_io) {
    fake_read(tok);
    if (fs_moe_streamer_complete_io(fx.s, &tok, FS_OK) != FS_OK) return false;
  }
  return true;
}

/* 1. Cancel-then-complete and duplicate stale completions never publish. */
bool test_stale_completion_never_publishes() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(1u, 1u));

  /* Reserve expert 3, fake-read into staging, then cancel before completion. */
  fs_slot_reservation_t res;
  fs_io_token_t         tok;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 3u, 0, &res, &tok) == FS_OK);
  CHECK(res.needs_io == 1 && tok.token_id != 0u && tok.generation == res.generation);
  fake_read(tok);
  const fs_io_token_t stale_tok = tok;

  fs_slot_reservation_t res_copy = res;
  CHECK(fs_moe_streamer_cancel_reservation(fx.s, &res_copy) == FS_OK);
  CHECK(res_copy.generation == 0u);
  /* Delayed completion arrives after cancel: discarded, nothing published. */
  fs_io_token_t delayed = stale_tok;
  CHECK(fs_moe_streamer_complete_io(fx.s, &delayed, FS_OK) == FS_ERR_OWNERSHIP);
  CHECK(fs_moe_streamer_is_resident(fx.s, 3u) == 0);

  /* Publish expert 5 into the recycled slot and lease it to a consumer. */
  fs_slot_reservation_t res5;
  CHECK(publish_fake(fx, 5u, &res5));
  CHECK(res5.slot_idx == stale_tok.slot_idx);
  CHECK(res5.generation > stale_tok.generation);
  fs_slot_lease_t lease;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res5, &lease) == FS_OK);
  CHECK(bytes_match(lease.data_ptr, lease.byte_size, 5u, SIZE_MAX));
  const uint64_t sum_before = checksum(lease.data_ptr, lease.byte_size);

  /* A duplicate of the long-retired generation's completion must not touch
   * the leased bytes of the slot's new generation. */
  fs_io_token_t dup = stale_tok;
  CHECK(fs_moe_streamer_complete_io(fx.s, &dup, FS_OK) == FS_ERR_OWNERSHIP);
  CHECK(checksum(lease.data_ptr, lease.byte_size) == sum_before);
  CHECK(bytes_match(lease.data_ptr, lease.byte_size, 5u, SIZE_MAX));

  CHECK(fs_moe_streamer_release_lease(fx.s, &lease, nullptr) == FS_OK);

  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.stale_io_discards == 2u);
  CHECK(st.io_retirements == 2u); /* expert 3 (discarded) + expert 5 (published) */
  CHECK(st.accel_retirements == 1u);
  CHECK(st.pending_retire_slots == 0u);
  CHECK(st.active_leases == 0u);

  fx.close_all();
  std::printf("[PASS] test_stale_completion_never_publishes\n");
  return true;
}

/* 2. Eviction while leased: recycle deferred until the consumer retires. */
bool test_evict_defers_recycle_until_consumer_retires() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(1u, 1u));

  fs_slot_reservation_t res;
  CHECK(publish_fake(fx, 7u, &res));
  fs_slot_lease_t lease;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res, &lease) == FS_OK);
  const uint64_t sum_before = checksum(lease.data_ptr, lease.byte_size);

  CHECK(fs_moe_streamer_evict_expert(fx.s, 7u) == FS_OK);
  CHECK(fs_moe_streamer_is_resident(fx.s, 7u) == 0); /* Hidden from new hits */
  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.pending_retire_slots == 1u);
  CHECK(st.deferred_recycles == 1u);
  CHECK(st.slot_recycles == 0u);

  /* The single slot must NOT be reused (nor its bytes mutated) yet. */
  fs_slot_reservation_t res2;
  fs_io_token_t         tok2;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 9u, 0, &res2, &tok2) == FS_ERR_BUSY);
  /* No new consumer lease may attach to the retiring generation. */
  fs_slot_lease_t extra;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res, &extra) == FS_ERR_OWNERSHIP);
  CHECK(checksum(lease.data_ptr, lease.byte_size) == sum_before);

  /* Last consumer retires: the deferred recycle now runs. */
  CHECK(fs_moe_streamer_release_lease(fx.s, &lease, nullptr) == FS_OK);
  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.pending_retire_slots == 0u);
  CHECK(st.slot_recycles == 1u);

  CHECK(fs_moe_streamer_reserve_expert(fx.s, 9u, 0, &res2, &tok2) == FS_OK);
  fake_read(tok2);
  CHECK(fs_moe_streamer_complete_io(fx.s, &tok2, FS_OK) == FS_OK);
  fs_slot_lease_t lease9;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res2, &lease9) == FS_OK);
  CHECK(bytes_match(lease9.data_ptr, lease9.byte_size, 9u, SIZE_MAX));
  CHECK(fs_moe_streamer_release_lease(fx.s, &lease9, nullptr) == FS_OK);

  fx.close_all();
  std::printf("[PASS] test_evict_defers_recycle_until_consumer_retires\n");
  return true;
}

/* 3. Cancel/evict while I/O in flight: reuse deferred until I/O retires. */
bool test_cancel_defers_recycle_until_io_retires() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(1u, 1u));

  fs_slot_reservation_t res;
  fs_io_token_t         tok;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 4u, 0, &res, &tok) == FS_OK);
  fake_read(tok);

  /* Evict the loading expert mid-flight: the slot stays unusable and the
   * in-flight read keeps writing staging, never published slot storage. */
  CHECK(fs_moe_streamer_evict_expert(fx.s, 4u) == FS_OK);
  fs_slot_reservation_t res2;
  fs_io_token_t         tok2;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 6u, 0, &res2, &tok2) == FS_ERR_BUSY);

  /* The token holder retires I/O exactly once; only now may the slot recycle. */
  CHECK(fs_moe_streamer_retire_io(fx.s, &tok) == FS_OK);
  CHECK(tok.token_id == 0u);
  CHECK(fs_moe_streamer_is_resident(fx.s, 4u) == 0);
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 6u, 0, &res2, &tok2) == FS_OK);
  fake_read(tok2);
  CHECK(fs_moe_streamer_complete_io(fx.s, &tok2, FS_OK) == FS_OK);
  CHECK(fs_moe_streamer_is_resident(fx.s, 6u) == 1);

  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.deferred_recycles == 1u);
  CHECK(st.slot_recycles == 1u);
  CHECK(st.io_retirements == 2u);
  CHECK(st.pending_retire_slots == 0u);

  fx.close_all();
  std::printf("[PASS] test_cancel_defers_recycle_until_io_retires\n");
  return true;
}

/* 4. Exact single retirement of every I/O and accelerator token. */
bool test_exact_single_retirement() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(2u, 2u));

  /* Double I/O retirement: second call (any copy) is rejected. */
  fs_slot_reservation_t res;
  fs_io_token_t         tok;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 1u, 0, &res, &tok) == FS_OK);
  const fs_io_token_t tok_copy = tok;
  fake_read(tok);
  CHECK(fs_moe_streamer_complete_io(fx.s, &tok, FS_OK) == FS_OK);
  fs_io_token_t again = tok_copy;
  CHECK(fs_moe_streamer_complete_io(fx.s, &again, FS_OK) == FS_ERR_OWNERSHIP);
  fs_io_token_t again2 = tok_copy;
  CHECK(fs_moe_streamer_retire_io(fx.s, &again2) == FS_ERR_OWNERSHIP);

  /* Two consumers on one generation: a stale copy of lease A must not be
   * able to retire lease B's reference (the pre-#18 refcount hole). */
  fs_slot_lease_t a, b;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res, &a) == FS_OK);
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res, &b) == FS_OK);
  CHECK(a.token_id != 0u && b.token_id != 0u && a.token_id != b.token_id);
  const fs_slot_lease_t a_stale = a;
  CHECK(fs_moe_streamer_release_lease(fx.s, &a, nullptr) == FS_OK);
  fs_slot_lease_t a_dup = a_stale;
  CHECK(fs_moe_streamer_release_lease(fx.s, &a_dup, nullptr) == FS_ERR_OWNERSHIP);
  /* Lease B's bytes are still protected: eviction cannot recycle yet. */
  CHECK(fs_moe_streamer_evict_expert(fx.s, 1u) == FS_OK);
  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.pending_retire_slots == 1u);
  CHECK(bytes_match(b.data_ptr, b.byte_size, 1u, SIZE_MAX));
  CHECK(fs_moe_streamer_release_lease(fx.s, &b, nullptr) == FS_OK);

  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.io_retirements == 1u);
  CHECK(st.accel_retirements == 2u);
  CHECK(st.pending_retire_slots == 0u);
  CHECK(st.active_leases == 0u);

  fx.close_all();
  std::printf("[PASS] test_exact_single_retirement\n");
  return true;
}

/* 5. Real pread engine through read_reserved publishes file bytes. */
bool test_read_reserved_real_io() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(2u, 2u));

  fs_slot_reservation_t res;
  fs_io_token_t         tok;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 11u, 0, &res, &tok) == FS_OK);
  CHECK(fs_moe_streamer_read_reserved(fx.s, &tok) == FS_OK);
  CHECK(fs_moe_streamer_complete_io(fx.s, &tok, FS_OK) == FS_OK);
  fs_slot_lease_t lease;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res, &lease) == FS_OK);
  CHECK(bytes_match(lease.data_ptr, lease.byte_size, 11u, kPayloadBytes));
  CHECK(fs_moe_streamer_release_lease(fx.s, &lease, nullptr) == FS_OK);

  /* A failed read status retires without publishing and frees the slot. */
  fs_slot_reservation_t res2;
  fs_io_token_t         tok2;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 12u, 0, &res2, &tok2) == FS_OK);
  CHECK(fs_moe_streamer_complete_io(fx.s, &tok2, FS_ERR_IO) == FS_ERR_IO);
  CHECK(fs_moe_streamer_is_resident(fx.s, 12u) == 0);
  fs_slot_lease_t none;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res2, &none) == FS_ERR_OWNERSHIP);

  fx.close_all();
  std::printf("[PASS] test_read_reserved_real_io\n");
  return true;
}

/* 6. Deterministic permutation matrix over {complete, cancel, evict,
 * retire_io}: all 24 orderings applied to one in-flight reservation. */
bool test_permutation_matrix() {
  Fixture fx;
  CHECK(fx.open_pack());

  enum Event { EV_COMPLETE = 0, EV_CANCEL = 1, EV_EVICT = 2, EV_RETIRE = 3 };
  std::array<int, 4> order = {EV_COMPLETE, EV_CANCEL, EV_EVICT, EV_RETIRE};
  uint32_t perms = 0u;
  do {
    CHECK(fx.make_streamer(1u, 1u));
    fs_slot_reservation_t res;
    fs_io_token_t         tok;
    CHECK(fs_moe_streamer_reserve_expert(fx.s, 3u, 0, &res, &tok) == FS_OK);
    fake_read(tok);
    const fs_io_token_t stale_tok = tok;

    for (int ev : order) {
      if (ev == EV_COMPLETE) {
        fs_io_token_t c = stale_tok;
        (void)fs_moe_streamer_complete_io(fx.s, &c, FS_OK);
      } else if (ev == EV_CANCEL) {
        fs_slot_reservation_t r = res;
        (void)fs_moe_streamer_cancel_reservation(fx.s, &r);
      } else if (ev == EV_EVICT) {
        (void)fs_moe_streamer_evict_expert(fx.s, 3u);
      } else {
        fs_io_token_t c = stale_tok;
        (void)fs_moe_streamer_retire_io(fx.s, &c);
      }
    }

    /* Invariants under every ordering. */
    fs_moe_stream_stats_t st;
    CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
    CHECK(st.io_retirements == 1u); /* Exactly one of complete/retire won */
    CHECK(st.pending_retire_slots == 0u);
    CHECK(st.active_leases == 0u);
    bool expect_resident = true;
    for (int ev : order) {
      if (ev == EV_COMPLETE) break;
      expect_resident = false; /* cancel/evict/retire before complete discards */
      break;
    }
    /* A cancel/evict after a successful publish also retires the slot. */
    if (expect_resident) {
      for (int ev : order) {
        if (ev == EV_CANCEL || ev == EV_EVICT) expect_resident = false;
      }
    }
    CHECK((fs_moe_streamer_is_resident(fx.s, 3u) == 1) == expect_resident);
    if (expect_resident) {
      fs_slot_reservation_t hit;
      fs_io_token_t         no_io;
      CHECK(fs_moe_streamer_reserve_expert(fx.s, 3u, 0, &hit, &no_io) == FS_OK);
      CHECK(hit.needs_io == 0 && no_io.token_id == 0u);
      fs_slot_lease_t lease;
      CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &hit, &lease) == FS_OK);
      CHECK(bytes_match(lease.data_ptr, lease.byte_size, 3u, SIZE_MAX));
      CHECK(fs_moe_streamer_release_lease(fx.s, &lease, nullptr) == FS_OK);
    }

    /* The slot is reusable, and the stale generation can never publish
     * into the new generation's leased bytes. */
    fs_slot_reservation_t res5;
    CHECK(publish_fake(fx, 5u, &res5));
    fs_slot_lease_t lease5;
    CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &res5, &lease5) == FS_OK);
    const uint64_t sum5 = checksum(lease5.data_ptr, lease5.byte_size);
    fs_io_token_t dup = stale_tok;
    CHECK(fs_moe_streamer_complete_io(fx.s, &dup, FS_OK) == FS_ERR_OWNERSHIP);
    CHECK(checksum(lease5.data_ptr, lease5.byte_size) == sum5);
    CHECK(fs_moe_streamer_release_lease(fx.s, &lease5, nullptr) == FS_OK);

    fx.close_streamer();
    ++perms;
  } while (std::next_permutation(order.begin(), order.end()));
  CHECK(perms == 24u);

  fx.close_all();
  std::printf("[PASS] test_permutation_matrix (24 orderings)\n");
  return true;
}

/* 7. Concurrent stress: synchronous acquires racing cancellations/evictions.
 * Leased bytes must stay byte-identical for the whole lease, every acquire
 * must retire exactly once, and no reference may leak. */
bool test_concurrent_stress() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(8u, 8u));

  std::atomic<uint64_t> acquires_ok{0u};
  std::atomic<int>      failures{0};
  auto worker = [&](uint32_t tid) {
    for (uint32_t i = 0; i < 150u; ++i) {
      const uint32_t eid = (tid * 7u + i * 3u) % kNumExperts;
      fs_slot_lease_t lease;
      const fs_status_t rc = fs_moe_streamer_acquire_expert(fx.s, eid, 0, &lease);
      if (rc == FS_ERR_BUSY || rc == FS_ERR_OWNERSHIP) continue; /* raced cancel/evict */
      if (rc != FS_OK) { failures++; continue; }
      /* Fake consumer: leased bytes are the expert's file payload and do
       * not mutate for the duration of the lease. */
      const uint64_t s1 = checksum(lease.data_ptr, lease.byte_size);
      if (!bytes_match(lease.data_ptr, lease.byte_size, eid, kPayloadBytes)) failures++;
      if (checksum(lease.data_ptr, lease.byte_size) != s1) failures++;
      acquires_ok++;
      if (fs_moe_streamer_release_lease(fx.s, &lease, nullptr) != FS_OK) failures++;
    }
  };
  auto evictor = [&](uint32_t tid) {
    for (uint32_t i = 0; i < 150u; ++i) {
      (void)fs_moe_streamer_evict_expert(fx.s, (tid * 5u + i) % kNumExperts);
    }
  };

  std::vector<std::thread> threads;
  for (uint32_t t = 0; t < 6u; ++t) threads.emplace_back(worker, t);
  for (uint32_t t = 0; t < 2u; ++t) threads.emplace_back(evictor, t);
  for (auto& th : threads) th.join();

  CHECK(failures.load() == 0);
  CHECK(acquires_ok.load() > 0u);
  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.active_leases == 0u);
  CHECK(st.pending_retire_slots == 0u);
  CHECK(st.accel_retirements == acquires_ok.load()); /* exact single retirement */
  CHECK(st.io_retirements == st.cache_misses);       /* no leaked I/O token */

  fx.close_all();
  std::printf("[PASS] test_concurrent_stress (acquires=%llu)\n",
              static_cast<unsigned long long>(acquires_ok.load()));
  return true;
}

/* 8. Generation/token monotonicity + stale-handle rejection across many
 * recycles (wraparound-shaped stress: generations must strictly advance,
 * never hit 0, and early handles must never validate against a later cycle). */
bool test_generation_monotonicity() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(1u, 1u));

  fs_slot_reservation_t first;
  {
    fs_io_token_t tok;
    CHECK(fs_moe_streamer_reserve_expert(fx.s, 0u, 0, &first, &tok) == FS_OK);
    fake_read(tok);
    CHECK(fs_moe_streamer_complete_io(fx.s, &tok, FS_OK) == FS_OK);
  }
  const uint64_t first_gen = first.generation;
  CHECK(first_gen != 0u);

  uint64_t prev_gen = first_gen;
  uint64_t prev_tok = 0u;
  for (uint32_t i = 0; i < 2000u; ++i) {
    const uint32_t eid = (i % kNumExperts);
    /* Evict the expert about to be reserved so every round forces a fresh
     * miss + generation bump (a hit would keep the first handle live). */
    (void)fs_moe_streamer_evict_expert(fx.s, eid);
    fs_slot_reservation_t res;
    fs_io_token_t         tok;
    if (fs_moe_streamer_reserve_expert(fx.s, eid, 0, &res, &tok) != FS_OK) {
      continue; /* Evicted expert may still be draining; not a failure */
    }
    CHECK(res.generation != 0u);
    if (res.needs_io) {
      /* Misses always bump the slot generation and mint a fresh token. */
      CHECK(res.generation > prev_gen);
      prev_gen = res.generation;
      CHECK(tok.token_id != 0u);
      CHECK(tok.token_id > prev_tok || prev_tok == 0u);
      prev_tok = tok.token_id;
      fake_read(tok);
      CHECK(fs_moe_streamer_complete_io(fx.s, &tok, FS_OK) == FS_OK);
    } else {
      /* Hits name the current generation without bumping it. */
      CHECK(res.generation == prev_gen);
    }
    /* Stale first-generation lease must never attach. */
    fs_slot_lease_t stale;
    CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &first, &stale) == FS_ERR_OWNERSHIP);
  }
  fx.close_all();
  std::printf("[PASS] test_generation_monotonicity\n");
  return true;
}

/* 9. Invalid slot IDs / garbage handles fail closed without crashing. */
bool test_invalid_handles() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(2u, 2u));

  fs_slot_reservation_t res;
  fs_io_token_t         tok;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 2u, 0, &res, &tok) == FS_OK);
  fake_read(tok);
  CHECK(fs_moe_streamer_complete_io(fx.s, &tok, FS_OK) == FS_OK);

  /* Out-of-range slot indices on every handle-taking API. */
  fs_slot_reservation_t bad_res = res;
  bad_res.slot_idx = 0xFFFFFFFFu;
  fs_slot_lease_t bad_lease;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &bad_res, &bad_lease) == FS_ERR_OWNERSHIP);
  fs_slot_reservation_t bad_cancel = res;
  bad_cancel.slot_idx = 0xFFFFFFFFu;
  CHECK(fs_moe_streamer_cancel_reservation(fx.s, &bad_cancel) == FS_ERR_OWNERSHIP);

  fs_io_token_t bad_tok;
  std::memset(&bad_tok, 0, sizeof(bad_tok));
  bad_tok.slot_idx = 0xFFFFFFFFu;
  bad_tok.token_id = 999999u;
  bad_tok.generation = 1u;
  CHECK(fs_moe_streamer_complete_io(fx.s, &bad_tok, FS_OK) == FS_ERR_OWNERSHIP);
  fs_io_token_t bad_retire = bad_tok;
  CHECK(fs_moe_streamer_retire_io(fx.s, &bad_retire) == FS_ERR_OWNERSHIP);
  CHECK(fs_moe_streamer_read_reserved(fx.s, &bad_tok) == FS_ERR_INVALID_ARG);

  fs_slot_lease_t bad_rel;
  std::memset(&bad_rel, 0, sizeof(bad_rel));
  bad_rel.slot_idx = 0xFFFFFFFEu;
  bad_rel.generation = 1u;
  bad_rel.token_id = 1u;
  CHECK(fs_moe_streamer_release_lease(fx.s, &bad_rel, nullptr) == FS_ERR_OWNERSHIP);

  /* Zero-generation / zero-token handles. */
  fs_slot_reservation_t zero_res;
  std::memset(&zero_res, 0, sizeof(zero_res));
  CHECK(fs_moe_streamer_cancel_reservation(fx.s, &zero_res) == FS_ERR_OWNERSHIP);
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &zero_res, &bad_lease) == FS_ERR_OWNERSHIP);
  fs_io_token_t zero_tok;
  std::memset(&zero_tok, 0, sizeof(zero_tok));
  CHECK(fs_moe_streamer_complete_io(fx.s, &zero_tok, FS_OK) == FS_ERR_OWNERSHIP);
  CHECK(fs_moe_streamer_retire_io(fx.s, &zero_tok) == FS_ERR_OWNERSHIP);

  /* Out-of-range expert IDs. */
  fs_slot_reservation_t r2;
  fs_io_token_t         t2;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, kNumExperts, 0, &r2, &t2) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 0xFFFFFFFFu, 0, &r2, &t2) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_evict_expert(fx.s, kNumExperts) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_evict_expert(fx.s, 0xFFFFFFFFu) == FS_ERR_INVALID_ARG);
  CHECK(fs_moe_streamer_is_resident(fx.s, kNumExperts) == 0);

  /* Mutated expert_id on a live token must not publish wrong bytes. */
  fs_slot_reservation_t res3;
  fs_io_token_t         tok3;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 4u, 0, &res3, &tok3) == FS_OK);
  const fs_io_token_t good = tok3;
  fake_read(tok3);
  tok3.expert_id = 6u; /* Forge: token_id still live, expert mismatched */
  CHECK(fs_moe_streamer_complete_io(fx.s, &tok3, FS_OK) == FS_ERR_OWNERSHIP);
  CHECK(fs_moe_streamer_is_resident(fx.s, 4u) == 0);
  CHECK(fs_moe_streamer_is_resident(fx.s, 6u) == 0);
  /* Forged expert on read is likewise rejected (token already retired). */
  fs_io_token_t forged = good;
  forged.expert_id = 6u;
  CHECK(fs_moe_streamer_read_reserved(fx.s, &forged) == FS_ERR_OWNERSHIP);

  fx.close_all();
  std::printf("[PASS] test_invalid_handles\n");
  return true;
}

/* 10. Max-capacity saturation: every slot leased/loading blocks new misses. */
bool test_capacity_saturation() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(2u, 2u));

  /* Fill both committed slots with live consumer leases. */
  fs_slot_reservation_t r1, r2;
  fs_io_token_t         t1, t2;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 0u, 0, &r1, &t1) == FS_OK);
  fake_read(t1);
  CHECK(fs_moe_streamer_complete_io(fx.s, &t1, FS_OK) == FS_OK);
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 1u, 0, &r2, &t2) == FS_OK);
  fake_read(t2);
  CHECK(fs_moe_streamer_complete_io(fx.s, &t2, FS_OK) == FS_OK);
  fs_slot_lease_t l1, l2;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &r1, &l1) == FS_OK);
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &r2, &l2) == FS_OK);

  /* A third distinct expert cannot reserve: no recyclable victim. */
  fs_slot_reservation_t r3;
  fs_io_token_t         t3;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 2u, 0, &r3, &t3) == FS_ERR_BUSY);
  /* But hits on the leased experts still reserve (needs_io = 0). */
  fs_slot_reservation_t hit;
  fs_io_token_t         no_io;
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 0u, 0, &hit, &no_io) == FS_OK);
  CHECK(hit.needs_io == 0 && no_io.token_id == 0u);

  /* Release one lease + evict: saturation lifts. */
  CHECK(fs_moe_streamer_release_lease(fx.s, &l1, nullptr) == FS_OK);
  CHECK(fs_moe_streamer_evict_expert(fx.s, 0u) == FS_OK);
  CHECK(fs_moe_streamer_reserve_expert(fx.s, 2u, 0, &r3, &t3) == FS_OK);
  fake_read(t3);
  CHECK(fs_moe_streamer_complete_io(fx.s, &t3, FS_OK) == FS_OK);
  fs_slot_lease_t l3;
  CHECK(fs_moe_streamer_acquire_accel_lease(fx.s, &r3, &l3) == FS_OK);
  CHECK(bytes_match(l3.data_ptr, l3.byte_size, 2u, SIZE_MAX));
  CHECK(fs_moe_streamer_release_lease(fx.s, &l2, nullptr) == FS_OK);
  CHECK(fs_moe_streamer_release_lease(fx.s, &l3, nullptr) == FS_OK);

  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.active_leases == 0u);
  CHECK(st.pending_retire_slots == 0u);

  fx.close_all();
  std::printf("[PASS] test_capacity_saturation\n");
  return true;
}

/* 11. Concurrent read+complete/retire on ONE live token: exactly one wins,
 * the other fails closed (BUSY while the read is in flight, OWNERSHIP after
 * retirement). No staging memcpy may race a read; no token retires twice. */
bool test_concurrent_read_complete_race() {
  Fixture fx;
  CHECK(fx.open_pack());
  CHECK(fx.make_streamer(2u, 2u));

  for (uint32_t round = 0u; round < 40u; ++round) {
    fs_slot_reservation_t res;
    fs_io_token_t         tok;
    const uint32_t        eid = round % kNumExperts;
    CHECK(fs_moe_streamer_reserve_expert(fx.s, eid, 0, &res, &tok) == FS_OK);
    if (!res.needs_io) {
      (void)fs_moe_streamer_evict_expert(fx.s, eid);
      (void)fs_moe_streamer_cancel_reservation(fx.s, &res);
      continue;
    }
    std::atomic<int>    read_rc{FS_ERR_BUSY};
    std::atomic<int>    complete_rc{-999};
    std::atomic<int>    retired{0};
    const fs_io_token_t racer_tok = tok;
    std::thread reader([&]() {
      const fs_status_t rc = fs_moe_streamer_read_reserved(fx.s, &tok);
      read_rc.store(static_cast<int>(rc));
      /* The reader finishes its read; completion may proceed afterwards. */
      const fs_status_t crc = fs_moe_streamer_complete_io(fx.s, &tok, rc);
      complete_rc.store(static_cast<int>(crc));
      if (crc == FS_OK) retired.fetch_add(1);
    });
    /* Racer: attempt early retire without waiting for the read. Whichever
     * side wins, the token retires exactly once: racer OK XOR read+complete
     * OK. Scheduling decides which; this test only asserts the invariant. */
    fs_io_token_t racer = racer_tok;
    const fs_status_t early = fs_moe_streamer_retire_io(fx.s, &racer);
    reader.join();
    const int rrc = read_rc.load();
    const int crc = complete_rc.load();
    CHECK(early == FS_OK || early == FS_ERR_BUSY || early == FS_ERR_OWNERSHIP);
    if (early == FS_OK) {
      /* Racer retired first: the reader's complete can no longer retire.
       * The read itself is either rejected (retire before read) or succeeded
       * (retire between read and complete) -- both are safe orderings. */
      CHECK(rrc == FS_OK || rrc == FS_ERR_OWNERSHIP);
      CHECK(crc == FS_ERR_OWNERSHIP);
      CHECK(retired.load() == 0);
      retired.fetch_add(1);
    } else {
      /* Read won (or is in flight): the read ran and its complete retired. */
      CHECK(rrc == FS_OK);
      CHECK(crc == FS_OK);
      CHECK(retired.load() == 1);
    }
    /* Token retired exactly once overall. */
    CHECK(retired.load() == 1);
    fs_slot_lease_t l;
    if (fs_moe_streamer_acquire_accel_lease(fx.s, &res, &l) == FS_OK) {
      CHECK(bytes_match(l.data_ptr, l.byte_size, eid, kPayloadBytes));
      CHECK(fs_moe_streamer_release_lease(fx.s, &l, nullptr) == FS_OK);
    }
    (void)fs_moe_streamer_evict_expert(fx.s, eid);
  }

  fs_moe_stream_stats_t st;
  CHECK(fs_moe_streamer_get_stats(fx.s, &st) == FS_OK);
  CHECK(st.active_leases == 0u);
  CHECK(st.pending_retire_slots == 0u);

  fx.close_all();
  std::printf("[PASS] test_concurrent_read_complete_race\n");
  return true;
}

} /* namespace */

int main() {
  if (!test_stale_completion_never_publishes()) return 1;
  if (!test_evict_defers_recycle_until_consumer_retires()) return 1;
  if (!test_cancel_defers_recycle_until_io_retires()) return 1;
  if (!test_exact_single_retirement()) return 1;
  if (!test_read_reserved_real_io()) return 1;
  if (!test_permutation_matrix()) return 1;
  if (!test_concurrent_stress()) return 1;
  if (!test_generation_monotonicity()) return 1;
  if (!test_invalid_handles()) return 1;
  if (!test_capacity_saturation()) return 1;
  if (!test_concurrent_read_complete_race()) return 1;
  std::printf("All 11 generation-safe slot retirement test suites PASSED.\n");
  return 0;
}
