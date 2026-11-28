/*
 * Interleaved METH-06 MoE Flash-Streaming I/O Microbenchmark (local/loopback/NVMe).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Packs a realistic per-layer .fspack shard (configurable expert count & stride,
 * default 80 experts x 4.113 MiB matching PocketCoder-17B-A3B from Phase A),
 * replays a deterministic Zipf-skewed MoE routing trace, and measures interleaved
 * A-B-B-A throughput across:
 *   - 16 / 24 / 32 LFU slots/layer
 *   - QD/threads = 1 vs 4 (bounded parallel pread / Linux io_uring)
 *   - Non-overlapped vs Coarse 2-barrier overlapped shared-MLP + hit-first DSpark
 */
#include "fs_moe_stream.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

uint64_t bench_now_us() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

uint64_t xorshift64(uint64_t* state) {
  uint64_t x = *state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  *state = x;
  return x;
}

/* Generates Zipf-skewed top-8 routing trace matching Phase A (~72%/81%/87% LFU hits at 16/24/32). */
std::vector<uint32_t> make_skewed_trace(uint32_t n_steps, uint32_t n_experts, uint32_t top_k) {
  std::vector<double> cdf(n_experts, 0.0);
  double              sum = 0.0;
  for (uint32_t i = 0; i < n_experts; ++i) {
    sum += 1.0 / std::pow(static_cast<double>(i + 1u), 1.15);
    cdf[i] = sum;
  }
  for (double& v : cdf) v /= sum;

  uint64_t              rng = 0x20261128A3B80ULL;
  std::vector<uint32_t> trace(static_cast<size_t>(n_steps) * top_k);
  for (uint32_t s = 0; s < n_steps; ++s) {
    uint32_t picked = 0u;
    while (picked < top_k) {
      const double u   = static_cast<double>(xorshift64(&rng) & 0xFFFFFFu) / 16777216.0;
      uint32_t     eid = static_cast<uint32_t>(
          std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
      if (eid >= n_experts) eid = n_experts - 1u;
      bool dup = false;
      for (uint32_t j = 0; j < picked; ++j) {
        if (trace[s * top_k + j] == eid) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        trace[s * top_k + picked++] = eid;
      }
    }
  }
  return trace;
}

struct BenchRunResult {
  double   hit_rate_pct;
  double   elapsed_ms;
  double   eff_gb_s;
  double   p50_us;
  double   p99_us;
  uint64_t bytes_read;
  uint64_t overlap_saved_us;
  int      io_mode;
};

BenchRunResult run_stream_config(const fs_fspack_file_t*    pack,
                                 const std::vector<uint32_t>& trace,
                                 uint32_t                   n_steps,
                                 uint32_t                   top_k,
                                 uint32_t                   slot_count,
                                 uint32_t                   io_threads,
                                 uint32_t                   k_tokens,
                                 int                        simulate_shared_mlp_us,
                                 fs_io_backend_mode_t       io_mode) {
  fs_moe_stream_config_t cfg = fs_moe_stream_config_default();
  cfg.slot_count             = slot_count;
  cfg.io_threads             = io_threads;
  cfg.queue_depth            = io_threads;
  cfg.io_mode                = io_mode;

  fs_moe_streamer_t* s = nullptr;
  if (fs_moe_streamer_create(pack, &cfg, &s) != FS_OK) {
    std::fprintf(stderr, "Failed to create streamer\n");
    std::exit(2);
  }

  struct DummyCtx {
    int      shared_us;
    uint64_t checksum;
  } dctx{simulate_shared_mlp_us, 0u};

  auto shared_cb = [](void* ud) -> fs_status_t {
    auto* c = static_cast<DummyCtx*>(ud);
    if (c->shared_us > 0) {
      const uint64_t t0 = bench_now_us();
      while (bench_now_us() - t0 < static_cast<uint64_t>(c->shared_us)) {
        c->checksum += 1u;
      }
    }
    return FS_OK;
  };

  auto expert_cb = [](const fs_dspark_union_entry_t*,
                      const fs_slot_lease_t* lease,
                      void*                  ud) -> fs_status_t {
    auto* c = static_cast<DummyCtx*>(ud);
    const auto* p = static_cast<const uint8_t*>(lease->data_ptr);
    c->checksum += p[0] + p[lease->byte_size - 1u];
    return FS_OK;
  };

  std::vector<uint64_t> step_lat_us;
  const uint64_t        t_start = bench_now_us();
  for (uint32_t step = 0; step + k_tokens <= n_steps; step += k_tokens) {
    fs_dspark_layer_plan_t plan;
    fs_moe_plan_dspark_union(s, trace.data() + step * top_k, k_tokens, top_k, &plan);
    const uint64_t s0 = bench_now_us();
    fs_moe_execute_layer_overlap(s, &plan, 0,
                                 simulate_shared_mlp_us > 0 ? shared_cb : nullptr,
                                 expert_cb, &dctx);
    const uint64_t s1 = bench_now_us();
    step_lat_us.push_back((s1 >= s0) ? (s1 - s0) : 0u);
  }
  const uint64_t t_end = bench_now_us();

  fs_moe_stream_stats_t st;
  fs_moe_streamer_get_stats(s, &st);
  fs_moe_streamer_destroy(s);

  std::sort(step_lat_us.begin(), step_lat_us.end());
  const double elapsed_ms = static_cast<double>(t_end - t_start) / 1000.0;
  const double hit_pct    = st.total_requests > 0u
                                ? (100.0 * static_cast<double>(st.cache_hits) /
                                   static_cast<double>(st.total_requests))
                                : 0.0;
  const double eff_gbs    = (st.io_wait_us > 0u)
                                ? (static_cast<double>(st.bytes_read) /
                                   (static_cast<double>(st.io_wait_us) * 1e3))
                                : 0.0;

  BenchRunResult res;
  res.hit_rate_pct     = hit_pct;
  res.elapsed_ms       = elapsed_ms;
  res.eff_gb_s         = eff_gbs;
  res.p50_us           = step_lat_us.empty() ? 0.0 : static_cast<double>(step_lat_us[step_lat_us.size() / 2u]);
  res.p99_us           = step_lat_us.empty() ? 0.0 : static_cast<double>(step_lat_us[(step_lat_us.size() * 99u) / 100u]);
  res.bytes_read       = st.bytes_read;
  res.overlap_saved_us = st.overlap_saved_us;
  res.io_mode          = static_cast<int>(st.active_io_mode);
  return res;
}

} /* namespace */

int main(int argc, char** argv) {
  uint32_t n_experts  = 80u;
  uint32_t expert_kib = 256u; /* Fast default for CI; pass --expert-kib 4212 for full 4.113 MiB */
  uint32_t n_steps    = 120u;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
      n_experts = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--expert-kib") == 0 && i + 1 < argc) {
      expert_kib = static_cast<uint32_t>(std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
      n_steps = static_cast<uint32_t>(std::atoi(argv[++i]));
    }
  }

  const std::string path = std::string("/tmp/fs_moe_bench_") + std::to_string(getpid()) + ".fspack";
  const uint64_t    sub_bytes = static_cast<uint64_t>(expert_kib) * 1024ULL;

  fs_fspack_subtensor_desc_t sub;
  std::memset(&sub, 0, sizeof(sub));
  std::snprintf(sub.name, sizeof(sub.name), "packed_expert_blob");
  sub.role      = FS_SUBTENSOR_GATE_UP;
  sub.byte_size = sub_bytes;

  fs_fspack_pack_spec_t spec;
  std::memset(&spec, 0, sizeof(spec));
  spec.layer_idx       = 0u;
  spec.num_experts     = n_experts;
  spec.subtensor_align = 16u;
  spec.page_align      = 4096u;
  spec.num_subtensors  = 1u;
  spec.subtensors      = &sub;

  auto fill_cb = [](uint32_t eid, uint32_t, void* dst, size_t len, void*) -> fs_status_t {
    std::memset(dst, static_cast<int>((eid + 1u) & 0xFFu), len);
    return FS_OK;
  };

  fs_fspack_header_t hdr;
  if (fs_fspack_pack_layer(path.c_str(), &spec, fill_cb, nullptr, &hdr) != FS_OK) {
    std::fprintf(stderr, "Failed to pack benchmark .fspack\n");
    return 1;
  }

  fs_fspack_file_t* pack = nullptr;
  if (fs_fspack_open(path.c_str(), &pack) != FS_OK) {
    unlink(path.c_str());
    return 1;
  }

  const auto trace = make_skewed_trace(n_steps, n_experts, 8u);
  std::printf("=== freesched_moe_bench (METH-06 interleaved A-B-B-A) ===\n");
  std::printf("  shard: %u experts x %.2f MiB = %.1f MiB, steps=%u, top_k=8\n",
              n_experts, static_cast<double>(hdr.expert_stride) / 1048576.0,
              static_cast<double>(hdr.total_file_bytes) / 1048576.0, n_steps);

  /* Interleaved A-B-B-A across 16 / 24 / 32 slots: identical 150 us shared-MLP work, QD=1 vs QD=4 */
  const uint32_t slot_profiles[3] = {16u, 24u, 32u};
  for (uint32_t slots : slot_profiles) {
    const auto a1 = run_stream_config(pack, trace, n_steps, 8u, slots, 1u, 1u, 150, FS_IO_PREAD_BUFFERED);
    const auto b1 = run_stream_config(pack, trace, n_steps, 8u, slots, 4u, 1u, 150, FS_IO_URING_BUFFERED);
    const auto b2 = run_stream_config(pack, trace, n_steps, 8u, slots, 4u, 1u, 150, FS_IO_URING_BUFFERED);
    const auto a2 = run_stream_config(pack, trace, n_steps, 8u, slots, 1u, 1u, 150, FS_IO_PREAD_BUFFERED);

    const double a_ms = 0.5 * (a1.elapsed_ms + a2.elapsed_ms);
    const double b_ms = 0.5 * (b1.elapsed_ms + b2.elapsed_ms);
    const double b_gb = 0.5 * (b1.eff_gb_s + b2.eff_gb_s);
    const double b_p99 = 0.5 * (b1.p99_us + b2.p99_us);
    std::printf("  slots=%2u | LFU hit=%5.1f%% | QD1=%6.2f ms | QD4+overlap=%6.2f ms | io_bw=%5.2f GB/s | p99=%6.0f us | overlap_saved=%llu us | io_mode=%d\n",
                slots, b1.hit_rate_pct, a_ms, b_ms, b_gb, b_p99,
                static_cast<unsigned long long>(b1.overlap_saved_us), b1.io_mode);
  }

  /* DSpark k=1 vs k=4 batched verification sweep at 24 slots */
  for (uint32_t k : {1u, 2u, 4u, 6u}) {
    const auto d = run_stream_config(pack, trace, n_steps, 8u, 24u, 4u, k, 150, FS_IO_URING_BUFFERED);
    std::printf("  DSpark k=%u @ 24 slots | read=%6.1f MiB | %.2f MiB/tok | wall=%6.2f ms | p50=%5.0f us | p99=%6.0f us\n",
                k, static_cast<double>(d.bytes_read) / 1048576.0,
                (static_cast<double>(d.bytes_read) / 1048576.0) / static_cast<double>(n_steps),
                d.elapsed_ms, d.p50_us, d.p99_us);
  }

  fs_fspack_close(pack);
  unlink(path.c_str());
  return 0;
}
