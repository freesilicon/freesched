/*
 * fs_coherency_sweep - Clean-room 4 KiB - 64 MiB DMA-BUF Coherency & IOVA Pinning Sweep
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Sweeps power-of-two buffer sizes (default 4 KiB..64 MiB) across coherency
 * policies (DEVICE_ONLY, COHERENT, CACHED_SYNC) with upfront IOVA pool pinning
 * and active hot-loop guards:
 *   - Asserts hot_loop_map_count == 0 && hot_loop_unmap_count == 0.
 *   - Asserts DEVICE_ONLY and COHERENT emit 0 DMA_BUF_IOCTL_SYNC calls.
 *   - Asserts CACHED_SYNC emits explicit START/END brackets around CPU touches.
 *   - Verifies 64-bit FNV-1a payload checksums (0 mismatches) at every size.
 *   - Supports deterministic --mock mode (CI/host) and --live Linux/Android
 *     DMA-BUF mode targeting released Pixel 10 (laguna).
 */
#include "freesched.h"
#include "fs_iova_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint64_t now_ns() {
  const auto t = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}

/* Deterministic 64-bit FNV-1a payload checksum over sampled 64-bit words + tail. */
uint64_t payload_checksum(const uint8_t* data, size_t bytes) {
  uint64_t h = 14695981039346656037ULL;
  const size_t nwords = bytes / sizeof(uint64_t);
  const auto* words = reinterpret_cast<const uint64_t*>(data);
  /* Stride keeps 64 MiB mock sweeps fast while touching every 4 KiB page + edges. */
  const size_t stride = (bytes <= 256u * 1024u) ? 1u : 512u;
  for (size_t i = 0u; i < nwords; i += stride) {
    h ^= words[i];
    h *= 1099511628211ULL;
  }
  if (nwords > 0u) {
    h ^= words[nwords - 1u];
    h *= 1099511628211ULL;
  }
  for (size_t i = nwords * sizeof(uint64_t); i < bytes; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t fill_deterministic_pattern(uint8_t* data, size_t bytes, uint64_t seed) {
  const size_t nwords = bytes / sizeof(uint64_t);
  auto* words = reinterpret_cast<uint64_t*>(data);
  const size_t stride = (bytes <= 256u * 1024u) ? 1u : 512u;
  for (size_t i = 0u; i < nwords; i += stride) {
    words[i] = seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 0xA5A5A5A55A5A5A5AULL);
  }
  if (nwords > 0u) {
    words[nwords - 1u] = seed ^ 0xD1B54A32D192ED03ULL;
  }
  for (size_t i = nwords * sizeof(uint64_t); i < bytes; ++i) {
    data[i] = static_cast<uint8_t>((seed + i) & 0xFFu);
  }
  return payload_checksum(data, bytes);
}

struct SweepPoint {
  size_t                bytes;
  fs_coherency_policy_t policy;
  double                min_us;
  double                p50_us;
  double                p95_us;
  double                max_us;
  double                eff_gbps;
  uint64_t              dma_sync_calls;
  uint64_t              upfront_pins;
  uint64_t              hot_loop_maps;
  uint64_t              hot_loop_unmaps;
  uint64_t              checksum_mismatches;
  fs_buf_backing_t      backing;
  int                   pass;
};

void print_usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage: %s [options]\n"
               "  --mock                      Force deterministic host mock mode (default)\n"
               "  --live                      Attempt live Linux/Android DMA-BUF heap allocation\n"
               "  --heap <path>               DMA-BUF heap path (default: /dev/dma_heap/system)\n"
               "  --profile <laguna|host_mock> Hardware profile (default: laguna)\n"
               "  --policy <device_only|coherent|cached_sync|all> (default: all)\n"
               "  --min-kib <n>               Start buffer size in KiB (default: 4)\n"
               "  --max-kib <n>               Max buffer size in KiB (default: 65536 = 64 MiB)\n"
               "  --warmup <n>                Warmup iterations per point (default: 2)\n"
               "  --iters <n>                 Timed iterations per point (default: 8)\n"
               "  --json                      Emit JSON report\n",
               argv0);
}

bool run_sweep_point(fs_context_t*         ctx,
                     size_t                bytes,
                     fs_coherency_policy_t policy,
                     uint32_t              warmup,
                     uint32_t              iters,
                     SweepPoint*           out) {
  std::memset(out, 0, sizeof(*out));
  out->bytes  = bytes;
  out->policy = policy;

  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.slot_count            = 2u;
  pcfg.slot_bytes            = bytes;
  pcfg.initial_owner         = FS_DEV_GPU_VK;
  pcfg.coherency_policy      = policy;
  pcfg.cacheability =
      (policy == FS_COHERENCY_POLICY_COHERENT) ? FS_CACHE_COHERENT : FS_CACHE_CACHED;
  pcfg.buf_flags = 0u; /* Avoid redundant zeroing on 64 MiB sweep buffers */
  if (policy == FS_COHERENCY_POLICY_DEVICE_ONLY) {
    pcfg.pin_dev_mask = (1u << static_cast<uint32_t>(FS_DEV_GPU_VK)) |
                        (1u << static_cast<uint32_t>(FS_DEV_TPU));
  } else {
    pcfg.pin_dev_mask = (1u << static_cast<uint32_t>(FS_DEV_GPU_VK)) |
                        (1u << static_cast<uint32_t>(FS_DEV_TPU)) |
                        (1u << static_cast<uint32_t>(FS_DEV_CPU_NEON));
  }

  fs_iova_pool_t* pool = nullptr;
  if (fs_iova_pool_create(ctx, &pcfg, &pool) != FS_OK || !pool) {
    return false;
  }

  fs_dmabuf_t* buf0 = fs_iova_pool_slot_buffer(pool, 0u);
  if (!buf0 || !buf0->host_ptr) {
    (void)fs_iova_pool_destroy(pool);
    return false;
  }
  out->backing = buf0->backing;

  /* Seed initial payload before entering hot loop (only bracket CPU sync if non-DEVICE_ONLY). */
  uint64_t expected_cksum = 0u;
  if (policy == FS_COHERENCY_POLICY_CACHED_SYNC) {
    if (fs_buffer_cpu_sync_begin(ctx, buf0, FS_DMA_SYNC_WRITE) != FS_OK) {
      (void)fs_iova_pool_destroy(pool);
      return false;
    }
    expected_cksum = fill_deterministic_pattern(static_cast<uint8_t*>(buf0->host_ptr), bytes, 0x101u);
    if (fs_buffer_cpu_sync_end(ctx, buf0, FS_DMA_SYNC_WRITE) != FS_OK) {
      (void)fs_iova_pool_destroy(pool);
      return false;
    }
  } else {
    expected_cksum = fill_deterministic_pattern(static_cast<uint8_t*>(buf0->host_ptr), bytes, 0x101u);
  }

  const uint64_t sync_before = buf0->dma_sync_count;
  if (fs_iova_pool_enter_hot_loop(pool) != FS_OK) {
    (void)fs_iova_pool_destroy(pool);
    return false;
  }

  std::vector<double> samples_us;
  samples_us.reserve(iters);

  const uint32_t total_runs = warmup + iters;
  uint64_t mismatches = 0u;
  bool ok = true;

  for (uint32_t r = 0u; r < total_runs; ++r) {
    const uint64_t t0 = now_ns();

    /* Step 1: GPU -> TPU handoff + submission + fence retirement */
    fs_iova_submission_t sub_tpu;
    if (fs_iova_pool_submit(pool, 0u, FS_DEV_TPU, &sub_tpu) != FS_OK ||
        fs_iova_pool_signal_fence(pool, &sub_tpu, -1, FS_OK) != FS_OK) {
      ok = false;
      break;
    }

    /* Step 2: Optional CPU touch for CACHED_SYNC / COHERENT; pure TPU -> GPU for DEVICE_ONLY */
    if (policy == FS_COHERENCY_POLICY_CACHED_SYNC || policy == FS_COHERENCY_POLICY_COHERENT) {
      fs_iova_submission_t sub_cpu;
      if (fs_iova_pool_submit(pool, 0u, FS_DEV_CPU_NEON, &sub_cpu) != FS_OK) {
        ok = false;
        break;
      }
      const uint64_t got_cksum =
          payload_checksum(static_cast<const uint8_t*>(buf0->host_ptr), bytes);
      if (got_cksum != expected_cksum) {
        mismatches++;
      }
      /* Mutate payload on CPU and update checksum before handing back to GPU. */
      expected_cksum = fill_deterministic_pattern(static_cast<uint8_t*>(buf0->host_ptr), bytes,
                                                  0x101u + r + 1u);
      if (fs_iova_pool_signal_fence(pool, &sub_cpu, -1, FS_OK) != FS_OK) {
        ok = false;
        break;
      }
    }

    /* Step 3: Handoff back to GPU + fence retirement */
    fs_iova_submission_t sub_gpu;
    if (fs_iova_pool_submit(pool, 0u, FS_DEV_GPU_VK, &sub_gpu) != FS_OK ||
        fs_iova_pool_signal_fence(pool, &sub_gpu, -1, FS_OK) != FS_OK) {
      ok = false;
      break;
    }

    const uint64_t t1 = now_ns();
    if (r >= warmup) {
      samples_us.push_back(static_cast<double>(t1 >= t0 ? (t1 - t0) : 0u) / 1000.0);
    }
  }

  fs_iova_pool_stats_t pstats;
  if (fs_iova_pool_get_stats(pool, &pstats) != FS_OK) {
    ok = false;
  }

  if (fs_iova_pool_exit_hot_loop(pool) != FS_OK) {
    ok = false;
  }

  /* Post-hot-loop checksum verification for DEVICE_ONLY (read outside hot loop). */
  if (ok && policy == FS_COHERENCY_POLICY_DEVICE_ONLY) {
    const uint64_t final_cksum =
        payload_checksum(static_cast<const uint8_t*>(buf0->host_ptr), bytes);
    if (final_cksum != expected_cksum) {
      mismatches++;
    }
  }

  const uint64_t sync_delta = buf0->dma_sync_count - sync_before;
  if (fs_iova_pool_destroy(pool) != FS_OK) {
    ok = false;
  }

  if (!samples_us.empty()) {
    std::sort(samples_us.begin(), samples_us.end());
    out->min_us = samples_us.front();
    out->max_us = samples_us.back();
    out->p50_us = samples_us[samples_us.size() / 2u];
    const size_t p95_idx =
        (samples_us.size() * 95u) / 100u < samples_us.size() ? (samples_us.size() * 95u) / 100u
                                                              : samples_us.size() - 1u;
    out->p95_us   = samples_us[p95_idx];
    out->eff_gbps = (out->p50_us > 0.0)
                        ? (static_cast<double>(bytes) / (out->p50_us * 1e-6) / 1e9)
                        : 0.0;
  }

  out->dma_sync_calls      = sync_delta;
  out->upfront_pins        = pstats.upfront_pin_count;
  out->hot_loop_maps       = pstats.hot_loop_map_count;
  out->hot_loop_unmaps     = pstats.hot_loop_unmap_count;
  out->checksum_mismatches = mismatches;

  const bool sync_invariant =
      (policy == FS_COHERENCY_POLICY_DEVICE_ONLY || policy == FS_COHERENCY_POLICY_COHERENT)
          ? (sync_delta == 0u)
          : (sync_delta == static_cast<uint64_t>(total_runs) * 2u);

  out->pass = (ok && mismatches == 0u && pstats.hot_loop_map_count == 0u &&
               pstats.hot_loop_unmap_count == 0u && sync_invariant)
                  ? 1
                  : 0;
  return out->pass != 0;
}

} /* namespace */

int main(int argc, char** argv) {
  int         mock_mode   = 1;
  int         json_mode   = 0;
  size_t      min_kib     = 4u;
  size_t      max_kib     = 65536u; /* 64 MiB */
  uint32_t    warmup      = 2u;
  uint32_t    iters       = 8u;
  const char* heap_path   = "/dev/dma_heap/system";
  const char* profile_str = "laguna";
  const char* policy_str  = "all";

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--mock") == 0) {
      mock_mode = 1;
    } else if (std::strcmp(argv[i], "--live") == 0) {
      mock_mode = 0;
    } else if (std::strcmp(argv[i], "--json") == 0) {
      json_mode = 1;
    } else if (std::strcmp(argv[i], "--heap") == 0 && i + 1 < argc) {
      heap_path = argv[++i];
    } else if (std::strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
      profile_str = argv[++i];
    } else if (std::strcmp(argv[i], "--policy") == 0 && i + 1 < argc) {
      policy_str = argv[++i];
    } else if (std::strcmp(argv[i], "--min-kib") == 0 && i + 1 < argc) {
      min_kib = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--max-kib") == 0 && i + 1 < argc) {
      max_kib = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
      warmup = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return 2;
    }
  }

  if (min_kib == 0u || max_kib < min_kib || max_kib > 262144u || iters == 0u) {
    std::fprintf(stderr, "Invalid sweep range/iterations\n");
    return 2;
  }

  fs_hw_profile_t profile = FS_PROFILE_PIXEL10_LAGUNA;
  if (std::strcmp(profile_str, "host_mock") == 0) {
    profile = FS_PROFILE_HOST_MOCK;
  } else if (std::strcmp(profile_str, "laguna") == 0) {
    profile = FS_PROFILE_PIXEL10_LAGUNA;
  } else {
    std::fprintf(stderr, "Unsupported profile '%s' (expected laguna or host_mock)\n", profile_str);
    return 2;
  }

  std::vector<fs_coherency_policy_t> policies;
  if (std::strcmp(policy_str, "all") == 0) {
    policies.push_back(FS_COHERENCY_POLICY_DEVICE_ONLY);
    policies.push_back(FS_COHERENCY_POLICY_COHERENT);
    policies.push_back(FS_COHERENCY_POLICY_CACHED_SYNC);
  } else if (std::strcmp(policy_str, "device_only") == 0) {
    policies.push_back(FS_COHERENCY_POLICY_DEVICE_ONLY);
  } else if (std::strcmp(policy_str, "coherent") == 0) {
    policies.push_back(FS_COHERENCY_POLICY_COHERENT);
  } else if (std::strcmp(policy_str, "cached_sync") == 0) {
    policies.push_back(FS_COHERENCY_POLICY_CACHED_SYNC);
  } else {
    std::fprintf(stderr, "Unsupported policy '%s'\n", policy_str);
    return 2;
  }

  fs_config_t cfg   = fs_config_default();
  cfg.mock_mode     = mock_mode;
  cfg.profile       = profile;
  cfg.dma_heap_path = heap_path;

  fs_context_t* ctx = nullptr;
  if (fs_context_create(&cfg, &ctx) != FS_OK || !ctx) {
    std::fprintf(stderr, "fs_context_create failed\n");
    return 1;
  }

  std::vector<SweepPoint> results;
  bool                    all_pass = true;

  for (fs_coherency_policy_t pol : policies) {
    for (size_t kib = min_kib; kib <= max_kib; kib *= 2u) {
      SweepPoint pt;
      if (!run_sweep_point(ctx, kib * 1024u, pol, warmup, iters, &pt)) {
        all_pass = false;
      }
      results.push_back(pt);
      if (kib > max_kib / 2u) {
        break;
      }
    }
  }

  uint64_t ctx_upfront_pins = 0u, ctx_upfront_unpins = 0u;
  uint64_t ctx_hl_maps = 0u, ctx_hl_unmaps = 0u;
  uint64_t ctx_hl_map_rej = 0u, ctx_hl_unmap_rej = 0u;
  (void)fs_context_get_iova_stats(ctx, &ctx_upfront_pins, &ctx_upfront_unpins, &ctx_hl_maps,
                                  &ctx_hl_unmaps, &ctx_hl_map_rej, &ctx_hl_unmap_rej);
  if (ctx_hl_maps != 0u || ctx_hl_unmaps != 0u) {
    all_pass = false;
  }

  if (json_mode) {
    std::printf("{\n");
    std::printf("  \"profile\": \"%s\",\n", fs_profile_name(profile));
    std::printf("  \"mode\": \"%s\",\n", fs_context_is_mock(ctx) ? "mock" : "live");
    std::printf("  \"heap_path\": \"%s\",\n", heap_path);
    std::printf("  \"min_kib\": %zu,\n", min_kib);
    std::printf("  \"max_kib\": %zu,\n", max_kib);
    std::printf("  \"warmup\": %u,\n", warmup);
    std::printf("  \"iters\": %u,\n", iters);
    std::printf("  \"hot_loop_map_count\": %llu,\n", static_cast<unsigned long long>(ctx_hl_maps));
    std::printf("  \"hot_loop_unmap_count\": %llu,\n",
                static_cast<unsigned long long>(ctx_hl_unmaps));
    std::printf("  \"upfront_pin_count\": %llu,\n",
                static_cast<unsigned long long>(ctx_upfront_pins));
    std::printf("  \"upfront_unpin_count\": %llu,\n",
                static_cast<unsigned long long>(ctx_upfront_unpins));
    std::printf("  \"points\": [\n");
    for (size_t i = 0u; i < results.size(); ++i) {
      const SweepPoint& p = results[i];
      std::printf(
          "    {\"size_kib\": %zu, \"bytes\": %zu, \"policy\": \"%s\", \"p50_us\": %.3f, "
          "\"p95_us\": %.3f, \"min_us\": %.3f, \"max_us\": %.3f, \"eff_gbps\": %.3f, "
          "\"dma_sync_calls\": %llu, \"hot_loop_maps\": %llu, \"hot_loop_unmaps\": %llu, "
          "\"checksum_mismatches\": %llu, \"pass\": %s}%s\n",
          p.bytes / 1024u, p.bytes, fs_coherency_policy_name(p.policy), p.p50_us, p.p95_us,
          p.min_us, p.max_us, p.eff_gbps, static_cast<unsigned long long>(p.dma_sync_calls),
          static_cast<unsigned long long>(p.hot_loop_maps),
          static_cast<unsigned long long>(p.hot_loop_unmaps),
          static_cast<unsigned long long>(p.checksum_mismatches), p.pass ? "true" : "false",
          (i + 1u < results.size()) ? "," : "");
    }
    std::printf("  ],\n");
    std::printf("  \"pass\": %s\n", all_pass ? "true" : "false");
    std::printf("}\n");
  } else {
    std::printf("=== fs_coherency_sweep (profile=%s mode=%s range=%zu..%zu KiB) ===\n",
                fs_profile_name(profile), fs_context_is_mock(ctx) ? "mock" : "live", min_kib,
                max_kib);
    std::printf("%-12s %9s %9s %9s %8s %7s %7s %5s\n", "policy", "size_kib", "p50_us", "p95_us",
                "eff_gbps", "syncs", "hl_maps", "pass");
    for (const SweepPoint& p : results) {
      std::printf("%-12s %9zu %9.2f %9.2f %8.2f %7llu %7llu %5s\n",
                  fs_coherency_policy_name(p.policy), p.bytes / 1024u, p.p50_us, p.p95_us,
                  p.eff_gbps, static_cast<unsigned long long>(p.dma_sync_calls),
                  static_cast<unsigned long long>(p.hot_loop_maps), p.pass ? "PASS" : "FAIL");
    }
    std::printf("totals: upfront_pins=%llu upfront_unpins=%llu hot_loop_maps=%llu "
                "hot_loop_unmaps=%llu result=%s\n",
                static_cast<unsigned long long>(ctx_upfront_pins),
                static_cast<unsigned long long>(ctx_upfront_unpins),
                static_cast<unsigned long long>(ctx_hl_maps),
                static_cast<unsigned long long>(ctx_hl_unmaps), all_pass ? "PASS" : "FAIL");
  }

  fs_context_destroy(ctx);
  return all_pass ? 0 : 1;
}
