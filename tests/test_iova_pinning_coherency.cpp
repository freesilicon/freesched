/*
 * Unit and multi-threaded race tests for upfront IOVA pool pinning,
 * fence-drain safety guards (Pinning != Synchronization), and
 * cacheability/coherency policy (Pixel 10 / laguna clean-room).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freesched.h"
#include "fs_iova_pool.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                  \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
      ++g_failures;                                                                  \
    }                                                                                \
  } while (0)

fs_context_t* make_laguna_ctx() {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;
  fs_context_t* ctx = nullptr;
  if (fs_context_create(&cfg, &ctx) != FS_OK) {
    return nullptr;
  }
  return ctx;
}

void test_uncached_hard_ban_and_opt_in() {
  fs_context_t* ctx = make_laguna_ctx();
  CHECK(ctx != nullptr);
  if (!ctx) return;

  /* Default allocation with FS_CACHE_UNCACHED MUST fail closed. */
  fs_dmabuf_t* buf = nullptr;
  CHECK(fs_buffer_alloc_with_policy(ctx, 4096u, FS_DEV_GPU_VK, 0u, FS_CACHE_UNCACHED,
                                    FS_COHERENCY_POLICY_DEVICE_ONLY, FS_ALLOC_FLAGS_NONE,
                                    &buf) == FS_ERR_UNSUPPORTED);
  CHECK(buf == nullptr);

  /* Pool creation with FS_CACHE_UNCACHED without opt-in MUST fail closed. */
  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.cacheability          = FS_CACHE_UNCACHED;
  pcfg.alloc_flags           = FS_ALLOC_FLAGS_NONE;
  fs_iova_pool_t* pool       = nullptr;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_ERR_UNSUPPORTED);
  CHECK(pool == nullptr);

  /* Explicit opt-in flag permits FS_CACHE_UNCACHED for controlled diagnostics. */
  CHECK(fs_buffer_alloc_with_policy(ctx, 4096u, FS_DEV_GPU_VK, 0u, FS_CACHE_UNCACHED,
                                    FS_COHERENCY_POLICY_DEVICE_ONLY,
                                    FS_ALLOC_ALLOW_UNCACHED_OPT_IN, &buf) == FS_OK);
  CHECK(buf != nullptr);
  if (buf) {
    CHECK(fs_buffer_get_cacheability(ctx, buf) == FS_CACHE_UNCACHED);
    fs_buffer_release(ctx, buf);
  }

  pcfg.alloc_flags = FS_ALLOC_ALLOW_UNCACHED_OPT_IN;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_OK);
  CHECK(pool != nullptr);
  if (pool) {
    CHECK(fs_iova_pool_destroy(pool) == FS_OK);
  }

  CHECK(std::strcmp(fs_cacheability_name(FS_CACHE_CACHED), "CACHED") == 0);
  CHECK(std::strcmp(fs_cacheability_name(FS_CACHE_COHERENT), "COHERENT") == 0);
  CHECK(std::strcmp(fs_cacheability_name(FS_CACHE_UNCACHED), "UNCACHED") == 0);

  fs_context_destroy(ctx);
  std::printf("[PASS] test_uncached_hard_ban_and_opt_in\n");
}

void test_coherency_policies_and_importers() {
  fs_context_t* ctx = make_laguna_ctx();
  CHECK(ctx != nullptr);
  if (!ctx) return;

  /* 1. DEVICE_ONLY: GPU <-> TPU handoffs emit strictly 0 DMA_BUF_IOCTL_SYNC calls. */
  fs_dmabuf_t* dev_buf = nullptr;
  CHECK(fs_buffer_alloc_with_policy(ctx, 16384u, FS_DEV_GPU_VK, 0u, FS_CACHE_CACHED,
                                    FS_COHERENCY_POLICY_DEVICE_ONLY, FS_ALLOC_FLAGS_NONE,
                                    &dev_buf) == FS_OK);
  CHECK(dev_buf != nullptr);
  if (dev_buf) {
    CHECK(fs_buffer_get_coherency_policy(ctx, dev_buf) == FS_COHERENCY_POLICY_DEVICE_ONLY);
    CHECK(fs_buffer_pin_devices(ctx, dev_buf,
                                (1u << FS_DEV_GPU_VK) | (1u << FS_DEV_TPU)) == FS_OK);
    CHECK(fs_context_reset_telemetry(ctx) == FS_OK);

    for (int i = 0; i < 64; ++i) {
      fs_fence_t f1 = fs_fence_init(FS_DEV_GPU_VK);
      CHECK(fs_buffer_handoff(ctx, dev_buf, FS_DEV_GPU_VK, FS_DEV_TPU, &f1) == FS_OK);
      fs_fence_close(&f1);
      fs_fence_t f2 = fs_fence_init(FS_DEV_TPU);
      CHECK(fs_buffer_handoff(ctx, dev_buf, FS_DEV_TPU, FS_DEV_GPU_VK, &f2) == FS_OK);
      fs_fence_close(&f2);
    }

    fs_telemetry_t tel;
    CHECK(fs_context_get_telemetry(ctx, &tel) == FS_OK);
    CHECK(dev_buf->dma_sync_count == 0u);
    CHECK(tel.dma_sync_calls == 0u);
    CHECK(tel.zero_copy_handoffs == 128u);

    /* DEVICE_ONLY rejects CPU sync & CPU handoff fail-closed. */
    CHECK(fs_buffer_cpu_sync_begin(ctx, dev_buf, FS_DMA_SYNC_READ) == FS_ERR_UNSUPPORTED);
    CHECK(fs_buffer_dma_sync(ctx, dev_buf, FS_DMA_SYNC_START | FS_DMA_SYNC_RW) ==
          FS_ERR_UNSUPPORTED);
    fs_fence_t bad_cpu = fs_fence_init(FS_DEV_GPU_VK);
    CHECK(fs_buffer_handoff(ctx, dev_buf, FS_DEV_GPU_VK, FS_DEV_CPU_NEON, &bad_cpu) ==
          FS_ERR_UNSUPPORTED);
    fs_fence_close(&bad_cpu);
    CHECK(dev_buf->dma_sync_count == 0u);

    fs_buffer_release(ctx, dev_buf);
  }

  /* 2. COHERENT: 0 manual DMA_BUF_IOCTL_SYNC calls across GPU <-> TPU <-> CPU. */
  fs_dmabuf_t* coh_buf = nullptr;
  CHECK(fs_buffer_alloc_with_policy(ctx, 8192u, FS_DEV_GPU_VK, 0u, FS_CACHE_COHERENT,
                                    FS_COHERENCY_POLICY_COHERENT, FS_ALLOC_FLAGS_NONE,
                                    &coh_buf) == FS_OK);
  CHECK(coh_buf != nullptr);
  if (coh_buf) {
    CHECK(fs_context_reset_telemetry(ctx) == FS_OK);
    CHECK(fs_buffer_cpu_sync_begin(ctx, coh_buf, FS_DMA_SYNC_RW) == FS_OK);
    CHECK(fs_buffer_cpu_sync_end(ctx, coh_buf, FS_DMA_SYNC_RW) == FS_OK);
    fs_fence_t f = fs_fence_init(FS_DEV_GPU_VK);
    CHECK(fs_buffer_handoff(ctx, coh_buf, FS_DEV_GPU_VK, FS_DEV_TPU, &f) == FS_OK);
    fs_fence_close(&f);
    f = fs_fence_init(FS_DEV_TPU);
    CHECK(fs_buffer_handoff(ctx, coh_buf, FS_DEV_TPU, FS_DEV_CPU_NEON, &f) == FS_OK);
    fs_fence_close(&f);
    f = fs_fence_init(FS_DEV_CPU_NEON);
    CHECK(fs_buffer_handoff(ctx, coh_buf, FS_DEV_CPU_NEON, FS_DEV_GPU_VK, &f) == FS_OK);
    fs_fence_close(&f);

    fs_telemetry_t tel;
    CHECK(fs_context_get_telemetry(ctx, &tel) == FS_OK);
    CHECK(coh_buf->dma_sync_count == 0u);
    CHECK(tel.dma_sync_calls == 0u);
    fs_buffer_release(ctx, coh_buf);
  }

  /* 3. CACHED_SYNC: explicit START/END brackets ONLY around CPU touches; 0 syncs on GPU <-> TPU. */
  fs_dmabuf_t* cs_buf = nullptr;
  CHECK(fs_buffer_alloc_with_policy(ctx, 8192u, FS_DEV_GPU_VK, 0u, FS_CACHE_CACHED,
                                    FS_COHERENCY_POLICY_CACHED_SYNC, FS_ALLOC_FLAGS_NONE,
                                    &cs_buf) == FS_OK);
  CHECK(cs_buf != nullptr);
  if (cs_buf) {
    CHECK(fs_context_reset_telemetry(ctx) == FS_OK);

    /* Pure GPU -> TPU under CACHED_SYNC emits 0 syncs (no CPU touch). */
    fs_fence_t f = fs_fence_init(FS_DEV_GPU_VK);
    CHECK(fs_buffer_handoff(ctx, cs_buf, FS_DEV_GPU_VK, FS_DEV_TPU, &f) == FS_OK);
    fs_fence_close(&f);
    CHECK(cs_buf->dma_sync_count == 0u);

    /* TPU -> CPU emits 1 START sync; CPU -> GPU emits 1 END sync. */
    f = fs_fence_init(FS_DEV_TPU);
    CHECK(fs_buffer_handoff(ctx, cs_buf, FS_DEV_TPU, FS_DEV_CPU_NEON, &f) == FS_OK);
    fs_fence_close(&f);
    CHECK(cs_buf->dma_sync_count == 1u);

    f = fs_fence_init(FS_DEV_CPU_NEON);
    CHECK(fs_buffer_handoff(ctx, cs_buf, FS_DEV_CPU_NEON, FS_DEV_GPU_VK, &f) == FS_OK);
    fs_fence_close(&f);
    CHECK(cs_buf->dma_sync_count == 2u);

    /* Explicit CPU sync brackets enforce balanced begin/end pairs. */
    CHECK(fs_buffer_cpu_sync_end(ctx, cs_buf, FS_DMA_SYNC_RW) == FS_ERR_OWNERSHIP);
    CHECK(fs_buffer_cpu_sync_begin(ctx, cs_buf, FS_DMA_SYNC_RW) == FS_OK);
    CHECK(fs_buffer_cpu_sync_begin(ctx, cs_buf, FS_DMA_SYNC_RW) == FS_ERR_OWNERSHIP);
    CHECK(fs_buffer_set_coherency_policy(ctx, cs_buf, FS_COHERENCY_POLICY_DEVICE_ONLY) ==
          FS_ERR_BUSY);
    CHECK(fs_buffer_cpu_sync_end(ctx, cs_buf, FS_DMA_SYNC_RW) == FS_OK);
    CHECK(cs_buf->dma_sync_count == 4u);

    /* Per-importer coherency override check. */
    CHECK(fs_buffer_set_importer_coherency(ctx, cs_buf, FS_DEV_TPU,
                                           FS_COHERENCY_POLICY_DEVICE_ONLY) == FS_OK);
    CHECK(fs_buffer_get_importer_coherency(ctx, cs_buf, FS_DEV_TPU) ==
          FS_COHERENCY_POLICY_DEVICE_ONLY);
    CHECK(fs_buffer_get_importer_coherency(ctx, cs_buf, FS_DEV_GPU_VK) ==
          FS_COHERENCY_POLICY_CACHED_SYNC);

    fs_buffer_release(ctx, cs_buf);
  }

  fs_context_destroy(ctx);
  std::printf("[PASS] test_coherency_policies_and_importers\n");
}

void test_upfront_pinning_and_hot_loop_guard() {
  fs_context_t* ctx = make_laguna_ctx();
  CHECK(ctx != nullptr);
  if (!ctx) return;

  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.slot_count            = 4u;
  pcfg.slot_bytes            = 32768u;
  pcfg.initial_owner         = FS_DEV_GPU_VK;
  pcfg.pin_dev_mask          = (1u << FS_DEV_GPU_VK) | (1u << FS_DEV_TPU);
  pcfg.coherency_policy      = FS_COHERENCY_POLICY_DEVICE_ONLY;

  fs_iova_pool_t* pool = nullptr;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_OK);
  CHECK(pool != nullptr);
  if (!pool) {
    fs_context_destroy(ctx);
    return;
  }

  /* Verify upfront pinning populated device addresses before entering hot loop. */
  for (uint32_t i = 0u; i < 4u; ++i) {
    fs_dmabuf_t* b = fs_iova_pool_slot_buffer(pool, i);
    CHECK(b != nullptr);
    CHECK(b->tpu_iova != 0u);
    CHECK(b->vk_device_addr != 0u);
    CHECK(fs_iova_pool_slot_state(pool, i) == FS_IOVA_SLOT_IDLE);
  }

  CHECK(fs_iova_pool_enter_hot_loop(pool) == FS_OK);
  CHECK(fs_context_is_hot_loop_active(ctx) == 1);

  /* Run 100 GPU <-> TPU ping-pongs in hot-loop mode with zero dynamic maps/unmaps. */
  for (int iter = 0; iter < 100; ++iter) {
    const uint32_t slot_idx = static_cast<uint32_t>(iter % 4);
    fs_iova_submission_t s_tpu;
    CHECK(fs_iova_pool_submit(pool, slot_idx, FS_DEV_TPU, &s_tpu) == FS_OK);
    CHECK(fs_iova_pool_signal_fence(pool, &s_tpu, -1, FS_OK) == FS_OK);

    fs_iova_submission_t s_gpu;
    CHECK(fs_iova_pool_submit(pool, slot_idx, FS_DEV_GPU_VK, &s_gpu) == FS_OK);
    CHECK(fs_iova_pool_signal_fence(pool, &s_gpu, -1, FS_OK) == FS_OK);
  }

  /* Dynamic map to an unpinned device (HTP0) MUST fail closed during hot loop! */
  fs_iova_submission_t bad_sub;
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_HTP0, &bad_sub) == FS_ERR_BUSY);

  /* Dynamic unpin and pool destroy MUST fail closed during hot loop! */
  CHECK(fs_iova_pool_unpin_slot(pool, 0u) == FS_ERR_BUSY);
  CHECK(fs_iova_pool_unpin_all(pool) == FS_ERR_BUSY);
  CHECK(fs_iova_pool_destroy(pool) == FS_ERR_BUSY);

  /* Fresh non-pinned buffer mapping inside hot loop MUST also fail closed! */
  fs_dmabuf_t* extra = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096u, FS_DEV_GPU_VK, 0u, &extra) == FS_OK);
  CHECK(fs_buffer_pin_devices(ctx, extra, (1u << FS_DEV_TPU)) == FS_ERR_BUSY);

  fs_iova_pool_stats_t stats;
  CHECK(fs_iova_pool_get_stats(pool, &stats) == FS_OK);
  CHECK(stats.upfront_pin_count == 8u); /* 4 slots * 2 pinned devices */
  CHECK(stats.hot_loop_map_count == 0u);
  CHECK(stats.hot_loop_unmap_count == 0u);
  CHECK(stats.hot_loop_map_rejections >= 2u);
  CHECK(stats.hot_loop_unmap_rejections >= 3u);
  CHECK(stats.total_dma_sync_calls == 0u);

  CHECK(fs_iova_pool_exit_hot_loop(pool) == FS_OK);
  fs_buffer_release(ctx, extra);
  CHECK(fs_iova_pool_destroy(pool) == FS_OK);
  fs_context_destroy(ctx);
  std::printf("[PASS] test_upfront_pinning_and_hot_loop_guard\n");
}

void test_submit_cancel_retry_late_completion() {
  fs_context_t* ctx = make_laguna_ctx();
  CHECK(ctx != nullptr);
  if (!ctx) return;

  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.slot_count            = 2u;
  pcfg.slot_bytes            = 8192u;
  fs_iova_pool_t* pool       = nullptr;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_OK);
  CHECK(pool != nullptr);
  if (!pool) {
    fs_context_destroy(ctx);
    return;
  }

  /* 1. Submit on slot 0 -> INFLIGHT. */
  fs_iova_submission_t sub0;
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_TPU, &sub0) == FS_OK);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_INFLIGHT);

  /* 2. Cancel slot 0 -> CANCELED_DRAINING (quarantined, NOT reusable or unpinnable!). */
  CHECK(fs_iova_pool_cancel(pool, &sub0) == FS_OK);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_CANCELED_DRAINING);

  /* 3. Premature reuse / unpin / destroy on canceled-draining slot 0 MUST fail closed! */
  fs_iova_submission_t bad_reuse;
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_TPU, &bad_reuse) == FS_ERR_BUSY);
  CHECK(fs_iova_pool_unpin_slot(pool, 0u) == FS_ERR_BUSY);
  CHECK(fs_iova_pool_unpin_all(pool) == FS_ERR_BUSY);
  CHECK(fs_iova_pool_destroy(pool) == FS_ERR_BUSY);

  /* 4. Retry acquires clean IDLE slot 1 (NEVER quarantined slot 0!) and succeeds. */
  uint32_t retry_slot = 99u;
  CHECK(fs_iova_pool_acquire_idle_slot(pool, &retry_slot) == FS_OK);
  CHECK(retry_slot == 1u);

  fs_iova_submission_t sub1;
  CHECK(fs_iova_pool_submit(pool, retry_slot, FS_DEV_TPU, &sub1) == FS_OK);
  CHECK(fs_iova_pool_acquire_idle_slot(pool, &retry_slot) == FS_ERR_BUSY); /* 0 idle slots */
  CHECK(fs_iova_pool_signal_fence(pool, &sub1, -1, FS_OK) == FS_OK);
  CHECK(fs_iova_pool_slot_state(pool, 1u) == FS_IOVA_SLOT_IDLE);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_CANCELED_DRAINING);

  /* 5. Late completion arrives for canceled sub0 -> retires slot 0 cleanly to IDLE! */
  fs_iova_submission_t stale_copy = sub0;
  CHECK(fs_iova_pool_signal_fence(pool, &sub0, -1, FS_OK) == FS_OK);
  CHECK(sub0.token_id == 0u);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_IDLE);

  /* 6. Duplicate late completion for sub0 MUST fail closed with FS_ERR_OWNERSHIP! */
  CHECK(fs_iova_pool_signal_fence(pool, &stale_copy, -1, FS_OK) == FS_ERR_OWNERSHIP);

  /* 7. Now slot 0 is cleanly reusable AND unpinnable. */
  fs_iova_submission_t sub0_next;
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_GPU_VK, &sub0_next) == FS_OK);
  CHECK(sub0_next.generation > stale_copy.generation);
  CHECK(fs_iova_pool_signal_fence(pool, &sub0_next, -1, FS_OK) == FS_OK);

  fs_iova_pool_stats_t stats;
  CHECK(fs_iova_pool_get_stats(pool, &stats) == FS_OK);
  CHECK(stats.premature_reuse_rejections == 1u);
  CHECK(stats.premature_unpin_rejections == 3u);
  CHECK(stats.stale_completion_rejections == 1u);
  CHECK(stats.canceled_pending_drains == 1u);
  CHECK(stats.completed_drains == 3u);

  CHECK(fs_iova_pool_destroy(pool) == FS_OK);
  fs_context_destroy(ctx);
  std::printf("[PASS] test_submit_cancel_retry_late_completion\n");
}

void test_out_of_order_and_stale_and_double_unpin() {
  fs_context_t* ctx = make_laguna_ctx();
  CHECK(ctx != nullptr);
  if (!ctx) return;

  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.slot_count            = 6u;
  pcfg.slot_bytes            = 4096u;
  fs_iova_pool_t* pool       = nullptr;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_OK);
  CHECK(pool != nullptr);
  if (!pool) {
    fs_context_destroy(ctx);
    return;
  }

  /* Submit all 6 slots, then signal out-of-order: 3, 0, 5, 1, 4, 2. */
  fs_iova_submission_t subs[6];
  for (uint32_t i = 0u; i < 6u; ++i) {
    CHECK(fs_iova_pool_submit(pool, i, (i % 2u == 0u) ? FS_DEV_TPU : FS_DEV_GPU_VK, &subs[i]) ==
          FS_OK);
  }
  const uint32_t order[6] = {3u, 0u, 5u, 1u, 4u, 2u};
  for (uint32_t k = 0u; k < 6u; ++k) {
    const uint32_t idx = order[k];
    /* Remaining unsignaled slots must refuse reuse. */
    for (uint32_t m = k; m < 6u; ++m) {
      fs_iova_submission_t dummy;
      CHECK(fs_iova_pool_submit(pool, order[m], FS_DEV_TPU, &dummy) == FS_ERR_BUSY);
    }
    CHECK(fs_iova_pool_signal_fence(pool, &subs[idx], -1, FS_OK) == FS_OK);
    CHECK(fs_iova_pool_slot_state(pool, idx) == FS_IOVA_SLOT_IDLE);
  }

  /* Stale generation completion while newer generation is INFLIGHT MUST fail closed. */
  fs_iova_submission_t gen_a;
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_TPU, &gen_a) == FS_OK);
  fs_iova_submission_t gen_a_stale = gen_a;
  CHECK(fs_iova_pool_signal_fence(pool, &gen_a, -1, FS_OK) == FS_OK);

  fs_iova_submission_t gen_b;
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_GPU_VK, &gen_b) == FS_OK);
  CHECK(gen_b.generation == gen_a_stale.generation + 1u);
  CHECK(fs_iova_pool_signal_fence(pool, &gen_a_stale, -1, FS_OK) == FS_ERR_OWNERSHIP);
  CHECK(fs_iova_pool_cancel(pool, &gen_a_stale) == FS_ERR_OWNERSHIP);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_INFLIGHT);
  CHECK(fs_iova_pool_signal_fence(pool, &gen_b, -1, FS_OK) == FS_OK);

  /* Double-unpin guard. */
  CHECK(fs_iova_pool_unpin_slot(pool, 0u) == FS_OK);
  CHECK(fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_UNPINNED);
  CHECK(fs_iova_pool_unpin_slot(pool, 0u) == FS_ERR_OWNERSHIP);

  /* Submitting to an unpinned slot fails closed. */
  fs_iova_submission_t unp_sub;
  CHECK(fs_iova_pool_submit(pool, 0u, FS_DEV_TPU, &unp_sub) == FS_ERR_OWNERSHIP);

  /* External fs_buffer_release on a pool-owned buffer must fail closed (no UAF on destroy). */
  fs_dmabuf_t* owned_buf = fs_iova_pool_slot_buffer(pool, 1u);
  CHECK(owned_buf != nullptr);
  fs_buffer_release(ctx, owned_buf);

  /* External context hot-loop mode blocks unpin_all and destroy fail-closed. */
  CHECK(fs_context_set_hot_loop_mode(ctx, 1) == FS_OK);
  CHECK(fs_iova_pool_unpin_all(pool) == FS_ERR_BUSY);
  CHECK(fs_iova_pool_destroy(pool) == FS_ERR_BUSY);
  CHECK(fs_context_set_hot_loop_mode(ctx, 0) == FS_OK);

  fs_iova_pool_stats_t stats;
  CHECK(fs_iova_pool_get_stats(pool, &stats) == FS_OK);
  CHECK(stats.double_unpin_rejections == 1u);
  CHECK(stats.stale_completion_rejections == 2u);
  CHECK(stats.hot_loop_unmap_rejections >= 2u);

  CHECK(fs_iova_pool_unpin_all(pool) == FS_OK);
  CHECK(fs_iova_pool_destroy(pool) == FS_OK);
  fs_context_destroy(ctx);
  std::printf("[PASS] test_out_of_order_and_stale_and_double_unpin\n");
}

void test_multithreaded_fence_drain_race() {
  fs_context_t* ctx = make_laguna_ctx();
  CHECK(ctx != nullptr);
  if (!ctx) return;

  fs_iova_pool_config_t pcfg = fs_iova_pool_config_default();
  pcfg.slot_count            = 8u;
  pcfg.slot_bytes            = 4096u;
  pcfg.coherency_policy      = FS_COHERENCY_POLICY_DEVICE_ONLY;

  fs_iova_pool_t* pool = nullptr;
  CHECK(fs_iova_pool_create(ctx, &pcfg, &pool) == FS_OK);
  CHECK(pool != nullptr);
  if (!pool) {
    fs_context_destroy(ctx);
    return;
  }

  CHECK(fs_iova_pool_enter_hot_loop(pool) == FS_OK);

  constexpr int kTotalJobs = 96;
  std::atomic<int> completed{0};
  std::atomic<int> race_errors{0};
  std::vector<std::thread> workers;
  workers.reserve(kTotalJobs);

  for (int j = 0; j < kTotalJobs; ++j) {
    uint32_t slot_idx = 0u;
    while (fs_iova_pool_acquire_idle_slot(pool, &slot_idx) != FS_OK) {
      std::this_thread::yield();
    }

    fs_iova_submission_t sub;
    fs_status_t          sst =
        fs_iova_pool_submit(pool, slot_idx, (j % 2 == 0) ? FS_DEV_TPU : FS_DEV_GPU_VK, &sub);
    if (sst != FS_OK) {
      race_errors.fetch_add(1);
      continue;
    }

    /* Tag buffer with unique job signature while exclusively in flight. */
    fs_dmabuf_t* buf = fs_iova_pool_slot_buffer(pool, slot_idx);
    auto*        tag = static_cast<uint64_t*>(buf->host_ptr);
    const uint64_t expected_tag = 0xCAFE0000ULL + static_cast<uint64_t>(j);
    tag[0] = expected_tag;
    tag[1] = sub.generation;

    /* Cancel every 3rd job immediately to exercise CANCELED_DRAINING quarantine under concurrency. */
    const bool do_cancel = (j % 3 == 0);
    if (do_cancel) {
      if (fs_iova_pool_cancel(pool, &sub) != FS_OK) {
        race_errors.fetch_add(1);
      }
      /* Immediate reuse attempt on quarantined slot MUST be rejected! */
      fs_iova_submission_t illegal_reuse;
      if (fs_iova_pool_submit(pool, slot_idx, FS_DEV_TPU, &illegal_reuse) != FS_ERR_BUSY) {
        race_errors.fetch_add(1);
      }
    }

    workers.emplace_back([pool, sub, buf, expected_tag, j, &completed, &race_errors]() mutable {
      /* Stagger completion times to force out-of-order late fence signaling. */
      if ((j % 4) == 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(150));
      } else {
        std::this_thread::yield();
      }
      /* Verify slot payload was NEVER overwritten by a premature reuse before fence signaled! */
      const auto* check_tag = static_cast<const uint64_t*>(buf->host_ptr);
      if (check_tag[0] != expected_tag || check_tag[1] != sub.generation) {
        race_errors.fetch_add(1);
      }
      fs_iova_submission_t dup_copy = sub;
      if (fs_iova_pool_signal_fence(pool, &sub, -1, FS_OK) != FS_OK) {
        race_errors.fetch_add(1);
      }
      /* Duplicate late signal must be rejected cleanly. */
      if (fs_iova_pool_signal_fence(pool, &dup_copy, -1, FS_OK) != FS_ERR_OWNERSHIP) {
        race_errors.fetch_add(1);
      }
      completed.fetch_add(1);
    });
  }

  for (std::thread& t : workers) {
    t.join();
  }

  CHECK(race_errors.load() == 0);
  CHECK(completed.load() == kTotalJobs);

  fs_iova_pool_stats_t stats;
  CHECK(fs_iova_pool_get_stats(pool, &stats) == FS_OK);
  CHECK(stats.hot_loop_map_count == 0u);
  CHECK(stats.hot_loop_unmap_count == 0u);
  CHECK(stats.total_dma_sync_calls == 0u);
  CHECK(stats.idle_slots == 8u);
  CHECK(stats.inflight_slots == 0u);
  CHECK(stats.canceled_draining_slots == 0u);
  CHECK(stats.completed_drains == static_cast<uint64_t>(kTotalJobs));
  CHECK(stats.canceled_pending_drains == static_cast<uint64_t>(kTotalJobs / 3));
  CHECK(stats.premature_reuse_rejections == static_cast<uint64_t>(kTotalJobs / 3));

  CHECK(fs_iova_pool_exit_hot_loop(pool) == FS_OK);
  CHECK(fs_iova_pool_destroy(pool) == FS_OK);
  fs_context_destroy(ctx);
  std::printf("[PASS] test_multithreaded_fence_drain_race (%d concurrent jobs)\n", kTotalJobs);
}

} /* namespace */

int main() {
  test_uncached_hard_ban_and_opt_in();
  test_coherency_policies_and_importers();
  test_upfront_pinning_and_hot_loop_guard();
  test_submit_cancel_retry_late_completion();
  test_out_of_order_and_stale_and_double_unpin();
  test_multithreaded_fence_drain_race();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d failure(s) in test_iova_pinning_coherency\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_iova_pinning_coherency: all IOVA pinning, fence-drain & coherency tests passed.\n");
  return 0;
}
