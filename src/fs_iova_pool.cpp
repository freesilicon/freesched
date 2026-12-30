/*
 * fs_iova_pool - Upfront IOVA Pool Pinning, Fence-Drain Guards & Coherency Policy
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room implementation for Linux DMA-BUF / sync_file and Pixel 10 (laguna)
 * unified memory. Enforces:
 *   - Upfront IOVA pinning before hot-loop entry (0 dynamic maps/unmaps in hot loop).
 *   - Pinning != Synchronization: strict generation + fence-drain gating before
 *     slot reuse, unpin, or pool teardown (including after cancel()).
 *   - Default hard-ban on UNCACHED buffers unless explicit opt-in flag is set.
 *   - Per-buffer and per-importer coherency policy (DEVICE_ONLY, COHERENT, CACHED_SYNC).
 */
#include "fs_internal.h"
#include "fs_tla_trace.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

namespace {

int fs_cacheability_is_valid(fs_cacheability_t c) {
  return (c == FS_CACHE_CACHED || c == FS_CACHE_COHERENT || c == FS_CACHE_UNCACHED) ? 1 : 0;
}

int fs_coherency_policy_is_valid(fs_coherency_policy_t p) {
  return (p == FS_COHERENCY_POLICY_DEFAULT || p == FS_COHERENCY_POLICY_DEVICE_ONLY ||
          p == FS_COHERENCY_POLICY_COHERENT || p == FS_COHERENCY_POLICY_CACHED_SYNC)
             ? 1
             : 0;
}

fs_status_t fs_validate_cacheability(fs_context_t*     ctx,
                                     fs_cacheability_t cacheability,
                                     uint32_t          alloc_flags) {
  if (!fs_cacheability_is_valid(cacheability)) {
    return FS_ERR_INVALID_ARG;
  }
  if (cacheability == FS_CACHE_UNCACHED &&
      (alloc_flags & static_cast<uint32_t>(FS_ALLOC_ALLOW_UNCACHED_OPT_IN)) == 0u) {
    fs_set_error(ctx,
                 "FS_CACHE_UNCACHED is banned by default (bandwidth cliff); pass "
                 "FS_ALLOC_ALLOW_UNCACHED_OPT_IN to override");
    return FS_ERR_UNSUPPORTED;
  }
  return FS_OK;
}

struct fs_iova_slot {
  fs_dmabuf_t*         buf;
  fs_iova_slot_state_t state;
  uint64_t             generation;
  uint64_t             active_token_id;
  uint64_t             active_fence_seq;
  fs_dev_t             active_dev;
  uint32_t             pinned_dev_mask;
  int                  canceled;
};

} /* namespace */

struct fs_iova_pool {
  fs_context_t*         ctx;
  fs_iova_pool_config_t cfg;
  std::mutex            mu;
  std::vector<fs_iova_slot> slots;
  int                   hot_loop_active;
  uint64_t              next_token_id;
  uint64_t              upfront_pin_count;
  uint64_t              upfront_unpin_count;
  uint64_t              hot_loop_map_count;
  uint64_t              hot_loop_unmap_count;
  uint64_t              hot_loop_map_rejections;
  uint64_t              hot_loop_unmap_rejections;
  uint64_t              premature_reuse_rejections;
  uint64_t              premature_unpin_rejections;
  uint64_t              stale_completion_rejections;
  uint64_t              double_unpin_rejections;
  uint64_t              canceled_pending_drains;
  uint64_t              completed_drains;
  uint64_t              total_submissions;
};

static uint64_t fs_pool_next_token(fs_iova_pool_t* pool) {
  uint64_t t = ++pool->next_token_id;
  if (t == 0u) {
    t = ++pool->next_token_id;
  }
  return t;
}

extern "C" {

fs_status_t fs_context_set_hot_loop_mode(fs_context_t* ctx, int active) {
  if (!ctx) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(ctx->mu);
  ctx->hot_loop_active = active ? 1 : 0;
  return FS_OK;
}

int fs_context_is_hot_loop_active(const fs_context_t* ctx) {
  if (!ctx) {
    return 0;
  }
  auto*                       mctx = const_cast<fs_context_t*>(ctx);
  std::lock_guard<std::mutex> lock(mctx->mu);
  return ctx->hot_loop_active;
}

fs_status_t fs_context_get_iova_stats(const fs_context_t* ctx,
                                      uint64_t*           out_upfront_pins,
                                      uint64_t*           out_upfront_unpins,
                                      uint64_t*           out_hot_loop_maps,
                                      uint64_t*           out_hot_loop_unmaps,
                                      uint64_t*           out_hot_loop_map_rejects,
                                      uint64_t*           out_hot_loop_unmap_rejects) {
  if (!ctx) {
    return FS_ERR_INVALID_ARG;
  }
  auto*                       mctx = const_cast<fs_context_t*>(ctx);
  std::lock_guard<std::mutex> lock(mctx->mu);
  if (out_upfront_pins) *out_upfront_pins = ctx->upfront_pin_count;
  if (out_upfront_unpins) *out_upfront_unpins = ctx->upfront_unpin_count;
  if (out_hot_loop_maps) *out_hot_loop_maps = ctx->hot_loop_map_count;
  if (out_hot_loop_unmaps) *out_hot_loop_unmaps = ctx->hot_loop_unmap_count;
  if (out_hot_loop_map_rejects) *out_hot_loop_map_rejects = ctx->hot_loop_map_rejections;
  if (out_hot_loop_unmap_rejects) *out_hot_loop_unmap_rejects = ctx->hot_loop_unmap_rejections;
  return FS_OK;
}

fs_status_t fs_buffer_alloc_with_policy(fs_context_t*         ctx,
                                        size_t                size_bytes,
                                        fs_dev_t              initial_owner,
                                        uint32_t              buf_flags,
                                        fs_cacheability_t     cacheability,
                                        fs_coherency_policy_t policy,
                                        uint32_t              alloc_flags,
                                        fs_dmabuf_t**         out_buf) {
  if (!ctx || size_bytes == 0u || !fs_dev_is_valid(initial_owner) || !out_buf) {
    return FS_ERR_INVALID_ARG;
  }
  if (!fs_coherency_policy_is_valid(policy)) {
    return FS_ERR_INVALID_ARG;
  }
  fs_status_t vst = fs_validate_cacheability(ctx, cacheability, alloc_flags);
  if (vst != FS_OK) {
    return vst;
  }
  if (policy == FS_COHERENCY_POLICY_DEVICE_ONLY && fs_dev_is_cpu(initial_owner)) {
    fs_set_error(ctx, "DEVICE_ONLY policy requires a non-CPU initial owner");
    return FS_ERR_INVALID_ARG;
  }

  fs_dmabuf_t* buf = nullptr;
  fs_status_t  st  = fs_buffer_alloc(ctx, size_bytes, initial_owner, buf_flags, &buf);
  if (st != FS_OK) {
    return st;
  }

  {
    std::lock_guard<std::mutex> lock(ctx->mu);
    fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(buf);
    if (!rec || rec->owner_ctx != ctx) {
      return FS_ERR_INVALID_ARG;
    }
    rec->cacheability     = cacheability;
    rec->coherency_policy = policy;
    if (cacheability == FS_CACHE_COHERENT || policy == FS_COHERENCY_POLICY_COHERENT) {
      rec->pub.coherency = FS_COHERENCY_COHERENT;
    } else {
      rec->pub.coherency = FS_COHERENCY_NON_COHERENT;
    }
  }

  *out_buf = buf;
  return FS_OK;
}

fs_status_t fs_buffer_set_coherency_policy(fs_context_t*         ctx,
                                           fs_dmabuf_t*          buf,
                                           fs_coherency_policy_t policy) {
  if (!ctx || !buf || !fs_coherency_policy_is_valid(policy)) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(ctx->mu);
  fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(buf);
  if (!rec || rec->owner_ctx != ctx || rec->in_pool) {
    return FS_ERR_INVALID_ARG;
  }
  if (rec->cpu_sync_active != 0) {
    fs_set_error(ctx, "cannot change coherency policy on buf %llu while CPU sync bracket is open",
                 static_cast<unsigned long long>(rec->pub.buf_id));
    return FS_ERR_BUSY;
  }
  rec->coherency_policy = policy;
  if (policy == FS_COHERENCY_POLICY_COHERENT) {
    rec->pub.coherency = FS_COHERENCY_COHERENT;
  } else if (rec->cacheability != FS_CACHE_COHERENT) {
    rec->pub.coherency = FS_COHERENCY_NON_COHERENT;
  }
  return FS_OK;
}

fs_coherency_policy_t fs_buffer_get_coherency_policy(const fs_context_t* ctx,
                                                     const fs_dmabuf_t*  buf) {
  if (!ctx || !buf) {
    return FS_COHERENCY_POLICY_DEFAULT;
  }
  auto*                       mctx = const_cast<fs_context_t*>(ctx);
  std::lock_guard<std::mutex> lock(mctx->mu);
  fs_dmabuf_record* rec = fs_dmabuf_record_from_pub_internal(const_cast<fs_dmabuf_t*>(buf));
  if (!rec || rec->owner_ctx != ctx || rec->in_pool) {
    return FS_COHERENCY_POLICY_DEFAULT;
  }
  return rec->coherency_policy;
}

fs_status_t fs_buffer_set_importer_coherency(fs_context_t*         ctx,
                                             fs_dmabuf_t*          buf,
                                             fs_dev_t              importer_dev,
                                             fs_coherency_policy_t policy) {
  if (!ctx || !buf || !fs_dev_is_valid(importer_dev) || !fs_coherency_policy_is_valid(policy)) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(ctx->mu);
  fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(buf);
  if (!rec || rec->owner_ctx != ctx || rec->in_pool) {
    return FS_ERR_INVALID_ARG;
  }
  rec->importer_coherency[importer_dev] = policy;
  return FS_OK;
}

fs_coherency_policy_t fs_buffer_get_importer_coherency(const fs_context_t* ctx,
                                                       const fs_dmabuf_t*  buf,
                                                       fs_dev_t            importer_dev) {
  if (!ctx || !buf || !fs_dev_is_valid(importer_dev)) {
    return FS_COHERENCY_POLICY_DEFAULT;
  }
  auto*                       mctx = const_cast<fs_context_t*>(ctx);
  std::lock_guard<std::mutex> lock(mctx->mu);
  fs_dmabuf_record* rec = fs_dmabuf_record_from_pub_internal(const_cast<fs_dmabuf_t*>(buf));
  if (!rec || rec->owner_ctx != ctx || rec->in_pool) {
    return FS_COHERENCY_POLICY_DEFAULT;
  }
  return (rec->importer_coherency[importer_dev] != FS_COHERENCY_POLICY_DEFAULT)
             ? rec->importer_coherency[importer_dev]
             : rec->coherency_policy;
}

fs_cacheability_t fs_buffer_get_cacheability(const fs_context_t* ctx, const fs_dmabuf_t* buf) {
  if (!ctx || !buf) {
    return FS_CACHE_CACHED;
  }
  auto*                       mctx = const_cast<fs_context_t*>(ctx);
  std::lock_guard<std::mutex> lock(mctx->mu);
  fs_dmabuf_record* rec = fs_dmabuf_record_from_pub_internal(const_cast<fs_dmabuf_t*>(buf));
  if (!rec || rec->owner_ctx != ctx || rec->in_pool) {
    return FS_CACHE_CACHED;
  }
  return rec->cacheability;
}

fs_status_t fs_buffer_cpu_sync_begin(fs_context_t* ctx, fs_dmabuf_t* buf, uint32_t rw_flags) {
  if (!ctx || !buf) {
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t eff_rw = (rw_flags != 0u) ? (rw_flags & static_cast<uint32_t>(FS_DMA_SYNC_RW))
                                           : static_cast<uint32_t>(FS_DMA_SYNC_RW);
  if (eff_rw == 0u || (rw_flags & ~static_cast<uint32_t>(FS_DMA_SYNC_RW)) != 0u) {
    return FS_ERR_INVALID_ARG;
  }

  fs_coherency_policy_t policy = FS_COHERENCY_POLICY_DEFAULT;
  {
    std::lock_guard<std::mutex> lock(ctx->mu);
    fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(buf);
    if (!rec || rec->owner_ctx != ctx || rec->in_pool) {
      return FS_ERR_INVALID_ARG;
    }
    policy = rec->coherency_policy;
    if (policy == FS_COHERENCY_POLICY_DEVICE_ONLY) {
      fs_set_error(ctx, "CPU sync begin rejected on DEVICE_ONLY buf %llu",
                   static_cast<unsigned long long>(rec->pub.buf_id));
      return FS_ERR_UNSUPPORTED;
    }
    if (rec->cpu_sync_active != 0) {
      fs_set_error(ctx, "nested/double CPU sync begin on buf %llu",
                   static_cast<unsigned long long>(rec->pub.buf_id));
      return FS_ERR_OWNERSHIP;
    }
    rec->cpu_sync_active = 1;
  }

  if (policy == FS_COHERENCY_POLICY_COHERENT) {
    return FS_OK; /* Hardware coherent: zero manual CPU cache maintenance */
  }
  fs_status_t st =
      fs_buffer_dma_sync(ctx, buf, static_cast<uint32_t>(FS_DMA_SYNC_START) | eff_rw);
  if (st != FS_OK) {
    std::lock_guard<std::mutex> lock(ctx->mu);
    fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(buf);
    if (rec && rec->owner_ctx == ctx) {
      rec->cpu_sync_active = 0;
    }
  }
  return st;
}

fs_status_t fs_buffer_cpu_sync_end(fs_context_t* ctx, fs_dmabuf_t* buf, uint32_t rw_flags) {
  if (!ctx || !buf) {
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t eff_rw = (rw_flags != 0u) ? (rw_flags & static_cast<uint32_t>(FS_DMA_SYNC_RW))
                                           : static_cast<uint32_t>(FS_DMA_SYNC_RW);
  if (eff_rw == 0u || (rw_flags & ~static_cast<uint32_t>(FS_DMA_SYNC_RW)) != 0u) {
    return FS_ERR_INVALID_ARG;
  }

  fs_coherency_policy_t policy = FS_COHERENCY_POLICY_DEFAULT;
  {
    std::lock_guard<std::mutex> lock(ctx->mu);
    fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(buf);
    if (!rec || rec->owner_ctx != ctx || rec->in_pool) {
      return FS_ERR_INVALID_ARG;
    }
    policy = rec->coherency_policy;
    if (policy == FS_COHERENCY_POLICY_DEVICE_ONLY) {
      fs_set_error(ctx, "CPU sync end rejected on DEVICE_ONLY buf %llu",
                   static_cast<unsigned long long>(rec->pub.buf_id));
      return FS_ERR_UNSUPPORTED;
    }
    if (rec->cpu_sync_active == 0) {
      fs_set_error(ctx, "unmatched CPU sync end on buf %llu (no active begin)",
                   static_cast<unsigned long long>(rec->pub.buf_id));
      return FS_ERR_OWNERSHIP;
    }
  }

  fs_status_t st = FS_OK;
  if (policy != FS_COHERENCY_POLICY_COHERENT) {
    st = fs_buffer_dma_sync(ctx, buf, static_cast<uint32_t>(FS_DMA_SYNC_END) | eff_rw);
  }
  if (st == FS_OK) {
    std::lock_guard<std::mutex> lock(ctx->mu);
    fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(buf);
    if (rec && rec->owner_ctx == ctx) {
      rec->cpu_sync_active = 0;
    }
  }
  return st;
}

fs_status_t fs_buffer_pin_devices(fs_context_t* ctx, fs_dmabuf_t* buf, uint32_t dev_mask) {
  if (!ctx || !buf || dev_mask == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  for (int d = FS_DEV_TPU; d < FS_DEV_COUNT; ++d) {
    const uint32_t bit = (1u << static_cast<uint32_t>(d));
    if ((dev_mask & bit) != 0u) {
      fs_status_t st = fs_dmabuf_ensure_mapped(ctx, buf, static_cast<fs_dev_t>(d));
      if (st != FS_OK) {
        return st;
      }
    }
  }
  return FS_OK;
}

/* =========================================================================
 * Upfront Pinned IOVA Pool Implementation
 * ========================================================================= */

fs_iova_pool_config_t fs_iova_pool_config_default(void) {
  fs_iova_pool_config_t cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size      = static_cast<uint32_t>(sizeof(cfg));
  cfg.slot_count       = 4u;
  cfg.slot_bytes       = 64u * 1024u;
  cfg.initial_owner    = FS_DEV_GPU_VK;
  cfg.pin_dev_mask     = (1u << static_cast<uint32_t>(FS_DEV_GPU_VK)) |
                         (1u << static_cast<uint32_t>(FS_DEV_TPU));
  cfg.buf_flags        = FS_BUF_ZERO_INIT;
  cfg.cacheability     = FS_CACHE_CACHED;
  cfg.coherency_policy = FS_COHERENCY_POLICY_DEVICE_ONLY;
  cfg.alloc_flags      = FS_ALLOC_FLAGS_NONE;
  return cfg;
}

fs_status_t fs_iova_pool_create(fs_context_t*                ctx,
                                const fs_iova_pool_config_t* cfg,
                                fs_iova_pool_t**             out_pool) {
  if (!ctx || !cfg || !out_pool) {
    return FS_ERR_INVALID_ARG;
  }
  *out_pool = nullptr;

  if (cfg->slot_count == 0u || cfg->slot_count > FS_IOVA_POOL_MAX_SLOTS || cfg->slot_bytes == 0u ||
      !fs_dev_is_valid(cfg->initial_owner) || !fs_coherency_policy_is_valid(cfg->coherency_policy)) {
    return FS_ERR_INVALID_ARG;
  }
  if (fs_context_is_hot_loop_active(ctx)) {
    fs_set_error(ctx, "cannot create/pin IOVA pool while hot-loop mode is active");
    return FS_ERR_BUSY;
  }
  fs_status_t vst = fs_validate_cacheability(ctx, cfg->cacheability, cfg->alloc_flags);
  if (vst != FS_OK) {
    return vst;
  }

  uint32_t pin_mask = cfg->pin_dev_mask | (1u << static_cast<uint32_t>(cfg->initial_owner));
  const uint32_t valid_dev_mask = ((1u << static_cast<uint32_t>(FS_DEV_COUNT)) - 1u) & ~1u;
  if ((pin_mask & ~valid_dev_mask) != 0u || pin_mask == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  if (cfg->coherency_policy == FS_COHERENCY_POLICY_DEVICE_ONLY) {
    for (int d = FS_DEV_TPU; d < FS_DEV_COUNT; ++d) {
      if ((pin_mask & (1u << static_cast<uint32_t>(d))) != 0u &&
          fs_dev_is_cpu(static_cast<fs_dev_t>(d))) {
        fs_set_error(ctx, "DEVICE_ONLY IOVA pool cannot include CPU device %s in pin_dev_mask",
                     fs_dev_name(static_cast<fs_dev_t>(d)));
        return FS_ERR_INVALID_ARG;
      }
    }
  }

  auto* pool = new (std::nothrow) fs_iova_pool_t();
  if (!pool) {
    return FS_ERR_NO_MEMORY;
  }
  pool->ctx                         = ctx;
  pool->cfg                         = *cfg;
  pool->cfg.pin_dev_mask            = pin_mask;
  pool->hot_loop_active             = 0;
  pool->next_token_id               = 0u;
  pool->upfront_pin_count           = 0u;
  pool->upfront_unpin_count         = 0u;
  pool->hot_loop_map_count          = 0u;
  pool->hot_loop_unmap_count        = 0u;
  pool->hot_loop_map_rejections     = 0u;
  pool->hot_loop_unmap_rejections   = 0u;
  pool->premature_reuse_rejections  = 0u;
  pool->premature_unpin_rejections  = 0u;
  pool->stale_completion_rejections = 0u;
  pool->double_unpin_rejections     = 0u;
  pool->canceled_pending_drains     = 0u;
  pool->completed_drains            = 0u;
  pool->total_submissions           = 0u;

  pool->slots.resize(cfg->slot_count);
  for (uint32_t i = 0u; i < cfg->slot_count; ++i) {
    std::memset(&pool->slots[i], 0, sizeof(fs_iova_slot));
    pool->slots[i].state      = FS_IOVA_SLOT_UNPINNED;
    pool->slots[i].active_dev = FS_DEV_NONE;
  }

  /* Upfront allocate + pin every slot into all participating device IOVA spaces. */
  const uint32_t eff_buf_flags = cfg->buf_flags | static_cast<uint32_t>(FS_BUF_NO_POOL);
  for (uint32_t i = 0u; i < cfg->slot_count; ++i) {
    fs_dmabuf_t* buf = nullptr;
    fs_status_t  st  = fs_buffer_alloc_with_policy(
        ctx, cfg->slot_bytes, cfg->initial_owner, eff_buf_flags, cfg->cacheability,
        cfg->coherency_policy, cfg->alloc_flags, &buf);
    if (st == FS_OK) {
      st = fs_buffer_pin_devices(ctx, buf, pin_mask);
    }
    if (st != FS_OK) {
      if (buf) {
        fs_buffer_release(ctx, buf);
      }
      for (uint32_t j = 0u; j < i; ++j) {
        if (pool->slots[j].buf) {
          {
            std::lock_guard<std::mutex> clk(ctx->mu);
            fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(pool->slots[j].buf);
            if (rec) rec->pinned_in_iova_pool = 0;
          }
          fs_buffer_release(ctx, pool->slots[j].buf);
          pool->slots[j].buf = nullptr;
        }
      }
      delete pool;
      return st;
    }

    uint32_t pinned_devs = 0u;
    for (int d = FS_DEV_TPU; d < FS_DEV_COUNT; ++d) {
      if ((pin_mask & (1u << static_cast<uint32_t>(d))) != 0u) {
        pinned_devs++;
      }
    }
    {
      std::lock_guard<std::mutex> clk(ctx->mu);
      fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(buf);
      if (rec) {
        rec->pinned_in_iova_pool = 1;
      }
    }

    pool->slots[i].buf             = buf;
    pool->slots[i].state           = FS_IOVA_SLOT_IDLE;
    pool->slots[i].generation      = 1u;
    pool->slots[i].pinned_dev_mask = pin_mask;
    pool->upfront_pin_count       += pinned_devs;
  }

  *out_pool = pool;
  return FS_OK;
}

fs_status_t fs_iova_pool_destroy(fs_iova_pool_t* pool) {
  if (!pool) {
    return FS_ERR_INVALID_ARG;
  }
  {
    std::lock_guard<std::mutex> lock(pool->mu);
    if (pool->hot_loop_active != 0 || fs_context_is_hot_loop_active(pool->ctx)) {
      pool->hot_loop_unmap_rejections++;
      fs_set_error(pool->ctx, "cannot destroy IOVA pool while hot-loop mode is active");
      return FS_ERR_BUSY;
    }
    for (uint32_t i = 0u; i < pool->slots.size(); ++i) {
      const fs_iova_slot& slot = pool->slots[i];
      if (slot.state == FS_IOVA_SLOT_INFLIGHT || slot.state == FS_IOVA_SLOT_CANCELED_DRAINING) {
        pool->premature_unpin_rejections++;
        fs_set_error(pool->ctx,
                     "cannot destroy IOVA pool: slot %u is %s (fence not drained)",
                     i, fs_iova_slot_state_name(slot.state));
        return FS_ERR_BUSY;
      }
      if (slot.buf) {
        std::lock_guard<std::mutex> clk(pool->ctx->mu);
        fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(slot.buf);
        if (rec && (rec->active_access_count > 0u || rec->cpu_sync_active != 0 ||
                    rec->iova_inflight_count > 0u)) {
          pool->premature_unpin_rejections++;
          fs_set_error(pool->ctx,
                       "cannot destroy IOVA pool: slot %u has active access/sync/fence", i);
          return FS_ERR_BUSY;
        }
      }
    }
    /* All slots drained: cleanly unpin any remaining IDLE slots and release buffers. */
    for (uint32_t i = 0u; i < pool->slots.size(); ++i) {
      fs_iova_slot& slot = pool->slots[i];
      if (slot.buf) {
        if (slot.state == FS_IOVA_SLOT_IDLE) {
          fs_status_t ust = fs_dmabuf_unpin_all_devices(pool->ctx, slot.buf);
          if (ust != FS_OK) {
            return ust;
          }
          uint32_t unpinned_devs = 0u;
          for (int d = FS_DEV_TPU; d < FS_DEV_COUNT; ++d) {
            if ((slot.pinned_dev_mask & (1u << static_cast<uint32_t>(d))) != 0u) {
              unpinned_devs++;
            }
          }
          pool->upfront_unpin_count += unpinned_devs;
          slot.pinned_dev_mask       = 0u;
          slot.state                 = FS_IOVA_SLOT_UNPINNED;
        }
        {
          std::lock_guard<std::mutex> clk(pool->ctx->mu);
          fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(slot.buf);
          if (rec) {
            rec->pinned_in_iova_pool = 0;
            rec->iova_inflight_count = 0u;
          }
        }
        fs_buffer_release(pool->ctx, slot.buf);
        slot.buf = nullptr;
      }
    }
  }
  delete pool;
  return FS_OK;
}

fs_status_t fs_iova_pool_enter_hot_loop(fs_iova_pool_t* pool) {
  if (!pool) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  pool->hot_loop_active = 1;
  return fs_context_set_hot_loop_mode(pool->ctx, 1);
}

fs_status_t fs_iova_pool_exit_hot_loop(fs_iova_pool_t* pool) {
  if (!pool) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  pool->hot_loop_active = 0;
  return fs_context_set_hot_loop_mode(pool->ctx, 0);
}

fs_dmabuf_t* fs_iova_pool_slot_buffer(fs_iova_pool_t* pool, uint32_t slot_index) {
  if (!pool) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  if (slot_index >= pool->slots.size()) {
    return nullptr;
  }
  return pool->slots[slot_index].buf;
}

fs_iova_slot_state_t fs_iova_pool_slot_state(const fs_iova_pool_t* pool, uint32_t slot_index) {
  if (!pool) {
    return FS_IOVA_SLOT_UNPINNED;
  }
  auto*                       mpool = const_cast<fs_iova_pool_t*>(pool);
  std::lock_guard<std::mutex> lock(mpool->mu);
  if (slot_index >= pool->slots.size()) {
    return FS_IOVA_SLOT_UNPINNED;
  }
  return pool->slots[slot_index].state;
}

uint64_t fs_iova_pool_slot_generation(const fs_iova_pool_t* pool, uint32_t slot_index) {
  if (!pool) {
    return 0u;
  }
  auto*                       mpool = const_cast<fs_iova_pool_t*>(pool);
  std::lock_guard<std::mutex> lock(mpool->mu);
  if (slot_index >= pool->slots.size()) {
    return 0u;
  }
  return pool->slots[slot_index].generation;
}

fs_status_t fs_iova_pool_acquire_idle_slot(fs_iova_pool_t* pool, uint32_t* out_slot_index) {
  if (!pool || !out_slot_index) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  for (uint32_t i = 0u; i < pool->slots.size(); ++i) {
    if (pool->slots[i].state == FS_IOVA_SLOT_IDLE) {
      *out_slot_index = i;
      return FS_OK;
    }
  }
  return FS_ERR_BUSY;
}

fs_status_t fs_iova_pool_submit(fs_iova_pool_t*       pool,
                                uint32_t              slot_index,
                                fs_dev_t              dev,
                                fs_iova_submission_t* out_sub) {
  if (!pool || !out_sub || !fs_dev_is_valid(dev)) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_sub, 0, sizeof(*out_sub));

  std::lock_guard<std::mutex> lock(pool->mu);
  if (slot_index >= pool->slots.size()) {
    return FS_ERR_INVALID_ARG;
  }
  fs_iova_slot& slot = pool->slots[slot_index];

  /* Pinning != Synchronization: refuse reuse while INFLIGHT or CANCELED_DRAINING. */
  if (slot.state == FS_IOVA_SLOT_INFLIGHT || slot.state == FS_IOVA_SLOT_CANCELED_DRAINING) {
    pool->premature_reuse_rejections++;
    fs_set_error(pool->ctx,
                 "premature slot reuse rejected on slot %u (state=%s, gen=%llu)",
                 slot_index, fs_iova_slot_state_name(slot.state),
                 static_cast<unsigned long long>(slot.generation));
    return FS_ERR_BUSY;
  }
  if (slot.state != FS_IOVA_SLOT_IDLE || !slot.buf) {
    fs_set_error(pool->ctx, "slot %u is unpinned and cannot accept submission", slot_index);
    return FS_ERR_OWNERSHIP;
  }

  const uint32_t dev_bit = (1u << static_cast<uint32_t>(dev));
  if ((slot.pinned_dev_mask & dev_bit) == 0u) {
    if (pool->hot_loop_active != 0) {
      pool->hot_loop_map_rejections++;
      fs_set_error(pool->ctx,
                   "hot-loop dynamic map rejected on slot %u for unpinned device %s",
                   slot_index, fs_dev_name(dev));
      return FS_ERR_BUSY;
    }
    fs_status_t pst = fs_dmabuf_ensure_mapped(pool->ctx, slot.buf, dev);
    if (pst != FS_OK) {
      return pst;
    }
    slot.pinned_dev_mask |= dev_bit;
    pool->upfront_pin_count++;
  }

  /* If ownership needs to move to `dev`, perform zero-copy handoff (honoring coherency policy). */
  fs_dev_t cur_owner = FS_DEV_NONE;
  {
    std::lock_guard<std::mutex> clk(pool->ctx->mu);
    cur_owner = slot.buf->owner_dev;
  }
  if (cur_owner != dev) {
    fs_fence_t  ho_fence = fs_fence_init(cur_owner);
    fs_status_t hst      = fs_buffer_handoff(pool->ctx, slot.buf, cur_owner, dev, &ho_fence);
    fs_fence_close(&ho_fence);
    if (hst != FS_OK) {
      return hst;
    }
  }

  uint64_t fence_seq = 0u;
  {
    std::lock_guard<std::mutex> clk(pool->ctx->mu);
    fence_seq = fs_dmabuf_next_fence_seq_internal(pool->ctx);
    fs_dmabuf_record* rec = fs_dmabuf_record_from_pub_internal(slot.buf);
    if (rec) {
      rec->iova_inflight_count++;
    }
  }

  slot.generation++;
  slot.active_token_id  = fs_pool_next_token(pool);
  slot.active_fence_seq = fence_seq;
  slot.active_dev       = dev;
  slot.canceled         = 0;
  slot.state            = FS_IOVA_SLOT_INFLIGHT;
  pool->total_submissions++;
  fs_tla_trace_submit(fs_dmabuf_record_from_pub_internal(slot.buf), slot.active_token_id, dev);

  out_sub->slot_index = slot_index;
  out_sub->dev        = dev;
  out_sub->generation = slot.generation;
  out_sub->token_id   = slot.active_token_id;
  out_sub->fence_seq  = fence_seq;
  out_sub->canceled   = 0;
  return FS_OK;
}

fs_status_t fs_iova_pool_cancel(fs_iova_pool_t* pool, fs_iova_submission_t* sub) {
  if (!pool || !sub) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  if (sub->slot_index >= pool->slots.size() || sub->token_id == 0u) {
    pool->stale_completion_rejections++;
    return FS_ERR_OWNERSHIP;
  }
  fs_iova_slot& slot = pool->slots[sub->slot_index];
  if (slot.active_token_id != sub->token_id || slot.generation != sub->generation) {
    pool->stale_completion_rejections++;
    fs_set_error(pool->ctx, "stale cancel rejected on slot %u (gen=%llu vs active=%llu)",
                 sub->slot_index, static_cast<unsigned long long>(sub->generation),
                 static_cast<unsigned long long>(slot.generation));
    return FS_ERR_OWNERSHIP;
  }
  if (slot.state == FS_IOVA_SLOT_CANCELED_DRAINING) {
    /* Already canceled and awaiting hardware fence drain; idempotent. */
    sub->canceled = 1;
    return FS_OK;
  }
  if (slot.state != FS_IOVA_SLOT_INFLIGHT) {
    pool->stale_completion_rejections++;
    return FS_ERR_OWNERSHIP;
  }

  /* Transition to CANCELED_DRAINING: slot remains quarantined until late fence signals! */
  slot.state    = FS_IOVA_SLOT_CANCELED_DRAINING;
  slot.canceled = 1;
  sub->canceled = 1;
  pool->canceled_pending_drains++;
  fs_tla_trace_cancel(slot.active_token_id);
  return FS_OK;
}

fs_status_t fs_iova_pool_signal_fence(fs_iova_pool_t*       pool,
                                      fs_iova_submission_t* sub,
                                      int                   sync_file_fd,
                                      fs_status_t           completion_status) {
  if (!pool || !sub || sync_file_fd < -1) {
    return FS_ERR_INVALID_ARG;
  }
  if (sync_file_fd >= 0) {
    /* Wait on real sync_file outside pool->mu so other slots can progress concurrently. */
    fs_fence_t wait_f = fs_fence_init(sub->dev);
    wait_f.sync_file_fd = sync_file_fd;
    wait_f.state        = FS_FENCE_UNSIGNALED;
    fs_status_t wst     = fs_fence_wait(&wait_f, 5000u);
    if (wst != FS_OK) {
      /* Hardware fence did not signal (e.g. timeout): NEVER retire slot prematurely! */
      return wst;
    }
  }

  std::lock_guard<std::mutex> lock(pool->mu);
  if (sub->slot_index >= pool->slots.size() || sub->token_id == 0u) {
    pool->stale_completion_rejections++;
    return FS_ERR_OWNERSHIP;
  }
  fs_iova_slot& slot = pool->slots[sub->slot_index];
  if ((slot.state != FS_IOVA_SLOT_INFLIGHT && slot.state != FS_IOVA_SLOT_CANCELED_DRAINING) ||
      slot.active_token_id != sub->token_id || slot.generation != sub->generation ||
      slot.active_fence_seq != sub->fence_seq) {
    pool->stale_completion_rejections++;
    fs_set_error(pool->ctx,
                 "stale/duplicate fence completion rejected on slot %u (gen=%llu vs active=%llu)",
                 sub->slot_index, static_cast<unsigned long long>(sub->generation),
                 static_cast<unsigned long long>(slot.generation));
    return FS_ERR_OWNERSHIP;
  }

  {
    std::lock_guard<std::mutex> clk(pool->ctx->mu);
    fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(slot.buf);
    if (rec && rec->iova_inflight_count > 0u) {
      rec->iova_inflight_count--;
    }
  }

  fs_tla_trace_complete_and_close(fs_dmabuf_record_from_pub_internal(slot.buf),
                                  slot.active_token_id, (completion_status == FS_OK) ? 1 : 0);
  slot.active_token_id  = 0u;
  slot.active_fence_seq = 0u;
  slot.active_dev       = FS_DEV_NONE;
  slot.canceled         = 0;
  slot.state            = FS_IOVA_SLOT_IDLE;
  pool->completed_drains++;

  sub->token_id = 0u;
  return (completion_status == FS_OK) ? FS_OK : completion_status;
}

fs_status_t fs_iova_pool_unpin_slot(fs_iova_pool_t* pool, uint32_t slot_index) {
  if (!pool) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  if (slot_index >= pool->slots.size()) {
    return FS_ERR_INVALID_ARG;
  }
  if (pool->hot_loop_active != 0) {
    pool->hot_loop_unmap_rejections++;
    fs_set_error(pool->ctx, "hot-loop unpin rejected on slot %u", slot_index);
    return FS_ERR_BUSY;
  }
  fs_iova_slot& slot = pool->slots[slot_index];
  if (slot.state == FS_IOVA_SLOT_UNPINNED) {
    pool->double_unpin_rejections++;
    fs_set_error(pool->ctx, "double-unpin rejected on slot %u", slot_index);
    return FS_ERR_OWNERSHIP;
  }
  if (slot.state == FS_IOVA_SLOT_INFLIGHT || slot.state == FS_IOVA_SLOT_CANCELED_DRAINING) {
    pool->premature_unpin_rejections++;
    fs_set_error(pool->ctx, "premature unpin rejected on slot %u (state=%s)", slot_index,
                 fs_iova_slot_state_name(slot.state));
    return FS_ERR_BUSY;
  }

  fs_status_t st = fs_dmabuf_unpin_all_devices(pool->ctx, slot.buf);
  if (st != FS_OK) {
    return st;
  }

  uint32_t unpinned_devs = 0u;
  for (int d = FS_DEV_TPU; d < FS_DEV_COUNT; ++d) {
    if ((slot.pinned_dev_mask & (1u << static_cast<uint32_t>(d))) != 0u) {
      unpinned_devs++;
    }
  }
  pool->upfront_unpin_count += unpinned_devs;
  slot.pinned_dev_mask       = 0u;
  slot.state                 = FS_IOVA_SLOT_UNPINNED;
  return FS_OK;
}

fs_status_t fs_iova_pool_unpin_all(fs_iova_pool_t* pool) {
  if (!pool) {
    return FS_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> lock(pool->mu);
  if (pool->hot_loop_active != 0 || fs_context_is_hot_loop_active(pool->ctx)) {
    pool->hot_loop_unmap_rejections++;
    fs_set_error(pool->ctx, "hot-loop unpin_all rejected");
    return FS_ERR_BUSY;
  }
  for (uint32_t i = 0u; i < pool->slots.size(); ++i) {
    if (pool->slots[i].state == FS_IOVA_SLOT_INFLIGHT ||
        pool->slots[i].state == FS_IOVA_SLOT_CANCELED_DRAINING) {
      pool->premature_unpin_rejections++;
      fs_set_error(pool->ctx, "premature unpin_all rejected: slot %u is %s", i,
                   fs_iova_slot_state_name(pool->slots[i].state));
      return FS_ERR_BUSY;
    }
    if (pool->slots[i].state == FS_IOVA_SLOT_IDLE && pool->slots[i].buf) {
      std::lock_guard<std::mutex> clk(pool->ctx->mu);
      fs_dmabuf_record*           rec = fs_dmabuf_record_from_pub_internal(pool->slots[i].buf);
      if (rec && (rec->active_access_count > 0u || rec->iova_inflight_count > 0u)) {
        pool->premature_unpin_rejections++;
        fs_set_error(pool->ctx, "premature unpin_all rejected: slot %u has active access", i);
        return FS_ERR_BUSY;
      }
    }
  }
  for (uint32_t i = 0u; i < pool->slots.size(); ++i) {
    fs_iova_slot& slot = pool->slots[i];
    if (slot.state == FS_IOVA_SLOT_IDLE && slot.buf) {
      fs_status_t st = fs_dmabuf_unpin_all_devices(pool->ctx, slot.buf);
      if (st != FS_OK) {
        return st;
      }
      uint32_t unpinned_devs = 0u;
      for (int d = FS_DEV_TPU; d < FS_DEV_COUNT; ++d) {
        if ((slot.pinned_dev_mask & (1u << static_cast<uint32_t>(d))) != 0u) {
          unpinned_devs++;
        }
      }
      pool->upfront_unpin_count += unpinned_devs;
      slot.pinned_dev_mask       = 0u;
      slot.state                 = FS_IOVA_SLOT_UNPINNED;
    }
  }
  return FS_OK;
}

fs_status_t fs_iova_pool_get_stats(const fs_iova_pool_t* pool, fs_iova_pool_stats_t* out_stats) {
  if (!pool || !out_stats) {
    return FS_ERR_INVALID_ARG;
  }
  std::memset(out_stats, 0, sizeof(*out_stats));

  auto*                       mpool = const_cast<fs_iova_pool_t*>(pool);
  std::lock_guard<std::mutex> lock(mpool->mu);

  out_stats->slot_count                  = static_cast<uint32_t>(pool->slots.size());
  out_stats->hot_loop_active             = pool->hot_loop_active;
  out_stats->upfront_pin_count           = pool->upfront_pin_count;
  out_stats->upfront_unpin_count         = pool->upfront_unpin_count;
  out_stats->hot_loop_map_count          = pool->hot_loop_map_count;
  out_stats->hot_loop_unmap_count        = pool->hot_loop_unmap_count;
  out_stats->hot_loop_map_rejections     = pool->hot_loop_map_rejections;
  out_stats->hot_loop_unmap_rejections   = pool->hot_loop_unmap_rejections;
  out_stats->premature_reuse_rejections  = pool->premature_reuse_rejections;
  out_stats->premature_unpin_rejections  = pool->premature_unpin_rejections;
  out_stats->stale_completion_rejections = pool->stale_completion_rejections;
  out_stats->double_unpin_rejections     = pool->double_unpin_rejections;
  out_stats->canceled_pending_drains     = pool->canceled_pending_drains;
  out_stats->completed_drains            = pool->completed_drains;
  out_stats->total_submissions           = pool->total_submissions;

  {
    std::lock_guard<std::mutex> clk(pool->ctx->mu);
    for (const fs_iova_slot& slot : pool->slots) {
      if (slot.state != FS_IOVA_SLOT_UNPINNED) {
        out_stats->pinned_slots++;
      }
      if (slot.state == FS_IOVA_SLOT_IDLE) {
        out_stats->idle_slots++;
      } else if (slot.state == FS_IOVA_SLOT_INFLIGHT) {
        out_stats->inflight_slots++;
      } else if (slot.state == FS_IOVA_SLOT_CANCELED_DRAINING) {
        out_stats->canceled_draining_slots++;
      }
      if (slot.buf) {
        out_stats->total_dma_sync_calls += slot.buf->dma_sync_count;
      }
    }
    out_stats->hot_loop_map_count        += pool->ctx->hot_loop_map_count;
    out_stats->hot_loop_unmap_count      += pool->ctx->hot_loop_unmap_count;
    out_stats->hot_loop_map_rejections   += pool->ctx->hot_loop_map_rejections;
    out_stats->hot_loop_unmap_rejections += pool->ctx->hot_loop_unmap_rejections;
  }

  return FS_OK;
}

const char* fs_cacheability_name(fs_cacheability_t cacheability) {
  switch (cacheability) {
    case FS_CACHE_CACHED: return "CACHED";
    case FS_CACHE_COHERENT: return "COHERENT";
    case FS_CACHE_UNCACHED: return "UNCACHED";
    default: return "UNKNOWN";
  }
}

const char* fs_coherency_policy_name(fs_coherency_policy_t policy) {
  switch (policy) {
    case FS_COHERENCY_POLICY_DEFAULT: return "DEFAULT";
    case FS_COHERENCY_POLICY_DEVICE_ONLY: return "DEVICE_ONLY";
    case FS_COHERENCY_POLICY_COHERENT: return "COHERENT";
    case FS_COHERENCY_POLICY_CACHED_SYNC: return "CACHED_SYNC";
    default: return "UNKNOWN";
  }
}

const char* fs_iova_slot_state_name(fs_iova_slot_state_t state) {
  switch (state) {
    case FS_IOVA_SLOT_UNPINNED: return "UNPINNED";
    case FS_IOVA_SLOT_IDLE: return "IDLE";
    case FS_IOVA_SLOT_INFLIGHT: return "INFLIGHT";
    case FS_IOVA_SLOT_CANCELED_DRAINING: return "CANCELED_DRAINING";
    default: return "UNKNOWN";
  }
}

} /* extern "C" */
