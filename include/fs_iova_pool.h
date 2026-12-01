/*
 * fs_iova_pool - Upfront IOVA Pool Pinning, Fence-Drain Guards & Coherency Policy
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 public ABI header (zero external or vendor dependencies).
 *
 * Design invariants (Linux DMA-BUF + sync_file + Pixel 10 / laguna unified memory):
 *   1. Upfront IOVA Pinning & Zero Hot-Loop Mapping:
 *      All pool buffers are allocated and mapped into participating accelerator
 *      IOVA spaces (e.g. EDGETPU_MAP_DMABUF / VK_KHR_external_memory_fd) before
 *      entering the active decode/inference loop. While hot-loop mode is active,
 *      any dynamic map or unmap fails closed (FS_ERR_BUSY), guaranteeing
 *      hot_loop_map_count == 0 && hot_loop_unmap_count == 0.
 *   2. Pinning != Synchronization (Fence-Drain Safety Guard):
 *      Keeping a buffer pinned does not serialize hardware access. Every slot
 *      enforces monotonic generation + device-fence drain before the slot may
 *      be reused or unpinned/destroyed - including after cancel(). A canceled
 *      in-flight submission enters CANCELED_DRAINING and stays quarantined until
 *      its late device fence retires.
 *   3. Cacheability & Coherency Policy:
 *      - UNCACHED allocations are hard-banned by default (FS_ERR_UNSUPPORTED)
 *        unless explicitly opted in via FS_ALLOC_ALLOW_UNCACHED_OPT_IN.
 *      - Per-buffer and per-importer coherency policy selects:
 *          * FS_COHERENCY_POLICY_DEVICE_ONLY: device-to-device handoffs emit
 *            0 DMA_BUF_IOCTL_SYNC calls (fence-only ordering, zero CPU wakeup).
 *          * FS_COHERENCY_POLICY_COHERENT: hardware I/O coherent (0 manual
 *            CPU cache maintenance calls, fence ordering).
 *          * FS_COHERENCY_POLICY_CACHED_SYNC: CPU-touched cached buffers use
 *            explicit DMA_BUF_IOCTL_SYNC start/end brackets ONLY around CPU
 *            accesses (0 syncs on pure device-to-device handoffs).
 */
#ifndef FS_IOVA_POOL_H_
#define FS_IOVA_POOL_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FS_IOVA_POOL_MAX_SLOTS 256u

/* =========================================================================
 * Cacheability & Per-Buffer / Per-Importer Coherency Policy
 * ========================================================================= */

typedef enum fs_cacheability {
  FS_CACHE_CACHED   = 0, /* Standard write-back cached DMA-BUF (default) */
  FS_CACHE_COHERENT = 1, /* Hardware I/O coherent DMA-BUF */
  FS_CACHE_UNCACHED = 2  /* Hard-banned by default unless explicit opt-in flag set */
} fs_cacheability_t;

typedef enum fs_coherency_policy {
  FS_COHERENCY_POLICY_DEFAULT     = 0, /* Legacy freesched handoff behavior */
  FS_COHERENCY_POLICY_DEVICE_ONLY = 1, /* Device-to-device IIF / GPU<->TPU: 0 DMA_BUF_IOCTL_SYNC */
  FS_COHERENCY_POLICY_COHERENT    = 2, /* Hardware I/O coherent: 0 manual CPU syncs, fence-only */
  FS_COHERENCY_POLICY_CACHED_SYNC = 3  /* Explicit DMA_BUF_IOCTL_SYNC brackets ONLY on CPU touches */
} fs_coherency_policy_t;

enum fs_iova_alloc_flags {
  FS_ALLOC_FLAGS_NONE            = 0u,
  FS_ALLOC_ALLOW_UNCACHED_OPT_IN = (1u << 0) /* Explicit override required for FS_CACHE_UNCACHED */
};

/* =========================================================================
 * Upfront Pinned IOVA Pool & Fence-Drain Types
 * ========================================================================= */

typedef enum fs_iova_slot_state {
  FS_IOVA_SLOT_UNPINNED          = 0, /* Not pinned (initial or cleanly unpinned after drain) */
  FS_IOVA_SLOT_IDLE              = 1, /* Pinned and drained; safe to submit or unpin */
  FS_IOVA_SLOT_INFLIGHT          = 2, /* Active hardware submission pending fence completion */
  FS_IOVA_SLOT_CANCELED_DRAINING = 3  /* Canceled while in flight; quarantined until late fence drains */
} fs_iova_slot_state_t;

typedef struct fs_iova_pool_config {
  uint32_t              struct_size;      /* Optional: sizeof(fs_iova_pool_config_t) or 0 */
  uint32_t              slot_count;       /* Number of upfront pinned slots (1..FS_IOVA_POOL_MAX_SLOTS) */
  size_t                slot_bytes;       /* Usable byte size per slot (> 0) */
  fs_dev_t              initial_owner;    /* Initial owner device for each slot */
  uint32_t              pin_dev_mask;     /* Bitmask of (1u << fs_dev_t) devices to pin upfront */
  uint32_t              buf_flags;        /* Optional enum fs_buf_flags (FS_BUF_ZERO_INIT, etc.) */
  fs_cacheability_t     cacheability;     /* Default FS_CACHE_CACHED; FS_CACHE_UNCACHED banned by default */
  fs_coherency_policy_t coherency_policy; /* Per-buffer coherency policy */
  uint32_t              alloc_flags;      /* Bitmask of enum fs_iova_alloc_flags */
} fs_iova_pool_config_t;

typedef struct fs_iova_submission {
  uint32_t slot_index; /* Pool slot index */
  fs_dev_t dev;        /* Device executing this submission */
  uint64_t generation; /* Monotonic slot generation bound to this submission */
  uint64_t token_id;   /* Unique non-zero retirement token (cleared on retire) */
  uint64_t fence_seq;  /* Monotonic fence sequence number */
  int      canceled;   /* 1 if fs_iova_pool_cancel() was requested */
} fs_iova_submission_t;

typedef struct fs_iova_pool_stats {
  uint32_t slot_count;
  uint32_t pinned_slots;
  uint32_t idle_slots;
  uint32_t inflight_slots;
  uint32_t canceled_draining_slots;
  int      hot_loop_active;
  uint64_t upfront_pin_count;
  uint64_t upfront_unpin_count;
  uint64_t hot_loop_map_count;
  uint64_t hot_loop_unmap_count;
  uint64_t hot_loop_map_rejections;
  uint64_t hot_loop_unmap_rejections;
  uint64_t premature_reuse_rejections;
  uint64_t premature_unpin_rejections;
  uint64_t stale_completion_rejections;
  uint64_t double_unpin_rejections;
  uint64_t canceled_pending_drains;
  uint64_t completed_drains;
  uint64_t total_submissions;
  uint64_t total_dma_sync_calls;
} fs_iova_pool_stats_t;

typedef struct fs_iova_pool fs_iova_pool_t;

/* =========================================================================
 * Context-Level Hot-Loop & Coherency Policy API
 * ========================================================================= */

/*
 * Enable or disable active hot-loop mode on a freesched context.
 * While active (active != 0), any dynamic backend DMA-BUF map or unmap fails
 * closed with FS_ERR_BUSY so hot_loop_map_count and hot_loop_unmap_count stay 0.
 */
fs_status_t fs_context_set_hot_loop_mode(fs_context_t* ctx, int active);
int         fs_context_is_hot_loop_active(const fs_context_t* ctx);

fs_status_t fs_context_get_iova_stats(const fs_context_t* ctx,
                                      uint64_t*           out_upfront_pins,
                                      uint64_t*           out_upfront_unpins,
                                      uint64_t*           out_hot_loop_maps,
                                      uint64_t*           out_hot_loop_unmaps,
                                      uint64_t*           out_hot_loop_map_rejects,
                                      uint64_t*           out_hot_loop_unmap_rejects);

/*
 * Allocate a DMA-BUF with explicit cacheability and coherency policy.
 * Rejects FS_CACHE_UNCACHED with FS_ERR_UNSUPPORTED unless alloc_flags includes
 * FS_ALLOC_ALLOW_UNCACHED_OPT_IN.
 */
fs_status_t fs_buffer_alloc_with_policy(fs_context_t*         ctx,
                                        size_t                size_bytes,
                                        fs_dev_t              initial_owner,
                                        uint32_t              buf_flags,
                                        fs_cacheability_t     cacheability,
                                        fs_coherency_policy_t policy,
                                        uint32_t              alloc_flags,
                                        fs_dmabuf_t**         out_buf);

/*
 * Configure or query per-buffer and per-importer coherency policies.
 * Per-importer overrides let individual devices (e.g. GPU vs TPU vs CPU) specify
 * their coherency contract without forcing global CPU cache maintenance.
 */
fs_status_t fs_buffer_set_coherency_policy(fs_context_t*         ctx,
                                           fs_dmabuf_t*          buf,
                                           fs_coherency_policy_t policy);
fs_coherency_policy_t fs_buffer_get_coherency_policy(const fs_context_t* ctx,
                                                     const fs_dmabuf_t*  buf);

fs_status_t fs_buffer_set_importer_coherency(fs_context_t*         ctx,
                                             fs_dmabuf_t*          buf,
                                             fs_dev_t              importer_dev,
                                             fs_coherency_policy_t policy);
fs_coherency_policy_t fs_buffer_get_importer_coherency(const fs_context_t* ctx,
                                                       const fs_dmabuf_t*  buf,
                                                       fs_dev_t            importer_dev);

fs_cacheability_t fs_buffer_get_cacheability(const fs_context_t* ctx, const fs_dmabuf_t* buf);

/*
 * Explicit CPU access sync brackets respecting coherency policy:
 *   - CACHED_SYNC / DEFAULT: emits DMA_BUF_IOCTL_SYNC(START/END | rw_flags)
 *     and enforces balanced begin/end pairs.
 *   - COHERENT: succeeds with 0 DMA_BUF_IOCTL_SYNC calls.
 *   - DEVICE_ONLY: fails closed with FS_ERR_UNSUPPORTED (0 sync calls).
 */
fs_status_t fs_buffer_cpu_sync_begin(fs_context_t* ctx, fs_dmabuf_t* buf, uint32_t rw_flags);
fs_status_t fs_buffer_cpu_sync_end(fs_context_t* ctx, fs_dmabuf_t* buf, uint32_t rw_flags);

/* Upfront-pin a standalone buffer into all devices in dev_mask before hot-loop. */
fs_status_t fs_buffer_pin_devices(fs_context_t* ctx, fs_dmabuf_t* buf, uint32_t dev_mask);

/* =========================================================================
 * Upfront Pinned IOVA Pool & Fence-Drain State Machine API
 * ========================================================================= */

fs_iova_pool_config_t fs_iova_pool_config_default(void);

fs_status_t fs_iova_pool_create(fs_context_t*                ctx,
                                const fs_iova_pool_config_t* cfg,
                                fs_iova_pool_t**             out_pool);

/*
 * Destroy the pool and release/unpin all backing buffers.
 * Fails closed with FS_ERR_BUSY if hot-loop mode is active or ANY slot still
 * has unsignaled in-flight or canceled-draining fences (Pinning != Sync).
 */
fs_status_t fs_iova_pool_destroy(fs_iova_pool_t* pool);

fs_status_t fs_iova_pool_enter_hot_loop(fs_iova_pool_t* pool);
fs_status_t fs_iova_pool_exit_hot_loop(fs_iova_pool_t* pool);

fs_dmabuf_t*         fs_iova_pool_slot_buffer(fs_iova_pool_t* pool, uint32_t slot_index);
fs_iova_slot_state_t fs_iova_pool_slot_state(const fs_iova_pool_t* pool, uint32_t slot_index);
uint64_t             fs_iova_pool_slot_generation(const fs_iova_pool_t* pool, uint32_t slot_index);

/* Finds a pinned IDLE slot (never returns INFLIGHT or CANCELED_DRAINING). */
fs_status_t fs_iova_pool_acquire_idle_slot(fs_iova_pool_t* pool, uint32_t* out_slot_index);

/*
 * Submit work on a specific pinned slot.
 * Rejects with FS_ERR_BUSY if the slot is not IDLE (prevents premature reuse
 * of in-flight or canceled-draining slots), or if `dev` was not pinned upfront
 * while hot-loop mode is active.
 */
fs_status_t fs_iova_pool_submit(fs_iova_pool_t*       pool,
                                uint32_t              slot_index,
                                fs_dev_t              dev,
                                fs_iova_submission_t* out_sub);

/*
 * Cancel an in-flight submission. Transitions the slot to CANCELED_DRAINING:
 * the slot remains quarantined (cannot be reused or unpinned) until its late
 * device fence retires via fs_iova_pool_signal_fence().
 */
fs_status_t fs_iova_pool_cancel(fs_iova_pool_t* pool, fs_iova_submission_t* sub);

/*
 * Signal/retire the device fence for a submission (in-order, out-of-order, or
 * late completion of a canceled submission). Rejects stale generation or
 * duplicate completions with FS_ERR_OWNERSHIP without corrupting active work.
 * If sync_file_fd >= 0 on Linux, waits on the sync_file before retiring.
 */
fs_status_t fs_iova_pool_signal_fence(fs_iova_pool_t*       pool,
                                      fs_iova_submission_t* sub,
                                      int                   sync_file_fd,
                                      fs_status_t           completion_status);

/*
 * Explicitly unpin one slot or all pinned slots (only outside hot-loop mode).
 * Fails closed with FS_ERR_BUSY if any fence is still in flight or draining,
 * and FS_ERR_OWNERSHIP on double-unpin.
 */
fs_status_t fs_iova_pool_unpin_slot(fs_iova_pool_t* pool, uint32_t slot_index);
fs_status_t fs_iova_pool_unpin_all(fs_iova_pool_t* pool);

fs_status_t fs_iova_pool_get_stats(const fs_iova_pool_t* pool, fs_iova_pool_stats_t* out_stats);

const char* fs_cacheability_name(fs_cacheability_t cacheability);
const char* fs_coherency_policy_name(fs_coherency_policy_t policy);
const char* fs_iova_slot_state_name(fs_iova_slot_state_t state);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_IOVA_POOL_H_ */
