/*
 * fs_moe_stream - Contiguous MoE Flash Streaming, Exclusive-Lease LFU Cache,
 *                 DSpark Tiled Overlap Scheduler & Slack FP16 KV Ring ABI
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 header (zero external dependencies).
 * Implements Phase B of freesilicon/freesched#11:
 *   1. Per-layer fixed-stride .fspack contiguous expert packer & loader
 *      (16-byte ARM64 NEON / Vulkan sub-tensor alignment, 4 KiB page stride)
 *   2. Bounded parallel pread / Linux io_uring streamer into 2 MiB-aligned
 *      preallocated slot pool with exclusive per-slot leases
 *   3. Whole-run LFU slot cache (configurable 16/24/32 slots/layer) with
 *      deferred speculative admission (commit/rollback on DSpark acceptance)
 *   4. Coarse 2-barrier overlap scheduler + DSpark layer-major hit-first
 *      exact-union batched verification (miss tiles <= 8 experts)
 *   5. 1,024 + k physical slack FP16 KV ring buffer with atomic rollback cursor
 */
#ifndef FS_MOE_STREAM_H_
#define FS_MOE_STREAM_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants
 * ========================================================================= */

#define FS_FSPACK_MAGIC             0x4B505346u /* "FSPK" little-endian */
#define FS_FSPACK_VERSION           1u
#define FS_FSPACK_SUBTENSOR_ALIGN   16u         /* ARM64 NEON 16B SoA / Vulkan storage buffer */
#define FS_FSPACK_PAGE_ALIGN        4096u       /* 4 KiB contiguous page stride */
#define FS_FSPACK_MAX_SUBTENSORS    12u
#define FS_FSPACK_SUBTENSOR_NAME    32u

#define FS_MOE_SLOT_POOL_ALIGN      (2u * 1024u * 1024u) /* 2 MiB hugepage / DMA-BUF alignment */
#define FS_MOE_MAX_EXPERTS          256u
#define FS_MOE_MAX_TOP_K            16u
#define FS_MOE_MAX_DRAFT_K          8u
#define FS_MOE_MISS_TILE_MAX        8u
#define FS_MOE_DEFAULT_SLOTS        24u

/* =========================================================================
 * 1. Per-Layer Fixed-Stride .fspack Contiguous Expert Format
 * ========================================================================= */

typedef enum fs_subtensor_role {
  FS_SUBTENSOR_GATE        = 0,
  FS_SUBTENSOR_UP          = 1,
  FS_SUBTENSOR_DOWN        = 2,
  FS_SUBTENSOR_GATE_UP     = 3,
  FS_SUBTENSOR_SCALES      = 4,
  FS_SUBTENSOR_BIASES      = 5,
  FS_SUBTENSOR_CUSTOM      = 6
} fs_subtensor_role_t;

typedef struct fs_fspack_subtensor_desc {
  char     name[FS_FSPACK_SUBTENSOR_NAME];
  uint32_t role;         /* fs_subtensor_role_t */
  uint32_t ggml_type;    /* Raw quant type preserved without requantization */
  uint64_t rel_offset;   /* Byte offset relative to expert blob start (16-byte aligned) */
  uint64_t byte_size;    /* Exact raw byte length */
  uint32_t dims[4];      /* Optional tensor shape metadata */
} fs_fspack_subtensor_desc_t;

typedef struct fs_fspack_header {
  uint32_t magic;            /* FS_FSPACK_MAGIC */
  uint32_t version;          /* FS_FSPACK_VERSION */
  uint32_t layer_idx;        /* Physical MoE layer index */
  uint32_t num_experts;      /* e.g., 80 (PocketCoder-17B) or 128 (Inkling-2 / Gemma 4) */
  uint32_t subtensor_align;  /* >= FS_FSPACK_SUBTENSOR_ALIGN (power of two) */
  uint32_t page_align;       /* >= FS_FSPACK_PAGE_ALIGN (power of two) */
  uint32_t num_subtensors;   /* <= FS_FSPACK_MAX_SUBTENSORS */
  uint32_t header_crc32;     /* CRC32 over header (with header_crc32=0) + subtensor table */
  uint64_t data_offset;      /* Page-aligned byte offset where expert 0 starts */
  uint64_t expert_stride;    /* Page-aligned fixed stride per expert blob */
  uint64_t total_file_bytes; /* Expected exact file size = data_offset + num_experts*expert_stride */
} fs_fspack_header_t;

/*
 * Single-pass expert payload provider callback used by fs_fspack_pack_layer().
 * Copies the raw un-requantized bytes for (expert_idx, subtensor_idx) into dst.
 */
typedef fs_status_t (*fs_fspack_read_fn)(uint32_t expert_idx,
                                         uint32_t subtensor_idx,
                                         void*    dst,
                                         size_t   byte_size,
                                         void*    user_data);

typedef struct fs_fspack_pack_spec {
  uint32_t                          layer_idx;
  uint32_t                          num_experts;
  uint32_t                          subtensor_align; /* 0 -> FS_FSPACK_SUBTENSOR_ALIGN (16) */
  uint32_t                          page_align;      /* 0 -> FS_FSPACK_PAGE_ALIGN (4096) */
  uint32_t                          num_subtensors;
  const fs_fspack_subtensor_desc_t* subtensors;      /* byte_size/role/ggml_type/name required */
} fs_fspack_pack_spec_t;

typedef struct fs_fspack_file fs_fspack_file_t;

/*
 * Single-pass streaming repack into a per-layer contiguous .fspack file.
 * Computes 16-byte aligned sub-tensor relative offsets and page-aligned
 * expert_stride, writes header + contiguous expert blobs without requantization.
 */
fs_status_t fs_fspack_pack_layer(const char*                  out_path,
                                 const fs_fspack_pack_spec_t* spec,
                                 fs_fspack_read_fn            read_cb,
                                 void*                        user_data,
                                 fs_fspack_header_t*          out_header);

/* Opens and strictly validates header, CRC32, alignments, bounds, and file size. */
fs_status_t fs_fspack_open(const char* path, fs_fspack_file_t** out_file);
/*
 * Opens an .fspack region from an existing seekable file descriptor (e.g., Android SAF /
 * ContentResolver fd or embedded offset) without requiring a filesystem path.
 * Strictly validates base_offset, byte_length, header CRC32, alignments, and
 * header.total_file_bytes <= byte_length.
 * On success with take_ownership != 0, fs_fspack_close() closes fd; on failure, fd is
 * not closed (caller retains ownership).
 */
fs_status_t fs_fspack_open_fd(int                fd,
                              uint64_t           base_offset,
                              uint64_t           byte_length,
                              int                take_ownership,
                              fs_fspack_file_t** out_file);
void        fs_fspack_close(fs_fspack_file_t* file);

const fs_fspack_header_t*         fs_fspack_header(const fs_fspack_file_t* file);
const fs_fspack_subtensor_desc_t* fs_fspack_subtensor(const fs_fspack_file_t* file, uint32_t idx);
int                               fs_fspack_fd(const fs_fspack_file_t* file);
uint64_t                          fs_fspack_base_offset(const fs_fspack_file_t* file);
uint64_t                          fs_fspack_byte_length(const fs_fspack_file_t* file);
fs_status_t                       fs_fspack_expert_offset(const fs_fspack_file_t* file,
                                                          uint32_t                expert_idx,
                                                          uint64_t*               out_file_offset,
                                                          uint64_t*               out_stride);

/* =========================================================================
 * 2. Bounded Parallel pread / io_uring Streamer + Exclusive-Lease LFU Cache
 * ========================================================================= */

typedef enum fs_io_backend_mode {
  FS_IO_PREAD_BUFFERED   = 0, /* Portable macOS/Linux bounded parallel pread */
  FS_IO_URING_BUFFERED   = 1, /* Linux io_uring buffered (falls back to pread if ENOSYS) */
  FS_IO_URING_DIRECT     = 2  /* Linux io_uring + O_DIRECT (falls back to pread if unsupported) */
} fs_io_backend_mode_t;

typedef struct fs_moe_stream_config {
  uint32_t             struct_size;      /* Optional: sizeof(fs_moe_stream_config_t) or 0 */
  uint32_t             slot_count;       /* Configurable: 16, 24, 32 (0 -> 24) */
  uint32_t             io_threads;       /* Bounded parallel readers: 1..8 (0 -> 4) */
  uint32_t             queue_depth;      /* io_uring SQ/CQ depth: 1,2,4,8 (0 -> 4) */
  fs_io_backend_mode_t io_mode;          /* pread / io_uring buffered / io_uring O_DIRECT */
  uint32_t             miss_tile_max;    /* <= FS_MOE_MISS_TILE_MAX (0 -> 8) */
} fs_moe_stream_config_t;

/*
 * Accelerator consumer lease token (generation-safe slot retirement, #18).
 * `generation` identifies the slot reservation that published the bytes and
 * `token_id` uniquely identifies this one consumer reference: retirement via
 * fs_moe_streamer_release_lease() succeeds exactly once per token_id, so a
 * stale copy can never retire another consumer's reference. The slot's
 * backing storage is never recycled or mutated while any lease token for its
 * current generation is live.
 */
typedef struct fs_slot_lease {
  uint32_t slot_idx;
  uint32_t expert_id;
  uint64_t generation;    /* Slot reservation generation that published these bytes */
  void*    data_ptr;      /* 2 MiB-aligned slot base pointer */
  uint64_t byte_size;     /* Valid expert_stride bytes */
  int      is_speculative;/* 1 if loaded into transient speculative slot pending commit */
  uint64_t token_id;      /* Unique accelerator consumer retirement token (0 = retired) */
} fs_slot_lease_t;

/*
 * Generation-safe slot reservation (#18). A reservation alone is NOT a
 * lifetime: it names one (slot_idx, generation) pair and stays valid only
 * while that generation is the slot's current reservation. Retiring every
 * reference of a generation (its I/O token plus every accelerator lease
 * token) is what permits the slot's backing storage to be recycled.
 */
typedef struct fs_slot_reservation {
  uint32_t slot_idx;
  uint32_t expert_id;
  uint64_t generation;    /* Monotonic per-slot reservation generation (0 = invalid) */
  int      needs_io;      /* 1 if a miss: caller must run & complete the I/O token */
  int      is_speculative;/* 1 if reserved from the transient speculative staging pool */
} fs_slot_reservation_t;

/*
 * I/O completion/cancel retirement token (#18), distinct from accelerator
 * lease tokens. Readers write ONLY into `staging_ptr` (never directly into
 * slot storage); fs_moe_streamer_complete_io() publishes staging bytes into
 * the slot solely if this token is still the slot's live I/O reference for
 * its current generation and the reservation was not cancelled/evicted.
 * Exactly one of fs_moe_streamer_complete_io() / fs_moe_streamer_retire_io()
 * may retire a token; any later (stale or duplicate) call is rejected with
 * FS_ERR_OWNERSHIP and publishes nothing. Only the token holder retires it:
 * cancellation/eviction merely mark the reservation, so in-flight staging
 * writes never race a recycled slot.
 */
typedef struct fs_io_token {
  uint32_t slot_idx;
  uint32_t expert_id;
  uint64_t generation;    /* Reservation generation this read was issued for */
  uint64_t token_id;      /* Unique I/O retirement token (0 = retired / no I/O) */
  void*    staging_ptr;   /* Reader-owned staging buffer (byte_size bytes) */
  uint64_t byte_size;     /* Valid expert_stride bytes to read */
  uint64_t file_offset;   /* Absolute .fspack byte offset of the expert blob */
} fs_io_token_t;

typedef struct fs_moe_stream_stats {
  uint64_t total_requests;
  uint64_t cache_hits;
  uint64_t cache_misses;
  uint64_t bytes_read;
  uint64_t io_ops;
  uint64_t io_wait_us;
  uint64_t overlap_compute_us;
  uint64_t overlap_saved_us;
  uint64_t miss_tiles_executed;
  uint64_t lease_contentions;
  uint64_t speculative_commits;
  uint64_t speculative_rollbacks;
  uint64_t speculative_evictions_prevented;
  uint32_t active_leases;
  uint32_t resident_slots;
  fs_io_backend_mode_t active_io_mode;
  /* Generation-safe retirement accounting (#18) */
  uint64_t stale_io_discards;   /* Completions discarded: generation mismatch / cancelled */
  uint64_t io_retirements;      /* I/O tokens retired exactly once */
  uint64_t accel_retirements;   /* Accelerator lease tokens retired exactly once */
  uint64_t deferred_recycles;   /* Cancel/evict marks deferred by live I/O or consumer refs */
  uint64_t slot_recycles;       /* Slots recycled after I/O + all consumers retired */
  uint32_t pending_retire_slots;/* Slots marked for retirement, awaiting refs to drain */
} fs_moe_stream_stats_t;

typedef struct fs_moe_streamer fs_moe_streamer_t;

fs_moe_stream_config_t fs_moe_stream_config_default(void);

fs_status_t fs_moe_streamer_create(const fs_fspack_file_t*       pack,
                                   const fs_moe_stream_config_t* cfg,
                                   fs_moe_streamer_t**           out_streamer);
void        fs_moe_streamer_destroy(fs_moe_streamer_t* streamer);
void        fs_moe_streamer_reset_stats(fs_moe_streamer_t* streamer);
fs_status_t fs_moe_streamer_get_stats(const fs_moe_streamer_t* streamer,
                                      fs_moe_stream_stats_t*   out_stats);

/*
 * Exclusive per-slot lease acquisition for a single expert (hits served zero-I/O,
 * misses streamed via bounded pread/io_uring into an unleased LFU-victim slot).
 * Slot cannot be evicted or reassigned until fs_moe_streamer_release_lease() is called
 * (and optional consumer fence is signaled).
 */
fs_status_t fs_moe_streamer_acquire_expert(fs_moe_streamer_t* streamer,
                                           uint32_t           expert_id,
                                           int                speculative,
                                           fs_slot_lease_t*   out_lease);

/*
 * Retires one accelerator consumer lease token (exact-single retirement:
 * the token_id must still be live for the lease's generation) after the
 * optional consumer fence signals. Recycling of a cancelled/evicted slot is
 * deferred until this retirement drops the last consumer reference AND the
 * slot's I/O token has also retired.
 */
fs_status_t fs_moe_streamer_release_lease(fs_moe_streamer_t* streamer,
                                          fs_slot_lease_t*   lease,
                                          const fs_fence_t*  consumer_fence);

/*
 * Generation-safe asynchronous reservation protocol (#18), for callers whose
 * pread workers and accelerator consumers complete out of order.
 * fs_moe_streamer_acquire_expert() above is the synchronous composition of
 * reserve -> read_reserved -> complete_io -> acquire_accel_lease.
 *
 * reserve_expert: on a resident hit, needs_io=0 and the I/O token is zeroed.
 * On a miss, an unleased, fully-retired victim slot is reserved under a new
 * monotonic generation with one live I/O token; slots with in-flight I/O,
 * live consumer leases, or a pending retirement are never chosen (FS_ERR_BUSY
 * if none is recyclable).
 */
fs_status_t fs_moe_streamer_reserve_expert(fs_moe_streamer_t*     streamer,
                                           uint32_t               expert_id,
                                           int                    speculative,
                                           fs_slot_reservation_t* out_reservation,
                                           fs_io_token_t*         out_io_token);

/*
 * Performs the bounded storage read for a live I/O token into its staging
 * buffer (slot storage is untouched). Returns the I/O status to pass to
 * fs_moe_streamer_complete_io(); does not itself retire the token. Readers
 * may instead fill staging_ptr themselves (e.g. an external async engine).
 * Returns FS_ERR_BUSY if another thread is already reading the same live
 * token (the staging buffer is single-owner per token), FS_ERR_OWNERSHIP if
 * the token is stale or its expert_id does not match the loading expert.
 */
fs_status_t fs_moe_streamer_read_reserved(fs_moe_streamer_t* streamer,
                                          const fs_io_token_t* io_token);

/*
 * Retires the I/O token exactly once. With io_status == FS_OK, staging bytes
 * are published into the slot ONLY if the token is still the slot's live I/O
 * reference, its generation and expert_id match the slot's current
 * reservation, and the reservation was not cancelled/evicted; otherwise the
 * bytes are discarded (stale_io_discards++) and FS_ERR_OWNERSHIP is returned.
 * A non-OK io_status retires without publishing and is returned verbatim.
 * Stale/duplicate tokens (token_id not live) return FS_ERR_OWNERSHIP and
 * publish nothing. If read_reserved is still filling staging for this live
 * token, FS_ERR_BUSY is returned and the token is NOT retired (retry after
 * the read returns). On return the token is always zeroed if it was live.
 */
fs_status_t fs_moe_streamer_complete_io(fs_moe_streamer_t* streamer,
                                        fs_io_token_t*     io_token,
                                        fs_status_t        io_status);

/*
 * Reader-side cancel/abandon: retires the I/O token exactly once without
 * publishing (FS_OK if it was live, FS_ERR_OWNERSHIP if stale/duplicate,
 * FS_ERR_BUSY if read_reserved is still filling staging for this token).
 * Deferred slot recycling runs once consumer references also reach zero.
 */
fs_status_t fs_moe_streamer_retire_io(fs_moe_streamer_t* streamer,
                                      fs_io_token_t*     io_token);

/*
 * Cancels a reservation (loading or resident): the slot generation is marked
 * for retirement and hidden from new hits/leases, but its backing storage is
 * recycled only after its I/O token and every accelerator lease retire.
 * Zeroes the reservation on success; FS_ERR_OWNERSHIP if it is stale.
 */
fs_status_t fs_moe_streamer_cancel_reservation(fs_moe_streamer_t*     streamer,
                                               fs_slot_reservation_t* reservation);

/*
 * Evicts a resident or loading expert with the same deferred-recycle
 * semantics as cancel_reservation. FS_ERR_NOT_FOUND if not present.
 */
fs_status_t fs_moe_streamer_evict_expert(fs_moe_streamer_t* streamer,
                                         uint32_t           expert_id);

/*
 * Takes one accelerator consumer lease token on a published reservation
 * (I/O completed, generation current, not cancelled/evicted). Any number of
 * distinct lease tokens may be live per generation; each retires exactly
 * once via fs_moe_streamer_release_lease().
 */
fs_status_t fs_moe_streamer_acquire_accel_lease(fs_moe_streamer_t*           streamer,
                                                const fs_slot_reservation_t* reservation,
                                                fs_slot_lease_t*             out_lease);

/*
 * Deferred speculative LFU admission (DSpark invariant):
 *   - begin_speculative: starts recording speculative expert hits/misses without mutating
 *     committed LFU counts or permanently evicting hot experts.
 *   - commit_speculative: commits frequency updates & slot admissions ONLY for the first
 *     `accepted_tokens` tokens of the draft batch (with their routed expert IDs).
 *   - rollback_speculative: discards all speculative counts & transient slots.
 */
fs_status_t fs_moe_streamer_begin_speculative(fs_moe_streamer_t* streamer);
fs_status_t fs_moe_streamer_commit_speculative(fs_moe_streamer_t* streamer,
                                               const uint32_t*    accepted_expert_ids,
                                               uint32_t           accepted_count);
fs_status_t fs_moe_streamer_rollback_speculative(fs_moe_streamer_t* streamer);

/* Diagnostic helper: returns 1 if expert_id is currently resident in the committed LFU cache. */
int      fs_moe_streamer_is_resident(const fs_moe_streamer_t* streamer, uint32_t expert_id);
uint64_t fs_moe_streamer_expert_freq(const fs_moe_streamer_t* streamer, uint32_t expert_id);

/* =========================================================================
 * 3. Coarse 2-Barrier Overlap Scheduler + DSpark Layer-Major Union Planner
 * ========================================================================= */

typedef struct fs_dspark_union_entry {
  uint32_t expert_id;
  uint32_t token_mask;   /* Bit t set if candidate token t in [0..k) selected expert_id */
  uint32_t ref_count;    /* Number of candidate tokens selecting this expert */
  int      is_cache_hit; /* 1 if resident in LFU cache at plan time */
} fs_dspark_union_entry_t;

typedef struct fs_dspark_layer_plan {
  uint32_t                k_tokens;       /* 1..FS_MOE_MAX_DRAFT_K */
  uint32_t                top_k;          /* <= FS_MOE_MAX_TOP_K */
  uint32_t                union_count;    /* Total unique experts across k tokens */
  uint32_t                hit_count;      /* Resident experts served in Barrier 1 overlap */
  uint32_t                miss_count;     /* Non-resident experts streamed in <=8 tiles */
  uint32_t                num_miss_tiles; /* ceil(miss_count / miss_tile_max) */
  uint32_t                miss_tile_max;
  /* Ordered hit-first: [0..hit_count) are hits, [hit_count..union_count) are misses */
  fs_dspark_union_entry_t entries[FS_MOE_MAX_EXPERTS];
} fs_dspark_layer_plan_t;

/*
 * Computes exact union of routed experts across `k_tokens` candidate tokens,
 * partitioned hit-first so resident hits execute before tiled miss streaming
 * (eliminating intra-batch self-eviction).
 */
fs_status_t fs_moe_plan_dspark_union(const fs_moe_streamer_t* streamer,
                                     const uint32_t*          routed_ids, /* [k_tokens * top_k] */
                                     uint32_t                 k_tokens,
                                     uint32_t                 top_k,
                                     fs_dspark_layer_plan_t*  out_plan);

/* Callbacks invoked by the coarse 2-barrier overlap scheduler */
typedef fs_status_t (*fs_shared_mlp_fn)(void* user_data);
typedef fs_status_t (*fs_expert_compute_fn)(const fs_dspark_union_entry_t* entry,
                                            const fs_slot_lease_t*         lease,
                                            void*                          user_data);

/*
 * Coarse 2-barrier overlapped MoE layer execution:
 *   Barrier 1 -> Plan hit-first union; launch bounded parallel reads for miss_tile[0]
 *                WHILE concurrently running shared_mlp_cb (if non-NULL) AND all
 *                cached routed hits via expert_cb.
 *   Barrier 2 -> Join miss_tile[0] reads -> run expert_cb on tile's missed experts
 *                (pipelining next miss tile if miss_count > miss_tile_max) ->
 *                release all exclusive slot leases.
 *
 * When `speculative != 0`, uses deferred speculative admission (caller must subsequently
 * call fs_moe_streamer_commit_speculative or fs_moe_streamer_rollback_speculative).
 */
fs_status_t fs_moe_execute_layer_overlap(fs_moe_streamer_t*            streamer,
                                         const fs_dspark_layer_plan_t* plan,
                                         int                           speculative,
                                         fs_shared_mlp_fn              shared_mlp_cb,
                                         fs_expert_compute_fn          expert_cb,
                                         void*                         user_data);

/* =========================================================================
 * 4. 1,024 + k Physical Slack FP16 KV Ring Buffer with Rollback Cursor
 * ========================================================================= */

typedef struct fs_kv_slack_config {
  uint32_t struct_size;     /* Optional: sizeof(fs_kv_slack_config_t) or 0 */
  uint32_t num_layers;      /* Logical KV visits / layers */
  uint32_t kv_dim;          /* head_count_kv * head_dim */
  uint32_t window_size;     /* Sliding window size (0 -> 1024) */
  uint32_t slack_k;         /* Extra physical rows for speculative writes (0 -> 16) */
  uint32_t max_full_ctx;    /* Capacity for non-SWA full-attention layers */
  const uint8_t* is_sliding;/* Optional [num_layers] mask (NULL -> all sliding) */
} fs_kv_slack_config_t;

typedef struct fs_kv_slack_ring fs_kv_slack_ring_t;

fs_kv_slack_config_t fs_kv_slack_config_default(void);

fs_status_t fs_kv_slack_ring_create(const fs_kv_slack_config_t* cfg,
                                    fs_kv_slack_ring_t**        out_ring);
void        fs_kv_slack_ring_destroy(fs_kv_slack_ring_t* ring);
void        fs_kv_slack_ring_reset(fs_kv_slack_ring_t* ring);

/* Appends K,V (converting F32 -> IEEE-754 FP16) at abs_pos. */
fs_status_t fs_kv_slack_ring_append_f32(fs_kv_slack_ring_t* ring,
                                        uint32_t            layer_idx,
                                        uint32_t            abs_pos,
                                        const float*        k_f32,
                                        const float*        v_f32);

/* Appends raw IEEE-754 FP16 K,V at abs_pos. */
fs_status_t fs_kv_slack_ring_append_f16(fs_kv_slack_ring_t* ring,
                                        uint32_t            layer_idx,
                                        uint32_t            abs_pos,
                                        const uint16_t*     k_f16,
                                        const uint16_t*     v_f16);

/* Speculative draft transaction with atomic rollback cursor (zero live-window clobber). */
fs_status_t fs_kv_slack_ring_begin_speculative(fs_kv_slack_ring_t* ring,
                                               uint32_t            layer_idx);
fs_status_t fs_kv_slack_ring_commit_speculative(fs_kv_slack_ring_t* ring,
                                                uint32_t            layer_idx,
                                                uint32_t            accepted_tokens);
fs_status_t fs_kv_slack_ring_rollback_speculative(fs_kv_slack_ring_t* ring,
                                                  uint32_t            layer_idx);

/* Reads chronological visible window up to current_abs_pos (converts FP16 -> F32). */
fs_status_t fs_kv_slack_ring_read_window_f32(const fs_kv_slack_ring_t* ring,
                                             uint32_t                  layer_idx,
                                             uint32_t                  current_abs_pos,
                                             uint32_t                  max_out_tokens,
                                             float*                    out_k_f32,
                                             float*                    out_v_f32,
                                             uint32_t*                 out_abs_positions,
                                             uint32_t*                 out_count);

uint32_t fs_kv_slack_ring_physical_rows(const fs_kv_slack_ring_t* ring, uint32_t layer_idx);
uint32_t fs_kv_slack_ring_committed_pos(const fs_kv_slack_ring_t* ring, uint32_t layer_idx);
uint64_t fs_kv_slack_ring_total_bytes(const fs_kv_slack_ring_t* ring);

/* =========================================================================
 * 5. METH-01 Distributional Parity Gate (Delta-NLL & Top-1 Exact Match)
 * ========================================================================= */

typedef struct fs_meth01_parity {
  double   max_abs_logit_err;
  double   ref_nll;
  double   cand_nll;
  double   delta_nll;       /* |cand_nll - ref_nll| */
  uint32_t ref_top1;
  uint32_t cand_top1;
  int      top1_exact_match;/* 1 if ref_top1 == cand_top1 */
} fs_meth01_parity_t;

fs_status_t fs_compute_meth01_parity(const float*        cand_logits,
                                     const float*        ref_logits,
                                     uint32_t            vocab_size,
                                     uint32_t            target_token,
                                     fs_meth01_parity_t* out_parity);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_MOE_STREAM_H_ */
