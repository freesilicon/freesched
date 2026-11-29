/*
 * fs_android_sdk - Unrooted Android app SDK surface for FreeSched
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 public ABI header (zero external dependencies).
 *
 * Design invariants for unrooted Android apps:
 *   1. Owned (fd, offset, length) contract only. No pathname is ever
 *      required, so the same code path serves an app-private file in
 *      getNoBackupFilesDir() and a seekable ContentResolver /
 *      Storage Access Framework descriptor. Scoped Storage and FUSE
 *      pathname failures cannot occur because no path is opened.
 *   2. Bounded pread / preadv worker pool with a configurable byte
 *      budget. This SDK performs zero async-ring syscalls and zero
 *      async-ring feature probing (see the source-audit script).
 *   3. Explicit close, cancel, and checkpoint-resume lifecycle built
 *      on the generation-safe reservation/retirement tokens of
 *      fs_moe_stream.h (issue #18): cancel marks a generation for
 *      retirement and storage is recycled only after its I/O token
 *      and every consumer lease retire exactly once.
 *   4. Optional page-cache eviction advice on consumed extents where
 *      the platform supports it; a clean no-op elsewhere.
 */
#ifndef FS_ANDROID_SDK_H_
#define FS_ANDROID_SDK_H_

#include "freesched.h"
#include "fs_moe_stream.h"
#include "fs_profile_loader.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FS_ANDROID_SDK_ABI_MAJOR 1u
#define FS_ANDROID_SDK_ABI_MINOR 0u
#define FS_ANDROID_SDK_PAGE_SIZE_16K 16384u

/* Reader operation for the bounded worker pool. */
typedef enum fs_android_io_op {
  FS_ANDROID_IO_PREAD  = 0,
  FS_ANDROID_IO_PREADV = 1
} fs_android_io_op_t;

/*
 * Owned byte-slice of an already-open seekable descriptor.
 * `offset` is the absolute byte offset of the .fspack region inside
 * the descriptor (non-zero for embedded/appended payloads) and
 * `length` bounds every read issued through the session.
 * With take_ownership != 0 a successful open transfers the fd to the
 * session (closed by fs_android_session_close); on failure the caller
 * always retains the fd. With take_ownership == 0 the session dups
 * the fd so the caller's descriptor stays independently owned.
 */
typedef struct fs_android_slice {
  int      fd;
  uint64_t offset;
  uint64_t length;
  int      take_ownership;
} fs_android_slice_t;

typedef struct fs_android_config {
  uint32_t            struct_size; /* Optional: sizeof(...) or 0 */
  uint32_t            slot_count;  /* MoE LFU slots 1..64 (0 -> 24) */
  uint32_t            io_threads;  /* Bounded workers 1..16 (0 -> 4) */
  uint64_t            byte_budget; /* Max bytes per pool read (0 -> 64 MiB) */
  fs_android_io_op_t  io_op;       /* PREAD or PREADV */
  int                 fadvise_dontneed; /* 1 = advise eviction after reads */
} fs_android_config_t;

typedef struct fs_android_stats {
  uint64_t bytes_read;
  uint64_t read_ops;
  uint64_t budget_rejections; /* Reads refused for exceeding byte_budget */
  uint64_t clamp_events;      /* Reads clamped to the slice length */
  uint64_t fadvise_calls;
  int      fadvise_supported; /* 1 where the platform implements the advice */
  uint64_t cancels;
  uint64_t checkpoints;
  uint64_t resumes;
} fs_android_stats_t;

/*
 * Checkpoint of session residency + counters for crash/process-death
 * resume. Restoring re-warms the resident experts through the normal
 * generation-safe acquire path; stale generations from the dead
 * session can never publish into the resumed session.
 */
#define FS_ANDROID_CHECKPOINT_MAX_RESIDENT 64u

typedef struct fs_android_checkpoint {
  uint32_t struct_size;
  uint32_t abi_major;
  uint32_t resident_count;
  uint32_t resident_experts[FS_ANDROID_CHECKPOINT_MAX_RESIDENT];
  uint64_t bytes_read;
  uint64_t read_ops;
  uint64_t tokens_replayed;
  uint64_t generation_hint; /* Monotonic checkpoint sequence */
} fs_android_checkpoint_t;

typedef struct fs_android_session fs_android_session_t;

uint32_t fs_android_sdk_abi_version(void); /* (major << 16) | minor */
fs_android_config_t fs_android_config_default(void);

/* Builds a config from a (possibly fallback) runtime profile. */
fs_android_config_t fs_android_config_from_profile(const fs_runtime_profile_t* profile);

/*
 * Opens a session over an owned descriptor slice containing one
 * .fspack layer. Validates the pack header inside the slice bounds.
 */
fs_status_t fs_android_session_open(const fs_android_slice_t* slice,
                                    const fs_android_config_t* cfg,
                                    fs_android_session_t** out_session);

/*
 * Explicit close: cancels any pending generation, waits for worker
 * retirement, closes the owned/duped fd, and frees the session.
 * Closing NULL is a no-op; a session must be closed exactly once.
 */
void fs_android_session_close(fs_android_session_t* session);

/*
 * Bounded slice read through the worker pool. `rel_offset` is relative
 * to the slice start; the read is clamped to the slice length and the
 * clamped byte count is returned in *out_read. A request larger than
 * the configured byte budget is rejected with FS_ERR_OVERFLOW (and
 * counted) without issuing I/O. Fully out-of-range offsets return
 * FS_ERR_INVALID_ARG.
 */
fs_status_t fs_android_session_read(fs_android_session_t* session,
                                    uint64_t rel_offset,
                                    void* dst,
                                    size_t len,
                                    size_t* out_read);

/*
 * Expert acquire/release over the session's streamer. Leases are the
 * generation-safe consumer tokens of fs_moe_stream.h: release retires
 * exactly one token and a stale copy can never retire another.
 */
fs_status_t fs_android_session_acquire_expert(fs_android_session_t* session,
                                              uint32_t expert_id,
                                              fs_slot_lease_t* out_lease);
fs_status_t fs_android_session_release_expert(fs_android_session_t* session,
                                              fs_slot_lease_t* lease);

/*
 * Generation-safe asynchronous reserve/cancel passthrough (#18).
 * reserve returns a reservation + I/O token; the caller fills the
 * token staging via fs_moe_streamer_read_reserved semantics using
 * fs_android_session_read_reserved, then completes or cancels.
 */
fs_status_t fs_android_session_reserve_expert(fs_android_session_t* session,
                                              uint32_t expert_id,
                                              fs_slot_reservation_t* out_reservation,
                                              fs_io_token_t* out_io_token);
fs_status_t fs_android_session_read_reserved(fs_android_session_t* session,
                                             const fs_io_token_t* io_token);
fs_status_t fs_android_session_complete_io(fs_android_session_t* session,
                                           fs_io_token_t* io_token,
                                           fs_status_t io_status);

/*
 * Cancel: marks the session's pending reservation generation for
 * retirement. In-flight staging bytes are discarded, never published;
 * storage recycles only after I/O + consumer tokens retire. Returns
 * FS_ERR_NOT_FOUND when nothing is pending.
 */
fs_status_t fs_android_session_cancel_pending(fs_android_session_t* session);
fs_status_t fs_android_session_cancel_reservation(fs_android_session_t* session,
                                                  fs_slot_reservation_t* reservation,
                                                  fs_io_token_t* io_token);

/* Evicts one resident expert with deferred-recycle semantics (#18). */
fs_status_t fs_android_session_evict_expert(fs_android_session_t* session,
                                            uint32_t expert_id);

/* Advises page-cache eviction for a consumed slice-relative extent.
 * Clean no-op (FS_OK, unsupported flag) where the platform lacks it. */
fs_status_t fs_android_session_advise_dontneed(fs_android_session_t* session,
                                               uint64_t rel_offset,
                                               uint64_t len);

fs_status_t fs_android_session_checkpoint(fs_android_session_t* session,
                                          uint64_t tokens_replayed,
                                          fs_android_checkpoint_t* out_checkpoint);
fs_status_t fs_android_session_resume(fs_android_session_t* session,
                                      const fs_android_checkpoint_t* checkpoint);

int         fs_android_session_is_resident(fs_android_session_t* session,
                                           uint32_t expert_id);
fs_status_t fs_android_session_get_stats(fs_android_session_t* session,
                                         fs_android_stats_t* out_stats);
fs_status_t fs_android_session_get_stream_stats(fs_android_session_t* session,
                                                fs_moe_stream_stats_t* out_stats);
uint32_t    fs_android_session_num_experts(fs_android_session_t* session);
uint64_t    fs_android_session_slice_length(fs_android_session_t* session);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_ANDROID_SDK_H_ */
