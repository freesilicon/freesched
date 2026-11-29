/*
 * fs_route_replay - Android Stock Proof Wedge Route Replay Meter
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 public ABI header (zero external runtime dependencies).
 *
 * Architectural invariants:
 *   1. NEVER probes io_uring_setup or invokes io_uring syscalls (seccomp-safe
 *      under Android Zygote/app sandboxes and host environments).
 *   2. fd-native (fd, base_offset, byte_length) via fs_fspack_open_fd().
 *   3. Bounded 64-bit pread/preadv pthread reader pool (never speculative preadv2)
 *      with optional POSIX_FADV_DONTNEED on consumed full page-aligned extents.
 *   4. Strict drain-before-reuse invariant (drain_violations == 0).
 *   5. Honest lane, storage-class, and cache-state tagging.
 */
#ifndef FS_ROUTE_REPLAY_H_
#define FS_ROUTE_REPLAY_H_

#include "freesched.h"
#include "fs_moe_stream.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants
 * ========================================================================= */

#define FS_SHA256_DIGEST_SIZE 32u
#define FS_SHA256_HEX_SIZE    65u
#define FS_RUN_ID_MAX         64u
#define FS_TIMESTAMP_MAX      32u

/* =========================================================================
 * Built-In SHA-256 (FIPS 180-4, zero external dependencies)
 * ========================================================================= */

typedef struct fs_sha256_ctx {
  uint32_t state[8];
  uint64_t bitcount;
  uint8_t  buffer[64];
  uint32_t buf_len;
} fs_sha256_ctx_t;

void        fs_sha256_init(fs_sha256_ctx_t* ctx);
void        fs_sha256_update(fs_sha256_ctx_t* ctx, const void* data, size_t len);
void        fs_sha256_final(fs_sha256_ctx_t* ctx, uint8_t out_digest[FS_SHA256_DIGEST_SIZE]);
void        fs_sha256_hex(const uint8_t digest[FS_SHA256_DIGEST_SIZE],
                          char          out_hex[FS_SHA256_HEX_SIZE]);
fs_status_t fs_sha256_fd_region(int      fd,
                                uint64_t offset,
                                uint64_t length,
                                char     out_hex[FS_SHA256_HEX_SIZE]);
fs_status_t fs_sha256_file(const char* path, char out_hex[FS_SHA256_HEX_SIZE]);

/* =========================================================================
 * Honest Lane, Storage-Class, Cache-State & I/O-Op Tagging
 * ========================================================================= */

typedef enum fs_exec_lane {
  FS_LANE_HOST_CLI   = 0, /* Host macOS/Linux CLI */
  FS_LANE_ADB_SHELL  = 1, /* Android adb shell (UID 2000 control lane) */
  FS_LANE_TERMUX_APP = 2  /* Android Termux (Zygote app-seccomp lane) */
} fs_exec_lane_t;

typedef enum fs_storage_class {
  FS_STORAGE_HOST_PATH   = 0,
  FS_STORAGE_APP_PRIVATE = 1,
  FS_STORAGE_SAF_FD      = 2
} fs_storage_class_t;

typedef enum fs_cache_state {
  FS_CACHE_FIRST_PASS_UNKNOWN_RESIDENCY = 0,
  FS_CACHE_WARM_REPEAT                  = 1,
  FS_CACHE_FADVISE_DONTNEED             = 2
} fs_cache_state_t;

typedef enum fs_replay_io_op {
  FS_REPLAY_IO_PREAD  = 0,
  FS_REPLAY_IO_PREADV = 1
} fs_replay_io_op_t;

const char* fs_exec_lane_name(fs_exec_lane_t lane);
const char* fs_storage_class_name(fs_storage_class_t storage_class);
const char* fs_cache_state_name(fs_cache_state_t cache_state);
const char* fs_replay_io_op_name(fs_replay_io_op_t io_op);

int fs_exec_lane_parse(const char* str, fs_exec_lane_t* out_lane);
int fs_storage_class_parse(const char* str, fs_storage_class_t* out_storage_class);
int fs_cache_state_parse(const char* str, fs_cache_state_t* out_cache_state);
int fs_replay_io_op_parse(const char* str, fs_replay_io_op_t* out_io_op);

/* =========================================================================
 * Route Trace Loader & Deterministic Synthetic Generator
 * ========================================================================= */

typedef struct fs_route_trace {
  uint32_t  num_tokens;
  uint32_t  top_k;
  uint32_t  max_expert_id;
  uint32_t* expert_ids; /* Flat array of length num_tokens * top_k */
  char      sha256_hex[FS_SHA256_HEX_SIZE];
} fs_route_trace_t;

/*
 * Loads a route trace file supporting:
 *   - Whitespace format: "<token_idx> <e0> <e1> ..."
 *   - CSV lines: "e0,e1,..." (or "token,e0,e1,..." when header starts with token)
 *   - JSONL lines: {"token": 0, "experts": [e0, e1, ...]} or [e0, e1, ...]
 * Ignores empty lines and '#' comments; computes exact SHA-256 of the trace file.
 */
fs_status_t fs_route_trace_load_file(const char* path, fs_route_trace_t* out_trace);

/* Generates a deterministic Zipf-skewed synthetic route trace and hashes its canonical form. */
fs_status_t fs_route_trace_generate_synthetic(uint32_t          num_tokens,
                                              uint32_t          num_experts,
                                              uint32_t          top_k,
                                              uint64_t          seed,
                                              double            zipf_alpha,
                                              fs_route_trace_t* out_trace);

/* Saves route trace in canonical "<token_idx> <e0> <e1> ..." format. */
fs_status_t fs_route_trace_save_file(const char* path, const fs_route_trace_t* trace);

void fs_route_trace_free(fs_route_trace_t* trace);

/* =========================================================================
 * Route Replay Configuration, Result & Session API
 * ========================================================================= */

typedef struct fs_route_replay_config {
  uint32_t           struct_size;    /* Optional: sizeof(fs_route_replay_config_t) or 0 */
  uint32_t           slot_count;     /* LFU slots (0 -> 24) */
  uint32_t           io_threads;     /* Bounded pthread reader pool 1..16 (0 -> 4) */
  fs_replay_io_op_t  io_op;          /* FS_REPLAY_IO_PREAD or FS_REPLAY_IO_PREADV */
  fs_exec_lane_t     lane;           /* Execution lane tag */
  fs_storage_class_t storage_class;  /* Storage class tag */
  fs_cache_state_t   cache_state;    /* Cache state (fadvise_dontneed enables POSIX_FADV_DONTNEED) */
  int                verify_payload; /* 1 = checksum consumed expert bytes (default 1) */
} fs_route_replay_config_t;

typedef struct fs_route_replay_step {
  uint32_t hits;
  uint32_t misses;
  uint64_t miss_bytes;
  uint64_t token_stall_us;
  uint64_t token_checksum;
} fs_route_replay_step_t;

typedef struct fs_route_replay_result {
  char               run_id[FS_RUN_ID_MAX];
  char               timestamp_utc[FS_TIMESTAMP_MAX];
  char               fspack_sha256[FS_SHA256_HEX_SIZE];
  char               trace_sha256[FS_SHA256_HEX_SIZE];
  fs_exec_lane_t     lane;
  fs_storage_class_t storage_class;
  fs_cache_state_t   cache_state;
  fs_replay_io_op_t  io_op;
  int                fadvise_requested;
  int                fadvise_applied;
  int                io_uring_probed; /* Always 0 (never probes io_uring) */
  uint32_t           num_experts;
  uint32_t           top_k;
  uint32_t           slot_count;
  uint32_t           io_threads;
  uint64_t           expert_stride_bytes;
  uint64_t           fspack_base_offset;
  uint64_t           fspack_byte_length;
  uint64_t           tokens_replayed;
  uint64_t           total_expert_requests;
  uint64_t           cache_hits;
  uint64_t           cache_misses;
  double             hit_rate_pct;
  uint64_t           useful_miss_bytes;
  double             useful_miss_bytes_per_token;
  uint64_t           io_ops;
  uint64_t           drain_violations; /* Must be 0 */
  uint64_t           payload_checksum;
  double             elapsed_ms;
  double             throughput_gb_s;

  uint64_t           miss_stall_samples;
  double             miss_stall_p50_us;
  double             miss_stall_p95_us;
  double             miss_stall_p99_us;
  double             miss_stall_max_us;
  double             miss_stall_mean_us;

  uint64_t           token_stall_samples;
  double             token_stall_p50_us;
  double             token_stall_p95_us;
  double             token_stall_p99_us;
  double             token_stall_max_us;
  double             token_stall_mean_us;
} fs_route_replay_result_t;

typedef struct fs_replay_session fs_replay_session_t;

fs_route_replay_config_t fs_route_replay_config_default(void);

/* Incremental stateful replay session (shared by fs_route_replay_run and fsbench). */
fs_status_t fs_replay_session_create(const fs_fspack_file_t*       pack,
                                     const fs_route_replay_config_t* cfg,
                                     fs_replay_session_t**           out_session);
void        fs_replay_session_destroy(fs_replay_session_t* session);

fs_status_t fs_replay_session_step_token(fs_replay_session_t*    session,
                                         const uint32_t*         expert_ids,
                                         uint32_t                top_k,
                                         fs_route_replay_step_t* out_step);

/* Snapshot & restore LFU cache + residency state for crash-atomic checkpoint resume. */
fs_status_t fs_replay_session_export_state(const fs_replay_session_t* session,
                                           uint64_t*                  out_expert_freq,
                                           uint32_t                   num_experts,
                                           int32_t*                   out_slot_expert_ids,
                                           uint64_t*                  out_slot_last_use,
                                           uint32_t                   slot_count,
                                           uint64_t*                  out_use_clock,
                                           uint64_t*                  out_payload_checksum,
                                           uint64_t*                  out_cache_hits,
                                           uint64_t*                  out_cache_misses,
                                           uint64_t*                  out_useful_miss_bytes,
                                           uint64_t*                  out_io_ops);

fs_status_t fs_replay_session_restore_state(fs_replay_session_t* session,
                                            const uint64_t*      expert_freq,
                                            uint32_t             num_experts,
                                            const int32_t*       slot_expert_ids,
                                            const uint64_t*      slot_last_use,
                                            uint32_t             slot_count,
                                            uint64_t             use_clock,
                                            uint64_t             payload_checksum,
                                            uint64_t             cache_hits,
                                            uint64_t             cache_misses,
                                            uint64_t             useful_miss_bytes,
                                            uint64_t             io_ops,
                                            uint64_t             tokens_replayed);

fs_status_t fs_replay_session_finalize(const fs_replay_session_t* session,
                                       const char*                trace_sha256,
                                       uint32_t                   top_k,
                                       fs_route_replay_result_t*  out_result);

/* One-shot replay of a loaded route trace against an open .fspack descriptor. */
fs_status_t fs_route_replay_run(const fs_fspack_file_t*         pack,
                                const fs_route_trace_t*         trace,
                                const fs_route_replay_config_t* cfg,
                                fs_route_replay_result_t*       out_result);

/* Formats a replay result as canonical JSON matching schemas/route_replay_result.schema.json. */
fs_status_t fs_route_replay_format_json(const fs_route_replay_result_t* res,
                                        char*                           out_buf,
                                        size_t                          buf_size,
                                        size_t*                         out_written);

/*
 * Generates a deterministic fixture directory containing:
 *   - layer0.fspack
 *   - route_trace.txt
 *   - expected_ground_truth.json
 */
fs_status_t fs_route_replay_generate_fixture(const char* out_dir,
                                             uint32_t    num_experts,
                                             uint32_t    expert_kib,
                                             uint32_t    num_tokens,
                                             uint32_t    top_k,
                                             uint32_t    slot_count,
                                             uint64_t    seed);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_ROUTE_REPLAY_H_ */
