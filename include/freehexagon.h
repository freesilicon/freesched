/*
 * freehexagon - Clean-room C11 userspace scaffold for dual Hexagon HTP
 *               session management on the IQ-9075 profile (host-mock
 *               backend; zero vendor shared-library dependencies).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 header. This file defines only public, clean-room
 * abstractions: a protection-domain session descriptor, capability
 * probing, a bounded dual-HTP dispatch queue, and DMA-BUF fd
 * registration bookkeeping. It contains no vendor ioctl numbers and
 * no DSP module loader; the clean-room FastRPC transport lives in
 * freehexagon_fastrpc.h and binds through the fh_backend_ops_t
 * vtable declared here. The built-in host-mock backend executes
 * queued jobs synchronously so every lifecycle and error path is
 * testable offline without hardware.
 *
 * Profile alignment: mirrors FS_PROFILE_QCOM_IQ9075 (value 4) from the
 * IQ-9075 topology profile work - 36 GB LPDDR5 with inline ECC, dual
 * Hexagon HTP (CDSP0/CDSP1), 128-byte HVX vectors. The mirrors below are
 * self-contained so this header builds against trees that do not yet
 * carry that profile; values must stay numerically identical.
 */
#ifndef FREEHEXAGON_H_
#define FREEHEXAGON_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FH_API_VERSION_MAJOR 0u
#define FH_API_VERSION_MINOR 1u
#define FH_API_VERSION_PATCH 0u

/* IQ-9075 mirrors (identical values to the IQ-9075 topology profile). */
#define FH_PROFILE_QCOM_IQ9075_VALUE 4u
#define FH_QCOM_IQ9075_RAM_BYTES (36ULL * 1000ULL * 1000ULL * 1000ULL)
#define FH_HTP_COUNT 2u
#define FH_HVX_VECTOR_BYTES 128u /* 1024-bit HVX vector register */
#define FH_HTP_SRAM_KB 4096u
#define FH_HTP_PEAK_TOPS_INT8 50.0f
#define FH_HTP_MAX_INFLIGHT 4u
#define FH_MAX_REGISTERED_BUFS 64u
#define FH_DEFAULT_QUEUE_DEPTH 16u
#define FH_MAX_QUEUE_DEPTH 256u

typedef enum fh_htp_id {
  FH_HTP_CDSP0 = 0,
  FH_HTP_CDSP1 = 1,
  FH_HTP_ANY = 2 /* scheduler picks the less-loaded engine */
} fh_htp_id_t;

/* Clean-room protection-domain kind. UNSIGNED_PD models an unsigned
 * (unsigned-module-eligible) compute protection domain; the enum is a
 * local descriptor, not a vendor wire value. */
typedef enum fh_pd_type {
  FH_PD_UNSIGNED = 0,
  FH_PD_SIGNED = 1
} fh_pd_type_t;

enum fh_cap_flags {
  FH_CAP_HVX_128B = (1u << 0),
  FH_CAP_VLUT4 = (1u << 1), /* 4-bit codebook vector lookup */
  FH_CAP_UNSIGNED_PD = (1u << 2),
  FH_CAP_DMABUF_FD = (1u << 3),
  FH_CAP_INLINE_ECC = (1u << 4),
  FH_CAP_MOCK = (1u << 5),
  FH_CAP_SIGNED_PD = (1u << 6), /* engine attached as a signed PD */
  FH_CAP_FASTRPC_LIVE = (1u << 7) /* live FastRPC transport attached */
};

typedef struct fh_htp_info {
  fh_htp_id_t id;
  int available;
  uint32_t caps; /* enum fh_cap_flags */
  char name[FS_MAX_NAME_LEN]; /* "CDSP0" / "CDSP1" */
  uint32_t hvx_vector_bytes; /* 128 */
  uint32_t sram_kb;
  uint32_t max_inflight;
  float peak_tops_int8;
  float launch_overhead_us;
} fh_htp_info_t;

typedef struct fh_probe {
  uint32_t struct_size;
  uint32_t profile_value; /* FH_PROFILE_QCOM_IQ9075_VALUE in mock/IQ-9075 mode */
  uint64_t unified_ram_bytes; /* FH_QCOM_IQ9075_RAM_BYTES on IQ-9075 */
  int is_mock;
  uint32_t htp_count;
  fh_htp_info_t htps[FH_HTP_COUNT];
} fh_probe_t;

typedef struct fh_session fh_session_t;

typedef struct fh_session_config {
  uint32_t struct_size; /* sizeof(fh_session_config_t) or 0 */
  int mock_mode; /* 1 = host-mock backend (only backend in this scaffold) */
  fh_pd_type_t pd_type; /* FH_PD_UNSIGNED for unsigned-PD sessions */
  uint32_t queue_depth; /* 0 -> FH_DEFAULT_QUEUE_DEPTH, max FH_MAX_QUEUE_DEPTH */
  uint32_t enable_mask; /* bit (1u<<htp) enables an engine; 0 -> both */
} fh_session_config_t;

/* Registered DMA-BUF fd record (bookkeeping only in the scaffold; the
 * fd itself is never duplicated or closed by this library). */
typedef struct fh_buf_reg {
  uint64_t reg_id; /* non-zero, monotonic per session */
  int dmabuf_fd; /* caller-owned fd, or -1 for a host-pointer mock buffer */
  void *host_ptr; /* optional host mapping (mock execution reads this) */
  size_t size;
  size_t align; /* recorded base alignment; must divide 128B HVX access */
  fh_htp_id_t owner; /* engine the buffer is pinned to, or FH_HTP_ANY */
} fh_buf_reg_t;

typedef enum fh_job_kind {
  FH_JOB_NOP = 0,
  FH_JOB_VLUT_GEMV = 1 /* executed by freehexagon_vlut in mock mode */
} fh_job_kind_t;

typedef enum fh_job_state {
  FH_JOB_QUEUED = 0,
  FH_JOB_DONE = 1,
  FH_JOB_ERROR = 2
} fh_job_state_t;

/* Opaque payload pointer is interpreted by the backend per job kind.
 * For FH_JOB_VLUT_GEMV it must point at an fh_vlut_gemv_job_t (see
 * freehexagon_vlut.h); the session layer stays decoupled from it. */
typedef struct fh_job {
  uint64_t job_id; /* filled by fh_session_submit */
  fh_job_kind_t kind;
  fh_htp_id_t target; /* FH_HTP_ANY allowed */
  void *payload;
  fh_job_state_t state; /* filled by submit/wait */
  fs_status_t status; /* execution result once state != QUEUED */
  uint64_t mock_exec_us; /* mock accounting only */
} fh_job_t;

typedef struct fh_telemetry {
  uint64_t submitted;
  uint64_t completed;
  uint64_t failed;
  uint64_t queue_full_rejects;
  uint64_t per_htp_completed[FH_HTP_COUNT];
  uint64_t registered_bufs;
  uint64_t mock_exec_us_total;
} fh_telemetry_t;

/* Pluggable backend. exec returns FS_ERR_UNSUPPORTED for job kinds it
 * does not implement; the default mock backend handles NOP inline and
 * delegates VLUT_GEMV through fh_mock_vlut_hook (set by the vlut TU).
 * map_buf/unmap_buf are optional: when map_buf is non-NULL and a
 * registered buffer carries a DMA-BUF fd, the session asks the
 * backend to map it into the DSP address space before committing the
 * registration (failing closed on error) and to unmap it on
 * unregister/destroy. Zero-initialised tables keep them NULL. */
typedef struct fh_backend_ops {
  uint32_t struct_size;
  const char *name;
  void *user_data;
  fs_status_t (*exec)(void *user_data, fh_htp_id_t htp, fh_job_t *job);
  fs_status_t (*map_buf)(void *user_data, const fh_buf_reg_t *reg, uint64_t *out_dsp_vaddr);
  void (*unmap_buf)(void *user_data, const fh_buf_reg_t *reg, uint64_t dsp_vaddr);
} fh_backend_ops_t;

/* Runtime degradation telemetry: records how a live session degraded
 * from the ideal dual-HTP unsigned-PD configuration (single HTP
 * online, signed-PD fallback, host-verified fallback dispatch, or
 * legacy ioctl fallbacks) so callers can report it honestly instead
 * of silently presenting degraded execution as full function. */
enum fh_degrade_flags {
  FH_DEGRADE_NONE = 0u,
  FH_DEGRADE_SINGLE_HTP = (1u << 0),
  FH_DEGRADE_SIGNED_PD = (1u << 1),
  FH_DEGRADE_HOST_FALLBACK = (1u << 2),
  FH_DEGRADE_LEGACY_IOCTL = (1u << 3)
};

typedef struct fh_session_degradation {
  uint32_t struct_size;
  uint32_t active_htp_mask; /* bit (1u<<htp) set when that HTP is online */
  uint32_t degrade_flags; /* enum fh_degrade_flags */
  fh_pd_type_t effective_pd[FH_HTP_COUNT];
  uint64_t single_htp_dispatches;
  uint64_t dual_htp_sharded_dispatches;
  uint64_t signed_pd_fallbacks;
  uint64_t host_fallback_dispatches;
  uint64_t dmabuf_maps;
  uint64_t dmabuf_unmaps;
  char diag[128];
} fh_session_degradation_t;

/* Probe: fills IQ-9075 dual-HTP capabilities. mock_mode=1 always
 * succeeds offline; mock_mode=0 currently behaves identically (no
 * hardware backend ships in this scaffold) but clears FH_CAP_MOCK only
 * when a real backend is registered - it never touches device nodes. */
fs_status_t fh_probe(int mock_mode, fh_probe_t *out);

fh_session_config_t fh_session_config_default(void);
fs_status_t fh_session_create(const fh_session_config_t *cfg, fh_session_t **out);
void fh_session_destroy(fh_session_t *s); /* NULL-safe */
int fh_session_is_mock(const fh_session_t *s);
fs_status_t fh_session_probe_info(const fh_session_t *s, fh_probe_t *out);
fs_status_t fh_session_set_backend(fh_session_t *s, const fh_backend_ops_t *ops);

/* DMA-BUF fd registration. Fails closed (writes nothing) on: NULL
 * session/out, size 0, fd < -1, alignment not a power of two, host_ptr
 * misaligned vs align, duplicate (fd,host_ptr,size) triple, registry
 * full (FH_MAX_REGISTERED_BUFS). Unregister by reg_id; unknown ids
 * return FS_ERR_NOT_FOUND. */
/* Thread safety: distinct sessions are independent; a single session's
 * API is safe to call concurrently from multiple threads (an internal
 * recursive mutex serializes queue/registry/telemetry mutations).
 * fh_session_destroy must not race with other calls on the same session.
 * Backend exec runs under the session lock: it may re-enter the session
 * on the calling thread but must not block on another thread that calls
 * into the same session. */
fs_status_t fh_session_register_buf(fh_session_t *s, int dmabuf_fd, void *host_ptr,
                                    size_t size, size_t align, fh_htp_id_t owner,
                                    fh_buf_reg_t *out);
fs_status_t fh_session_unregister_buf(fh_session_t *s, uint64_t reg_id);
fs_status_t fh_session_find_buf(const fh_session_t *s, uint64_t reg_id, fh_buf_reg_t *out);

/* Zero-copy bridge from a freesched fs_dmabuf_t: enforces the 128B
 * HVX base-alignment contract needed for zero-copy GPU/CPU handoff
 * (effective alignment is buf->min_align, or FH_HVX_VECTOR_BYTES
 * when zero; it must be a power of two >= FH_HVX_VECTOR_BYTES and
 * the host pointer, when present, must honour it), then delegates
 * to fh_session_register_buf. Fails closed before any backend map. */
fs_status_t fh_session_register_fs_dmabuf(fh_session_t *s, const fs_dmabuf_t *buf,
                                          fh_htp_id_t owner, fh_buf_reg_t *out);

/* Degradation telemetry accessors. fh_session_update_runtime lets a
 * live backend sync probed availability and degradation state into
 * the session (either argument may be NULL to update only the
 * other; degrade_flags are OR-merged and counters never decrease).
 * fh_session_record_dispatch counts one sharded-dispatch outcome. */
fs_status_t fh_session_degradation(const fh_session_t *s, fh_session_degradation_t *out);
fs_status_t fh_session_update_runtime(fh_session_t *s, const fh_probe_t *probe,
                                      const fh_session_degradation_t *deg);
fs_status_t fh_session_record_dispatch(fh_session_t *s, int sharded_dual,
                                       int degraded_single, int host_fallback);

/* Dispatch queue. Submit enqueues (FS_ERR_BUSY when full); in mock
 * mode fh_session_drain executes FIFO, per engine, synchronously.
 * fh_session_submit_sync = submit + drain of that one job. */
fs_status_t fh_session_submit(fh_session_t *s, fh_job_t *job);
fs_status_t fh_session_drain(fh_session_t *s, uint32_t *out_executed);
fs_status_t fh_session_submit_sync(fh_session_t *s, fh_job_t *job);
fs_status_t fh_session_pending(const fh_session_t *s, uint32_t *out_pending);
fs_status_t fh_session_telemetry(const fh_session_t *s, fh_telemetry_t *out);

const char *fh_htp_name(fh_htp_id_t id);
const char *fh_pd_name(fh_pd_type_t pd);

/* Dual-HTP row sharding: split n_rows into two contiguous shards,
 * CDSP0 taking ceil(n/2). Either out pointer may be NULL. */
void fh_shard_rows(uint32_t n_rows, uint32_t out_begin[FH_HTP_COUNT],
                   uint32_t out_end[FH_HTP_COUNT]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FREEHEXAGON_H_ */
