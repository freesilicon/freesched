/*
 * freesched internal C++17 declarations.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FS_INTERNAL_H_
#define FS_INTERNAL_H_

#include "freesched.h"
#include "fs_iova_pool.h"
#include "fs_thermal_calendar.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

static_assert(sizeof(fs_block_q8_0_t) == 34u, "fs_block_q8_0_t must be 34 bytes");
static_assert(sizeof(fs_block_q4_0_t) == 18u, "fs_block_q4_0_t must be 18 bytes");
static_assert(sizeof(fs_block_q4_k_t) == 144u, "fs_block_q4_k_t must be 144 bytes");
static_assert(sizeof(fs_block_q6_k_t) == 210u, "fs_block_q6_k_t must be 210 bytes");

#define FS_BUF_MAGIC 0x4653444255463031ULL /* "FSDBUF01" */

struct fs_dmabuf_record {
  fs_dmabuf_t           pub; /* Must remain first member for pointer interconvertibility */
  uint64_t              magic;
  fs_context_t*         owner_ctx;
  size_t                alloc_size;
  int                   is_imported;
  int                   is_mmap;
  int                   in_pool;
  fs_dev_t              active_accessor;
  uint32_t              active_access_count;
  uint32_t              mapped_dev_mask;
  fs_fence_t            last_fence;
  fs_cacheability_t     cacheability;
  fs_coherency_policy_t coherency_policy;
  fs_coherency_policy_t importer_coherency[FS_DEV_COUNT];
  int                   cpu_sync_active;
  int                   pinned_in_iova_pool;
  uint32_t              iova_inflight_count;
};

struct fs_backend_slot {
  fs_backend_ops_t ops;
  int              registered;
  int              is_builtin;
};

struct fs_context {
  fs_config_t     config;
  fs_topology_t   topo;
  fs_telemetry_t  telemetry;
  char            last_error[256];
  int             mock_mode;
  uint64_t        next_buf_id;
  uint64_t        next_fence_seq;
  size_t          pool_max_bytes;
  size_t          pooled_bytes;
  uint64_t        pool_hits;
  uint64_t        pool_misses;
  int             hot_loop_active;
  uint64_t        upfront_pin_count;
  uint64_t        upfront_unpin_count;
  uint64_t        hot_loop_map_count;
  uint64_t        hot_loop_unmap_count;
  uint64_t        hot_loop_map_rejections;
  uint64_t        hot_loop_unmap_rejections;
  std::mutex      mu;
  std::vector<fs_dmabuf_record*> live_buffers;
  std::vector<fs_dmabuf_record*> pooled_buffers;
  fs_backend_slot backends[FS_DEV_COUNT];
  const fs_thermal_calendar_t* calendar; /* Borrowed; NULL = built-in heuristics only */
};

/* Utility helpers implemented in fs_topology.cpp / fs_executor.cpp */
uint64_t fs_now_us(void);
void     fs_set_error(fs_context_t* ctx, const char* fmt, ...);
int      fs_dev_is_valid(fs_dev_t dev);
int      fs_dev_is_cpu(fs_dev_t dev);
size_t   fs_align_up(size_t value, size_t alignment);

/* Internal buffer pool teardown & IOVA helpers implemented in fs_dmabuf.cpp */
void        fs_dmabuf_destroy_all(fs_context_t* ctx);
fs_status_t fs_dmabuf_ensure_mapped(fs_context_t* ctx, fs_dmabuf_t* buf, fs_dev_t dev);
fs_status_t fs_dmabuf_unpin_all_devices(fs_context_t* ctx, fs_dmabuf_t* buf);
fs_dmabuf_record* fs_dmabuf_record_from_pub_internal(fs_dmabuf_t* buf);
uint64_t    fs_dmabuf_next_fence_seq_internal(fs_context_t* ctx);

/* Internal built-in backend installation & reference math */
fs_status_t fs_install_builtin_backends(fs_context_t* ctx);
void        fs_shutdown_backends(fs_context_t* ctx);
fs_status_t fs_ref_execute_any_internal(const fs_op_desc_t* op);
fs_status_t fs_ref_check_op_bounds(const fs_op_desc_t* op);
float       fs_dot_row(const void* a_row,
                       fs_dtype_t  a_dtype,
                       const void* b_base,
                       fs_dtype_t  b_dtype,
                       uint32_t    n_row,
                       uint32_t    k_dim);
float       fs_ref_apply_activation(float x, fs_activation_t act);

/* SME2 CPU backend (fs_backend_sme2.cpp) */
enum fs_sme2_path_t {
  FS_SME2_PATH_REFERENCE   = 0, /* Scalar reference handled the op */
  FS_SME2_PATH_FMOPA       = 1, /* FP32 ZA outer products */
  FS_SME2_PATH_SMOPA       = 2, /* INT8 4-way ZA outer products */
  FS_SME2_PATH_EXACT_LANES = 3, /* Some I8 rows needed the bit-exact FP64 lane kernel */
  FS_SME2_PATH_VECTOR      = 4, /* Softmax / RMSNorm / RoPE fast path */
  FS_SME2_PATH_DOT         = 5  /* Few-row GEMM as in-order dot products, no ZA */
};

/* Runs op inline on the calling thread under single-lane SME2 admission control. */
fs_status_t fs_sme2_execute(const fs_op_desc_t* op, fs_sme2_path_t* out_path);
/* Direct host-pointer strided GEMM inline on calling thread (single-lane SME2 admission). */
fs_status_t fs_sme2_gemm_direct(const void* src0, fs_dtype_t src0_dtype, size_t src0_row_bytes,
                                const void* src1, fs_dtype_t src1_dtype, size_t src1_row_bytes,
                                void* dst, fs_dtype_t dst_dtype, size_t dst_row_bytes,
                                uint32_t m_dim, uint32_t n_dim, uint32_t k_dim,
                                bool return_busy_on_contention, fs_sme2_path_t* out_path);
/* Reference-backed ops when !allow_native or the CPU lacks SME2. */
fs_backend_ops_t fs_backend_sme2_ops(bool allow_native);

/*
 * Private, version-checked cross-DSO SME2 dispatch seam for in-tree / benchmark
 * ggml plugins dynamically linked against libfreesched.so.
 *
 * Intentionally excluded from installed public headers so the
 * public C11 ABI stays narrow while libfreesched.so remains the single
 * process-wide owner of Tensor G6's shared SME2 admission lock.
 */
#define FS_PRIV_SME2_ABI_V1 1u
enum fs_priv_sme2_flags {
  FS_PRIV_SME2_FLAG_NONE                       = 0u,
  /* Opt in to FP32-FMOPA dense Q4_K prefill on hardware without F16->F32 FMOPA. */
  FS_PRIV_SME2_FLAG_ENABLE_Q4_K_FP32           = (1u << 0),
  /* Return FS_ERR_BUSY instead of running inline scalar fallback when SME2 lane is busy. */
  FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION  = (1u << 1),
  /* Opt in to 2-way F16->F32 FMOPA fast path for Q4_K/Q4_0 when caps.f16f32 is present. */
  FS_PRIV_SME2_FLAG_FAST_F16                   = (1u << 2)
};

typedef struct fs_priv_sme2_mul_mat_v1_args {
  uint32_t    struct_size;
  uint32_t    abi_version;
  uint32_t    flags;
  uint32_t    reserved;
  const void* src0;
  fs_dtype_t  src0_dtype;
  size_t      src0_row_bytes;
  const void* src1;
  fs_dtype_t  src1_dtype;
  size_t      src1_row_bytes;
  void*       dst;
  fs_dtype_t  dst_dtype;
  size_t      dst_row_bytes;
  uint32_t    m_dim;
  uint32_t    n_dim;
  uint32_t    k_dim;
} fs_priv_sme2_mul_mat_v1_args_t;

typedef struct fs_priv_sme2_pack_weights_v1_args {
  uint32_t    struct_size;
  uint32_t    abi_version;
  uint32_t    flags;
  uint32_t    reserved;
  const void* src0;
  fs_dtype_t  src0_dtype;
  size_t      src0_row_bytes;
  void*       dst;
  size_t      dst_bytes;
  uint32_t    n_dim;
  uint32_t    k_dim;
} fs_priv_sme2_pack_weights_v1_args_t;

typedef struct fs_priv_sme2_mul_mat_packed_v1_args {
  uint32_t    struct_size;
  uint32_t    abi_version;
  uint32_t    flags;
  uint32_t    reserved;
  const void* packed_src0;
  size_t      packed_src0_bytes;
  const void* src1;
  fs_dtype_t  src1_dtype;
  size_t      src1_row_bytes;
  void*       dst;
  fs_dtype_t  dst_dtype;
  size_t      dst_row_bytes;
  uint32_t    m_dim;
  uint32_t    n_dim;
  uint32_t    k_dim;
} fs_priv_sme2_mul_mat_packed_v1_args_t;

typedef struct fs_priv_sme2_gemv_packed_slice_v1_args {
  uint32_t    struct_size;
  uint32_t    abi_version;
  uint32_t    flags;
  uint32_t    reserved;
  const void* packed_src0;
  size_t      packed_src0_bytes;
  const void* src1;
  fs_dtype_t  src1_dtype;
  void*       dst;
  fs_dtype_t  dst_dtype;
  uint32_t    n_dim;
  uint32_t    k_dim;
  uint32_t    slice_idx;
  uint32_t    slice_count;
} fs_priv_sme2_gemv_packed_slice_v1_args_t;

extern "C" {
int         fs_priv_sme2_supports_v1(uint32_t   abi_version,
                                     fs_dtype_t weight_dtype,
                                     uint32_t   m_dim,
                                     uint32_t   n_dim,
                                     uint32_t   k_dim,
                                     uint32_t   flags);
fs_status_t fs_priv_sme2_mul_mat_v1(const fs_priv_sme2_mul_mat_v1_args_t* args);
size_t      fs_priv_sme2_packed_size_v1(uint32_t   abi_version,
                                        fs_dtype_t weight_dtype,
                                        uint32_t   n_dim,
                                        uint32_t   k_dim,
                                        uint32_t   flags);
fs_status_t fs_priv_sme2_pack_weights_v1(const fs_priv_sme2_pack_weights_v1_args_t* args);
fs_status_t fs_priv_sme2_mul_mat_packed_v1(const fs_priv_sme2_mul_mat_packed_v1_args_t* args);
fs_status_t fs_priv_sme2_gemv_packed_slice_v1(
    const fs_priv_sme2_gemv_packed_slice_v1_args_t* args);
}

/* Router & topology internal helpers */
fs_status_t fs_topology_probe_mode(fs_hw_profile_t profile_hint,
                                   int             force_mock,
                                   fs_topology_t*  out_topo);
float fs_resolve_device_watts_internal(const fs_context_t* ctx, const fs_dev_info_t* dev);
bool fs_opp_point_valid(const fs_opp_point_t& point);
int fs_select_opp_point_internal(const fs_dev_info_t* dev, fs_opp_policy_t policy,
                                 int is_memory_bound, float inherited_watts,
                                 fs_opp_point_t* out_opp);
float fs_estimate_op_internal(const fs_context_t* ctx, const fs_dev_info_t* dev,
                              const fs_op_desc_t* op, uint32_t prefill_threshold, float* out_watts);
int fs_backend_supports_op_internal(const fs_context_t* ctx,
                                    fs_dev_t            dev,
                                    const fs_op_desc_t* op);

/* Calibrated schedule table (fs_thermal_calendar.cpp) */
enum fs_calendar_match_t {
  FS_CALENDAR_WHOLE  = 0, /* op covers the whole prompt; the caller may still chunk it */
  FS_CALENDAR_CHUNK  = 1, /* op is already one chunk of an overlapped pipeline */
  FS_CALENDAR_SINGLE = 2  /* only single-engine rows */
};
/* FS_PHASE_PREFILL or FS_PHASE_DECODE when a table may route op, else FS_PHASE_AUTO. */
fs_phase_t fs_calendar_phase_internal(const fs_op_desc_t* op, uint32_t prefill_threshold);
double     fs_op_gmac_internal(const fs_op_desc_t* op);
bool       fs_calendar_lookup_internal(const fs_thermal_calendar_t* calendar, const fs_op_desc_t* op,
                                       fs_phase_t phase, fs_calendar_match_t match,
                                       fs_dispatch_hint_t* out_hint);
bool       fs_calendar_active_internal(const fs_thermal_calendar_t* calendar, fs_hw_profile_t profile);
bool       fs_calendar_targets_other_internal(const fs_thermal_calendar_t* calendar, fs_hw_profile_t profile);
bool       fs_calendar_excludes_internal(const fs_thermal_calendar_t* calendar, fs_dev_t dev);

/* Per-op outcome of applying the table to an op list (fs_router.cpp). */
struct fs_calendar_step {
  fs_dev_t       dev;     /* FS_DEV_NONE: not routed by the table */
  fs_core_tier_t tier;
  bool           overlap; /* FFN that may run beside the ops that follow it */
  bool           covered; /* Phase belongs to an active table, so exclusions apply */
};
std::vector<fs_calendar_step> fs_calendar_resolve_internal(const fs_context_t*          ctx,
                                                           const fs_thermal_calendar_t* calendar,
                                                           const fs_topology_t&         topo,
                                                           const fs_op_desc_t*          ops,
                                                           uint32_t                     num_ops);
/* True when a and b can run at the same time: no shared or aliased mutable buffer. */
bool fs_ops_independent_internal(const fs_op_desc_t* a, const fs_op_desc_t* b);

/* Core tiers (fs_executor.cpp). Bit i of the result is CPU i; 0 means "do not pin". */
uint64_t fs_core_tier_mask_internal(const uint32_t* capacity, uint32_t count, fs_core_tier_t tier);

#endif /* FS_INTERNAL_H_ */
