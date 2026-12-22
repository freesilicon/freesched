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

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

static_assert(sizeof(fs_block_q8_0_t) == 34u, "fs_block_q8_0_t must be 34 bytes");
static_assert(sizeof(fs_block_q4_0_t) == 18u, "fs_block_q4_0_t must be 18 bytes");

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
float       fs_ref_apply_activation(float x, fs_activation_t act);

/* SME2 CPU backend (fs_backend_sme2.cpp) */
enum fs_sme2_path_t {
  FS_SME2_PATH_REFERENCE   = 0, /* Scalar reference handled the op */
  FS_SME2_PATH_FMOPA       = 1, /* FP32 ZA outer products */
  FS_SME2_PATH_SMOPA       = 2, /* INT8 4-way ZA outer products */
  FS_SME2_PATH_EXACT_LANES = 3, /* Some I8 rows needed the bit-exact FP64 lane kernel */
  FS_SME2_PATH_VECTOR      = 4  /* Softmax / RMSNorm / RoPE fast path */
};

/* Runs op on the calling thread; out_path (optional) reports the kernel used. */
fs_status_t fs_sme2_execute(const fs_op_desc_t* op, fs_sme2_path_t* out_path);
/* Reference-backed ops when !allow_native or the CPU lacks SME2. */
fs_backend_ops_t fs_backend_sme2_ops(bool allow_native);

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

#endif /* FS_INTERNAL_H_ */
