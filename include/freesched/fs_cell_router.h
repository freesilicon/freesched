/*
 * fs_cell_router - Clean-Room Prefix-Affinity + KV-Pressure Cell Router
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 public ABI header (zero external runtime dependencies).
 *
 * Coordinates multi-replica LLM / agent inference across Tensor G5/G6 mini-cells
 * and Cloud TPU cells (Target Architecture — Gated) using:
 *   1. Deterministic chained prefix-block hashing + warm-replica affinity table
 *      with monotonic TTL expiry and fenced slice/node epoch IDs.
 *   2. KV-pressure-aware spillover (soft/hard watermarks + queue depth) to avoid
 *      OOM and cache thrashing on hot replicas.
 *   3. Optional Prefill / Decode role pinning (disaggregation) to eliminate
 *      mixed pp512 + tg128 1.5 GiB DMA-BUF weight-cache thrashing on edge SoCs
 *      and use intra-slice ICI (with SparseCore compute/gather for paged-KV
 *      indexing) or host-NIC/DRAM Spot slice failover with fenced epoch IDs.
 */
#ifndef FREESCHED_FS_CELL_ROUTER_H_
#define FREESCHED_FS_CELL_ROUTER_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FS_CELL_ENDPOINT_MAX      128u
#define FS_CELL_NODE_NONE         0xFFFFFFFFu
#define FS_CELL_DEFAULT_DMABUF_BUDGET_BYTES (1536ULL * 1024ULL * 1024ULL) /* 1.5 GiB */

typedef enum fs_cell_policy {
  FS_CELL_POLICY_ROUND_ROBIN     = 0,
  FS_CELL_POLICY_PREFIX_AFFINITY = 1,
  FS_CELL_POLICY_DISAGGREGATED   = 2
} fs_cell_policy_t;

typedef enum fs_cell_role {
  FS_CELL_ROLE_HYBRID  = 0,
  FS_CELL_ROLE_PREFILL = 1,
  FS_CELL_ROLE_DECODE  = 2
} fs_cell_role_t;

typedef enum fs_cell_phase {
  FS_CELL_PHASE_AUTO    = 0,
  FS_CELL_PHASE_PREFILL = 1,
  FS_CELL_PHASE_DECODE  = 2
} fs_cell_phase_t;

typedef enum fs_cell_reason {
  FS_CELL_REASON_ROUND_ROBIN              = 0,
  FS_CELL_REASON_PREFIX_HIT               = 1,
  FS_CELL_REASON_PREFIX_MISS_LEAST_LOADED = 2,
  FS_CELL_REASON_KV_SPILLOVER             = 3,
  FS_CELL_REASON_ROLE_PINNED              = 4,
  FS_CELL_REASON_DEGRADED_FALLBACK        = 5
} fs_cell_reason_t;

typedef enum fs_cell_miss_class {
  FS_CELL_MISS_NONE                     = 0,
  FS_CELL_MISS_COLD                     = 1,
  FS_CELL_MISS_SERVER_ROUTING           = 2,
  FS_CELL_MISS_SERVER_EVICTION_OR_SPILL = 3,
  FS_CELL_MISS_SERVER_ALIGNMENT         = 4,
  FS_CELL_MISS_CLIENT_PREFIX_MUTATION   = 5
} fs_cell_miss_class_t;

typedef struct fs_cell_router_config {
  uint32_t         struct_size;             /* sizeof(fs_cell_router_config_t) or 0 */
  fs_cell_policy_t policy;                  /* Routing policy */
  uint32_t         block_tokens;            /* Prefix block granularity (default 16) */
  uint32_t         max_affinity_entries;    /* Bounded LRU prefix entries (default 4096) */
  uint64_t         affinity_ttl_ms;         /* Warm-replica TTL in ms (0 = no expiry) */
  float            kv_soft_watermark;       /* Pressure ramp start [0..1] (default 0.75) */
  float            kv_hard_watermark;       /* Spillover threshold [0..1] (default 0.90) */
  float            kv_pressure_weight;      /* Penalty weight above soft watermark */
  float            queue_depth_weight;      /* Per-inflight-request penalty weight */
  uint32_t         max_inflight_per_node;   /* Hard inflight cap before spillover (0 = none) */
  int              allow_role_fallback;     /* 1 = allow fallback if pinned role offline */
  uint64_t         dmabuf_working_set_bytes;/* Default 1.5 GiB DMA-BUF working-set budget */
} fs_cell_router_config_t;

typedef struct fs_cell_node_desc {
  uint32_t       node_id;
  fs_cell_role_t role;
  int            healthy;               /* 1 = online, 0 = offline/unhealthy */
  uint64_t       epoch_id;              /* Fenced epoch ID (Spot preemption/failover fence; 0 -> 1) */
  uint64_t       kv_used_blocks;
  uint64_t       kv_capacity_blocks;
  uint32_t       inflight_requests;
  uint64_t       active_dmabuf_bytes;   /* Active weights + KV in DMA-BUF */
  uint64_t       dmabuf_budget_bytes;   /* 0 = inherit config dmabuf_working_set_bytes */
  char           endpoint_url[FS_CELL_ENDPOINT_MAX];
} fs_cell_node_desc_t;

typedef struct fs_cell_request {
  uint64_t        request_id;
  uint64_t        session_id;           /* Optional session ID for prefix-break attribution (0 = untracked) */
  fs_cell_phase_t phase;
  const uint64_t* block_hashes;         /* Cumulative prefix-block hashes */
  uint32_t        num_blocks;
  uint32_t        prompt_tokens;
  uint32_t        gen_tokens;
  uint64_t        estimated_kv_blocks;
  uint64_t        now_ms;               /* Monotonic ms (0 = internal steady clock) */
  uint32_t        preferred_node_id;    /* Optional hint / KV source (FS_CELL_NODE_NONE = none) */
  uint64_t        preferred_epoch_id;   /* Originating epoch of preferred_node_id (0 = unspecified) */
} fs_cell_request_t;

typedef struct fs_cell_decision {
  uint32_t             selected_node_id;
  uint64_t             selected_epoch_id;       /* Fenced epoch of selected_node_id at route time */
  uint32_t             prefill_node_id;         /* Source prefill node for disaggregated decode */
  uint64_t             prefill_epoch_id;        /* Originating prefill epoch carried from request */
  fs_cell_reason_t     reason;
  fs_cell_miss_class_t miss_class;              /* 5-class prefix miss attribution */
  uint32_t             matched_blocks;
  uint32_t             total_blocks;
  uint32_t             divergence_block_idx;    /* First diverged block (FS_CELL_NODE_NONE if none) */
  uint32_t             divergence_token_offset; /* divergence_block_idx * block_tokens */
  uint32_t             client_invalidated_blocks;
  float                prefix_hit_ratio;
  float                selected_kv_pressure;
  int                  spilled_over;
  int                  role_pinned;
  int                  kv_transfer_required;
  uint64_t             route_us;
} fs_cell_decision_t;

typedef struct fs_cell_stats {
  uint64_t total_routes;
  uint64_t prefix_hits;
  uint64_t full_prefix_hits;
  uint64_t spillovers;
  uint64_t role_pinned_routes;
  uint64_t degraded_fallbacks;
  uint64_t ttl_expirations;
  uint64_t affinity_entries;
  uint64_t total_matched_blocks;
  uint64_t total_requested_blocks;
  uint64_t miss_cold;
  uint64_t miss_server_routing;
  uint64_t miss_server_eviction_or_spill;
  uint64_t miss_server_alignment;
  uint64_t miss_client_prefix_mutation;
  uint64_t client_invalidated_blocks;
} fs_cell_stats_t;

typedef struct fs_cell_router fs_cell_router_t;

/* Default configuration */
fs_cell_router_config_t fs_cell_router_config_default(void);

/* Deterministic 64-bit mixing and cumulative prefix-block hashing */
uint64_t fs_cell_hash_bytes(const void* data, size_t len, uint64_t seed);

fs_status_t fs_cell_hash_tokens(const uint32_t* tokens,
                                size_t          num_tokens,
                                uint32_t        block_tokens,
                                uint64_t*       out_hashes,
                                size_t          max_hashes,
                                size_t*         out_num_hashes);

fs_status_t fs_cell_hash_prompt_bytes(const void* data,
                                      size_t      byte_len,
                                      size_t      block_bytes,
                                      uint64_t*   out_hashes,
                                      size_t      max_hashes,
                                      size_t*     out_num_hashes);

/* Lifecycle & replica registry */
fs_status_t fs_cell_router_create(const fs_cell_router_config_t* cfg,
                                  fs_cell_router_t**             out_router);

void        fs_cell_router_destroy(fs_cell_router_t* router);

fs_status_t fs_cell_router_upsert_node(fs_cell_router_t*          router,
                                       const fs_cell_node_desc_t* node);

fs_status_t fs_cell_router_update_node_telemetry(fs_cell_router_t* router,
                                                 uint32_t          node_id,
                                                 uint64_t          expected_epoch_id,
                                                 uint64_t          kv_used_blocks,
                                                 uint32_t          inflight_requests,
                                                 int               healthy);

fs_status_t fs_cell_router_get_node(const fs_cell_router_t* router,
                                    uint32_t                node_id,
                                    fs_cell_node_desc_t*    out_node);

/* Routing, affinity updates, eviction sync, TTL expiry & stats */
fs_status_t fs_cell_router_select(fs_cell_router_t*        router,
                                  const fs_cell_request_t* req,
                                  fs_cell_decision_t*      out_decision);

fs_status_t fs_cell_router_record_warm_blocks(fs_cell_router_t* router,
                                              uint32_t          node_id,
                                              uint64_t          expected_epoch_id,
                                              const uint64_t*   block_hashes,
                                              uint32_t          num_blocks,
                                              uint64_t          now_ms);

fs_status_t fs_cell_router_evict_node_blocks(fs_cell_router_t* router,
                                             uint32_t          node_id,
                                             uint64_t          expected_epoch_id,
                                             const uint64_t*   block_hashes,
                                             uint32_t          num_blocks);

fs_status_t fs_cell_router_clear_node_prefixes(fs_cell_router_t* router,
                                               uint32_t          node_id);

/* Advance a node/slice's fenced epoch ID (e.g. host-NIC/DRAM Spot preemption failover),
 * invalidating any warm-replica stamps from earlier epochs. */
fs_status_t fs_cell_router_advance_node_epoch(fs_cell_router_t* router,
                                              uint32_t          node_id,
                                              uint64_t          new_epoch_id);

fs_status_t fs_cell_router_expire_ttl(fs_cell_router_t* router,
                                      uint64_t          now_ms,
                                      uint64_t*         out_expired_count);

fs_status_t fs_cell_router_get_stats(const fs_cell_router_t* router,
                                     fs_cell_stats_t*        out_stats);

void        fs_cell_router_reset(fs_cell_router_t* router);

/* Human-readable enum names */
const char* fs_cell_policy_name(fs_cell_policy_t policy);
const char* fs_cell_role_name(fs_cell_role_t role);
const char* fs_cell_reason_name(fs_cell_reason_t reason);
const char* fs_cell_miss_class_name(fs_cell_miss_class_t miss_class);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FREESCHED_FS_CELL_ROUTER_H_ */
