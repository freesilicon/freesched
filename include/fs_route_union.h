/*
 * fs_route_union - Route-Union DSpark speculative batch admission planner
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 public ABI (zero external runtime dependencies).
 *
 * A draft batch priced by the sum of per-token misses double-counts experts
 * that several candidate tokens miss together. Admission uses the exact byte
 * size of the UNION of missing .fspack expert extents (layer_id, expert_id),
 * after dropping experts that are already resident. The planner does not read
 * those extents. A later load or Route Replay Meter step is what issues I/O,
 * and only for the admitted prefix.
 *
 * Hard-cap (default, hard_cap != 0):
 *   Admit the longest token prefix whose missing-extent union fits in
 *   io_byte_budget. If token 0 itself does not fit, admit 0 and issue no reads.
 * Hard-cap off (hard_cap == 0):
 *   Same shrink, but the floor is one token even when that token's union
 *   exceeds the budget. Reads are still limited to that one token.
 * When the budget can hold token 0, admitted_k is at least 1.
 *
 * io_byte_budget == UINT64_MAX admits the whole requested batch.
 * io_byte_budget == 0 admits a prefix only when its missing-extent union is
 * empty (every selected expert is already resident).
 *
 * Route Replay Meter (fs_route_replay) remains the authority for flash miss
 * bytes. This planner's naive/union figures are the pre-read admission price.
 * Warm expert-cache hits are not counted as miss bytes here, and a replay must
 * not relabel warm page-cache hits as flash traffic.
 */
#ifndef FS_ROUTE_UNION_H_
#define FS_ROUTE_UNION_H_

#include "freesched.h"
#include "fs_moe_stream.h"
#include "fs_route_replay.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FNV-1a 64-bit offset basis. Reference fingerprints mix with this prime:
 *   hash = (hash ^ value) * 0x100000001b3
 * Not a cryptographic hash and not a substitute for the replay payload checksum.
 */
#define FS_ROUTE_UNION_FNV_OFFSET 0xcbf29ce484222325ULL

#define FS_ROUTE_UNION_MAX_LAYERS 8u
#define FS_ROUTE_UNION_MAX_K      32u
#define FS_ROUTE_UNION_MAX_TOP_K  FS_MOE_MAX_TOP_K

/* Unlock gate: discarded speculative meter miss bytes / useful miss bytes. */
#define FS_ROUTE_UNION_WASTE_GATE_PERCENT 20u

typedef enum fs_route_union_policy {
  FS_ROUTE_UNION_POLICY_FIXED = 0, /* Read every draft token, then commit the prefix. */
  FS_ROUTE_UNION_POLICY_UNION = 1  /* Read only the budget-admitted prefix. */
} fs_route_union_policy_t;

typedef struct fs_route_union_config {
  uint32_t struct_size;
  uint64_t io_byte_budget; /* UINT64_MAX = unlimited. 0 = only an empty miss union fits. */
  int      hard_cap;       /* Non-zero: admit 0 when token 0 exceeds the budget. */
} fs_route_union_config_t;

/*
 * One MoE layer. Byte spans come from `pack` when it is set (exact .fspack
 * expert extent). Otherwise the span is
 *   [base_file_offset + expert_id * extent_bytes, extent_bytes).
 * Residency: `resident[expert_id] != 0` wins when `resident` is non-NULL.
 * Otherwise `streamer` is queried. With neither, every expert is a miss.
 */
typedef struct fs_route_union_layer {
  uint32_t             layer_id;
  uint32_t             num_experts; /* 0 and pack set -> header num_experts */
  uint64_t             extent_bytes;
  uint64_t             base_file_offset;
  const fs_fspack_file_t* pack;
  fs_moe_streamer_t*   streamer;
  const uint8_t*       resident;
} fs_route_union_layer_t;

/*
 * expert_ids holds num_layers * k_tokens * top_k ids, layer-major:
 *   index = ((layer * k_tokens + token) * top_k) + j
 */
typedef struct fs_route_union_batch {
  uint32_t                      k_tokens; /* 1..FS_ROUTE_UNION_MAX_K */
  uint32_t                      top_k;    /* 1..FS_ROUTE_UNION_MAX_TOP_K */
  uint32_t                      num_layers;
  const fs_route_union_layer_t* layers;
  const uint32_t*               expert_ids;
} fs_route_union_batch_t;

typedef struct fs_route_union_extent {
  uint32_t layer_index;
  uint32_t layer_id;
  uint32_t expert_id;
  uint64_t file_offset;
  uint64_t byte_size;
  uint32_t token_mask;  /* Bit t set when requested token t selects this extent. */
  uint32_t first_token; /* Earliest requested token that selects this extent. */
} fs_route_union_extent_t;

/*
 * Metrics over the requested batch and over the admitted prefix.
 * naive_miss_bytes counts each token's unique missing extents, so a shared
 * miss is counted once per token. union_miss_bytes counts each missing extent
 * once. dedup_bytes_saved = naive_miss_bytes - union_miss_bytes.
 * discarded_speculative_bytes = union(requested) - union(admitted). Those
 * extents are outside the admitted read set.
 *
 * When out_extents is non-NULL the array is ordered admitted-prefix extents
 * first (admitted_extent_count of them), then extents that appear only in the
 * discarded tail. Only the admitted prefix may be read.
 */
typedef struct fs_route_union_decision {
  uint32_t requested_k;
  uint32_t admitted_k;
  uint64_t io_byte_budget;
  int      hard_cap;
  int      single_token_fits;
  int      budget_unlimited;

  uint64_t naive_miss_bytes;
  uint64_t union_miss_bytes;
  uint64_t dedup_bytes_saved;

  uint64_t admitted_naive_miss_bytes;
  uint64_t admitted_union_miss_bytes;
  uint64_t admitted_dedup_bytes_saved;
  uint64_t discarded_speculative_bytes;

  uint32_t requested_extent_count;
  uint32_t admitted_extent_count;
} fs_route_union_decision_t;

typedef fs_status_t (*fs_route_union_extent_fn)(const fs_route_union_extent_t* extent,
                                               void*                          user);

fs_route_union_config_t fs_route_union_config_default(void);

uint64_t fs_route_union_mix_u64(uint64_t hash, uint64_t value);

/* Bits [0, local_index] set. Discarded tokens are not part of this mask. */
uint64_t fs_route_union_causal_mask(uint32_t local_index);

/*
 * Exact committed-token fingerprint. Mixes the global committed index, the
 * in-batch local index, the causal mask, each route id in order (duplicates
 * preserved), the Route Replay Meter token payload checksum, then prior
 * committed outputs in the same draft (prior_outputs[0 .. local_index)).
 * prior_outputs may be NULL only when local_index is 0.
 */
uint64_t fs_route_union_reference_output(uint32_t        global_index,
                                        uint32_t        local_index,
                                        const uint32_t* expert_ids,
                                        uint32_t        top_k,
                                        uint64_t        payload_checksum,
                                        const uint64_t* prior_outputs);

/*
 * Plan admission. No reads. out_extents may be NULL. On success, when
 * out_extent_count is non-NULL it receives requested_extent_count (the number
 * of missing extents in the requested union). A short out_extents buffer
 * returns FS_ERR_OVERFLOW and does not write the decision.
 */
fs_status_t fs_route_union_admit(const fs_route_union_config_t* cfg,
                                 const fs_route_union_batch_t*  batch,
                                 fs_route_union_decision_t*     out_decision,
                                 fs_route_union_extent_t*       out_extents,
                                 uint32_t                       extent_capacity,
                                 uint32_t*                      out_extent_count);

/* Invoke fn once per admitted extent. Extents at index >= admitted_extent_count are not visited. */
fs_status_t fs_route_union_visit_admitted(const fs_route_union_extent_t* extents,
                                         uint32_t                       admitted_extent_count,
                                         uint32_t                       extent_count,
                                         fs_route_union_extent_fn       fn,
                                         void*                          user,
                                         uint32_t*                      out_visits);

/*
 * Acquire and release each admitted missing extent on that layer's streamer.
 * Does not touch extents outside the admitted prefix. A NULL streamer on an
 * admitted extent returns FS_ERR_INVALID_ARG. admitted_extent_count == 0
 * issues no reads.
 */
fs_status_t fs_route_union_load_admitted(const fs_route_union_batch_t*  batch,
                                        const fs_route_union_extent_t* extents,
                                        uint32_t                       admitted_extent_count,
                                        uint32_t                       extent_count,
                                        uint32_t*                      out_loads);

/* =========================================================================
 * Public Route Replay Meter fixture and fixed-batch vs union comparison
 * ========================================================================= */

/*
 * Declared public workload (tests/fixtures/route_union_dspark_public.txt).
 * Every group is draft_k tokens. Local token 0 repeats experts {0,1}.
 * Later tokens in the group use overlapping cold expert pairs that the
 * verified token does not need. accept_prefix tokens are the committed
 * output; the fixed-batch policy still reads the rest.
 *
 * derive_cold_verified_budget != 0 selects the I/O budget as the cold unique
 * extent bytes of trace token 0 (duplicate route ids within that token count
 * once). A zero io_byte_budget is then ignored. The derived budget holds the
 * verified token and rejects a later token that adds any further miss.
 */
typedef struct fs_route_union_fixture_spec {
  uint32_t struct_size;
  uint32_t num_experts;
  uint32_t expert_kib;
  uint32_t num_groups;
  uint32_t draft_k;
  uint32_t top_k;
  uint32_t slot_count;
  uint32_t accept_prefix;
  uint32_t layer_id;
  uint64_t seed;
  uint64_t io_byte_budget;
  int      derive_cold_verified_budget;
  int      hard_cap;
} fs_route_union_fixture_spec_t;

typedef struct fs_route_union_policy_meter {
  uint64_t useful_miss_bytes; /* Route Replay Meter. Not the planner estimate. */
  uint64_t cache_hits;        /* Resident expert hits. Not flash traffic. */
  uint64_t cache_misses;
  uint64_t tokens_replayed;
  uint64_t discarded_meter_miss_bytes; /* Meter miss bytes of replayed tokens past accept_prefix. */
  uint64_t committed_tokens;
  uint64_t reference_checksum;
  uint64_t expert_id_checksum;
  uint64_t causal_mask_checksum;
  uint64_t payload_checksum;
  uint64_t planner_naive_miss_bytes;
  uint64_t planner_union_miss_bytes;
  uint64_t planner_dedup_bytes_saved;
  uint64_t planner_admitted_union_miss_bytes;
  uint64_t planner_discarded_speculative_bytes;
  uint32_t batches;
  uint64_t requested_tokens;
  uint64_t controller_admitted_tokens;
  int      io_uring_probed;
  uint64_t drain_violations;
  uint64_t expert_stride_bytes;
} fs_route_union_policy_meter_t;

typedef struct fs_route_union_compare_result {
  fs_route_union_policy_meter_t fixed_batch;
  fs_route_union_policy_meter_t route_union;
  uint64_t                      io_byte_budget_used;
  uint32_t                      waste_gate_percent;
  int                           waste_gate_met;
  int                           union_reduced_flash;
  int                           outputs_exact;
} fs_route_union_compare_result_t;

fs_route_union_fixture_spec_t fs_route_union_public_fixture_spec(void);

/* Deterministic public trace. Fills sha256_hex over the canonical route lines. */
fs_status_t fs_route_union_generate_public_trace(const fs_route_union_fixture_spec_t* spec,
                                                 fs_route_trace_t*                    out_trace);

/*
 * Replay one policy. Fixed reads every draft token and commits accept_prefix.
 * Union reads only the admitted prefix. Flash totals come from the meter.
 * Residency snapshots passed into the planner are the meter's resident slots,
 * taken before each batch's reads.
 */
fs_status_t fs_route_union_replay_policy(const fs_fspack_file_t*              pack,
                                        const fs_route_trace_t*              trace,
                                        const fs_route_union_fixture_spec_t* spec,
                                        fs_route_union_policy_t              policy,
                                        fs_route_union_policy_meter_t*       out_meter);

/* Run fixed and union policies and set the waste / exactness gates. */
fs_status_t fs_route_union_compare_replay(const fs_fspack_file_t*              pack,
                                         const fs_route_trace_t*              trace,
                                         const fs_route_union_fixture_spec_t* spec,
                                         fs_route_union_compare_result_t*     out_result);

/*
 * compare_replay restricted to the declared public spec and a trace whose
 * expert ids match fs_route_union_generate_public_trace() for that spec.
 * The pack's expert count, layer index, and stride must match the spec.
 */
fs_status_t fs_route_union_compare_public(const fs_fspack_file_t*          pack,
                                         const fs_route_trace_t*          trace,
                                         fs_route_union_compare_result_t* out_result);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_ROUTE_UNION_H_ */
