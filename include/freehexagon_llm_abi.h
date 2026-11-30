/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * freehexagon_llm_abi.h - Phase 4A Clean-Room End-to-End 4-bit Qwen3 LLM
 * Streaming ABI for Qualcomm Dragonwing IQ-9075 (QCS9075, dual Hexagon
 * v73 HTP, HVX 128B, 16 MiB VTCM).  Zero Qualcomm ML SDK.
 *
 * Shared verbatim by:
 *   - libfreehexagon_llm_skel.so (32-bit Hexagon v73 freestanding skeleton,
 *     also compiled as a 64-bit host object with two independent virtual
 *     DSP instances for the mock backends), and
 *   - freehexagon_llm_runner (64-bit host C11 orchestrator).
 *
 * Every wire payload below contains fixed-width integers/floats only (no
 * pointers, no size_t) and is pinned with _Static_assert on sizes and key
 * offsets so a layout drift on either target is a compile error.
 *
 * Packed Q4G128 weight layout (normative, same as freehexagon_fh4.h FH4M v1):
 * columns are processed in 256-element blocks of 128 packed bytes; within
 * block blk, byte j low nibble indexes element blk*256+j and high nibble
 * indexes element blk*256+128+j (split-half HVX vlut32/vrmpy layout).
 * Weights are dequantized as codebook[idx] * scales[row, col/128] and
 * activations are W4A8 group-128 quantized with symmetric group-128 int8 scaling.
 */

#ifndef FREEHEXAGON_LLM_ABI_H
#define FREEHEXAGON_LLM_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define FH_LLM_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define FH_LLM_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* ------------------------------------------------------------------------- */
/* Magic, version, limits                                                    */
/* ------------------------------------------------------------------------- */

#define FH_LLM_MAGIC 0x46484C34u /* "FHL4" */
#define FH_LLM_ABI_VERSION 1u
#define FH_LLM_MAX_LAYERS 32u
#define FH_LLM_MAX_SLABS 4u

#define FH_LLM_GROUP_SIZE 128u
#define FH_LLM_BLOCK_COLS 256u
#define FH_LLM_BLOCK_PACKED_BYTES 128u
#define FH_LLM_MAX_DSP_THREADS 4u

/* Return codes: 0 is AEE_SUCCESS; negative values are skeleton errors. */
#define FH_LLM_OK 0
#define FH_LLM_EFAILED (-1)
#define FH_LLM_EBADPARM (-2)
#define FH_LLM_EUNSUPPORTED (-3)
#define FH_LLM_EBADSTATE (-4)

/* fh_llm_ping_out_t.sym_flags bits (resolved weak symbols). */
#define FH_LLM_SYM_HVX_LOCK (1u << 0)
#define FH_LLM_SYM_HVX_UNLOCK (1u << 1)
#define FH_LLM_SYM_HVX_GET_UNITS (1u << 2)
#define FH_LLM_SYM_HAP_VTCM (1u << 3)
#define FH_LLM_SYM_HAP_POWER (1u << 4)
#define FH_LLM_SYM_CRM (1u << 5)
#define FH_LLM_SYM_PTHREAD (1u << 6)
#define FH_LLM_SYM_BARRIER (1u << 7)
#define FH_LLM_SYM_MATH (1u << 8)

/* fh_llm_step_in_t.flags / fh_llm_dual_lm_in_t.flags bits. */
#define FH_STEP_STOP_AFTER_LAYER0 (1u << 0)
#define FH_STEP_DUMP_LOGITS (1u << 1)
#define FH_STEP_SKIP_LM_HEAD (1u << 2)

/* fh_llm_init_in_t.flags bits. */
#define FH_INIT_F_TURBO (1u << 0)

/* QURT_HVX_MODE_128B as passed to qurt_hvx_lock(). */
#define FH_QURT_HVX_MODE_128B 1

/* ------------------------------------------------------------------------- */
/* FastRPC scalars packing (matching freehexagon_dsp_abi.h)                  */
/* ------------------------------------------------------------------------- */

#define FH_REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut)    \
  ((uint32_t)(((uint32_t)(nAttr) << 29) | ((uint32_t)(nMethod) << 24) |    \
              ((uint32_t)(nIn) << 16) | ((uint32_t)(nOut) << 8) |           \
              ((uint32_t)(noIn) << 4) | ((uint32_t)(noOut) << 0)))

#define FH_REMOTE_SCALARS_MAKE(nMethod, nIn, nOut) \
  FH_REMOTE_SCALARS_MAKEX(0u, nMethod, nIn, nOut, 0u, 0u)

#define FH_REMOTE_SCALARS_METHOD(sc) (((sc) >> 24) & 0x1Fu)
#define FH_REMOTE_SCALARS_INBUFS(sc) (((sc) >> 16) & 0xFFu)
#define FH_REMOTE_SCALARS_OUTBUFS(sc) (((sc) >> 8) & 0xFFu)
#define FH_REMOTE_SCALARS_INHANDLES(sc) (((sc) >> 4) & 0xFu)
#define FH_REMOTE_SCALARS_OUTHANDLES(sc) (((sc) >> 0) & 0xFu)
#define FH_REMOTE_SCALARS_ATTR(sc) (((sc) >> 29) & 0x7u)

/* ------------------------------------------------------------------------- */
/* Method IDs                                                                */
/*   PING            scalars MAKE(0,1,1): pra[0]=in,  pra[1]=out             */
/*   INIT_RUNTIME    scalars MAKE(1,1,1): pra[0]=in,  pra[1]=out             */
/*   BIND_MODEL      scalars MAKE(2,1,1): pra[0]=in,  pra[1]=out             */
/*   SINGLE_HTP_STEP scalars MAKE(3,1,2): pra[0]=step_in, pra[1]=step_out,   */
/*                     pra[2]=dump (hidden if STOP_AFTER_LAYER0, else        */
/*                     logits if DUMP_LOGITS, else 4-byte dummy)             */
/*   DUAL_LAYER_ATTN scalars MAKE(4,2,2): pra[0]=dual_in, pra[1]=hidden_in,  */
/*                     pra[2]=o_partial_out, pra[3]=dual_out                 */
/*   DUAL_LAYER_FFN  scalars MAKE(5,2,2): pra[0]=dual_in, pra[1]=hidden_in,  */
/*                     pra[2]=down_partial_out, pra[3]=dual_out              */
/*   DUAL_LM_HEAD    scalars MAKE(6,2,2): pra[0]=dual_lm_in,                 */
/*                     pra[1]=hidden_in, pra[2]=logits_local or 4B dummy,    */
/*                     pra[3]=dual_lm_out                                    */
/*   SHUTDOWN        scalars MAKE(7,1,1): pra[0]=in,  pra[1]=out             */
/* ------------------------------------------------------------------------- */

#define FH_LLM_METHOD_PING 0u
#define FH_LLM_METHOD_INIT_RUNTIME 1u
#define FH_LLM_METHOD_BIND_MODEL 2u
#define FH_LLM_METHOD_SINGLE_HTP_STEP 3u
#define FH_LLM_METHOD_DUAL_LAYER_ATTN 4u
#define FH_LLM_METHOD_DUAL_LAYER_FFN 5u
#define FH_LLM_METHOD_DUAL_LM_HEAD 6u
#define FH_LLM_METHOD_SHUTDOWN 7u

/* ------------------------------------------------------------------------- */
/* Compact DSP model descriptor table (at offset 0 of slab[0])               */
/*                                                                           */
/* dtype mirrors FH4M: 0 = F32 (qdata points to rows floats, cols == 1,      */
/* scales_off == 0), 1 = Q4G128 (qdata is rows*(cols/2) packed bytes,       */
/* scales is rows*(cols/128) float32).  All qdata/scales offsets are byte    */
/* offsets inside slabs[slab_idx] and are 128-byte aligned.  For tensor-     */
/* parallel shards, O/Down column shards may be zero-padded so cols stays    */
/* a multiple of 256 (pad scales are 0 and pad activations are 0).           */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t slab_idx;
  uint32_t qdata_off;
  uint32_t scales_off;
  uint32_t rows;
  uint32_t cols;
  uint32_t dtype;
  int8_t codebook[16];
} fh_dsp_tensor_ref_t;

typedef struct {
  fh_dsp_tensor_ref_t attn_norm;
  fh_dsp_tensor_ref_t attn_q;
  fh_dsp_tensor_ref_t attn_k;
  fh_dsp_tensor_ref_t attn_v;
  fh_dsp_tensor_ref_t attn_q_norm;
  fh_dsp_tensor_ref_t attn_k_norm;
  fh_dsp_tensor_ref_t attn_o;
  fh_dsp_tensor_ref_t ffn_norm;
  fh_dsp_tensor_ref_t ffn_gate;
  fh_dsp_tensor_ref_t ffn_up;
  fh_dsp_tensor_ref_t ffn_down;
} fh_dsp_layer_refs_t;

typedef struct {
  uint32_t magic; /* FH_LLM_MAGIC */
  uint32_t num_layers;
  uint32_t hidden_size;
  uint32_t intermediate_size_local;
  uint32_t num_heads_local;
  uint32_t num_kv_heads_local;
  uint32_t head_dim;
  uint32_t vocab_size;
  uint32_t vocab_row_start;
  uint32_t vocab_rows_local;
  uint32_t max_seq_len;
  uint32_t rank;
  uint32_t world_size;
  uint32_t has_qk_norm;
  float rms_norm_eps;
  float rope_theta;
  /* Valid on rank 0 / single-HTP.  On dual-HTP shards each rank carries its
   * local vocab slice [vocab_rows_local, hidden] in lm_head and the host
   * performs the embedding lookup; token_embd.rows is then 0. */
  fh_dsp_tensor_ref_t token_embd;
  fh_dsp_tensor_ref_t lm_head;
  fh_dsp_tensor_ref_t output_norm;
  fh_dsp_layer_refs_t layers[FH_LLM_MAX_LAYERS];
} fh_dsp_model_table_t;

/* ------------------------------------------------------------------------- */
/* Method 0: PING                                                            */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;
  uint32_t probe_hvx_lock;
  uint32_t reserved[2];
} fh_llm_ping_in_t;

typedef struct {
  uint32_t magic;
  uint32_t abi_version;
  uint32_t is_hexagon;
  uint32_t hvx_units_raw;
  int32_t hvx_lock_rc;
  uint32_t sym_flags;
  uint64_t utimer_before; /* c31:30 (emulated on host) */
  uint64_t utimer_after;
  uint32_t reserved[2];
} fh_llm_ping_out_t;

/* ------------------------------------------------------------------------- */
/* Method 1: INIT_RUNTIME (DCVS v3 turbo + 8 MiB VTCM + persistent pool)     */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;
  uint32_t num_threads; /* 1..4 HVX threads per HTP */
  uint32_t flags;       /* FH_INIT_F_TURBO */
  uint32_t reserved;
} fh_llm_init_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t threads_used;
  uint32_t vtcm_bytes;
  uint32_t hvx_units_raw;
  uint32_t used_hvx;
  uint32_t eff_mhz_x1000; /* calibrated c15:14 vs c31:30 (19.2 MHz UTIMER) */
  uint32_t sym_flags;
  uint64_t utimer_delta;
  uint64_t pcycle_delta;
  uint32_t reserved[2];
} fh_llm_init_out_t;

/* ------------------------------------------------------------------------- */
/* Method 2: BIND_MODEL                                                      */
/*                                                                           */
/* Slabs and workspace are pre-allocated and pre-mapped by the host (zero    */
/* DSP malloc): on silicon slab_vaddr/workspace_vaddr are DSP virtual       */
/* addresses returned by remote_mem_map; in host mock mode they are ignored  */
/* and fh_llm_mock_bind_ptrs supplies the real host pointers per handle.     */
/* Workspace layout (byte offsets inside the workspace allocation):          */
/*   rope_cos  float[max_seq_len * (head_dim/2)]                             */
/*   rope_sin  float[max_seq_len * (head_dim/2)]                             */
/*   k_cache   float[num_layers * max_seq_len * kv_local * head_dim]       */
/*   v_cache   float[num_layers * max_seq_len * kv_local * head_dim]       */
/*   scratch   >= 2 MiB, sub-layout from fh_scratch_offsets() below          */
/* KV element order is [layer][pos][kv_head][head_dim].                      */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;
  uint32_t slab_vaddr[FH_LLM_MAX_SLABS];
  uint32_t slab_bytes[FH_LLM_MAX_SLABS];
  uint32_t workspace_vaddr;
  uint32_t workspace_bytes;
  uint32_t rope_cos_off;
  uint32_t rope_sin_off;
  uint32_t k_cache_off;
  uint32_t v_cache_off;
  uint32_t scratch_off;
  uint32_t scratch_bytes;
  uint32_t reserved[2];
} fh_llm_bind_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t num_layers;
  uint32_t hidden_size;
  uint32_t vocab_rows_local;
  uint32_t rank;
  uint32_t world_size;
  uint32_t reserved;
} fh_llm_bind_out_t;

/* ------------------------------------------------------------------------- */
/* Method 3: SINGLE_HTP_STEP (full token forward + greedy argmax)            */
/*                                                                           */
/* Always runs the complete forward (embedding, all layers, final norm,      */
/* LM-head argmax) and updates the KV cache at pos.  Dump selection:         */
/* FH_STEP_STOP_AFTER_LAYER0 writes float hidden[hidden_size] captured       */
/* after layer 0; otherwise FH_STEP_DUMP_LOGITS writes float                 */
/* logits[vocab_rows_local]; otherwise pra[2] is a 4-byte dummy.             */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;
  uint32_t token_id;
  uint32_t pos;
  uint32_t flags; /* FH_STEP_* */
} fh_llm_step_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t next_token_id; /* global id (includes vocab_row_start) */
  uint32_t threads_used;
  uint32_t used_hvx;
  float argmax_val;
  uint64_t utimer_start; /* c31:30 */
  uint64_t utimer_end;
  uint64_t pcycle_start; /* c15:14 */
  uint64_t pcycle_end;
  uint32_t reserved[2];
} fh_llm_step_out_t;

/* ------------------------------------------------------------------------- */
/* Methods 4/5: DUAL_LAYER_ATTN / DUAL_LAYER_FFN                             */
/*                                                                           */
/* hidden_in is the full residual stream float[hidden_size].  Each rank      */
/* applies the replicated RMSNorm, its row-sharded projections, and its      */
/* column-sharded output projection, returning a partial float[hidden]       */
/* that the host sums: x = hidden_in + partial_rank0 + partial_rank1.        */
/* ATTN additionally owns the rank-local KV cache slice at (layer, pos).     */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;
  uint32_t layer;
  uint32_t pos;
  uint32_t flags; /* reserved, must be 0 */
} fh_llm_dual_layer_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t threads_used;
  uint32_t used_hvx;
  uint64_t utimer_start;
  uint64_t utimer_end;
  uint64_t pcycle_start;
  uint64_t pcycle_end;
} fh_llm_dual_layer_out_t;

/* ------------------------------------------------------------------------- */
/* Method 6: DUAL_LM_HEAD                                                    */
/*                                                                           */
/* hidden_in is the pre-final-norm residual float[hidden_size].  Each rank   */
/* applies the replicated output RMSNorm and its vocab-row-sharded LM head,  */
/* returning its local argmax (global id) plus optional full local logits    */
/* when FH_STEP_DUMP_LOGITS is set (otherwise pra[2] is a 4-byte dummy).     */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;
  uint32_t flags; /* FH_STEP_DUMP_LOGITS */
  uint32_t reserved[2];
} fh_llm_dual_lm_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t argmax_id; /* global id (includes vocab_row_start) */
  uint32_t threads_used;
  uint32_t used_hvx;
  float argmax_val;
  uint64_t utimer_start;
  uint64_t utimer_end;
  uint64_t pcycle_start;
  uint64_t pcycle_end;
} fh_llm_dual_lm_out_t;

/* ------------------------------------------------------------------------- */
/* Method 7: SHUTDOWN                                                        */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;
  uint32_t reserved[3];
} fh_llm_shutdown_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t reserved[2];
} fh_llm_shutdown_out_t;

/* ------------------------------------------------------------------------- */
/* Remote argument descriptor (FastRPC remote_arg buffer form)               */
/* ------------------------------------------------------------------------- */

typedef struct {
  void *buf;
  uint32_t len;
#if !defined(__hexagon__)
  uint32_t reserved_pad; /* keeps the 64-bit host struct 8-byte aligned */
#endif
} fh_remote_arg_t;

typedef fh_remote_arg_t dsp_remote_arg_t;

/* ------------------------------------------------------------------------- */
/* Scratch sub-layout inside the workspace scratch region                    */
/*                                                                           */
/* All offsets are 128-byte aligned byte offsets relative to scratch base.   */
/* Buffers: hidden, normed (hidden each), q (heads_local*head_dim), k and v  */
/* (kv_local*head_dim each), attn_out (heads_local*head_dim), gate and up    */
/* (inter_local each; gate doubles as the SwiGLU mid buffer), o_buf         */
/* (hidden), x_q int8[max_cols], x_scale float[max_cols/128], and scores     */
/* float[heads_local * max_seq_len] (one private row per query head so       */
/* attention parallelizes by head with no sharing).  max_cols is the         */
/* largest GEMV reduction dimension including O/Down zero padding.          */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t hidden_off;
  uint32_t normed_off;
  uint32_t q_off;
  uint32_t k_off;
  uint32_t v_off;
  uint32_t attn_out_off;
  uint32_t gate_off;
  uint32_t up_off;
  uint32_t o_buf_off;
  uint32_t x_q_off;
  uint32_t x_scale_off;
  uint32_t scores_off;
  uint32_t total_bytes;
  uint32_t max_cols;
} fh_scratch_layout_t;

#if defined(__GNUC__) || defined(__clang__)
#define FH_LLM_MAYBE_UNUSED __attribute__((unused))
#else
#define FH_LLM_MAYBE_UNUSED
#endif

static inline FH_LLM_MAYBE_UNUSED uint32_t fh_llm_align128_u32(uint32_t n) {
  return (n + 127u) & ~127u;
}

static inline FH_LLM_MAYBE_UNUSED fh_scratch_layout_t fh_scratch_offsets(
    uint32_t hidden_size, uint32_t inter_local, uint32_t heads_local,
    uint32_t kv_local, uint32_t head_dim, uint32_t max_seq_len,
    uint32_t attn_o_cols_padded, uint32_t ffn_down_cols_padded) {
  fh_scratch_layout_t s;
  uint32_t q_elems = heads_local * head_dim;
  uint32_t kv_elems = kv_local * head_dim;
  uint32_t max_cols = hidden_size;
  uint32_t cur = 0u;
  if (attn_o_cols_padded > max_cols) max_cols = attn_o_cols_padded;
  if (ffn_down_cols_padded > max_cols) max_cols = ffn_down_cols_padded;
  if (q_elems > max_cols) max_cols = q_elems;
  if (inter_local > max_cols) max_cols = inter_local;
  s.max_cols = fh_llm_align128_u32(max_cols);
  s.hidden_off = cur; cur += fh_llm_align128_u32(hidden_size * 4u);
  s.normed_off = cur; cur += fh_llm_align128_u32(hidden_size * 4u);
  s.q_off = cur; cur += fh_llm_align128_u32(q_elems * 4u);
  s.k_off = cur; cur += fh_llm_align128_u32(kv_elems * 4u);
  s.v_off = cur; cur += fh_llm_align128_u32(kv_elems * 4u);
  /* attn_out is allocated for the padded O reduction width so zero pad
   * columns have storage; gate/up likewise for the padded Down width. */
  s.attn_out_off = cur;
  cur += fh_llm_align128_u32(attn_o_cols_padded * 4u);
  s.gate_off = cur; cur += fh_llm_align128_u32(ffn_down_cols_padded * 4u);
  s.up_off = cur; cur += fh_llm_align128_u32(inter_local * 4u);
  s.o_buf_off = cur; cur += fh_llm_align128_u32(hidden_size * 4u);
  s.x_q_off = cur; cur += fh_llm_align128_u32(s.max_cols);
  s.x_scale_off = cur; cur += fh_llm_align128_u32((s.max_cols / 128u) * 4u);
  s.scores_off = cur;
  cur += fh_llm_align128_u32(heads_local * max_seq_len * 4u);
  s.total_bytes = cur;
  return s;
}

/* Decode one 4-bit index from a packed row (split-half layout, shift-only
 * so freestanding 32-bit code needs no divide helper). */
static inline FH_LLM_MAYBE_UNUSED uint32_t fh_llm_packed_index(const uint8_t *packed_row,
                                           uint32_t col) {
  uint32_t blk = col >> 8;
  uint32_t within = col & 255u;
  if (within < 128u) {
    return (uint32_t)(packed_row[(blk << 7) + within] & 0x0Fu);
  }
  return (uint32_t)(packed_row[(blk << 7) + (within - 128u)] >> 4) & 0x0Fu;
}

/* ------------------------------------------------------------------------- */
/* Skeleton entry points                                                     */
/* ------------------------------------------------------------------------- */

int freehexagon_llm_skel_invoke(uint32_t _sc, dsp_remote_arg_t *_pra);
int freehexagon_llm_skel_handle_invoke(uint64_t _h, uint32_t _sc,
                                       dsp_remote_arg_t *_pra);
int skel_invoke(uint32_t _sc, dsp_remote_arg_t *_pra);

#if !defined(__hexagon__)
/* Host mock only: bind real host slab/workspace pointers to a virtual DSP
 * instance (handle 1 = rank 0 / cdsp0, handle 2 = rank 1 / cdsp1) before
 * invoking BIND_MODEL through freehexagon_llm_skel_handle_invoke. */
void fh_llm_mock_bind_ptrs(uint64_t handle, void *const slabs[4],
                           void *workspace);
#endif

/* ------------------------------------------------------------------------- */
/* Fixed layout guarantees (identical on 32-bit Hexagon and 64-bit host)     */
/* ------------------------------------------------------------------------- */

FH_LLM_STATIC_ASSERT(sizeof(fh_dsp_tensor_ref_t) == 40u, "tensor_ref 40B");
FH_LLM_STATIC_ASSERT(offsetof(fh_dsp_tensor_ref_t, codebook) == 24u, "ref.cb @24");
FH_LLM_STATIC_ASSERT(sizeof(fh_dsp_layer_refs_t) == 440u, "layer_refs 440B");
FH_LLM_STATIC_ASSERT(sizeof(fh_dsp_model_table_t) == 14264u, "model_table 14264B");
FH_LLM_STATIC_ASSERT(offsetof(fh_dsp_model_table_t, token_embd) == 64u, "embd @64");
FH_LLM_STATIC_ASSERT(offsetof(fh_dsp_model_table_t, lm_head) == 104u, "lm @104");
FH_LLM_STATIC_ASSERT(offsetof(fh_dsp_model_table_t, output_norm) == 144u,
               "out_norm @144");
FH_LLM_STATIC_ASSERT(offsetof(fh_dsp_model_table_t, layers) == 184u, "layers @184");

FH_LLM_STATIC_ASSERT(sizeof(fh_llm_ping_in_t) == 16u, "ping_in 16B");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_ping_out_t) == 48u, "ping_out 48B");
FH_LLM_STATIC_ASSERT(offsetof(fh_llm_ping_out_t, utimer_before) == 24u, "ping.u0 @24");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_init_in_t) == 16u, "init_in 16B");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_init_out_t) == 56u, "init_out 56B");
FH_LLM_STATIC_ASSERT(offsetof(fh_llm_init_out_t, utimer_delta) == 32u, "init.du @32");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_bind_in_t) == 76u, "bind_in 76B");
FH_LLM_STATIC_ASSERT(offsetof(fh_llm_bind_in_t, slab_vaddr) == 4u, "bind.slab @4");
FH_LLM_STATIC_ASSERT(offsetof(fh_llm_bind_in_t, workspace_vaddr) == 36u,
               "bind.ws @36");
FH_LLM_STATIC_ASSERT(offsetof(fh_llm_bind_in_t, scratch_off) == 60u,
               "bind.scratch @60");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_bind_out_t) == 32u, "bind_out 32B");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_step_in_t) == 16u, "step_in 16B");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_step_out_t) == 64u, "step_out 64B");
FH_LLM_STATIC_ASSERT(offsetof(fh_llm_step_out_t, argmax_val) == 20u, "step.av @20");
FH_LLM_STATIC_ASSERT(offsetof(fh_llm_step_out_t, utimer_start) == 24u, "step.u0 @24");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_dual_layer_in_t) == 16u, "dual_in 16B");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_dual_layer_out_t) == 48u, "dual_out 48B");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_dual_lm_in_t) == 16u, "dlm_in 16B");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_dual_lm_out_t) == 56u, "dlm_out 56B");
FH_LLM_STATIC_ASSERT(offsetof(fh_llm_dual_lm_out_t, argmax_val) == 20u, "dlm.av @20");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_shutdown_in_t) == 16u, "shut_in 16B");
FH_LLM_STATIC_ASSERT(sizeof(fh_llm_shutdown_out_t) == 16u, "shut_out 16B");
FH_LLM_STATIC_ASSERT(sizeof(fh_scratch_layout_t) == 56u, "scratch_layout 56B");

#if defined(__hexagon__)
FH_LLM_STATIC_ASSERT(sizeof(dsp_remote_arg_t) == 8u, "remote_arg 8B on Hexagon");
FH_LLM_STATIC_ASSERT(sizeof(void *) == 4u, "Hexagon expects 32-bit pointers");
#endif

#undef FH_LLM_STATIC_ASSERT
#undef FH_LLM_MAYBE_UNUSED

#ifdef __cplusplus
}
#endif

#endif /* FREEHEXAGON_LLM_ABI_H */
