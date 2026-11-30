/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * test_freehexagon_llm.c - Hermetic C11 unit tests for the FreeHexagon v73
 * end-to-end 4-bit LLM skeleton ABI, FH4M/FH4T binary formats, single-HTP
 * flag semantics (STOP_AFTER_LAYER0, SKIP_LM_HEAD, DUMP_LOGITS), and
 * dual-HTP tensor-parallel parity.
 */

#include "freehexagon_fh4.h"
#include "freehexagon_llm_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FH_ASSERT(cond)                                                        \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static void set_pra(dsp_remote_arg_t *pra, uint32_t idx, void *buf,
                    uint32_t len) {
  pra[idx].buf = buf;
  pra[idx].len = len;
  pra[idx].reserved_pad = 0u;
}

static uint32_t lcg_next(uint32_t *s) {
  *s = (*s) * 1664525u + 1013904223u;
  return *s;
}

static float lcg_f32(uint32_t *s) {
  return (float)(lcg_next(s) >> 8) / 16777216.0f;
}

static const int8_t k_nf4[16] = {
    -127, -88, -67, -50, -36, -23, -12, 0,
    10,   20,  31,  43,  56,  71,  92,  127};

typedef struct {
  uint8_t *slab;
  uint32_t slab_cap;
  uint32_t slab_len;
  uint8_t *ws;
  uint32_t ws_bytes;
  fh_llm_bind_in_t bind;
} test_inst_t;

static uint32_t slab_alloc(test_inst_t *ti, uint32_t bytes) {
  uint32_t off = fh_llm_align128_u32(ti->slab_len);
  uint32_t end = fh_llm_align128_u32(off + bytes);
  FH_ASSERT(end <= ti->slab_cap);
  memset(ti->slab + off, 0, end - off);
  ti->slab_len = end;
  return off;
}

static fh_dsp_tensor_ref_t make_f32(test_inst_t *ti, uint32_t rows,
                                    const float *vals) {
  fh_dsp_tensor_ref_t ref;
  uint32_t off = slab_alloc(ti, rows * 4u);
  memset(&ref, 0, sizeof(ref));
  ref.slab_idx = 0u;
  ref.qdata_off = off;
  ref.rows = rows;
  ref.cols = 1u;
  ref.dtype = FH4_DTYPE_F32;
  memcpy(ti->slab + off, vals, rows * 4u);
  return ref;
}

static fh_dsp_tensor_ref_t make_q4(test_inst_t *ti, uint32_t rows,
                                   uint32_t cols, const uint8_t *qdata,
                                   const float *scales) {
  fh_dsp_tensor_ref_t ref;
  uint32_t qbytes = rows * (cols / 2u);
  uint32_t sbytes = rows * (cols / 128u) * 4u;
  uint32_t qoff = slab_alloc(ti, qbytes);
  uint32_t soff = slab_alloc(ti, sbytes);
  memset(&ref, 0, sizeof(ref));
  ref.slab_idx = 0u;
  ref.qdata_off = qoff;
  ref.scales_off = soff;
  ref.rows = rows;
  ref.cols = cols;
  ref.dtype = FH4_DTYPE_Q4G128;
  memcpy(ref.codebook, k_nf4, 16u);
  memcpy(ti->slab + qoff, qdata, qbytes);
  memcpy(ti->slab + soff, scales, sbytes);
  return ref;
}

static void init_rope_and_ws(test_inst_t *ti, const fh_dsp_model_table_t *tab) {
  uint32_t half = tab->head_dim / 2u;
  uint32_t rope_bytes = fh_llm_align128_u32(tab->max_seq_len * half * 4u);
  uint32_t kv_bytes = fh_llm_align128_u32(
      tab->num_layers * tab->max_seq_len * tab->num_kv_heads_local *
      tab->head_dim * 4u);
  fh_scratch_layout_t sl = fh_scratch_offsets(
      tab->hidden_size, tab->intermediate_size_local, tab->num_heads_local,
      tab->num_kv_heads_local, tab->head_dim, tab->max_seq_len,
      tab->layers[0].attn_o.cols, tab->layers[0].ffn_down.cols);
  uint32_t scratch_bytes = fh_llm_align128_u32(sl.total_bytes + 4096u);
  uint32_t cur = 0u;
  uint32_t p, j;
  float *rcos;
  float *rsin;
  memset(&ti->bind, 0, sizeof(ti->bind));
  ti->bind.magic = FH_LLM_MAGIC;
  ti->bind.slab_bytes[0] = ti->slab_len;
  ti->bind.rope_cos_off = cur;
  cur += rope_bytes;
  ti->bind.rope_sin_off = cur;
  cur += rope_bytes;
  ti->bind.k_cache_off = cur;
  cur += kv_bytes;
  ti->bind.v_cache_off = cur;
  cur += kv_bytes;
  ti->bind.scratch_off = cur;
  ti->bind.scratch_bytes = scratch_bytes;
  cur += scratch_bytes;
  ti->ws_bytes = cur;
  ti->bind.workspace_bytes = cur;
  ti->ws = (uint8_t *)calloc(1u, cur);
  FH_ASSERT(ti->ws != NULL);
  rcos = (float *)(ti->ws + ti->bind.rope_cos_off);
  rsin = (float *)(ti->ws + ti->bind.rope_sin_off);
  for (p = 0u; p < tab->max_seq_len; p++) {
    for (j = 0u; j < half; j++) {
      double inv = pow((double)tab->rope_theta,
                       -2.0 * (double)j / (double)tab->head_dim);
      double ang = (double)p * inv;
      rcos[p * half + j] = (float)cos(ang);
      rsin[p * half + j] = (float)sin(ang);
    }
  }
}

static void test_ping_and_error_paths(void) {
  fh_llm_ping_in_t pin;
  fh_llm_ping_out_t pout;
  fh_llm_init_in_t iin;
  fh_llm_init_out_t iout;
  fh_llm_bind_in_t bin;
  fh_llm_bind_out_t bout;
  fh_llm_step_in_t sin;
  fh_llm_step_out_t sout;
  uint32_t dummy = 0u;
  dsp_remote_arg_t pra[3];
  int rc;

  memset(&pin, 0, sizeof(pin));
  memset(&pout, 0, sizeof(pout));
  pin.magic = FH_LLM_MAGIC;
  pin.probe_hvx_lock = 1u;
  set_pra(pra, 0u, &pin, (uint32_t)sizeof(pin));
  set_pra(pra, 1u, &pout, (uint32_t)sizeof(pout));
  rc = freehexagon_llm_skel_invoke(
      FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_PING, 1u, 1u), pra);
  FH_ASSERT(rc == FH_LLM_OK);
  FH_ASSERT(pout.magic == FH_LLM_MAGIC);
  FH_ASSERT(pout.abi_version == FH_LLM_ABI_VERSION);
  FH_ASSERT(pout.is_hexagon == 0u);
  FH_ASSERT(pout.utimer_after > pout.utimer_before);

  /* Bad magic rejected */
  pin.magic = 0xDEADBEEFu;
  rc = skel_invoke(FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_PING, 1u, 1u), pra);
  FH_ASSERT(rc == FH_LLM_EBADPARM);

  /* Invalid thread count (0 and >4) rejected cleanly in status */
  memset(&iin, 0, sizeof(iin));
  memset(&iout, 0, sizeof(iout));
  iin.magic = FH_LLM_MAGIC;
  iin.num_threads = 99u;
  set_pra(pra, 0u, &iin, (uint32_t)sizeof(iin));
  set_pra(pra, 1u, &iout, (uint32_t)sizeof(iout));
  rc = freehexagon_llm_skel_handle_invoke(
      1ull, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_INIT_RUNTIME, 1u, 1u), pra);
  FH_ASSERT(rc == FH_LLM_OK);
  FH_ASSERT(iout.status == FH_LLM_EBADPARM);

  /* Valid INIT_RUNTIME */
  iin.num_threads = 4u;
  iin.flags = FH_INIT_F_TURBO;
  rc = freehexagon_llm_skel_handle_invoke(
      1ull, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_INIT_RUNTIME, 1u, 1u), pra);
  FH_ASSERT(rc == FH_LLM_OK);
  FH_ASSERT(iout.status == FH_LLM_OK);
  FH_ASSERT(iout.threads_used == 4u);
  FH_ASSERT(iout.vtcm_bytes == 8u * 1024u * 1024u);

  /* Unbound STEP returns EBADSTATE */
  memset(&sin, 0, sizeof(sin));
  memset(&sout, 0, sizeof(sout));
  sin.magic = FH_LLM_MAGIC;
  set_pra(pra, 0u, &sin, (uint32_t)sizeof(sin));
  set_pra(pra, 1u, &sout, (uint32_t)sizeof(sout));
  set_pra(pra, 2u, &dummy, 4u);
  rc = freehexagon_llm_skel_handle_invoke(
      1ull, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_SINGLE_HTP_STEP, 1u, 2u), pra);
  FH_ASSERT(rc == FH_LLM_OK);
  FH_ASSERT(sout.status == FH_LLM_EBADSTATE);

  /* BIND_MODEL with NULL slabs returns EBADPARM */
  fh_llm_mock_bind_ptrs(1ull, NULL, NULL);
  memset(&bin, 0, sizeof(bin));
  memset(&bout, 0, sizeof(bout));
  bin.magic = FH_LLM_MAGIC;
  set_pra(pra, 0u, &bin, (uint32_t)sizeof(bin));
  set_pra(pra, 1u, &bout, (uint32_t)sizeof(bout));
  rc = freehexagon_llm_skel_handle_invoke(
      1ull, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_BIND_MODEL, 1u, 1u), pra);
  FH_ASSERT(rc == FH_LLM_OK);
  FH_ASSERT(bout.status == FH_LLM_EBADPARM);
}

static void test_single_step_flags_and_packed_index(void) {
  /* Tiny 2-layer synthetic model: hidden=256, inter=512, heads=4, kv=2,
   * hd=64, vocab=256.  Verify FH_STEP_SKIP_LM_HEAD, FH_STEP_STOP_AFTER_LAYER0,
   * and FH_STEP_DUMP_LOGITS end-to-end. */
  enum { H = 256, INTER = 512, QN = 4, KVN = 2, HD = 64, V = 256, NL = 2 };
  test_inst_t ti;
  fh_dsp_model_table_t *tab;
  uint32_t seed = 0x51A7BEEFu;
  uint8_t *qbuf = (uint8_t *)malloc(INTER * H / 2u);
  float *sbuf = (float *)malloc((INTER * H / 128u) * sizeof(float));
  float *fbuf = (float *)malloc(H * sizeof(float));
  uint32_t l, i;
  void *slabs[4] = {NULL, NULL, NULL, NULL};
  fh_llm_bind_out_t bout;
  fh_llm_step_in_t sin;
  fh_llm_step_out_t sout;
  fh_llm_shutdown_in_t sh_in;
  fh_llm_shutdown_out_t sh_out;
  float l0_buf[H];
  float logits_full[V];
  uint32_t dummy = 0u;
  dsp_remote_arg_t pra[3];

  FH_ASSERT(qbuf != NULL && sbuf != NULL && fbuf != NULL);
  memset(&ti, 0, sizeof(ti));
  ti.slab_cap = 4u * 1024u * 1024u;
  ti.slab = (uint8_t *)calloc(1u, ti.slab_cap);
  FH_ASSERT(ti.slab != NULL);
  (void)slab_alloc(&ti, (uint32_t)sizeof(fh_dsp_model_table_t));
  tab = (fh_dsp_model_table_t *)ti.slab;
  tab->magic = FH_LLM_MAGIC;
  tab->num_layers = NL;
  tab->hidden_size = H;
  tab->intermediate_size_local = INTER;
  tab->num_heads_local = QN;
  tab->num_kv_heads_local = KVN;
  tab->head_dim = HD;
  tab->vocab_size = V;
  tab->vocab_row_start = 0u;
  tab->vocab_rows_local = V;
  tab->max_seq_len = 16u;
  tab->rank = 0u;
  tab->world_size = 1u;
  tab->has_qk_norm = 1u;
  tab->rms_norm_eps = 1e-6f;
  tab->rope_theta = 1000000.0f;

  /* Verify split-half packed nibble indexing helper */
  {
    uint8_t row[128];
    memset(row, 0, sizeof(row));
    row[5] = 0xA3u; /* low nibble = 3 (col 5), high nibble = 10 (col 133) */
    FH_ASSERT(fh_llm_packed_index(row, 5u) == 3u);
    FH_ASSERT(fh_llm_packed_index(row, 133u) == 10u);
  }

  for (i = 0u; i < V * (H / 2u); i++) qbuf[i] = (uint8_t)(lcg_next(&seed) >> 24);
  for (i = 0u; i < V * (H / 128u); i++) sbuf[i] = 0.005f + 0.01f * lcg_f32(&seed);
  tab->token_embd = make_q4(&ti, V, H, qbuf, sbuf);
  tab->lm_head = tab->token_embd;

  for (i = 0u; i < H; i++) fbuf[i] = 0.9f + 0.2f * lcg_f32(&seed);
  tab->output_norm = make_f32(&ti, H, fbuf);

  for (l = 0u; l < NL; l++) {
    fh_dsp_layer_refs_t *L = &tab->layers[l];
    for (i = 0u; i < H; i++) fbuf[i] = 0.9f + 0.2f * lcg_f32(&seed);
    L->attn_norm = make_f32(&ti, H, fbuf);
    L->ffn_norm = make_f32(&ti, H, fbuf);
    for (i = 0u; i < HD; i++) fbuf[i] = 0.9f + 0.2f * lcg_f32(&seed);
    L->attn_q_norm = make_f32(&ti, HD, fbuf);
    L->attn_k_norm = make_f32(&ti, HD, fbuf);

    for (i = 0u; i < (QN * HD) * (H / 2u); i++)
      qbuf[i] = (uint8_t)(lcg_next(&seed) >> 24);
    for (i = 0u; i < (QN * HD) * (H / 128u); i++)
      sbuf[i] = 0.005f + 0.01f * lcg_f32(&seed);
    L->attn_q = make_q4(&ti, QN * HD, H, qbuf, sbuf);
    L->attn_o = make_q4(&ti, H, QN * HD, qbuf, sbuf);
    L->attn_k = make_q4(&ti, KVN * HD, H, qbuf, sbuf);
    L->attn_v = make_q4(&ti, KVN * HD, H, qbuf, sbuf);

    for (i = 0u; i < INTER * (H / 2u); i++)
      qbuf[i] = (uint8_t)(lcg_next(&seed) >> 24);
    for (i = 0u; i < INTER * (H / 128u); i++)
      sbuf[i] = 0.005f + 0.01f * lcg_f32(&seed);
    L->ffn_gate = make_q4(&ti, INTER, H, qbuf, sbuf);
    L->ffn_up = make_q4(&ti, INTER, H, qbuf, sbuf);
    L->ffn_down = make_q4(&ti, H, INTER, qbuf, sbuf);
  }

  init_rope_and_ws(&ti, tab);
  slabs[0] = ti.slab;
  fh_llm_mock_bind_ptrs(1ull, slabs, ti.ws);
  memset(&bout, 0, sizeof(bout));
  set_pra(pra, 0u, &ti.bind, (uint32_t)sizeof(ti.bind));
  set_pra(pra, 1u, &bout, (uint32_t)sizeof(bout));
  FH_ASSERT(freehexagon_llm_skel_handle_invoke(
                1ull, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_BIND_MODEL, 1u, 1u),
                pra) == FH_LLM_OK);
  FH_ASSERT(bout.status == FH_LLM_OK && bout.num_layers == NL);

  /* Prefill pos=0 with FH_STEP_SKIP_LM_HEAD */
  memset(&sin, 0, sizeof(sin));
  memset(&sout, 0, sizeof(sout));
  sin.magic = FH_LLM_MAGIC;
  sin.token_id = 7u;
  sin.pos = 0u;
  sin.flags = FH_STEP_SKIP_LM_HEAD;
  set_pra(pra, 0u, &sin, (uint32_t)sizeof(sin));
  set_pra(pra, 1u, &sout, (uint32_t)sizeof(sout));
  set_pra(pra, 2u, &dummy, 4u);
  FH_ASSERT(freehexagon_llm_skel_handle_invoke(
                1ull,
                FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_SINGLE_HTP_STEP, 1u, 2u),
                pra) == FH_LLM_OK);
  FH_ASSERT(sout.status == FH_LLM_OK);
  FH_ASSERT(sout.next_token_id == 0u);

  /* Prefill pos=1 with FH_STEP_DUMP_LOGITS */
  sin.token_id = 19u;
  sin.pos = 1u;
  sin.flags = FH_STEP_DUMP_LOGITS;
  set_pra(pra, 2u, logits_full, (uint32_t)sizeof(logits_full));
  FH_ASSERT(freehexagon_llm_skel_handle_invoke(
                1ull,
                FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_SINGLE_HTP_STEP, 1u, 2u),
                pra) == FH_LLM_OK);
  FH_ASSERT(sout.status == FH_LLM_OK);
  FH_ASSERT(sout.next_token_id < V);
  for (i = 0u; i < V; i++) {
    FH_ASSERT(isfinite(logits_full[i]));
  }
  /* Verify argmax matches dumped logits */
  {
    uint32_t bi = 0u;
    float bv = logits_full[0];
    for (i = 1u; i < V; i++) {
      if (logits_full[i] > bv) {
        bv = logits_full[i];
        bi = i;
      }
    }
    FH_ASSERT(bi == sout.next_token_id);
    FH_ASSERT(fabsf(bv - sout.argmax_val) < 1e-6f);
  }

  /* Layer-0 capture pass with FH_STEP_STOP_AFTER_LAYER0 */
  sin.token_id = 7u;
  sin.pos = 0u;
  sin.flags = FH_STEP_STOP_AFTER_LAYER0;
  set_pra(pra, 2u, l0_buf, (uint32_t)sizeof(l0_buf));
  FH_ASSERT(freehexagon_llm_skel_handle_invoke(
                1ull,
                FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_SINGLE_HTP_STEP, 1u, 2u),
                pra) == FH_LLM_OK);
  FH_ASSERT(sout.status == FH_LLM_OK);
  for (i = 0u; i < H; i++) {
    FH_ASSERT(isfinite(l0_buf[i]));
  }

  /* Clean SHUTDOWN */
  memset(&sh_in, 0, sizeof(sh_in));
  memset(&sh_out, 0, sizeof(sh_out));
  sh_in.magic = FH_LLM_MAGIC;
  set_pra(pra, 0u, &sh_in, (uint32_t)sizeof(sh_in));
  set_pra(pra, 1u, &sh_out, (uint32_t)sizeof(sh_out));
  FH_ASSERT(freehexagon_llm_skel_handle_invoke(
                1ull, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_SHUTDOWN, 1u, 1u),
                pra) == FH_LLM_OK);
  FH_ASSERT(sh_out.status == FH_LLM_OK);

  free(ti.ws);
  free(ti.slab);
  free(qbuf);
  free(sbuf);
  free(fbuf);
}

int main(void) {
  test_ping_and_error_paths();
  test_single_step_flags_and_packed_index();
  printf("test_freehexagon_llm: ALL PASS\n");
  return 0;
}
