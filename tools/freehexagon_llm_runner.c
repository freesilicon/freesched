/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * freehexagon_llm_runner.c - Phase 4A host runner for clean-room end-to-end
 * 4-bit Qwen3-0.6B LLM streaming on Qualcomm Dragonwing IQ-9075 (dual
 * Hexagon v73 HTP) with zero Qualcomm ML SDK.
 *
 * Backends (all running the exact same W4A8 group-128 Qwen3 math):
 *   cpu             multi-threaded C11 (+ ARMv8.2-A NEON vdotq_s32 when
 *                   __ARM_FEATURE_DOTPROD, portable fallback otherwise)
 *   mock-single-htp in-process host-compiled skeleton, virtual DSP 1
 *   mock-dual-htp   two tensor-parallel virtual DSPs (handles 1 and 2)
 *                   invoked concurrently from two host pthreads
 *   single-htp      live QCS9075 via libcdsprpc + rpcmem/remote_mem_map
 *   dual-htp        live cdsp + cdsp1 tensor-parallel over two sessions
 */

#define _POSIX_C_SOURCE 200809L

#include "freehexagon_fh4.h"
#include "freehexagon_llm_abi.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
#include <dlfcn.h>
#include <sys/ioctl.h>
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define FH_HAVE_NEON_DOT 1
#else
#define FH_HAVE_NEON_DOT 0
#endif

/* ------------------------------------------------------------------------- */
/* Small utilities                                                           */
/* ------------------------------------------------------------------------- */

static void *fh_alloc128(size_t n) {
  void *p = NULL;
  if (n == 0u) n = 128u;
  if (posix_memalign(&p, 128u, n) != 0) return NULL;
  memset(p, 0, n);
  return p;
}

static uint32_t fh_align128_u32(uint32_t n) { return (n + 127u) & ~127u; }
static uint64_t fh_align_u64(uint64_t n, uint64_t a) {
  return (n + a - 1u) & ~(a - 1u);
}

static double fh_now_ms(void) {
  struct timespec ts;
  (void)clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

static uint32_t fh_rand32(uint32_t *st) {
  uint32_t x = *st;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *st = x;
  return x;
}

static float fh_rand01(uint32_t *st) {
  return (float)(fh_rand32(st) >> 8) * (1.0f / 16777216.0f);
}

static int fh_parse_u32(const char *s, uint32_t *out) {
  char *end = NULL;
  unsigned long v;
  if (s == NULL || *s == '\0') return -1;
  errno = 0;
  v = strtoul(s, &end, 10);
  if (errno != 0 || end == NULL || *end != '\0' || v > 0xFFFFFFFFul) return -1;
  *out = (uint32_t)v;
  return 0;
}

static uint8_t *fh_read_file(const char *path, size_t *out_len) {
  FILE *f = fopen(path, "rb");
  long sz;
  uint8_t *buf;
  if (f == NULL) return NULL;
  if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
  sz = ftell(f);
  if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
  buf = (uint8_t *)malloc((size_t)sz);
  if (buf == NULL) { fclose(f); return NULL; }
  if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
    free(buf);
    fclose(f);
    return NULL;
  }
  fclose(f);
  *out_len = (size_t)sz;
  return buf;
}

static void fh_json_escape_bytes(FILE *f, const uint8_t *s, size_t n) {
  size_t i;
  for (i = 0u; i < n; i++) {
    uint8_t c = s[i];
    switch (c) {
      case '"': fputs("\\\"", f); break;
      case '\\': fputs("\\\\", f); break;
      case '\n': fputs("\\n", f); break;
      case '\r': fputs("\\r", f); break;
      case '\t': fputs("\\t", f); break;
      default:
        if (c < 0x20u) {
          fprintf(f, "\\u%04x", (unsigned)c);
        } else {
          fputc((int)c, f);
        }
        break;
    }
  }
}

static void fh_json_escape(FILE *f, const char *s) {
  fh_json_escape_bytes(f, (const uint8_t *)s, strlen(s));
}

/* Balanced contiguous slice (same partition as the skeleton). */
static void fh_host_slice(uint32_t n, uint32_t nthreads, uint32_t tid,
                          uint32_t *start, uint32_t *end) {
  uint32_t base;
  uint32_t rem;
  uint32_t s;
  if (nthreads == 0u) nthreads = 1u;
  base = n / nthreads;
  rem = n % nthreads;
  if (tid < rem) {
    s = tid * (base + 1u);
    *start = s;
    *end = s + base + 1u;
  } else {
    s = rem * (base + 1u) + (tid - rem) * base;
    *start = s;
    *end = s + base;
  }
}

/* ------------------------------------------------------------------------- */
/* FH4 model image                                                           */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint8_t *data; /* owned file image (NULL when borrowed) */
  const uint8_t *img;
  size_t img_len;
  fh4_header_t hdr;
  const fh4_tensor_desc_t *descs;
} fh4_model_t;

static int fh4_load_mem(fh4_model_t *m, const uint8_t *img, size_t len) {
  memset(m, 0, sizeof(*m));
  if (len < sizeof(fh4_header_t)) return -1;
  memcpy(&m->hdr, img, sizeof(m->hdr));
  if (m->hdr.magic != FH4_MAGIC || m->hdr.version != FH4_VERSION) return -1;
  if (m->hdr.group_size != FH4_GROUP_SIZE) return -1;
  if ((size_t)m->hdr.tensor_dir_off +
          (size_t)m->hdr.num_tensors * sizeof(fh4_tensor_desc_t) >
      len) {
    return -1;
  }
  m->img = img;
  m->img_len = len;
  m->descs = (const fh4_tensor_desc_t *)(img + m->hdr.tensor_dir_off);
  return 0;
}

static int fh4_load_file(fh4_model_t *m, const char *path) {
  size_t len = 0u;
  uint8_t *buf = fh_read_file(path, &len);
  if (buf == NULL) return -1;
  if (fh4_load_mem(m, buf, len) != 0) {
    free(buf);
    return -1;
  }
  m->data = buf;
  return 0;
}

static const fh4_tensor_desc_t *fh4_find(const fh4_model_t *m,
                                         const char *name) {
  uint32_t i;
  for (i = 0u; i < m->hdr.num_tensors; i++) {
    if (strncmp(m->descs[i].name, name, 64u) == 0) return &m->descs[i];
  }
  return NULL;
}

/* Host embedding lookup straight from the .fh4 image (dual-HTP path). */
static int fh4_embed(const fh4_model_t *m, uint32_t token, float *out) {
  const fh4_tensor_desc_t *d = fh4_find(m, "token_embd");
  const uint8_t *packed;
  const float *scales;
  const uint8_t *row;
  const float *srow;
  uint32_t c;
  if (d == NULL || d->dtype != FH4_DTYPE_Q4G128 || token >= d->rows) return -1;
  packed = m->img + (size_t)d->qdata_off;
  scales = (const float *)(m->img + (size_t)d->scales_off);
  row = packed + (size_t)token * (d->cols / 2u);
  srow = scales + (size_t)token * (d->cols / 128u);
  for (c = 0u; c < d->cols; c++) {
    uint32_t idx = fh_llm_packed_index(row, c);
    out[c] = (float)d->codebook[idx & 15u] * srow[c / 128u];
  }
  return 0;
}

/* ------------------------------------------------------------------------- */
/* Built slabs + workspace (shared by CPU, mock, and live backends)          */
/* ------------------------------------------------------------------------- */

#define FH_SLAB_CAP_BYTES (165u * 1024u * 1024u)

typedef struct {
  uint8_t *slabs[FH_LLM_MAX_SLABS];
  uint32_t slab_bytes[FH_LLM_MAX_SLABS]; /* page-aligned used size */
  uint32_t slab_cursor[FH_LLM_MAX_SLABS];
  uint32_t cur_slab;
  fh_dsp_model_table_t *tab;
  uint8_t *ws;
  uint32_t ws_bytes;
  fh_llm_bind_in_t bind;
  fh_scratch_layout_t sl;
} fh_built_t;

static void fh_built_free(fh_built_t *b) {
  uint32_t i;
  if (b == NULL) return;
  for (i = 0u; i < FH_LLM_MAX_SLABS; i++) free(b->slabs[i]);
  free(b->ws);
  memset(b, 0, sizeof(*b));
}

/* Reserve bytes in the current slab (rolling to the next at the 165 MiB
 * cap, never splitting one blob).  Returns the host pointer or NULL. */
static uint8_t *fh_slab_alloc(fh_built_t *b, uint32_t bytes,
                              uint32_t *slab_idx, uint32_t *off) {
  uint32_t cur;
  if (bytes > FH_SLAB_CAP_BYTES) return NULL;
  cur = fh_align128_u32(b->slab_cursor[b->cur_slab]);
  if (cur + bytes > FH_SLAB_CAP_BYTES) {
    if (b->cur_slab + 1u >= FH_LLM_MAX_SLABS) return NULL;
    b->cur_slab++;
    cur = 0u;
  }
  if (b->slabs[b->cur_slab] == NULL) {
    b->slabs[b->cur_slab] = (uint8_t *)calloc(1u, FH_SLAB_CAP_BYTES);
    if (b->slabs[b->cur_slab] == NULL) return NULL;
  }
  *slab_idx = b->cur_slab;
  *off = cur;
  b->slab_cursor[b->cur_slab] = cur + bytes;
  return b->slabs[b->cur_slab] + cur;
}

static int fh_ref_f32(fh_built_t *b, const fh4_model_t *m,
                      const fh4_tensor_desc_t *d, fh_dsp_tensor_ref_t *r) {
  uint8_t *dst;
  if (d == NULL || d->dtype != FH4_DTYPE_F32) return -1;
  memset(r, 0, sizeof(*r));
  dst = fh_slab_alloc(b, (uint32_t)d->qdata_bytes, &r->slab_idx, &r->qdata_off);
  if (dst == NULL) return -1;
  memcpy(dst, m->img + (size_t)d->qdata_off, (size_t)d->qdata_bytes);
  r->scales_off = 0u;
  r->rows = d->rows;
  r->cols = 1u;
  r->dtype = FH4_DTYPE_F32;
  memcpy(r->codebook, d->codebook, 16u);
  return 0;
}

/* Full or row-sharded Q4 copy (contiguous packed/scale row ranges). */
static int fh_ref_q4_rows(fh_built_t *b, const fh4_model_t *m,
                          const fh4_tensor_desc_t *d, uint32_t row_start,
                          uint32_t rows_local, fh_dsp_tensor_ref_t *r) {
  uint32_t prow = d->cols / 2u;
  uint32_t srow_b = (d->cols / 128u) * 4u;
  uint8_t *qd;
  uint8_t *sd;
  uint32_t q_slab;
  uint32_t q_off;
  if (d == NULL || d->dtype != FH4_DTYPE_Q4G128) return -1;
  if (row_start + rows_local > d->rows) return -1;
  memset(r, 0, sizeof(*r));
  qd = fh_slab_alloc(b, rows_local * prow, &q_slab, &q_off);
  if (qd == NULL) return -1;
  memcpy(qd, m->img + (size_t)d->qdata_off + (size_t)row_start * prow,
         (size_t)rows_local * prow);
  sd = fh_slab_alloc(b, rows_local * srow_b, &r->slab_idx, &r->scales_off);
  if (sd == NULL) return -1;
  if (r->slab_idx != q_slab) {
    /* Keep qdata/scales slab bookkeeping in the single slab_idx field by
     * requiring both blobs in one slab; roll back is unnecessary because
     * slab_alloc only rolls when the pair genuinely does not fit. */
    return -1;
  }
  memcpy(sd, m->img + (size_t)d->scales_off + (size_t)row_start * srow_b,
         (size_t)rows_local * srow_b);
  r->qdata_off = q_off;
  r->rows = rows_local;
  r->cols = d->cols;
  r->dtype = FH4_DTYPE_Q4G128;
  memcpy(r->codebook, d->codebook, 16u);
  return 0;
}

/* Column-sharded Q4 copy with split-half repacking and 256-col zero pad. */
static int fh_ref_q4_cols(fh_built_t *b, const fh4_model_t *m,
                          const fh4_tensor_desc_t *d, uint32_t col_start,
                          uint32_t cols_local, fh_dsp_tensor_ref_t *r) {
  uint32_t cols_pad = fh_align128_u32(cols_local);
  uint32_t prow_src = d->cols / 2u;
  uint32_t prow_dst;
  uint32_t sgroups_src = d->cols / 128u;
  uint32_t sgroups_dst;
  uint8_t *qd;
  float *sd;
  uint32_t q_slab;
  uint32_t q_off;
  uint32_t row;
  if (d == NULL || d->dtype != FH4_DTYPE_Q4G128) return -1;
  if (col_start + cols_local > d->cols) return -1;
  if ((cols_pad & 255u) != 0u) cols_pad += 128u;
  prow_dst = cols_pad / 2u;
  sgroups_dst = cols_pad / 128u;
  memset(r, 0, sizeof(*r));
  qd = fh_slab_alloc(b, d->rows * prow_dst, &q_slab, &q_off);
  if (qd == NULL) return -1;
  sd = (float *)fh_slab_alloc(b, d->rows * sgroups_dst * 4u, &r->slab_idx,
                              &r->scales_off);
  if (sd == NULL || r->slab_idx != q_slab) return -1;
  for (row = 0u; row < d->rows; row++) {
    const uint8_t *srow_p = m->img + (size_t)d->qdata_off +
                            (size_t)row * prow_src;
    const float *sscale = (const float *)(m->img + (size_t)d->scales_off) +
                          (size_t)row * sgroups_src;
    uint8_t *drow_p = qd + (size_t)row * prow_dst;
    float *dscale = sd + (size_t)row * sgroups_dst;
    uint32_t c;
    for (c = 0u; c < cols_local; c++) {
      uint32_t gcol = col_start + c;
      uint32_t idx = fh_llm_packed_index(srow_p, gcol);
      uint32_t blk = c / 256u;
      uint32_t within = c % 256u;
      uint32_t byte_i = blk * 128u + (within < 128u ? within : within - 128u);
      if (within < 128u) {
        drow_p[byte_i] =
            (uint8_t)((drow_p[byte_i] & 0xF0u) | (idx & 0x0Fu));
      } else {
        drow_p[byte_i] =
            (uint8_t)((drow_p[byte_i] & 0x0Fu) | ((idx & 0x0Fu) << 4));
      }
      dscale[c / 128u] = sscale[gcol / 128u];
    }
    /* Slab memory is calloc-zeroed: pad indices/scales stay 0. */
  }
  r->qdata_off = q_off;
  r->rows = d->rows;
  r->cols = cols_pad;
  r->dtype = FH4_DTYPE_Q4G128;
  memcpy(r->codebook, d->codebook, 16u);
  return 0;
}

/* Force the next two blob allocations into one slab (single slab_idx). */
static void fh_slab_ensure_pair(fh_built_t *b, uint32_t qbytes,
                                uint32_t sbytes) {
  uint32_t cur = fh_align128_u32(b->slab_cursor[b->cur_slab]);
  uint32_t mid = fh_align128_u32(cur + qbytes);
  if (mid + sbytes > FH_SLAB_CAP_BYTES) {
    b->slab_cursor[b->cur_slab] = FH_SLAB_CAP_BYTES;
  }
}

static int fh_build_stage1(fh_built_t *b, const fh4_model_t *m, uint32_t rank,
                           uint32_t world, uint32_t max_seq) {
  const fh4_header_t *h = &m->hdr;
  fh_dsp_model_table_t *tab;
  uint32_t heads_l = h->num_heads / world;
  uint32_t kv_l = h->num_kv_heads / world;
  uint32_t inter_l = h->intermediate_size / world;
  uint32_t vocab_l = h->vocab_size / world;
  uint32_t layer;
  memset(b, 0, sizeof(*b));
  if (world != 1u && world != 2u) return -1;
  if (h->num_layers == 0u || h->num_layers > FH_LLM_MAX_LAYERS) return -1;
  if (world == 2u && ((h->num_heads & 1u) != 0u ||
                      (h->num_kv_heads & 1u) != 0u ||
                      (h->intermediate_size & 1u) != 0u ||
                      (h->vocab_size & 1u) != 0u)) {
    return -1;
  }
  b->slabs[0] = (uint8_t *)calloc(1u, FH_SLAB_CAP_BYTES);
  if (b->slabs[0] == NULL) return -1;
  b->tab = (fh_dsp_model_table_t *)b->slabs[0];
  b->slab_cursor[0] = fh_align128_u32((uint32_t)sizeof(fh_dsp_model_table_t));
  tab = b->tab;
  tab->magic = FH_LLM_MAGIC;
  tab->num_layers = h->num_layers;
  tab->hidden_size = h->hidden_size;
  tab->intermediate_size_local = inter_l;
  tab->num_heads_local = heads_l;
  tab->num_kv_heads_local = kv_l;
  tab->head_dim = h->head_dim;
  tab->vocab_size = h->vocab_size;
  tab->vocab_row_start = rank * vocab_l;
  tab->vocab_rows_local = vocab_l;
  tab->max_seq_len = max_seq;
  tab->rank = rank;
  tab->world_size = world;
  tab->has_qk_norm = 1u;
  tab->rms_norm_eps = h->rms_norm_eps;
  tab->rope_theta = h->rope_theta;
  {
    const fh4_tensor_desc_t *emb = fh4_find(m, "token_embd");
    if (emb == NULL) goto fail;
    fh_slab_ensure_pair(b, vocab_l * (emb->cols / 2u),
                        vocab_l * (emb->cols / 128u) * 4u);
    if (fh_ref_q4_rows(b, m, emb, rank * vocab_l, vocab_l, &tab->lm_head) !=
        0) {
      goto fail;
    }
    if (world == 1u) {
      tab->token_embd = tab->lm_head;
    } else {
      memset(&tab->token_embd, 0, sizeof(tab->token_embd));
    }
    if (fh_ref_f32(b, m, fh4_find(m, "output_norm"), &tab->output_norm) !=
        0) {
      goto fail;
    }
  }
  for (layer = 0u; layer < h->num_layers; layer++) {
    fh_dsp_layer_refs_t *L = &tab->layers[layer];
    char name[64];
    const fh4_tensor_desc_t *dq;
    const fh4_tensor_desc_t *dk;
    const fh4_tensor_desc_t *dv;
    const fh4_tensor_desc_t *dgate;
    const fh4_tensor_desc_t *dup;
    const fh4_tensor_desc_t *d_o;
    const fh4_tensor_desc_t *d_down;
    snprintf(name, sizeof(name), "blk.%u.attn_norm", layer);
    if (fh_ref_f32(b, m, fh4_find(m, name), &L->attn_norm) != 0) goto fail;
    snprintf(name, sizeof(name), "blk.%u.attn_q", layer);
    dq = fh4_find(m, name);
    snprintf(name, sizeof(name), "blk.%u.attn_k", layer);
    dk = fh4_find(m, name);
    snprintf(name, sizeof(name), "blk.%u.attn_v", layer);
    dv = fh4_find(m, name);
    if (dq == NULL || dk == NULL || dv == NULL) goto fail;
    fh_slab_ensure_pair(b, (dq->rows / world) * (dq->cols / 2u),
                        (dq->rows / world) * (dq->cols / 128u) * 4u);
    if (fh_ref_q4_rows(b, m, dq, rank * (dq->rows / world), dq->rows / world,
                       &L->attn_q) != 0) goto fail;
    fh_slab_ensure_pair(b, (dk->rows / world) * (dk->cols / 2u),
                        (dk->rows / world) * (dk->cols / 128u) * 4u);
    if (fh_ref_q4_rows(b, m, dk, rank * (dk->rows / world), dk->rows / world,
                       &L->attn_k) != 0) goto fail;
    fh_slab_ensure_pair(b, (dv->rows / world) * (dv->cols / 2u),
                        (dv->rows / world) * (dv->cols / 128u) * 4u);
    if (fh_ref_q4_rows(b, m, dv, rank * (dv->rows / world), dv->rows / world,
                       &L->attn_v) != 0) goto fail;
    snprintf(name, sizeof(name), "blk.%u.attn_q_norm", layer);
    if (fh_ref_f32(b, m, fh4_find(m, name), &L->attn_q_norm) != 0) goto fail;
    snprintf(name, sizeof(name), "blk.%u.attn_k_norm", layer);
    if (fh_ref_f32(b, m, fh4_find(m, name), &L->attn_k_norm) != 0) goto fail;
    snprintf(name, sizeof(name), "blk.%u.attn_o", layer);
    d_o = fh4_find(m, name);
    snprintf(name, sizeof(name), "blk.%u.ffn_norm", layer);
    if (fh_ref_f32(b, m, fh4_find(m, name), &L->ffn_norm) != 0) goto fail;
    snprintf(name, sizeof(name), "blk.%u.ffn_gate", layer);
    dgate = fh4_find(m, name);
    snprintf(name, sizeof(name), "blk.%u.ffn_up", layer);
    dup = fh4_find(m, name);
    snprintf(name, sizeof(name), "blk.%u.ffn_down", layer);
    d_down = fh4_find(m, name);
    if (d_o == NULL || dgate == NULL || dup == NULL || d_down == NULL) {
      goto fail;
    }
    if (world == 1u) {
      fh_slab_ensure_pair(b, d_o->rows * (d_o->cols / 2u),
                          d_o->rows * (d_o->cols / 128u) * 4u);
      if (fh_ref_q4_rows(b, m, d_o, 0u, d_o->rows, &L->attn_o) != 0) goto fail;
    } else {
      uint32_t cp = fh_align128_u32(d_o->cols / 2u);
      if ((cp & 255u) != 0u) cp += 128u;
      fh_slab_ensure_pair(b, d_o->rows * (cp / 2u),
                          d_o->rows * (cp / 128u) * 4u);
      if (fh_ref_q4_cols(b, m, d_o, rank * (d_o->cols / 2u), d_o->cols / 2u,
                         &L->attn_o) != 0) goto fail;
    }
    fh_slab_ensure_pair(b, (dgate->rows / world) * (dgate->cols / 2u),
                        (dgate->rows / world) * (dgate->cols / 128u) * 4u);
    if (fh_ref_q4_rows(b, m, dgate, rank * (dgate->rows / world),
                       dgate->rows / world, &L->ffn_gate) != 0) goto fail;
    fh_slab_ensure_pair(b, (dup->rows / world) * (dup->cols / 2u),
                        (dup->rows / world) * (dup->cols / 128u) * 4u);
    if (fh_ref_q4_rows(b, m, dup, rank * (dup->rows / world),
                       dup->rows / world, &L->ffn_up) != 0) goto fail;
    if (world == 1u) {
      fh_slab_ensure_pair(b, d_down->rows * (d_down->cols / 2u),
                          d_down->rows * (d_down->cols / 128u) * 4u);
      if (fh_ref_q4_rows(b, m, d_down, 0u, d_down->rows, &L->ffn_down) !=
          0) {
        goto fail;
      }
    } else {
      uint32_t cp = fh_align128_u32(d_down->cols / 2u);
      if ((cp & 255u) != 0u) cp += 128u;
      fh_slab_ensure_pair(b, d_down->rows * (cp / 2u),
                          d_down->rows * (cp / 128u) * 4u);
      if (fh_ref_q4_cols(b, m, d_down, rank * (d_down->cols / 2u),
                         d_down->cols / 2u, &L->ffn_down) != 0) goto fail;
    }
  }
  return 0;
fail:
  fh_built_free(b);
  return -1;
}

static int fh_build(fh_built_t *b, const fh4_model_t *m, uint32_t rank,
                    uint32_t world, uint32_t max_seq) {
  const fh4_header_t *h = &m->hdr;
  uint32_t heads_l;
  uint32_t kv_l;
  uint32_t half;
  uint64_t rope_b;
  uint64_t kv_b;
  uint32_t scratch_b;
  uint64_t cur = 0u;
  float *cos_t;
  float *sin_t;
  float *inv_freq;
  uint32_t i;
  uint32_t pos;
  uint32_t j;
  if (fh_build_stage1(b, m, rank, world, max_seq) != 0) return -1;
  heads_l = h->num_heads / world;
  kv_l = h->num_kv_heads / world;
  for (i = 0u; i < FH_LLM_MAX_SLABS; i++) {
    b->slab_bytes[i] = (b->slabs[i] != NULL)
                           ? (uint32_t)fh_align_u64(b->slab_cursor[i], 4096u)
                           : 0u;
  }
  b->sl = fh_scratch_offsets(h->hidden_size, h->intermediate_size / world,
                             heads_l, kv_l, h->head_dim, max_seq,
                             b->tab->layers[0].attn_o.cols,
                             b->tab->layers[0].ffn_down.cols);
  half = h->head_dim / 2u;
  rope_b = (uint64_t)max_seq * half * 4u;
  kv_b = (uint64_t)h->num_layers * max_seq * kv_l * h->head_dim * 4u;
  scratch_b = fh_align128_u32(b->sl.total_bytes);
  if (scratch_b < 2u * 1024u * 1024u) scratch_b = 2u * 1024u * 1024u;
  memset(&b->bind, 0, sizeof(b->bind));
  b->bind.magic = FH_LLM_MAGIC;
  b->bind.rope_cos_off = (uint32_t)cur; cur += fh_align_u64(rope_b, 128u);
  b->bind.rope_sin_off = (uint32_t)cur; cur += fh_align_u64(rope_b, 128u);
  b->bind.k_cache_off = (uint32_t)cur; cur += fh_align_u64(kv_b, 128u);
  b->bind.v_cache_off = (uint32_t)cur; cur += fh_align_u64(kv_b, 128u);
  b->bind.scratch_off = (uint32_t)cur; cur += scratch_b;
  b->bind.scratch_bytes = scratch_b;
  b->ws_bytes = (uint32_t)fh_align_u64(cur, 4096u);
  b->bind.workspace_bytes = b->ws_bytes;
  for (i = 0u; i < FH_LLM_MAX_SLABS; i++) {
    b->bind.slab_bytes[i] = b->slab_bytes[i];
  }
  b->ws = (uint8_t *)fh_alloc128(b->ws_bytes);
  if (b->ws == NULL) {
    fh_built_free(b);
    return -1;
  }
  cos_t = (float *)(b->ws + b->bind.rope_cos_off);
  sin_t = (float *)(b->ws + b->bind.rope_sin_off);
  inv_freq = (float *)malloc((half != 0u ? half : 1u) * sizeof(float));
  if (inv_freq == NULL) {
    fh_built_free(b);
    return -1;
  }
  for (j = 0u; j < half; j++) {
    inv_freq[j] =
        1.0f / powf(h->rope_theta, (2.0f * (float)j) / (float)h->head_dim);
  }
  for (pos = 0u; pos < max_seq; pos++) {
    for (j = 0u; j < half; j++) {
      float ang = (float)pos * inv_freq[j];
      cos_t[(size_t)pos * half + j] = cosf(ang);
      sin_t[(size_t)pos * half + j] = sinf(ang);
    }
  }
  free(inv_freq);
  return 0;
}

/* Tensor accessors over a built slab set (CPU engine). */
static const uint8_t *fh_b_qdata(const fh_built_t *b,
                                 const fh_dsp_tensor_ref_t *t) {
  return b->slabs[t->slab_idx] + t->qdata_off;
}
static const float *fh_b_scales(const fh_built_t *b,
                                const fh_dsp_tensor_ref_t *t) {
  return (const float *)(b->slabs[t->slab_idx] + t->scales_off);
}
static const float *fh_b_f32(const fh_built_t *b,
                             const fh_dsp_tensor_ref_t *t) {
  return (const float *)fh_b_qdata(b, t);
}
static float *fh_b_scratch(const fh_built_t *b, uint32_t off) {
  return (float *)(b->ws + b->bind.scratch_off + off);
}

/* ------------------------------------------------------------------------- */
/* CPU thread pool (mutex/condvar generation barrier; Darwin-safe)           */
/* ------------------------------------------------------------------------- */

typedef void (*fh_cpu_fn)(void *ctx, uint32_t start, uint32_t end,
                          uint32_t tid);

typedef struct fh_cpu_pool {
  pthread_t *th;
  struct fh_cpu_worker_arg *wargs;
  uint32_t n;
  pthread_mutex_t mu;
  pthread_cond_t cv_work;
  pthread_cond_t cv_done;
  fh_cpu_fn fn;
  void *ctx;
  uint32_t n_items;
  uint32_t generation;
  uint32_t done_count;
  int shutdown;
} fh_cpu_pool_t;

typedef struct fh_cpu_worker_arg {
  fh_cpu_pool_t *pool;
  uint32_t tid;
} fh_cpu_worker_arg_t;

static void *fh_cpu_worker(void *arg) {
  fh_cpu_worker_arg_t *wa = (fh_cpu_worker_arg_t *)arg;
  fh_cpu_pool_t *p = wa->pool;
  uint32_t seen = 0u;
  for (;;) {
    fh_cpu_fn fn;
    void *ctx;
    uint32_t n_items;
    uint32_t s;
    uint32_t e;
    pthread_mutex_lock(&p->mu);
    while (!p->shutdown && p->generation == seen) {
      pthread_cond_wait(&p->cv_work, &p->mu);
    }
    if (p->shutdown) {
      pthread_mutex_unlock(&p->mu);
      return NULL;
    }
    seen = p->generation;
    fn = p->fn;
    ctx = p->ctx;
    n_items = p->n_items;
    pthread_mutex_unlock(&p->mu);
    fh_host_slice(n_items, p->n, wa->tid, &s, &e);
    fn(ctx, s, e, wa->tid);
    pthread_mutex_lock(&p->mu);
    p->done_count++;
    pthread_cond_signal(&p->cv_done);
    pthread_mutex_unlock(&p->mu);
  }
}

static int fh_cpu_pool_init(fh_cpu_pool_t *p, uint32_t nthreads) {
  uint32_t i;
  memset(p, 0, sizeof(*p));
  if (nthreads == 0u) nthreads = 1u;
  if (nthreads > 64u) nthreads = 64u;
  p->n = nthreads;
  pthread_mutex_init(&p->mu, NULL);
  pthread_cond_init(&p->cv_work, NULL);
  pthread_cond_init(&p->cv_done, NULL);
  if (nthreads == 1u) return 0;
  p->th = (pthread_t *)calloc(nthreads - 1u, sizeof(pthread_t));
  p->wargs = (fh_cpu_worker_arg_t *)calloc(nthreads - 1u,
                                           sizeof(fh_cpu_worker_arg_t));
  if (p->th == NULL || p->wargs == NULL) return -1;
  for (i = 0u; i < nthreads - 1u; i++) {
    p->wargs[i].pool = p;
    p->wargs[i].tid = i + 1u;
    if (pthread_create(&p->th[i], NULL, fh_cpu_worker, &p->wargs[i]) != 0) {
      return -1;
    }
  }
  return 0;
}

static void fh_cpu_pool_run(fh_cpu_pool_t *p, fh_cpu_fn fn, void *ctx,
                            uint32_t n_items) {
  uint32_t s;
  uint32_t e;
  if (p->n == 1u) {
    fn(ctx, 0u, n_items, 0u);
    return;
  }
  pthread_mutex_lock(&p->mu);
  p->fn = fn;
  p->ctx = ctx;
  p->n_items = n_items;
  p->done_count = 0u;
  p->generation++;
  pthread_cond_broadcast(&p->cv_work);
  pthread_mutex_unlock(&p->mu);
  fh_host_slice(n_items, p->n, 0u, &s, &e);
  fn(ctx, s, e, 0u);
  pthread_mutex_lock(&p->mu);
  while (p->done_count < p->n - 1u) pthread_cond_wait(&p->cv_done, &p->mu);
  pthread_mutex_unlock(&p->mu);
}

static void fh_cpu_pool_destroy(fh_cpu_pool_t *p) {
  uint32_t i;
  if (p->th != NULL) {
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (i = 0u; i + 1u < p->n; i++) pthread_join(p->th[i], NULL);
    free(p->th);
    free(p->wargs);
    p->th = NULL;
    p->wargs = NULL;
  }
  pthread_mutex_destroy(&p->mu);
  pthread_cond_destroy(&p->cv_work);
  pthread_cond_destroy(&p->cv_done);
}

/* ------------------------------------------------------------------------- */
/* CPU Qwen3 engine (exact mirror of the skeleton math)                      */
/* ------------------------------------------------------------------------- */

static void fh_cpu_quantize(const float *x, uint32_t cols, int8_t *x_q,
                            float *x_scale) {
  uint32_t ngroups = cols / 128u;
  uint32_t g;
  uint32_t j;
  for (g = 0u; g < ngroups; g++) {
    const float *xg = x + g * 128u;
    int8_t *qg = x_q + g * 128u;
    float amax = 0.0f;
    float inv = 0.0f;
    for (j = 0u; j < 128u; j++) {
      float a = fabsf(xg[j]);
      if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
      x_scale[g] = 0.0f;
      for (j = 0u; j < 128u; j++) qg[j] = 0;
    } else {
      float xs = amax / 127.0f;
      if (xs < 1e-12f) xs = 1e-12f;
      x_scale[g] = xs;
      for (j = 0u; j < 128u; j++) {
        float v = xg[j] / xs;
        float a = (v >= 0.0f) ? v : -v;
        int32_t fl;
        float frac;
        int32_t mag;
        int32_t q;
        if (a >= 127.0f) {
          q = (v < 0.0f) ? -127 : 127;
        } else {
          fl = (int32_t)a;
          frac = a - (float)fl;
          mag = (frac > 0.5f || (frac == 0.5f && (fl & 1) != 0)) ? (fl + 1)
                                                                 : fl;
          q = (v < 0.0f) ? -mag : mag;
        }
        qg[j] = (int8_t)q;
      }
    }
    (void)inv;
  }
}

/* Exact int32 dot of one 128 group: NEON vdotq_s32 or portable C11. */
static int32_t fh_cpu_dot128(const int8_t *w, const int8_t *a) {
#if FH_HAVE_NEON_DOT
  int32x4_t acc = vdupq_n_s32(0);
  int j;
  for (j = 0; j < 128; j += 16) {
    int8x16_t vw = vld1q_s8(w + j);
    int8x16_t va = vld1q_s8(a + j);
    acc = vdotq_s32(acc, vw, va);
  }
  return (int32_t)vaddvq_s32(acc);
#else
  int32_t s = 0;
  int j;
  for (j = 0; j < 128; j++) s += (int32_t)w[j] * (int32_t)a[j];
  return s;
#endif
}

typedef struct {
  const fh_built_t *b;
  const fh_dsp_tensor_ref_t *t;
  const int8_t *x_q;
  const float *x_scale;
  float *out;
} fh_cpu_gemv_ctx_t;

static void fh_cpu_gemv_slice(void *vctx, uint32_t start, uint32_t end,
                              uint32_t tid) {
  fh_cpu_gemv_ctx_t *c = (fh_cpu_gemv_ctx_t *)vctx;
  const fh_dsp_tensor_ref_t *t = c->t;
  const uint8_t *packed = fh_b_qdata(c->b, t);
  const float *scales = fh_b_scales(c->b, t);
  uint32_t prow = t->cols / 2u;
  uint32_t srow = t->cols / 128u;
  uint32_t nblocks = t->cols / 256u;
  uint32_t r;
  (void)tid;
  for (r = start; r < end; r++) {
    const uint8_t *prow_p = packed + (size_t)r * prow;
    const float *srow_p = scales + (size_t)r * srow;
    float acc = 0.0f;
    uint32_t blk;
    for (blk = 0u; blk < nblocks; blk++) {
      const uint8_t *pb = prow_p + blk * 128u;
      int8_t w_lo[128];
      int8_t w_hi[128];
      int32_t s_lo;
      int32_t s_hi;
      uint32_t j;
      for (j = 0u; j < 128u; j++) {
        w_lo[j] = t->codebook[pb[j] & 0x0Fu];
        w_hi[j] = t->codebook[(pb[j] >> 4) & 0x0Fu];
      }
      s_lo = fh_cpu_dot128(w_lo, c->x_q + blk * 256u);
      s_hi = fh_cpu_dot128(w_hi, c->x_q + blk * 256u + 128u);
      acc += (float)s_lo * (srow_p[2u * blk] * c->x_scale[2u * blk]);
      acc += (float)s_hi * (srow_p[2u * blk + 1u] * c->x_scale[2u * blk + 1u]);
    }
    c->out[r] = acc;
  }
}

typedef struct {
  fh_built_t *b;
  fh_cpu_pool_t *pool;
} fh_cpu_eng_t;

static int fh_cpu_gemv(fh_cpu_eng_t *e, const fh_dsp_tensor_ref_t *t,
                       const float *x, float *out) {
  fh_cpu_gemv_ctx_t c;
  int8_t *x_q = (int8_t *)fh_b_scratch(e->b, e->b->sl.x_q_off);
  float *x_scale = fh_b_scratch(e->b, e->b->sl.x_scale_off);
  if (t->dtype != 1u || t->rows == 0u || (t->cols % 256u) != 0u) return -1;
  fh_cpu_quantize(x, t->cols, x_q, x_scale);
  c.b = e->b;
  c.t = t;
  c.x_q = x_q;
  c.x_scale = x_scale;
  c.out = out;
  fh_cpu_pool_run(e->pool, fh_cpu_gemv_slice, &c, t->rows);
  return 0;
}

static void fh_cpu_rmsnorm(const float *x, const float *w, float *y,
                           uint32_t n, float eps) {
  float ss = 0.0f;
  float inv;
  uint32_t i;
  for (i = 0u; i < n; i++) ss += x[i] * x[i];
  ss = ss / (float)n + eps;
  inv = 1.0f / sqrtf(ss);
  for (i = 0u; i < n; i++) y[i] = x[i] * inv * w[i];
}

static void fh_cpu_rope(float *vec, uint32_t heads, uint32_t head_dim,
                        const float *cos_row, const float *sin_row) {
  uint32_t half = head_dim / 2u;
  uint32_t h;
  uint32_t j;
  for (h = 0u; h < heads; h++) {
    float *v = vec + h * head_dim;
    for (j = 0u; j < half; j++) {
      float x0 = v[j];
      float x1 = v[j + half];
      float c = cos_row[j];
      float s = sin_row[j];
      v[j] = x0 * c - x1 * s;
      v[j + half] = x1 * c + x0 * s;
    }
  }
}

typedef struct {
  fh_built_t *b;
  uint32_t layer;
  uint32_t pos;
  uint32_t group;
  float scale;
} fh_cpu_attn_ctx_t;

static void fh_cpu_attn_slice(void *vctx, uint32_t start, uint32_t end,
                              uint32_t tid) {
  fh_cpu_attn_ctx_t *c = (fh_cpu_attn_ctx_t *)vctx;
  fh_built_t *b = c->b;
  const fh_dsp_model_table_t *tab = b->tab;
  float *q = fh_b_scratch(b, b->sl.q_off);
  float *attn = fh_b_scratch(b, b->sl.attn_out_off);
  float *scores_base = fh_b_scratch(b, b->sl.scores_off);
  const float *kcache = (const float *)(b->ws + b->bind.k_cache_off);
  const float *vcache = (const float *)(b->ws + b->bind.v_cache_off);
  uint32_t hd = tab->head_dim;
  uint32_t kvn = tab->num_kv_heads_local;
  uint32_t max_seq = tab->max_seq_len;
  uint32_t h;
  (void)tid;
  for (h = start; h < end; h++) {
    uint32_t kv_h = h / c->group;
    const float *qh = q + h * hd;
    float *scores = scores_base + (size_t)h * max_seq;
    float *oh = attn + h * hd;
    float max_s;
    float sum = 0.0f;
    uint32_t t;
    uint32_t d;
    for (t = 0u; t <= c->pos; t++) {
      const float *kt = kcache + (((size_t)c->layer * max_seq + t) * kvn +
                                   kv_h) * hd;
      float dot = 0.0f;
      for (d = 0u; d < hd; d++) dot += qh[d] * kt[d];
      scores[t] = dot * c->scale;
    }
    max_s = scores[0];
    for (t = 1u; t <= c->pos; t++) {
      if (scores[t] > max_s) max_s = scores[t];
    }
    for (t = 0u; t <= c->pos; t++) {
      scores[t] = expf(scores[t] - max_s);
      sum += scores[t];
    }
    for (t = 0u; t <= c->pos; t++) scores[t] = scores[t] / sum;
    for (d = 0u; d < hd; d++) oh[d] = 0.0f;
    for (t = 0u; t <= c->pos; t++) {
      const float *vt = vcache + (((size_t)c->layer * max_seq + t) * kvn +
                                   kv_h) * hd;
      float p = scores[t];
      for (d = 0u; d < hd; d++) oh[d] += p * vt[d];
    }
  }
}

typedef struct {
  fh_built_t *b;
} fh_cpu_swiglu_ctx_t;

static void fh_cpu_swiglu_slice(void *vctx, uint32_t start, uint32_t end,
                                uint32_t tid) {
  fh_cpu_swiglu_ctx_t *c = (fh_cpu_swiglu_ctx_t *)vctx;
  float *gate = fh_b_scratch(c->b, c->b->sl.gate_off);
  float *up = fh_b_scratch(c->b, c->b->sl.up_off);
  uint32_t i;
  (void)tid;
  for (i = start; i < end; i++) {
    float g = gate[i];
    gate[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

static int fh_cpu_attn_block(fh_cpu_eng_t *e, uint32_t layer, uint32_t pos) {
  fh_built_t *b = e->b;
  const fh_dsp_model_table_t *tab = b->tab;
  const fh_dsp_layer_refs_t *L = &tab->layers[layer];
  float *hidden = fh_b_scratch(b, b->sl.hidden_off);
  float *normed = fh_b_scratch(b, b->sl.normed_off);
  float *q = fh_b_scratch(b, b->sl.q_off);
  float *k = fh_b_scratch(b, b->sl.k_off);
  float *v = fh_b_scratch(b, b->sl.v_off);
  float *attn = fh_b_scratch(b, b->sl.attn_out_off);
  float *o_buf = fh_b_scratch(b, b->sl.o_buf_off);
  const float *cos_row = (const float *)(b->ws + b->bind.rope_cos_off) +
                         (size_t)pos * (tab->head_dim / 2u);
  const float *sin_row = (const float *)(b->ws + b->bind.rope_sin_off) +
                         (size_t)pos * (tab->head_dim / 2u);
  uint32_t hd = tab->head_dim;
  uint32_t q_elems = tab->num_heads_local * hd;
  uint32_t kv_elems = tab->num_kv_heads_local * hd;
  uint32_t h;
  fh_cpu_attn_ctx_t ac;
  fh_cpu_rmsnorm(hidden, fh_b_f32(b, &L->attn_norm), normed, tab->hidden_size,
                 tab->rms_norm_eps);
  if (fh_cpu_gemv(e, &L->attn_q, normed, q) != 0) return -1;
  if (fh_cpu_gemv(e, &L->attn_k, normed, k) != 0) return -1;
  if (fh_cpu_gemv(e, &L->attn_v, normed, v) != 0) return -1;
  if (tab->has_qk_norm != 0u) {
    for (h = 0u; h < tab->num_heads_local; h++) {
      fh_cpu_rmsnorm(q + h * hd, fh_b_f32(b, &L->attn_q_norm), q + h * hd, hd,
                     tab->rms_norm_eps);
    }
    for (h = 0u; h < tab->num_kv_heads_local; h++) {
      fh_cpu_rmsnorm(k + h * hd, fh_b_f32(b, &L->attn_k_norm), k + h * hd, hd,
                     tab->rms_norm_eps);
    }
  }
  fh_cpu_rope(q, tab->num_heads_local, hd, cos_row, sin_row);
  fh_cpu_rope(k, tab->num_kv_heads_local, hd, cos_row, sin_row);
  memcpy((float *)(b->ws + b->bind.k_cache_off) +
             ((size_t)layer * tab->max_seq_len + pos) * kv_elems,
         k, (size_t)kv_elems * 4u);
  memcpy((float *)(b->ws + b->bind.v_cache_off) +
             ((size_t)layer * tab->max_seq_len + pos) * kv_elems,
         v, (size_t)kv_elems * 4u);
  ac.b = b;
  ac.layer = layer;
  ac.pos = pos;
  ac.group = tab->num_heads_local / tab->num_kv_heads_local;
  if (ac.group == 0u) ac.group = 1u;
  ac.scale = 1.0f / sqrtf((float)hd);
  fh_cpu_pool_run(e->pool, fh_cpu_attn_slice, &ac, tab->num_heads_local);
  if (L->attn_o.cols > q_elems) {
    memset(attn + q_elems, 0, (size_t)(L->attn_o.cols - q_elems) * 4u);
  }
  return fh_cpu_gemv(e, &L->attn_o, attn, o_buf);
}

static int fh_cpu_ffn_block(fh_cpu_eng_t *e, uint32_t layer) {
  fh_built_t *b = e->b;
  const fh_dsp_model_table_t *tab = b->tab;
  const fh_dsp_layer_refs_t *L = &tab->layers[layer];
  float *hidden = fh_b_scratch(b, b->sl.hidden_off);
  float *normed = fh_b_scratch(b, b->sl.normed_off);
  float *gate = fh_b_scratch(b, b->sl.gate_off);
  float *up = fh_b_scratch(b, b->sl.up_off);
  float *o_buf = fh_b_scratch(b, b->sl.o_buf_off);
  fh_cpu_swiglu_ctx_t sc;
  fh_cpu_rmsnorm(hidden, fh_b_f32(b, &L->ffn_norm), normed, tab->hidden_size,
                 tab->rms_norm_eps);
  if (fh_cpu_gemv(e, &L->ffn_gate, normed, gate) != 0) return -1;
  if (fh_cpu_gemv(e, &L->ffn_up, normed, up) != 0) return -1;
  sc.b = b;
  fh_cpu_pool_run(e->pool, fh_cpu_swiglu_slice, &sc,
                  tab->intermediate_size_local);
  if (L->ffn_down.cols > tab->intermediate_size_local) {
    memset(gate + tab->intermediate_size_local, 0,
           (size_t)(L->ffn_down.cols - tab->intermediate_size_local) * 4u);
  }
  return fh_cpu_gemv(e, &L->ffn_down, gate, o_buf);
}

static void fh_cpu_residual(fh_built_t *b) {
  float *hidden = fh_b_scratch(b, b->sl.hidden_off);
  float *o_buf = fh_b_scratch(b, b->sl.o_buf_off);
  uint32_t i;
  for (i = 0u; i < b->tab->hidden_size; i++) hidden[i] += o_buf[i];
}

/* Full single token forward.  logits must hold vocab_rows_local floats.
 * layer0_out (hidden floats) is filled when non-NULL. */
static int fh_cpu_forward(fh_cpu_eng_t *e, uint32_t token, uint32_t pos,
                          float *layer0_out, float *logits,
                          uint32_t *next_out, float *best_out) {
  fh_built_t *b = e->b;
  const fh_dsp_model_table_t *tab = b->tab;
  const fh_dsp_tensor_ref_t *emb = &tab->token_embd;
  float *hidden = fh_b_scratch(b, b->sl.hidden_off);
  float *normed = fh_b_scratch(b, b->sl.normed_off);
  const uint8_t *packed = fh_b_qdata(b, emb);
  const float *scales = fh_b_scales(b, emb);
  const uint8_t *row;
  const float *srow;
  uint32_t c;
  uint32_t layer;
  uint32_t best_i = 0u;
  float best_v = 0.0f;
  uint32_t i;
  if (pos >= tab->max_seq_len || token >= emb->rows) return -1;
  row = packed + (size_t)token * (emb->cols / 2u);
  srow = scales + (size_t)token * (emb->cols / 128u);
  for (c = 0u; c < emb->cols; c++) {
    uint32_t idx = fh_llm_packed_index(row, c);
    hidden[c] = (float)emb->codebook[idx & 15u] * srow[c / 128u];
  }
  for (layer = 0u; layer < tab->num_layers; layer++) {
    if (fh_cpu_attn_block(e, layer, pos) != 0) return -1;
    fh_cpu_residual(b);
    if (fh_cpu_ffn_block(e, layer) != 0) return -1;
    fh_cpu_residual(b);
    if (layer == 0u && layer0_out != NULL) {
      memcpy(layer0_out, hidden, (size_t)tab->hidden_size * 4u);
    }
  }
  fh_cpu_rmsnorm(hidden, fh_b_f32(b, &tab->output_norm), normed,
                 tab->hidden_size, tab->rms_norm_eps);
  if (fh_cpu_gemv(e, &tab->lm_head, normed, logits) != 0) return -1;
  for (i = 0u; i < tab->lm_head.rows; i++) {
    if (i == 0u || logits[i] > best_v) {
      best_v = logits[i];
      best_i = i;
    }
  }
  *next_out = best_i + tab->vocab_row_start;
  *best_out = best_v;
  return 0;
}

/* ------------------------------------------------------------------------- */
/* Tokenizer (FH4T v1)                                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint8_t *data; /* owned */
  fh4_tok_header_t hdr;
  const uint32_t *offsets;
  const uint8_t *pool;
} fh_tok_t;

static int fh_tok_load_mem(fh_tok_t *t, uint8_t *owned, size_t len) {
  size_t need;
  memset(t, 0, sizeof(*t));
  if (len < sizeof(fh4_tok_header_t)) return -1;
  memcpy(&t->hdr, owned, sizeof(t->hdr));
  if (t->hdr.magic != FH4_TOK_MAGIC || t->hdr.version != 1u) return -1;
  need = sizeof(fh4_tok_header_t) +
         (size_t)(t->hdr.vocab_size + 1u) * sizeof(uint32_t);
  if (need > len) return -1;
  t->data = owned;
  t->offsets = (const uint32_t *)(owned + sizeof(fh4_tok_header_t));
  t->pool = owned + need;
  if (need + t->offsets[t->hdr.vocab_size] > len) return -1;
  return 0;
}

static int fh_tok_load_file(fh_tok_t *t, const char *path) {
  size_t len = 0u;
  uint8_t *buf = fh_read_file(path, &len);
  if (buf == NULL) return -1;
  if (fh_tok_load_mem(t, buf, len) != 0) {
    free(buf);
    return -1;
  }
  return 0;
}

static const uint8_t *fh_tok_bytes(const fh_tok_t *t, uint32_t id,
                                   uint32_t *len) {
  if (id >= t->hdr.vocab_size) {
    *len = 0u;
    return t->pool;
  }
  *len = t->offsets[id + 1u] - t->offsets[id];
  return t->pool + t->offsets[id];
}

static uint8_t *fh_tok_decode(const fh_tok_t *t, const uint32_t *ids,
                              uint32_t n, size_t *out_len) {
  size_t total = 0u;
  size_t cur = 0u;
  uint32_t i;
  uint8_t *buf;
  for (i = 0u; i < n; i++) {
    uint32_t l = 0u;
    (void)fh_tok_bytes(t, ids[i], &l);
    total += l;
  }
  buf = (uint8_t *)malloc(total != 0u ? total : 1u);
  if (buf == NULL) return NULL;
  for (i = 0u; i < n; i++) {
    uint32_t l = 0u;
    const uint8_t *p = fh_tok_bytes(t, ids[i], &l);
    memcpy(buf + cur, p, l);
    cur += l;
  }
  *out_len = total;
  return buf;
}

/* ------------------------------------------------------------------------- */
/* Options, prompts, results                                                 */
/* ------------------------------------------------------------------------- */

typedef enum {
  FH_BE_CPU = 0,
  FH_BE_MOCK_SINGLE,
  FH_BE_MOCK_DUAL,
  FH_BE_SINGLE,
  FH_BE_DUAL
} fh_backend_t;

typedef struct {
  fh_backend_t backend;
  const char *model_path;
  const char *tok_path;
  const char *golden_path;
  const char *lib_dir;
  const char *prompt_ids_str;
  uint32_t max_tokens;
  uint32_t max_seq;
  uint32_t threads;
  uint32_t dsp_threads;
  int turbo;
  int stream;
  int json;
  int self_test;
} fh_options_t;

typedef struct {
  char name[64];
  uint32_t *prompt_ids;
  uint32_t n_prompt;
  uint32_t *gen_ids;
  uint32_t n_gen;
  uint32_t gen_cap;
  float *layer0; /* captured when requested */
  float *logits; /* full-vocab when captured */
  double prefill_ms;
  double decode_ms;
  double pure_dsp_ms; /* summed pure DSP time over decode steps */
  uint32_t pure_dsp_steps;
  int rc;
  char err[256];
} fh_prompt_result_t;

static void fh_result_free(fh_prompt_result_t *r) {
  free(r->gen_ids);
  free(r->layer0);
  free(r->logits);
  r->gen_ids = NULL;
  r->layer0 = NULL;
  r->logits = NULL;
}

static int fh_result_push_gen(fh_prompt_result_t *r, uint32_t id) {
  if (r->n_gen >= r->gen_cap) {
    uint32_t nc = (r->gen_cap != 0u) ? r->gen_cap * 2u : 32u;
    uint32_t *np = (uint32_t *)realloc(r->gen_ids, nc * sizeof(uint32_t));
    if (np == NULL) return -1;
    r->gen_ids = np;
    r->gen_cap = nc;
  }
  r->gen_ids[r->n_gen++] = id;
  return 0;
}

/* Metrics helpers. */
static void fh_metrics(const float *a, const float *b, uint32_t n,
                       double *cos_out, double *max_abs_out,
                       uint32_t *nan_inf_out) {
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  double ma = 0.0;
  uint32_t bad = 0u;
  uint32_t i;
  for (i = 0u; i < n; i++) {
    double x = (double)a[i];
    double y = (double)b[i];
    double d;
    if (isnan(a[i]) || isinf(a[i])) bad++;
    dot += x * y;
    na += x * x;
    nb += y * y;
    d = fabs(x - y);
    if (d > ma) ma = d;
  }
  *cos_out = (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
  *max_abs_out = ma;
  *nan_inf_out = bad;
}

static uint32_t fh_count_nan_inf(const float *a, uint32_t n) {
  uint32_t bad = 0u;
  uint32_t i;
  if (a == NULL) return 0u;
  for (i = 0u; i < n; i++) {
    if (isnan(a[i]) || isinf(a[i])) bad++;
  }
  return bad;
}

/* ------------------------------------------------------------------------- */
/* DSP sessions: host mock or live libcdsprpc                                */
/* ------------------------------------------------------------------------- */

typedef union {
  struct {
    void *pv;
    size_t nLen; /* 64-bit on LP64, verified against libcdsprpc */
  } buf;
  struct {
    int fd;
    int offset;
  } dma;
  uint64_t h64;
} fh_cdsprpc_arg_t;

_Static_assert(sizeof(fh_cdsprpc_arg_t) == 2u * sizeof(void *),
               "fh_cdsprpc_arg_t must be 2 pointer-sized words");

typedef struct {
  int is_live;
  uint64_t mock_handle; /* 1 or 2 */
  uint64_t rpc_handle;
  int domain_id; /* 3 = cdsp, 4 = cdsp1 */
  const char *dom_tag; /* "cdsp" or "cdsp1" */
  int is_open;
  void *rpc_ptr[FH_LLM_MAX_SLABS];
  int rpc_fd[FH_LLM_MAX_SLABS];
  uint64_t vaddr[FH_LLM_MAX_SLABS];
  void *ws_rpc_ptr;
  int ws_fd;
  uint64_t ws_vaddr;
  char err[384];
} fh_sess_t;

static void fh_make_pra(dsp_remote_arg_t *pra, uint32_t idx, void *buf,
                        uint32_t len) {
  pra[idx].buf = buf;
  pra[idx].len = len;
  pra[idx].reserved_pad = 0u;
}

#if defined(__linux__)
typedef int (*fh_session_control_fn)(uint32_t control, void *data,
                                     uint32_t datalen);
typedef int (*fh_handle64_open_fn)(const char *name, uint64_t *handle);
typedef int (*fh_handle64_invoke_fn)(uint64_t handle, uint32_t sc,
                                     fh_cdsprpc_arg_t *pra);
typedef int (*fh_handle64_close_fn)(uint64_t handle);
typedef int (*fh_rpcmem_init_fn)(void);
typedef void *(*fh_rpcmem_alloc_fn)(int heapid, uint32_t flags, int size);
typedef void (*fh_rpcmem_free_fn)(void *po);
typedef int (*fh_rpcmem_to_fd_fn)(void *po);
typedef int (*fh_remote_mem_map_fn)(int domain, int fd, int flags,
                                    uint64_t vaddrin, size_t size,
                                    uint64_t *vaddrout);
typedef int (*fh_remote_mem_unmap_fn)(int domain, uint64_t vaddrin,
                                      size_t size);

typedef struct {
  void *dl;
  fh_session_control_fn session_control;
  fh_handle64_open_fn handle64_open;
  fh_handle64_invoke_fn handle64_invoke;
  fh_handle64_close_fn handle64_close;
  fh_rpcmem_init_fn rpcmem_init;
  fh_rpcmem_alloc_fn rpcmem_alloc;
  fh_rpcmem_free_fn rpcmem_free;
  fh_rpcmem_to_fd_fn rpcmem_to_fd;
  fh_remote_mem_map_fn mem_map;
  fh_remote_mem_unmap_fn mem_unmap;
} fh_lib_t;

static fh_lib_t g_lib;
static int g_lib_loaded;

struct fh_dma_buf_sync {
  uint64_t flags;
};
#define FH_DMA_BUF_IOCTL_SYNC _IOW('b', 0, struct fh_dma_buf_sync)
#define FH_DMA_BUF_SYNC_WRITE 2ull
#define FH_DMA_BUF_SYNC_START 0ull
#define FH_DMA_BUF_SYNC_END 4ull

static void fh_dma_sync(int fd, uint64_t flags) {
  struct fh_dma_buf_sync s;
  if (fd < 0) return;
  s.flags = flags;
  if (ioctl(fd, FH_DMA_BUF_IOCTL_SYNC, &s) != 0) {
    fprintf(stderr, "[fh-llm] DMA_BUF_IOCTL_SYNC fd=%d flags=%llu: %s\n", fd,
            (unsigned long long)flags, strerror(errno));
  }
}

static void fh_prepend_env_path(const char *var, const char *dir) {
  static const char *const k_default = "/usr/lib/rfsa/adsp;/dsp;/usr/lib/dsp";
  const char *old = getenv(var);
  const char *tail = (old != NULL && *old != '\0') ? old : k_default;
  size_t need = strlen(dir) + 1u + strlen(tail) + 1u;
  char *val = (char *)malloc(need);
  if (val == NULL) return;
  (void)snprintf(val, need, "%s;%s", dir, tail);
  (void)setenv(var, val, 1);
  free(val);
}

static int fh_lib_load(char *err, size_t err_len) {
  static const char *const candidates[] = {"libcdsprpc.so", "libcdsprpc.so.1",
                                           "/usr/lib/libcdsprpc.so.1"};
  size_t i;
  if (g_lib_loaded) return 0;
  memset(&g_lib, 0, sizeof(g_lib));
  for (i = 0u; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
    (void)dlerror();
    g_lib.dl = dlopen(candidates[i], RTLD_NOW | RTLD_LOCAL);
    if (g_lib.dl != NULL) break;
  }
  if (g_lib.dl == NULL) {
    const char *e = dlerror();
    (void)snprintf(err, err_len, "dlopen(libcdsprpc.so) failed: %s",
                   e != NULL ? e : "unknown error");
    return -1;
  }
#define FH_DLSYM(req, field, sym)                                             \
  do {                                                                        \
    (void)dlerror();                                                          \
    *(void **)(&g_lib.field) = dlsym(g_lib.dl, sym);                          \
    if ((req) && g_lib.field == NULL) {                                       \
      (void)snprintf(err, err_len, "dlsym(%s) failed", sym);                  \
      return -1;                                                              \
    }                                                                         \
  } while (0)
  FH_DLSYM(0, session_control, "remote_session_control");
  FH_DLSYM(1, handle64_open, "remote_handle64_open");
  FH_DLSYM(1, handle64_invoke, "remote_handle64_invoke");
  FH_DLSYM(1, handle64_close, "remote_handle64_close");
  FH_DLSYM(0, rpcmem_init, "rpcmem_init");
  FH_DLSYM(1, rpcmem_alloc, "rpcmem_alloc");
  FH_DLSYM(1, rpcmem_free, "rpcmem_free");
  FH_DLSYM(1, rpcmem_to_fd, "rpcmem_to_fd");
  FH_DLSYM(1, mem_map, "remote_mem_map");
  FH_DLSYM(0, mem_unmap, "remote_mem_unmap");
#undef FH_DLSYM
  if (g_lib.rpcmem_init != NULL) (void)g_lib.rpcmem_init();
  g_lib_loaded = 1;
  return 0;
}
#endif /* __linux__ */

static int fh_sess_invoke(fh_sess_t *s, uint32_t sc, dsp_remote_arg_t *pra,
                          uint32_t n) {
  if (!s->is_live) {
    (void)n;
    return freehexagon_llm_skel_handle_invoke(s->mock_handle, sc, pra);
  }
#if defined(__linux__)
  {
    fh_cdsprpc_arg_t rargs[8];
    uint32_t i;
    if (n > 8u) return -1;
    memset(rargs, 0, sizeof(rargs));
    for (i = 0u; i < n; i++) {
      rargs[i].buf.pv = pra[i].buf;
      rargs[i].buf.nLen = (size_t)pra[i].len;
    }
    return g_lib.handle64_invoke(s->rpc_handle, sc, rargs);
  }
#else
  (void)sc;
  (void)pra;
  (void)n;
  return -1;
#endif
}

static int fh_sess_open(fh_sess_t *s, int is_live, uint32_t rank,
                        const fh_options_t *opt) {
  uint32_t i;
  memset(s, 0, sizeof(*s));
  s->is_live = is_live;
  s->mock_handle = rank + 1u;
  s->domain_id = (rank == 0u) ? 3 : 4;
  s->dom_tag = (rank == 0u) ? "cdsp" : "cdsp1";
  for (i = 0u; i < FH_LLM_MAX_SLABS; i++) s->rpc_fd[i] = -1;
  s->ws_fd = -1;
  if (!is_live) {
    s->is_open = 1;
    return 0;
  }
#if defined(__linux__)
  {
    char uri[256];
    int rc;
    struct {
      int32_t domain;
      int32_t enable;
    } ctl;
    /* Set DSP library search paths BEFORE dlopen(libcdsprpc.so). */
    fh_prepend_env_path("ADSP_LIBRARY_PATH", opt->lib_dir);
    fh_prepend_env_path("DSP_LIBRARY_PATH", opt->lib_dir);
    if (fh_lib_load(s->err, sizeof(s->err)) != 0) return -1;
    if (g_lib.session_control != NULL) {
      ctl.domain = s->domain_id;
      ctl.enable = 1;
      /* DSPRPC_CONTROL_UNSIGNED_MODULE == 2; best effort. */
      rc = g_lib.session_control(2u, &ctl, (uint32_t)sizeof(ctl));
      if (rc != 0) {
        fprintf(stderr,
                "[fh-llm] session_control(UNSIGNED_MODULE, dom=%d) rc=%d\n",
                s->domain_id, rc);
      }
    }
    /* Primary QCS9075 URI: handle_invoke + _modver=1.0 binds cleanly on both
     * cdsp and cdsp1; fall back to 2-arg invoke if needed. */
    (void)snprintf(uri, sizeof(uri),
                   "%s:///libfreehexagon_llm_skel.so?"
                   "freehexagon_llm_skel_handle_invoke&_modver=1.0&_dom=%s",
                   "file", s->dom_tag);
    rc = g_lib.handle64_open(uri, &s->rpc_handle);
    if (rc != 0) {
      fprintf(stderr,
              "[fh-llm] handle64_open(%s, handle_invoke) rc=%d; trying invoke\n",
              s->dom_tag, rc);
      (void)snprintf(uri, sizeof(uri),
                     "%s:///libfreehexagon_llm_skel.so?"
                     "freehexagon_llm_skel_invoke&_dom=%s",
                     "file", s->dom_tag);
      rc = g_lib.handle64_open(uri, &s->rpc_handle);
    }
    if (rc != 0) {
      (void)snprintf(s->err, sizeof(s->err),
                     "remote_handle64_open(%s) failed rc=%d (0x%x)", s->dom_tag,
                     rc, (unsigned)rc);
      return -1;
    }
    fprintf(stderr, "[fh-llm] opened %s (domain=%d)\n", s->dom_tag,
            s->domain_id);
    s->is_open = 1;
    return 0;
  }
#else
  (void)opt;
  (void)snprintf(s->err, sizeof(s->err),
                 "live backends require Linux with libcdsprpc.so");
  return -1;
#endif
}

/* Map built slabs/workspace into the DSP (live) or bind mock pointers.
 * Fills b->bind vaddr fields for the subsequent BIND_MODEL invoke. */
static int fh_sess_map_built(fh_sess_t *s, fh_built_t *b) {
  uint32_t i;
  if (!s->is_live) {
    void *slabs[FH_LLM_MAX_SLABS];
    for (i = 0u; i < FH_LLM_MAX_SLABS; i++) slabs[i] = b->slabs[i];
    fh_llm_mock_bind_ptrs(s->mock_handle, slabs, b->ws);
    return 0;
  }
#if defined(__linux__)
  for (i = 0u; i < FH_LLM_MAX_SLABS; i++) {
    uint64_t va = 0u;
    int rc;
    if (b->slab_bytes[i] == 0u) continue;
    s->rpc_ptr[i] = g_lib.rpcmem_alloc(25, 1u, (int)b->slab_bytes[i]);
    if (s->rpc_ptr[i] == NULL) {
      s->rpc_ptr[i] = g_lib.rpcmem_alloc(25, 0u, (int)b->slab_bytes[i]);
    }
    if (s->rpc_ptr[i] == NULL) {
      (void)snprintf(s->err, sizeof(s->err), "rpcmem_alloc slab %u (%u B) failed",
                     i, (unsigned)b->slab_bytes[i]);
      return -1;
    }
    s->rpc_fd[i] = g_lib.rpcmem_to_fd(s->rpc_ptr[i]);
    fh_dma_sync(s->rpc_fd[i], FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_WRITE);
    memcpy(s->rpc_ptr[i], b->slabs[i], b->slab_bytes[i]);
    fh_dma_sync(s->rpc_fd[i], FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_WRITE);
    rc = g_lib.mem_map(s->domain_id, s->rpc_fd[i], 0, 0ull,
                       (size_t)b->slab_bytes[i], &va);
    if (rc != 0 || va == 0u) {
      (void)snprintf(s->err, sizeof(s->err),
                     "remote_mem_map slab %u (%u B, fd=%d) failed rc=%d", i,
                     (unsigned)b->slab_bytes[i], s->rpc_fd[i], rc);
      return -1;
    }
    fprintf(stderr, "[fh-llm] %s mapped slab %u (%u B, fd=%d) -> dsp_va=0x%llx\n",
            s->dom_tag, i, (unsigned)b->slab_bytes[i], s->rpc_fd[i],
            (unsigned long long)va);
    s->vaddr[i] = va;
    b->bind.slab_vaddr[i] = (uint32_t)va;
  }
  {
    uint64_t va = 0u;
    int rc;
    s->ws_rpc_ptr = g_lib.rpcmem_alloc(25, 1u, (int)b->ws_bytes);
    if (s->ws_rpc_ptr == NULL) {
      s->ws_rpc_ptr = g_lib.rpcmem_alloc(25, 0u, (int)b->ws_bytes);
    }
    if (s->ws_rpc_ptr == NULL) {
      (void)snprintf(s->err, sizeof(s->err), "rpcmem_alloc workspace (%u B) failed",
                     (unsigned)b->ws_bytes);
      return -1;
    }
    s->ws_fd = g_lib.rpcmem_to_fd(s->ws_rpc_ptr);
    fh_dma_sync(s->ws_fd, FH_DMA_BUF_SYNC_START | FH_DMA_BUF_SYNC_WRITE);
    memcpy(s->ws_rpc_ptr, b->ws, b->ws_bytes);
    fh_dma_sync(s->ws_fd, FH_DMA_BUF_SYNC_END | FH_DMA_BUF_SYNC_WRITE);
    rc = g_lib.mem_map(s->domain_id, s->ws_fd, 0, 0ull, (size_t)b->ws_bytes,
                       &va);
    if (rc != 0 || va == 0u) {
      (void)snprintf(s->err, sizeof(s->err),
                     "remote_mem_map workspace (%u B, fd=%d) failed rc=%d",
                     (unsigned)b->ws_bytes, s->ws_fd, rc);
      return -1;
    }
    fprintf(stderr, "[fh-llm] %s mapped workspace (%u B, fd=%d) -> dsp_va=0x%llx\n",
            s->dom_tag, (unsigned)b->ws_bytes, s->ws_fd, (unsigned long long)va);
    s->ws_vaddr = va;
    b->bind.workspace_vaddr = (uint32_t)va;
  }
  return 0;
#else
  (void)b;
  return -1;
#endif
}

static void fh_sess_close(fh_sess_t *s, fh_built_t *b) {
  uint32_t i;
  (void)b;
  if (!s->is_open) return;
#if defined(__linux__)
  if (s->is_live) {
    if (g_lib.mem_unmap != NULL) {
      for (i = 0u; i < FH_LLM_MAX_SLABS; i++) {
        if (s->vaddr[i] != 0u) {
          (void)g_lib.mem_unmap(s->domain_id, s->vaddr[i],
                                (size_t)b->slab_bytes[i]);
        }
      }
      if (s->ws_vaddr != 0u) {
        (void)g_lib.mem_unmap(s->domain_id, s->ws_vaddr, (size_t)b->ws_bytes);
      }
    }
    for (i = 0u; i < FH_LLM_MAX_SLABS; i++) {
      if (s->rpc_ptr[i] != NULL) g_lib.rpcmem_free(s->rpc_ptr[i]);
    }
    if (s->ws_rpc_ptr != NULL) g_lib.rpcmem_free(s->ws_rpc_ptr);
    if (g_lib.handle64_close != NULL) {
      (void)g_lib.handle64_close(s->rpc_handle);
    }
  }
#else
  (void)i;
#endif
  s->is_open = 0;
}

/* ------------------------------------------------------------------------- */
/* DSP RPC helpers                                                           */
/* ------------------------------------------------------------------------- */

typedef struct {
  double eff_mhz;
  uint32_t vtcm_bytes;
  uint32_t threads_used;
  uint32_t used_hvx;
} fh_dsp_info_t;

static int fh_dsp_init_bind(fh_sess_t *s, fh_built_t *b,
                            const fh_options_t *opt, fh_dsp_info_t *info) {
  fh_llm_init_in_t *iin = (fh_llm_init_in_t *)fh_alloc128(sizeof(*iin));
  fh_llm_init_out_t *iout = (fh_llm_init_out_t *)fh_alloc128(sizeof(*iout));
  fh_llm_bind_in_t *bin = (fh_llm_bind_in_t *)fh_alloc128(sizeof(*bin));
  fh_llm_bind_out_t *bout = (fh_llm_bind_out_t *)fh_alloc128(sizeof(*bout));
  dsp_remote_arg_t pra[2];
  int rc = -1;
  if (iin == NULL || iout == NULL || bin == NULL || bout == NULL) goto done;
  if (fh_sess_map_built(s, b) != 0) goto done;
  memset(info, 0, sizeof(*info));
  iin->magic = FH_LLM_MAGIC;
  iin->num_threads = opt->dsp_threads;
  iin->flags = opt->turbo ? FH_INIT_F_TURBO : 0u;
  fh_make_pra(pra, 0u, iin, (uint32_t)sizeof(*iin));
  fh_make_pra(pra, 1u, iout, (uint32_t)sizeof(*iout));
  if (fh_sess_invoke(s, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_INIT_RUNTIME,
                                               1u, 1u),
                     pra, 2u) != 0 ||
      iout->magic != FH_LLM_MAGIC || iout->status != FH_LLM_OK) {
    (void)snprintf(s->err, sizeof(s->err), "INIT_RUNTIME failed status=%d",
                   (int)iout->status);
    goto done;
  }
  info->eff_mhz = (double)iout->eff_mhz_x1000 / 1000.0;
  info->vtcm_bytes = iout->vtcm_bytes;
  info->threads_used = iout->threads_used;
  info->used_hvx = iout->used_hvx;
  *bin = b->bind;
  fh_make_pra(pra, 0u, bin, (uint32_t)sizeof(*bin));
  fh_make_pra(pra, 1u, bout, (uint32_t)sizeof(*bout));
  if (fh_sess_invoke(s, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_BIND_MODEL, 1u,
                                               1u),
                     pra, 2u) != 0 ||
      bout->magic != FH_LLM_MAGIC || bout->status != FH_LLM_OK) {
    (void)snprintf(s->err, sizeof(s->err), "BIND_MODEL failed status=%d",
                   (int)bout->status);
    goto done;
  }
  rc = 0;
done:
  free(iin);
  free(iout);
  free(bin);
  free(bout);
  return rc;
}

static void fh_stream_token(const fh_options_t *opt, const fh_tok_t *tok,
                            uint32_t id) {
  uint32_t len = 0u;
  const uint8_t *p;
  if (!opt->stream || tok == NULL) return;
  p = fh_tok_bytes(tok, id, &len);
  (void)fwrite(p, 1u, len, stderr);
  (void)fflush(stderr);
}

/* One SINGLE_HTP_STEP.  dump/dump_len select hidden, logits, or dummy. */
static int fh_dsp_step(fh_sess_t *s, uint32_t token, uint32_t pos,
                       uint32_t flags, void *dump, uint32_t dump_len,
                       fh_llm_step_out_t *out) {
  fh_llm_step_in_t *sin = (fh_llm_step_in_t *)fh_alloc128(sizeof(*sin));
  fh_llm_step_out_t *sout = (fh_llm_step_out_t *)fh_alloc128(sizeof(*sout));
  dsp_remote_arg_t pra[3];
  int rc = -1;
  if (sin == NULL || sout == NULL) goto done;
  sin->magic = FH_LLM_MAGIC;
  sin->token_id = token;
  sin->pos = pos;
  sin->flags = flags;
  fh_make_pra(pra, 0u, sin, (uint32_t)sizeof(*sin));
  fh_make_pra(pra, 1u, sout, (uint32_t)sizeof(*sout));
  fh_make_pra(pra, 2u, dump, dump_len);
  if (fh_sess_invoke(s, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_SINGLE_HTP_STEP,
                                               1u, 2u),
                     pra, 3u) != 0 ||
      sout->magic != FH_LLM_MAGIC || sout->status != FH_LLM_OK) {
    (void)snprintf(s->err, sizeof(s->err),
                   "SINGLE_HTP_STEP pos=%u failed status=%d", pos,
                   (int)sout->status);
    goto done;
  }
  *out = *sout;
  rc = 0;
done:
  free(sin);
  free(sout);
  return rc;
}

/* ------------------------------------------------------------------------- */
/* Generation drivers                                                        */
/* ------------------------------------------------------------------------- */

typedef struct {
  const fh_options_t *opt;
  const fh_tok_t *tok;
  uint32_t eos_id;
  int capture; /* capture layer0 + full logits at last prompt token */
  int force;   /* generate exactly max_tokens, ignoring EOS (self-test) */
  int is_live; /* use DSP utimer deltas for pure_dsp_ms */
} fh_gen_cfg_t;

static int fh_run_cpu(const fh_gen_cfg_t *cfg, fh_built_t *b,
                      fh_cpu_pool_t *pool, fh_prompt_result_t *r) {
  fh_cpu_eng_t eng;
  uint32_t vocab = b->tab->vocab_rows_local;
  uint32_t hidden = b->tab->hidden_size;
  float *logits = (float *)fh_alloc128((size_t)vocab * 4u);
  float *layer0 = NULL;
  uint32_t next = 0u;
  float best = 0.0f;
  uint32_t pos;
  double t0;
  double t1;
  if (logits == NULL) return -1;
  if (cfg->capture) {
    layer0 = (float *)fh_alloc128((size_t)hidden * 4u);
    if (layer0 == NULL) {
      free(logits);
      return -1;
    }
  }
  eng.b = b;
  eng.pool = pool;
  r->rc = -1;
  t0 = fh_now_ms();
  for (pos = 0u; pos < r->n_prompt; pos++) {
    int last = (pos + 1u == r->n_prompt);
    if (fh_cpu_forward(&eng, r->prompt_ids[pos], pos,
                       (last && cfg->capture) ? layer0 : NULL, logits, &next,
                       &best) != 0) {
      free(logits);
      free(layer0);
      (void)snprintf(r->err, sizeof(r->err), "cpu forward failed pos=%u", pos);
      return -1;
    }
    if (last && cfg->capture) {
      r->logits = (float *)fh_alloc128((size_t)vocab * 4u);
      if (r->logits == NULL) {
        free(logits);
        free(layer0);
        return -1;
      }
      memcpy(r->logits, logits, (size_t)vocab * 4u);
      r->layer0 = layer0;
      layer0 = NULL;
    }
  }
  t1 = fh_now_ms();
  r->prefill_ms = t1 - t0;
  t0 = fh_now_ms();
  while (r->n_gen < cfg->opt->max_tokens) {
    uint32_t cur = next;
    uint32_t cpos;
    if (fh_result_push_gen(r, cur) != 0) break;
    fh_stream_token(cfg->opt, cfg->tok, cur);
    if (!cfg->force && cur == cfg->eos_id) break;
    if (r->n_gen >= cfg->opt->max_tokens) break;
    cpos = r->n_prompt + r->n_gen - 1u;
    if (fh_cpu_forward(&eng, cur, cpos, NULL, logits, &next, &best) != 0) {
      free(logits);
      (void)snprintf(r->err, sizeof(r->err), "cpu decode failed pos=%u",
                     cpos);
      return -1;
    }
    r->pure_dsp_steps++;
  }
  r->decode_ms = fh_now_ms() - t0;
  r->pure_dsp_ms = r->decode_ms;
  (void)best;
  free(logits);
  free(layer0);
  r->rc = 0;
  return 0;
}

static int fh_run_single(const fh_gen_cfg_t *cfg, fh_sess_t *s, fh_built_t *b,
                         fh_prompt_result_t *r) {
  uint32_t vocab = b->tab->vocab_rows_local;
  uint32_t hidden = b->tab->hidden_size;
  uint32_t dummy = 0u;
  fh_llm_step_out_t out;
  uint32_t pos;
  uint32_t next = 0u;
  double t0;
  r->rc = -1;
  t0 = fh_now_ms();
  for (pos = 0u; pos < r->n_prompt; pos++) {
    int last = (pos + 1u == r->n_prompt);
    uint32_t flags = last ? 0u : FH_STEP_SKIP_LM_HEAD;
    void *dump = &dummy;
    uint32_t dlen = 4u;
    if (last && cfg->capture) {
      r->logits = (float *)fh_alloc128((size_t)vocab * 4u);
      if (r->logits == NULL) return -1;
      flags = FH_STEP_DUMP_LOGITS;
      dump = r->logits;
      dlen = vocab * 4u;
    }
    if (fh_dsp_step(s, r->prompt_ids[pos], pos, flags, dump, dlen, &out) !=
        0) {
      (void)snprintf(r->err, sizeof(r->err), "%.250s", s->err);
      return -1;
    }
    if (last) next = out.next_token_id;
  }
  r->prefill_ms = fh_now_ms() - t0;
  if (cfg->capture) {
    /* Deterministic layer-0-only re-prefill for the layer-0 parity capture
     * (rewrites layer-0 KV identically while leaving layers 1..N-1 intact).
     * Untimed. */
    r->layer0 = (float *)fh_alloc128((size_t)hidden * 4u);
    if (r->layer0 == NULL) return -1;
    for (pos = 0u; pos < r->n_prompt; pos++) {
      if (fh_dsp_step(s, r->prompt_ids[pos], pos, FH_STEP_STOP_AFTER_LAYER0,
                      (void *)r->layer0, hidden * 4u, &out) != 0) {
        (void)snprintf(r->err, sizeof(r->err), "%.250s", s->err);
        return -1;
      }
    }
  }
  t0 = fh_now_ms();
  while (r->n_gen < cfg->opt->max_tokens) {
    uint32_t cur = next;
    uint32_t cpos;
    if (fh_result_push_gen(r, cur) != 0) break;
    fh_stream_token(cfg->opt, cfg->tok, cur);
    if (!cfg->force && cur == cfg->eos_id) break;
    if (r->n_gen >= cfg->opt->max_tokens) break;
    cpos = r->n_prompt + r->n_gen - 1u;
    if (fh_dsp_step(s, cur, cpos, 0u, &dummy, 4u, &out) != 0) {
      (void)snprintf(r->err, sizeof(r->err), "%.250s", s->err);
      return -1;
    }
    next = out.next_token_id;
    if (cfg->is_live) {
      r->pure_dsp_ms +=
          (double)(out.utimer_end - out.utimer_start) / 19200.0;
    }
    r->pure_dsp_steps++;
  }
  r->decode_ms = fh_now_ms() - t0;
  if (!cfg->is_live) r->pure_dsp_ms = r->decode_ms;
  r->rc = 0;
  return 0;
}

/* Dual-HTP: persistent host worker thread + reusable 128B-aligned heap I/O
 * buffers so the 57 RPCs/token loop has zero pthread_create/join or
 * malloc/free overhead while keeping inline FastRPC scalar slots compatible
 * with libcdsprpc. */
static void *fh_io_alloc(int is_live, size_t bytes, int *used_rpc) {
  (void)is_live;
  *used_rpc = 0;
  return fh_alloc128(bytes);
}

static void fh_io_free(void *p, int used_rpc) {
  (void)used_rpc;
  free(p);
}

typedef struct {
  fh_sess_t *sess;
  uint32_t method;
  uint32_t layer;
  uint32_t pos;
  uint32_t lm_flags;
  void *din_buf; /* pre-allocated >= sizeof(fh_llm_dual_layer_in_t) */
  void *out_buf; /* pre-allocated >= sizeof(fh_llm_dual_lm_out_t) */
  float *hidden_in;
  uint32_t hbytes;
  float *partial_out;  /* layer methods */
  float *logits_local; /* LM when dumping, else NULL */
  uint32_t logits_len;
  uint32_t *dummy_buf; /* pre-allocated 4B dummy */
  fh_llm_dual_layer_out_t lout;
  fh_llm_dual_lm_out_t mout;
  int rc;
} fh_dual_job_t;

static void fh_dual_exec(fh_dual_job_t *j) {
  dsp_remote_arg_t pra[4];
  j->rc = -1;
  if (j->din_buf == NULL || j->out_buf == NULL) return;
  if (j->method == FH_LLM_METHOD_DUAL_LM_HEAD) {
    fh_llm_dual_lm_in_t *lin = (fh_llm_dual_lm_in_t *)j->din_buf;
    lin->magic = FH_LLM_MAGIC;
    lin->flags = j->lm_flags;
    lin->reserved[0] = 0u;
    lin->reserved[1] = 0u;
    fh_make_pra(pra, 0u, lin, (uint32_t)sizeof(*lin));
    fh_make_pra(pra, 1u, j->hidden_in, j->hbytes);
    fh_make_pra(pra, 2u,
                (j->logits_local != NULL) ? (void *)j->logits_local
                                          : (void *)j->dummy_buf,
                (j->logits_local != NULL) ? j->logits_len : 4u);
    fh_make_pra(pra, 3u, j->out_buf, (uint32_t)sizeof(fh_llm_dual_lm_out_t));
    {
      int irc = fh_sess_invoke(j->sess,
                               FH_REMOTE_SCALARS_MAKE(j->method, 2u, 2u),
                               pra, 4u);
      if (irc != 0) {
        (void)snprintf(j->sess->err, sizeof(j->sess->err),
                       "invoke(%s,m=%u) rc=%d", j->sess->dom_tag,
                       (unsigned)j->method, irc);
      } else {
        memcpy(&j->mout, j->out_buf, sizeof(j->mout));
        if (j->mout.magic == FH_LLM_MAGIC && j->mout.status == FH_LLM_OK) {
          j->rc = 0;
        } else {
          (void)snprintf(j->sess->err, sizeof(j->sess->err),
                         "lm(%s) magic=0x%x status=%d", j->sess->dom_tag,
                         (unsigned)j->mout.magic, (int)j->mout.status);
        }
      }
    }
  } else {
    fh_llm_dual_layer_in_t *din = (fh_llm_dual_layer_in_t *)j->din_buf;
    din->magic = FH_LLM_MAGIC;
    din->layer = j->layer;
    din->pos = j->pos;
    din->flags = 0u;
    fh_make_pra(pra, 0u, din, (uint32_t)sizeof(*din));
    fh_make_pra(pra, 1u, j->hidden_in, j->hbytes);
    fh_make_pra(pra, 2u, j->partial_out, j->hbytes);
    fh_make_pra(pra, 3u, j->out_buf, (uint32_t)sizeof(fh_llm_dual_layer_out_t));
    {
      int irc = fh_sess_invoke(j->sess,
                               FH_REMOTE_SCALARS_MAKE(j->method, 2u, 2u),
                               pra, 4u);
      if (irc != 0) {
        (void)snprintf(j->sess->err, sizeof(j->sess->err),
                       "invoke(%s,m=%u) rc=%d", j->sess->dom_tag,
                       (unsigned)j->method, irc);
      } else {
        memcpy(&j->lout, j->out_buf, sizeof(j->lout));
        if (j->lout.magic == FH_LLM_MAGIC && j->lout.status == FH_LLM_OK) {
          j->rc = 0;
        } else {
          (void)snprintf(j->sess->err, sizeof(j->sess->err),
                         "layer(%s) magic=0x%x status=%d", j->sess->dom_tag,
                         (unsigned)j->lout.magic, (int)j->lout.status);
        }
      }
    }
  }
}

typedef struct {
  pthread_t th;
  pthread_mutex_t mu;
  pthread_cond_t cv_req;
  pthread_cond_t cv_done;
  fh_dual_job_t *job;
  int has_job;
  int stop;
  int started;
} fh_dual_worker_t;

static void *fh_dual_worker_main(void *arg) {
  fh_dual_worker_t *w = (fh_dual_worker_t *)arg;
  for (;;) {
    fh_dual_job_t *j;
    pthread_mutex_lock(&w->mu);
    while (!w->has_job && !w->stop) pthread_cond_wait(&w->cv_req, &w->mu);
    if (w->stop) {
      pthread_mutex_unlock(&w->mu);
      break;
    }
    j = w->job;
    pthread_mutex_unlock(&w->mu);
    fh_dual_exec(j);
    pthread_mutex_lock(&w->mu);
    w->has_job = 0;
    pthread_cond_signal(&w->cv_done);
    pthread_mutex_unlock(&w->mu);
  }
  return NULL;
}

static void fh_dual_worker_start(fh_dual_worker_t *w) {
  memset(w, 0, sizeof(*w));
  if (pthread_mutex_init(&w->mu, NULL) != 0) return;
  if (pthread_cond_init(&w->cv_req, NULL) != 0) {
    pthread_mutex_destroy(&w->mu);
    return;
  }
  if (pthread_cond_init(&w->cv_done, NULL) != 0) {
    pthread_cond_destroy(&w->cv_req);
    pthread_mutex_destroy(&w->mu);
    return;
  }
  if (pthread_create(&w->th, NULL, fh_dual_worker_main, w) == 0) {
    w->started = 1;
  } else {
    pthread_cond_destroy(&w->cv_done);
    pthread_cond_destroy(&w->cv_req);
    pthread_mutex_destroy(&w->mu);
  }
}

static void fh_dual_worker_stop(fh_dual_worker_t *w) {
  if (!w->started) return;
  pthread_mutex_lock(&w->mu);
  w->stop = 1;
  pthread_cond_signal(&w->cv_req);
  pthread_mutex_unlock(&w->mu);
  pthread_join(w->th, NULL);
  pthread_cond_destroy(&w->cv_done);
  pthread_cond_destroy(&w->cv_req);
  pthread_mutex_destroy(&w->mu);
  w->started = 0;
}

static int fh_dual_both(fh_dual_worker_t *w, fh_dual_job_t *j0,
                        fh_dual_job_t *j1) {
  if (w != NULL && w->started) {
    pthread_mutex_lock(&w->mu);
    w->job = j1;
    w->has_job = 1;
    pthread_cond_signal(&w->cv_req);
    pthread_mutex_unlock(&w->mu);
    fh_dual_exec(j0);
    pthread_mutex_lock(&w->mu);
    while (w->has_job) pthread_cond_wait(&w->cv_done, &w->mu);
    pthread_mutex_unlock(&w->mu);
  } else {
    fh_dual_exec(j0);
    fh_dual_exec(j1);
  }
  return (j0->rc == 0 && j1->rc == 0) ? 0 : -1;
}

static int fh_run_dual(const fh_gen_cfg_t *cfg, const fh4_model_t *model,
                       fh_sess_t *s0, fh_sess_t *s1, fh_built_t *b0,
                       fh_built_t *b1, fh_prompt_result_t *r) {
  uint32_t hidden = b0->tab->hidden_size;
  uint32_t vocab = b0->tab->vocab_size;
  uint32_t hbytes = hidden * 4u;
  int rpc_h0 = 0, rpc_h1 = 0, rpc_p0 = 0, rpc_p1 = 0;
  int rpc_d0 = 0, rpc_d1 = 0, rpc_o0 = 0, rpc_o1 = 0;
  int rpc_u0 = 0, rpc_u1 = 0;
  float *hidden0 = (float *)fh_io_alloc(cfg->is_live, hbytes, &rpc_h0);
  float *hidden1 = (float *)fh_io_alloc(cfg->is_live, hbytes, &rpc_h1);
  float *p0 = (float *)fh_io_alloc(cfg->is_live, hbytes, &rpc_p0);
  float *p1 = (float *)fh_io_alloc(cfg->is_live, hbytes, &rpc_p1);
  void *din0 = fh_io_alloc(cfg->is_live, 128u, &rpc_d0);
  void *din1 = fh_io_alloc(cfg->is_live, 128u, &rpc_d1);
  void *out0 = fh_io_alloc(cfg->is_live, 128u, &rpc_o0);
  void *out1 = fh_io_alloc(cfg->is_live, 128u, &rpc_o1);
  uint32_t *dum0 = (uint32_t *)fh_io_alloc(cfg->is_live, 128u, &rpc_u0);
  uint32_t *dum1 = (uint32_t *)fh_io_alloc(cfg->is_live, 128u, &rpc_u1);
  fh_dual_worker_t worker;
  uint32_t total_steps;
  uint32_t step;
  uint32_t cur_token;
  uint32_t next = 0u;
  double t_prefill0 = fh_now_ms();
  double attn_dsp_ms = 0.0;
  double ffn_dsp_ms = 0.0;
  double lm_dsp_ms = 0.0;
  int rc = -1;
  memset(&worker, 0, sizeof(worker));
  r->rc = -1;
  if (hidden0 == NULL || hidden1 == NULL || p0 == NULL || p1 == NULL ||
      din0 == NULL || din1 == NULL || out0 == NULL || out1 == NULL ||
      dum0 == NULL || dum1 == NULL) {
    goto done;
  }
  if (cfg->capture) {
    r->layer0 = (float *)fh_alloc128(hbytes);
    r->logits = (float *)fh_alloc128((size_t)vocab * 4u);
    if (r->layer0 == NULL || r->logits == NULL) goto done;
  }
  fh_dual_worker_start(&worker);
  total_steps = r->n_prompt + cfg->opt->max_tokens;
  cur_token = (r->n_prompt != 0u) ? r->prompt_ids[0] : 0u;
  for (step = 0u; step < total_steps; step++) {
    uint32_t pos = step;
    int is_last_prompt = (step + 1u == r->n_prompt);
    int is_decode_step = (step >= r->n_prompt);
    uint32_t layer;
    if (is_decode_step) {
      /* Decode boundary: record prefill wall time before first decode step. */
      if (step == r->n_prompt) {
        r->prefill_ms = fh_now_ms() - t_prefill0;
      }
      cur_token = next;
    } else if (step > 0u) {
      cur_token = r->prompt_ids[step];
    }
    if (fh4_embed(model, cur_token, hidden0) != 0) {
      (void)snprintf(r->err, sizeof(r->err), "host embed failed tok=%u",
                     cur_token);
      goto done;
    }
    for (layer = 0u; layer < b0->tab->num_layers; layer++) {
      fh_dual_job_t j0;
      fh_dual_job_t j1;
      uint32_t i;
      memcpy(hidden1, hidden0, hbytes);
      memset(&j0, 0, sizeof(j0));
      memset(&j1, 0, sizeof(j1));
      j0.sess = s0; j1.sess = s1;
      j0.method = FH_LLM_METHOD_DUAL_LAYER_ATTN;
      j1.method = FH_LLM_METHOD_DUAL_LAYER_ATTN;
      j0.layer = layer; j1.layer = layer;
      j0.pos = pos; j1.pos = pos;
      j0.din_buf = din0; j1.din_buf = din1;
      j0.out_buf = out0; j1.out_buf = out1;
      j0.dummy_buf = dum0; j1.dummy_buf = dum1;
      j0.hidden_in = hidden0; j1.hidden_in = hidden1;
      j0.hbytes = hbytes; j1.hbytes = hbytes;
      j0.partial_out = p0; j1.partial_out = p1;
      if (fh_dual_both(&worker, &j0, &j1) != 0) {
        (void)snprintf(r->err, sizeof(r->err),
                       "DUAL_LAYER_ATTN layer=%u pos=%u failed "
                       "(%.80s/%.80s)",
                       layer, pos, s0->err, s1->err);
        goto done;
      }
      if (cfg->is_live && is_decode_step) {
        double d0 = (double)(j0.lout.utimer_end - j0.lout.utimer_start);
        double d1 = (double)(j1.lout.utimer_end - j1.lout.utimer_start);
        double ms = ((d0 > d1) ? d0 : d1) / 19200.0;
        attn_dsp_ms += ms;
        r->pure_dsp_ms += ms;
      }
      for (i = 0u; i < hidden; i++) hidden0[i] += p0[i];
      for (i = 0u; i < hidden; i++) hidden0[i] += p1[i];
      memcpy(hidden1, hidden0, hbytes);
      memset(&j0, 0, sizeof(j0));
      memset(&j1, 0, sizeof(j1));
      j0.sess = s0; j1.sess = s1;
      j0.method = FH_LLM_METHOD_DUAL_LAYER_FFN;
      j1.method = FH_LLM_METHOD_DUAL_LAYER_FFN;
      j0.layer = layer; j1.layer = layer;
      j0.pos = pos; j1.pos = pos;
      j0.din_buf = din0; j1.din_buf = din1;
      j0.out_buf = out0; j1.out_buf = out1;
      j0.dummy_buf = dum0; j1.dummy_buf = dum1;
      j0.hidden_in = hidden0; j1.hidden_in = hidden1;
      j0.hbytes = hbytes; j1.hbytes = hbytes;
      j0.partial_out = p0; j1.partial_out = p1;
      if (fh_dual_both(&worker, &j0, &j1) != 0) {
        (void)snprintf(r->err, sizeof(r->err),
                       "DUAL_LAYER_FFN layer=%u pos=%u failed "
                       "(%.80s/%.80s)",
                       layer, pos, s0->err, s1->err);
        goto done;
      }
      if (cfg->is_live && is_decode_step) {
        double d0 = (double)(j0.lout.utimer_end - j0.lout.utimer_start);
        double d1 = (double)(j1.lout.utimer_end - j1.lout.utimer_start);
        double ms = ((d0 > d1) ? d0 : d1) / 19200.0;
        ffn_dsp_ms += ms;
        r->pure_dsp_ms += ms;
      }
      for (i = 0u; i < hidden; i++) hidden0[i] += p0[i];
      for (i = 0u; i < hidden; i++) hidden0[i] += p1[i];
      if (layer == 0u && is_last_prompt && cfg->capture) {
        memcpy(r->layer0, hidden0, hbytes);
      }
    }
    if (step + 1u >= r->n_prompt) {
      fh_dual_job_t j0;
      fh_dual_job_t j1;
      int dump = (is_last_prompt && cfg->capture);
      memcpy(hidden1, hidden0, hbytes);
      memset(&j0, 0, sizeof(j0));
      memset(&j1, 0, sizeof(j1));
      j0.sess = s0; j1.sess = s1;
      j0.method = FH_LLM_METHOD_DUAL_LM_HEAD;
      j1.method = FH_LLM_METHOD_DUAL_LM_HEAD;
      j0.lm_flags = dump ? FH_STEP_DUMP_LOGITS : 0u;
      j1.lm_flags = j0.lm_flags;
      j0.din_buf = din0; j1.din_buf = din1;
      j0.out_buf = out0; j1.out_buf = out1;
      j0.dummy_buf = dum0; j1.dummy_buf = dum1;
      j0.hidden_in = hidden0; j1.hidden_in = hidden1;
      j0.hbytes = hbytes; j1.hbytes = hbytes;
      if (dump) {
        j0.logits_local = r->logits + b0->tab->vocab_row_start;
        j0.logits_len = b0->tab->vocab_rows_local * 4u;
        j1.logits_local = r->logits + b1->tab->vocab_row_start;
        j1.logits_len = b1->tab->vocab_rows_local * 4u;
      }
      if (fh_dual_both(&worker, &j0, &j1) != 0) {
        (void)snprintf(r->err, sizeof(r->err),
                       "DUAL_LM_HEAD pos=%u failed (%.90s/%.90s)", pos,
                       s0->err, s1->err);
        goto done;
      }
      if (cfg->is_live && is_decode_step) {
        double d0 = (double)(j0.mout.utimer_end - j0.mout.utimer_start);
        double d1 = (double)(j1.mout.utimer_end - j1.mout.utimer_start);
        double ms = ((d0 > d1) ? d0 : d1) / 19200.0;
        lm_dsp_ms += ms;
        r->pure_dsp_ms += ms;
      }
      if (j1.mout.argmax_val > j0.mout.argmax_val ||
          (j1.mout.argmax_val == j0.mout.argmax_val &&
           j1.mout.argmax_id < j0.mout.argmax_id)) {
        next = j1.mout.argmax_id;
      } else {
        next = j0.mout.argmax_id;
      }
      if (step + 1u == r->n_prompt) {
        r->decode_ms = 0.0;
      } else {
        r->pure_dsp_steps++;
      }
      if (fh_result_push_gen(r, next) != 0) goto done;
      fh_stream_token(cfg->opt, cfg->tok, next);
      if (!cfg->force && next == cfg->eos_id) break;
      if (r->n_gen >= cfg->opt->max_tokens) break;
    }
  }
  if (r->prefill_ms == 0.0) r->prefill_ms = fh_now_ms() - t_prefill0;
  {
    double total = fh_now_ms() - t_prefill0;
    r->decode_ms = (total > r->prefill_ms) ? (total - r->prefill_ms) : 0.0;
  }
  if (cfg->is_live && r->pure_dsp_steps > 0u) {
    double s_n = (double)r->pure_dsp_steps;
    double wall_per = r->decode_ms / s_n;
    double dsp_per = r->pure_dsp_ms / s_n;
    fprintf(stderr,
            "\n[fh-llm] dual-htp [%s] (%u decode steps): attn_dsp=%.2fms "
            "ffn_dsp=%.2fms lm_dsp=%.2fms total_dsp=%.2fms wall=%.2fms "
            "rpc=%.2fms\n",
            r->name, r->pure_dsp_steps, attn_dsp_ms / s_n, ffn_dsp_ms / s_n,
            lm_dsp_ms / s_n, dsp_per, wall_per,
            (wall_per > dsp_per) ? (wall_per - dsp_per) : 0.0);
  }
  if (!cfg->is_live) r->pure_dsp_ms = r->decode_ms;
  r->rc = 0;
  rc = 0;
done:
  if (rc != 0 && r->err[0] != '\0') {
    fprintf(stderr, "[fh-llm] dual-htp error: %s\n", r->err);
  }
  fh_dual_worker_stop(&worker);
  fh_io_free(hidden0, rpc_h0);
  fh_io_free(hidden1, rpc_h1);
  fh_io_free(p0, rpc_p0);
  fh_io_free(p1, rpc_p1);
  fh_io_free(din0, rpc_d0);
  fh_io_free(din1, rpc_d1);
  fh_io_free(out0, rpc_o0);
  fh_io_free(out1, rpc_o1);
  fh_io_free(dum0, rpc_u0);
  fh_io_free(dum1, rpc_u1);
  return rc;
}

/* ------------------------------------------------------------------------- */
/* Golden parity file (minimal purpose-built JSON extraction)                */
/* ------------------------------------------------------------------------- */

#define FH_MAX_PROMPTS 16u

typedef struct {
  char id[64];
  uint32_t *prompt_ids;
  uint32_t n_prompt;
  uint32_t *golden_gen;
  uint32_t n_golden_gen;
  uint32_t l0_off;
  uint32_t l0_count;
  uint32_t logits_off;
  uint32_t logits_count;
  int has_l0;
  int has_logits;
} fh_golden_prompt_t;

typedef struct {
  char *json; /* owned, NUL-terminated */
  char model_path[1024];
  char tok_path[1024];
  char bin_path[1024];
  uint8_t *bin;
  size_t bin_len;
  fh_golden_prompt_t prompts[FH_MAX_PROMPTS];
  uint32_t n_prompts;
} fh_golden_t;

static int fh_json_extract_string(const char *from, const char *key,
                                  char *out, size_t out_len) {
  const char *k = strstr(from, key);
  const char *q1;
  const char *q2;
  size_t n;
  if (k == NULL) return -1;
  q1 = strchr(k + strlen(key), '"');
  if (q1 == NULL) return -1;
  q1++;
  q2 = strchr(q1, '"');
  if (q2 == NULL) return -1;
  n = (size_t)(q2 - q1);
  if (n >= out_len) n = out_len - 1u;
  memcpy(out, q1, n);
  out[n] = '\0';
  return 0;
}

static int fh_json_extract_path_after(const char *json, const char *section,
                                      char *out, size_t out_len) {
  const char *s = strstr(json, section);
  if (s == NULL) return -1;
  return fh_json_extract_string(s, "\"path\"", out, out_len);
}

static int fh_json_parse_u32_array(const char *from, uint32_t **out,
                                   uint32_t *n_out) {
  const char *p = strchr(from, '[');
  uint32_t cap = 16u;
  uint32_t n = 0u;
  uint32_t *arr;
  if (p == NULL) return -1;
  p++;
  arr = (uint32_t *)malloc(cap * sizeof(uint32_t));
  if (arr == NULL) return -1;
  while (*p != '\0' && *p != ']') {
    char *end = NULL;
    unsigned long v;
    while (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',') {
      p++;
    }
    if (*p == ']') break;
    errno = 0;
    v = strtoul(p, &end, 10);
    if (end == p || errno != 0) {
      free(arr);
      return -1;
    }
    if (n >= cap) {
      uint32_t *na;
      cap *= 2u;
      na = (uint32_t *)realloc(arr, cap * sizeof(uint32_t));
      if (na == NULL) {
        free(arr);
        return -1;
      }
      arr = na;
    }
    arr[n++] = (uint32_t)v;
    p = end;
  }
  *out = arr;
  *n_out = n;
  return 0;
}

static int fh_json_extract_u32_after(const char *from, const char *key,
                                     uint32_t *out) {
  const char *k = strstr(from, key);
  const char *colon;
  char *end = NULL;
  unsigned long v;
  if (k == NULL) return -1;
  colon = strchr(k, ':');
  if (colon == NULL) return -1;
  errno = 0;
  v = strtoul(colon + 1, &end, 10);
  if (end == colon + 1 || errno != 0) return -1;
  *out = (uint32_t)v;
  return 0;
}

static int fh_golden_load(fh_golden_t *g, const char *path) {
  size_t len = 0u;
  uint8_t *raw;
  const char *scan;
  memset(g, 0, sizeof(*g));
  raw = fh_read_file(path, &len);
  if (raw == NULL) return -1;
  g->json = (char *)malloc(len + 1u);
  if (g->json == NULL) {
    free(raw);
    return -1;
  }
  memcpy(g->json, raw, len);
  g->json[len] = '\0';
  free(raw);
  (void)fh_json_extract_path_after(g->json, "\"model_fh4\"", g->model_path,
                                   sizeof(g->model_path));
  (void)fh_json_extract_path_after(g->json, "\"tokenizer_bin\"", g->tok_path,
                                   sizeof(g->tok_path));
  if (fh_json_extract_path_after(g->json, "\"golden_parity_bin\"",
                                 g->bin_path, sizeof(g->bin_path)) == 0) {
    g->bin = fh_read_file(g->bin_path, &g->bin_len);
  }
  if (g->bin == NULL) {
    /* Fallback: locate golden_parity.bin alongside the --golden JSON file
     * (portable across macOS host, linux/arm64 Docker, and QCS9075 EVK). */
    const char *slash = strrchr(path, '/');
    char alt[512];
    if (slash != NULL) {
      size_t dlen = (size_t)(slash - path);
      if (dlen + 20u < sizeof(alt)) {
        memcpy(alt, path, dlen);
        (void)snprintf(alt + dlen, sizeof(alt) - dlen, "/golden_parity.bin");
        g->bin = fh_read_file(alt, &g->bin_len);
      }
    } else {
      g->bin = fh_read_file("golden_parity.bin", &g->bin_len);
    }
  }
  scan = strstr(g->json, "\"prompts\"");
  if (scan == NULL) return -1;
  while (g->n_prompts < FH_MAX_PROMPTS) {
    fh_golden_prompt_t *gp = &g->prompts[g->n_prompts];
    const char *idk = strstr(scan, "\"id\":");
    const char *pk;
    const char *gk;
    char key[96];
    if (idk == NULL) break;
    if (fh_json_extract_string(idk, "\"id\"", gp->id, sizeof(gp->id)) != 0) {
      break;
    }
    pk = strstr(idk, "\"prompt_token_ids\"");
    if (pk == NULL) break;
    if (fh_json_parse_u32_array(pk, &gp->prompt_ids, &gp->n_prompt) != 0) {
      break;
    }
    gk = strstr(pk, "\"generated_token_ids\"");
    if (gk != NULL) {
      (void)fh_json_parse_u32_array(gk, &gp->golden_gen, &gp->n_golden_gen);
      scan = gk + 8u;
    } else {
      scan = pk + 8u;
    }
    (void)snprintf(key, sizeof(key), "\"%.60s.layer0_hidden\"", gp->id);
    {
      const char *ak = strstr(g->json, key);
      if (ak != NULL &&
          fh_json_extract_u32_after(ak, "\"offset\"", &gp->l0_off) == 0 &&
          fh_json_extract_u32_after(ak, "\"count\"", &gp->l0_count) == 0) {
        gp->has_l0 = 1;
      }
    }
    (void)snprintf(key, sizeof(key), "\"%.60s.w4a8_logits\"", gp->id);
    {
      const char *ak = strstr(g->json, key);
      if (ak != NULL &&
          fh_json_extract_u32_after(ak, "\"offset\"", &gp->logits_off) ==
              0 &&
          fh_json_extract_u32_after(ak, "\"count\"", &gp->logits_count) ==
              0) {
        gp->has_logits = 1;
      }
    }
    g->n_prompts++;
  }
  return (g->n_prompts != 0u) ? 0 : -1;
}

static const float *fh_golden_array(const fh_golden_t *g, uint32_t off,
                                    uint32_t count) {
  if (g->bin == NULL) return NULL;
  if ((size_t)off + (size_t)count * 4u > g->bin_len) return NULL;
  return (const float *)(g->bin + off);
}

/* ------------------------------------------------------------------------- */
/* Synthetic tiny Qwen3 model + tokenizer for --self-test                    */
/* vocab=256 hidden=256 inter=512 layers=2 heads=4 kv=2 head_dim=64          */
/* ------------------------------------------------------------------------- */

static const int8_t FH_NF4_CODEBOOK[16] = {-127, -88, -67, -50, -36, -23,
                                           -12,  0,   10,  20,  31,  43,
                                           56,   71,  92,  127};

typedef struct {
  uint8_t *buf;
  size_t len;
  size_t cap;
} fh_buf_t;

static int fh_buf_append(fh_buf_t *b, const void *p, size_t n) {
  if (b->len + n > b->cap) {
    size_t nc = (b->cap != 0u) ? b->cap * 2u : 65536u;
    uint8_t *nb;
    while (nc < b->len + n) nc *= 2u;
    nb = (uint8_t *)realloc(b->buf, nc);
    if (nb == NULL) return -1;
    b->buf = nb;
    b->cap = nc;
  }
  memcpy(b->buf + b->len, p, n);
  b->len += n;
  return 0;
}

static int fh_buf_pad128(fh_buf_t *b) {
  static const uint8_t zeros[128] = {0};
  size_t pad = (128u - (b->len % 128u)) % 128u;
  if (pad == 0u) return 0;
  return fh_buf_append(b, zeros, pad);
}

typedef struct {
  char name[64];
  uint32_t dtype;
  uint32_t rows;
  uint32_t cols;
} fh_synth_tensor_t;

static int fh_synth_add(fh_synth_tensor_t *list, uint32_t *n, const char *name,
                        uint32_t dtype, uint32_t rows, uint32_t cols) {
  (void)snprintf(list[*n].name, sizeof(list[*n].name), "%.60s", name);
  list[*n].dtype = dtype;
  list[*n].rows = rows;
  list[*n].cols = cols;
  (*n)++;
  return 0;
}

static int fh_synth_model(uint8_t **out_img, size_t *out_len) {
  /* Tensor plan: 1 + 2*11 + 1 = 24 tensors. */
  fh_synth_tensor_t list[24];
  uint32_t n = 0u;
  uint32_t layer;
  uint32_t i;
  uint32_t st = 0x5EED1234u;
  fh_buf_t blobs;
  fh4_tensor_desc_t *descs;
  uint64_t data_off;
  uint8_t *img;
  size_t total;
  fh4_header_t hdr;
  memset(&blobs, 0, sizeof(blobs));
  fh_synth_add(list, &n, "token_embd", FH4_DTYPE_Q4G128, 256u, 256u);
  for (layer = 0u; layer < 2u; layer++) {
    char nm[64];
    snprintf(nm, sizeof(nm), "blk.%u.attn_norm", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_F32, 256u, 1u);
    snprintf(nm, sizeof(nm), "blk.%u.attn_q", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_Q4G128, 256u, 256u);
    snprintf(nm, sizeof(nm), "blk.%u.attn_k", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_Q4G128, 128u, 256u);
    snprintf(nm, sizeof(nm), "blk.%u.attn_v", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_Q4G128, 128u, 256u);
    snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_F32, 64u, 1u);
    snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_F32, 64u, 1u);
    snprintf(nm, sizeof(nm), "blk.%u.attn_o", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_Q4G128, 256u, 256u);
    snprintf(nm, sizeof(nm), "blk.%u.ffn_norm", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_F32, 256u, 1u);
    snprintf(nm, sizeof(nm), "blk.%u.ffn_gate", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_Q4G128, 512u, 256u);
    snprintf(nm, sizeof(nm), "blk.%u.ffn_up", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_Q4G128, 512u, 256u);
    snprintf(nm, sizeof(nm), "blk.%u.ffn_down", layer);
    fh_synth_add(list, &n, nm, FH4_DTYPE_Q4G128, 256u, 512u);
  }
  fh_synth_add(list, &n, "output_norm", FH4_DTYPE_F32, 256u, 1u);
  descs = (fh4_tensor_desc_t *)calloc(n, sizeof(fh4_tensor_desc_t));
  if (descs == NULL) return -1;
  data_off = fh_align_u64(256u + (uint64_t)n * 128u, 128u);
  for (i = 0u; i < n; i++) {
    fh4_tensor_desc_t *d = &descs[i];
    (void)snprintf(d->name, sizeof(d->name), "%.60s", list[i].name);
    d->dtype = list[i].dtype;
    d->rows = list[i].rows;
    d->cols = list[i].cols;
    memcpy(d->codebook, FH_NF4_CODEBOOK, 16u);
    if (fh_buf_pad128(&blobs) != 0) goto fail;
    if (list[i].dtype == FH4_DTYPE_F32) {
      uint32_t k;
      d->group_size = 0u;
      d->qdata_off = data_off + blobs.len;
      d->qdata_bytes = (uint64_t)list[i].rows * 4u;
      for (k = 0u; k < list[i].rows; k++) {
        float w = 0.8f + 0.4f * fh_rand01(&st);
        if (fh_buf_append(&blobs, &w, 4u) != 0) goto fail;
      }
      d->scales_off = 0u;
      d->scales_bytes = 0u;
    } else {
      uint32_t qbytes = list[i].rows * (list[i].cols / 2u);
      uint32_t nscales = list[i].rows * (list[i].cols / 128u);
      uint32_t k;
      d->group_size = 128u;
      d->qdata_off = data_off + blobs.len;
      d->qdata_bytes = qbytes;
      for (k = 0u; k < qbytes; k++) {
        uint8_t byte = (uint8_t)(fh_rand32(&st) >> 24);
        if (fh_buf_append(&blobs, &byte, 1u) != 0) goto fail;
      }
      if (fh_buf_pad128(&blobs) != 0) goto fail;
      d->scales_off = data_off + blobs.len;
      d->scales_bytes = (uint64_t)nscales * 4u;
      for (k = 0u; k < nscales; k++) {
        float sc = 0.004f + 0.012f * fh_rand01(&st);
        if (fh_buf_append(&blobs, &sc, 4u) != 0) goto fail;
      }
    }
  }
  if (fh_buf_pad128(&blobs) != 0) goto fail;
  total = (size_t)data_off + blobs.len;
  img = (uint8_t *)calloc(1u, total);
  if (img == NULL) goto fail;
  memset(&hdr, 0, sizeof(hdr));
  hdr.magic = FH4_MAGIC;
  hdr.version = FH4_VERSION;
  hdr.vocab_size = 256u;
  hdr.hidden_size = 256u;
  hdr.intermediate_size = 512u;
  hdr.num_layers = 2u;
  hdr.num_heads = 4u;
  hdr.num_kv_heads = 2u;
  hdr.head_dim = 64u;
  hdr.group_size = 128u;
  hdr.bos_token_id = 0u;
  hdr.eos_token_id = 1u;
  hdr.rms_norm_eps = 1e-6f;
  hdr.rope_theta = 1000000.0f;
  hdr.tie_embeddings = 1u;
  hdr.flags = FH4_FLAG_SPLIT_HALF_256;
  memcpy(hdr.codebook, FH_NF4_CODEBOOK, 16u);
  hdr.num_tensors = n;
  hdr.tensor_dir_off = 256u;
  hdr.data_off = data_off;
  hdr.total_file_bytes = total;
  memcpy(img, &hdr, sizeof(hdr));
  memcpy(img + 256u, descs, (size_t)n * sizeof(fh4_tensor_desc_t));
  memcpy(img + (size_t)data_off, blobs.buf, blobs.len);
  free(descs);
  free(blobs.buf);
  *out_img = img;
  *out_len = total;
  return 0;
fail:
  free(descs);
  free(blobs.buf);
  return -1;
}

static int fh_synth_tokenizer(fh_tok_t *tok) {
  size_t need = sizeof(fh4_tok_header_t) + 257u * 4u + 256u;
  uint8_t *buf = (uint8_t *)calloc(1u, need);
  fh4_tok_header_t h;
  uint32_t *offs;
  uint32_t i;
  if (buf == NULL) return -1;
  memset(&h, 0, sizeof(h));
  h.magic = FH4_TOK_MAGIC;
  h.version = 1u;
  h.vocab_size = 256u;
  h.bos_id = 0u;
  h.eos_id = 1u;
  h.im_start_id = 2u;
  h.im_end_id = 3u;
  h.think_end_id = 4u;
  memcpy(buf, &h, sizeof(h));
  offs = (uint32_t *)(buf + sizeof(h));
  for (i = 0u; i <= 256u; i++) offs[i] = i;
  for (i = 0u; i < 256u; i++) {
    buf[sizeof(h) + 257u * 4u + i] = (uint8_t)i;
  }
  if (fh_tok_load_mem(tok, buf, need) != 0) {
    free(buf);
    return -1;
  }
  return 0;
}

/* ------------------------------------------------------------------------- */
/* Backend dispatcher                                                        */
/* ------------------------------------------------------------------------- */

static void fh_dsp_shutdown(fh_sess_t *s) {
  fh_llm_shutdown_in_t *sin =
      (fh_llm_shutdown_in_t *)fh_alloc128(sizeof(*sin));
  fh_llm_shutdown_out_t *sout =
      (fh_llm_shutdown_out_t *)fh_alloc128(sizeof(*sout));
  dsp_remote_arg_t pra[2];
  if (sin == NULL || sout == NULL) {
    free(sin);
    free(sout);
    return;
  }
  sin->magic = FH_LLM_MAGIC;
  fh_make_pra(pra, 0u, sin, (uint32_t)sizeof(*sin));
  fh_make_pra(pra, 1u, sout, (uint32_t)sizeof(*sout));
  (void)fh_sess_invoke(s, FH_REMOTE_SCALARS_MAKE(FH_LLM_METHOD_SHUTDOWN, 1u,
                                                 1u),
                       pra, 2u);
  free(sin);
  free(sout);
}

static int fh_run_backend(const fh_options_t *opt, const fh4_model_t *model,
                          const fh_tok_t *tok, fh_prompt_result_t *results,
                          uint32_t n_results, int capture, int force,
                          fh_dsp_info_t *info) {
  fh_gen_cfg_t cfg;
  uint32_t i;
  memset(info, 0, sizeof(*info));
  cfg.opt = opt;
  cfg.tok = tok;
  cfg.eos_id = model->hdr.eos_token_id;
  cfg.capture = capture;
  cfg.force = force;
  cfg.is_live = (opt->backend == FH_BE_SINGLE || opt->backend == FH_BE_DUAL);
  if (opt->backend == FH_BE_CPU) {
    fh_built_t b;
    fh_cpu_pool_t pool;
    int rc = 0;
    if (fh_build(&b, model, 0u, 1u, opt->max_seq) != 0) return -1;
    if (fh_cpu_pool_init(&pool, opt->threads) != 0) {
      fh_built_free(&b);
      return -1;
    }
    info->threads_used = opt->threads;
    for (i = 0u; i < n_results; i++) {
      if (fh_run_cpu(&cfg, &b, &pool, &results[i]) != 0) rc = -1;
    }
    fh_cpu_pool_destroy(&pool);
    fh_built_free(&b);
    return rc;
  }
  if (opt->backend == FH_BE_MOCK_SINGLE || opt->backend == FH_BE_SINGLE) {
    fh_built_t b;
    fh_sess_t s;
    int rc = 0;
    if (fh_build(&b, model, 0u, 1u, opt->max_seq) != 0) return -1;
    if (fh_sess_open(&s, cfg.is_live, 0u, opt) != 0) {
      fprintf(stderr, "[fh-llm] %s\n", s.err);
      fh_built_free(&b);
      return -1;
    }
    if (fh_dsp_init_bind(&s, &b, opt, info) != 0) {
      fprintf(stderr, "[fh-llm] %s\n", s.err);
      fh_sess_close(&s, &b);
      fh_built_free(&b);
      return -1;
    }
    for (i = 0u; i < n_results; i++) {
      if (fh_run_single(&cfg, &s, &b, &results[i]) != 0) rc = -1;
    }
    fh_dsp_shutdown(&s);
    fh_sess_close(&s, &b);
    fh_built_free(&b);
    return rc;
  }
  /* Dual HTP (mock or live). */
  {
    fh_built_t b0;
    fh_built_t b1;
    fh_sess_t s0;
    fh_sess_t s1;
    fh_dsp_info_t info1;
    int rc = 0;
    if (fh_build(&b0, model, 0u, 2u, opt->max_seq) != 0) return -1;
    if (fh_build(&b1, model, 1u, 2u, opt->max_seq) != 0) {
      fh_built_free(&b0);
      return -1;
    }
    if (fh_sess_open(&s0, cfg.is_live, 0u, opt) != 0) {
      fprintf(stderr, "[fh-llm] %s\n", s0.err);
      fh_built_free(&b0);
      fh_built_free(&b1);
      return -1;
    }
    if (fh_sess_open(&s1, cfg.is_live, 1u, opt) != 0) {
      fprintf(stderr, "[fh-llm] %s\n", s1.err);
      fh_sess_close(&s0, &b0);
      fh_built_free(&b0);
      fh_built_free(&b1);
      return -1;
    }
    if (fh_dsp_init_bind(&s0, &b0, opt, info) != 0 ||
        fh_dsp_init_bind(&s1, &b1, opt, &info1) != 0) {
      fprintf(stderr, "[fh-llm] dual init/bind failed (%s / %s)\n", s0.err,
              s1.err);
      fh_sess_close(&s0, &b0);
      fh_sess_close(&s1, &b1);
      fh_built_free(&b0);
      fh_built_free(&b1);
      return -1;
    }
    info->vtcm_bytes += info1.vtcm_bytes;
    if (info1.used_hvx != 0u) info->used_hvx = info1.used_hvx;
    for (i = 0u; i < n_results; i++) {
      if (fh_run_dual(&cfg, model, &s0, &s1, &b0, &b1, &results[i]) != 0) {
        rc = -1;
      }
    }
    fh_dsp_shutdown(&s0);
    fh_dsp_shutdown(&s1);
    fh_sess_close(&s0, &b0);
    fh_sess_close(&s1, &b1);
    fh_built_free(&b0);
    fh_built_free(&b1);
    return rc;
  }
}

static const char *fh_backend_name(fh_backend_t be) {
  switch (be) {
    case FH_BE_CPU: return "cpu";
    case FH_BE_MOCK_SINGLE: return "mock-single-htp";
    case FH_BE_MOCK_DUAL: return "mock-dual-htp";
    case FH_BE_SINGLE: return "single-htp";
    case FH_BE_DUAL: return "dual-htp";
    default: return "unknown";
  }
}

/* ------------------------------------------------------------------------- */
/* --self-test: synthetic tiny model across cpu/mock-single/mock-dual       */
/* ------------------------------------------------------------------------- */

static int fh_ids_equal(const fh_prompt_result_t *a,
                        const fh_prompt_result_t *b) {
  uint32_t i;
  if (a->n_gen != b->n_gen) return 0;
  for (i = 0u; i < a->n_gen; i++) {
    if (a->gen_ids[i] != b->gen_ids[i]) return 0;
  }
  return 1;
}

static int fh_self_test(const fh_options_t *opt_in) {
  fh_options_t opt = *opt_in;
  uint8_t *img = NULL;
  size_t img_len = 0u;
  fh4_model_t model;
  fh_tok_t tok;
  uint32_t prompt_ids[4] = {10u, 20u, 30u, 40u};
  fh_prompt_result_t res[3];
  fh_backend_t bes[3] = {FH_BE_CPU, FH_BE_MOCK_SINGLE, FH_BE_MOCK_DUAL};
  fh_dsp_info_t info;
  double l0_cos_s = 0.0;
  double l0_cos_d = 0.0;
  double lg_cos_s = 0.0;
  double lg_cos_d = 0.0;
  double max_abs = 0.0;
  double tmp = 0.0;
  uint32_t nan_inf = 0u;
  uint32_t bad = 0u;
  int ids_ok;
  int ok;
  uint32_t i;
  opt.max_tokens = 4u;
  opt.stream = 0;
  memset(res, 0, sizeof(res));
  memset(&tok, 0, sizeof(tok));
  if (fh_synth_model(&img, &img_len) != 0) {
    fprintf(stderr, "[self-test] synthetic model build failed\n");
    return 1;
  }
  if (fh4_load_mem(&model, img, img_len) != 0) {
    fprintf(stderr, "[self-test] synthetic model parse failed\n");
    free(img);
    return 1;
  }
  if (fh_synth_tokenizer(&tok) != 0) {
    fprintf(stderr, "[self-test] synthetic tokenizer failed\n");
    free(img);
    return 1;
  }
  for (i = 0u; i < 3u; i++) {
    fh_options_t o = opt;
    o.backend = bes[i];
    (void)snprintf(res[i].name, sizeof(res[i].name), "selftest-tiny");
    res[i].prompt_ids = prompt_ids;
    res[i].n_prompt = 4u;
    if (fh_run_backend(&o, &model, &tok, &res[i], 1u, 1, 1, &info) != 0 ||
        res[i].rc != 0) {
      fprintf(stderr, "[self-test] backend %s failed: %s\n",
              fh_backend_name(bes[i]), res[i].err);
      fh_result_free(&res[0]);
      fh_result_free(&res[1]);
      fh_result_free(&res[2]);
      free(tok.data);
      free(img);
      if (opt.json) {
        printf("{\"backend\":\"self-test\",\"ok\":0}\n");
      }
      return 1;
    }
    fprintf(stderr, "[self-test] backend %s ok (gen=%u)\n",
            fh_backend_name(bes[i]), res[i].n_gen);
  }
  fh_metrics(res[0].layer0, res[1].layer0, 256u, &l0_cos_s, &tmp, &bad);
  if (tmp > max_abs) max_abs = tmp;
  nan_inf += bad;
  fh_metrics(res[0].layer0, res[2].layer0, 256u, &l0_cos_d, &tmp, &bad);
  if (tmp > max_abs) max_abs = tmp;
  nan_inf += bad;
  fh_metrics(res[0].logits, res[1].logits, 256u, &lg_cos_s, &tmp, &bad);
  if (tmp > max_abs) max_abs = tmp;
  nan_inf += bad;
  fh_metrics(res[0].logits, res[2].logits, 256u, &lg_cos_d, &tmp, &bad);
  if (tmp > max_abs) max_abs = tmp;
  nan_inf += bad;
  nan_inf += fh_count_nan_inf(res[1].layer0, 256u);
  nan_inf += fh_count_nan_inf(res[2].layer0, 256u);
  nan_inf += fh_count_nan_inf(res[1].logits, 256u);
  nan_inf += fh_count_nan_inf(res[2].logits, 256u);
  ids_ok = fh_ids_equal(&res[0], &res[1]) && fh_ids_equal(&res[0], &res[2]);
  ok = (l0_cos_s >= 0.99999 && l0_cos_d >= 0.99999 && lg_cos_s >= 0.99999 &&
        lg_cos_d >= 0.99999 && max_abs < 1e-3 && nan_inf == 0u && ids_ok &&
        res[0].n_gen == 4u)
           ? 1
           : 0;
  if (opt.json) {
    printf("{\"backend\":\"self-test\",\"model\":\"synthetic-tiny-qwen3\","
           "\"ok\":%d,"
           "\"layer0_cosine\":%.8f,\"layer0_cosine_cpu_vs_mock_single\":%.8f,"
           "\"layer0_cosine_cpu_vs_mock_dual\":%.8f,"
           "\"logits_cosine\":%.8f,\"logits_cosine_cpu_vs_mock_single\":%.8f,"
           "\"logits_cosine_cpu_vs_mock_dual\":%.8f,"
           "\"max_abs_err\":%.10g,\"nan_inf_count\":%u,\"ids_match\":%d,",
           ok, l0_cos_s < l0_cos_d ? l0_cos_s : l0_cos_d, l0_cos_s, l0_cos_d,
           lg_cos_s < lg_cos_d ? lg_cos_s : lg_cos_d, lg_cos_s, lg_cos_d,
           max_abs, nan_inf, ids_ok);
    printf("\"generated_ids\":[");
    for (i = 0u; i < res[0].n_gen; i++) {
      printf("%s%u", (i != 0u) ? "," : "", res[0].gen_ids[i]);
    }
    printf("],\"generated_ids_mock_single\":[");
    for (i = 0u; i < res[1].n_gen; i++) {
      printf("%s%u", (i != 0u) ? "," : "", res[1].gen_ids[i]);
    }
    printf("],\"generated_ids_mock_dual\":[");
    for (i = 0u; i < res[2].n_gen; i++) {
      printf("%s%u", (i != 0u) ? "," : "", res[2].gen_ids[i]);
    }
    printf("]}\n");
  } else {
    printf("self-test: layer0_cos single=%.8f dual=%.8f "
           "logits_cos single=%.8f dual=%.8f max_abs=%.6g nan_inf=%u "
           "ids_match=%d -> %s\n",
           l0_cos_s, l0_cos_d, lg_cos_s, lg_cos_d, max_abs, nan_inf, ids_ok,
           ok ? "PASS" : "FAIL");
  }
  fh_result_free(&res[0]);
  fh_result_free(&res[1]);
  fh_result_free(&res[2]);
  free(tok.data);
  free(img);
  return ok ? 0 : 1;
}

/* ------------------------------------------------------------------------- */
/* CLI + reporting                                                           */
/* ------------------------------------------------------------------------- */

static void fh_usage(FILE *f) {
  fprintf(f,
          "Usage: freehexagon_llm_runner [options]\n"
          "  --model <path.fh4>\n"
          "  --tokenizer <path/tokenizer.bin>\n"
          "  --backend cpu|mock-single-htp|mock-dual-htp|single-htp|dual-htp\n"
          "  --lib-dir <dir> (default .)\n"
          "  --prompt-ids \"151644,8948,...\"\n"
          "  --golden <golden_parity.json>\n"
          "  --max-tokens <N> (default 32)\n"
          "  --max-seq <N> (default 256)\n"
          "  --threads <N> (CPU threads, default 8)\n"
          "  --dsp-threads <1..4> (default 4)\n"
          "  --no-turbo\n"
          "  --stream (decoded tokens live to stderr)\n"
          "  --json (JSON receipt to stdout)\n"
          "  --self-test (synthetic tiny model across cpu/mock backends)\n"
          "  --help\n");
}

static int fh_parse_prompt_ids(const char *s, uint32_t **out, uint32_t *n) {
  uint32_t cap = 16u;
  uint32_t cnt = 0u;
  uint32_t *arr = (uint32_t *)malloc(cap * sizeof(uint32_t));
  const char *p = s;
  if (arr == NULL) return -1;
  while (*p != '\0') {
    char *end = NULL;
    unsigned long v;
    while (*p == ' ' || *p == ',') p++;
    if (*p == '\0') break;
    errno = 0;
    v = strtoul(p, &end, 10);
    if (end == p || errno != 0 || v > 0xFFFFFFFFul) {
      free(arr);
      return -1;
    }
    if (cnt >= cap) {
      uint32_t *na;
      cap *= 2u;
      na = (uint32_t *)realloc(arr, cap * sizeof(uint32_t));
      if (na == NULL) {
        free(arr);
        return -1;
      }
      arr = na;
    }
    arr[cnt++] = (uint32_t)v;
    p = end;
  }
  if (cnt == 0u) {
    free(arr);
    return -1;
  }
  *out = arr;
  *n = cnt;
  return 0;
}

static void fh_emit_report(const fh_options_t *opt, const char *model_name,
                           const fh_dsp_info_t *info, const fh_tok_t *tok,
                           const fh_golden_t *golden,
                           const fh_prompt_result_t *results, uint32_t n,
                           uint32_t hidden, uint32_t vocab, int ok) {
  uint32_t i;
  uint32_t threads_report =
      (opt->backend == FH_BE_CPU) ? opt->threads : info->threads_used;
  if (opt->json) {
    printf("{\"backend\":\"");
    fh_json_escape(stdout, fh_backend_name(opt->backend));
    printf("\",\"model\":\"");
    fh_json_escape(stdout, model_name);
    printf("\",\"eff_mhz\":%.3f,\"vtcm_bytes\":%u,\"threads_used\":%u,"
           "\"used_hvx\":%u,\"prompts\":[",
           info->eff_mhz, info->vtcm_bytes, threads_report, info->used_hvx);
    for (i = 0u; i < n; i++) {
      const fh_prompt_result_t *r = &results[i];
      size_t tlen = 0u;
      uint8_t *text = fh_tok_decode(tok, r->gen_ids, r->n_gen, &tlen);
      double pre_tps = (r->prefill_ms > 0.0)
                           ? (double)r->n_prompt / (r->prefill_ms / 1000.0)
                           : 0.0;
      double dec_tps = (r->decode_ms > 0.0)
                           ? (double)r->n_gen / (r->decode_ms / 1000.0)
                           : 0.0;
      double wall_per_tok =
          (r->n_gen != 0u) ? r->decode_ms / (double)r->n_gen : 0.0;
      double pure_per_tok = wall_per_tok;
      double overhead = 0.0;
      double l0_cos = 0.0;
      double l0_mae = 0.0;
      double lg_cos = 0.0;
      double lg_mae = 0.0;
      uint32_t nan_inf = 0u;
      int golden_match = -1;
      uint32_t k;
      if (opt->backend == FH_BE_SINGLE || opt->backend == FH_BE_DUAL) {
        uint32_t denom =
            (r->pure_dsp_steps != 0u) ? r->pure_dsp_steps : 1u;
        pure_per_tok = r->pure_dsp_ms / (double)denom;
        overhead = wall_per_tok - pure_per_tok;
        if (overhead < 0.0) overhead = 0.0;
      }
      nan_inf += fh_count_nan_inf(r->layer0, hidden);
      nan_inf += fh_count_nan_inf(r->logits, vocab);
      if (golden != NULL && i < golden->n_prompts) {
        const fh_golden_prompt_t *gp = &golden->prompts[i];
        const float *ga;
        uint32_t bad = 0u;
        if (gp->has_l0 && r->layer0 != NULL &&
            (ga = fh_golden_array(golden, gp->l0_off, gp->l0_count)) !=
                NULL &&
            gp->l0_count == hidden) {
          fh_metrics(r->layer0, ga, hidden, &l0_cos, &l0_mae, &bad);
        }
        if (gp->has_logits && r->logits != NULL &&
            (ga = fh_golden_array(golden, gp->logits_off,
                                  gp->logits_count)) != NULL &&
            gp->logits_count == vocab) {
          fh_metrics(r->logits, ga, vocab, &lg_cos, &lg_mae, &bad);
        }
        if (gp->n_golden_gen != 0u) {
          uint32_t m = (r->n_gen < gp->n_golden_gen) ? r->n_gen
                                                     : gp->n_golden_gen;
          golden_match = 1;
          for (k = 0u; k < m; k++) {
            if (r->gen_ids[k] != gp->golden_gen[k]) golden_match = 0;
          }
        }
      }
      printf("%s{\"prompt_name\":\"", (i != 0u) ? "," : "");
      fh_json_escape(stdout, r->name);
      printf("\",\"prompt_tokens\":%u,\"gen_tokens\":%u,"
             "\"prefill_ms\":%.3f,\"prefill_tok_s\":%.3f,"
             "\"decode_ms\":%.3f,\"decode_tok_s\":%.3f,"
             "\"pure_dsp_ms_per_tok\":%.6f,\"rpc_overhead_ms_per_tok\":%.6f,"
             "\"layer0_cosine\":%.8f,\"layer0_max_abs_err\":%.10g,"
             "\"logits_cosine\":%.8f,\"logits_max_abs_err\":%.10g,"
             "\"nan_inf_count\":%u,\"golden_token_match\":%d,",
             r->n_prompt, r->n_gen, r->prefill_ms, pre_tps, r->decode_ms,
             dec_tps, pure_per_tok, overhead, l0_cos, l0_mae, lg_cos, lg_mae,
             nan_inf, golden_match);
      printf("\"generated_ids\":[");
      for (k = 0u; k < r->n_gen; k++) {
        printf("%s%u", (k != 0u) ? "," : "", r->gen_ids[k]);
      }
      printf("],\"generated_text\":\"");
      if (text != NULL) fh_json_escape_bytes(stdout, text, tlen);
      printf("\"}");
      free(text);
    }
    printf("],\"ok\":%d}\n", ok);
    return;
  }
  printf("backend=%s model=%s eff_mhz=%.1f vtcm_bytes=%u threads=%u "
         "used_hvx=%u ok=%d\n",
         fh_backend_name(opt->backend), model_name, info->eff_mhz,
         info->vtcm_bytes, threads_report, info->used_hvx, ok);
  for (i = 0u; i < n; i++) {
    const fh_prompt_result_t *r = &results[i];
    size_t tlen = 0u;
    uint8_t *text = fh_tok_decode(tok, r->gen_ids, r->n_gen, &tlen);
    printf("[%s] prompt=%u gen=%u prefill=%.2fms decode=%.2fms text: ",
           r->name, r->n_prompt, r->n_gen, r->prefill_ms, r->decode_ms);
    if (text != NULL) (void)fwrite(text, 1u, tlen, stdout);
    printf("\n");
    free(text);
    if (r->rc != 0) printf("[%s] error: %s\n", r->name, r->err);
  }
}

int main(int argc, char **argv) {
  fh_options_t opt;
  fh_golden_t golden;
  fh_golden_t *golden_p = NULL;
  fh4_model_t model;
  fh_tok_t tok;
  fh_prompt_result_t *results = NULL;
  uint32_t n_results = 0u;
  uint32_t *cli_prompt_ids = NULL;
  uint32_t n_cli_prompt = 0u;
  fh_dsp_info_t info;
  int run_rc;
  int ok = 1;
  uint32_t i;
  int argi;
  memset(&opt, 0, sizeof(opt));
  memset(&golden, 0, sizeof(golden));
  memset(&model, 0, sizeof(model));
  memset(&tok, 0, sizeof(tok));
  opt.backend = FH_BE_CPU;
  opt.lib_dir = ".";
  opt.max_tokens = 32u;
  opt.max_seq = 256u;
  opt.threads = 8u;
  opt.dsp_threads = 4u;
  opt.turbo = 1;
  for (argi = 1; argi < argc; argi++) {
    const char *a = argv[argi];
    const char *v = (argi + 1 < argc) ? argv[argi + 1] : NULL;
    if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
      fh_usage(stdout);
      return 0;
    } else if (strcmp(a, "--model") == 0 && v != NULL) {
      opt.model_path = v;
      argi++;
    } else if (strcmp(a, "--tokenizer") == 0 && v != NULL) {
      opt.tok_path = v;
      argi++;
    } else if (strcmp(a, "--golden") == 0 && v != NULL) {
      opt.golden_path = v;
      argi++;
    } else if (strcmp(a, "--lib-dir") == 0 && v != NULL) {
      opt.lib_dir = v;
      argi++;
    } else if (strcmp(a, "--prompt-ids") == 0 && v != NULL) {
      opt.prompt_ids_str = v;
      argi++;
    } else if (strcmp(a, "--backend") == 0 && v != NULL) {
      if (strcmp(v, "cpu") == 0) {
        opt.backend = FH_BE_CPU;
      } else if (strcmp(v, "mock-single-htp") == 0) {
        opt.backend = FH_BE_MOCK_SINGLE;
      } else if (strcmp(v, "mock-dual-htp") == 0) {
        opt.backend = FH_BE_MOCK_DUAL;
      } else if (strcmp(v, "single-htp") == 0) {
        opt.backend = FH_BE_SINGLE;
      } else if (strcmp(v, "dual-htp") == 0) {
        opt.backend = FH_BE_DUAL;
      } else {
        fprintf(stderr, "unknown --backend: %s\n", v);
        fh_usage(stderr);
        return 2;
      }
      argi++;
    } else if (strcmp(a, "--max-tokens") == 0 && v != NULL) {
      if (fh_parse_u32(v, &opt.max_tokens) != 0 || opt.max_tokens == 0u) {
        fprintf(stderr, "bad --max-tokens: %s\n", v);
        return 2;
      }
      argi++;
    } else if (strcmp(a, "--max-seq") == 0 && v != NULL) {
      if (fh_parse_u32(v, &opt.max_seq) != 0 || opt.max_seq == 0u) {
        fprintf(stderr, "bad --max-seq: %s\n", v);
        return 2;
      }
      argi++;
    } else if (strcmp(a, "--threads") == 0 && v != NULL) {
      if (fh_parse_u32(v, &opt.threads) != 0 || opt.threads == 0u ||
          opt.threads > 64u) {
        fprintf(stderr, "bad --threads: %s\n", v);
        return 2;
      }
      argi++;
    } else if (strcmp(a, "--dsp-threads") == 0 && v != NULL) {
      if (fh_parse_u32(v, &opt.dsp_threads) != 0 || opt.dsp_threads == 0u ||
          opt.dsp_threads > 4u) {
        fprintf(stderr, "bad --dsp-threads: %s (must be 1..4)\n", v);
        return 2;
      }
      argi++;
    } else if (strcmp(a, "--no-turbo") == 0) {
      opt.turbo = 0;
    } else if (strcmp(a, "--stream") == 0) {
      opt.stream = 1;
    } else if (strcmp(a, "--json") == 0) {
      opt.json = 1;
    } else if (strcmp(a, "--self-test") == 0) {
      opt.self_test = 1;
    } else {
      fprintf(stderr, "unknown or incomplete option: %s\n", a);
      fh_usage(stderr);
      return 2;
    }
  }
  if (opt.self_test) return fh_self_test(&opt);
  if (opt.golden_path != NULL) {
    if (fh_golden_load(&golden, opt.golden_path) != 0) {
      fprintf(stderr, "failed to load golden file: %s\n", opt.golden_path);
      return 1;
    }
    golden_p = &golden;
    if (opt.model_path == NULL && golden.model_path[0] != '\0') {
      opt.model_path = golden.model_path;
    }
    if (opt.tok_path == NULL && golden.tok_path[0] != '\0') {
      opt.tok_path = golden.tok_path;
    }
  }
  if (opt.model_path == NULL || opt.tok_path == NULL) {
    fprintf(stderr, "--model and --tokenizer are required (or --golden "
                    "with artifact paths, or --self-test)\n");
    fh_usage(stderr);
    return 2;
  }
  if (fh4_load_file(&model, opt.model_path) != 0) {
    fprintf(stderr, "failed to load model: %s\n", opt.model_path);
    return 1;
  }
  if (fh_tok_load_file(&tok, opt.tok_path) != 0) {
    fprintf(stderr, "failed to load tokenizer: %s\n", opt.tok_path);
    free(model.data);
    return 1;
  }
  if (golden_p != NULL) {
    n_results = golden.n_prompts;
    results =
        (fh_prompt_result_t *)calloc(n_results, sizeof(fh_prompt_result_t));
    if (results == NULL) return 1;
    for (i = 0u; i < n_results; i++) {
      (void)snprintf(results[i].name, sizeof(results[i].name), "%.60s",
                     golden.prompts[i].id);
      results[i].prompt_ids = golden.prompts[i].prompt_ids;
      results[i].n_prompt = golden.prompts[i].n_prompt;
      results[i].rc = -1;
    }
  } else if (opt.prompt_ids_str != NULL) {
    if (fh_parse_prompt_ids(opt.prompt_ids_str, &cli_prompt_ids,
                            &n_cli_prompt) != 0) {
      fprintf(stderr, "bad --prompt-ids: %s\n", opt.prompt_ids_str);
      free(tok.data);
      free(model.data);
      return 2;
    }
    n_results = 1u;
    results = (fh_prompt_result_t *)calloc(1u, sizeof(fh_prompt_result_t));
    if (results == NULL) return 1;
    (void)snprintf(results[0].name, sizeof(results[0].name), "prompt0");
    results[0].prompt_ids = cli_prompt_ids;
    results[0].n_prompt = n_cli_prompt;
    results[0].rc = -1;
  } else {
    fprintf(stderr, "either --prompt-ids or --golden is required\n");
    free(tok.data);
    free(model.data);
    return 2;
  }
  for (i = 0u; i < n_results; i++) {
    if (results[i].n_prompt + opt.max_tokens > opt.max_seq) {
      fprintf(stderr,
              "prompt %u (%u tokens) + max-tokens %u exceeds max-seq %u\n",
              i, results[i].n_prompt, opt.max_tokens, opt.max_seq);
      return 2;
    }
  }
  run_rc = fh_run_backend(&opt, &model, &tok, results, n_results,
                          (golden_p != NULL) ? 1 : 0, 0, &info);
  for (i = 0u; i < n_results; i++) {
    if (results[i].rc != 0) ok = 0;
    if (fh_count_nan_inf(results[i].layer0, model.hdr.hidden_size) != 0u) {
      ok = 0;
    }
    if (fh_count_nan_inf(results[i].logits, model.hdr.vocab_size) != 0u) {
      ok = 0;
    }
  }
  if (run_rc != 0) ok = 0;
  fh_emit_report(&opt, opt.model_path, &info, &tok, golden_p, results,
                 n_results, model.hdr.hidden_size, model.hdr.vocab_size, ok);
  for (i = 0u; i < n_results; i++) fh_result_free(&results[i]);
  free(results);
  free(cli_prompt_ids);
  if (golden_p != NULL) {
    for (i = 0u; i < golden.n_prompts; i++) {
      free(golden.prompts[i].prompt_ids);
      free(golden.prompts[i].golden_gen);
    }
    free(golden.json);
    free(golden.bin);
  }
  free(tok.data);
  free(model.data);
  return ok ? 0 : 1;
}
