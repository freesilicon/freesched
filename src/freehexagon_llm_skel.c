/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * freehexagon_llm_skel.c - Phase 4A Clean-Room End-to-End 4-bit Qwen3
 * LLM skeleton for Qualcomm Dragonwing IQ-9075 (Hexagon v73, HVX 128B).
 *
 * One translation unit, two targets:
 *   1. Freestanding Hexagon v73 HVX 128B shared object (zero libc, zero
 *      libgcc helpers, zero Qualcomm ML SDK).  Only verified weak symbols
 *      from the unsigned FastRPC DSP runtime are referenced; there is deliberately
 *      no qurt_hmx_* reference anywhere in this file.
 *   2. Host C11 object (!__hexagon__) with two independent virtual DSP
 *      instances (handle 1 = rank 0 / cdsp0, handle 2 = rank 1 / cdsp1)
 *      bound via fh_llm_mock_bind_ptrs, executing the exact same scalar
 *      math so --backend mock-single-htp / mock-dual-htp verify the full
 *      transformer offline on macOS/Linux.
 *
 * Determinism contract (identical on CPU runner, host mock, and DSP):
 * W4A8 group-128 activation quantization, per-group float accumulation in
 * ascending block order, sequential RMSNorm sums, per-head attention with
 * ascending-t softmax/V sums, and lowest-index argmax tie-breaking.
 */

#include "freehexagon_llm_abi.h"

#include <stddef.h>
#include <stdint.h>
#if !defined(__hexagon__)
#include <math.h>
#include <stdlib.h>
#endif

/* ------------------------------------------------------------------------- */
/* Tiny local memory helpers (zero libc dependency)                          */
/* ------------------------------------------------------------------------- */

static void fh_memset(void *dst, int value, uint32_t n) {
  uint8_t *d = (uint8_t *)dst;
  uint32_t i;
  for (i = 0u; i < n; i++) d[i] = (uint8_t)value;
}

static void fh_memcpy(void *dst, const void *src, uint32_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  uint32_t i;
  for (i = 0u; i < n; i++) d[i] = s[i];
}

#if defined(__hexagon__)
__attribute__((visibility("hidden"))) void *memset(void *dst, int value,
                                                   size_t n) {
  fh_memset(dst, value, (uint32_t)n);
  return dst;
}
__attribute__((visibility("hidden"))) void *memcpy(void *dst, const void *src,
                                                   size_t n) {
  fh_memcpy(dst, src, (uint32_t)n);
  return dst;
}
__attribute__((visibility("hidden"))) void *memmove(void *dst, const void *src,
                                                    size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  size_t i;
  if (d == s) return dst;
  if (d < s) {
    for (i = 0u; i < n; i++) d[i] = s[i];
  } else {
    for (i = n; i > 0u; i--) d[i - 1u] = s[i - 1u];
  }
  return dst;
}
#endif

/* Byte-wise float store: safe for any FastRPC output-buffer alignment. */
static void fh_store_f32(uint8_t *dst, float v) {
  uint32_t u;
  fh_memcpy(&u, &v, 4u);
  dst[0] = (uint8_t)(u & 0xFFu);
  dst[1] = (uint8_t)((u >> 8) & 0xFFu);
  dst[2] = (uint8_t)((u >> 16) & 0xFFu);
  dst[3] = (uint8_t)((u >> 24) & 0xFFu);
}

static float fh_float_from_bits(uint32_t u) {
  float f;
  fh_memcpy(&f, &u, 4u);
  return f;
}

#if defined(__hexagon__)
static uint32_t fh_bits_from_float(float f) {
  uint32_t u;
  fh_memcpy(&u, &f, 4u);
  return u;
}

/* Local float division so the freestanding .so needs no compiler runtime:
 * Newton-Raphson reciprocal (multiplies/subtracts only) plus one residual
 * correction.  Denominators at every call site are finite and positive;
 * zero/inf signs are still handled for completeness. */
__attribute__((visibility("hidden"))) float __hexagon_divsf3(float a,
                                                               float b) {
  uint32_t ab = fh_bits_from_float(a);
  uint32_t bb = fh_bits_from_float(b);
  uint32_t sign = (ab ^ bb) & 0x80000000u;
  float aa = fh_float_from_bits(ab & 0x7FFFFFFFu);
  float ba = fh_float_from_bits(bb & 0x7FFFFFFFu);
  uint32_t exp_b = (bb >> 23) & 0xFFu;
  float y;
  float r;
  int i;
  if (ba == 0.0f) {
    if (aa == 0.0f) return fh_float_from_bits(0x7FC00000u);
    return fh_float_from_bits(sign | 0x7F800000u);
  }
  if (aa == 0.0f) return fh_float_from_bits(sign);
  if (exp_b == 0u) exp_b = 1u; /* subnormal denominator: scale approx */
  if (exp_b > 253u) return fh_float_from_bits(sign);
  y = fh_float_from_bits((253u - exp_b) << 23); /* ba*y in [0.5, 1) */
  for (i = 0; i < 6; i++) y = y * (2.0f - ba * y);
  r = aa * y;
  r = r + (aa - r * ba) * y;
  if (sign != 0u) r = -r;
  return r;
}
#endif

/* ------------------------------------------------------------------------- */
/* Software integer division (no __hexagon_*div* helpers in .dynsym)         */
/* ------------------------------------------------------------------------- */

static uint64_t fh_div_u64_u32(uint64_t num, uint32_t den) {
  uint64_t q = 0u;
  uint64_t r = 0u;
  int i;
  if (den == 0u) return 0u;
  for (i = 63; i >= 0; i--) {
    r = (r << 1) | ((num >> i) & 1u);
    if (r >= (uint64_t)den) {
      r -= (uint64_t)den;
      q |= (uint64_t)1u << i;
    }
  }
  return q;
}

static uint32_t fh_div_u32(uint32_t a, uint32_t b) {
  uint32_t q = 0u;
  uint32_t r = 0u;
  int i;
  if (b == 0u) return 0u;
  for (i = 31; i >= 0; i--) {
    r = (r << 1) | ((a >> i) & 1u);
    if (r >= b) {
      r -= b;
      q |= (1u << i);
    }
  }
  return q;
}

static uint32_t fh_mod_u32(uint32_t a, uint32_t b) {
  if (b == 0u) return 0u;
  return a - fh_div_u32(a, b) * b;
}

/* ------------------------------------------------------------------------- */
/* Timers: c31:30 UTIMER (19.2 MHz) and c15:14 UPCYCLE (emulated on host)    */
/* ------------------------------------------------------------------------- */

static uint64_t fh_read_utimer(void) {
#if defined(__hexagon__)
  uint64_t c;
  __asm__ volatile("%0 = c31:30" : "=r"(c));
  return c;
#else
  static volatile uint64_t fh_fake_utimer;
  return __sync_add_and_fetch((uint64_t *)&fh_fake_utimer, 1000003ull);
#endif
}

static uint64_t fh_read_upcycle(void) {
#if defined(__hexagon__)
  uint64_t v;
  __asm__ volatile("%0 = c15:14" : "=r"(v));
  return v;
#else
  return fh_read_utimer() * 50u;
#endif
}

/* ------------------------------------------------------------------------- */
/* Freestanding float math fallbacks + weak libm dispatch                    */
/* ------------------------------------------------------------------------- */

static float fh_fabsf(float x) { return (x < 0.0f) ? -x : x; }

static float fh_sqrtf_fallback(float x) {
  float y;
  int i;
  if (!(x > 0.0f)) return 0.0f;
  y = (x >= 1.0f) ? x : 1.0f;
  for (i = 0; i < 40; i++) y = 0.5f * (y + x / y); /* Newton-Raphson */
  return y;
}

static float fh_expf_fallback(float x) {
  /* Range reduction x = k*ln2 + r, |r| <= ln2/2, then a 6th-order
   * polynomial for exp(r) and an exact power-of-two bit scale. */
  float kf;
  float r;
  float p;
  int32_t k;
  if (x < -87.0f) return 0.0f;
  if (x > 88.0f) return fh_float_from_bits(0x7F800000u); /* +inf */
  kf = x * 1.4426950408889634f;
  k = (int32_t)(kf >= 0.0f ? (kf + 0.5f) : (kf - 0.5f));
  r = x - (float)k * 0.6931471805599453f;
  p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716337204f +
        r * (0.0416666679084301f + r * (0.008333333767950535f +
        r * 0.0013888889225125313f)))));
  if (k < -126) return 0.0f;
  if (k > 127) return fh_float_from_bits(0x7F800000u);
  return p * fh_float_from_bits((uint32_t)(k + 127) << 23);
}

#if defined(__hexagon__)
extern float sqrtf(float x) __attribute__((weak));
static float fh_sqrtf(float x) {
  if (sqrtf != NULL) return sqrtf(x);
  return fh_sqrtf_fallback(x);
}
/* Always use the freestanding polynomial expf on Hexagon: avoids any host
 * shell libm overflow quirks on large SwiGLU/softmax arguments. */
static float fh_expf(float x) {
  return fh_expf_fallback(x);
}
#else
static float fh_sqrtf(float x) {
  if (0) return fh_sqrtf_fallback(x); /* keep fallback referenced on host */
  return sqrtf(x);
}
static float fh_expf(float x) {
  if (0) return fh_expf_fallback(x);
  return expf(x);
}
#endif

/* ------------------------------------------------------------------------- */
/* Weak QuRT/HAP/CRM/pthread/barrier symbols (Hexagon only).  This is the   */
/* complete verified allow-list; no other external symbol is referenced.    */
/* ------------------------------------------------------------------------- */

#if defined(__hexagon__)
typedef struct __attribute__((aligned(8))) {
  uint8_t raw[160];
} fh_compute_res_attr_t;

typedef struct __attribute__((aligned(8))) {
  uint32_t raw[8]; /* 12-byte QuRT barrier ABI, padded to 32 B */
} fh_qurt_barrier_t;

typedef uint32_t fh_dsp_pthread_t;

extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern int qurt_hvx_get_units(void) __attribute__((weak));
extern int HAP_query_total_VTCM(uint32_t *page_size, uint32_t *page_count)
    __attribute__((weak));
extern int HAP_power_set(void *context, void *request) __attribute__((weak));
extern int HAP_power_destroy_client(void *context) __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param(fh_compute_res_attr_t *attr,
                                                uint32_t size,
                                                uint8_t single_page)
    __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(fh_compute_res_attr_t *attr,
                                                   uint32_t size,
                                                   uint32_t min_size,
                                                   uint32_t min_page_size)
    __attribute__((weak));
extern int compute_resource_attr_set_hmx_param(fh_compute_res_attr_t *attr,
                                               uint8_t hmx_required)
    __attribute__((weak));
extern uint32_t compute_resource_acquire(fh_compute_res_attr_t *attr,
                                         uint32_t timeout_us)
    __attribute__((weak));
extern int compute_resource_attr_get_vtcm_ptr_v2(fh_compute_res_attr_t *attr,
                                                 void **vtcm_ptr,
                                                 uint32_t *vtcm_size)
    __attribute__((weak));
extern int compute_resource_release(uint32_t context_id)
    __attribute__((weak));
extern int pthread_create(fh_dsp_pthread_t *tid, const void *attr,
                          void *(*start_routine)(void *), void *arg)
    __attribute__((weak));
extern int pthread_join(fh_dsp_pthread_t tid, void **retval)
    __attribute__((weak));
extern int qurt_barrier_init(fh_qurt_barrier_t *barrier, uint32_t count)
    __attribute__((weak));
extern int qurt_barrier_wait(fh_qurt_barrier_t *barrier)
    __attribute__((weak));
extern int qurt_barrier_destroy(fh_qurt_barrier_t *barrier)
    __attribute__((weak));
#endif

static uint32_t fh_sym_flags(void) {
#if defined(__hexagon__)
  uint32_t f = 0u;
  if (qurt_hvx_lock != NULL) f |= FH_LLM_SYM_HVX_LOCK;
  if (qurt_hvx_unlock != NULL) f |= FH_LLM_SYM_HVX_UNLOCK;
  if (qurt_hvx_get_units != NULL) f |= FH_LLM_SYM_HVX_GET_UNITS;
  if (HAP_query_total_VTCM != NULL) f |= FH_LLM_SYM_HAP_VTCM;
  if (HAP_power_set != NULL) f |= FH_LLM_SYM_HAP_POWER;
  if (compute_resource_attr_init != NULL && compute_resource_acquire != NULL &&
      compute_resource_release != NULL) {
    f |= FH_LLM_SYM_CRM;
  }
  if (pthread_create != NULL && pthread_join != NULL) f |= FH_LLM_SYM_PTHREAD;
  if (qurt_barrier_init != NULL && qurt_barrier_wait != NULL &&
      qurt_barrier_destroy != NULL) {
    f |= FH_LLM_SYM_BARRIER;
  }
  if (sqrtf != NULL) f |= FH_LLM_SYM_MATH;
  return f;
#else
  return 0u;
#endif
}

static uint32_t fh_hvx_units_raw(void) {
#if defined(__hexagon__)
  if (qurt_hvx_get_units != NULL) return (uint32_t)qurt_hvx_get_units();
#endif
  return 0u;
}

/* ------------------------------------------------------------------------- */
/* Per-instance state (host mock: 2 virtual DSPs; Hexagon: instance 0)       */
/* ------------------------------------------------------------------------- */

#define FH_JOB_GEMV 1u
#define FH_JOB_ATTN 2u
#define FH_JOB_SWIGLU 3u
#define FH_JOB_LMHEAD 4u

typedef struct fh_inst fh_inst_t;

typedef struct {
  uint32_t kind;
  uint32_t n_items;
  uint32_t layer;
  uint32_t pos;
  uint32_t group; /* GQA group for ATTN */
  float attn_scale;
  const fh_dsp_tensor_ref_t *tensor; /* GEMV / LMHEAD */
  const int8_t *x_q;
  const float *x_scale;
  float *out; /* GEMV aligned scratch out */
  uint8_t *logits_bytes; /* LMHEAD optional bytewise logits (or NULL) */
  float best_val[FH_LLM_MAX_DSP_THREADS];
  uint32_t best_idx[FH_LLM_MAX_DSP_THREADS];
  uint32_t best_valid[FH_LLM_MAX_DSP_THREADS];
} fh_job_t;

typedef struct {
  fh_inst_t *inst;
  uint32_t tid;
  uint32_t use_hvx;
} fh_worker_arg_t;

struct fh_inst {
  uint8_t *slabs[FH_LLM_MAX_SLABS];
  uint32_t slab_bytes[FH_LLM_MAX_SLABS];
  uint8_t *ws;
  uint32_t ws_bytes;
  uint32_t rope_cos_off;
  uint32_t rope_sin_off;
  uint32_t k_cache_off;
  uint32_t v_cache_off;
  uint32_t scratch_off;
  uint32_t scratch_bytes;
  const fh_dsp_model_table_t *tab;
  fh_scratch_layout_t sl;
  uint32_t bound;
  uint32_t inited;
  uint32_t num_threads;
  uint32_t vtcm_bytes;
  uint32_t eff_mhz_x1000;
  uint32_t run_hvx; /* caller-thread HVX availability for current RPC */
  uint32_t caller_locked;
  int32_t hvx_lock_rc;
  fh_job_t job;
#if defined(__hexagon__)
  fh_qurt_barrier_t bar_start;
  fh_qurt_barrier_t bar_done;
  fh_dsp_pthread_t tids[3];
  fh_worker_arg_t wargs[3];
  uint32_t pool_spawned;
  uint32_t pool_active;
  volatile uint32_t pool_exit;
#endif
};

static fh_inst_t g_inst[2];

#if defined(__hexagon__)
static int g_pwr_ctx = 1;
static uint32_t g_vtcm_ctx_id = 0u;
static void *g_vtcm_ptr = NULL;
static uint32_t g_vtcm_size = 0u;
#else
static void *g_mock_slabs[2][FH_LLM_MAX_SLABS];
static void *g_mock_ws[2];
#endif

#if !defined(__hexagon__)
void fh_llm_mock_bind_ptrs(uint64_t handle, void *const slabs[4],
                           void *workspace) {
  uint32_t idx = (handle == 2ull) ? 1u : 0u;
  uint32_t i;
  for (i = 0u; i < FH_LLM_MAX_SLABS; i++) {
    g_mock_slabs[idx][i] = (slabs != NULL) ? slabs[i] : NULL;
  }
  g_mock_ws[idx] = workspace;
}
#endif

static float *fh_scratch_f32(fh_inst_t *in, uint32_t off) {
  return (float *)(in->ws + in->scratch_off + off);
}
static int8_t *fh_scratch_i8(fh_inst_t *in, uint32_t off) {
  return (int8_t *)(in->ws + in->scratch_off + off);
}
static const uint8_t *fh_tensor_qdata(fh_inst_t *in,
                                      const fh_dsp_tensor_ref_t *t) {
  if (t->slab_idx >= FH_LLM_MAX_SLABS) return NULL;
  if (in->slabs[t->slab_idx] == NULL) return NULL;
  return in->slabs[t->slab_idx] + t->qdata_off;
}
static const float *fh_tensor_scales(fh_inst_t *in,
                                     const fh_dsp_tensor_ref_t *t) {
  if (t->slab_idx >= FH_LLM_MAX_SLABS) return NULL;
  if (in->slabs[t->slab_idx] == NULL) return NULL;
  return (const float *)(in->slabs[t->slab_idx] + t->scales_off);
}
static const float *fh_tensor_f32(fh_inst_t *in,
                                  const fh_dsp_tensor_ref_t *t) {
  return (const float *)fh_tensor_qdata(in, t);
}

/* ------------------------------------------------------------------------- */
/* Exact W4A8 group-128 activation quantization                              */
/* ------------------------------------------------------------------------- */

static void fh_quantize_act(const float *x, uint32_t cols, int8_t *x_q,
                            float *x_scale) {
  uint32_t ngroups = cols >> 7;
  uint32_t g;
  uint32_t j;
  for (g = 0u; g < ngroups; g++) {
    const float *xg = x + (g << 7);
    int8_t *qg = x_q + (g << 7);
    float amax = 0.0f;
    float inv = 0.0f;
    for (j = 0u; j < 128u; j++) {
      float a = fh_fabsf(xg[j]);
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

/* Scalar GEMV row: exact int32 group dots, ascending-block float order. */
static float fh_gemv_row_scalar(const fh_dsp_tensor_ref_t *t,
                                const uint8_t *packed_row,
                                const float *scales_row, const int8_t *x_q,
                                const float *x_scale) {
  uint32_t nblocks = t->cols >> 8;
  uint32_t blk;
  uint32_t j;
  float acc = 0.0f;
  for (blk = 0u; blk < nblocks; blk++) {
    const uint8_t *pb = packed_row + (blk << 7);
    const int8_t *a_lo = x_q + (blk << 8);
    const int8_t *a_hi = a_lo + 128u;
    int32_t s_lo = 0;
    int32_t s_hi = 0;
    for (j = 0u; j < 128u; j++) {
      uint8_t byte = pb[j];
      s_lo += (int32_t)t->codebook[byte & 0x0Fu] * (int32_t)a_lo[j];
      s_hi += (int32_t)t->codebook[(byte >> 4) & 0x0Fu] * (int32_t)a_hi[j];
    }
    acc += (float)s_lo * (scales_row[2u * blk] * x_scale[2u * blk]);
    acc += (float)s_hi * (scales_row[2u * blk + 1u] * x_scale[2u * blk + 1u]);
  }
  return acc;
}

/* ------------------------------------------------------------------------- */
/* HVX 128B Q4G128 vlut32 + vrmpy row (Hexagon only)                         */
/* ------------------------------------------------------------------------- */

#if defined(__hexagon__) && defined(__HVX__)
#define FH_HAVE_HVX_KERNEL 1
typedef int HVX_Vector __attribute__((__vector_size__(128), __aligned__(128)));
typedef int HVX_Vector_U __attribute__((__vector_size__(128), __aligned__(1)));

static inline void fh_l2fetch(const void *p, uint32_t width, uint32_t height,
                              uint32_t stride) {
  if (width == 0u || height == 0u || width > 65535u || height > 65535u ||
      stride > 65535u) {
    return;
  }
  {
    uint64_t desc = ((uint64_t)stride << 32) | ((uint64_t)width << 16) |
                    (uint64_t)height;
    __builtin_HEXAGON_Y5_l2fetch((void *)(uintptr_t)p, desc);
  }
}

static HVX_Vector fh_hvx_loadu(const uint8_t *p) {
  return (HVX_Vector)(*(const HVX_Vector_U *)p);
}

static inline HVX_Vector fh_hvx_loada(const uint8_t *p) {
  return *(const HVX_Vector *)(const void *)p;
}

static inline int32_t fh_hvx_hsum_w(HVX_Vector v) {
  v = __builtin_HEXAGON_V6_vaddw_128B(v, __builtin_HEXAGON_V6_vror_128B(v, 64));
  v = __builtin_HEXAGON_V6_vaddw_128B(v, __builtin_HEXAGON_V6_vror_128B(v, 32));
  v = __builtin_HEXAGON_V6_vaddw_128B(v, __builtin_HEXAGON_V6_vror_128B(v, 16));
  v = __builtin_HEXAGON_V6_vaddw_128B(v, __builtin_HEXAGON_V6_vror_128B(v, 8));
  v = __builtin_HEXAGON_V6_vaddw_128B(v, __builtin_HEXAGON_V6_vror_128B(v, 4));
  return (int32_t)__builtin_HEXAGON_V6_extractw_128B(v, 0);
}

/* Interleaved 4-wide horizontal word sum: keeps Hexagon v73 dual HVX vector
 * pipelines saturated while producing bit-exact int32 lane sums. */
static inline void fh_hvx_hsum4_w(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2,
                                  HVX_Vector v3, int32_t *s0, int32_t *s1,
                                  int32_t *s2, int32_t *s3) {
#define FH_HSUM4_STEP(sh)                                                      \
  do {                                                                         \
    v0 = __builtin_HEXAGON_V6_vaddw_128B(                                      \
        v0, __builtin_HEXAGON_V6_vror_128B(v0, (sh)));                         \
    v1 = __builtin_HEXAGON_V6_vaddw_128B(                                      \
        v1, __builtin_HEXAGON_V6_vror_128B(v1, (sh)));                         \
    v2 = __builtin_HEXAGON_V6_vaddw_128B(                                      \
        v2, __builtin_HEXAGON_V6_vror_128B(v2, (sh)));                         \
    v3 = __builtin_HEXAGON_V6_vaddw_128B(                                      \
        v3, __builtin_HEXAGON_V6_vror_128B(v3, (sh)));                         \
  } while (0)
  FH_HSUM4_STEP(64);
  FH_HSUM4_STEP(32);
  FH_HSUM4_STEP(16);
  FH_HSUM4_STEP(8);
  FH_HSUM4_STEP(4);
#undef FH_HSUM4_STEP
  *s0 = (int32_t)__builtin_HEXAGON_V6_extractw_128B(v0, 0);
  *s1 = (int32_t)__builtin_HEXAGON_V6_extractw_128B(v1, 0);
  *s2 = (int32_t)__builtin_HEXAGON_V6_extractw_128B(v2, 0);
  *s3 = (int32_t)__builtin_HEXAGON_V6_extractw_128B(v3, 0);
}

static float fh_gemv_row_hvx(const fh_dsp_tensor_ref_t *t,
                             const uint8_t *packed_row,
                             const float *scales_row, const int8_t *x_q,
                             const float *x_scale, HVX_Vector vlut,
                             HVX_Vector vmask) {
  uint32_t nblocks = t->cols >> 8;
  uint32_t blk;
  float acc = 0.0f;
  for (blk = 0u; blk < nblocks; blk++) {
    HVX_Vector vpack = fh_hvx_loadu(packed_row + (blk << 7));
    HVX_Vector vlo = __builtin_HEXAGON_V6_vand_128B(vpack, vmask);
    HVX_Vector vhi = __builtin_HEXAGON_V6_vand_128B(
        __builtin_HEXAGON_V6_vlsrw_128B(vpack, 4), vmask);
    HVX_Vector vw_lo = __builtin_HEXAGON_V6_vlutvvb_128B(vlo, vlut, 0);
    HVX_Vector vw_hi = __builtin_HEXAGON_V6_vlutvvb_128B(vhi, vlut, 0);
    HVX_Vector va_lo = fh_hvx_loadu((const uint8_t *)(x_q + (blk << 8)));
    HVX_Vector va_hi =
        fh_hvx_loadu((const uint8_t *)(x_q + (blk << 8) + 128u));
    HVX_Vector vdot_lo = __builtin_HEXAGON_V6_vrmpybv_128B(vw_lo, va_lo);
    HVX_Vector vdot_hi = __builtin_HEXAGON_V6_vrmpybv_128B(vw_hi, va_hi);
    int32_t s_lo = fh_hvx_hsum_w(vdot_lo);
    int32_t s_hi = fh_hvx_hsum_w(vdot_hi);
    acc += (float)s_lo * (scales_row[2u * blk] * x_scale[2u * blk]);
    acc += (float)s_hi * (scales_row[2u * blk + 1u] * x_scale[2u * blk + 1u]);
  }
  return acc;
}

static inline float fh_gemv_row_hvx_aligned(uint32_t nblocks,
                                            const uint8_t *packed_row,
                                            const float *scales_row,
                                            const int8_t *x_q,
                                            const float *x_scale,
                                            HVX_Vector vlut,
                                            HVX_Vector vmask) {
  uint32_t blk;
  float acc = 0.0f;
  for (blk = 0u; blk < nblocks; blk++) {
    HVX_Vector vpack = fh_hvx_loada(packed_row + (blk << 7));
    HVX_Vector vlo = __builtin_HEXAGON_V6_vand_128B(vpack, vmask);
    HVX_Vector vhi = __builtin_HEXAGON_V6_vand_128B(
        __builtin_HEXAGON_V6_vlsrw_128B(vpack, 4), vmask);
    HVX_Vector vw_lo = __builtin_HEXAGON_V6_vlutvvb_128B(vlo, vlut, 0);
    HVX_Vector vw_hi = __builtin_HEXAGON_V6_vlutvvb_128B(vhi, vlut, 0);
    HVX_Vector va_lo = fh_hvx_loada((const uint8_t *)(x_q + (blk << 8)));
    HVX_Vector va_hi =
        fh_hvx_loada((const uint8_t *)(x_q + (blk << 8) + 128u));
    HVX_Vector vdot_lo = __builtin_HEXAGON_V6_vrmpybv_128B(vw_lo, va_lo);
    HVX_Vector vdot_hi = __builtin_HEXAGON_V6_vrmpybv_128B(vw_hi, va_hi);
    int32_t s_lo = fh_hvx_hsum_w(vdot_lo);
    int32_t s_hi = fh_hvx_hsum_w(vdot_hi);
    acc += (float)s_lo * (scales_row[2u * blk] * x_scale[2u * blk]);
    acc += (float)s_hi * (scales_row[2u * blk + 1u] * x_scale[2u * blk + 1u]);
  }
  return acc;
}

/* 2-row aligned HVX GEMV: shares VTCM activation loads across 2 rows and
 * interleaves 4 independent horizontal reductions per 256-col block. */
static inline void fh_gemv_2rows_hvx_aligned(
    uint32_t nblocks, const uint8_t *prow0, const uint8_t *prow1,
    const float *srow0, const float *srow1, const int8_t *x_q,
    const float *x_scale, HVX_Vector vlut, HVX_Vector vmask, float *out0,
    float *out1) {
  uint32_t blk;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (blk = 0u; blk < nblocks; blk++) {
    HVX_Vector va_lo = fh_hvx_loada((const uint8_t *)(x_q + (blk << 8)));
    HVX_Vector va_hi =
        fh_hvx_loada((const uint8_t *)(x_q + (blk << 8) + 128u));
    HVX_Vector vp0 = fh_hvx_loada(prow0 + (blk << 7));
    HVX_Vector vp1 = fh_hvx_loada(prow1 + (blk << 7));
    HVX_Vector v0_lo = __builtin_HEXAGON_V6_vlutvvb_128B(
        __builtin_HEXAGON_V6_vand_128B(vp0, vmask), vlut, 0);
    HVX_Vector v0_hi = __builtin_HEXAGON_V6_vlutvvb_128B(
        __builtin_HEXAGON_V6_vand_128B(
            __builtin_HEXAGON_V6_vlsrw_128B(vp0, 4), vmask),
        vlut, 0);
    HVX_Vector v1_lo = __builtin_HEXAGON_V6_vlutvvb_128B(
        __builtin_HEXAGON_V6_vand_128B(vp1, vmask), vlut, 0);
    HVX_Vector v1_hi = __builtin_HEXAGON_V6_vlutvvb_128B(
        __builtin_HEXAGON_V6_vand_128B(
            __builtin_HEXAGON_V6_vlsrw_128B(vp1, 4), vmask),
        vlut, 0);
    HVX_Vector d0_lo = __builtin_HEXAGON_V6_vrmpybv_128B(v0_lo, va_lo);
    HVX_Vector d0_hi = __builtin_HEXAGON_V6_vrmpybv_128B(v0_hi, va_hi);
    HVX_Vector d1_lo = __builtin_HEXAGON_V6_vrmpybv_128B(v1_lo, va_lo);
    HVX_Vector d1_hi = __builtin_HEXAGON_V6_vrmpybv_128B(v1_hi, va_hi);
    int32_t s0_lo;
    int32_t s0_hi;
    int32_t s1_lo;
    int32_t s1_hi;
    float xs0 = x_scale[2u * blk];
    float xs1 = x_scale[2u * blk + 1u];
    fh_hvx_hsum4_w(d0_lo, d0_hi, d1_lo, d1_hi, &s0_lo, &s0_hi, &s1_lo, &s1_hi);
    acc0 += (float)s0_lo * (srow0[2u * blk] * xs0);
    acc0 += (float)s0_hi * (srow0[2u * blk + 1u] * xs1);
    acc1 += (float)s1_lo * (srow1[2u * blk] * xs0);
    acc1 += (float)s1_hi * (srow1[2u * blk + 1u] * xs1);
  }
  *out0 = acc0;
  *out1 = acc1;
}
#else
#define FH_HAVE_HVX_KERNEL 0
#endif

/* Balanced contiguous slice [start, end) of n items for thread tid. */
static void fh_slice_range(uint32_t n, uint32_t nthreads, uint32_t tid,
                           uint32_t *start, uint32_t *end) {
  uint32_t base;
  uint32_t rem;
  uint32_t s;
  if (nthreads == 0u) nthreads = 1u;
  base = fh_div_u32(n, nthreads);
  rem = fh_mod_u32(n, nthreads);
  if (tid < rem) {
    s = tid * (base + 1u);
    *start = s;
    *end = s + base + 1u;
  } else {
    s = rem * (base + 1u) + (tid - rem) * base;
    *start = s;
    *end = s + base;
  }
  if (*end > n) *end = n;
  if (*start > *end) *start = *end;
}

/* ------------------------------------------------------------------------- */
/* Qwen3 primitives: RMSNorm, half-split RoPE                                */
/* ------------------------------------------------------------------------- */

static void fh_rmsnorm(const float *x, const float *w, float *y, uint32_t n,
                       float eps) {
  float ss = 0.0f;
  float inv;
  uint32_t i;
  for (i = 0u; i < n; i++) ss += x[i] * x[i];
  ss = ss / (float)n + eps;
  inv = 1.0f / fh_sqrtf(ss);
  for (i = 0u; i < n; i++) y[i] = x[i] * inv * w[i];
}

static void fh_rope(float *vec, uint32_t heads, uint32_t head_dim,
                    const float *cos_row, const float *sin_row) {
  uint32_t half = head_dim >> 1;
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

/* ------------------------------------------------------------------------- */
/* Parallel slice execution                                                  */
/* ------------------------------------------------------------------------- */

static uint32_t fh_threads_used(fh_inst_t *in);

static void fh_exec_slice(fh_inst_t *in, uint32_t tid, uint32_t use_hvx) {
  fh_job_t *job = &in->job;
  const fh_dsp_model_table_t *tab = in->tab;
  uint32_t nthreads = fh_threads_used(in);
  uint32_t start;
  uint32_t end;
  uint32_t i;
  fh_slice_range(job->n_items, nthreads, tid, &start, &end);
  if (job->kind == FH_JOB_GEMV || job->kind == FH_JOB_LMHEAD) {
    const fh_dsp_tensor_ref_t *t = job->tensor;
    const uint8_t *packed = fh_tensor_qdata(in, t);
    const float *scales = fh_tensor_scales(in, t);
    uint32_t prow_bytes = t->cols >> 1;
    uint32_t srow = t->cols >> 7;
    float best = 0.0f;
    uint32_t best_i = 0u;
    uint32_t have = 0u;
#if FH_HAVE_HVX_KERNEL
    uint8_t lut_bytes[128] __attribute__((__aligned__(128)));
    HVX_Vector vlut = __builtin_HEXAGON_V6_lvsplatw_128B(0);
    HVX_Vector vmask = __builtin_HEXAGON_V6_lvsplatw_128B(0x0F0F0F0F);
    uint32_t aligned_fast = 0u;
    if (use_hvx != 0u) {
      uint32_t h;
      for (h = 0u; h < 64u; h++) {
        lut_bytes[2u * h] = (uint8_t)t->codebook[h & 15u];
        lut_bytes[2u * h + 1u] = (uint8_t)t->codebook[h & 15u];
      }
      vlut = *(HVX_Vector *)lut_bytes;
      if (((((uintptr_t)packed | (uintptr_t)job->x_q) & 127u) == 0u) &&
          ((prow_bytes & 127u) == 0u)) {
        aligned_fast = 1u;
      }
    }
    if (aligned_fast != 0u && start < end) {
      uint32_t nblocks = t->cols >> 8;
      uint32_t pf_rows = (prow_bytes <= 512u) ? 8u : 4u;
      uint32_t n0 = end - start;
      if (n0 > pf_rows) n0 = pf_rows;
      fh_l2fetch(packed + (size_t)start * prow_bytes, prow_bytes, n0,
                 prow_bytes);
      fh_l2fetch(scales + (size_t)start * srow, n0 * srow * 4u, 1u, 0u);
      i = start;
      while (i + 1u < end) {
        const uint8_t *prow0 = packed + (size_t)i * prow_bytes;
        const uint8_t *prow1 = prow0 + prow_bytes;
        const float *srow0 = scales + (size_t)i * srow;
        const float *srow1 = srow0 + srow;
        float v0;
        float v1;
        if (i + pf_rows < end) {
          uint32_t rem = end - (i + pf_rows);
          uint32_t ph = (rem >= 2u) ? 2u : 1u;
          fh_l2fetch(packed + (size_t)(i + pf_rows) * prow_bytes, prow_bytes,
                     ph, prow_bytes);
          if (((i - start) & 7u) == 0u) {
            uint32_t sh = (rem >= 8u) ? 8u : rem;
            fh_l2fetch(scales + (size_t)(i + pf_rows) * srow, sh * srow * 4u,
                       1u, 0u);
          }
        }
        fh_gemv_2rows_hvx_aligned(nblocks, prow0, prow1, srow0, srow1,
                                  job->x_q, job->x_scale, vlut, vmask, &v0,
                                  &v1);
        if (job->kind == FH_JOB_GEMV) {
          job->out[i] = v0;
          job->out[i + 1u] = v1;
        } else {
          if (job->logits_bytes != NULL) {
            fh_store_f32(job->logits_bytes + (size_t)i * 4u, v0);
            fh_store_f32(job->logits_bytes + (size_t)(i + 1u) * 4u, v1);
          }
          if (have == 0u || v0 > best) {
            best = v0;
            best_i = i;
            have = 1u;
          }
          if (v1 > best) {
            best = v1;
            best_i = i + 1u;
          }
        }
        i += 2u;
      }
      if (i < end) {
        const uint8_t *prow = packed + (size_t)i * prow_bytes;
        const float *srow_p = scales + (size_t)i * srow;
        float v = fh_gemv_row_hvx_aligned(nblocks, prow, srow_p, job->x_q,
                                          job->x_scale, vlut, vmask);
        if (job->kind == FH_JOB_GEMV) {
          job->out[i] = v;
        } else {
          if (job->logits_bytes != NULL) {
            fh_store_f32(job->logits_bytes + (size_t)i * 4u, v);
          }
          if (have == 0u || v > best) {
            best = v;
            best_i = i;
            have = 1u;
          }
        }
      }
    } else
#else
    (void)use_hvx;
#endif
    for (i = start; i < end; i++) {
      const uint8_t *prow = packed + (size_t)i * prow_bytes;
      const float *srow_p = scales + (size_t)i * srow;
      float v;
#if FH_HAVE_HVX_KERNEL
      if (use_hvx != 0u) {
        v = fh_gemv_row_hvx(t, prow, srow_p, job->x_q, job->x_scale, vlut,
                            vmask);
      } else {
        v = fh_gemv_row_scalar(t, prow, srow_p, job->x_q, job->x_scale);
      }
#else
      v = fh_gemv_row_scalar(t, prow, srow_p, job->x_q, job->x_scale);
#endif
      if (job->kind == FH_JOB_GEMV) {
        job->out[i] = v;
      } else {
        if (job->logits_bytes != NULL) {
          fh_store_f32(job->logits_bytes + (size_t)i * 4u, v);
        }
        if (have == 0u || v > best) {
          best = v;
          best_i = i;
          have = 1u;
        }
      }
    }
    if (job->kind == FH_JOB_LMHEAD && tid < FH_LLM_MAX_DSP_THREADS) {
      job->best_val[tid] = best;
      job->best_idx[tid] = best_i;
      job->best_valid[tid] = have;
    }
    return;
  }
  if (job->kind == FH_JOB_SWIGLU) {
    float *gate = fh_scratch_f32(in, in->sl.gate_off);
    float *up = fh_scratch_f32(in, in->sl.up_off);
    for (i = start; i < end; i++) {
      float g = gate[i];
      float s;
      if (g < -20.0f) {
        s = 0.0f;
      } else if (g > 20.0f) {
        s = g;
      } else {
        s = g / (1.0f + fh_expf(-g));
      }
      gate[i] = s * up[i];
    }
    return;
  }
  if (job->kind == FH_JOB_ATTN) {
    float *q = fh_scratch_f32(in, in->sl.q_off);
    float *attn = fh_scratch_f32(in, in->sl.attn_out_off);
    float *scores_base = fh_scratch_f32(in, in->sl.scores_off);
    const float *kcache = (const float *)(in->ws + in->k_cache_off);
    const float *vcache = (const float *)(in->ws + in->v_cache_off);
    uint32_t hd = tab->head_dim;
    uint32_t kvn = tab->num_kv_heads_local;
    uint32_t max_seq = tab->max_seq_len;
    uint32_t h;
    for (h = start; h < end; h++) {
      uint32_t kv_h = fh_div_u32(h, job->group);
      const float *qh = q + h * hd;
      float *scores = scores_base + (size_t)h * max_seq;
      float *oh = attn + h * hd;
      float max_s;
      float sum = 0.0f;
      uint32_t t;
      uint32_t d;
      for (t = 0u; t <= job->pos; t++) {
        const float *kt = kcache +
            (((size_t)job->layer * max_seq + t) * kvn + kv_h) * hd;
        float dot = 0.0f;
        for (d = 0u; d < hd; d++) dot += qh[d] * kt[d];
        scores[t] = dot * job->attn_scale;
      }
      max_s = scores[0];
      for (t = 1u; t <= job->pos; t++) {
        if (scores[t] > max_s) max_s = scores[t];
      }
      for (t = 0u; t <= job->pos; t++) {
        scores[t] = fh_expf(scores[t] - max_s);
        sum += scores[t];
      }
      for (t = 0u; t <= job->pos; t++) scores[t] = scores[t] / sum;
      for (d = 0u; d < hd; d++) oh[d] = 0.0f;
      for (t = 0u; t <= job->pos; t++) {
        const float *vt = vcache +
            (((size_t)job->layer * max_seq + t) * kvn + kv_h) * hd;
        float p = scores[t];
        for (d = 0u; d < hd; d++) oh[d] += p * vt[d];
      }
    }
    return;
  }
}

#if defined(__hexagon__)
static void *fh_pool_worker(void *arg) {
  fh_worker_arg_t *wa = (fh_worker_arg_t *)arg;
  fh_inst_t *in = wa->inst;
  int locked = 0;
  wa->use_hvx = 0u;
#if FH_HAVE_HVX_KERNEL
  if (qurt_hvx_lock != NULL) {
    if (qurt_hvx_lock(FH_QURT_HVX_MODE_128B) == 0) {
      locked = 1;
      wa->use_hvx = 1u;
    }
  } else {
    wa->use_hvx = 1u;
  }
#endif
  for (;;) {
    (void)qurt_barrier_wait(&in->bar_start);
    __sync_synchronize();
    if (in->pool_exit != 0u) break;
    fh_exec_slice(in, wa->tid, wa->use_hvx);
    __sync_synchronize();
    (void)qurt_barrier_wait(&in->bar_done);
  }
  if (locked != 0 && qurt_hvx_unlock != NULL) (void)qurt_hvx_unlock();
  return NULL;
}
#endif

static uint32_t fh_threads_used(fh_inst_t *in) {
  if (in->num_threads == 0u) return 1u;
#if defined(__hexagon__)
  if (in->num_threads > 1u && in->pool_active == 0u) return 1u;
#endif
  return in->num_threads;
}

static void fh_parallel_run(fh_inst_t *in) {
  uint32_t nthreads = fh_threads_used(in);
  uint32_t tid;
#if defined(__hexagon__)
  if (nthreads > 1u && in->pool_active != 0u && qurt_barrier_wait != NULL) {
    __sync_synchronize();
    (void)qurt_barrier_wait(&in->bar_start);
    fh_exec_slice(in, 0u, in->run_hvx);
    __sync_synchronize();
    (void)qurt_barrier_wait(&in->bar_done);
    __sync_synchronize();
    return;
  }
#endif
  /* Host mock (and Hexagon fallback): identical slices, run sequentially. */
  for (tid = 0u; tid < nthreads; tid++) {
    fh_exec_slice(in, tid, in->run_hvx);
  }
}

/* GEMV with VTCM-staged quantized activations when available (<= 16 KiB).
 * When reuse_act != 0, x_q/x_scale already holds the quantized vector for an
 * identical activation input and cols (e.g. K/V after Q, or up after gate). */
static int fh_gemv_ex(fh_inst_t *in, const fh_dsp_tensor_ref_t *t,
                      const float *x, float *out, uint32_t reuse_act) {
  int8_t *x_q = fh_scratch_i8(in, in->sl.x_q_off);
  float *x_scale = fh_scratch_f32(in, in->sl.x_scale_off);
  if (t->dtype != 1u || t->rows == 0u || t->cols == 0u ||
      (t->cols & 255u) != 0u) {
    return FH_LLM_EBADPARM;
  }
  if (fh_tensor_qdata(in, t) == NULL || fh_tensor_scales(in, t) == NULL) {
    return FH_LLM_EBADPARM;
  }
#if defined(__hexagon__)
  if (g_vtcm_ptr != NULL && g_vtcm_size != 0u) {
    uint32_t xq_bytes = fh_llm_align128_u32(t->cols);
    uint32_t xs_bytes = fh_llm_align128_u32((t->cols >> 7) * 4u);
    if (xq_bytes + xs_bytes <= 16384u &&
        xq_bytes + xs_bytes <= g_vtcm_size) {
      x_q = (int8_t *)g_vtcm_ptr;
      x_scale = (float *)((uint8_t *)g_vtcm_ptr + xq_bytes);
    }
  }
#endif
  if (reuse_act == 0u) {
    fh_quantize_act(x, t->cols, x_q, x_scale);
  }
  in->job.kind = FH_JOB_GEMV;
  in->job.n_items = t->rows;
  in->job.tensor = t;
  in->job.x_q = x_q;
  in->job.x_scale = x_scale;
  in->job.out = out;
  in->job.logits_bytes = NULL;
  fh_parallel_run(in);
  return FH_LLM_OK;
}

static int fh_gemv(fh_inst_t *in, const fh_dsp_tensor_ref_t *t,
                   const float *x, float *out) {
  return fh_gemv_ex(in, t, x, out, 0u);
}

/* LM head: parallel rows + lowest-index argmax reduction. */
static int fh_lm_head(fh_inst_t *in, const float *x, uint8_t *logits_bytes,
                      uint32_t *best_id, float *best_val) {
  const fh_dsp_tensor_ref_t *t = &in->tab->lm_head;
  int8_t *x_q = fh_scratch_i8(in, in->sl.x_q_off);
  float *x_scale = fh_scratch_f32(in, in->sl.x_scale_off);
  uint32_t nthreads = fh_threads_used(in);
  uint32_t tid;
  uint32_t have = 0u;
  float bv = 0.0f;
  uint32_t bi = 0u;
  if (t->dtype != 1u || t->rows == 0u || (t->cols & 255u) != 0u) {
    return FH_LLM_EBADPARM;
  }
  if (fh_tensor_qdata(in, t) == NULL || fh_tensor_scales(in, t) == NULL) {
    return FH_LLM_EBADPARM;
  }
#if defined(__hexagon__)
  if (g_vtcm_ptr != NULL && g_vtcm_size != 0u) {
    uint32_t xq_bytes = fh_llm_align128_u32(t->cols);
    uint32_t xs_bytes = fh_llm_align128_u32((t->cols >> 7) * 4u);
    if (xq_bytes + xs_bytes <= 16384u &&
        xq_bytes + xs_bytes <= g_vtcm_size) {
      x_q = (int8_t *)g_vtcm_ptr;
      x_scale = (float *)((uint8_t *)g_vtcm_ptr + xq_bytes);
    }
  }
#endif
  fh_quantize_act(x, t->cols, x_q, x_scale);
  for (tid = 0u; tid < FH_LLM_MAX_DSP_THREADS; tid++) {
    in->job.best_valid[tid] = 0u;
    in->job.best_idx[tid] = 0u;
    in->job.best_val[tid] = 0.0f;
  }
  in->job.kind = FH_JOB_LMHEAD;
  in->job.n_items = t->rows;
  in->job.tensor = t;
  in->job.x_q = x_q;
  in->job.x_scale = x_scale;
  in->job.out = NULL;
  in->job.logits_bytes = logits_bytes;
  fh_parallel_run(in);
  for (tid = 0u; tid < nthreads; tid++) {
    if (in->job.best_valid[tid] == 0u) continue;
    if (have == 0u || in->job.best_val[tid] > bv ||
        (in->job.best_val[tid] == bv && in->job.best_idx[tid] < bi)) {
      bv = in->job.best_val[tid];
      bi = in->job.best_idx[tid];
      have = 1u;
    }
  }
  if (have == 0u) return FH_LLM_EFAILED;
  *best_id = bi + in->tab->vocab_row_start;
  *best_val = bv;
  return FH_LLM_OK;
}

/* ------------------------------------------------------------------------- */
/* Transformer blocks (shared by single-HTP step and dual layer methods)    */
/* Input residual lives in scratch hidden; partial output lands in o_buf.   */
/* ------------------------------------------------------------------------- */

static int fh_attn_block(fh_inst_t *in, uint32_t layer, uint32_t pos) {
  const fh_dsp_model_table_t *tab = in->tab;
  const fh_dsp_layer_refs_t *L = &tab->layers[layer];
  float *hidden = fh_scratch_f32(in, in->sl.hidden_off);
  float *normed = fh_scratch_f32(in, in->sl.normed_off);
  float *q = fh_scratch_f32(in, in->sl.q_off);
  float *k = fh_scratch_f32(in, in->sl.k_off);
  float *v = fh_scratch_f32(in, in->sl.v_off);
  float *attn = fh_scratch_f32(in, in->sl.attn_out_off);
  float *o_buf = fh_scratch_f32(in, in->sl.o_buf_off);
  const float *cos_row =
      (const float *)(in->ws + in->rope_cos_off) + (size_t)pos * (tab->head_dim >> 1);
  const float *sin_row =
      (const float *)(in->ws + in->rope_sin_off) + (size_t)pos * (tab->head_dim >> 1);
  uint32_t hd = tab->head_dim;
  uint32_t q_elems = tab->num_heads_local * hd;
  uint32_t kv_elems = tab->num_kv_heads_local * hd;
  uint32_t h;
  int rc;
  if (fh_tensor_f32(in, &L->attn_norm) == NULL) return FH_LLM_EBADPARM;
  fh_rmsnorm(hidden, fh_tensor_f32(in, &L->attn_norm), normed,
             tab->hidden_size, tab->rms_norm_eps);
  rc = fh_gemv_ex(in, &L->attn_q, normed, q, 0u);
  if (rc != FH_LLM_OK) return rc;
  rc = fh_gemv_ex(in, &L->attn_k, normed, k,
                  (L->attn_k.cols == L->attn_q.cols) ? 1u : 0u);
  if (rc != FH_LLM_OK) return rc;
  rc = fh_gemv_ex(in, &L->attn_v, normed, v,
                  (L->attn_v.cols == L->attn_q.cols) ? 1u : 0u);
  if (rc != FH_LLM_OK) return rc;
  if (tab->has_qk_norm != 0u) {
    const float *qn = fh_tensor_f32(in, &L->attn_q_norm);
    const float *kn = fh_tensor_f32(in, &L->attn_k_norm);
    if (qn == NULL || kn == NULL) return FH_LLM_EBADPARM;
    for (h = 0u; h < tab->num_heads_local; h++) {
      fh_rmsnorm(q + h * hd, qn, q + h * hd, hd, tab->rms_norm_eps);
    }
    for (h = 0u; h < tab->num_kv_heads_local; h++) {
      fh_rmsnorm(k + h * hd, kn, k + h * hd, hd, tab->rms_norm_eps);
    }
  }
  fh_rope(q, tab->num_heads_local, hd, cos_row, sin_row);
  fh_rope(k, tab->num_kv_heads_local, hd, cos_row, sin_row);
  {
    float *kd = (float *)(in->ws + in->k_cache_off) +
                ((size_t)layer * tab->max_seq_len + pos) * kv_elems;
    float *vd = (float *)(in->ws + in->v_cache_off) +
                ((size_t)layer * tab->max_seq_len + pos) * kv_elems;
    fh_memcpy(kd, k, kv_elems * 4u);
    fh_memcpy(vd, v, kv_elems * 4u);
  }
  in->job.kind = FH_JOB_ATTN;
  in->job.n_items = tab->num_heads_local;
  in->job.layer = layer;
  in->job.pos = pos;
  in->job.group = fh_div_u32(tab->num_heads_local, tab->num_kv_heads_local);
  if (in->job.group == 0u) in->job.group = 1u;
  in->job.attn_scale = 1.0f / fh_sqrtf((float)hd);
  fh_parallel_run(in);
  if (L->attn_o.cols > q_elems) {
    fh_memset(attn + q_elems, 0, (L->attn_o.cols - q_elems) * 4u);
  }
  return fh_gemv(in, &L->attn_o, attn, o_buf);
}

static int fh_ffn_block(fh_inst_t *in, uint32_t layer) {
  const fh_dsp_model_table_t *tab = in->tab;
  const fh_dsp_layer_refs_t *L = &tab->layers[layer];
  float *hidden = fh_scratch_f32(in, in->sl.hidden_off);
  float *normed = fh_scratch_f32(in, in->sl.normed_off);
  float *gate = fh_scratch_f32(in, in->sl.gate_off);
  float *up = fh_scratch_f32(in, in->sl.up_off);
  float *o_buf = fh_scratch_f32(in, in->sl.o_buf_off);
  int rc;
  if (fh_tensor_f32(in, &L->ffn_norm) == NULL) return FH_LLM_EBADPARM;
  fh_rmsnorm(hidden, fh_tensor_f32(in, &L->ffn_norm), normed,
             tab->hidden_size, tab->rms_norm_eps);
  rc = fh_gemv_ex(in, &L->ffn_gate, normed, gate, 0u);
  if (rc != FH_LLM_OK) return rc;
  rc = fh_gemv_ex(in, &L->ffn_up, normed, up,
                  (L->ffn_up.cols == L->ffn_gate.cols) ? 1u : 0u);
  if (rc != FH_LLM_OK) return rc;
  in->job.kind = FH_JOB_SWIGLU;
  in->job.n_items = tab->intermediate_size_local;
  fh_parallel_run(in);
  if (L->ffn_down.cols > tab->intermediate_size_local) {
    fh_memset(gate + tab->intermediate_size_local, 0,
              (L->ffn_down.cols - tab->intermediate_size_local) * 4u);
  }
  return fh_gemv(in, &L->ffn_down, gate, o_buf);
}

static void fh_residual_add(fh_inst_t *in) {
  float *hidden = fh_scratch_f32(in, in->sl.hidden_off);
  float *o_buf = fh_scratch_f32(in, in->sl.o_buf_off);
  uint32_t i;
  for (i = 0u; i < in->tab->hidden_size; i++) hidden[i] += o_buf[i];
}

static int fh_embed(fh_inst_t *in, uint32_t token_id, float *out) {
  const fh_dsp_tensor_ref_t *t = &in->tab->token_embd;
  const uint8_t *packed = fh_tensor_qdata(in, t);
  const float *scales = fh_tensor_scales(in, t);
  const uint8_t *row;
  const float *srow;
  uint32_t c;
  if (packed == NULL || scales == NULL || t->dtype != 1u) {
    return FH_LLM_EBADPARM;
  }
  if (token_id >= t->rows) return FH_LLM_EBADPARM;
  row = packed + (size_t)token_id * (t->cols >> 1);
  srow = scales + (size_t)token_id * (t->cols >> 7);
  for (c = 0u; c < t->cols; c++) {
    uint32_t idx = fh_llm_packed_index(row, c);
    out[c] = (float)t->codebook[idx & 15u] * srow[c >> 7];
  }
  return FH_LLM_OK;
}

/* ------------------------------------------------------------------------- */
/* HVX caller lock discipline: lock once per compute RPC, always unlock     */
/* ------------------------------------------------------------------------- */

static void fh_rpc_lock(fh_inst_t *in) {
  in->run_hvx = 0u;
  in->caller_locked = 0u;
  in->hvx_lock_rc = 0;
#if defined(__hexagon__) && FH_HAVE_HVX_KERNEL
  if (qurt_hvx_lock != NULL) {
    int rc = qurt_hvx_lock(FH_QURT_HVX_MODE_128B);
    in->hvx_lock_rc = (int32_t)rc;
    if (rc == 0) {
      in->caller_locked = 1u;
      in->run_hvx = 1u;
    }
  } else {
    in->hvx_lock_rc = -1;
    in->run_hvx = 1u;
  }
#endif
  (void)in;
}

static void fh_rpc_unlock(fh_inst_t *in) {
#if defined(__hexagon__)
  if (in->caller_locked != 0u && qurt_hvx_unlock != NULL) {
    (void)qurt_hvx_unlock();
  }
#else
  (void)in;
#endif
  in->caller_locked = 0u;
}

static uint32_t fh_used_hvx_report(fh_inst_t *in) {
#if defined(__hexagon__)
  return in->run_hvx;
#else
  (void)in;
  return 0u;
#endif
}

/* ------------------------------------------------------------------------- */
/* DCVS v3 turbo + VTCM + persistent pool (INIT_RUNTIME / SHUTDOWN)          */
/* ------------------------------------------------------------------------- */

#if defined(__hexagon__)
static void fh_pool_stop(fh_inst_t *in) {
  uint32_t t;
  uint32_t extra;
  if (in->pool_spawned == 0u) {
    in->pool_active = 0u;
    return;
  }
  in->pool_exit = 1u;
  __sync_synchronize();
  /* Caller supplies its own arrival plus one per never-spawned worker so
   * the start barrier trips exactly once and every worker exits. */
  extra = (in->num_threads > 0u) ? (in->num_threads - 1u - in->pool_spawned)
                                 : 0u;
  if (qurt_barrier_wait != NULL) {
    uint32_t i;
    for (i = 0u; i <= extra; i++) (void)qurt_barrier_wait(&in->bar_start);
  }
  if (pthread_join != NULL) {
    for (t = 0u; t < in->pool_spawned; t++) {
      (void)pthread_join(in->tids[t], NULL);
    }
  }
  in->pool_spawned = 0u;
  in->pool_active = 0u;
  in->pool_exit = 0u;
  if (qurt_barrier_destroy != NULL) {
    (void)qurt_barrier_destroy(&in->bar_start);
    (void)qurt_barrier_destroy(&in->bar_done);
  }
}

static int fh_power_on_turbo(void) {
  uint8_t req[120] __attribute__((aligned(8)));
  uint32_t corner = 7u;
  uint32_t lat = 10u;
  int primary_rc;
  if (HAP_power_set == NULL) return FH_LLM_EUNSUPPORTED;
  fh_memset(req, 0, 120u);
  req[0x00] = 12u; /* DCVS v3 */
  req[0x08] = 1u;
  req[0x09] = 0u; /* pin clocks */
  req[0x0a] = 16u;
  req[0x0b] = 1u;
  fh_memcpy(&req[0x0c], &lat, 4u);
  req[0x10] = 1u;
  req[0x14] = (uint8_t)corner;
  req[0x15] = (uint8_t)corner;
  req[0x16] = (uint8_t)corner;
  req[0x24] = 1u;
  req[0x28] = (uint8_t)corner;
  req[0x29] = (uint8_t)corner;
  req[0x2a] = (uint8_t)corner;
  req[0x54] = 1u;
  req[0x55] = 1u;
  primary_rc = HAP_power_set(&g_pwr_ctx, req);
  if (primary_rc != 0) {
    corner = 6u; /* TURBO_PLUS fallback to TURBO */
    req[0x14] = (uint8_t)corner;
    req[0x15] = (uint8_t)corner;
    req[0x16] = (uint8_t)corner;
    req[0x28] = (uint8_t)corner;
    req[0x29] = (uint8_t)corner;
    req[0x2a] = (uint8_t)corner;
    primary_rc = HAP_power_set(&g_pwr_ctx, req);
  }
  fh_memset(req, 0, 120u);
  req[0x00] = 2u; /* HVX power */
  req[0x08] = 1u;
  (void)HAP_power_set(&g_pwr_ctx, req);
  return primary_rc;
}

static uint32_t fh_vtcm_acquire8m(void) {
  fh_compute_res_attr_t attr;
  uint32_t ctx_id = 0u;
  void *vptr = NULL;
  uint32_t vsz = 0u;
  uint32_t page_size = 0u;
  uint32_t page_count = 0u;
  if (g_vtcm_ctx_id != 0u && g_vtcm_ptr != NULL) return g_vtcm_size;
  if (HAP_query_total_VTCM != NULL) {
    (void)HAP_query_total_VTCM(&page_size, &page_count);
  }
  fh_memset(&attr, 0, (uint32_t)sizeof(attr));
  if (compute_resource_attr_init != NULL) {
    (void)compute_resource_attr_init(&attr);
  }
  if (compute_resource_attr_set_vtcm_param_v2 != NULL) {
    (void)compute_resource_attr_set_vtcm_param_v2(&attr, 8u * 1024u * 1024u,
                                                  1u * 1024u * 1024u, 0u);
  } else if (compute_resource_attr_set_vtcm_param != NULL) {
    (void)compute_resource_attr_set_vtcm_param(&attr, 1u * 1024u * 1024u, 1u);
  }
  if (compute_resource_attr_set_hmx_param != NULL) {
    (void)compute_resource_attr_set_hmx_param(&attr, 0u);
  }
  if (compute_resource_acquire != NULL) {
    ctx_id = compute_resource_acquire(&attr, 2000000u);
  }
  if (ctx_id != 0u && compute_resource_attr_get_vtcm_ptr_v2 != NULL) {
    if (compute_resource_attr_get_vtcm_ptr_v2(&attr, &vptr, &vsz) == 0 &&
        vptr != NULL && vsz != 0u) {
      g_vtcm_ctx_id = ctx_id;
      g_vtcm_ptr = vptr;
      g_vtcm_size = vsz;
      return vsz;
    }
  }
  if (ctx_id != 0u && compute_resource_release != NULL) {
    (void)compute_resource_release(ctx_id);
  }
  return 0u;
}
#endif /* __hexagon__ */

/* ------------------------------------------------------------------------- */
/* RPC handlers                                                              */
/* ------------------------------------------------------------------------- */

static int fh_check_pra(dsp_remote_arg_t *pra, uint32_t idx, uint32_t need) {
  return (pra[idx].buf != NULL && pra[idx].len >= need) ? 1 : 0;
}

static int fh_handle_ping(fh_inst_t *in, dsp_remote_arg_t *pra) {
  fh_llm_ping_in_t pin;
  fh_llm_ping_out_t out;
  (void)in;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_LLM_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_LLM_MAGIC) return FH_LLM_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_LLM_MAGIC;
  out.abi_version = FH_LLM_ABI_VERSION;
#if defined(__hexagon__)
  out.is_hexagon = 1u;
#else
  out.is_hexagon = 0u;
#endif
  out.hvx_units_raw = fh_hvx_units_raw();
  out.sym_flags = fh_sym_flags();
  out.hvx_lock_rc = -1;
  out.utimer_before = fh_read_utimer();
  if (pin.probe_hvx_lock != 0u) {
#if defined(__hexagon__)
    if (qurt_hvx_lock != NULL) {
      int rc = qurt_hvx_lock(FH_QURT_HVX_MODE_128B);
      out.hvx_lock_rc = (int32_t)rc;
      if (rc == 0 && qurt_hvx_unlock != NULL) (void)qurt_hvx_unlock();
    }
#endif
  }
  out.utimer_after = fh_read_utimer();
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_LLM_OK;
}

static int fh_handle_init(fh_inst_t *in, dsp_remote_arg_t *pra) {
  fh_llm_init_in_t iin;
  fh_llm_init_out_t out;
  uint64_t u0;
  uint64_t c0;
  volatile uint32_t sink = 0u;
  uint32_t i;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(iin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_LLM_EBADPARM;
  }
  fh_memcpy(&iin, pra[0].buf, (uint32_t)sizeof(iin));
  if (iin.magic != FH_LLM_MAGIC) return FH_LLM_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_LLM_MAGIC;
  out.status = FH_LLM_OK;
  if (iin.num_threads == 0u || iin.num_threads > FH_LLM_MAX_DSP_THREADS) {
    out.status = FH_LLM_EBADPARM;
    fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
#if defined(__hexagon__)
  if (in->inited != 0u && in->num_threads != iin.num_threads) fh_pool_stop(in);
  in->num_threads = iin.num_threads;
  if ((iin.flags & FH_INIT_F_TURBO) != 0u) {
    (void)fh_power_on_turbo();
  } else if (HAP_power_set != NULL) {
    uint8_t req[120] __attribute__((aligned(8)));
    fh_memset(req, 0, 120u);
    req[0x00] = 2u;
    req[0x08] = 1u;
    (void)HAP_power_set(&g_pwr_ctx, req);
  }
  in->vtcm_bytes = fh_vtcm_acquire8m();
  if (iin.num_threads > 1u && in->pool_active == 0u &&
      pthread_create != NULL && pthread_join != NULL &&
      qurt_barrier_init != NULL && qurt_barrier_wait != NULL) {
    uint32_t t;
    in->pool_exit = 0u;
    in->pool_spawned = 0u;
    if (qurt_barrier_init(&in->bar_start, iin.num_threads) == 0 &&
        qurt_barrier_init(&in->bar_done, iin.num_threads) == 0) {
      for (t = 0u; t < iin.num_threads - 1u; t++) {
        in->wargs[t].inst = in;
        in->wargs[t].tid = t + 1u;
        in->wargs[t].use_hvx = 0u;
        if (pthread_create(&in->tids[t], NULL, fh_pool_worker,
                           &in->wargs[t]) != 0) {
          break;
        }
        in->pool_spawned++;
      }
      if (in->pool_spawned == iin.num_threads - 1u) {
        in->pool_active = 1u;
      } else {
        fh_pool_stop(in);
      }
    }
  }
#else
  in->num_threads = iin.num_threads;
  in->vtcm_bytes = 8u * 1024u * 1024u; /* emulated VTCM capacity on host */
#endif
  in->inited = 1u;
  u0 = fh_read_utimer();
  c0 = fh_read_upcycle();
  for (i = 0u; i < 65536u; i++) {
    sink ^= i * 2654435761u;
    sink += sink << 1;
  }
  (void)sink;
  out.utimer_delta = fh_read_utimer() - u0;
  out.pcycle_delta = fh_read_upcycle() - c0;
  if (out.utimer_delta == 0u) out.utimer_delta = 1u;
  if (out.pcycle_delta == 0u) out.pcycle_delta = out.utimer_delta * 50u;
  in->eff_mhz_x1000 = (uint32_t)fh_div_u64_u32(
      out.pcycle_delta * 19200u, (uint32_t)out.utimer_delta);
  /* utimer_delta can exceed 32 bits only on absurd calibrations; recompute
   * with a 64/32 split guard by clamping the divisor for the report. */
  if (out.utimer_delta > 0xFFFFFFFFull) {
    in->eff_mhz_x1000 = (uint32_t)fh_div_u64_u32(
        out.pcycle_delta * 19200u, 0xFFFFFFFFu);
  }
  out.threads_used = fh_threads_used(in);
  out.vtcm_bytes = in->vtcm_bytes;
  out.hvx_units_raw = fh_hvx_units_raw();
#if defined(__hexagon__)
  out.used_hvx = FH_HAVE_HVX_KERNEL ? 1u : 0u;
#else
  out.used_hvx = 0u;
#endif
  out.eff_mhz_x1000 = in->eff_mhz_x1000;
  out.sym_flags = fh_sym_flags();
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_LLM_OK;
}

/* Field-by-field mirror of fh_scratch_offsets() (avoids a struct-by-value
 * copy, which clang lowers to a compiler memcpy helper on Hexagon). */
static void fh_compute_scratch(fh_inst_t *in) {
  const fh_dsp_model_table_t *tab = in->tab;
  uint32_t hidden = tab->hidden_size;
  uint32_t inter = tab->intermediate_size_local;
  uint32_t q_elems = tab->num_heads_local * tab->head_dim;
  uint32_t kv_elems = tab->num_kv_heads_local * tab->head_dim;
  uint32_t o_cols = tab->layers[0].attn_o.cols;
  uint32_t d_cols = tab->layers[0].ffn_down.cols;
  uint32_t max_cols = hidden;
  uint32_t cur = 0u;
  (void)kv_elems;
  if (o_cols > max_cols) max_cols = o_cols;
  if (d_cols > max_cols) max_cols = d_cols;
  if (q_elems > max_cols) max_cols = q_elems;
  if (inter > max_cols) max_cols = inter;
  in->sl.max_cols = fh_llm_align128_u32(max_cols);
  in->sl.hidden_off = cur; cur += fh_llm_align128_u32(hidden * 4u);
  in->sl.normed_off = cur; cur += fh_llm_align128_u32(hidden * 4u);
  in->sl.q_off = cur; cur += fh_llm_align128_u32(q_elems * 4u);
  in->sl.k_off = cur;
  cur += fh_llm_align128_u32(tab->num_kv_heads_local * tab->head_dim * 4u);
  in->sl.v_off = cur;
  cur += fh_llm_align128_u32(tab->num_kv_heads_local * tab->head_dim * 4u);
  in->sl.attn_out_off = cur; cur += fh_llm_align128_u32(o_cols * 4u);
  in->sl.gate_off = cur; cur += fh_llm_align128_u32(d_cols * 4u);
  in->sl.up_off = cur; cur += fh_llm_align128_u32(inter * 4u);
  in->sl.o_buf_off = cur; cur += fh_llm_align128_u32(hidden * 4u);
  in->sl.x_q_off = cur; cur += fh_llm_align128_u32(in->sl.max_cols);
  in->sl.x_scale_off = cur;
  cur += fh_llm_align128_u32((in->sl.max_cols >> 7) * 4u);
  in->sl.scores_off = cur;
  cur += fh_llm_align128_u32(tab->num_heads_local * tab->max_seq_len * 4u);
  in->sl.total_bytes = cur;
}

static int fh_handle_bind(fh_inst_t *in, dsp_remote_arg_t *pra) {
  fh_llm_bind_in_t bin;
  fh_llm_bind_out_t out;
  const fh_dsp_model_table_t *tab;
  uint32_t i;
  uint64_t rope_bytes;
  uint64_t kv_bytes;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(bin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_LLM_EBADPARM;
  }
  fh_memcpy(&bin, pra[0].buf, (uint32_t)sizeof(bin));
  if (bin.magic != FH_LLM_MAGIC) return FH_LLM_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_LLM_MAGIC;
  out.status = FH_LLM_EBADPARM;
#if defined(__hexagon__)
  for (i = 0u; i < FH_LLM_MAX_SLABS; i++) {
    in->slabs[i] = (bin.slab_bytes[i] != 0u)
                       ? (uint8_t *)(uintptr_t)bin.slab_vaddr[i]
                       : NULL;
    in->slab_bytes[i] = bin.slab_bytes[i];
  }
  in->ws = (uint8_t *)(uintptr_t)bin.workspace_vaddr;
#else
  {
    uint32_t idx = (in == &g_inst[1]) ? 1u : 0u;
    for (i = 0u; i < FH_LLM_MAX_SLABS; i++) {
      in->slabs[i] = (uint8_t *)g_mock_slabs[idx][i];
      in->slab_bytes[i] = bin.slab_bytes[i];
    }
    in->ws = (uint8_t *)g_mock_ws[idx];
  }
#endif
  in->ws_bytes = bin.workspace_bytes;
  in->rope_cos_off = bin.rope_cos_off;
  in->rope_sin_off = bin.rope_sin_off;
  in->k_cache_off = bin.k_cache_off;
  in->v_cache_off = bin.v_cache_off;
  in->scratch_off = bin.scratch_off;
  in->scratch_bytes = bin.scratch_bytes;
  in->bound = 0u;
  in->tab = NULL;
  if (in->slabs[0] == NULL || in->ws == NULL || bin.workspace_bytes == 0u) {
    fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  tab = (const fh_dsp_model_table_t *)in->slabs[0];
  if (tab->magic != FH_LLM_MAGIC || tab->num_layers == 0u ||
      tab->num_layers > FH_LLM_MAX_LAYERS || tab->hidden_size == 0u ||
      tab->num_heads_local == 0u || tab->num_kv_heads_local == 0u ||
      tab->head_dim == 0u || (tab->head_dim & 1u) != 0u ||
      tab->max_seq_len == 0u || tab->vocab_rows_local == 0u ||
      fh_mod_u32(tab->num_heads_local, tab->num_kv_heads_local) != 0u) {
    fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  rope_bytes = (uint64_t)tab->max_seq_len * (tab->head_dim >> 1) * 4u;
  kv_bytes = (uint64_t)tab->num_layers * tab->max_seq_len *
             tab->num_kv_heads_local * tab->head_dim * 4u;
  if ((uint64_t)bin.rope_cos_off + rope_bytes > bin.workspace_bytes ||
      (uint64_t)bin.rope_sin_off + rope_bytes > bin.workspace_bytes ||
      (uint64_t)bin.k_cache_off + kv_bytes > bin.workspace_bytes ||
      (uint64_t)bin.v_cache_off + kv_bytes > bin.workspace_bytes ||
      (uint64_t)bin.scratch_off + bin.scratch_bytes >
          bin.workspace_bytes) {
    fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  in->tab = tab;
  fh_compute_scratch(in);
  if (in->sl.total_bytes > bin.scratch_bytes) {
    in->tab = NULL;
    fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  if (in->num_threads == 0u) in->num_threads = 1u;
  in->bound = 1u;
  out.status = FH_LLM_OK;
  out.num_layers = tab->num_layers;
  out.hidden_size = tab->hidden_size;
  out.vocab_rows_local = tab->vocab_rows_local;
  out.rank = tab->rank;
  out.world_size = tab->world_size;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_LLM_OK;
}

static int fh_handle_step(fh_inst_t *in, dsp_remote_arg_t *pra) {
  fh_llm_step_in_t sin;
  fh_llm_step_out_t out;
  uint32_t need_dump = 4u;
  uint32_t layer;
  int rc = FH_LLM_OK;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(sin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out)) ||
      pra[2].buf == NULL) {
    return FH_LLM_EBADPARM;
  }
  fh_memcpy(&sin, pra[0].buf, (uint32_t)sizeof(sin));
  if (sin.magic != FH_LLM_MAGIC) return FH_LLM_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_LLM_MAGIC;
  out.status = FH_LLM_EBADSTATE;
  if (in->bound == 0u || in->tab == NULL || sin.pos >= in->tab->max_seq_len) {
    fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  if ((sin.flags & FH_STEP_STOP_AFTER_LAYER0) != 0u) {
    need_dump = in->tab->hidden_size * 4u;
  } else if ((sin.flags & FH_STEP_DUMP_LOGITS) != 0u) {
    need_dump = in->tab->vocab_rows_local * 4u;
  }
  if (pra[2].len < need_dump) {
    out.status = FH_LLM_EBADPARM;
    fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  fh_rpc_lock(in);
  out.utimer_start = fh_read_utimer();
  out.pcycle_start = fh_read_upcycle();
  rc = fh_embed(in, sin.token_id, fh_scratch_f32(in, in->sl.hidden_off));
  for (layer = 0u; rc == FH_LLM_OK && layer < in->tab->num_layers; layer++) {
    rc = fh_attn_block(in, layer, sin.pos);
    if (rc != FH_LLM_OK) break;
    fh_residual_add(in);
    rc = fh_ffn_block(in, layer);
    if (rc != FH_LLM_OK) break;
    fh_residual_add(in);
    if (layer == 0u && (sin.flags & FH_STEP_STOP_AFTER_LAYER0) != 0u) {
      fh_memcpy(pra[2].buf, fh_scratch_f32(in, in->sl.hidden_off),
                in->tab->hidden_size * 4u);
      break;
    }
  }
  if (rc == FH_LLM_OK &&
      (sin.flags & (FH_STEP_STOP_AFTER_LAYER0 | FH_STEP_SKIP_LM_HEAD)) == 0u) {
    float *hidden = fh_scratch_f32(in, in->sl.hidden_off);
    float *normed = fh_scratch_f32(in, in->sl.normed_off);
    const float *ow = fh_tensor_f32(in, &in->tab->output_norm);
    uint8_t *logits = NULL;
    if (ow == NULL) {
      rc = FH_LLM_EBADPARM;
    } else {
      fh_rmsnorm(hidden, ow, normed, in->tab->hidden_size,
                 in->tab->rms_norm_eps);
      if ((sin.flags & FH_STEP_DUMP_LOGITS) != 0u) {
        logits = (uint8_t *)pra[2].buf;
      }
      rc = fh_lm_head(in, normed, logits, &out.next_token_id,
                      &out.argmax_val);
    }
  }
  out.utimer_end = fh_read_utimer();
  out.pcycle_end = fh_read_upcycle();
  out.threads_used = fh_threads_used(in);
  out.used_hvx = fh_used_hvx_report(in);
  out.status = rc;
  fh_rpc_unlock(in);
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_LLM_OK;
}

static int fh_handle_dual_layer(fh_inst_t *in, dsp_remote_arg_t *pra,
                                uint32_t is_ffn) {
  fh_llm_dual_layer_in_t din;
  fh_llm_dual_layer_out_t out;
  uint32_t hbytes;
  int rc = FH_LLM_OK;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(din)) ||
      pra[1].buf == NULL || pra[2].buf == NULL ||
      !fh_check_pra(pra, 3u, (uint32_t)sizeof(out))) {
    return FH_LLM_EBADPARM;
  }
  fh_memcpy(&din, pra[0].buf, (uint32_t)sizeof(din));
  if (din.magic != FH_LLM_MAGIC) return FH_LLM_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_LLM_MAGIC;
  out.status = FH_LLM_EBADSTATE;
  if (in->bound == 0u || in->tab == NULL || din.layer >= in->tab->num_layers ||
      din.pos >= in->tab->max_seq_len) {
    fh_memcpy(pra[3].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  hbytes = in->tab->hidden_size * 4u;
  if (pra[1].len < hbytes || pra[2].len < hbytes) {
    out.status = FH_LLM_EBADPARM;
    fh_memcpy(pra[3].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  fh_rpc_lock(in);
  out.utimer_start = fh_read_utimer();
  out.pcycle_start = fh_read_upcycle();
  fh_memcpy(fh_scratch_f32(in, in->sl.hidden_off), pra[1].buf, hbytes);
  rc = (is_ffn != 0u) ? fh_ffn_block(in, din.layer)
                      : fh_attn_block(in, din.layer, din.pos);
  if (rc == FH_LLM_OK) {
    fh_memcpy(pra[2].buf, fh_scratch_f32(in, in->sl.o_buf_off), hbytes);
  }
  out.utimer_end = fh_read_utimer();
  out.pcycle_end = fh_read_upcycle();
  out.threads_used = fh_threads_used(in);
  out.used_hvx = fh_used_hvx_report(in);
  out.status = rc;
  fh_rpc_unlock(in);
  fh_memcpy(pra[3].buf, &out, (uint32_t)sizeof(out));
  return FH_LLM_OK;
}

static int fh_handle_dual_lm(fh_inst_t *in, dsp_remote_arg_t *pra) {
  fh_llm_dual_lm_in_t din;
  fh_llm_dual_lm_out_t out;
  uint32_t hbytes;
  uint32_t need = 4u;
  int rc = FH_LLM_OK;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(din)) || pra[1].buf == NULL ||
      pra[2].buf == NULL || !fh_check_pra(pra, 3u, (uint32_t)sizeof(out))) {
    return FH_LLM_EBADPARM;
  }
  fh_memcpy(&din, pra[0].buf, (uint32_t)sizeof(din));
  if (din.magic != FH_LLM_MAGIC) return FH_LLM_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_LLM_MAGIC;
  out.status = FH_LLM_EBADSTATE;
  if (in->bound == 0u || in->tab == NULL) {
    fh_memcpy(pra[3].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  hbytes = in->tab->hidden_size * 4u;
  if ((din.flags & FH_STEP_DUMP_LOGITS) != 0u) {
    need = in->tab->vocab_rows_local * 4u;
  }
  if (pra[1].len < hbytes || pra[2].len < need) {
    out.status = FH_LLM_EBADPARM;
    fh_memcpy(pra[3].buf, &out, (uint32_t)sizeof(out));
    return FH_LLM_OK;
  }
  fh_rpc_lock(in);
  out.utimer_start = fh_read_utimer();
  out.pcycle_start = fh_read_upcycle();
  fh_memcpy(fh_scratch_f32(in, in->sl.hidden_off), pra[1].buf, hbytes);
  {
    float *hidden = fh_scratch_f32(in, in->sl.hidden_off);
    float *normed = fh_scratch_f32(in, in->sl.normed_off);
    const float *ow = fh_tensor_f32(in, &in->tab->output_norm);
    uint8_t *logits =
        ((din.flags & FH_STEP_DUMP_LOGITS) != 0u) ? (uint8_t *)pra[2].buf
                                                  : NULL;
    if (ow == NULL) {
      rc = FH_LLM_EBADPARM;
    } else {
      fh_rmsnorm(hidden, ow, normed, in->tab->hidden_size,
                 in->tab->rms_norm_eps);
      rc = fh_lm_head(in, normed, logits, &out.argmax_id, &out.argmax_val);
    }
  }
  out.utimer_end = fh_read_utimer();
  out.pcycle_end = fh_read_upcycle();
  out.threads_used = fh_threads_used(in);
  out.used_hvx = fh_used_hvx_report(in);
  out.status = rc;
  fh_rpc_unlock(in);
  fh_memcpy(pra[3].buf, &out, (uint32_t)sizeof(out));
  return FH_LLM_OK;
}

static int fh_handle_shutdown(fh_inst_t *in, dsp_remote_arg_t *pra) {
  fh_llm_shutdown_in_t sin;
  fh_llm_shutdown_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(sin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_LLM_EBADPARM;
  }
  fh_memcpy(&sin, pra[0].buf, (uint32_t)sizeof(sin));
  if (sin.magic != FH_LLM_MAGIC) return FH_LLM_EBADPARM;
#if defined(__hexagon__)
  fh_pool_stop(in);
  if (g_vtcm_ctx_id != 0u && compute_resource_release != NULL) {
    (void)compute_resource_release(g_vtcm_ctx_id);
    g_vtcm_ctx_id = 0u;
    g_vtcm_ptr = NULL;
    g_vtcm_size = 0u;
  }
  if (HAP_power_destroy_client != NULL) {
    (void)HAP_power_destroy_client(&g_pwr_ctx);
  }
  in->vtcm_bytes = 0u;
#endif
  in->inited = 0u;
  in->bound = 0u;
  in->tab = NULL;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_LLM_MAGIC;
  out.status = FH_LLM_OK;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_LLM_OK;
}

/* ------------------------------------------------------------------------- */
/* Exported entry points                                                     */
/* ------------------------------------------------------------------------- */

static int fh_invoke_inst(fh_inst_t *in, uint32_t _sc, dsp_remote_arg_t *_pra) {
  uint32_t method;
  uint32_t nin;
  uint32_t nout;
  if (_pra == NULL) return FH_LLM_EBADPARM;
  method = FH_REMOTE_SCALARS_METHOD(_sc);
  nin = FH_REMOTE_SCALARS_INBUFS(_sc);
  nout = FH_REMOTE_SCALARS_OUTBUFS(_sc);
  switch (method) {
    case FH_LLM_METHOD_PING:
      if ((nin + nout) != 0u && (nin < 1u || nout < 1u)) return FH_LLM_EBADPARM;
      return fh_handle_ping(in, _pra);
    case FH_LLM_METHOD_INIT_RUNTIME:
      if ((nin + nout) != 0u && (nin < 1u || nout < 1u)) return FH_LLM_EBADPARM;
      return fh_handle_init(in, _pra);
    case FH_LLM_METHOD_BIND_MODEL:
      if ((nin + nout) != 0u && (nin < 1u || nout < 1u)) return FH_LLM_EBADPARM;
      return fh_handle_bind(in, _pra);
    case FH_LLM_METHOD_SINGLE_HTP_STEP:
      if ((nin + nout) != 0u && (nin < 1u || nout < 2u)) return FH_LLM_EBADPARM;
      return fh_handle_step(in, _pra);
    case FH_LLM_METHOD_DUAL_LAYER_ATTN:
      if ((nin + nout) != 0u && (nin < 2u || nout < 2u)) return FH_LLM_EBADPARM;
      return fh_handle_dual_layer(in, _pra, 0u);
    case FH_LLM_METHOD_DUAL_LAYER_FFN:
      if ((nin + nout) != 0u && (nin < 2u || nout < 2u)) return FH_LLM_EBADPARM;
      return fh_handle_dual_layer(in, _pra, 1u);
    case FH_LLM_METHOD_DUAL_LM_HEAD:
      if ((nin + nout) != 0u && (nin < 2u || nout < 2u)) return FH_LLM_EBADPARM;
      return fh_handle_dual_lm(in, _pra);
    case FH_LLM_METHOD_SHUTDOWN:
      if ((nin + nout) != 0u && (nin < 1u || nout < 1u)) return FH_LLM_EBADPARM;
      return fh_handle_shutdown(in, _pra);
    default:
      return FH_LLM_EUNSUPPORTED;
  }
}

__attribute__((visibility("default"))) int freehexagon_llm_skel_invoke(
    uint32_t _sc, dsp_remote_arg_t *_pra) {
  return fh_invoke_inst(&g_inst[0], _sc, _pra);
}

__attribute__((visibility("default"))) int
freehexagon_llm_skel_handle_invoke(uint64_t _h, uint32_t _sc,
                                   dsp_remote_arg_t *_pra) {
  if (_h == 0ull && _sc == 0x00020001u) {
    uint64_t h = 1ull;
    if (_pra == NULL) return FH_LLM_EBADPARM;
    fh_memcpy(&_pra[2], &h, (uint32_t)sizeof(h));
    return FH_LLM_OK;
  }
  if (_h == 0ull && _sc == 0x01000010u) {
    return FH_LLM_OK;
  }
#if defined(__hexagon__)
  (void)_h;
  return fh_invoke_inst(&g_inst[0], _sc, _pra);
#else
  return fh_invoke_inst((_h == 2ull) ? &g_inst[1] : &g_inst[0], _sc, _pra);
#endif
}

__attribute__((visibility("default"))) int skel_invoke(
    uint32_t _sc, dsp_remote_arg_t *_pra) {
  return fh_invoke_inst(&g_inst[0], _sc, _pra);
}
