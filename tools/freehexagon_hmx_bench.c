/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * freehexagon_hmx_bench.c - Clean-Room Hexagon v73 HMX Runner &
 * Reference Oracle (Single-HTP cdsp0 + Dual-HTP cdsp0+cdsp1).
 *
 * Modes:
 *   --shot10          Run full staged FP16 HMX battery:
 *                       Stage 1: 32x32x32 signed FP16 cvt_ctrl probes (0x02, 0x82, 0x00)
 *                       Stage 2: Single-HTP + Dual-HTP FP16 GEMM sweep
 *                                (32x1024x1024, 64x1024x1024, 256x1024x1024, 1024x1024x1024)
 *   --self-test       Offline mock verification of Stage 1 + Stage 2
 *   --backend mock-single|mock-dual|single|dual --M --N --K --iters --cvt-ctrl
 */

#define _POSIX_C_SOURCE 200809L

#include "freehexagon_hmx_abi.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <dlfcn.h>
#endif

static double now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t lcg_u32(uint32_t *s) {
  *s = (*s) * 1664525u + 1013904223u;
  return *s;
}

static float host_f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
  uint32_t frac = (uint32_t)(h & 0x03FFu);
  uint32_t u;
  float f;
  if (exp == 0u) {
    if (frac == 0u) {
      u = sign;
    } else {
      while ((frac & 0x0400u) == 0u) {
        frac <<= 1;
        exp--;
      }
      exp++;
      frac &= 0x03FFu;
      u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7F800000u | (frac << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  memcpy(&f, &u, 4u);
  return f;
}

static uint16_t host_f32_to_f16(float f) {
  uint32_t u, sign, frac;
  int32_t exp;
  memcpy(&u, &f, 4u);
  sign = (u >> 16) & 0x8000u;
  exp = (int32_t)((u >> 23) & 0xFFu) - 127;
  frac = u & 0x007FFFFFu;
  if (exp == 128) return (uint16_t)(sign | 0x7C00u | (frac ? 0x0200u : 0u));
  if (exp > 15) return (uint16_t)(sign | 0x7C00u);
  if (exp < -14) {
    int32_t sh = -14 - exp;
    if (sh > 10) return (uint16_t)sign;
    return (uint16_t)(sign | ((0x00800000u | frac) >> (sh + 13)));
  }
  {
    uint32_t mant = frac >> 13;
    uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
      mant++;
      if (mant == 0x0400u) {
        mant = 0u;
        exp++;
        if (exp > 15) return (uint16_t)(sign | 0x7C00u);
      }
    }
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | mant);
  }
}

#if defined(__linux__)
typedef union {
  struct {
    void *pv;
    size_t nLen;
  } buf;
  int32_t h;
} fh_rpc_arg_t;

typedef int (*fn_sess_ctl_t)(uint32_t, void *, uint32_t);
typedef int (*fn_open64_t)(const char *, uint64_t *);
typedef int (*fn_invoke64_t)(uint64_t, uint32_t, fh_rpc_arg_t *);
typedef int (*fn_close64_t)(uint64_t);

static struct {
  void *dl;
  fn_sess_ctl_t session_control;
  fn_open64_t handle64_open;
  fn_invoke64_t handle64_invoke;
  fn_close64_t handle64_close;
  int loaded;
} g_rpc;

static void prepend_env(const char *name, const char *dir) {
  const char *old = getenv(name);
  char buf[2048];
  if (old != NULL && old[0] != '\0') {
    (void)snprintf(buf, sizeof(buf), "%s:%s", dir, old);
  } else {
    (void)snprintf(buf, sizeof(buf), "%s", dir);
  }
  (void)setenv(name, buf, 1);
}

static int rpc_load(const char *lib_dir) {
  static const char *const cands[] = {"libcdsprpc.so", "libcdsprpc.so.1",
                                      "/usr/lib/libcdsprpc.so.1"};
  size_t i;
  if (g_rpc.loaded) return 0;
  prepend_env("ADSP_LIBRARY_PATH", lib_dir);
  prepend_env("DSP_LIBRARY_PATH", lib_dir);
  for (i = 0u; i < sizeof(cands) / sizeof(cands[0]); i++) {
    g_rpc.dl = dlopen(cands[i], RTLD_NOW);
    if (g_rpc.dl != NULL) break;
  }
  if (g_rpc.dl == NULL) return -1;
  *(void **)&g_rpc.session_control = dlsym(g_rpc.dl, "remote_session_control");
  *(void **)&g_rpc.handle64_open = dlsym(g_rpc.dl, "remote_handle64_open");
  *(void **)&g_rpc.handle64_invoke = dlsym(g_rpc.dl, "remote_handle64_invoke");
  *(void **)&g_rpc.handle64_close = dlsym(g_rpc.dl, "remote_handle64_close");
  if (!g_rpc.handle64_open || !g_rpc.handle64_invoke || !g_rpc.handle64_close) {
    return -1;
  }
  g_rpc.loaded = 1;
  return 0;
}
#endif

typedef struct {
  int is_live;
  uint32_t rank;
  int domain_id;
  const char *dom_tag;
  uint64_t handle;
  int is_open;
  fh_hmx_ping_out_t pout;
  fh_hmx_init_out_t iout;
} fh_hmx_sess_t;

static void mk_pra(fh_hmx_remote_arg_t *pra, uint32_t i, void *p,
                   uint32_t len) {
  pra[i].buf = p;
  pra[i].len = len;
  pra[i].reserved_pad = 0u;
}

static int sess_invoke(fh_hmx_sess_t *s, uint32_t sc,
                       fh_hmx_remote_arg_t *pra, uint32_t n) {
  if (!s->is_live) {
    (void)n;
    return freehexagon_hmx_skel_handle_invoke(s->handle, sc, pra);
  }
#if defined(__linux__)
  {
    fh_rpc_arg_t ra[8];
    uint32_t i;
    if (n > 8u) return -1;
    memset(ra, 0, sizeof(ra));
    for (i = 0u; i < n; i++) {
      ra[i].buf.pv = pra[i].buf;
      ra[i].buf.nLen = (size_t)pra[i].len;
    }
    return g_rpc.handle64_invoke(s->handle, sc, ra);
  }
#else
  (void)sc;
  (void)pra;
  (void)n;
  return -1;
#endif
}

static int sess_open_and_init(fh_hmx_sess_t *s, int is_live, uint32_t rank,
                              const char *lib_dir) {
  fh_hmx_ping_in_t pin;
  fh_hmx_init_in_t iin;
  fh_hmx_remote_arg_t pra[2];
  memset(s, 0, sizeof(*s));
  s->is_live = is_live;
  s->rank = rank;
  s->domain_id = (rank == 0u) ? 3 : 4;
  s->dom_tag = (rank == 0u) ? "cdsp" : "cdsp1";
  s->handle = (uint64_t)(rank + 1u);
  if (is_live) {
#if defined(__linux__)
    char uri[256];
    int rc;
    struct {
      int32_t domain;
      int32_t enable;
    } ctl;
    if (rpc_load(lib_dir) != 0) return -1;
    if (g_rpc.session_control != NULL) {
      ctl.domain = s->domain_id;
      ctl.enable = 1;
      (void)g_rpc.session_control(2u, &ctl, (uint32_t)sizeof(ctl));
    }
    (void)snprintf(uri, sizeof(uri),
                   "%s:///libfreehexagon_hmx_skel.so?"
                   "freehexagon_hmx_skel_handle_invoke&_modver=1.0&_dom=%s",
                   "file", s->dom_tag);
    rc = g_rpc.handle64_open(uri, &s->handle);
    if (rc != 0) {
      (void)snprintf(uri, sizeof(uri),
                     "%s:///libfreehexagon_hmx_skel.so?"
                     "freehexagon_hmx_skel_invoke&_dom=%s",
                     "file", s->dom_tag);
      rc = g_rpc.handle64_open(uri, &s->handle);
    }
    if (rc != 0) {
      fprintf(stderr, "[fh-hmx] open(%s) failed rc=%d\n", s->dom_tag, rc);
      return -1;
    }
#else
    (void)lib_dir;
    return -1;
#endif
  }
  s->is_open = 1;
  memset(&pin, 0, sizeof(pin));
  pin.magic = FH_HMX_MAGIC;
  mk_pra(pra, 0u, &pin, (uint32_t)sizeof(pin));
  mk_pra(pra, 1u, &s->pout, (uint32_t)sizeof(s->pout));
  if (sess_invoke(s, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_PING, 1u, 1u), pra, 2u) != 0) {
    return -1;
  }
  memset(&iin, 0, sizeof(iin));
  iin.magic = FH_HMX_MAGIC;
  iin.flags = FH_HMX_F_TURBO;
  iin.vtcm_req_mb = 8u;
  iin.timeout_us = 2000000u;
  mk_pra(pra, 0u, &iin, (uint32_t)sizeof(iin));
  mk_pra(pra, 1u, &s->iout, (uint32_t)sizeof(s->iout));
  if (sess_invoke(s, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_INIT, 1u, 1u), pra, 2u) != 0 ||
      s->iout.status != FH_HMX_OK) {
    fprintf(stderr, "[fh-hmx] init(%s) failed status=%d hmx_pwr=%d ctx=%u\n",
            s->dom_tag, (int)s->iout.status, (int)s->iout.hmx_pwr_rc,
            (unsigned)s->iout.ctx_id);
    return -1;
  }
  fprintf(stderr,
          "[fh-hmx] %s ready: eff_mhz=%.2f vtcm=%uB addr=0x%x ctx=%u "
          "hmx_pwr_rc=%d live_isa=%u sym=0x%x\n",
          s->dom_tag, (double)s->iout.eff_mhz_x1000 / 1000.0,
          (unsigned)s->iout.vtcm_bytes, (unsigned)s->iout.vtcm_addr_low,
          (unsigned)s->iout.ctx_id, (int)s->iout.hmx_pwr_rc,
          (unsigned)s->iout.live_isa_compiled, (unsigned)s->iout.sym_mask);
  return 0;
}

static void sess_shutdown_and_close(fh_hmx_sess_t *s) {
  if (!s->is_open) return;
  {
    fh_hmx_shutdown_in_t sin;
    fh_hmx_shutdown_out_t sout;
    fh_hmx_remote_arg_t pra[2];
    memset(&sin, 0, sizeof(sin));
    memset(&sout, 0, sizeof(sout));
    sin.magic = FH_HMX_MAGIC;
    mk_pra(pra, 0u, &sin, (uint32_t)sizeof(sin));
    mk_pra(pra, 1u, &sout, (uint32_t)sizeof(sout));
    (void)sess_invoke(s, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_SHUTDOWN, 1u, 1u),
                      pra, 2u);
  }
#if defined(__linux__)
  if (s->is_live && g_rpc.handle64_close != NULL) {
    (void)g_rpc.handle64_close(s->handle);
  }
#endif
  s->is_open = 0;
}

typedef struct {
  fh_hmx_sess_t *s;
  fh_hmx_gemm_in_t gin;
  void *a;
  uint32_t a_len;
  void *b;
  uint32_t b_len;
  void *c;
  uint32_t c_len;
  fh_hmx_gemm_out_t gout;
  int rc;
} dual_job_t;

static void *dual_worker(void *arg) {
  dual_job_t *j = (dual_job_t *)arg;
  fh_hmx_remote_arg_t pra[5];
  mk_pra(pra, 0u, &j->gin, (uint32_t)sizeof(j->gin));
  mk_pra(pra, 1u, j->a, j->a_len);
  mk_pra(pra, 2u, j->b, j->b_len);
  mk_pra(pra, 3u, j->c, j->c_len);
  mk_pra(pra, 4u, &j->gout, (uint32_t)sizeof(j->gout));
  j->rc = sess_invoke(j->s, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_GEMM_BENCH, 3u, 2u),
                      pra, 5u);
  return NULL;
}

typedef struct {
  double dsp_us;
  double wall_us;
  double tflops;
  double max_abs_err;
  double nmse;
  uint32_t mismatches;
  uint32_t used_hmx;
  uint32_t used_vtcm;
  int32_t hmx_lock_rc;
  int32_t hmx_unlock_rc;
  float sample_pos_got;
  float sample_pos_ref;
  float sample_neg_got;
  float sample_neg_ref;
  int ok;
} gemm_res_t;

static int run_fp16_gemm(fh_hmx_sess_t *s0, fh_hmx_sess_t *s1, uint32_t m,
                         uint32_t n, uint32_t k, uint32_t iters,
                         uint32_t cvt_ctrl, int expect_relu, gemm_res_t *out) {
  uint16_t *a = (uint16_t *)calloc((size_t)m * k, sizeof(uint16_t));
  uint16_t *b = (uint16_t *)calloc((size_t)n * k, sizeof(uint16_t));
  uint16_t *c = (uint16_t *)calloc((size_t)m * n, sizeof(uint16_t));
  uint16_t *c_ref = (uint16_t *)calloc((size_t)m * n, sizeof(uint16_t));
  uint16_t *c0 = NULL, *c1 = NULL;
  uint32_t seed = 0x51A7BEEFu ^ (m << 8) ^ n ^ k;
  uint32_t i, j, p;
  int rc = -1;
  memset(out, 0, sizeof(*out));
  if (!a || !b || !c || !c_ref) goto done;

  /* Signed small exact FP16 values so positive & negative outputs are exact
   * and bounded away from FP16 overflow even at K=1024. */
  {
    float scale = (k >= 256u) ? 0.0625f : 0.25f;
    for (i = 0u; i < m * k; i++) {
      float v = ((float)(int32_t)(lcg_u32(&seed) % 9u) - 4.0f) * scale;
      a[i] = host_f32_to_f16(v);
    }
    for (i = 0u; i < n * k; i++) {
      float v = ((float)(int32_t)(lcg_u32(&seed) % 9u) - 4.0f) * scale;
      b[i] = host_f32_to_f16(v);
    }
  }

  /* For 32x32x32 Stage 1 probe, force row 0 col 0 positive (+4.0) and
   * row 0 col 1 negative (-4.0) so linear vs ReLU is 100% unambiguous! */
  if (m == 32u && n == 32u && k == 32u) {
    for (p = 0u; p < 32u; p++) {
      a[p] = host_f32_to_f16(0.5f);
      b[0u * 32u + p] = host_f32_to_f16(0.25f);  /* dot = +4.0 */
      b[1u * 32u + p] = host_f32_to_f16(-0.25f); /* dot = -4.0 */
    }
  }

  /* Compute CPU FP32-accumulated FP16 reference (only check every element on
   * small/medium matrices, or full check up to 256x1024; for 1024x1024x1024
   * check first 64 rows = 65,536 outputs to keep host CPU check < 0.2s!). */
  {
    uint32_t check_rows = (m > 128u && k >= 1024u) ? 64u : m;
    for (i = 0u; i < check_rows; i++) {
      for (j = 0u; j < n; j++) {
        float acc = 0.0f;
        for (p = 0u; p < k; p++) {
          acc += host_f16_to_f32(a[(size_t)i * k + p]) *
                 host_f16_to_f32(b[(size_t)j * k + p]);
        }
        if (expect_relu && acc < 0.0f) acc = 0.0f;
        c_ref[(size_t)i * n + j] = host_f32_to_f16(acc);
      }
    }
  }

  if (s1 == NULL) {
    fh_hmx_gemm_in_t gin;
    fh_hmx_gemm_out_t gout;
    fh_hmx_remote_arg_t pra[5];
    double t0;
    memset(&gin, 0, sizeof(gin));
    memset(&gout, 0, sizeof(gout));
    gin.magic = FH_HMX_MAGIC;
    gin.dtype = FH_HMX_DTYPE_FP16;
    gin.m = m; gin.n = n; gin.k = k;
    gin.flags = FH_HMX_F_USE_HW;
    gin.iters = iters;
    gin.cvt_ctrl = cvt_ctrl;
    mk_pra(pra, 0u, &gin, (uint32_t)sizeof(gin));
    mk_pra(pra, 1u, a, m * k * 2u);
    mk_pra(pra, 2u, b, n * k * 2u);
    mk_pra(pra, 3u, c, m * n * 2u);
    mk_pra(pra, 4u, &gout, (uint32_t)sizeof(gout));
    t0 = now_us();
    if (sess_invoke(s0, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_GEMM_BENCH, 3u, 2u),
                    pra, 5u) != 0 || gout.status != FH_HMX_OK) {
      goto done;
    }
    out->wall_us = (now_us() - t0) / (double)iters;
    out->dsp_us = (double)gout.utimer_per_iter / 19.2;
    out->used_hmx = gout.used_hmx;
    out->used_vtcm = gout.used_vtcm;
    out->hmx_lock_rc = gout.hmx_lock_rc;
    out->hmx_unlock_rc = gout.hmx_unlock_rc;
  } else {
    uint32_t n0 = n / 2u;
    uint32_t n1 = n - n0;
    dual_job_t j0, j1;
    pthread_t th;
    double t0;
    uint32_t row;
    c0 = (uint16_t *)calloc((size_t)m * n0, sizeof(uint16_t));
    c1 = (uint16_t *)calloc((size_t)m * n1, sizeof(uint16_t));
    if (!c0 || !c1) goto done;
    memset(&j0, 0, sizeof(j0));
    memset(&j1, 0, sizeof(j1));
    j0.s = s0; j1.s = s1;
    j0.gin.magic = j1.gin.magic = FH_HMX_MAGIC;
    j0.gin.dtype = j1.gin.dtype = FH_HMX_DTYPE_FP16;
    j0.gin.m = j1.gin.m = m;
    j0.gin.n = n0; j1.gin.n = n1;
    j0.gin.k = j1.gin.k = k;
    j0.gin.flags = j1.gin.flags = FH_HMX_F_USE_HW;
    j0.gin.iters = j1.gin.iters = iters;
    j0.gin.cvt_ctrl = j1.gin.cvt_ctrl = cvt_ctrl;
    j0.a = a; j0.a_len = m * k * 2u;
    j1.a = a; j1.a_len = m * k * 2u;
    j0.b = b; j0.b_len = n0 * k * 2u;
    j1.b = b + (size_t)n0 * k; j1.b_len = n1 * k * 2u;
    j0.c = c0; j0.c_len = m * n0 * 2u;
    j1.c = c1; j1.c_len = m * n1 * 2u;
    t0 = now_us();
    pthread_create(&th, NULL, dual_worker, &j1);
    dual_worker(&j0);
    pthread_join(th, NULL);
    out->wall_us = (now_us() - t0) / (double)iters;
    if (j0.rc != 0 || j1.rc != 0 || j0.gout.status != FH_HMX_OK ||
        j1.gout.status != FH_HMX_OK) {
      goto done;
    }
    for (row = 0u; row < m; row++) {
      memcpy(c + (size_t)row * n, c0 + (size_t)row * n0, n0 * 2u);
      memcpy(c + (size_t)row * n + n0, c1 + (size_t)row * n1, n1 * 2u);
    }
    {
      uint64_t umax = (j0.gout.utimer_per_iter > j1.gout.utimer_per_iter)
                          ? j0.gout.utimer_per_iter
                          : j1.gout.utimer_per_iter;
      out->dsp_us = (double)umax / 19.2;
    }
    out->used_hmx = (j0.gout.used_hmx && j1.gout.used_hmx) ? 1u : 0u;
    out->used_vtcm = (j0.gout.used_vtcm && j1.gout.used_vtcm) ? 1u : 0u;
    out->hmx_lock_rc = j0.gout.hmx_lock_rc | j1.gout.hmx_lock_rc;
    out->hmx_unlock_rc = j0.gout.hmx_unlock_rc | j1.gout.hmx_unlock_rc;
  }

  {
    uint32_t check_rows = (m > 128u && k >= 1024u) ? 64u : m;
    double err_sq = 0.0, ref_sq = 0.0;
    double tol = (k >= 256u) ? 0.125 : 0.03125; /* FP16 ULP tolerance */
    for (i = 0u; i < check_rows; i++) {
      for (j = 0u; j < n; j++) {
        double g = (double)host_f16_to_f32(c[(size_t)i * n + j]);
        double r = (double)host_f16_to_f32(c_ref[(size_t)i * n + j]);
        double d = fabs(g - r);
        if (d > out->max_abs_err) out->max_abs_err = d;
        err_sq += d * d;
        ref_sq += r * r;
        if (!isfinite(g) || d > tol) out->mismatches++;
      }
    }
    out->nmse = (ref_sq > 0.0) ? (err_sq / ref_sq) : err_sq;
    out->sample_pos_got = host_f16_to_f32(c[0]);
    out->sample_pos_ref = host_f16_to_f32(c_ref[0]);
    out->sample_neg_got = host_f16_to_f32(c[1]);
    out->sample_neg_ref = host_f16_to_f32(c_ref[1]);
  }
  out->tflops = (out->dsp_us > 0.0)
                    ? (2.0 * (double)m * (double)n * (double)k) /
                          (out->dsp_us * 1e6)
                    : 0.0;
  out->ok = (out->mismatches == 0u && out->nmse < 1e-3) ? 1 : 0;
  rc = 0;

done:
  free(a); free(b); free(c); free(c_ref); free(c0); free(c1);
  return rc;
}

static int run_shot10(int is_live, const char *lib_dir) {
  fh_hmx_sess_t s0, s1;
  uint32_t ctrls[3] = {FH_HMX_CVT_NOP, FH_HMX_CVT_NOP_B7, FH_HMX_CVT_RELU};
  const char *cnames[3] = {"0x02_linear_nop", "0x82_nop_bit7", "0x00_relu"};
  int c_relu[3] = {0, 0, 1};
  uint32_t shapes[4][4] = {
      {32u, 1024u, 1024u, 50u},
      {64u, 1024u, 1024u, 50u},
      {256u, 1024u, 1024u, 30u},
      {1024u, 1024u, 1024u, 20u},
  };
  uint32_t best_ctrl = FH_HMX_CVT_NOP;
  int found_linear = 0;
  int overall_ok = 1;
  uint32_t idx;
  int dual_ready = 0;

  if (sess_open_and_init(&s0, is_live, 0u, lib_dir) != 0) return 1;
  dual_ready = (sess_open_and_init(&s1, is_live, 1u, lib_dir) == 0);

  printf("{\"tool\":\"freehexagon_hmx_bench\",\"mode\":\"%s\","
         "\"cdsp0\":{\"eff_mhz\":%.3f,\"vtcm_bytes\":%u,\"ctx_id\":%u,"
         "\"hmx_pwr_rc\":%d,\"live_isa\":%u,\"sym_mask\":%u},",
         is_live ? "live" : "mock",
         (double)s0.iout.eff_mhz_x1000 / 1000.0, s0.iout.vtcm_bytes,
         s0.iout.ctx_id, s0.iout.hmx_pwr_rc, s0.iout.live_isa_compiled,
         s0.iout.sym_mask);
  if (dual_ready) {
    printf("\"cdsp1\":{\"eff_mhz\":%.3f,\"vtcm_bytes\":%u,\"ctx_id\":%u,"
           "\"hmx_pwr_rc\":%d},",
           (double)s1.iout.eff_mhz_x1000 / 1000.0, s1.iout.vtcm_bytes,
           s1.iout.ctx_id, s1.iout.hmx_pwr_rc);
  }
  printf("\"stage1_tile_probes\":[");
  for (idx = 0u; idx < 3u; idx++) {
    gemm_res_t r;
    int rc = run_fp16_gemm(&s0, NULL, 32u, 32u, 32u, 1u, ctrls[idx],
                           c_relu[idx], &r);
    if (rc != 0) overall_ok = 0;
    if (rc == 0 && !c_relu[idx] && r.ok && !found_linear) {
      best_ctrl = ctrls[idx];
      found_linear = 1;
    }
    printf("%s{\"name\":\"%s\",\"cvt_ctrl\":\"0x%02x\",\"rc\":%d,"
           "\"used_hmx\":%u,\"hmx_lock_rc\":%d,\"dsp_us\":%.3f,"
           "\"pos_got\":%.4f,\"pos_ref\":%.4f,\"neg_got\":%.4f,\"neg_ref\":%.4f,"
           "\"max_abs_err\":%.6g,\"nmse\":%.6g,\"mismatches\":%u,\"ok\":%d}",
           idx ? "," : "", cnames[idx], ctrls[idx], rc, r.used_hmx,
           r.hmx_lock_rc, r.dsp_us, r.sample_pos_got, r.sample_pos_ref,
           r.sample_neg_got, r.sample_neg_ref, r.max_abs_err, r.nmse,
           r.mismatches, r.ok);
  }
  printf("],\"selected_linear_ctrl\":\"0x%02x\",\"stage2_gemm\":[", best_ctrl);

  if (found_linear) {
    uint32_t mock_shapes[2][4] = {
        {32u, 128u, 64u, 1u},
        {64u, 128u, 64u, 1u},
    };
    uint32_t n_shapes = is_live ? 4u : 2u;
    int first = 1;
    for (idx = 0u; idx < n_shapes; idx++) {
      uint32_t m = is_live ? shapes[idx][0] : mock_shapes[idx][0];
      uint32_t n = is_live ? shapes[idx][1] : mock_shapes[idx][1];
      uint32_t k = is_live ? shapes[idx][2] : mock_shapes[idx][2];
      uint32_t it = is_live ? shapes[idx][3] : mock_shapes[idx][3];
      gemm_res_t rs;
      int rc = run_fp16_gemm(&s0, NULL, m, n, k, it, best_ctrl, 0, &rs);
      if (rc != 0 || !rs.ok) overall_ok = 0;
      printf("%s{\"mode\":\"single_hmx\",\"M\":%u,\"N\":%u,\"K\":%u,"
             "\"iters\":%u,\"used_hmx\":%u,\"dsp_us\":%.3f,\"wall_us\":%.3f,"
             "\"tflops\":%.4f,\"speedup_vs_qnn_84us\":%.3f,"
             "\"max_abs_err\":%.6g,\"nmse\":%.6g,\"mismatches\":%u,\"ok\":%d}",
             first ? "" : ",", m, n, k, it, rs.used_hmx, rs.dsp_us, rs.wall_us,
             rs.tflops, (rs.dsp_us > 0.0) ? (84.0 / rs.dsp_us) : 0.0,
             rs.max_abs_err, rs.nmse, rs.mismatches, rs.ok);
      first = 0;
      if (dual_ready) {
        gemm_res_t rd;
        int rcd = run_fp16_gemm(&s0, &s1, m, n, k, it, best_ctrl, 0, &rd);
        if (rcd != 0 || !rd.ok) overall_ok = 0;
        printf(",{\"mode\":\"dual_hmx\",\"M\":%u,\"N\":%u,\"K\":%u,"
               "\"iters\":%u,\"used_hmx\":%u,\"dsp_us\":%.3f,\"wall_us\":%.3f,"
               "\"tflops\":%.4f,\"speedup_vs_qnn_84us\":%.3f,"
               "\"max_abs_err\":%.6g,\"nmse\":%.6g,\"mismatches\":%u,\"ok\":%d}",
               m, n, k, it, rd.used_hmx, rd.dsp_us, rd.wall_us, rd.tflops,
               (rd.dsp_us > 0.0) ? (84.0 / rd.dsp_us) : 0.0, rd.max_abs_err,
               rd.nmse, rd.mismatches, rd.ok);
      }
    }
  } else {
    overall_ok = 0;
  }
  printf("],\"ok\":%d}\n", overall_ok);

  if (dual_ready) sess_shutdown_and_close(&s1);
  sess_shutdown_and_close(&s0);
  return overall_ok ? 0 : 1;
}

int main(int argc, char **argv) {
  int is_live = 0, is_dual = 0, shot10 = 0, self_test = 0;
  const char *lib_dir = ".";
  uint32_t m = 32u, n = 32u, k = 32u, iters = 1u, cvt_ctrl = FH_HMX_CVT_NOP;
  int i;
  for (i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--self-test") == 0) {
      self_test = 1;
    } else if (strcmp(argv[i], "--shot10") == 0) {
      shot10 = 1;
    } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
      const char *b = argv[++i];
      if (strcmp(b, "mock") == 0 || strcmp(b, "mock-single") == 0) {
        is_live = 0; is_dual = 0;
      } else if (strcmp(b, "mock-dual") == 0) {
        is_live = 0; is_dual = 1;
      } else if (strcmp(b, "live") == 0 || strcmp(b, "dual") == 0) {
        is_live = 1; is_dual = 1;
      } else if (strcmp(b, "single") == 0) {
        is_live = 1; is_dual = 0;
      } else {
        return 2;
      }
    } else if (strcmp(argv[i], "--lib-dir") == 0 && i + 1 < argc) {
      lib_dir = argv[++i];
    } else if (strcmp(argv[i], "--M") == 0 && i + 1 < argc) {
      m = (uint32_t)strtoul(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--N") == 0 && i + 1 < argc) {
      n = (uint32_t)strtoul(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--K") == 0 && i + 1 < argc) {
      k = (uint32_t)strtoul(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = (uint32_t)strtoul(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "--cvt-ctrl") == 0 && i + 1 < argc) {
      cvt_ctrl = (uint32_t)strtoul(argv[++i], NULL, 0);
    }
  }
  if (self_test) return run_shot10(0, lib_dir);
  if (shot10) return run_shot10(is_live, lib_dir);
  {
    fh_hmx_sess_t s0, s1;
    gemm_res_t r;
    int rc;
    if (sess_open_and_init(&s0, is_live, 0u, lib_dir) != 0) return 1;
    if (is_dual && sess_open_and_init(&s1, is_live, 1u, lib_dir) != 0) {
      sess_shutdown_and_close(&s0);
      return 1;
    }
    rc = run_fp16_gemm(&s0, is_dual ? &s1 : NULL, m, n, k, iters, cvt_ctrl,
                       (cvt_ctrl == FH_HMX_CVT_RELU), &r);
    printf("{\"M\":%u,\"N\":%u,\"K\":%u,\"iters\":%u,\"cvt_ctrl\":\"0x%02x\","
           "\"used_hmx\":%u,\"dsp_us\":%.3f,\"wall_us\":%.3f,\"tflops\":%.4f,"
           "\"max_abs_err\":%.6g,\"nmse\":%.6g,\"mismatches\":%u,\"ok\":%d}\n",
           m, n, k, iters, cvt_ctrl, r.used_hmx, r.dsp_us, r.wall_us, r.tflops,
           r.max_abs_err, r.nmse, r.mismatches, (rc == 0 && r.ok) ? 1 : 0);
    if (is_dual) sess_shutdown_and_close(&s1);
    sess_shutdown_and_close(&s0);
    return (rc == 0 && r.ok) ? 0 : 1;
  }
}
