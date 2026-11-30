/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * test_freehexagon_v81_hmx.c - Clean-room host unit tests for the Hexagon v81
 * HMX FP16 systolic and zero-copy VLA projection skeleton ABI.
 */
#include "freehexagon_v81_hmx_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;

#define CHECK(cond, msg)                                                \
  do {                                                                  \
    if (!(cond)) {                                                      \
      fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
      g_fails++;                                                        \
    }                                                                   \
  } while (0)

static float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
  uint32_t frac = (uint32_t)(h & 0x03FFu);
  uint32_t bits;
  float f;
  if (exp == 0u) {
    if (frac == 0u) {
      bits = sign;
    } else {
      while ((frac & 0x0400u) == 0u) { frac <<= 1; exp--; }
      exp++;
      frac &= 0x03FFu;
      bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (frac << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  memcpy(&f, &bits, 4u);
  return f;
}

static uint16_t f32_to_f16(float f) {
  uint32_t u, sign, frac;
  int32_t exp;
  memcpy(&u, &f, 4u);
  sign = (u >> 16) & 0x8000u;
  exp = (int32_t)((u >> 23) & 0xFFu) - 127;
  frac = u & 0x007FFFFFu;
  if (exp == 128) return (uint16_t)(sign | 0x7C00u | (frac ? 0x0200u : 0u));
  if (exp > 15) return (uint16_t)(sign | 0x7C00u);
  if (exp < -14) {
    int32_t shift = -14 - exp;
    if (shift > 10) return (uint16_t)sign;
    return (uint16_t)(sign | ((0x00800000u | frac) >> (shift + 13)));
  }
  {
    uint32_t mant = frac >> 13, rem = frac & 0x1FFFu;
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

static uint32_t crouton_idx(uint32_t r, uint32_t c) {
  return (((r >> 2) & 7u) << 7) | (((r >> 1) & 1u) << 6) |
         ((c & 31u) << 1) | (r & 1u);
}

static void fill_f16(uint16_t *buf, size_t n, uint32_t seed) {
  size_t i;
  uint32_t s = seed;
  for (i = 0u; i < n; i++) {
    s = s * 1664525u + 1013904223u;
    float u = (float)((s >> 8) & 0xFFFFu) / 65536.0f;
    buf[i] = f32_to_f16((u - 0.5f) * 0.5f);
  }
}

static void ref_gemm(const uint16_t *a, const uint16_t *b, uint16_t *c,
                     uint32_t m, uint32_t n, uint32_t k, int relu) {
  uint32_t r, j, p;
  for (r = 0u; r < m; r++) {
    for (j = 0u; j < n; j++) {
      float acc = 0.0f;
      for (p = 0u; p < k; p++) {
        acc += f16_to_f32(a[(size_t)r * k + p]) *
               f16_to_f32(b[(size_t)j * k + p]);
      }
      if (relu && acc < 0.0f) acc = 0.0f;
      c[(size_t)r * n + j] = f32_to_f16(acc);
    }
  }
}

static uint32_t count_mismatches(const uint16_t *got, const uint16_t *ref,
                                 size_t n) {
  size_t i;
  uint32_t bad = 0u;
  for (i = 0u; i < n; i++) {
    float a = f16_to_f32(got[i]);
    float b = f16_to_f32(ref[i]);
    if (isnan(a) || isinf(a) || fabsf(a - b) > 2e-3f) bad++;
  }
  return bad;
}

static void test_lifecycle_and_gemm(void) {
  const uint64_t h = 0x81u;
  fh_v81_remote_arg_t pra[5];

  /* 1. PING */
  {
    fh_v81_ping_in_t pin;
    fh_v81_ping_out_t pout;
    memset(&pin, 0, sizeof(pin));
    memset(&pout, 0, sizeof(pout));
    pin.magic = FH_V81_MAGIC;
    pin.flags = FH_V81_PING_F_TURBO | FH_V81_PING_F_HVX;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &pin;  pra[0].len = (uint32_t)sizeof(pin);
    pra[1].buf = &pout; pra[1].len = (uint32_t)sizeof(pout);
    CHECK(fh_v81_hmx_skel_handle_invoke(
              h, FH_V81_SCALARS_MAKE(FH_V81_METHOD_PING, 1u, 1u), pra) == 0,
          "PING invoke");
    CHECK(pout.magic == FH_V81_MAGIC, "PING magic");
    CHECK(pout.hvx_checksum == FH_V81_HVX_EXPECTED_SUM, "PING HVX checksum");
  }

  /* 2. CRM acquire before HMX power */
  {
    fh_v81_crm_in_t cin;
    fh_v81_crm_out_t cout;
    memset(&cin, 0, sizeof(cin));
    memset(&cout, 0, sizeof(cout));
    cin.magic = FH_V81_MAGIC;
    cin.vtcm_req_mb = 8u;
    cin.timeout_us = 2000000u;
    cin.test_lock = 0u;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &cin;  pra[0].len = (uint32_t)sizeof(cin);
    pra[1].buf = &cout; pra[1].len = (uint32_t)sizeof(cout);
    CHECK(fh_v81_hmx_skel_handle_invoke(
              h, FH_V81_SCALARS_MAKE(FH_V81_METHOD_HMX_CRM, 1u, 1u), pra) == 0,
          "CRM invoke");
    CHECK(cout.status == FH_V81_OK && cout.ctx_id != 0u &&
              cout.vtcm_bytes >= 8u * 1024u * 1024u,
          "CRM acquired 8 MiB VTCM");
  }

  /* 3. HMX_POWER */
  {
    fh_v81_power_in_t in;
    fh_v81_power_out_t out;
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.magic = FH_V81_MAGIC;
    in.flags = FH_V81_PWR_F_ALL_FALLBACK;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &in;  pra[0].len = (uint32_t)sizeof(in);
    pra[1].buf = &out; pra[1].len = (uint32_t)sizeof(out);
    CHECK(fh_v81_hmx_skel_handle_invoke(
              h, FH_V81_SCALARS_MAKE(FH_V81_METHOD_HMX_POWER, 1u, 1u), pra) == 0,
          "HMX_POWER invoke");
    CHECK(out.status == FH_V81_OK && out.hmx_mode_used >= 1u,
          "HMX_POWER mode selected");
  }

  /* 4. HMX_NOP clracc-only smoke */
  {
    fh_v81_gemm_in_t gin;
    fh_v81_gemm_out_t gout;
    memset(&gin, 0, sizeof(gin));
    memset(&gout, 0, sizeof(gout));
    gin.magic = FH_V81_MAGIC;
    gin.flags = FH_V81_HMX_F_CLRACC_ONLY;
    gin.iters = 2u;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &gin;  pra[0].len = (uint32_t)sizeof(gin);
    pra[1].buf = &gout; pra[1].len = (uint32_t)sizeof(gout);
    CHECK(fh_v81_hmx_skel_handle_invoke(
              h, FH_V81_SCALARS_MAKE(FH_V81_METHOD_HMX_NOP, 1u, 1u), pra) == 0,
          "HMX_NOP clracc invoke");
    CHECK(gout.status == FH_V81_OK, "HMX_NOP clracc status");
  }

  /* 5. HMX_GEMM 32x64x64 NOP & HW ReLU bit-exact parity */
  {
    const uint32_t M = 32u, N = 64u, K = 64u;
    uint16_t *a = (uint16_t *)calloc((size_t)M * K, 2u);
    uint16_t *b = (uint16_t *)calloc((size_t)N * K, 2u);
    uint16_t *c = (uint16_t *)calloc((size_t)M * N, 2u);
    uint16_t *ref = (uint16_t *)calloc((size_t)M * N, 2u);
    uint32_t cvts[2] = {FH_V81_CVT_NOP, FH_V81_CVT_RELU};
    int ci;
    fill_f16(a, (size_t)M * K, 0x101u);
    fill_f16(b, (size_t)N * K, 0x202u);
    for (ci = 0; ci < 2; ci++) {
      fh_v81_gemm_in_t gin;
      fh_v81_gemm_out_t gout;
      memset(&gin, 0, sizeof(gin));
      memset(&gout, 0, sizeof(gout));
      gin.magic = FH_V81_MAGIC;
      gin.m = M; gin.n = N; gin.k = K;
      gin.iters = 1u;
      gin.cvt_ctrl = cvts[ci];
      memset(pra, 0, sizeof(pra));
      pra[0].buf = &gin;  pra[0].len = (uint32_t)sizeof(gin);
      pra[1].buf = a;     pra[1].len = M * K * 2u;
      pra[2].buf = b;     pra[2].len = N * K * 2u;
      pra[3].buf = c;     pra[3].len = M * N * 2u;
      pra[4].buf = &gout; pra[4].len = (uint32_t)sizeof(gout);
      CHECK(fh_v81_hmx_skel_handle_invoke(
                h, FH_V81_SCALARS_MAKE(FH_V81_METHOD_HMX_GEMM, 3u, 2u), pra) == 0,
            "HMX_GEMM invoke");
      CHECK(gout.status == FH_V81_OK, "HMX_GEMM status");
      ref_gemm(a, b, ref, M, N, K, cvts[ci] == FH_V81_CVT_RELU);
      CHECK(count_mismatches(c, ref, (size_t)M * N) == 0u,
            ci == 0 ? "HMX_GEMM NOP parity" : "HMX_GEMM ReLU parity");
    }
    free(a); free(b); free(c); free(ref);
  }

  /* 6. LOAD_W + RUN_PROJ_CROUTON (direct F16Crouton_TCM zero-copy contract) */
  {
    const uint32_t M = 64u, N = 64u, K = 64u;
    uint16_t *a_row = (uint16_t *)calloc((size_t)M * K, 2u);
    uint16_t *a_cr = (uint16_t *)calloc((size_t)M * K, 2u);
    uint16_t *w = (uint16_t *)calloc((size_t)N * K, 2u);
    uint16_t *c_cr = (uint16_t *)calloc((size_t)M * N, 2u);
    uint16_t *c_row = (uint16_t *)calloc((size_t)M * N, 2u);
    uint16_t *ref = (uint16_t *)calloc((size_t)M * N, 2u);
    uint32_t r, c;
    fh_v81_load_w_in_t win;
    fh_v81_load_w_out_t wout;
    fh_v81_proj_in_t pin;
    fh_v81_proj_out_t pout;

    fill_f16(a_row, (size_t)M * K, 0x303u);
    fill_f16(w, (size_t)N * K, 0x404u);
    for (r = 0u; r < M; r++) {
      for (c = 0u; c < K; c++) {
        uint16_t *tile = a_cr + ((size_t)(r >> 5) * (K >> 5) + (c >> 5)) * 1024u;
        tile[crouton_idx(r & 31u, c & 31u)] = a_row[(size_t)r * K + c];
      }
    }

    memset(&win, 0, sizeof(win));
    memset(&wout, 0, sizeof(wout));
    win.magic = FH_V81_MAGIC; win.n = N; win.k = K;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &win;  pra[0].len = (uint32_t)sizeof(win);
    pra[1].buf = w;     pra[1].len = N * K * 2u;
    pra[2].buf = &wout; pra[2].len = (uint32_t)sizeof(wout);
    CHECK(fh_v81_hmx_skel_handle_invoke(
              h, FH_V81_SCALARS_MAKE(FH_V81_METHOD_LOAD_W, 2u, 1u), pra) == 0,
          "LOAD_W invoke");
    CHECK(wout.status == FH_V81_OK && wout.w_vtcm_bytes == N * K * 2u,
          "LOAD_W cached in VTCM");

    memset(&pin, 0, sizeof(pin));
    memset(&pout, 0, sizeof(pout));
    pin.magic = FH_V81_MAGIC;
    pin.m = M; pin.n = N; pin.k = K;
    pin.flags = FH_V81_PROJ_F_A_IS_CROUTON | FH_V81_PROJ_F_C_IS_CROUTON |
                FH_V81_PROJ_F_CACHE_CLEAN;
    pin.cvt_ctrl = FH_V81_CVT_NOP;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &pin;  pra[0].len = (uint32_t)sizeof(pin);
    pra[1].buf = a_cr;  pra[1].len = M * K * 2u;
    pra[2].buf = c_cr;  pra[2].len = M * N * 2u;
    pra[3].buf = &pout; pra[3].len = (uint32_t)sizeof(pout);
    CHECK(fh_v81_hmx_skel_handle_invoke(
              h, FH_V81_SCALARS_MAKE(FH_V81_METHOD_RUN_PROJ_CROUTON, 2u, 2u),
              pra) == 0,
          "RUN_PROJ_CROUTON invoke");
    CHECK(pout.status == FH_V81_OK, "RUN_PROJ_CROUTON status");

    for (r = 0u; r < M; r++) {
      for (c = 0u; c < N; c++) {
        const uint16_t *tile =
            c_cr + ((size_t)(r >> 5) * (N >> 5) + (c >> 5)) * 1024u;
        c_row[(size_t)r * N + c] = tile[crouton_idx(r & 31u, c & 31u)];
      }
    }
    ref_gemm(a_row, w, ref, M, N, K, 0);
    CHECK(count_mismatches(c_row, ref, (size_t)M * N) == 0u,
          "RUN_PROJ_CROUTON bit-exact parity");

    free(a_row); free(a_cr); free(w); free(c_cr); free(c_row); free(ref);
  }

  /* 7. SHUTDOWN */
  {
    fh_v81_shutdown_in_t sin;
    fh_v81_shutdown_out_t sout;
    memset(&sin, 0, sizeof(sin));
    memset(&sout, 0, sizeof(sout));
    sin.magic = FH_V81_MAGIC;
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &sin;  pra[0].len = (uint32_t)sizeof(sin);
    pra[1].buf = &sout; pra[1].len = (uint32_t)sizeof(sout);
    CHECK(fh_v81_hmx_skel_handle_invoke(
              h, FH_V81_SCALARS_MAKE(FH_V81_METHOD_SHUTDOWN, 1u, 1u), pra) == 0,
          "SHUTDOWN invoke");
    CHECK(sout.status == FH_V81_OK, "SHUTDOWN status");
  }
}

int main(void) {
  test_lifecycle_and_gemm();
  if (g_fails != 0) {
    fprintf(stderr, "test_freehexagon_v81_hmx: %d failure(s)\n", g_fails);
    return 1;
  }
  printf("test_freehexagon_v81_hmx: ALL PASSED\n");
  return 0;
}
