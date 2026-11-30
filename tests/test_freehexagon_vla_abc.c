/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * test_freehexagon_vla_abc.c - Fast deterministic offline unit & parity test
 * for the clean-room heterogeneous VLA 3-arm A/B/C DSP skeleton, ABI, and
 * embedded Vulkan 1.2 SPIR-V shaders.
 */

#include "freehexagon_vla_abi.h"
#include "vla_spirv_embed.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float test_f16_to_f32(uint16_t h) {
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

static uint16_t test_f32_to_f16(float f) {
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

static uint32_t crouton_idx(uint32_t m, uint32_t c) {
  return (((m >> 2) & 7u) << 7) | (((m >> 1) & 1u) << 6) |
         ((c & 31u) << 1) | (m & 1u);
}

static void mk_pra(fh_vla_remote_arg_t *pra, uint32_t i, void *p, uint32_t len) {
  pra[i].buf = p;
  pra[i].len = len;
  pra[i].reserved_pad = 0u;
}

static int check_spirv_embeds(void) {
  const uint32_t *blobs[3] = {
      g_vla_stem_crouton_spv, g_vla_stem_rowmajor_spv, g_vla_proj_crouton_spv};
  const size_t counts[3] = {
      g_vla_stem_crouton_spv_words, g_vla_stem_rowmajor_spv_words,
      g_vla_proj_crouton_spv_words};
  size_t i;
  for (i = 0u; i < 3u; i++) {
    if (counts[i] < 16u || blobs[i][0] != 0x07230203u) {
      fprintf(stderr, "FAIL: bad SPIR-V header at shader %zu\n", i);
      return 1;
    }
  }
  return 0;
}

int main(void) {
  fh_vla_ping_in_t pin;
  fh_vla_ping_out_t pout;
  fh_vla_init_in_t iin;
  fh_vla_init_out_t iout;
  fh_vla_load_in_t lin;
  fh_vla_load_out_t lout;
  fh_vla_run_in_t rin;
  fh_vla_run_out_t rout;
  fh_vla_shutdown_in_t sin;
  fh_vla_shutdown_out_t sout;
  fh_vla_remote_arg_t pra[3];
  uint16_t *wproj = NULL;
  uint16_t *a_crouton = NULL;
  uint16_t *c_crouton = NULL;
  uint16_t *a_row = NULL;
  uint32_t m = 32u, n = FH_VLA_N, k = FH_VLA_K;
  uint32_t i, j, r, c, kt, nt, mismatches = 0u;
  double max_abs_err = 0.0;
  int rc = 1;

  if (check_spirv_embeds() != 0) return 1;

  /* 1. Fail-closed invalid magic check. */
  memset(&pin, 0, sizeof(pin));
  memset(&pout, 0, sizeof(pout));
  pin.magic = 0xDEADBEEFu;
  mk_pra(pra, 0u, &pin, (uint32_t)sizeof(pin));
  mk_pra(pra, 1u, &pout, (uint32_t)sizeof(pout));
  if (freehexagon_vla_skel_handle_invoke(
          1u, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_PING, 1u, 1u), pra) !=
      FH_VLA_EBADPARM) {
    fprintf(stderr, "FAIL: bad magic was not rejected\n");
    return 1;
  }

  /* 2. PING + INIT. */
  pin.magic = FH_VLA_MAGIC;
  if (freehexagon_vla_skel_handle_invoke(
          1u, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_PING, 1u, 1u), pra) !=
          FH_VLA_OK ||
      pout.magic != FH_VLA_MAGIC || pout.abi_version != FH_VLA_ABI_VERSION) {
    fprintf(stderr, "FAIL: PING failed\n");
    return 1;
  }

  memset(&iin, 0, sizeof(iin));
  memset(&iout, 0, sizeof(iout));
  iin.magic = FH_VLA_MAGIC;
  iin.flags = FH_VLA_F_TURBO;
  iin.vtcm_req_mb = 8u;
  iin.timeout_us = 2000000u;
  mk_pra(pra, 0u, &iin, (uint32_t)sizeof(iin));
  mk_pra(pra, 1u, &iout, (uint32_t)sizeof(iout));
  if (freehexagon_vla_skel_handle_invoke(
          1u, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_INIT, 1u, 1u), pra) !=
          FH_VLA_OK ||
      iout.status != FH_VLA_OK || iout.vtcm_bytes < FH_VLA_VTCM_NEED) {
    fprintf(stderr, "FAIL: INIT failed status=%d vtcm=%u\n", (int)iout.status,
            (unsigned)iout.vtcm_bytes);
    return 1;
  }

  /* 3. Allocate deterministic FP16 weights + one 32x1024 activation tile row. */
  wproj = (uint16_t *)calloc((size_t)n * k, sizeof(uint16_t));
  a_row = (uint16_t *)calloc((size_t)m * k, sizeof(uint16_t));
  a_crouton = (uint16_t *)calloc((size_t)m * k, sizeof(uint16_t));
  c_crouton = (uint16_t *)calloc((size_t)m * n, sizeof(uint16_t));
  if (!wproj || !a_row || !a_crouton || !c_crouton) goto out;

  for (j = 0u; j < n; j++) {
    for (i = 0u; i < k; i++) {
      float v = ((float)((int)((j * 17u + i * 31u) % 15u) - 7)) * 0.015625f;
      wproj[(size_t)j * k + i] = test_f32_to_f16(v);
    }
  }
  for (r = 0u; r < m; r++) {
    for (c = 0u; c < k; c++) {
      float v = ((float)((int)((r * 13u + c * 7u) % 11u) - 5)) * 0.03125f;
      uint16_t h = test_f32_to_f16(v);
      a_row[(size_t)r * k + c] = h;
      kt = c >> 5;
      a_crouton[(size_t)kt * 1024u + crouton_idx(r & 31u, c & 31u)] = h;
    }
  }

  /* 4. LOAD_WEIGHTS into VTCM. */
  memset(&lin, 0, sizeof(lin));
  memset(&lout, 0, sizeof(lout));
  lin.magic = FH_VLA_MAGIC;
  lin.n = n;
  lin.k = k;
  mk_pra(pra, 0u, &lin, (uint32_t)sizeof(lin));
  mk_pra(pra, 1u, wproj, FH_VLA_WPROJ_BYTES);
  mk_pra(pra, 2u, &lout, (uint32_t)sizeof(lout));
  if (freehexagon_vla_skel_handle_invoke(
          1u, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_LOAD_WEIGHTS, 2u, 1u), pra) !=
          FH_VLA_OK ||
      lout.status != FH_VLA_OK || lout.used_vtcm != 1u) {
    fprintf(stderr, "FAIL: LOAD_WEIGHTS failed status=%d\n", (int)lout.status);
    goto out;
  }

  /* 5. RUN_PROJ with crouton-packed A and verify bit-exact parity vs scalar ref. */
  memset(&rin, 0, sizeof(rin));
  memset(&rout, 0, sizeof(rout));
  rin.magic = FH_VLA_MAGIC;
  rin.m = m;
  rin.n = n;
  rin.k = k;
  rin.mt_start = 0u;
  rin.mt_count = 1u;
  rin.dsp_va_a = (uint64_t)(uintptr_t)a_crouton;
  rin.dsp_va_c = (uint64_t)(uintptr_t)c_crouton;
  mk_pra(pra, 0u, &rin, (uint32_t)sizeof(rin));
  mk_pra(pra, 1u, &rout, (uint32_t)sizeof(rout));
  if (freehexagon_vla_skel_handle_invoke(
          1u, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_RUN_PROJ, 1u, 1u), pra) !=
          FH_VLA_OK ||
      rout.status != FH_VLA_OK) {
    fprintf(stderr, "FAIL: RUN_PROJ failed status=%d\n", (int)rout.status);
    goto out;
  }

  for (r = 0u; r < m; r++) {
    for (j = 0u; j < n; j++) {
      float acc = 0.0f;
      uint16_t ref_h, got_h;
      double err;
      for (i = 0u; i < k; i++) {
        acc += test_f16_to_f32(a_row[(size_t)r * k + i]) *
               test_f16_to_f32(wproj[(size_t)j * k + i]);
      }
      ref_h = test_f32_to_f16(acc);
      nt = j >> 5;
      got_h = c_crouton[(size_t)nt * 1024u + crouton_idx(r & 31u, j & 31u)];
      err = fabs((double)test_f16_to_f32(got_h) - (double)test_f16_to_f32(ref_h));
      if (err > max_abs_err) max_abs_err = err;
      if (got_h != ref_h) mismatches++;
    }
  }
  if (mismatches != 0u || max_abs_err > 1e-6) {
    fprintf(stderr, "FAIL: parity mismatches=%u max_abs_err=%g\n",
            (unsigned)mismatches, max_abs_err);
    goto out;
  }

  /* 6. Fail-closed invalid run dimensions (m not multiple of 32). */
  rin.m = 33u;
  memset(&rout, 0, sizeof(rout));
  (void)freehexagon_vla_skel_handle_invoke(
      1u, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_RUN_PROJ, 1u, 1u), pra);
  if (rout.status != FH_VLA_EBADPARM) {
    fprintf(stderr, "FAIL: unaligned m=33 was not rejected\n");
    goto out;
  }

  /* 7. Clean SHUTDOWN. */
  memset(&sin, 0, sizeof(sin));
  memset(&sout, 0, sizeof(sout));
  sin.magic = FH_VLA_MAGIC;
  mk_pra(pra, 0u, &sin, (uint32_t)sizeof(sin));
  mk_pra(pra, 1u, &sout, (uint32_t)sizeof(sout));
  if (freehexagon_vla_skel_handle_invoke(
          1u, FH_VLA_SCALARS_MAKE(FH_VLA_METHOD_SHUTDOWN, 1u, 1u), pra) !=
          FH_VLA_OK ||
      sout.status != FH_VLA_OK) {
    fprintf(stderr, "FAIL: SHUTDOWN failed\n");
    goto out;
  }

  printf("test_freehexagon_vla_abc: PASS (3 SPIR-V blobs, 32x1024x1024 bit-exact, 0 mismatches)\n");
  rc = 0;

out:
  free(wproj);
  free(a_row);
  free(a_crouton);
  free(c_crouton);
  return rc;
}
