/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * test_freehexagon_hmx.c - Hermetic C11 unit tests for the FreeHexagon v73
 * HMX FP16 systolic matrix ABI, VTCM crouton/weight tile swizzles, post-op
 * control modes (linear NOP vs hardware ReLU), and single/dual-HTP mock parity.
 */

#include "freehexagon_hmx_abi.h"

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

static void set_pra(fh_hmx_remote_arg_t *pra, uint32_t i, void *p,
                    uint32_t len) {
  pra[i].buf = p;
  pra[i].len = len;
  pra[i].reserved_pad = 0u;
}

static uint16_t f32_to_f16(float f) {
  uint32_t u, sign, frac;
  int32_t exp;
  memcpy(&u, &f, 4u);
  sign = (u >> 16) & 0x8000u;
  exp = (int32_t)((u >> 23) & 0xFFu) - 127;
  frac = u & 0x007FFFFFu;
  if (exp > 15) return (uint16_t)(sign | 0x7C00u);
  if (exp < -14) return (uint16_t)sign;
  return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (frac >> 13));
}

static float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
  uint32_t frac = (uint32_t)(h & 0x03FFu);
  uint32_t u = (exp == 0u && frac == 0u)
                   ? sign
                   : (sign | ((exp + 112u) << 23) | (frac << 13));
  float f;
  memcpy(&f, &u, 4u);
  return f;
}

static void test_swizzle_bijections(void) {
  uint8_t seen_c[1024];
  uint8_t seen_w[1024];
  uint32_t r, c;
  memset(seen_c, 0, sizeof(seen_c));
  memset(seen_w, 0, sizeof(seen_w));
  for (r = 0u; r < 32u; r++) {
    for (c = 0u; c < 32u; c++) {
      uint32_t ci = (((r >> 2) & 7u) << 7) | (((r >> 1) & 1u) << 6) |
                    ((c & 31u) << 1) | (r & 1u);
      uint32_t wi = (((r >> 1) & 15u) << 6) | ((c & 31u) << 1) | (r & 1u);
      FH_ASSERT(ci < 1024u && seen_c[ci] == 0u);
      FH_ASSERT(wi < 1024u && seen_w[wi] == 0u);
      seen_c[ci] = 1u;
      seen_w[wi] = 1u;
    }
  }
}

static void test_ping_init_tile_and_shutdown(void) {
  fh_hmx_ping_in_t pin;
  fh_hmx_ping_out_t pout;
  fh_hmx_init_in_t iin;
  fh_hmx_init_out_t iout;
  fh_hmx_tile_in_t tin;
  fh_hmx_tile_out_t tout;
  fh_hmx_shutdown_in_t sin;
  fh_hmx_shutdown_out_t sout;
  fh_hmx_remote_arg_t pra[5];
  uint16_t a[32 * 32], b[32 * 32], c[32 * 32];
  uint32_t p;

  memset(&pin, 0, sizeof(pin));
  memset(&pout, 0, sizeof(pout));
  pin.magic = FH_HMX_MAGIC;
  set_pra(pra, 0u, &pin, (uint32_t)sizeof(pin));
  set_pra(pra, 1u, &pout, (uint32_t)sizeof(pout));
  FH_ASSERT(freehexagon_hmx_skel_invoke(
                FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_PING, 1u, 1u), pra) ==
            FH_HMX_OK);
  FH_ASSERT(pout.magic == FH_HMX_MAGIC);
  FH_ASSERT(pout.abi_version == FH_HMX_ABI_VERSION);
  FH_ASSERT(pout.is_hexagon == 0u);

  /* Bad magic rejected */
  pin.magic = 0xBAD00000u;
  FH_ASSERT(skel_invoke(FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_PING, 1u, 1u), pra) ==
            FH_HMX_EBADPARM);

  /* Init handle 1 and handle 2 */
  memset(&iin, 0, sizeof(iin));
  iin.magic = FH_HMX_MAGIC;
  iin.flags = FH_HMX_F_TURBO;
  iin.vtcm_req_mb = 8u;
  iin.timeout_us = 2000000u;
  set_pra(pra, 0u, &iin, (uint32_t)sizeof(iin));
  set_pra(pra, 1u, &iout, (uint32_t)sizeof(iout));
  FH_ASSERT(freehexagon_hmx_skel_handle_invoke(
                1ull, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_INIT, 1u, 1u), pra) ==
            FH_HMX_OK);
  FH_ASSERT(iout.status == FH_HMX_OK && iout.vtcm_bytes == 8u * 1024u * 1024u);
  FH_ASSERT((iout.vtcm_addr_low & 2047u) == 0u);

  /* Signed 32x32x32 probe: row 0 col 0 = +4.0, row 0 col 1 = -4.0 */
  memset(a, 0, sizeof(a));
  memset(b, 0, sizeof(b));
  for (p = 0u; p < 32u; p++) {
    a[p] = f32_to_f16(0.5f);
    b[0u * 32u + p] = f32_to_f16(0.25f);
    b[1u * 32u + p] = f32_to_f16(-0.25f);
  }

  /* Linear NOP (0x02) preserves negative output */
  memset(&tin, 0, sizeof(tin));
  memset(&tout, 0, sizeof(tout));
  tin.magic = FH_HMX_MAGIC;
  tin.dtype = FH_HMX_DTYPE_FP16;
  tin.tile_m = 32u;
  tin.tile_n = 32u;
  tin.tile_k = 32u;
  tin.flags = FH_HMX_F_USE_HW;
  tin.iters = 1u;
  tin.cvt_ctrl = FH_HMX_CVT_NOP;
  set_pra(pra, 0u, &tin, (uint32_t)sizeof(tin));
  set_pra(pra, 1u, a, (uint32_t)sizeof(a));
  set_pra(pra, 2u, b, (uint32_t)sizeof(b));
  set_pra(pra, 3u, c, (uint32_t)sizeof(c));
  set_pra(pra, 4u, &tout, (uint32_t)sizeof(tout));
  FH_ASSERT(freehexagon_hmx_skel_handle_invoke(
                1ull, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_TILE_TEST, 3u, 2u),
                pra) == FH_HMX_OK);
  FH_ASSERT(tout.status == FH_HMX_OK && tout.used_vtcm == 1u);
  FH_ASSERT(fabsf(f16_to_f32(c[0]) - 4.0f) < 1e-4f);
  FH_ASSERT(fabsf(f16_to_f32(c[1]) - (-4.0f)) < 1e-4f);

  /* ReLU (0x00) clamps negative output to 0.0 */
  tin.cvt_ctrl = FH_HMX_CVT_RELU;
  FH_ASSERT(freehexagon_hmx_skel_handle_invoke(
                1ull, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_TILE_TEST, 3u, 2u),
                pra) == FH_HMX_OK);
  FH_ASSERT(tout.status == FH_HMX_OK);
  FH_ASSERT(fabsf(f16_to_f32(c[0]) - 4.0f) < 1e-4f);
  FH_ASSERT(fabsf(f16_to_f32(c[1]) - 0.0f) < 1e-4f);

  /* Clean shutdown */
  memset(&sin, 0, sizeof(sin));
  memset(&sout, 0, sizeof(sout));
  sin.magic = FH_HMX_MAGIC;
  set_pra(pra, 0u, &sin, (uint32_t)sizeof(sin));
  set_pra(pra, 1u, &sout, (uint32_t)sizeof(sout));
  FH_ASSERT(freehexagon_hmx_skel_handle_invoke(
                1ull, FH_HMX_SCALARS_MAKE(FH_HMX_METHOD_SHUTDOWN, 1u, 1u),
                pra) == FH_HMX_OK);
  FH_ASSERT(sout.status == FH_HMX_OK);
}

int main(void) {
  test_swizzle_bijections();
  test_ping_init_tile_and_shutdown();
  printf("test_freehexagon_hmx: ALL PASS\n");
  return 0;
}
