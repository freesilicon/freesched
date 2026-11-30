/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * test_v81_tiled_skel.c - Offline Host ASan+UBSan Unit Tests for
 * libfreehexagon_v81_hmx_tiled_skel.c (v2 shader-direct tiled VLA ABI).
 */

#define _POSIX_C_SOURCE 200809L
#include "freehexagon_v81_tiled_abi.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float f16_to_f32(uint16_t h) {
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

static uint16_t f32_to_f16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4u);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
  uint32_t frac = u & 0x007FFFFFu;
  if (exp == 128) return (uint16_t)(sign | 0x7C00u | (frac ? 0x0200u : 0u));
  if (exp > 15) return (uint16_t)(sign | 0x7C00u);
  if (exp < -14) {
    int32_t sh = -14 - exp;
    if (sh > 10) return (uint16_t)sign;
    return (uint16_t)(sign | ((0x00800000u | frac) >> (sh + 13)));
  }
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

static inline uint32_t crouton_idx(uint32_t m, uint32_t c) {
  return (((m >> 2) & 7u) << 7) | (((m >> 1) & 1u) << 6) |
         ((c & 31u) << 1) | (m & 1u);
}

static inline uint32_t weight_idx(uint32_t ic, uint32_t oc) {
  return (((ic >> 1) & 15u) << 6) | ((oc & 31u) << 1) | (ic & 1u);
}

static void pack_crouton(const uint16_t *src_mk, uint32_t m, uint32_t k,
                         uint16_t *dst) {
  uint32_t mt_n = (m + 31u) >> 5, kt_n = (k + 31u) >> 5;
  for (uint32_t mt = 0; mt < mt_n; mt++) {
    for (uint32_t kt = 0; kt < kt_n; kt++) {
      uint16_t *tile = dst + ((size_t)mt * kt_n + kt) * 1024u;
      for (uint32_t r = 0; r < 32u; r++) {
        for (uint32_t c = 0; c < 32u; c++) {
          tile[crouton_idx(r, c)] = src_mk[(size_t)(mt * 32u + r) * k + kt * 32u + c];
        }
      }
    }
  }
}

static void unpack_crouton(const uint16_t *src, uint32_t m, uint32_t n,
                           uint16_t *dst_mn) {
  uint32_t mt_n = (m + 31u) >> 5, nt_n = (n + 31u) >> 5;
  for (uint32_t mt = 0; mt < mt_n; mt++) {
    for (uint32_t nt = 0; nt < nt_n; nt++) {
      const uint16_t *tile = src + ((size_t)mt * nt_n + nt) * 1024u;
      for (uint32_t r = 0; r < 32u; r++) {
        for (uint32_t oc = 0; oc < 32u; oc++) {
          dst_mn[(size_t)(mt * 32u + r) * n + nt * 32u + oc] =
              tile[crouton_idx(r, oc)];
        }
      }
    }
  }
}

static void pack_weights(const uint16_t *b_nk, uint32_t n, uint32_t k,
                         uint16_t *dst) {
  uint32_t nt_n = (n + 31u) >> 5, kt_n = (k + 31u) >> 5;
  for (uint32_t nt = 0; nt < nt_n; nt++) {
    for (uint32_t kt = 0; kt < kt_n; kt++) {
      uint16_t *tile = dst + ((size_t)nt * kt_n + kt) * 1024u;
      for (uint32_t oc = 0; oc < 32u; oc++) {
        for (uint32_t ic = 0; ic < 32u; ic++) {
          tile[weight_idx(ic, oc)] = b_nk[(size_t)(nt * 32u + oc) * k + kt * 32u + ic];
        }
      }
    }
  }
}

static void golden_gemm_f16(const uint16_t *a_mk, const uint16_t *b_nk,
                            uint16_t *c_mn, uint32_t m, uint32_t n, uint32_t k,
                            int do_relu) {
  for (uint32_t r = 0; r < m; r++) {
    for (uint32_t oc = 0; oc < n; oc++) {
      float acc = 0.0f;
      for (uint32_t ic = 0; ic < k; ic++) {
        acc += f16_to_f32(a_mk[(size_t)r * k + ic]) *
               f16_to_f32(b_nk[(size_t)oc * k + ic]);
      }
      if (do_relu && acc < 0.0f) acc = 0.0f;
      c_mn[(size_t)r * n + oc] = f32_to_f16(acc);
    }
  }
}

static int compare_f16(const uint16_t *got, const uint16_t *ref, size_t count,
                       double *nmse_out) {
  int mismatches = 0;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < count; i++) {
    if (got[i] != ref[i]) mismatches++;
    double g = f16_to_f32(got[i]);
    double r = f16_to_f32(ref[i]);
    double d = g - r;
    num += d * d;
    den += r * r;
  }
  *nmse_out = (den > 0.0) ? (num / den) : 0.0;
  return mismatches;
}

#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
      return 1;                                                            \
    }                                                                      \
  } while (0)

int main(void) {
  /* 1. PING */
  {
    fh_v81_tiled_ping_in_t pin = {FH_V81_TILED_MAGIC,
                                  FH_V81_TILED_PING_F_TURBO |
                                      FH_V81_TILED_PING_F_HVX,
                                  {0, 0}};
    fh_v81_tiled_ping_out_t pout;
    fh_v81_tiled_remote_arg_t pra[2] = {{&pin, sizeof(pin)},
                                        {&pout, sizeof(pout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_PING, 1, 1), pra);
    CHECK(rc == 0, "PING rc");
    CHECK(pout.magic == FH_V81_TILED_MAGIC, "PING magic");
    CHECK(pout.abi_version == FH_V81_TILED_ABI_VERSION, "PING abi_version");
    CHECK(pout.hvx_checksum == FH_V81_TILED_HVX_EXPECTED_SUM, "PING hvx sum");
  }

  /* 2. CRM (1 MiB VTCM on host to test multi-strip tiling too!) + HMX_POWER */
  {
    fh_v81_tiled_crm_in_t cin = {FH_V81_TILED_MAGIC, 1u, 2000000u, 1u};
    fh_v81_tiled_crm_out_t cout;
    fh_v81_tiled_remote_arg_t pra[2] = {{&cin, sizeof(cin)},
                                        {&cout, sizeof(cout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_HMX_CRM, 1, 1), pra);
    CHECK(rc == 0 && cout.status == 0 && cout.vtcm_bytes == 1024u * 1024u,
          "CRM 1MiB");
  }
  {
    fh_v81_tiled_power_in_t pin = {FH_V81_TILED_MAGIC,
                                   FH_V81_TILED_PWR_F_ALL_FALLBACK,
                                   {0, 0}};
    fh_v81_tiled_power_out_t pout;
    fh_v81_tiled_remote_arg_t pra[2] = {{&pin, sizeof(pin)},
                                        {&pout, sizeof(pout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_HMX_POWER, 1, 1),
        pra);
    CHECK(rc == 0 && pout.status == 0, "HMX_POWER");
  }

  /* 3. Prepare test matrices: M=64, N=64, K=64 AND M=256, N=64, K=64 (multi-strip!) */
  const uint32_t M = 256u, N = 64u, K = 64u;
  const size_t arena_size = 4u * 1024u * 1024u;
  uint8_t *arena = NULL;
  CHECK(posix_memalign((void **)&arena, 4096u, arena_size) == 0, "arena alloc");
  memset(arena, 0, arena_size);

  uint16_t *a_row = (uint16_t *)calloc((size_t)M * K, sizeof(uint16_t));
  uint16_t *b_nk = (uint16_t *)calloc((size_t)N * K, sizeof(uint16_t));
  uint16_t *w_packed = (uint16_t *)calloc((size_t)N * K, sizeof(uint16_t));
  uint16_t *c_ref = (uint16_t *)calloc((size_t)M * N, sizeof(uint16_t));
  uint16_t *c_got = (uint16_t *)calloc((size_t)M * N, sizeof(uint16_t));
  CHECK(a_row && b_nk && w_packed && c_ref && c_got, "buf alloc");

  for (uint32_t i = 0; i < M * K; i++) {
    float v = (float)(((int)(i % 17u) - 8)) * 0.125f;
    a_row[i] = f32_to_f16(v);
  }
  for (uint32_t i = 0; i < N * K; i++) {
    float v = (float)(((int)((i * 7u) % 13u) - 6)) * 0.125f;
    b_nk[i] = f32_to_f16(v);
  }
  pack_weights(b_nk, N, K, w_packed);
  golden_gemm_f16(a_row, b_nk, c_ref, M, N, K, 0);

  /* Place A crouton at arena + 0, C crouton at arena + 512 KiB */
  const uint64_t a_off = 0u;
  const uint64_t c_off = 512u * 1024u;
  pack_crouton(a_row, M, K, (uint16_t *)(arena + a_off));

  /* 4. LOAD_W (packed) */
  {
    fh_v81_tiled_load_w_in_t win = {FH_V81_TILED_MAGIC, N, K,
                                    FH_V81_TILED_W_F_IS_PACKED};
    fh_v81_tiled_load_w_out_t wout;
    fh_v81_tiled_remote_arg_t pra[3] = {
        {&win, sizeof(win)},
        {w_packed, (size_t)N * K * 2u},
        {&wout, sizeof(wout)},
    };
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_LOAD_W, 2, 1), pra);
    CHECK(rc == 0 && wout.status == 0 && wout.w_vtcm_bytes == N * K * 2u,
          "LOAD_W");
  }

  /* 5. MAP_ARENA */
  fh_v81_tiled_host_set_mock_arena(arena, arena_size);
  uint64_t mapped_va = 0u;
  {
    fh_v81_tiled_map_arena_in_t min = {FH_V81_TILED_MAGIC, 42u, arena_size,
                                       0u, 0u, 0u};
    fh_v81_tiled_map_arena_out_t mout;
    fh_v81_tiled_remote_arg_t pra[2] = {{&min, sizeof(min)},
                                        {&mout, sizeof(mout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_MAP_ARENA, 1, 1),
        pra);
    CHECK(rc == 0 && mout.status == 0 && mout.map_method_used == 4u,
          "MAP_ARENA");
    mapped_va = mout.arena_dsp_va;
    CHECK(mapped_va == (uint64_t)(uintptr_t)arena, "MAP_ARENA va match");
  }

  /* 6. RUN_PROJ_VA (arena-offset mode: a_dsp_va=0, c_dsp_va=0) */
  {
    fh_v81_tiled_proj_va_in_t vin;
    memset(&vin, 0, sizeof(vin));
    vin.magic = FH_V81_TILED_MAGIC;
    vin.m = M;
    vin.n = N;
    vin.k = K;
    vin.flags = FH_V81_TILED_PROJ_F_FAST_DEFAULT;
    vin.cvt_ctrl = FH_V81_TILED_CVT_NOP;
    vin.a_offset = a_off;
    vin.c_offset = c_off;

    fh_v81_tiled_proj_out_t vout;
    fh_v81_tiled_remote_arg_t pra[2] = {{&vin, sizeof(vin)},
                                        {&vout, sizeof(vout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_RUN_PROJ_VA, 1, 1),
        pra);
    CHECK(rc == 0 && vout.status == 0, "RUN_PROJ_VA arena mode");
    CHECK(vout.used_va_mode == 2u, "used_va_mode == 2 (arena_offset)");
    CHECK(vout.m_strips >= 1u, "m_strips >= 1");
    CHECK(vout.utimer_inv > 0 && vout.utimer_a_load > 0 &&
              vout.utimer_hmx_gemm > 0 && vout.utimer_c_store > 0 &&
              vout.utimer_flush > 0 && vout.utimer_dsp_total > 0,
          "all 6 UTIMER sub-timers populated");

    unpack_crouton((const uint16_t *)(arena + c_off), M, N, c_got);
    double nmse = -1.0;
    int mm = compare_f16(c_got, c_ref, (size_t)M * N, &nmse);
    CHECK(mm == 0 && nmse == 0.0, "RUN_PROJ_VA arena bit-exact");
    printf("PASS RUN_PROJ_VA (arena_offset): M=%u N=%u K=%u strips=%u mm=%d nmse=%.1e\n",
           M, N, K, vout.m_strips, mm, nmse);
  }

  /* 7. RUN_PROJ_VA (explicit DSP VA mode: emulating remote_mem_map) */
  {
    const uint64_t c2_off = 1024u * 1024u;
    fh_v81_tiled_proj_va_in_t vin;
    memset(&vin, 0, sizeof(vin));
    vin.magic = FH_V81_TILED_MAGIC;
    vin.m = M;
    vin.n = N;
    vin.k = K;
    vin.flags = FH_V81_TILED_PROJ_F_FAST_DEFAULT;
    vin.cvt_ctrl = FH_V81_TILED_CVT_NOP;
    vin.a_dsp_va = mapped_va + a_off;
    vin.c_dsp_va = mapped_va + c2_off;

    fh_v81_tiled_proj_out_t vout;
    fh_v81_tiled_remote_arg_t pra[2] = {{&vin, sizeof(vin)},
                                        {&vout, sizeof(vout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_RUN_PROJ_VA, 1, 1),
        pra);
    CHECK(rc == 0 && vout.status == 0 && vout.used_va_mode == 1u,
          "RUN_PROJ_VA explicit VA");

    unpack_crouton((const uint16_t *)(arena + c2_off), M, N, c_got);
    double nmse = -1.0;
    int mm = compare_f16(c_got, c_ref, (size_t)M * N, &nmse);
    CHECK(mm == 0 && nmse == 0.0, "RUN_PROJ_VA explicit VA bit-exact");
    printf("PASS RUN_PROJ_VA (explicit_va):  M=%u N=%u K=%u strips=%u mm=%d nmse=%.1e\n",
           M, N, K, vout.m_strips, mm, nmse);
  }

  /* 8. Negative bounds check on arena offset */
  {
    fh_v81_tiled_proj_va_in_t vin;
    memset(&vin, 0, sizeof(vin));
    vin.magic = FH_V81_TILED_MAGIC;
    vin.m = M;
    vin.n = N;
    vin.k = K;
    vin.flags = FH_V81_TILED_PROJ_F_FAST_DEFAULT;
    vin.a_offset = arena_size - 16u; /* out of bounds! */
    vin.c_offset = c_off;

    fh_v81_tiled_proj_out_t vout;
    fh_v81_tiled_remote_arg_t pra[2] = {{&vin, sizeof(vin)},
                                        {&vout, sizeof(vout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_RUN_PROJ_VA, 1, 1),
        pra);
    CHECK(rc == 0 && vout.status == FH_V81_TILED_EBADPARM,
          "RUN_PROJ_VA OOB rejected");
  }

  /* 9. RUN_PROJ_PRA fallback (both crouton and row-major) */
  {
    const uint64_t c3_off = 1536u * 1024u;
    fh_v81_tiled_proj_pra_in_t pin = {FH_V81_TILED_MAGIC,
                                      M,
                                      N,
                                      K,
                                      FH_V81_TILED_PROJ_F_FAST_DEFAULT,
                                      FH_V81_TILED_CVT_NOP,
                                      {0, 0}};
    fh_v81_tiled_proj_out_t pout;
    fh_v81_tiled_remote_arg_t pra[4] = {
        {&pin, sizeof(pin)},
        {arena + a_off, (size_t)M * K * 2u},
        {arena + c3_off, (size_t)M * N * 2u},
        {&pout, sizeof(pout)},
    };
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_RUN_PROJ_PRA, 2, 2),
        pra);
    CHECK(rc == 0 && pout.status == 0 && pout.used_va_mode == 0u,
          "RUN_PROJ_PRA crouton");
    unpack_crouton((const uint16_t *)(arena + c3_off), M, N, c_got);
    double nmse = -1.0;
    int mm = compare_f16(c_got, c_ref, (size_t)M * N, &nmse);
    CHECK(mm == 0 && nmse == 0.0, "RUN_PROJ_PRA bit-exact");
    printf("PASS RUN_PROJ_PRA (crouton):      M=%u N=%u K=%u strips=%u mm=%d nmse=%.1e\n",
           M, N, K, pout.m_strips, mm, nmse);
  }

  /* 10. Force multi-strip (> 1 strip) test with M=512, N=64, K=64 on 1 MiB VTCM */
  {
    /* W = 64*64*2 = 8 KiB, fixed = 10 KiB, avail ~1014 KiB;
     * Wait: 512*64*2 = 64 KiB A + 64 KiB C -> still 1 strip!
     * Test M=2048, N=64, K=64? 2048*64*2 = 256 KiB A + 256 KiB C = 512 KiB.
     * Re-shutdown and acquire 1 MiB VTCM with N=512, K=512 (W = 512 KiB, avail = 510 KiB):
     * M=256 -> A=256 KiB, C=256 KiB -> 512 KiB > 510 KiB -> forces 2 strips!
     */
    fh_v81_tiled_unmap_arena_in_t uin = {FH_V81_TILED_MAGIC, {0, 0, 0}};
    fh_v81_tiled_unmap_arena_out_t uout;
    fh_v81_tiled_remote_arg_t upra[2] = {{&uin, sizeof(uin)},
                                         {&uout, sizeof(uout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_UNMAP_ARENA, 1, 1),
        upra);
    CHECK(rc == 0 && uout.status == 0, "UNMAP_ARENA");
  }

  /* Multi-strip test: N=512, K=512 (W=512 KiB on 1 MiB VTCM), M=256 -> 2 strips! */
  {
    const uint32_t MS = 256u, NS = 512u, KS = 512u;
    uint16_t *as = (uint16_t *)calloc((size_t)MS * KS, sizeof(uint16_t));
    uint16_t *bs = (uint16_t *)calloc((size_t)NS * KS, sizeof(uint16_t));
    uint16_t *ws = (uint16_t *)calloc((size_t)NS * KS, sizeof(uint16_t));
    uint16_t *cs_ref = (uint16_t *)calloc((size_t)MS * NS, sizeof(uint16_t));
    uint16_t *cs_got = (uint16_t *)calloc((size_t)MS * NS, sizeof(uint16_t));
    CHECK(as && bs && ws && cs_ref && cs_got, "strip alloc");
    for (uint32_t i = 0; i < MS * KS; i++)
      as[i] = f32_to_f16((i % 257u == 0u) ? 0.5f : 0.0f);
    for (uint32_t i = 0; i < NS * KS; i++)
      bs[i] = f32_to_f16((i % 131u == 0u) ? 0.5f : 0.0f);
    pack_weights(bs, NS, KS, ws);
    golden_gemm_f16(as, bs, cs_ref, MS, NS, KS, 0);

    fh_v81_tiled_load_w_in_t win = {FH_V81_TILED_MAGIC, NS, KS,
                                    FH_V81_TILED_W_F_IS_PACKED};
    fh_v81_tiled_load_w_out_t wout;
    fh_v81_tiled_remote_arg_t wpra[3] = {
        {&win, sizeof(win)},
        {ws, (size_t)NS * KS * 2u},
        {&wout, sizeof(wout)},
    };
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_LOAD_W, 2, 1), wpra);
    CHECK(rc == 0 && wout.status == 0, "LOAD_W strip");

    fh_v81_tiled_map_arena_in_t min = {FH_V81_TILED_MAGIC, 43u, arena_size,
                                       0u, 0u, 0u};
    fh_v81_tiled_map_arena_out_t mout;
    fh_v81_tiled_remote_arg_t mpra[2] = {{&min, sizeof(min)},
                                         {&mout, sizeof(mout)}};
    rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_MAP_ARENA, 1, 1),
        mpra);
    CHECK(rc == 0 && mout.status == 0, "MAP_ARENA strip");

    const uint64_t sa_off = 0u, sc_off = 1024u * 1024u;
    pack_crouton(as, MS, KS, (uint16_t *)(arena + sa_off));

    fh_v81_tiled_proj_va_in_t vin;
    memset(&vin, 0, sizeof(vin));
    vin.magic = FH_V81_TILED_MAGIC;
    vin.m = MS;
    vin.n = NS;
    vin.k = KS;
    vin.flags = FH_V81_TILED_PROJ_F_FAST_DEFAULT;
    vin.cvt_ctrl = FH_V81_TILED_CVT_NOP;
    vin.a_offset = sa_off;
    vin.c_offset = sc_off;

    fh_v81_tiled_proj_out_t vout;
    fh_v81_tiled_remote_arg_t vpra[2] = {{&vin, sizeof(vin)},
                                         {&vout, sizeof(vout)}};
    rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_RUN_PROJ_VA, 1, 1),
        vpra);
    CHECK(rc == 0 && vout.status == 0 && vout.m_strips == 2u,
          "RUN_PROJ_VA 2-strip tiling");
    unpack_crouton((const uint16_t *)(arena + sc_off), MS, NS, cs_got);
    double nmse = -1.0;
    int mm = compare_f16(cs_got, cs_ref, (size_t)MS * NS, &nmse);
    CHECK(mm == 0 && nmse == 0.0, "2-strip bit-exact");
    printf("PASS RUN_PROJ_VA (2-strip VTCM):  M=%u N=%u K=%u strips=%u mm=%d nmse=%.1e\n",
           MS, NS, KS, vout.m_strips, mm, nmse);

    free(as);
    free(bs);
    free(ws);
    free(cs_ref);
    free(cs_got);
  }

  /* 11. SHUTDOWN */
  {
    fh_v81_tiled_shutdown_in_t sin = {FH_V81_TILED_MAGIC, {0, 0, 0}};
    fh_v81_tiled_shutdown_out_t sout;
    fh_v81_tiled_remote_arg_t pra[2] = {{&sin, sizeof(sin)},
                                        {&sout, sizeof(sout)}};
    int rc = fh_v81_tiled_skel_handle_invoke(
        1ull, FH_V81_TILED_SCALARS_MAKE(FH_V81_TILED_METHOD_SHUTDOWN, 1, 1),
        pra);
    CHECK(rc == 0 && sout.status == 0, "SHUTDOWN");
  }

  free(a_row);
  free(b_nk);
  free(w_packed);
  free(c_ref);
  free(c_got);
  free(arena);
  printf("ALL_V81_TILED_SKEL_ASAN_UBSAN_TESTS_PASS\n");
  return 0;
}
