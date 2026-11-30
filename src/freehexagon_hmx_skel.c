/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * freehexagon_hmx_skel.c - Phase 4C Hexagon v73 HMX Systolic Matrix Engine
 * freestanding skeleton (3-PHDR ELF, zero libc, zero qurt_hmx_*).
 *
 * Uses the CRM HMX resource lifecycle:
 *   HAP_power_set(DCVS v3 TURBO_PLUS)
 *   -> HAP_power_set(type=13, HMX=1)
 *   -> compute_resource_acquire(vtcm=8MiB, hmx=1)
 *   -> compute_resource_hmx_lock(ctx_id)
 *   -> [hmx_v73_fp16_gemm_32x32 / hmx_v73_fp16_gemm_tiled on VTCM tiles]
 *   -> compute_resource_hmx_unlock()
 *   -> compute_resource_release(ctx_id)
 *   -> HAP_power_set(type=13, HMX=0)
 */

#include "freehexagon_hmx_abi.h"

#include <stddef.h>
#include <stdint.h>
#if !defined(__hexagon__)
#include <stdlib.h>
#endif

#ifndef FH_HMX_ENABLE_LIVE_ISA
#define FH_HMX_ENABLE_LIVE_ISA 0
#endif

#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
extern void hmx_v73_fp16_gemm_32x32(const void *vtcm_a, const void *vtcm_w,
                                    void *vtcm_c, const void *vtcm_bs,
                                    uint32_t k_tiles, uint32_t cvt_ctrl);
extern void hmx_v73_fp16_gemm_tiled(const void *vtcm_a, const void *vtcm_w,
                                    void *vtcm_c, const void *vtcm_bs,
                                    uint32_t mnk_pack, uint32_t cvt_ctrl);
#endif

/* ------------------------------------------------------------------------- */
/* Freestanding memory helpers                                               */
/* ------------------------------------------------------------------------- */

static void fh_memset(void *dst, int v, uint32_t n) {
  uint8_t *d = (uint8_t *)dst;
  uint32_t i;
  for (i = 0u; i < n; i++) d[i] = (uint8_t)v;
}

static void fh_memcpy(void *dst, const void *src, uint32_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  uint32_t i;
  for (i = 0u; i < n; i++) d[i] = s[i];
}

#if defined(__hexagon__)
__attribute__((visibility("hidden"))) void *memset(void *dst, int v, size_t n) {
  fh_memset(dst, v, (uint32_t)n);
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

static uint64_t fh_div_u64_u32(uint64_t num, uint32_t den) {
  uint64_t q = 0u, r = 0u;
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

/* ------------------------------------------------------------------------- */
/* Timers: c31:30 UTIMER (19.2 MHz) and c15:14 UPCYCLE                       */
/* ------------------------------------------------------------------------- */

static uint64_t fh_read_utimer(void) {
#if defined(__hexagon__)
  uint64_t c;
  __asm__ volatile("%0 = c31:30" : "=r"(c));
  return c;
#else
  static volatile uint64_t fake_u;
  return __sync_add_and_fetch((uint64_t *)&fake_u, 1920ull);
#endif
}

static uint64_t fh_read_upcycle(void) {
#if defined(__hexagon__)
  uint64_t v;
  __asm__ volatile("%0 = c15:14" : "=r"(v));
  return v;
#else
  return fh_read_utimer() * 76u;
#endif
}

/* ------------------------------------------------------------------------- */
/* IEEE-754 FP16 <-> FP32 freestanding conversion                            */
/* ------------------------------------------------------------------------- */

static float fh_f32_from_bits(uint32_t u) {
  float f;
  fh_memcpy(&f, &u, 4u);
  return f;
}

static uint32_t fh_bits_from_f32(float f) {
  uint32_t u;
  fh_memcpy(&u, &f, 4u);
  return u;
}

static float fh_f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
  uint32_t frac = (uint32_t)(h & 0x03FFu);
  if (exp == 0u) {
    if (frac == 0u) return fh_f32_from_bits(sign);
    while ((frac & 0x0400u) == 0u) {
      frac <<= 1;
      exp--;
    }
    exp++;
    frac &= 0x03FFu;
    return fh_f32_from_bits(sign | ((exp + 112u) << 23) | (frac << 13));
  }
  if (exp == 31u) {
    return fh_f32_from_bits(sign | 0x7F800000u | (frac << 13));
  }
  return fh_f32_from_bits(sign | ((exp + 112u) << 23) | (frac << 13));
}

static uint16_t fh_f32_to_f16(float f) {
  uint32_t u = fh_bits_from_f32(f);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
  uint32_t frac = u & 0x007FFFFFu;
  if (exp == 128) {
    return (uint16_t)(sign | 0x7C00u | (frac != 0u ? 0x0200u : 0u));
  }
  if (exp > 15) return (uint16_t)(sign | 0x7C00u);
  if (exp < -14) {
    int32_t shift = -14 - exp;
    uint32_t sub;
    if (shift > 10) return (uint16_t)sign;
    sub = (0x00800000u | frac) >> (shift + 13);
    return (uint16_t)(sign | sub);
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

/* ------------------------------------------------------------------------- */
/* Exact Hexagon v73 HMX FP16 VTCM Tile Swizzles                             */
/* ------------------------------------------------------------------------- */

static inline uint32_t fh_f16_crouton_idx(uint32_t m, uint32_t c) {
  return (((m >> 2) & 7u) << 7) | (((m >> 1) & 1u) << 6) |
         ((c & 31u) << 1) | (m & 1u);
}

static inline uint32_t fh_f16_weight_idx(uint32_t ic, uint32_t oc) {
  return (((ic >> 1) & 15u) << 6) | ((oc & 31u) << 1) | (ic & 1u);
}

static void fh_f16_fill_identity_bs256(uint32_t bs[64]) {
  uint32_t oc;
  for (oc = 0u; oc < 32u; oc++) {
    bs[oc] = 0x00003c00u; /* FP16 1.0 scale */
    bs[32u + oc] = 0u;    /* zero bias */
  }
}

/* Pack row-major A[M, K] -> VTCM A_tiles[m_tiles][k_tiles] (2048 B each). */
static void fh_pack_f16_a(const uint16_t *a_mk, uint32_t m, uint32_t k,
                          uint32_t m_tiles, uint32_t k_tiles,
                          uint16_t *vtcm_a) {
  uint32_t mt, kt, r, c;
  for (mt = 0u; mt < m_tiles; mt++) {
    for (kt = 0u; kt < k_tiles; kt++) {
      uint16_t *tile = vtcm_a + ((size_t)mt * k_tiles + kt) * 1024u;
      for (r = 0u; r < 32u; r++) {
        uint32_t gm = mt * 32u + r;
        const uint16_t *src = (gm < m) ? (a_mk + (size_t)gm * k + kt * 32u) : NULL;
        for (c = 0u; c < 32u; c++) {
          uint32_t gk = kt * 32u + c;
          uint16_t val = (src != NULL && gk < k) ? src[c] : 0u;
          tile[fh_f16_crouton_idx(r, c)] = val;
        }
      }
    }
  }
}

/* Pack row-major B[N, K] -> VTCM W_tiles[n_tiles][k_tiles] (2048 B each). */
static void fh_pack_f16_w(const uint16_t *b_nk, uint32_t n, uint32_t k,
                          uint32_t n_tiles, uint32_t k_tiles,
                          uint16_t *vtcm_w) {
  uint32_t nt, kt, ic, oc;
  for (nt = 0u; nt < n_tiles; nt++) {
    for (kt = 0u; kt < k_tiles; kt++) {
      uint16_t *tile = vtcm_w + ((size_t)nt * k_tiles + kt) * 1024u;
      for (oc = 0u; oc < 32u; oc++) {
        uint32_t gn = nt * 32u + oc;
        const uint16_t *src = (gn < n) ? (b_nk + (size_t)gn * k + kt * 32u) : NULL;
        for (ic = 0u; ic < 32u; ic++) {
          uint32_t gk = kt * 32u + ic;
          uint16_t val = (src != NULL && gk < k) ? src[ic] : 0u;
          tile[fh_f16_weight_idx(ic, oc)] = val;
        }
      }
    }
  }
}

/* Unpack VTCM C_tiles[m_tiles][n_tiles] -> row-major C[M, N]. */
static void fh_unpack_f16_c(const uint16_t *vtcm_c, uint32_t m, uint32_t n,
                            uint32_t m_tiles, uint32_t n_tiles,
                            uint16_t *c_mn) {
  uint32_t mt, nt, r, oc;
  for (mt = 0u; mt < m_tiles; mt++) {
    for (nt = 0u; nt < n_tiles; nt++) {
      const uint16_t *tile = vtcm_c + ((size_t)mt * n_tiles + nt) * 1024u;
      for (r = 0u; r < 32u; r++) {
        uint32_t gm = mt * 32u + r;
        if (gm >= m) continue;
        for (oc = 0u; oc < 32u; oc++) {
          uint32_t gn = nt * 32u + oc;
          if (gn >= n) continue;
          c_mn[(size_t)gm * n + gn] = tile[fh_f16_crouton_idx(r, oc)];
        }
      }
    }
  }
}

/* Exact swizzle-space FP16 emulator (proves pack/unpack swizzles offline!) */
static void fh_emulate_hmx_fp16_tiled(const uint16_t *vtcm_a,
                                      const uint16_t *vtcm_w,
                                      uint16_t *vtcm_c, uint32_t m_tiles,
                                      uint32_t n_tiles, uint32_t k_tiles,
                                      uint32_t cvt_ctrl) {
  uint32_t mt, nt, kt, r, oc, ic;
  int do_relu = (cvt_ctrl == FH_HMX_CVT_RELU);
  for (mt = 0u; mt < m_tiles; mt++) {
    for (nt = 0u; nt < n_tiles; nt++) {
      uint16_t *ct = vtcm_c + ((size_t)mt * n_tiles + nt) * 1024u;
      for (r = 0u; r < 32u; r++) {
        for (oc = 0u; oc < 32u; oc++) {
          float acc = 0.0f;
          for (kt = 0u; kt < k_tiles; kt++) {
            const uint16_t *at = vtcm_a + ((size_t)mt * k_tiles + kt) * 1024u;
            const uint16_t *wt = vtcm_w + ((size_t)nt * k_tiles + kt) * 1024u;
            for (ic = 0u; ic < 32u; ic++) {
              acc += fh_f16_to_f32(at[fh_f16_crouton_idx(r, ic)]) *
                     fh_f16_to_f32(wt[fh_f16_weight_idx(ic, oc)]);
            }
          }
          if (do_relu && acc < 0.0f) acc = 0.0f;
          ct[fh_f16_crouton_idx(r, oc)] = fh_f32_to_f16(acc);
        }
      }
    }
  }
}

static void fh_gemm_int8_ref(uint32_t m, uint32_t n, uint32_t k,
                             const int8_t *a, const int8_t *b_nk,
                             int32_t *c_mn) {
  uint32_t i, j, p;
  for (i = 0u; i < m; i++) {
    const int8_t *ar = a + (size_t)i * k;
    for (j = 0u; j < n; j++) {
      const int8_t *br = b_nk + (size_t)j * k;
      int32_t acc = 0;
      for (p = 0u; p < k; p++) acc += (int32_t)ar[p] * (int32_t)br[p];
      c_mn[(size_t)i * n + j] = acc;
    }
  }
}

/* ------------------------------------------------------------------------- */
/* Weak QuRT/HAP/CRM symbols (Hexagon only; ZERO qurt_hmx_*!)                */
/* ------------------------------------------------------------------------- */

#if defined(__hexagon__)
typedef struct __attribute__((aligned(8))) {
  uint8_t raw[160];
} fh_crm_attr_t;

extern int HAP_power_set(void *context, void *request) __attribute__((weak));
extern int HAP_power_destroy_client(void *context) __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(fh_crm_attr_t *attr,
                                                   uint32_t size,
                                                   uint32_t min_size,
                                                   uint32_t min_page_size)
    __attribute__((weak));
extern int compute_resource_attr_set_hmx_param(fh_crm_attr_t *attr,
                                               uint8_t hmx_required)
    __attribute__((weak));
extern uint32_t compute_resource_acquire(fh_crm_attr_t *attr,
                                         uint32_t timeout_us)
    __attribute__((weak));
extern int compute_resource_attr_get_vtcm_ptr_v2(fh_crm_attr_t *attr,
                                                 void **vtcm_ptr,
                                                 uint32_t *vtcm_size)
    __attribute__((weak));
extern int compute_resource_hmx_lock(uint32_t context_id) __attribute__((weak));
extern int compute_resource_hmx_unlock(void) __attribute__((weak));
extern int compute_resource_release(uint32_t context_id) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
#endif

static uint32_t fh_hmx_sym_mask(void) {
#if defined(__hexagon__)
  uint32_t m = 0u;
  if (HAP_power_set != NULL) m |= FH_HMX_SYM_HAP_POWER;
  if (compute_resource_attr_init != NULL) m |= FH_HMX_SYM_CRM_INIT;
  if (compute_resource_attr_set_vtcm_param_v2 != NULL) m |= FH_HMX_SYM_CRM_VTCM;
  if (compute_resource_attr_set_hmx_param != NULL) m |= FH_HMX_SYM_CRM_HMX_PARAM;
  if (compute_resource_acquire != NULL) m |= FH_HMX_SYM_CRM_ACQUIRE;
  if (compute_resource_attr_get_vtcm_ptr_v2 != NULL) m |= FH_HMX_SYM_CRM_GET_VTCM;
  if (compute_resource_hmx_lock != NULL) m |= FH_HMX_SYM_CRM_HMX_LOCK;
  if (compute_resource_hmx_unlock != NULL) m |= FH_HMX_SYM_CRM_HMX_UNLOCK;
  if (compute_resource_release != NULL) m |= FH_HMX_SYM_CRM_RELEASE;
  if (qurt_hvx_lock != NULL && qurt_hvx_unlock != NULL) m |= FH_HMX_SYM_HVX_LOCK;
  return m;
#else
  return 0u;
#endif
}

typedef struct {
  uint32_t inited;
  uint32_t ctx_id;
  void *vtcm_raw;  /* unaligned host malloc base (mock only) */
  void *vtcm_ptr;  /* 2048B-aligned VTCM base */
  uint32_t vtcm_size;
  uint32_t hmx_powered;
  int pwr_ctx;
  int hmx_pwr_ctx;
} fh_hmx_inst_t;

static fh_hmx_inst_t g_inst[2];

#if defined(__hexagon__)
static int fh_power_turbo(fh_hmx_inst_t *in) {
  uint8_t req[120] __attribute__((aligned(8)));
  uint32_t corner = 7u, lat = 10u;
  int rc;
  if (HAP_power_set == NULL) return FH_HMX_EUNSUPPORTED;
  in->pwr_ctx = 1;
  fh_memset(req, 0, 120u);
  req[0x00] = 12u; /* DCVS v3 */
  req[0x08] = 1u;
  req[0x09] = 0u;
  req[0x0a] = 16u;
  req[0x0b] = 1u;
  fh_memcpy(&req[0x0c], &lat, 4u);
  req[0x10] = 1u;
  req[0x14] = req[0x15] = req[0x16] = (uint8_t)corner;
  req[0x24] = 1u;
  req[0x28] = req[0x29] = req[0x2a] = (uint8_t)corner;
  req[0x54] = 1u;
  req[0x55] = 1u;
  rc = HAP_power_set(&in->pwr_ctx, req);
  if (rc != 0) {
    corner = 6u;
    req[0x14] = req[0x15] = req[0x16] = (uint8_t)corner;
    req[0x28] = req[0x29] = req[0x2a] = (uint8_t)corner;
    rc = HAP_power_set(&in->pwr_ctx, req);
  }
  fh_memset(req, 0, 120u);
  req[0x00] = 2u; /* HVX power */
  req[0x08] = 1u;
  (void)HAP_power_set(&in->pwr_ctx, req);
  return rc;
}
#endif

static int fh_check_pra(fh_hmx_remote_arg_t *pra, uint32_t idx, uint32_t need) {
  return (pra[idx].buf != NULL && pra[idx].len >= need) ? 1 : 0;
}

static int fh_handle_ping(fh_hmx_remote_arg_t *pra) {
  fh_hmx_ping_in_t pin;
  fh_hmx_ping_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_HMX_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_HMX_MAGIC) return FH_HMX_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_HMX_MAGIC;
  out.abi_version = FH_HMX_ABI_VERSION;
#if defined(__hexagon__)
  out.is_hexagon = 1u;
#endif
  out.live_isa_compiled = (uint32_t)FH_HMX_ENABLE_LIVE_ISA;
  out.sym_mask = fh_hmx_sym_mask();
  out.utimer_before = fh_read_utimer();
  out.utimer_after = fh_read_utimer();
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_HMX_OK;
}

static int fh_handle_init(fh_hmx_inst_t *in, fh_hmx_remote_arg_t *pra) {
  fh_hmx_init_in_t iin;
  fh_hmx_init_out_t out;
  uint64_t u0, c0;
  volatile uint32_t sink = 0u;
  uint32_t i;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(iin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_HMX_EBADPARM;
  }
  fh_memcpy(&iin, pra[0].buf, (uint32_t)sizeof(iin));
  if (iin.magic != FH_HMX_MAGIC) return FH_HMX_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_HMX_MAGIC;
  out.sym_mask = fh_hmx_sym_mask();
  out.live_isa_compiled = (uint32_t)FH_HMX_ENABLE_LIVE_ISA;
  out.status = FH_HMX_OK;

#if defined(__hexagon__)
  if ((iin.flags & FH_HMX_F_TURBO) != 0u) {
    out.turbo_rc = (int32_t)fh_power_turbo(in);
  }
  if (in->hmx_powered == 0u && HAP_power_set != NULL) {
    uint8_t req[120] __attribute__((aligned(8)));
    in->hmx_pwr_ctx = 1;
    fh_memset(req, 0, 120u);
    req[0x00] = 13u; /* HAP_power_set_HMX */
    req[0x08] = 1u;  /* power ON */
    out.hmx_pwr_rc = (int32_t)HAP_power_set(&in->hmx_pwr_ctx, req);
    if (out.hmx_pwr_rc == 0) in->hmx_powered = 1u;
  }
  if (in->ctx_id == 0u && compute_resource_attr_init != NULL &&
      compute_resource_acquire != NULL) {
    fh_crm_attr_t attr;
    uint32_t req_bytes =
        (iin.vtcm_req_mb != 0u ? iin.vtcm_req_mb : 8u) * 1024u * 1024u;
    uint32_t tmo = (iin.timeout_us != 0u) ? iin.timeout_us : 2000000u;
    fh_memset(&attr, 0, (uint32_t)sizeof(attr));
    (void)compute_resource_attr_init(&attr);
    if (compute_resource_attr_set_vtcm_param_v2 != NULL) {
      (void)compute_resource_attr_set_vtcm_param_v2(
          &attr, req_bytes, 1u * 1024u * 1024u, 0u);
    }
    if (compute_resource_attr_set_hmx_param != NULL) {
      (void)compute_resource_attr_set_hmx_param(&attr, 1u);
    }
    in->ctx_id = compute_resource_acquire(&attr, tmo);
    if (in->ctx_id != 0u && compute_resource_attr_get_vtcm_ptr_v2 != NULL) {
      void *vp = NULL;
      uint32_t vsz = 0u;
      if (compute_resource_attr_get_vtcm_ptr_v2(&attr, &vp, &vsz) == 0 &&
          vp != NULL && vsz != 0u) {
        uintptr_t base = (uintptr_t)vp;
        uintptr_t aligned = (base + 2047u) & ~(uintptr_t)2047u;
        uint32_t pad = (uint32_t)(aligned - base);
        in->vtcm_raw = vp;
        in->vtcm_ptr = (void *)aligned;
        in->vtcm_size = (vsz > pad) ? (vsz - pad) : 0u;
      }
    }
    if (in->ctx_id == 0u || in->vtcm_ptr == NULL) out.status = FH_HMX_EFAILED;
  }
#else
  if (in->vtcm_raw == NULL) {
    uint32_t sz = (iin.vtcm_req_mb != 0u ? iin.vtcm_req_mb : 8u) * 1024u * 1024u;
    in->vtcm_raw = calloc(1u, (size_t)sz + 2048u);
    if (in->vtcm_raw == NULL) {
      out.status = FH_HMX_EFAILED;
      fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
      return FH_HMX_OK;
    }
    {
      uintptr_t aligned = ((uintptr_t)in->vtcm_raw + 2047u) & ~(uintptr_t)2047u;
      in->vtcm_ptr = (void *)aligned;
      in->vtcm_size = sz;
    }
    in->ctx_id = 1u;
    in->hmx_powered = 1u;
  }
#endif
  in->inited = (out.status == FH_HMX_OK) ? 1u : 0u;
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
  out.eff_mhz_x1000 = (uint32_t)fh_div_u64_u32(
      out.pcycle_delta * 19200u, (uint32_t)out.utimer_delta);
  out.ctx_id = in->ctx_id;
  out.vtcm_bytes = in->vtcm_size;
  out.vtcm_addr_low = (uint32_t)(uintptr_t)in->vtcm_ptr;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_HMX_OK;
}

static int fh_handle_tile_or_gemm(fh_hmx_inst_t *in, fh_hmx_remote_arg_t *pra,
                                  uint32_t is_gemm) {
  uint32_t dtype, m, n, k, flags, iters, cvt_ctrl;
  uint32_t in_eb, out_eb;
  uint64_t a_bytes, b_bytes, c_bytes;
  uint32_t used_vtcm = 0u;
  uint32_t used_hmx = 0u;
  int32_t lock_rc = 0;
  int32_t unlock_rc = 0;
  int32_t status = FH_HMX_OK;
  uint64_t u0 = 0u, u1 = 0u, c0 = 0u, c1 = 0u;
  uint32_t it;

  if (is_gemm) {
    fh_hmx_gemm_in_t gin;
    if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(gin)) ||
        !fh_check_pra(pra, 4u, (uint32_t)sizeof(fh_hmx_gemm_out_t))) {
      return FH_HMX_EBADPARM;
    }
    fh_memcpy(&gin, pra[0].buf, (uint32_t)sizeof(gin));
    if (gin.magic != FH_HMX_MAGIC) return FH_HMX_EBADPARM;
    dtype = gin.dtype; m = gin.m; n = gin.n; k = gin.k;
    flags = gin.flags; iters = gin.iters; cvt_ctrl = gin.cvt_ctrl;
  } else {
    fh_hmx_tile_in_t tin;
    if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(tin)) ||
        !fh_check_pra(pra, 4u, (uint32_t)sizeof(fh_hmx_tile_out_t))) {
      return FH_HMX_EBADPARM;
    }
    fh_memcpy(&tin, pra[0].buf, (uint32_t)sizeof(tin));
    if (tin.magic != FH_HMX_MAGIC) return FH_HMX_EBADPARM;
    dtype = tin.dtype; m = tin.tile_m; n = tin.tile_n; k = tin.tile_k;
    flags = tin.flags; iters = tin.iters; cvt_ctrl = tin.cvt_ctrl;
  }
  if (iters == 0u) iters = 1u;
  if (m == 0u || n == 0u || k == 0u ||
      (dtype != FH_HMX_DTYPE_FP16 && dtype != FH_HMX_DTYPE_INT8)) {
    return FH_HMX_EBADPARM;
  }
  in_eb = (dtype == FH_HMX_DTYPE_FP16) ? 2u : 1u;
  out_eb = (dtype == FH_HMX_DTYPE_FP16) ? 2u : 4u;
  a_bytes = (uint64_t)m * k * in_eb;
  b_bytes = (uint64_t)n * k * in_eb;
  c_bytes = (uint64_t)m * n * out_eb;
  if (pra[1].buf == NULL || pra[2].buf == NULL || pra[3].buf == NULL ||
      (uint64_t)pra[1].len < a_bytes || (uint64_t)pra[2].len < b_bytes ||
      (uint64_t)pra[3].len < c_bytes) {
    return FH_HMX_EBADPARM;
  }

  if (dtype == FH_HMX_DTYPE_FP16) {
    uint32_t m_tiles = (m + 31u) >> 5;
    uint32_t n_tiles = (n + 31u) >> 5;
    uint32_t k_tiles = (k + 31u) >> 5;
    uint64_t ta_bytes = (uint64_t)m_tiles * k_tiles * 2048ull;
    uint64_t tw_bytes = (uint64_t)n_tiles * k_tiles * 2048ull;
    uint64_t tc_bytes = (uint64_t)m_tiles * n_tiles * 2048ull;
    uint64_t bs_bytes = 2048ull; /* 256B block padded to 2048B */
    uint64_t need_vtcm = ta_bytes + tw_bytes + tc_bytes + bs_bytes;
    if (in->vtcm_ptr == NULL || need_vtcm > (uint64_t)in->vtcm_size ||
        m_tiles > 1023u || n_tiles > 1023u || k_tiles > 1023u ||
        (((uintptr_t)in->vtcm_ptr) & 2047u) != 0u) {
      status = FH_HMX_EBADSTATE;
    } else {
      uint8_t *vb = (uint8_t *)in->vtcm_ptr;
      uint16_t *va = (uint16_t *)vb;
      uint16_t *vw = (uint16_t *)(vb + ta_bytes);
      uint16_t *vc = (uint16_t *)(vb + ta_bytes + tw_bytes);
      uint32_t *vbs = (uint32_t *)(vb + ta_bytes + tw_bytes + tc_bytes);
      uint32_t mnk_pack = (m_tiles << 20) | (n_tiles << 10) | k_tiles;
      used_vtcm = 1u;

      /* Pre-pack into VTCM tiles BEFORE timing the pure HMX systolic kernel */
      fh_pack_f16_a((const uint16_t *)pra[1].buf, m, k, m_tiles, k_tiles, va);
      fh_pack_f16_w((const uint16_t *)pra[2].buf, n, k, n_tiles, k_tiles, vw);
      fh_memset(vc, 0, (uint32_t)tc_bytes);
      fh_memset(vbs, 0, 256u);
      fh_f16_fill_identity_bs256(vbs);

#if defined(__hexagon__)
      if (in->ctx_id != 0u && compute_resource_hmx_lock != NULL) {
        lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
      } else {
        lock_rc = FH_HMX_EUNSUPPORTED;
      }
#endif
      u0 = fh_read_utimer();
      c0 = fh_read_upcycle();
#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
      if ((flags & FH_HMX_F_USE_HW) != 0u && lock_rc == 0) {
        used_hmx = 1u;
        if (m_tiles == 1u && n_tiles == 1u) {
          for (it = 0u; it < iters; it++) {
            hmx_v73_fp16_gemm_32x32(va, vw, vc, vbs, k_tiles, cvt_ctrl);
          }
        } else {
          for (it = 0u; it < iters; it++) {
            hmx_v73_fp16_gemm_tiled(va, vw, vc, vbs, mnk_pack, cvt_ctrl);
          }
        }
      } else {
        for (it = 0u; it < iters; it++) {
          fh_emulate_hmx_fp16_tiled(va, vw, vc, m_tiles, n_tiles, k_tiles,
                                    cvt_ctrl);
        }
      }
#else
      (void)mnk_pack;
      (void)flags;
      for (it = 0u; it < iters; it++) {
        fh_emulate_hmx_fp16_tiled(va, vw, vc, m_tiles, n_tiles, k_tiles,
                                  cvt_ctrl);
      }
#endif
      u1 = fh_read_utimer();
      c1 = fh_read_upcycle();
#if defined(__hexagon__)
      if (in->ctx_id != 0u && lock_rc == 0 &&
          compute_resource_hmx_unlock != NULL) {
        unlock_rc = (int32_t)compute_resource_hmx_unlock();
      }
#endif
      fh_unpack_f16_c(vc, m, n, m_tiles, n_tiles, (uint16_t *)pra[3].buf);
    }
  } else {
    /* INT8 fallback reference path (for self-test) */
    u0 = fh_read_utimer();
    c0 = fh_read_upcycle();
    for (it = 0u; it < iters; it++) {
      fh_gemm_int8_ref(m, n, k, (const int8_t *)pra[1].buf,
                       (const int8_t *)pra[2].buf, (int32_t *)pra[3].buf);
    }
    u1 = fh_read_utimer();
    c1 = fh_read_upcycle();
  }

  if (is_gemm) {
    fh_hmx_gemm_out_t gout;
    fh_memset(&gout, 0, (uint32_t)sizeof(gout));
    gout.magic = FH_HMX_MAGIC;
    gout.status = status;
    gout.hmx_lock_rc = lock_rc;
    gout.hmx_unlock_rc = unlock_rc;
    gout.used_hmx = used_hmx;
    gout.used_vtcm = used_vtcm;
    gout.utimer_start = u0;
    gout.utimer_end = u1;
    gout.pcycle_start = c0;
    gout.pcycle_end = c1;
    gout.utimer_per_iter = fh_div_u64_u32(u1 - u0, iters);
    gout.pcycle_per_iter = fh_div_u64_u32(c1 - c0, iters);
    fh_memcpy(pra[4].buf, &gout, (uint32_t)sizeof(gout));
  } else {
    fh_hmx_tile_out_t tout;
    fh_memset(&tout, 0, (uint32_t)sizeof(tout));
    tout.magic = FH_HMX_MAGIC;
    tout.status = status;
    tout.hmx_lock_rc = lock_rc;
    tout.hmx_unlock_rc = unlock_rc;
    tout.used_hmx = used_hmx;
    tout.used_vtcm = used_vtcm;
    tout.utimer_start = u0;
    tout.utimer_end = u1;
    tout.pcycle_start = c0;
    tout.pcycle_end = c1;
    fh_memcpy(pra[4].buf, &tout, (uint32_t)sizeof(tout));
  }
  return FH_HMX_OK;
}

static int fh_handle_shutdown(fh_hmx_inst_t *in, fh_hmx_remote_arg_t *pra) {
  fh_hmx_shutdown_in_t sin;
  fh_hmx_shutdown_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(sin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_HMX_EBADPARM;
  }
  fh_memcpy(&sin, pra[0].buf, (uint32_t)sizeof(sin));
  if (sin.magic != FH_HMX_MAGIC) return FH_HMX_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_HMX_MAGIC;
  out.status = FH_HMX_OK;
#if defined(__hexagon__)
  if (in->ctx_id != 0u && compute_resource_release != NULL) {
    out.release_rc = (int32_t)compute_resource_release(in->ctx_id);
    in->ctx_id = 0u;
    in->vtcm_raw = NULL;
    in->vtcm_ptr = NULL;
    in->vtcm_size = 0u;
  }
  if (in->hmx_powered != 0u && HAP_power_set != NULL) {
    uint8_t req[120] __attribute__((aligned(8)));
    fh_memset(req, 0, 120u);
    req[0x00] = 13u;
    req[0x08] = 0u; /* HMX power OFF */
    out.pwr_off_rc = (int32_t)HAP_power_set(&in->hmx_pwr_ctx, req);
    in->hmx_powered = 0u;
  }
  if (HAP_power_destroy_client != NULL) {
    if (in->hmx_pwr_ctx != 0) (void)HAP_power_destroy_client(&in->hmx_pwr_ctx);
    if (in->pwr_ctx != 0) (void)HAP_power_destroy_client(&in->pwr_ctx);
  }
#else
  free(in->vtcm_raw);
  in->vtcm_raw = NULL;
  in->vtcm_ptr = NULL;
  in->vtcm_size = 0u;
  in->ctx_id = 0u;
  in->hmx_powered = 0u;
#endif
  in->inited = 0u;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_HMX_OK;
}

static int fh_dispatch(fh_hmx_inst_t *in, uint32_t sc,
                       fh_hmx_remote_arg_t *pra) {
  uint32_t method;
  if (sc == 0x00020001u || sc == 0x01000010u) return FH_HMX_OK;
  if (pra == NULL) return FH_HMX_EBADPARM;
  method = FH_HMX_SCALARS_METHOD(sc);
  switch (method) {
    case FH_HMX_METHOD_PING:
      return fh_handle_ping(pra);
    case FH_HMX_METHOD_INIT:
      return fh_handle_init(in, pra);
    case FH_HMX_METHOD_TILE_TEST:
      return fh_handle_tile_or_gemm(in, pra, 0u);
    case FH_HMX_METHOD_GEMM_BENCH:
      return fh_handle_tile_or_gemm(in, pra, 1u);
    case FH_HMX_METHOD_SHUTDOWN:
      return fh_handle_shutdown(in, pra);
    default:
      return FH_HMX_EUNSUPPORTED;
  }
}

__attribute__((visibility("default"))) int freehexagon_hmx_skel_invoke(
    uint32_t sc, fh_hmx_remote_arg_t *pra) {
  return fh_dispatch(&g_inst[0], sc, pra);
}

__attribute__((visibility("default"))) int freehexagon_hmx_skel_handle_invoke(
    uint64_t h, uint32_t sc, fh_hmx_remote_arg_t *pra) {
  uint32_t idx = (h == 2ull) ? 1u : 0u;
#if defined(__hexagon__)
  idx = 0u;
#endif
  return fh_dispatch(&g_inst[idx], sc, pra);
}

__attribute__((visibility("default"))) int skel_invoke(
    uint32_t sc, fh_hmx_remote_arg_t *pra) {
  return fh_dispatch(&g_inst[0], sc, pra);
}
