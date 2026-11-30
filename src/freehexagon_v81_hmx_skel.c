/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * libfreehexagon_v81_hmx_skel.c - Clean-Room Hexagon v81 HMX Bring-Up &
 * VLA Adreno 840 <-> v81 AHardwareBuffer Zero-Copy VLA Skeleton.
 *
 * 3-PHDR upstream LLVM 23.1.6 ELF (-mcpu=hexagonv81 -mhvx -mhvx-length=128b),
 * ZERO Qualcomm SDK, ZERO SWIV, ZERO DT_NEEDED, ZERO qurt_hmx_*, ZERO expf.
 *
 * Includes all 5 verified offline v81 fixes:
 *   1. HAP_power_set_apptype(COMPUTE=4) + DCVS_v3 + HVX + HAP_power_set_HMX_v2
 *      (type=14, short-enums offsets +0x08..+0x12) on ONE shared &in->pwr_ctx.
 *   2. compute_resource_hmx_unlock(uint32_t context_id) takes ctx_id!
 *   3. compute_resource_attr_set_vtcm_param_v2(attr, sz, sz, sz) arg order +
 *      compute_resource_attr_set_serialize(attr, 0).
 *   4. Isolated hmx_v81_clracc_only() + 32x32x32 NOP/ReLU before full GEMM.
 *   5. qurt_hvx_lock(1) (QURT_HVX_MODE_128B = 1).
 */

#include "freehexagon_v81_hmx_abi.h"

#include <stddef.h>
#include <stdint.h>
#if !defined(__hexagon__)
#include <stdlib.h>
#endif

#ifndef FH_COMPILED_ARCH
#define FH_COMPILED_ARCH 81u
#endif

#ifndef FH_HMX_ENABLE_LIVE_ISA
#define FH_HMX_ENABLE_LIVE_ISA 0
#endif

#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
extern void hmx_v81_clracc_only(void);
extern void hmx_v73_fp16_gemm_32x32(const void *vtcm_a, const void *vtcm_w,
                                    void *vtcm_c, const void *vtcm_bs,
                                    uint32_t k_tiles, uint32_t cvt_ctrl);
extern void hmx_v73_fp16_gemm_tiled(const void *vtcm_a, const void *vtcm_w,
                                    void *vtcm_c, const void *vtcm_bs,
                                    uint32_t mnk_pack, uint32_t cvt_ctrl);
#endif

/* ------------------------------------------------------------------------- */
/* Freestanding memory & math helpers                                        */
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

static void fh_fast_copy_u64(void *dst, const void *src, uint32_t n) {
  if ((((uintptr_t)dst | (uintptr_t)src | (uintptr_t)n) & 7u) == 0u) {
    uint64_t *d = (uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    uint32_t q = n >> 3, i;
    for (i = 0u; i < q; i++) d[i] = s[i];
  } else {
    fh_memcpy(dst, src, n);
  }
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
  return fh_read_utimer() * 89u;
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
  if (exp == 31u) return fh_f32_from_bits(sign | 0x7F800000u | (frac << 13));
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
    if (shift > 10) return (uint16_t)sign;
    return (uint16_t)(sign | ((0x00800000u | frac) >> (shift + 13)));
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
/* HMX FP16 VTCM Tile Swizzles & Emulator                                    */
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
    bs[32u + oc] = 0u;
  }
}

static void fh_pack_f16_a(const uint16_t *a_mk, uint32_t m, uint32_t k,
                          uint32_t m_tiles, uint32_t k_tiles,
                          uint16_t *vtcm_a) {
  uint32_t mt, kt, r, c;
  for (mt = 0u; mt < m_tiles; mt++) {
    for (kt = 0u; kt < k_tiles; kt++) {
      uint16_t *tile = vtcm_a + ((size_t)mt * k_tiles + kt) * 1024u;
      for (r = 0u; r < 32u; r++) {
        uint32_t gm = mt * 32u + r;
        const uint16_t *src =
            (gm < m) ? (a_mk + (size_t)gm * k + kt * 32u) : NULL;
        for (c = 0u; c < 32u; c++) {
          uint32_t gk = kt * 32u + c;
          uint16_t val = (src != NULL && gk < k) ? src[c] : 0u;
          tile[fh_f16_crouton_idx(r, c)] = val;
        }
      }
    }
  }
}

static void fh_pack_f16_w(const uint16_t *b_nk, uint32_t n, uint32_t k,
                          uint32_t n_tiles, uint32_t k_tiles,
                          uint16_t *vtcm_w) {
  uint32_t nt, kt, ic, oc;
  for (nt = 0u; nt < n_tiles; nt++) {
    for (kt = 0u; kt < k_tiles; kt++) {
      uint16_t *tile = vtcm_w + ((size_t)nt * k_tiles + kt) * 1024u;
      for (oc = 0u; oc < 32u; oc++) {
        uint32_t gn = nt * 32u + oc;
        const uint16_t *src =
            (gn < n) ? (b_nk + (size_t)gn * k + kt * 32u) : NULL;
        for (ic = 0u; ic < 32u; ic++) {
          uint32_t gk = kt * 32u + ic;
          uint16_t val = (src != NULL && gk < k) ? src[ic] : 0u;
          tile[fh_f16_weight_idx(ic, oc)] = val;
        }
      }
    }
  }
}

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

static void fh_emulate_hmx_fp16_tiled(const uint16_t *vtcm_a,
                                      const uint16_t *vtcm_w,
                                      uint16_t *vtcm_c, uint32_t m_tiles,
                                      uint32_t n_tiles, uint32_t k_tiles,
                                      uint32_t cvt_ctrl) {
  uint32_t mt, nt, kt, r, oc, ic;
  int do_relu = (cvt_ctrl == FH_V81_CVT_RELU);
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

/* ------------------------------------------------------------------------- */
/* Weak QuRT / HAP / CRM symbols (Hexagon only; ZERO qurt_hmx_*!)            */
/* ------------------------------------------------------------------------- */

#if defined(__hexagon__)
typedef struct __attribute__((aligned(8))) {
  uint8_t raw[160];
} fh_crm_attr_t;

extern int HAP_power_set(void *context, void *request) __attribute__((weak));
extern int HAP_power_destroy_client(void *context) __attribute__((weak));
extern int HAP_query_total_VTCM(uint32_t *page_size, uint32_t *page_count)
    __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_serialize(fh_crm_attr_t *attr,
                                               uint8_t b_enable)
    __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(fh_crm_attr_t *attr,
                                                   uint32_t vtcm_size,
                                                   uint32_t min_page_size,
                                                   uint32_t min_vtcm_size)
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
/* FIXED ABI: HAP_compute_res.h:218 takes unsigned int context_id! */
extern int compute_resource_hmx_unlock(uint32_t context_id)
    __attribute__((weak));
extern int compute_resource_release(uint32_t context_id) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern int qurt_hvx_get_units(void) __attribute__((weak));
extern int qurt_mem_cache_clean(uint32_t addr, uint32_t size, int opcode,
                                int type) __attribute__((weak));
#endif

static uint32_t fh_sym_mask(void) {
#if defined(__hexagon__)
  uint32_t m = 0u;
  if (HAP_power_set != NULL) m |= FH_V81_SYM_HAP_POWER;
  if (compute_resource_attr_init != NULL) m |= FH_V81_SYM_CRM_INIT;
  if (compute_resource_attr_set_vtcm_param_v2 != NULL) m |= FH_V81_SYM_CRM_VTCM;
  if (compute_resource_attr_set_hmx_param != NULL) m |= FH_V81_SYM_CRM_HMX_PARAM;
  if (compute_resource_acquire != NULL) m |= FH_V81_SYM_CRM_ACQUIRE;
  if (compute_resource_attr_get_vtcm_ptr_v2 != NULL) m |= FH_V81_SYM_CRM_GET_VTCM;
  if (compute_resource_hmx_lock != NULL) m |= FH_V81_SYM_CRM_HMX_LOCK;
  if (compute_resource_hmx_unlock != NULL) m |= FH_V81_SYM_CRM_HMX_UNLOCK;
  if (compute_resource_release != NULL) m |= FH_V81_SYM_CRM_RELEASE;
  if (qurt_hvx_lock != NULL && qurt_hvx_unlock != NULL) m |= FH_V81_SYM_HVX_LOCK;
  if (qurt_hvx_get_units != NULL) m |= FH_V81_SYM_HVX_GET_UNITS;
  if (HAP_query_total_VTCM != NULL) m |= FH_V81_SYM_HAP_QUERY_VTCM;
  if (qurt_mem_cache_clean != NULL) m |= FH_V81_SYM_CACHE_CLEAN;
  if (compute_resource_attr_set_serialize != NULL) m |= FH_V81_SYM_CRM_SERIALIZE;
  return m;
#else
  return 0u;
#endif
}

typedef struct {
  uint32_t ctx_id;
  void *vtcm_raw;
  void *vtcm_ptr;
  uint32_t vtcm_size;
  uint32_t hmx_powered;
  uint32_t hmx_mode_used; /* 1..3 = HMX_v2, 4 = HMX_v1 */
  int pwr_ctx;            /* SINGLE shared HAP_power_set client context! */
  /* Persistent VTCM cached W for VLA */
  uint32_t w_loaded;
  uint32_t w_n;
  uint32_t w_k;
  uint32_t w_vtcm_bytes;
} fh_v81_inst_t;

static fh_v81_inst_t g_inst[2];

static uint32_t fh_measure_eff_mhz_x1000(uint64_t *u0_out, uint64_t *u1_out,
                                         uint64_t *c0_out, uint64_t *c1_out) {
  uint64_t u0, u1, c0, c1, du, dc;
  volatile uint32_t sink = 0u;
  uint32_t i;
  u0 = fh_read_utimer();
  c0 = fh_read_upcycle();
  for (i = 0u; i < 65536u; i++) {
    sink ^= i * 2654435761u;
    sink += sink << 1;
  }
  (void)sink;
  u1 = fh_read_utimer();
  c1 = fh_read_upcycle();
  if (u0_out) *u0_out = u0;
  if (u1_out) *u1_out = u1;
  if (c0_out) *c0_out = c0;
  if (c1_out) *c1_out = c1;
  du = (u1 > u0) ? (u1 - u0) : 1u;
  dc = (c1 >= c0) ? (c1 - c0) : 0u;
  return (uint32_t)fh_div_u64_u32(dc * 19200u, (uint32_t)du);
}

#if defined(__hexagon__)
static void fh_power_core_and_hvx(fh_v81_inst_t *in, int32_t *apptype_rc,
                                  int32_t *turbo_rc, int32_t *hvx_pwr_rc) {
  uint8_t req[120] __attribute__((aligned(8)));
  uint32_t corner = 7u, lat = 10u;
  int rc;
  *apptype_rc = FH_V81_EUNSUPPORTED;
  *turbo_rc = FH_V81_EUNSUPPORTED;
  *hvx_pwr_rc = FH_V81_EUNSUPPORTED;
  if (HAP_power_set == NULL) return;

  in->pwr_ctx = 1;

  /* Step 1: HAP_power_set_apptype (type=3, HAP_POWER_COMPUTE_CLIENT_CLASS=4) */
  fh_memset(req, 0, 120u);
  req[0x00] = 3u;
  req[0x08] = 4u;
  *apptype_rc = (int32_t)HAP_power_set(&in->pwr_ctx, req);

  /* Step 2: HAP_power_set_DCVS_v3 (type=12, TURBO_PLUS=7 fallback TURBO=6) */
  fh_memset(req, 0, 120u);
  req[0x00] = 12u;
  req[0x08] = 1u; /* set_dcvs_enable */
  req[0x09] = 0u; /* dcvs_enable = FALSE (pin clocks) */
  req[0x0a] = 16u; /* PERFORMANCE_MODE */
  req[0x0b] = 1u; /* set_latency */
  fh_memcpy(&req[0x0c], &lat, 4u);
  req[0x10] = 1u; /* set_core_params */
  req[0x14] = req[0x15] = req[0x16] = (uint8_t)corner;
  req[0x24] = 1u; /* set_bus_params */
  req[0x28] = req[0x29] = req[0x2a] = (uint8_t)corner;
  req[0x54] = 1u; /* set_sleep_disable */
  req[0x55] = 1u; /* sleep_disable = TRUE */
  rc = HAP_power_set(&in->pwr_ctx, req);
  if (rc != 0) {
    corner = 6u;
    req[0x14] = req[0x15] = req[0x16] = (uint8_t)corner;
    req[0x28] = req[0x29] = req[0x2a] = (uint8_t)corner;
    rc = HAP_power_set(&in->pwr_ctx, req);
  }
  *turbo_rc = (int32_t)rc;

  /* Step 3: HAP_power_set_HVX (type=2, power_up=1) on SAME &in->pwr_ctx */
  fh_memset(req, 0, 120u);
  req[0x00] = 2u;
  req[0x08] = 1u;
  *hvx_pwr_rc = (int32_t)HAP_power_set(&in->pwr_ctx, req);
}

static int fh_power_hmx_v2_call(fh_v81_inst_t *in, uint8_t power_up,
                                uint8_t set_clock, uint8_t pick_default,
                                uint16_t corner) {
  uint8_t req[120] __attribute__((aligned(8)));
  if (HAP_power_set == NULL) return FH_V81_EUNSUPPORTED;
  /* Verified Hexagon -fshort-enums layout of HAP_power_hmx_payload_v2:
   *   +0x00 (u8):  type = 14 (HAP_power_set_HMX_v2)
   *   +0x08 (u8):  set_power = 1
   *   +0x09 (u8):  power_up
   *   +0x0a (u8):  set_clock
   *   +0x0b (u8):  pick_default
   *   +0x0c (u16): target_corner
   *   +0x0e (u16): min_corner
   *   +0x10 (u16): max_corner
   *   +0x12 (u8):  perf_mode = 0 (HAP_CLK_PERF_HIGH)
   */
  fh_memset(req, 0, 120u);
  req[0x00] = 14u;
  req[0x08] = 1u;
  req[0x09] = power_up;
  req[0x0a] = set_clock;
  req[0x0b] = pick_default;
  if (set_clock != 0u && pick_default == 0u) {
    fh_memcpy(&req[0x0c], &corner, 2u);
    fh_memcpy(&req[0x0e], &corner, 2u);
    fh_memcpy(&req[0x10], &corner, 2u);
    req[0x12] = 0u; /* HAP_CLK_PERF_HIGH */
  }
  return HAP_power_set(&in->pwr_ctx, req);
}

static int fh_power_hmx_v1_call(fh_v81_inst_t *in, uint8_t power_up) {
  uint8_t req[120] __attribute__((aligned(8)));
  if (HAP_power_set == NULL) return FH_V81_EUNSUPPORTED;
  fh_memset(req, 0, 120u);
  req[0x00] = 13u; /* HAP_power_set_HMX */
  req[0x08] = power_up;
  return HAP_power_set(&in->pwr_ctx, req);
}

static int32_t fh_hvx_128b_sanity(uint32_t *checksum_out) {
  uint32_t a[32] __attribute__((aligned(128)));
  uint32_t b[32] __attribute__((aligned(128)));
  uint32_t c[32] __attribute__((aligned(128)));
  uint32_t i, acc = 0u;
  int lrc;
  *checksum_out = 0u;
  if (qurt_hvx_lock == NULL || qurt_hvx_unlock == NULL) {
    return FH_V81_EUNSUPPORTED;
  }
  for (i = 0u; i < 32u; i++) {
    a[i] = 0x100u + i;
    b[i] = 0x200u + (i * 3u);
    c[i] = 0u;
  }
  /* FIXED: QURT_HVX_MODE_128B == 1 (qurt_hvx.h:29), NOT 2! */
  lrc = qurt_hvx_lock(1);
  if (lrc != 0) return (int32_t)lrc;
  __asm__ volatile(
      "v0 = vmem(%0+#0)\n"
      "v1 = vmem(%1+#0)\n"
      "v0.w = vadd(v0.w, v1.w)\n"
      "vmem(%2+#0) = v0\n"
      :
      : "r"(a), "r"(b), "r"(c)
      : "v0", "v1", "memory");
  (void)qurt_hvx_unlock();
  for (i = 0u; i < 32u; i++) acc += c[i];
  *checksum_out = acc;
  return 0;
}
#endif

static int fh_check_pra(fh_v81_remote_arg_t *pra, uint32_t idx, uint32_t need) {
  return (pra[idx].buf != NULL && pra[idx].len >= need) ? 1 : 0;
}

/* Method 0: PING / --step hvx */
static int fh_handle_ping(fh_v81_inst_t *in, fh_v81_remote_arg_t *pra) {
  fh_v81_ping_in_t pin;
  fh_v81_ping_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_V81_MAGIC) return FH_V81_EBADPARM;

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_MAGIC;
  out.abi_version = FH_V81_ABI_VERSION;
  out.compiled_arch = (uint32_t)FH_COMPILED_ARCH;
  out.live_isa_compiled = (uint32_t)FH_HMX_ENABLE_LIVE_ISA;
  out.sym_mask = fh_sym_mask();
  out.vtcm_query_rc = FH_V81_EUNSUPPORTED;
  out.apptype_rc = FH_V81_EUNSUPPORTED;
  out.turbo_rc = FH_V81_EUNSUPPORTED;
  out.hvx_pwr_rc = FH_V81_EUNSUPPORTED;
  out.hvx_lock_rc = FH_V81_EUNSUPPORTED;

#if defined(__hexagon__)
  out.is_hexagon = 1u;
  if (qurt_hvx_get_units != NULL) {
    out.hvx_units_raw = (uint32_t)qurt_hvx_get_units();
  }
  if (HAP_query_total_VTCM != NULL) {
    uint32_t pg_sz = 0u, pg_cnt = 0u;
    out.vtcm_query_rc = (int32_t)HAP_query_total_VTCM(&pg_sz, &pg_cnt);
    out.vtcm_page_size = pg_sz;
    out.vtcm_page_count = pg_cnt;
    out.vtcm_total_bytes = pg_sz * pg_cnt;
  }
  if ((pin.flags & FH_V81_PING_F_TURBO) != 0u) {
    fh_power_core_and_hvx(in, &out.apptype_rc, &out.turbo_rc, &out.hvx_pwr_rc);
  }
  if ((pin.flags & FH_V81_PING_F_HVX) != 0u) {
    out.hvx_lock_rc = fh_hvx_128b_sanity(&out.hvx_checksum);
  }
#else
  (void)in;
  out.is_hexagon = 0u;
  out.hvx_units_raw = 0x00000800u; /* mock: 8x 128B HVX */
  out.vtcm_query_rc = 0;
  out.vtcm_page_size = 4096u;
  out.vtcm_page_count = 2048u;
  out.vtcm_total_bytes = 8u * 1024u * 1024u;
  out.apptype_rc = 0;
  out.turbo_rc = 0;
  out.hvx_pwr_rc = 0;
  out.hvx_lock_rc = 0;
  out.hvx_checksum = FH_V81_HVX_EXPECTED_SUM;
#endif

  out.eff_mhz_x1000 = fh_measure_eff_mhz_x1000(
      &out.utimer_before, &out.utimer_after, &out.upcycle_before,
      &out.upcycle_after);
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_OK;
}

/* Method 1: Isolated HMX Power & Clock (--step hmx-power) */
static int fh_handle_hmx_power(fh_v81_inst_t *in, fh_v81_remote_arg_t *pra) {
  fh_v81_power_in_t pin;
  fh_v81_power_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_V81_MAGIC) return FH_V81_EBADPARM;

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_MAGIC;
  out.sym_mask = fh_sym_mask();
  out.hmx_v2_max_rc = FH_V81_EUNSUPPORTED;
  out.hmx_v2_turl2_rc = FH_V81_EUNSUPPORTED;
  out.hmx_v2_def_rc = FH_V81_EUNSUPPORTED;
  out.hmx_v1_rc = FH_V81_EUNSUPPORTED;

#if defined(__hexagon__)
  {
    uint32_t f = (pin.flags != 0u) ? pin.flags : FH_V81_PWR_F_ALL_FALLBACK;
    fh_power_core_and_hvx(in, &out.apptype_rc, &out.turbo_rc, &out.hvx_pwr_rc);
    if (in->hmx_powered == 0u) {
      if ((f & FH_V81_PWR_F_TRY_V2_MAX) != 0u) {
        out.hmx_v2_max_rc =
            (int32_t)fh_power_hmx_v2_call(in, 1u, 1u, 0u, 0xFFFFu);
        if (out.hmx_v2_max_rc == 0) {
          in->hmx_powered = 1u;
          in->hmx_mode_used = 1u;
        }
      }
      if (in->hmx_powered == 0u && (f & FH_V81_PWR_F_TRY_V2_TURL2) != 0u) {
        out.hmx_v2_turl2_rc =
            (int32_t)fh_power_hmx_v2_call(in, 1u, 1u, 0u, 0x02B0u);
        if (out.hmx_v2_turl2_rc == 0) {
          in->hmx_powered = 1u;
          in->hmx_mode_used = 2u;
        }
      }
      if (in->hmx_powered == 0u && (f & FH_V81_PWR_F_TRY_V2_DEFAULT) != 0u) {
        out.hmx_v2_def_rc = (int32_t)fh_power_hmx_v2_call(in, 1u, 1u, 1u, 0u);
        if (out.hmx_v2_def_rc == 0) {
          in->hmx_powered = 1u;
          in->hmx_mode_used = 3u;
        }
      }
      if (in->hmx_powered == 0u && (f & FH_V81_PWR_F_TRY_V1) != 0u) {
        out.hmx_v1_rc = (int32_t)fh_power_hmx_v1_call(in, 1u);
        if (out.hmx_v1_rc == 0) {
          in->hmx_powered = 1u;
          in->hmx_mode_used = 4u;
        }
      }
    }
    out.hmx_mode_used = in->hmx_mode_used;
    out.status = (in->hmx_powered != 0u) ? FH_V81_OK : FH_V81_EFAILED;
  }
#else
  in->hmx_powered = 1u;
  in->hmx_mode_used = 1u;
  out.apptype_rc = 0;
  out.turbo_rc = 0;
  out.hvx_pwr_rc = 0;
  out.hmx_v2_max_rc = 0;
  out.hmx_mode_used = 1u;
  out.status = FH_V81_OK;
#endif

  out.eff_mhz_x1000 = fh_measure_eff_mhz_x1000(NULL, NULL, NULL, NULL);
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_OK;
}

/* Method 2: Isolated CRM VTCM + HMX Acquire & Lock/Unlock (--step hmx-crm) */
static int fh_handle_hmx_crm(fh_v81_inst_t *in, fh_v81_remote_arg_t *pra) {
  fh_v81_crm_in_t cin;
  fh_v81_crm_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(cin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_EBADPARM;
  }
  fh_memcpy(&cin, pra[0].buf, (uint32_t)sizeof(cin));
  if (cin.magic != FH_V81_MAGIC) return FH_V81_EBADPARM;

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_MAGIC;
  out.status = FH_V81_OK;
  out.vtcm_param_rc = FH_V81_EUNSUPPORTED;
  out.hmx_param_rc = FH_V81_EUNSUPPORTED;
  out.lock_rc = FH_V81_EUNSUPPORTED;
  out.unlock_rc = FH_V81_EUNSUPPORTED;

#if defined(__hexagon__)
  if (in->ctx_id == 0u) {
    if (compute_resource_attr_init == NULL || compute_resource_acquire == NULL) {
      out.status = FH_V81_EUNSUPPORTED;
    } else {
      fh_crm_attr_t attr;
      uint32_t req_bytes =
          (cin.vtcm_req_mb != 0u ? cin.vtcm_req_mb : 8u) * 1024u * 1024u;
      uint32_t tmo = (cin.timeout_us != 0u) ? cin.timeout_us : 2000000u;
      fh_memset(&attr, 0, (uint32_t)sizeof(attr));
      (void)compute_resource_attr_init(&attr);
      if (compute_resource_attr_set_serialize != NULL) {
        (void)compute_resource_attr_set_serialize(&attr, 0u);
      }
      if (compute_resource_attr_set_vtcm_param_v2 != NULL) {
        /* FIXED arg order: (attr, vtcm_size, min_page_size, min_vtcm_size) */
        out.vtcm_param_rc = (int32_t)compute_resource_attr_set_vtcm_param_v2(
            &attr, req_bytes, req_bytes, req_bytes);
        if (out.vtcm_param_rc != 0) {
          out.vtcm_param_rc = (int32_t)compute_resource_attr_set_vtcm_param_v2(
              &attr, req_bytes, 4096u, 1u * 1024u * 1024u);
        }
      }
      if (compute_resource_attr_set_hmx_param != NULL) {
        out.hmx_param_rc =
            (int32_t)compute_resource_attr_set_hmx_param(&attr, 1u);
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
      if (in->ctx_id == 0u || in->vtcm_ptr == NULL) out.status = FH_V81_EFAILED;
    }
  }
  if (out.status == FH_V81_OK && cin.test_lock != 0u) {
    if (compute_resource_hmx_lock != NULL &&
        compute_resource_hmx_unlock != NULL) {
      out.lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
      if (out.lock_rc == 0) {
        /* FIXED ABI: pass in->ctx_id! */
        out.unlock_rc = (int32_t)compute_resource_hmx_unlock(in->ctx_id);
      }
      if (out.lock_rc != 0 || out.unlock_rc != 0) out.status = FH_V81_EFAILED;
    } else {
      out.status = FH_V81_EUNSUPPORTED;
    }
  }
#else
  if (in->vtcm_raw == NULL) {
    uint32_t sz = (cin.vtcm_req_mb != 0u ? cin.vtcm_req_mb : 8u) * 1024u * 1024u;
    in->vtcm_raw = calloc(1u, (size_t)sz + 2048u);
    if (in->vtcm_raw == NULL) {
      out.status = FH_V81_EFAILED;
    } else {
      uintptr_t aligned = ((uintptr_t)in->vtcm_raw + 2047u) & ~(uintptr_t)2047u;
      in->vtcm_ptr = (void *)aligned;
      in->vtcm_size = sz;
      in->ctx_id = 1u;
    }
  }
  out.vtcm_param_rc = 0;
  out.hmx_param_rc = 0;
  out.lock_rc = 0;
  out.unlock_rc = 0;
#endif

  out.ctx_id = in->ctx_id;
  out.vtcm_bytes = in->vtcm_size;
  out.vtcm_addr_low = (uint32_t)(uintptr_t)in->vtcm_ptr;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_OK;
}

/* Method 3 (HMX_NOP) & Method 4 (HMX_GEMM) */
static int fh_handle_hmx_run(fh_v81_inst_t *in, fh_v81_remote_arg_t *pra,
                             uint32_t method) {
  fh_v81_gemm_in_t gin;
  fh_v81_gemm_out_t gout;
  uint32_t iters, it;
  int32_t lock_rc = 0, unlock_rc = 0, status = FH_V81_OK;
  uint32_t used_hmx = 0u, used_vtcm = 0u;
  uint64_t u0 = 0u, u1 = 0u, c0 = 0u, c1 = 0u;

  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(gin))) return FH_V81_EBADPARM;
  fh_memcpy(&gin, pra[0].buf, (uint32_t)sizeof(gin));
  if (gin.magic != FH_V81_MAGIC) return FH_V81_EBADPARM;
  iters = (gin.iters != 0u) ? gin.iters : 1u;

  /* Pure zero-memory mxclracc.hf smoke test (nIn=1, nOut=1: pra[1]=gout) */
  if (method == FH_V81_METHOD_HMX_NOP &&
      (gin.flags & FH_V81_HMX_F_CLRACC_ONLY) != 0u) {
    if (!fh_check_pra(pra, 1u, (uint32_t)sizeof(gout))) return FH_V81_EBADPARM;
    if (in->hmx_powered == 0u || in->ctx_id == 0u) {
      status = FH_V81_EBADSTATE;
    } else {
#if defined(__hexagon__)
      if (compute_resource_hmx_lock != NULL &&
          compute_resource_hmx_unlock != NULL) {
        lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
      } else {
        lock_rc = FH_V81_EUNSUPPORTED;
      }
#endif
      u0 = fh_read_utimer();
      c0 = fh_read_upcycle();
#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
      if ((gin.flags & FH_V81_HMX_F_USE_HW) != 0u && lock_rc == 0) {
        used_hmx = 1u;
        for (it = 0u; it < iters; it++) hmx_v81_clracc_only();
      }
#endif
      u1 = fh_read_utimer();
      c1 = fh_read_upcycle();
#if defined(__hexagon__)
      if (lock_rc == 0 && compute_resource_hmx_unlock != NULL) {
        unlock_rc = (int32_t)compute_resource_hmx_unlock(in->ctx_id);
      }
#endif
      if (lock_rc != 0 || unlock_rc != 0) status = FH_V81_EFAILED;
    }
    fh_memset(&gout, 0, (uint32_t)sizeof(gout));
    gout.magic = FH_V81_MAGIC;
    gout.status = status;
    gout.hmx_lock_rc = lock_rc;
    gout.hmx_unlock_rc = unlock_rc;
    gout.used_hmx = used_hmx;
    gout.utimer_start = u0;
    gout.utimer_end = u1;
    gout.upcycle_start = c0;
    gout.upcycle_end = c1;
    gout.utimer_per_iter = fh_div_u64_u32(u1 - u0, iters);
    gout.upcycle_per_iter = fh_div_u64_u32(c1 - c0, iters);
    fh_memcpy(pra[1].buf, &gout, (uint32_t)sizeof(gout));
    return FH_V81_OK;
  }

  /* Tile / GEMM path (nIn=3, nOut=2: pra[1]=A, pra[2]=B, pra[3]=C, pra[4]=gout) */
  if (!fh_check_pra(pra, 4u, (uint32_t)sizeof(gout)) ||
      gin.m == 0u || gin.n == 0u || gin.k == 0u) {
    return FH_V81_EBADPARM;
  }
  {
    uint64_t a_bytes = (uint64_t)gin.m * gin.k * 2ull;
    uint64_t b_bytes = (uint64_t)gin.n * gin.k * 2ull;
    uint64_t c_bytes = (uint64_t)gin.m * gin.n * 2ull;
    uint32_t m_tiles = (gin.m + 31u) >> 5;
    uint32_t n_tiles = (gin.n + 31u) >> 5;
    uint32_t k_tiles = (gin.k + 31u) >> 5;
    uint64_t ta_bytes = (uint64_t)m_tiles * k_tiles * 2048ull;
    uint64_t tw_bytes = (uint64_t)n_tiles * k_tiles * 2048ull;
    uint64_t tc_bytes = (uint64_t)m_tiles * n_tiles * 2048ull;
    uint64_t need_vtcm = ta_bytes + tw_bytes + tc_bytes + 2048ull;

    if (pra[1].buf == NULL || pra[2].buf == NULL || pra[3].buf == NULL ||
        (uint64_t)pra[1].len < a_bytes || (uint64_t)pra[2].len < b_bytes ||
        (uint64_t)pra[3].len < c_bytes) {
      return FH_V81_EBADPARM;
    }

    if (in->hmx_powered == 0u || in->ctx_id == 0u || in->vtcm_ptr == NULL ||
        need_vtcm > (uint64_t)in->vtcm_size || m_tiles > 1023u ||
        n_tiles > 1023u || k_tiles > 1023u ||
        (((uintptr_t)in->vtcm_ptr) & 2047u) != 0u) {
      status = FH_V81_EBADSTATE;
    } else {
      uint8_t *vb = (uint8_t *)in->vtcm_ptr;
      uint16_t *va = (uint16_t *)vb;
      uint16_t *vw = (uint16_t *)(vb + ta_bytes);
      uint16_t *vc = (uint16_t *)(vb + ta_bytes + tw_bytes);
      uint32_t *vbs = (uint32_t *)(vb + ta_bytes + tw_bytes + tc_bytes);
      uint32_t mnk_pack = (m_tiles << 20) | (n_tiles << 10) | k_tiles;
      used_vtcm = 1u;
      in->w_loaded = 0u; /* scratch GEMM overwrites VTCM+0 */

      fh_pack_f16_a((const uint16_t *)pra[1].buf, gin.m, gin.k, m_tiles,
                    k_tiles, va);
      fh_pack_f16_w((const uint16_t *)pra[2].buf, gin.n, gin.k, n_tiles,
                    k_tiles, vw);
      fh_memset(vc, 0, (uint32_t)tc_bytes);
      fh_memset(vbs, 0, 256u);
      fh_f16_fill_identity_bs256(vbs);

#if defined(__hexagon__)
      if (compute_resource_hmx_lock != NULL &&
          compute_resource_hmx_unlock != NULL) {
        lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
      } else {
        lock_rc = FH_V81_EUNSUPPORTED;
      }
#endif
      u0 = fh_read_utimer();
      c0 = fh_read_upcycle();
#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
      if ((gin.flags & FH_V81_HMX_F_USE_HW) != 0u && lock_rc == 0) {
        used_hmx = 1u;
        if (m_tiles == 1u && n_tiles == 1u) {
          for (it = 0u; it < iters; it++) {
            hmx_v73_fp16_gemm_32x32(va, vw, vc, vbs, k_tiles, gin.cvt_ctrl);
          }
        } else {
          for (it = 0u; it < iters; it++) {
            hmx_v73_fp16_gemm_tiled(va, vw, vc, vbs, mnk_pack, gin.cvt_ctrl);
          }
        }
      } else {
        for (it = 0u; it < iters; it++) {
          fh_emulate_hmx_fp16_tiled(va, vw, vc, m_tiles, n_tiles, k_tiles,
                                    gin.cvt_ctrl);
        }
      }
#else
      (void)mnk_pack;
      for (it = 0u; it < iters; it++) {
        fh_emulate_hmx_fp16_tiled(va, vw, vc, m_tiles, n_tiles, k_tiles,
                                  gin.cvt_ctrl);
      }
#endif
      u1 = fh_read_utimer();
      c1 = fh_read_upcycle();
#if defined(__hexagon__)
      if (lock_rc == 0 && compute_resource_hmx_unlock != NULL) {
        unlock_rc = (int32_t)compute_resource_hmx_unlock(in->ctx_id);
      }
#endif
      fh_unpack_f16_c(vc, gin.m, gin.n, m_tiles, n_tiles,
                      (uint16_t *)pra[3].buf);
      if (lock_rc != 0 || unlock_rc != 0) status = FH_V81_EFAILED;
    }
  }

  fh_memset(&gout, 0, (uint32_t)sizeof(gout));
  gout.magic = FH_V81_MAGIC;
  gout.status = status;
  gout.hmx_lock_rc = lock_rc;
  gout.hmx_unlock_rc = unlock_rc;
  gout.used_hmx = used_hmx;
  gout.used_vtcm = used_vtcm;
  gout.utimer_start = u0;
  gout.utimer_end = u1;
  gout.upcycle_start = c0;
  gout.upcycle_end = c1;
  gout.utimer_per_iter = fh_div_u64_u32(u1 - u0, iters);
  gout.upcycle_per_iter = fh_div_u64_u32(c1 - c0, iters);
  fh_memcpy(pra[4].buf, &gout, (uint32_t)sizeof(gout));
  return FH_V81_OK;
}

/* Method 5: VLA LOAD_W (persistent VTCM cache at vtcm_ptr + 0) */
static int fh_handle_load_w(fh_v81_inst_t *in, fh_v81_remote_arg_t *pra) {
  fh_v81_load_w_in_t win;
  fh_v81_load_w_out_t out;
  uint32_t n_tiles, k_tiles;
  uint64_t w_in_bytes, w_vtcm_bytes;

  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(win)) ||
      !fh_check_pra(pra, 2u, (uint32_t)sizeof(out))) {
    return FH_V81_EBADPARM;
  }
  fh_memcpy(&win, pra[0].buf, (uint32_t)sizeof(win));
  if (win.magic != FH_V81_MAGIC || win.n == 0u || win.k == 0u) {
    return FH_V81_EBADPARM;
  }
  n_tiles = (win.n + 31u) >> 5;
  k_tiles = (win.k + 31u) >> 5;
  w_in_bytes = (uint64_t)win.n * win.k * 2ull;
  w_vtcm_bytes = (uint64_t)n_tiles * k_tiles * 2048ull;
  if (pra[1].buf == NULL ||
      (uint64_t)pra[1].len <
          (((win.flags & FH_V81_W_F_IS_PACKED) != 0u) ? w_vtcm_bytes
                                                      : w_in_bytes)) {
    return FH_V81_EBADPARM;
  }

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_MAGIC;
  out.n_tiles = n_tiles;
  out.k_tiles = k_tiles;

  if (in->vtcm_ptr == NULL || w_vtcm_bytes + 4096ull > (uint64_t)in->vtcm_size) {
    out.status = FH_V81_EBADSTATE;
  } else {
    if ((win.flags & FH_V81_W_F_IS_PACKED) != 0u) {
      fh_fast_copy_u64(in->vtcm_ptr, pra[1].buf, (uint32_t)w_vtcm_bytes);
    } else {
      fh_pack_f16_w((const uint16_t *)pra[1].buf, win.n, win.k, n_tiles,
                    k_tiles, (uint16_t *)in->vtcm_ptr);
    }
    in->w_loaded = 1u;
    in->w_n = win.n;
    in->w_k = win.k;
    in->w_vtcm_bytes = (uint32_t)w_vtcm_bytes;
    out.w_vtcm_bytes = (uint32_t)w_vtcm_bytes;
    out.status = FH_V81_OK;
  }

  fh_memcpy(pra[2].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_OK;
}

/* Method 6: VLA RUN_PROJ_CROUTON (zero-copy AHB DMA-BUF A -> HMX -> C) */
static int fh_handle_run_proj_crouton(fh_v81_inst_t *in,
                                      fh_v81_remote_arg_t *pra) {
  fh_v81_proj_in_t pin;
  fh_v81_proj_out_t out;
  uint32_t m_tiles, n_tiles, k_tiles;
  uint64_t a_bytes, c_bytes, ta_bytes, tc_bytes, need_vtcm;
  uint64_t ut0, ut1, uh0 = 0u, uh1 = 0u, ch0 = 0u, ch1 = 0u;
  int32_t lock_rc = 0, unlock_rc = 0, status = FH_V81_OK;
  uint32_t used_hmx = 0u, used_vtcm = 0u;

  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 3u, (uint32_t)sizeof(out))) {
    return FH_V81_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_V81_MAGIC || pin.m == 0u || pin.n == 0u || pin.k == 0u) {
    return FH_V81_EBADPARM;
  }

  m_tiles = (pin.m + 31u) >> 5;
  n_tiles = (pin.n + 31u) >> 5;
  k_tiles = (pin.k + 31u) >> 5;
  ta_bytes = (uint64_t)m_tiles * k_tiles * 2048ull;
  tc_bytes = (uint64_t)m_tiles * n_tiles * 2048ull;
  a_bytes = ((pin.flags & FH_V81_PROJ_F_A_IS_CROUTON) != 0u)
                ? ta_bytes
                : ((uint64_t)pin.m * pin.k * 2ull);
  c_bytes = ((pin.flags & FH_V81_PROJ_F_C_IS_CROUTON) != 0u)
                ? tc_bytes
                : ((uint64_t)pin.m * pin.n * 2ull);

  if (pra[1].buf == NULL || pra[2].buf == NULL ||
      (uint64_t)pra[1].len < a_bytes || (uint64_t)pra[2].len < c_bytes) {
    return FH_V81_EBADPARM;
  }

  ut0 = fh_read_utimer();
  need_vtcm = (uint64_t)in->w_vtcm_bytes + ta_bytes + tc_bytes + 2048ull;

  if (in->hmx_powered == 0u || in->ctx_id == 0u || in->vtcm_ptr == NULL ||
      in->w_loaded == 0u || in->w_n != pin.n || in->w_k != pin.k ||
      need_vtcm > (uint64_t)in->vtcm_size || m_tiles > 1023u ||
      n_tiles > 1023u || k_tiles > 1023u) {
    status = FH_V81_EBADSTATE;
  } else {
    uint8_t *vb = (uint8_t *)in->vtcm_ptr;
    uint16_t *vw = (uint16_t *)vb; /* cached W at VTCM+0 */
    uint16_t *va = (uint16_t *)(vb + in->w_vtcm_bytes);
    uint16_t *vc = (uint16_t *)(vb + in->w_vtcm_bytes + ta_bytes);
    uint32_t *vbs = (uint32_t *)(vb + in->w_vtcm_bytes + ta_bytes + tc_bytes);
    uint32_t mnk_pack = (m_tiles << 20) | (n_tiles << 10) | k_tiles;
    used_vtcm = 1u;

#if defined(__hexagon__)
    if ((pin.flags & FH_V81_PROJ_F_CACHE_CLEAN) != 0u &&
        qurt_mem_cache_clean != NULL) {
      (void)qurt_mem_cache_clean((uint32_t)(uintptr_t)pra[1].buf,
                                 (uint32_t)a_bytes,
                                 1 /* QURT_MEM_CACHE_INVALIDATE */,
                                 1 /* QURT_MEM_DCACHE */);
    }
#endif

    if ((pin.flags & FH_V81_PROJ_F_A_IS_CROUTON) != 0u) {
      fh_fast_copy_u64(va, pra[1].buf, (uint32_t)ta_bytes);
    } else {
      fh_pack_f16_a((const uint16_t *)pra[1].buf, pin.m, pin.k, m_tiles,
                    k_tiles, va);
    }
    fh_memset(vbs, 0, 256u);
    fh_f16_fill_identity_bs256(vbs);

#if defined(__hexagon__)
    if (compute_resource_hmx_lock != NULL &&
        compute_resource_hmx_unlock != NULL) {
      lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
    } else {
      lock_rc = FH_V81_EUNSUPPORTED;
    }
#endif
    uh0 = fh_read_utimer();
    ch0 = fh_read_upcycle();
#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
    if ((pin.flags & FH_V81_PROJ_F_USE_HW) != 0u && lock_rc == 0) {
      used_hmx = 1u;
      if (m_tiles == 1u && n_tiles == 1u) {
        hmx_v73_fp16_gemm_32x32(va, vw, vc, vbs, k_tiles, pin.cvt_ctrl);
      } else {
        hmx_v73_fp16_gemm_tiled(va, vw, vc, vbs, mnk_pack, pin.cvt_ctrl);
      }
    } else {
      fh_emulate_hmx_fp16_tiled(va, vw, vc, m_tiles, n_tiles, k_tiles,
                                pin.cvt_ctrl);
    }
#else
    (void)mnk_pack;
    fh_emulate_hmx_fp16_tiled(va, vw, vc, m_tiles, n_tiles, k_tiles,
                              pin.cvt_ctrl);
#endif
    uh1 = fh_read_utimer();
    ch1 = fh_read_upcycle();
#if defined(__hexagon__)
    if (lock_rc == 0 && compute_resource_hmx_unlock != NULL) {
      unlock_rc = (int32_t)compute_resource_hmx_unlock(in->ctx_id);
    }
#endif

    if ((pin.flags & FH_V81_PROJ_F_C_IS_CROUTON) != 0u) {
      fh_fast_copy_u64(pra[2].buf, vc, (uint32_t)tc_bytes);
    } else {
      fh_unpack_f16_c(vc, pin.m, pin.n, m_tiles, n_tiles,
                      (uint16_t *)pra[2].buf);
    }

#if defined(__hexagon__)
    if ((pin.flags & FH_V81_PROJ_F_CACHE_CLEAN) != 0u &&
        qurt_mem_cache_clean != NULL) {
      (void)qurt_mem_cache_clean((uint32_t)(uintptr_t)pra[2].buf,
                                 (uint32_t)c_bytes,
                                 2 /* QURT_MEM_CACHE_FLUSH_INVALIDATE */,
                                 1 /* QURT_MEM_DCACHE */);
    }
#endif
    if (lock_rc != 0 || unlock_rc != 0) status = FH_V81_EFAILED;
  }
  ut1 = fh_read_utimer();

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_MAGIC;
  out.status = status;
  out.hmx_lock_rc = lock_rc;
  out.hmx_unlock_rc = unlock_rc;
  out.used_hmx = used_hmx;
  out.used_vtcm = used_vtcm;
  out.utimer_total = (ut1 >= ut0) ? (ut1 - ut0) : 0u;
  out.utimer_hmx = (uh1 >= uh0) ? (uh1 - uh0) : 0u;
  out.upcycle_hmx = (ch1 >= ch0) ? (ch1 - ch0) : 0u;
  fh_memcpy(pra[3].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_OK;
}

/* Method 7: SHUTDOWN */
static int fh_handle_shutdown(fh_v81_inst_t *in, fh_v81_remote_arg_t *pra) {
  fh_v81_shutdown_in_t sin;
  fh_v81_shutdown_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(sin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_EBADPARM;
  }
  fh_memcpy(&sin, pra[0].buf, (uint32_t)sizeof(sin));
  if (sin.magic != FH_V81_MAGIC) return FH_V81_EBADPARM;

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_MAGIC;
  out.status = FH_V81_OK;

#if defined(__hexagon__)
  if (in->ctx_id != 0u && compute_resource_release != NULL) {
    out.release_rc = (int32_t)compute_resource_release(in->ctx_id);
    in->ctx_id = 0u;
    in->vtcm_raw = NULL;
    in->vtcm_ptr = NULL;
    in->vtcm_size = 0u;
  }
  if (in->hmx_powered != 0u) {
    if (in->hmx_mode_used >= 1u && in->hmx_mode_used <= 3u) {
      out.pwr_off_rc = (int32_t)fh_power_hmx_v2_call(in, 0u, 0u, 0u, 0u);
    } else {
      out.pwr_off_rc = (int32_t)fh_power_hmx_v1_call(in, 0u);
    }
    in->hmx_powered = 0u;
    in->hmx_mode_used = 0u;
  }
  if (HAP_power_destroy_client != NULL && in->pwr_ctx != 0) {
    (void)HAP_power_destroy_client(&in->pwr_ctx);
    in->pwr_ctx = 0;
  }
#else
  free(in->vtcm_raw);
  in->vtcm_raw = NULL;
  in->vtcm_ptr = NULL;
  in->vtcm_size = 0u;
  in->ctx_id = 0u;
  in->hmx_powered = 0u;
  in->hmx_mode_used = 0u;
#endif
  in->w_loaded = 0u;
  in->w_n = 0u;
  in->w_k = 0u;
  in->w_vtcm_bytes = 0u;

  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_OK;
}

static int fh_dispatch(fh_v81_inst_t *in, uint32_t sc,
                       fh_v81_remote_arg_t *pra) {
  uint32_t method;
  if (sc == 0x00020001u || sc == 0x01000010u) return FH_V81_OK;
  if (pra == NULL) return FH_V81_EBADPARM;
  method = FH_V81_SCALARS_METHOD(sc);
  switch (method) {
    case FH_V81_METHOD_PING:
      return fh_handle_ping(in, pra);
    case FH_V81_METHOD_HMX_POWER:
      return fh_handle_hmx_power(in, pra);
    case FH_V81_METHOD_HMX_CRM:
      return fh_handle_hmx_crm(in, pra);
    case FH_V81_METHOD_HMX_NOP:
    case FH_V81_METHOD_HMX_GEMM:
      return fh_handle_hmx_run(in, pra, method);
    case FH_V81_METHOD_LOAD_W:
      return fh_handle_load_w(in, pra);
    case FH_V81_METHOD_RUN_PROJ_CROUTON:
      return fh_handle_run_proj_crouton(in, pra);
    case FH_V81_METHOD_SHUTDOWN:
      return fh_handle_shutdown(in, pra);
    default:
      return FH_V81_EUNSUPPORTED;
  }
}

__attribute__((visibility("default"))) int fh_v81_hmx_skel_invoke(
    uint32_t sc, fh_v81_remote_arg_t *pra) {
  return fh_dispatch(&g_inst[0], sc, pra);
}

__attribute__((visibility("default"))) int fh_v81_hmx_skel_handle_invoke(
    uint64_t h, uint32_t sc, fh_v81_remote_arg_t *pra) {
  uint32_t idx = (h == 2ull) ? 1u : 0u;
#if defined(__hexagon__)
  idx = 0u;
#endif
  return fh_dispatch(&g_inst[idx], sc, pra);
}

__attribute__((visibility("default"))) int skel_invoke(
    uint32_t sc, fh_v81_remote_arg_t *pra) {
  return fh_dispatch(&g_inst[0], sc, pra);
}
