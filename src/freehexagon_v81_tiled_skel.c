/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * libfreehexagon_v81_hmx_tiled_skel.c - Clean-Room Hexagon v81 Shader-Direct
 * Tiled AHardwareBuffer <-> HMX Zero-Copy VLA Skeleton (v2).
 *
 * 3-PHDR upstream LLVM 23.1.6 ELF (-mcpu=hexagonv81 -mhvx -mhvx-length=128b),
 * ZERO Qualcomm SDK, ZERO SWIV, ZERO DT_NEEDED, ZERO qurt_hmx_*, ZERO expf.
 */

#include "freehexagon_v81_tiled_abi.h"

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

#if defined(__hexagon__)
extern uint32_t fh_hvx_stream_copy_128b(void *dst, const void *src,
                                        uint32_t n_bytes, uint32_t do_l2fetch);
extern void fh_dccleaninva_range(void *addr, uint32_t n_bytes);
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
  return __sync_add_and_fetch((uint64_t *)&fake_u, 192ull);
#endif
}

static uint64_t fh_read_upcycle(void) {
#if defined(__hexagon__)
  uint64_t v;
  __asm__ volatile("%0 = c15:14" : "=r"(v));
  return v;
#else
  return fh_read_utimer() * 95u;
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

static void fh_pack_f16_a_strip(const uint16_t *a_mk, uint32_t m_total,
                                uint32_t k, uint32_t mt_start,
                                uint32_t mt_count, uint32_t k_tiles,
                                uint16_t *vtcm_a) {
  uint32_t lmt, kt, r, c;
  for (lmt = 0u; lmt < mt_count; lmt++) {
    uint32_t mt = mt_start + lmt;
    for (kt = 0u; kt < k_tiles; kt++) {
      uint16_t *tile = vtcm_a + ((size_t)lmt * k_tiles + kt) * 1024u;
      for (r = 0u; r < 32u; r++) {
        uint32_t gm = mt * 32u + r;
        const uint16_t *src =
            (gm < m_total) ? (a_mk + (size_t)gm * k + kt * 32u) : NULL;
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

static void fh_unpack_f16_c_strip(const uint16_t *vtcm_c, uint32_t m_total,
                                  uint32_t n, uint32_t mt_start,
                                  uint32_t mt_count, uint32_t n_tiles,
                                  uint16_t *c_mn) {
  uint32_t lmt, nt, r, oc;
  for (lmt = 0u; lmt < mt_count; lmt++) {
    uint32_t mt = mt_start + lmt;
    for (nt = 0u; nt < n_tiles; nt++) {
      const uint16_t *tile = vtcm_c + ((size_t)lmt * n_tiles + nt) * 1024u;
      for (r = 0u; r < 32u; r++) {
        uint32_t gm = mt * 32u + r;
        if (gm >= m_total) continue;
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
  int do_relu = (cvt_ctrl == FH_V81_TILED_CVT_RELU);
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
/* Weak QuRT / HAP / CRM / HAP_mmap2 symbols (ZERO qurt_hmx_*!)              */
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
extern int compute_resource_hmx_unlock(uint32_t context_id)
    __attribute__((weak));
extern int compute_resource_release(uint32_t context_id) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern int qurt_hvx_get_units(void) __attribute__((weak));
extern int qurt_mem_cache_clean(uint32_t addr, uint32_t size, int opcode,
                                int type) __attribute__((weak));
extern void *HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd,
                       long offset) __attribute__((weak));
extern void *HAP_mmap(void *addr, int len, int prot, int flags, int fd,
                      long offset) __attribute__((weak));
extern int HAP_munmap2(void *addr, size_t len) __attribute__((weak));
extern int HAP_munmap(void *addr, int len) __attribute__((weak));
extern int HAP_mmap_get(int fd, void **vaddr, uint64_t *paddr)
    __attribute__((weak));
extern int HAP_mmap_put(int fd) __attribute__((weak));
#endif

static uint32_t fh_sym_mask(void) {
#if defined(__hexagon__)
  uint32_t m = 0u;
  if (HAP_power_set != NULL) m |= FH_V81_TILED_SYM_HAP_POWER;
  if (compute_resource_attr_init != NULL) m |= FH_V81_TILED_SYM_CRM_INIT;
  if (compute_resource_attr_set_vtcm_param_v2 != NULL)
    m |= FH_V81_TILED_SYM_CRM_VTCM;
  if (compute_resource_attr_set_hmx_param != NULL)
    m |= FH_V81_TILED_SYM_CRM_HMX_PARAM;
  if (compute_resource_acquire != NULL) m |= FH_V81_TILED_SYM_CRM_ACQUIRE;
  if (compute_resource_attr_get_vtcm_ptr_v2 != NULL)
    m |= FH_V81_TILED_SYM_CRM_GET_VTCM;
  if (compute_resource_hmx_lock != NULL) m |= FH_V81_TILED_SYM_CRM_HMX_LOCK;
  if (compute_resource_hmx_unlock != NULL) m |= FH_V81_TILED_SYM_CRM_HMX_UNLOCK;
  if (compute_resource_release != NULL) m |= FH_V81_TILED_SYM_CRM_RELEASE;
  if (qurt_hvx_lock != NULL && qurt_hvx_unlock != NULL)
    m |= FH_V81_TILED_SYM_HVX_LOCK;
  if (qurt_hvx_get_units != NULL) m |= FH_V81_TILED_SYM_HVX_GET_UNITS;
  if (HAP_query_total_VTCM != NULL) m |= FH_V81_TILED_SYM_HAP_QUERY_VTCM;
  if (qurt_mem_cache_clean != NULL) m |= FH_V81_TILED_SYM_CACHE_CLEAN;
  if (compute_resource_attr_set_serialize != NULL)
    m |= FH_V81_TILED_SYM_CRM_SERIALIZE;
  if (HAP_mmap2 != NULL) m |= FH_V81_TILED_SYM_HAP_MMAP2;
  if (HAP_mmap != NULL) m |= FH_V81_TILED_SYM_HAP_MMAP;
  if (HAP_mmap_get != NULL) m |= FH_V81_TILED_SYM_HAP_MMAP_GET;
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
  uint32_t hmx_mode_used;
  int pwr_ctx;
  /* Persistent VTCM cached W + pre-filled identity bs256 */
  uint32_t w_loaded;
  uint32_t w_n;
  uint32_t w_k;
  uint32_t w_vtcm_bytes;
  /* Persistent DSP-side AHB DMA-BUF arena mapping (MAP_ARENA) */
  void *arena_va;
  uint64_t arena_size;
  uint32_t arena_fd;
  uint32_t arena_map_method; /* 1=mmap2, 2=mmap, 3=mmap_get, 4=host */
} fh_v81_tiled_inst_t;

static fh_v81_tiled_inst_t g_inst[2];

#if !defined(__hexagon__)
static void *g_host_mock_arena_base = NULL;
static size_t g_host_mock_arena_size = 0u;

void fh_v81_tiled_host_set_mock_arena(void *base, size_t size) {
  g_host_mock_arena_base = base;
  g_host_mock_arena_size = size;
}
#endif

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

/* Stream copy using 128B HVX vmem + optional l2fetch (auto fallback to u64) */
static uint32_t fh_copy_stream(void *dst, const void *src, uint32_t n_bytes,
                               uint32_t want_hvx, uint32_t want_l2fetch,
                               int32_t *hvx_lock_rc_out,
                               uint32_t *used_l2fetch_out) {
  if (hvx_lock_rc_out) *hvx_lock_rc_out = 0;
  if (used_l2fetch_out) *used_l2fetch_out = 0u;
  if (n_bytes == 0u) return 0u;

#if defined(__hexagon__)
  if (want_hvx != 0u && n_bytes >= 128u && qurt_hvx_lock != NULL &&
      qurt_hvx_unlock != NULL) {
    int lrc = qurt_hvx_lock(1 /* QURT_HVX_MODE_128B */);
    if (hvx_lock_rc_out) *hvx_lock_rc_out = (int32_t)lrc;
    if (lrc == 0) {
      uint32_t done = fh_hvx_stream_copy_128b(dst, src, n_bytes, want_l2fetch);
      (void)qurt_hvx_unlock();
      if (done < n_bytes) {
        fh_memcpy((uint8_t *)dst + done, (const uint8_t *)src + done,
                  n_bytes - done);
      }
      if (used_l2fetch_out && want_l2fetch != 0u) *used_l2fetch_out = 1u;
      return 1u;
    }
  }
#else
  (void)want_hvx;
  (void)want_l2fetch;
#endif
  fh_fast_copy_u64(dst, src, n_bytes);
  return 0u;
}

#if defined(__hexagon__)
static void fh_power_core_and_hvx(fh_v81_tiled_inst_t *in, int32_t *apptype_rc,
                                  int32_t *turbo_rc, int32_t *hvx_pwr_rc) {
  uint8_t req[120] __attribute__((aligned(8)));
  uint32_t corner = 7u, lat = 10u;
  int rc;
  *apptype_rc = FH_V81_TILED_EUNSUPPORTED;
  *turbo_rc = FH_V81_TILED_EUNSUPPORTED;
  *hvx_pwr_rc = FH_V81_TILED_EUNSUPPORTED;
  if (HAP_power_set == NULL) return;

  in->pwr_ctx = 1;

  /* Step 1: HAP_power_set_apptype (type=3, COMPUTE=4) */
  fh_memset(req, 0, 120u);
  req[0x00] = 3u;
  req[0x08] = 4u;
  *apptype_rc = (int32_t)HAP_power_set(&in->pwr_ctx, req);

  /* Step 2: HAP_power_set_DCVS_v3 (type=12, TURBO_PLUS=7 fallback TURBO=6) */
  fh_memset(req, 0, 120u);
  req[0x00] = 12u;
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
  *turbo_rc = (int32_t)rc;

  /* Step 3: HAP_power_set_HVX (type=2, power_up=1) */
  fh_memset(req, 0, 120u);
  req[0x00] = 2u;
  req[0x08] = 1u;
  *hvx_pwr_rc = (int32_t)HAP_power_set(&in->pwr_ctx, req);
}

static int fh_power_hmx_v2_call(fh_v81_tiled_inst_t *in, uint8_t power_up,
                                uint8_t set_clock, uint8_t pick_default,
                                uint16_t freq_corner) {
  uint8_t req[64] __attribute__((aligned(8)));
  if (HAP_power_set == NULL) return FH_V81_TILED_EUNSUPPORTED;
  fh_memset(req, 0, 64u);
  req[0x00] = 14u; /* HAP_power_set_HMX_v2 */
  req[0x08] = power_up;
  req[0x09] = set_clock;
  req[0x0a] = pick_default;
  fh_memcpy(&req[0x0c], &freq_corner, 2u);
  fh_memcpy(&req[0x0e], &freq_corner, 2u);
  fh_memcpy(&req[0x10], &freq_corner, 2u);
  req[0x12] = 0u;
  return HAP_power_set(&in->pwr_ctx, req);
}

static int fh_power_hmx_v1_call(fh_v81_tiled_inst_t *in, uint8_t power_up) {
  uint8_t req[64] __attribute__((aligned(8)));
  if (HAP_power_set == NULL) return FH_V81_TILED_EUNSUPPORTED;
  fh_memset(req, 0, 64u);
  req[0x00] = 13u; /* HAP_power_set_HMX */
  req[0x08] = power_up;
  return HAP_power_set(&in->pwr_ctx, req);
}

static uint32_t fh_hvx_128b_sanity(int32_t *lock_rc_out) {
  uint32_t a[32] __attribute__((aligned(128)));
  uint32_t b[32] __attribute__((aligned(128)));
  uint32_t c[32] __attribute__((aligned(128)));
  uint32_t i, sum = 0u;
  int rc;
  *lock_rc_out = FH_V81_TILED_EUNSUPPORTED;
  if (qurt_hvx_lock == NULL || qurt_hvx_unlock == NULL) return 0u;
  for (i = 0u; i < 32u; i++) {
    a[i] = 0x100u + i;
    b[i] = 0x200u + 3u * i;
    c[i] = 0u;
  }
  rc = qurt_hvx_lock(1 /* QURT_HVX_MODE_128B */);
  *lock_rc_out = (int32_t)rc;
  if (rc != 0) return 0u;
  __asm__ volatile(
      "v0 = vmem(%0+#0)\n\t"
      "v1 = vmem(%1+#0)\n\t"
      "v2.w = vadd(v0.w, v1.w)\n\t"
      "vmem(%2+#0) = v2\n\t"
      :
      : "r"(a), "r"(b), "r"(c)
      : "v0", "v1", "v2", "memory");
  (void)qurt_hvx_unlock();
  for (i = 0u; i < 32u; i++) sum += c[i];
  return sum;
}
#endif

static int fh_unmap_arena_internal(fh_v81_tiled_inst_t *in) {
  int rc = 0;
  if (in->arena_va == NULL) return 0;
#if defined(__hexagon__)
  if (in->arena_map_method == 1u && HAP_munmap2 != NULL) {
    rc = HAP_munmap2(in->arena_va, (size_t)in->arena_size);
  } else if (in->arena_map_method == 2u && HAP_munmap != NULL) {
    rc = HAP_munmap(in->arena_va, (int)in->arena_size);
  } else if (in->arena_map_method == 3u && HAP_mmap_put != NULL) {
    rc = HAP_mmap_put((int)in->arena_fd);
  }
#endif
  in->arena_va = NULL;
  in->arena_size = 0u;
  in->arena_fd = 0u;
  in->arena_map_method = 0u;
  return rc;
}

static int fh_check_pra(const fh_v81_tiled_remote_arg_t *pra, uint32_t idx,
                        uint32_t min_len) {
  return (pra != NULL && pra[idx].buf != NULL && pra[idx].len >= min_len);
}

/* ------------------------------------------------------------------------- */
/* Method 0: PING / HVX 128B sanity                                          */
/* ------------------------------------------------------------------------- */

static int fh_handle_ping(fh_v81_tiled_inst_t *in,
                          fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_ping_in_t pin;
  fh_v81_tiled_ping_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_V81_TILED_MAGIC) return FH_V81_TILED_EBADPARM;

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_TILED_MAGIC;
  out.abi_version = FH_V81_TILED_ABI_VERSION;
#if defined(__hexagon__)
  out.is_hexagon = 1u;
#else
  out.is_hexagon = 0u;
#endif
  out.compiled_arch = FH_COMPILED_ARCH;
  out.live_isa_compiled = FH_HMX_ENABLE_LIVE_ISA ? 1u : 0u;
  out.sym_mask = fh_sym_mask();
  out.vtcm_query_rc = FH_V81_TILED_EUNSUPPORTED;
  out.apptype_rc = FH_V81_TILED_EUNSUPPORTED;
  out.turbo_rc = FH_V81_TILED_EUNSUPPORTED;
  out.hvx_pwr_rc = FH_V81_TILED_EUNSUPPORTED;
  out.hvx_lock_rc = FH_V81_TILED_EUNSUPPORTED;

#if defined(__hexagon__)
  if (qurt_hvx_get_units != NULL) {
    out.hvx_units_raw = (uint32_t)qurt_hvx_get_units();
  }
  if (HAP_query_total_VTCM != NULL) {
    uint32_t ps = 0u, pc = 0u;
    out.vtcm_query_rc = (int32_t)HAP_query_total_VTCM(&ps, &pc);
    out.vtcm_page_size = ps;
    out.vtcm_page_count = pc;
    out.vtcm_total_bytes = ps * pc;
  }
  if ((pin.flags & FH_V81_TILED_PING_F_TURBO) != 0u) {
    fh_power_core_and_hvx(in, &out.apptype_rc, &out.turbo_rc, &out.hvx_pwr_rc);
  }
  if ((pin.flags & FH_V81_TILED_PING_F_HVX) != 0u) {
    out.hvx_checksum = fh_hvx_128b_sanity(&out.hvx_lock_rc);
  }
#else
  (void)in;
  out.hvx_units_raw = 0x00000404u;
  out.vtcm_query_rc = 0;
  out.vtcm_page_size = 8u * 1024u * 1024u;
  out.vtcm_page_count = 1u;
  out.vtcm_total_bytes = 8u * 1024u * 1024u;
  out.apptype_rc = 0;
  out.turbo_rc = 0;
  out.hvx_pwr_rc = 0;
  out.hvx_lock_rc = 0;
  out.hvx_checksum = FH_V81_TILED_HVX_EXPECTED_SUM;
#endif
  out.eff_mhz_x1000 = fh_measure_eff_mhz_x1000(
      &out.utimer_before, &out.utimer_after, &out.upcycle_before,
      &out.upcycle_after);
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_TILED_OK;
}

/* ------------------------------------------------------------------------- */
/* Method 1: HMX_POWER                                                       */
/* ------------------------------------------------------------------------- */

static int fh_handle_hmx_power(fh_v81_tiled_inst_t *in,
                               fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_power_in_t pin;
  fh_v81_tiled_power_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_V81_TILED_MAGIC) return FH_V81_TILED_EBADPARM;

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_TILED_MAGIC;
  out.sym_mask = fh_sym_mask();
  out.apptype_rc = FH_V81_TILED_EUNSUPPORTED;
  out.turbo_rc = FH_V81_TILED_EUNSUPPORTED;
  out.hvx_pwr_rc = FH_V81_TILED_EUNSUPPORTED;
  out.hmx_v2_max_rc = FH_V81_TILED_EUNSUPPORTED;
  out.hmx_v2_turl2_rc = FH_V81_TILED_EUNSUPPORTED;
  out.hmx_v2_def_rc = FH_V81_TILED_EUNSUPPORTED;
  out.hmx_v1_rc = FH_V81_TILED_EUNSUPPORTED;

#if defined(__hexagon__)
  fh_power_core_and_hvx(in, &out.apptype_rc, &out.turbo_rc, &out.hvx_pwr_rc);
  if (in->hmx_powered != 0u) {
    out.hmx_mode_used = in->hmx_mode_used;
    out.status = FH_V81_TILED_OK;
  } else {
    uint32_t f = (pin.flags != 0u) ? pin.flags : FH_V81_TILED_PWR_F_ALL_FALLBACK;
    int ok = 0;
    if (!ok && (f & FH_V81_TILED_PWR_F_TRY_V2_MAX) != 0u) {
      out.hmx_v2_max_rc =
          (int32_t)fh_power_hmx_v2_call(in, 1u, 1u, 0u, 0xFFFFu);
      if (out.hmx_v2_max_rc == 0) {
        out.hmx_mode_used = 1u;
        ok = 1;
      }
    }
    if (!ok && (f & FH_V81_TILED_PWR_F_TRY_V2_TURL2) != 0u) {
      out.hmx_v2_turl2_rc =
          (int32_t)fh_power_hmx_v2_call(in, 1u, 1u, 0u, 0x02B0u);
      if (out.hmx_v2_turl2_rc == 0) {
        out.hmx_mode_used = 2u;
        ok = 1;
      }
    }
    if (!ok && (f & FH_V81_TILED_PWR_F_TRY_V2_DEFAULT) != 0u) {
      out.hmx_v2_def_rc = (int32_t)fh_power_hmx_v2_call(in, 1u, 1u, 1u, 0u);
      if (out.hmx_v2_def_rc == 0) {
        out.hmx_mode_used = 3u;
        ok = 1;
      }
    }
    if (!ok && (f & FH_V81_TILED_PWR_F_TRY_V1) != 0u) {
      out.hmx_v1_rc = (int32_t)fh_power_hmx_v1_call(in, 1u);
      if (out.hmx_v1_rc == 0) {
        out.hmx_mode_used = 4u;
        ok = 1;
      }
    }
    if (ok) {
      in->hmx_powered = 1u;
      in->hmx_mode_used = out.hmx_mode_used;
      out.status = FH_V81_TILED_OK;
    } else {
      out.status = FH_V81_TILED_EFAILED;
    }
  }
#else
  in->hmx_powered = 1u;
  in->hmx_mode_used = 1u;
  out.apptype_rc = 0;
  out.turbo_rc = 0;
  out.hvx_pwr_rc = 0;
  out.hmx_v2_max_rc = 0;
  out.hmx_mode_used = 1u;
  out.status = FH_V81_TILED_OK;
#endif
  out.eff_mhz_x1000 = fh_measure_eff_mhz_x1000(NULL, NULL, NULL, NULL);
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_TILED_OK;
}

/* ------------------------------------------------------------------------- */
/* Method 2: HMX_CRM                                                         */
/* ------------------------------------------------------------------------- */

static int fh_handle_hmx_crm(fh_v81_tiled_inst_t *in,
                             fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_crm_in_t cin;
  fh_v81_tiled_crm_out_t out;
  uint32_t req_bytes;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(cin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&cin, pra[0].buf, (uint32_t)sizeof(cin));
  if (cin.magic != FH_V81_TILED_MAGIC) return FH_V81_TILED_EBADPARM;

  req_bytes = (cin.vtcm_req_mb != 0u ? cin.vtcm_req_mb : 8u) * 1024u * 1024u;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_TILED_MAGIC;
  out.lock_rc = FH_V81_TILED_EUNSUPPORTED;
  out.unlock_rc = FH_V81_TILED_EUNSUPPORTED;

#if defined(__hexagon__)
  if (in->ctx_id == 0u) {
    fh_crm_attr_t attr;
    void *vp = NULL;
    uint32_t vsz = 0u;
    uint32_t timeout = (cin.timeout_us != 0u) ? cin.timeout_us : 2000000u;
    if (compute_resource_attr_init == NULL ||
        compute_resource_attr_set_vtcm_param_v2 == NULL ||
        compute_resource_attr_set_hmx_param == NULL ||
        compute_resource_acquire == NULL ||
        compute_resource_attr_get_vtcm_ptr_v2 == NULL) {
      out.status = FH_V81_TILED_EUNSUPPORTED;
      fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
      return FH_V81_TILED_OK;
    }
    fh_memset(&attr, 0, (uint32_t)sizeof(attr));
    compute_resource_attr_init(&attr);
    if (compute_resource_attr_set_serialize != NULL) {
      (void)compute_resource_attr_set_serialize(&attr, 0u);
    }
    out.vtcm_param_rc = (int32_t)compute_resource_attr_set_vtcm_param_v2(
        &attr, req_bytes, req_bytes, req_bytes);
    out.hmx_param_rc = (int32_t)compute_resource_attr_set_hmx_param(&attr, 1u);
    in->ctx_id = compute_resource_acquire(&attr, timeout);
    if (in->ctx_id == 0u) {
      out.status = FH_V81_TILED_EFAILED;
      fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
      return FH_V81_TILED_OK;
    }
    (void)compute_resource_attr_get_vtcm_ptr_v2(&attr, &vp, &vsz);
    in->vtcm_raw = vp;
    in->vtcm_ptr = (void *)(((uintptr_t)vp + 2047u) & ~(uintptr_t)2047u);
    in->vtcm_size =
        vsz - (uint32_t)((uintptr_t)in->vtcm_ptr - (uintptr_t)vp);
  }
  out.ctx_id = in->ctx_id;
  out.vtcm_bytes = in->vtcm_size;
  out.vtcm_addr_low = (uint32_t)(uintptr_t)in->vtcm_ptr;
  if (cin.test_lock != 0u) {
    if (compute_resource_hmx_lock != NULL &&
        compute_resource_hmx_unlock != NULL) {
      out.lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
      if (out.lock_rc == 0) {
        out.unlock_rc = (int32_t)compute_resource_hmx_unlock(in->ctx_id);
      }
    }
    out.status =
        (out.lock_rc == 0 && out.unlock_rc == 0) ? FH_V81_TILED_OK
                                                 : FH_V81_TILED_EFAILED;
  } else {
    out.lock_rc = 0;
    out.unlock_rc = 0;
    out.status = (in->vtcm_ptr != NULL && in->vtcm_size >= 4096u)
                     ? FH_V81_TILED_OK
                     : FH_V81_TILED_EFAILED;
  }
#else
  if (in->vtcm_raw == NULL) {
    in->vtcm_raw = malloc((size_t)req_bytes + 4096u);
    if (in->vtcm_raw == NULL) {
      out.status = FH_V81_TILED_EFAILED;
      fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
      return FH_V81_TILED_OK;
    }
    in->vtcm_ptr =
        (void *)(((uintptr_t)in->vtcm_raw + 2047u) & ~(uintptr_t)2047u);
    in->vtcm_size = req_bytes;
    in->ctx_id = 1u;
  }
  out.ctx_id = in->ctx_id;
  out.vtcm_bytes = in->vtcm_size;
  out.vtcm_addr_low = (uint32_t)(uintptr_t)in->vtcm_ptr;
  out.lock_rc = 0;
  out.unlock_rc = 0;
  out.status = FH_V81_TILED_OK;
#endif
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_TILED_OK;
}

/* ------------------------------------------------------------------------- */
/* Method 3 (HMX_NOP) & Method 4 (HMX_GEMM)                                  */
/* ------------------------------------------------------------------------- */

static int fh_handle_hmx_run(fh_v81_tiled_inst_t *in,
                             fh_v81_tiled_remote_arg_t *pra, uint32_t method) {
  fh_v81_tiled_gemm_in_t gin;
  fh_v81_tiled_gemm_out_t gout;
  uint32_t m_tiles, n_tiles, k_tiles, iters, it;
  uint64_t a_bytes, b_bytes, c_bytes, ta_bytes, tw_bytes, tc_bytes, need_vtcm;
  uint64_t u0 = 0u, u1 = 0u, c0 = 0u, c1 = 0u;
  int32_t lock_rc = 0, unlock_rc = 0, status = FH_V81_TILED_OK;
  uint32_t used_hmx = 0u, used_vtcm = 0u;

  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(gin))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&gin, pra[0].buf, (uint32_t)sizeof(gin));
  if (gin.magic != FH_V81_TILED_MAGIC) return FH_V81_TILED_EBADPARM;

  if (method == FH_V81_TILED_METHOD_HMX_NOP &&
      (gin.flags & FH_V81_TILED_HMX_F_CLRACC_ONLY) != 0u) {
    if (!fh_check_pra(pra, 1u, (uint32_t)sizeof(gout))) {
      return FH_V81_TILED_EBADPARM;
    }
    fh_memset(&gout, 0, (uint32_t)sizeof(gout));
    gout.magic = FH_V81_TILED_MAGIC;
    if (in->hmx_powered == 0u || in->ctx_id == 0u) {
      gout.status = FH_V81_TILED_EBADSTATE;
      fh_memcpy(pra[1].buf, &gout, (uint32_t)sizeof(gout));
      return FH_V81_TILED_OK;
    }
#if defined(__hexagon__)
    if (compute_resource_hmx_lock != NULL &&
        compute_resource_hmx_unlock != NULL) {
      lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
    } else {
      lock_rc = FH_V81_TILED_EUNSUPPORTED;
    }
#endif
    u0 = fh_read_utimer();
    c0 = fh_read_upcycle();
#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
    if ((gin.flags & FH_V81_TILED_HMX_F_USE_HW) != 0u && lock_rc == 0) {
      used_hmx = 1u;
      hmx_v81_clracc_only();
    }
#endif
    u1 = fh_read_utimer();
    c1 = fh_read_upcycle();
#if defined(__hexagon__)
    if (lock_rc == 0 && compute_resource_hmx_unlock != NULL) {
      unlock_rc = (int32_t)compute_resource_hmx_unlock(in->ctx_id);
    }
#endif
    gout.status = (lock_rc == 0 && unlock_rc == 0) ? FH_V81_TILED_OK
                                                   : FH_V81_TILED_EFAILED;
    gout.hmx_lock_rc = lock_rc;
    gout.hmx_unlock_rc = unlock_rc;
    gout.used_hmx = used_hmx;
    gout.used_vtcm = (in->vtcm_ptr != NULL) ? 1u : 0u;
    gout.utimer_start = u0;
    gout.utimer_end = u1;
    gout.upcycle_start = c0;
    gout.upcycle_end = c1;
    gout.utimer_per_iter = u1 - u0;
    gout.upcycle_per_iter = c1 - c0;
    fh_memcpy(pra[1].buf, &gout, (uint32_t)sizeof(gout));
    return FH_V81_TILED_OK;
  }

  if (gin.m == 0u || gin.n == 0u || gin.k == 0u ||
      !fh_check_pra(pra, 4u, (uint32_t)sizeof(gout))) {
    return FH_V81_TILED_EBADPARM;
  }
  a_bytes = (uint64_t)gin.m * gin.k * 2ull;
  b_bytes = (uint64_t)gin.n * gin.k * 2ull;
  c_bytes = (uint64_t)gin.m * gin.n * 2ull;
  if (pra[1].buf == NULL || pra[2].buf == NULL || pra[3].buf == NULL ||
      (uint64_t)pra[1].len < a_bytes || (uint64_t)pra[2].len < b_bytes ||
      (uint64_t)pra[3].len < c_bytes) {
    return FH_V81_TILED_EBADPARM;
  }

  m_tiles = (gin.m + 31u) >> 5;
  n_tiles = (gin.n + 31u) >> 5;
  k_tiles = (gin.k + 31u) >> 5;
  iters = (gin.iters != 0u) ? gin.iters : 1u;
  ta_bytes = (uint64_t)m_tiles * k_tiles * 2048ull;
  tw_bytes = (uint64_t)n_tiles * k_tiles * 2048ull;
  tc_bytes = (uint64_t)m_tiles * n_tiles * 2048ull;
  need_vtcm = ta_bytes + tw_bytes + tc_bytes + 2048ull;

  if (in->hmx_powered == 0u || in->ctx_id == 0u || in->vtcm_ptr == NULL ||
      need_vtcm > (uint64_t)in->vtcm_size || m_tiles > 1023u ||
      n_tiles > 1023u || k_tiles > 1023u) {
    status = FH_V81_TILED_EBADSTATE;
  } else {
    uint8_t *vb = (uint8_t *)in->vtcm_ptr;
    uint16_t *va = (uint16_t *)vb;
    uint16_t *vw = (uint16_t *)(vb + ta_bytes);
    uint16_t *vc = (uint16_t *)(vb + ta_bytes + tw_bytes);
    uint32_t *vbs = (uint32_t *)(vb + ta_bytes + tw_bytes + tc_bytes);
    uint32_t mnk_pack = (m_tiles << 20) | (n_tiles << 10) | k_tiles;
    used_vtcm = 1u;

    fh_pack_f16_a_strip((const uint16_t *)pra[1].buf, gin.m, gin.k, 0u, m_tiles,
                        k_tiles, va);
    fh_pack_f16_w((const uint16_t *)pra[2].buf, gin.n, gin.k, n_tiles, k_tiles,
                  vw);
    fh_memset(vbs, 0, 256u);
    fh_f16_fill_identity_bs256(vbs);

#if defined(__hexagon__)
    if (compute_resource_hmx_lock != NULL &&
        compute_resource_hmx_unlock != NULL) {
      lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
    } else {
      lock_rc = FH_V81_TILED_EUNSUPPORTED;
    }
#endif
    u0 = fh_read_utimer();
    c0 = fh_read_upcycle();
#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
    if ((gin.flags & FH_V81_TILED_HMX_F_USE_HW) != 0u && lock_rc == 0) {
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
    fh_unpack_f16_c_strip(vc, gin.m, gin.n, 0u, m_tiles, n_tiles,
                          (uint16_t *)pra[3].buf);
    if (lock_rc != 0 || unlock_rc != 0) status = FH_V81_TILED_EFAILED;
  }

  fh_memset(&gout, 0, (uint32_t)sizeof(gout));
  gout.magic = FH_V81_TILED_MAGIC;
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
  return FH_V81_TILED_OK;
}

/* ------------------------------------------------------------------------- */
/* Method 5: LOAD_W (caches W at VTCM+0 and identity bs256 at +w_bytes)      */
/* ------------------------------------------------------------------------- */

static int fh_handle_load_w(fh_v81_tiled_inst_t *in,
                            fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_load_w_in_t win;
  fh_v81_tiled_load_w_out_t out;
  uint32_t n_tiles, k_tiles;
  uint64_t w_in_bytes, w_vtcm_bytes;

  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(win)) ||
      !fh_check_pra(pra, 2u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&win, pra[0].buf, (uint32_t)sizeof(win));
  if (win.magic != FH_V81_TILED_MAGIC || win.n == 0u || win.k == 0u) {
    return FH_V81_TILED_EBADPARM;
  }
  n_tiles = (win.n + 31u) >> 5;
  k_tiles = (win.k + 31u) >> 5;
  w_in_bytes = (uint64_t)win.n * win.k * 2ull;
  w_vtcm_bytes = (uint64_t)n_tiles * k_tiles * 2048ull;
  if (pra[1].buf == NULL ||
      (uint64_t)pra[1].len <
          (((win.flags & FH_V81_TILED_W_F_IS_PACKED) != 0u) ? w_vtcm_bytes
                                                            : w_in_bytes)) {
    return FH_V81_TILED_EBADPARM;
  }

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_TILED_MAGIC;
  out.n_tiles = n_tiles;
  out.k_tiles = k_tiles;

  if (in->vtcm_ptr == NULL ||
      w_vtcm_bytes + 6144ull > (uint64_t)in->vtcm_size) {
    out.status = FH_V81_TILED_EBADSTATE;
  } else {
    uint8_t *vb = (uint8_t *)in->vtcm_ptr;
    uint32_t *vbs = (uint32_t *)(vb + w_vtcm_bytes);
    if ((win.flags & FH_V81_TILED_W_F_IS_PACKED) != 0u) {
      out.used_hvx_copy = fh_copy_stream(vb, pra[1].buf, (uint32_t)w_vtcm_bytes,
                                         1u, 1u, NULL, NULL);
    } else {
      fh_pack_f16_w((const uint16_t *)pra[1].buf, win.n, win.k, n_tiles,
                    k_tiles, (uint16_t *)vb);
    }
    /* Pre-populate identity bs256 ONCE in VTCM right after W */
    fh_memset(vbs, 0, 256u);
    fh_f16_fill_identity_bs256(vbs);

    in->w_loaded = 1u;
    in->w_n = win.n;
    in->w_k = win.k;
    in->w_vtcm_bytes = (uint32_t)w_vtcm_bytes;
    out.w_vtcm_bytes = (uint32_t)w_vtcm_bytes;
    out.status = FH_V81_TILED_OK;
  }

  fh_memcpy(pra[2].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_TILED_OK;
}

/* ------------------------------------------------------------------------- */
/* Method 8 (MAP_ARENA) & Method 9 (UNMAP_ARENA)                             */
/* ------------------------------------------------------------------------- */

static int fh_handle_map_arena(fh_v81_tiled_inst_t *in,
                               fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_map_arena_in_t min;
  fh_v81_tiled_map_arena_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(min)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&min, pra[0].buf, (uint32_t)sizeof(min));
  if (min.magic != FH_V81_TILED_MAGIC || min.size == 0u) {
    return FH_V81_TILED_EBADPARM;
  }

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_TILED_MAGIC;

  /* Unmap any prior arena first */
  (void)fh_unmap_arena_internal(in);

#if defined(__hexagon__)
  {
    uint32_t prot = (min.prot != 0u)
                        ? min.prot
                        : (FH_V81_HAP_PROT_READ | FH_V81_HAP_PROT_WRITE);
    void *va = NULL;
    uint32_t method = 0u;
    int map_rc = 0;

    if (HAP_mmap2 != NULL) {
      va = HAP_mmap2(NULL, (size_t)min.size, (int)prot, (int)min.flags,
                     (int)min.fd, (long)min.offset);
      if (va != NULL && va != (void *)(intptr_t)-1) {
        method = 1u;
      } else {
        va = NULL;
      }
    }
    if (va == NULL && HAP_mmap != NULL && min.size < 0x80000000ull) {
      va = HAP_mmap(NULL, (int)min.size, (int)prot, (int)min.flags, (int)min.fd,
                    (long)min.offset);
      if (va != NULL && va != (void *)(intptr_t)-1) {
        method = 2u;
      } else {
        va = NULL;
      }
    }
    if (va == NULL && HAP_mmap_get != NULL) {
      uint64_t paddr = 0u;
      map_rc = HAP_mmap_get((int)min.fd, &va, &paddr);
      if (map_rc == 0 && va != NULL && va != (void *)(intptr_t)-1) {
        method = 3u;
      } else {
        va = NULL;
      }
    }

    if (va != NULL) {
      in->arena_va = va;
      in->arena_size = min.size;
      in->arena_fd = min.fd;
      in->arena_map_method = method;
      out.status = FH_V81_TILED_OK;
      out.arena_dsp_va = (uint64_t)(uintptr_t)va;
      out.arena_size = min.size;
      out.map_method_used = method;
      out.map_rc = 0;
    } else {
      out.status = FH_V81_TILED_EFAILED;
      out.map_rc = (map_rc != 0) ? map_rc : FH_V81_TILED_EFAILED;
    }
  }
#else
  if (g_host_mock_arena_base != NULL &&
      min.size <= (uint64_t)g_host_mock_arena_size) {
    in->arena_va = g_host_mock_arena_base;
    in->arena_size = min.size;
    in->arena_fd = min.fd;
    in->arena_map_method = 4u;
    out.status = FH_V81_TILED_OK;
    out.arena_dsp_va = (uint64_t)(uintptr_t)in->arena_va;
    out.arena_size = min.size;
    out.map_method_used = 4u;
    out.map_rc = 0;
  } else {
    out.status = FH_V81_TILED_EBADSTATE;
    out.map_rc = FH_V81_TILED_EBADSTATE;
  }
#endif
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_TILED_OK;
}

static int fh_handle_unmap_arena(fh_v81_tiled_inst_t *in,
                                 fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_unmap_arena_in_t uin;
  fh_v81_tiled_unmap_arena_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(uin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&uin, pra[0].buf, (uint32_t)sizeof(uin));
  if (uin.magic != FH_V81_TILED_MAGIC) return FH_V81_TILED_EBADPARM;

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_TILED_MAGIC;
  out.unmap_rc = (int32_t)fh_unmap_arena_internal(in);
  out.status = (out.unmap_rc == 0) ? FH_V81_TILED_OK : FH_V81_TILED_EFAILED;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_TILED_OK;
}

/* ------------------------------------------------------------------------- */
/* Shared Projection Core (RUN_PROJ_VA=10 & RUN_PROJ_PRA=6)                  */
/* ------------------------------------------------------------------------- */

static void fh_run_proj_core(fh_v81_tiled_inst_t *in, uint32_t m, uint32_t n,
                             uint32_t k, uint32_t flags, uint32_t cvt_ctrl,
                             const void *a_ptr, void *c_ptr, uint32_t va_mode,
                             fh_v81_tiled_proj_out_t *out) {
  uint32_t m_tiles = (m + 31u) >> 5;
  uint32_t n_tiles = (n + 31u) >> 5;
  uint32_t k_tiles = (k + 31u) >> 5;
  uint64_t ta_bytes = (uint64_t)m_tiles * k_tiles * 2048ull;
  uint64_t tc_bytes = (uint64_t)m_tiles * n_tiles * 2048ull;
  uint64_t a_bytes = ((flags & FH_V81_TILED_PROJ_F_A_IS_CROUTON) != 0u)
                         ? ta_bytes
                         : ((uint64_t)m * k * 2ull);
  uint64_t c_bytes = ((flags & FH_V81_TILED_PROJ_F_C_IS_CROUTON) != 0u)
                         ? tc_bytes
                         : ((uint64_t)m * n * 2ull);
  uint64_t ut_total0, ut_total1;
  uint64_t ut_inv = 0u, ut_a = 0u, ut_hmx = 0u, ut_c = 0u, ut_flush = 0u;
  uint64_t ut_hmx_pure = 0u, cyc_hmx = 0u;
  int32_t lock_rc = 0, unlock_rc = 0, hvx_lock_rc = 0;
  int32_t inv_rc = 0, flush_rc = 0, status = FH_V81_TILED_OK;
  uint32_t used_hmx = 0u, used_vtcm = 0u, used_hvx = 0u, used_l2f = 0u;
  uint32_t m_strips = 0u;
  uint32_t vtcm_fixed = in->w_vtcm_bytes + 2048u;

  ut_total0 = fh_read_utimer();

  if (in->hmx_powered == 0u || in->ctx_id == 0u || in->vtcm_ptr == NULL ||
      in->w_loaded == 0u || in->w_n != n || in->w_k != k ||
      in->vtcm_size <= vtcm_fixed || m_tiles > 1023u || n_tiles > 1023u ||
      k_tiles > 1023u) {
    status = FH_V81_TILED_EBADSTATE;
  } else {
    uint32_t avail_vtcm = in->vtcm_size - vtcm_fixed;
    uint32_t bytes_per_mt_a = k_tiles * 2048u;
    uint32_t bytes_per_mt_c = n_tiles * 2048u;
    uint32_t bytes_per_mt = bytes_per_mt_a + bytes_per_mt_c;
    uint32_t strip_mt = (bytes_per_mt != 0u) ? (avail_vtcm / bytes_per_mt) : 0u;

    if (strip_mt == 0u) {
      status = FH_V81_TILED_EBADSTATE;
    } else {
      uint8_t *vb = (uint8_t *)in->vtcm_ptr;
      uint16_t *vw = (uint16_t *)vb;
      uint32_t *vbs = (uint32_t *)(vb + in->w_vtcm_bytes);
      uint32_t want_hvx = ((flags & FH_V81_TILED_PROJ_F_USE_HVX_COPY) != 0u);
      uint32_t want_l2f = ((flags & FH_V81_TILED_PROJ_F_USE_L2FETCH) != 0u);
      uint32_t mt_pos = 0u;

      if (strip_mt > m_tiles) strip_mt = m_tiles;
      used_vtcm = 1u;

      /* Phase 1: Invalidate A in DSP DCache before reading from DDR */
      {
        uint64_t t0 = fh_read_utimer();
#if defined(__hexagon__)
        if ((flags & FH_V81_TILED_PROJ_F_CACHE_INV_A) != 0u &&
            qurt_mem_cache_clean != NULL) {
          inv_rc = (int32_t)qurt_mem_cache_clean(
              (uint32_t)(uintptr_t)a_ptr, (uint32_t)a_bytes,
              1 /* QURT_MEM_CACHE_INVALIDATE */, 1 /* QURT_MEM_DCACHE */);
        }
#else
        (void)a_bytes;
#endif
        ut_inv = fh_read_utimer() - t0;
      }

      /* Process in 1 strip when M<=1024 on 8 MiB VTCM, or auto-tiled strips */
      while (mt_pos < m_tiles && status == FH_V81_TILED_OK) {
        uint32_t cur_mt = m_tiles - mt_pos;
        uint32_t cur_a_bytes, cur_c_bytes;
        uint16_t *va, *vc;
        uint32_t mnk_pack;
        if (cur_mt > strip_mt) cur_mt = strip_mt;
        cur_a_bytes = cur_mt * bytes_per_mt_a;
        cur_c_bytes = cur_mt * bytes_per_mt_c;
        va = (uint16_t *)(vb + vtcm_fixed);
        vc = (uint16_t *)(vb + vtcm_fixed + cur_a_bytes);
        mnk_pack = (cur_mt << 20) | (n_tiles << 10) | k_tiles;
        m_strips++;

        /* Phase 2: Stream A DDR -> VTCM (128B HVX vmem + l2fetch) */
        {
          uint64_t t0 = fh_read_utimer();
          if ((flags & FH_V81_TILED_PROJ_F_A_IS_CROUTON) != 0u) {
            const uint8_t *src_s =
                (const uint8_t *)a_ptr + (size_t)mt_pos * bytes_per_mt_a;
            int32_t lrc = 0;
            uint32_t l2u = 0u;
            uint32_t hvx_u = fh_copy_stream(va, src_s, cur_a_bytes, want_hvx,
                                            want_l2f, &lrc, &l2u);
            if (hvx_u != 0u) used_hvx = 1u;
            if (l2u != 0u) used_l2f = 1u;
            if (lrc != 0 && hvx_lock_rc == 0) hvx_lock_rc = lrc;
          } else {
            fh_pack_f16_a_strip((const uint16_t *)a_ptr, m, k, mt_pos, cur_mt,
                                k_tiles, va);
          }
          ut_a += fh_read_utimer() - t0;
        }

        /* Phase 3: HMX lock + systolic FP16 GEMM + HMX unlock */
        {
          uint64_t t0 = fh_read_utimer();
          uint64_t uh0, uh1, ch0, ch1;
#if defined(__hexagon__)
          if (compute_resource_hmx_lock != NULL &&
              compute_resource_hmx_unlock != NULL) {
            lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
          } else {
            lock_rc = FH_V81_TILED_EUNSUPPORTED;
          }
#endif
          uh0 = fh_read_utimer();
          ch0 = fh_read_upcycle();
#if defined(__hexagon__) && FH_HMX_ENABLE_LIVE_ISA
          if ((flags & FH_V81_TILED_PROJ_F_USE_HW) != 0u && lock_rc == 0) {
            used_hmx = 1u;
            if (cur_mt == 1u && n_tiles == 1u) {
              hmx_v73_fp16_gemm_32x32(va, vw, vc, vbs, k_tiles, cvt_ctrl);
            } else {
              hmx_v73_fp16_gemm_tiled(va, vw, vc, vbs, mnk_pack, cvt_ctrl);
            }
          } else {
            fh_emulate_hmx_fp16_tiled(va, vw, vc, cur_mt, n_tiles, k_tiles,
                                      cvt_ctrl);
          }
#else
          (void)vbs;
          (void)mnk_pack;
          fh_emulate_hmx_fp16_tiled(va, vw, vc, cur_mt, n_tiles, k_tiles,
                                    cvt_ctrl);
#endif
          uh1 = fh_read_utimer();
          ch1 = fh_read_upcycle();
#if defined(__hexagon__)
          if (lock_rc == 0 && compute_resource_hmx_unlock != NULL) {
            unlock_rc = (int32_t)compute_resource_hmx_unlock(in->ctx_id);
          }
#endif
          ut_hmx_pure += (uh1 >= uh0) ? (uh1 - uh0) : 0u;
          cyc_hmx += (ch1 >= ch0) ? (ch1 - ch0) : 0u;
          ut_hmx += fh_read_utimer() - t0;
        }

        /* Phase 4: Stream C VTCM -> DDR (128B HVX vmem) */
        {
          uint64_t t0 = fh_read_utimer();
          if ((flags & FH_V81_TILED_PROJ_F_C_IS_CROUTON) != 0u) {
            uint8_t *dst_s = (uint8_t *)c_ptr + (size_t)mt_pos * bytes_per_mt_c;
            int32_t lrc = 0;
            uint32_t hvx_u = fh_copy_stream(dst_s, vc, cur_c_bytes, want_hvx,
                                            0u, &lrc, NULL);
            if (hvx_u != 0u) used_hvx = 1u;
            if (lrc != 0 && hvx_lock_rc == 0) hvx_lock_rc = lrc;
          } else {
            fh_unpack_f16_c_strip(vc, m, n, mt_pos, cur_mt, n_tiles,
                                  (uint16_t *)c_ptr);
          }
          ut_c += fh_read_utimer() - t0;
        }

        if (lock_rc != 0 || unlock_rc != 0) status = FH_V81_TILED_EFAILED;
        mt_pos += cur_mt;
      }

      /* Phase 5: Flush + Invalidate C from DSP DCache to DDR */
      {
        uint64_t t0 = fh_read_utimer();
#if defined(__hexagon__)
        if ((flags & FH_V81_TILED_PROJ_F_CACHE_FLUSH_C) != 0u) {
          if ((flags & FH_V81_TILED_PROJ_F_INLINE_DCCLEAN) != 0u) {
            fh_dccleaninva_range(c_ptr, (uint32_t)c_bytes);
            flush_rc = 0;
          } else if (qurt_mem_cache_clean != NULL) {
            flush_rc = (int32_t)qurt_mem_cache_clean(
                (uint32_t)(uintptr_t)c_ptr, (uint32_t)c_bytes,
                2 /* QURT_MEM_CACHE_FLUSH_INVALIDATE */,
                1 /* QURT_MEM_DCACHE */);
          }
        }
#else
        (void)c_bytes;
#endif
        ut_flush = fh_read_utimer() - t0;
      }
    }
  }

  ut_total1 = fh_read_utimer();

  fh_memset(out, 0, (uint32_t)sizeof(*out));
  out->magic = FH_V81_TILED_MAGIC;
  out->status = status;
  out->hmx_lock_rc = lock_rc;
  out->hmx_unlock_rc = unlock_rc;
  out->hvx_lock_rc = hvx_lock_rc;
  out->inv_rc = inv_rc;
  out->flush_rc = flush_rc;
  out->used_hmx = used_hmx;
  out->used_vtcm = used_vtcm;
  out->used_hvx_copy = used_hvx;
  out->used_l2fetch = used_l2f;
  out->used_va_mode = va_mode;
  out->m_strips = m_strips;
  out->utimer_inv = ut_inv;
  out->utimer_a_load = ut_a;
  out->utimer_hmx_gemm = ut_hmx;
  out->utimer_c_store = ut_c;
  out->utimer_flush = ut_flush;
  out->utimer_dsp_total = (ut_total1 >= ut_total0) ? (ut_total1 - ut_total0) : 0u;
  out->utimer_hmx_pure = ut_hmx_pure;
  out->upcycle_hmx = cyc_hmx;
}

/* Method 10: RUN_PROJ_VA (nIn=1, nOut=1 — zero 4 MiB pra marshaling!) */
static int fh_handle_run_proj_va(fh_v81_tiled_inst_t *in,
                                 fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_proj_va_in_t pin;
  fh_v81_tiled_proj_out_t out;
  const void *a_ptr = NULL;
  void *c_ptr = NULL;
  uint32_t va_mode = 0u;
  uint32_t m_tiles, n_tiles, k_tiles;
  uint64_t a_bytes, c_bytes;

  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_V81_TILED_MAGIC || pin.m == 0u || pin.n == 0u ||
      pin.k == 0u) {
    return FH_V81_TILED_EBADPARM;
  }

  m_tiles = (pin.m + 31u) >> 5;
  n_tiles = (pin.n + 31u) >> 5;
  k_tiles = (pin.k + 31u) >> 5;
  a_bytes = ((pin.flags & FH_V81_TILED_PROJ_F_A_IS_CROUTON) != 0u)
                ? ((uint64_t)m_tiles * k_tiles * 2048ull)
                : ((uint64_t)pin.m * pin.k * 2ull);
  c_bytes = ((pin.flags & FH_V81_TILED_PROJ_F_C_IS_CROUTON) != 0u)
                ? ((uint64_t)m_tiles * n_tiles * 2048ull)
                : ((uint64_t)pin.m * pin.n * 2ull);

  if (pin.a_dsp_va != 0u && pin.c_dsp_va != 0u) {
#if defined(__hexagon__)
    if ((pin.a_dsp_va >> 32) != 0u || (pin.c_dsp_va >> 32) != 0u) {
      return FH_V81_TILED_EBADPARM;
    }
#endif
    a_ptr = (const void *)(uintptr_t)pin.a_dsp_va;
    c_ptr = (void *)(uintptr_t)pin.c_dsp_va;
    va_mode = 1u; /* explicit DSP VA */
  } else {
    if (in->arena_va == NULL || pin.a_offset > in->arena_size ||
        a_bytes > in->arena_size - pin.a_offset ||
        pin.c_offset > in->arena_size ||
        c_bytes > in->arena_size - pin.c_offset) {
      fh_memset(&out, 0, (uint32_t)sizeof(out));
      out.magic = FH_V81_TILED_MAGIC;
      out.status =
          (in->arena_va == NULL) ? FH_V81_TILED_EBADSTATE : FH_V81_TILED_EBADPARM;
      fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
      return FH_V81_TILED_OK;
    }
    a_ptr = (const uint8_t *)in->arena_va + (size_t)pin.a_offset;
    c_ptr = (uint8_t *)in->arena_va + (size_t)pin.c_offset;
    va_mode = 2u; /* persistent MAP_ARENA offset */
  }

  fh_run_proj_core(in, pin.m, pin.n, pin.k, pin.flags, pin.cvt_ctrl, a_ptr,
                   c_ptr, va_mode, &out);
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_TILED_OK;
}

/* Method 6: RUN_PROJ_PRA (nIn=2, nOut=2 — fallback pra[1]=A, pra[2]=C) */
static int fh_handle_run_proj_pra(fh_v81_tiled_inst_t *in,
                                  fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_proj_pra_in_t pin;
  fh_v81_tiled_proj_out_t out;
  uint32_t m_tiles, n_tiles, k_tiles;
  uint64_t a_bytes, c_bytes;

  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 3u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_V81_TILED_MAGIC || pin.m == 0u || pin.n == 0u ||
      pin.k == 0u) {
    return FH_V81_TILED_EBADPARM;
  }

  m_tiles = (pin.m + 31u) >> 5;
  n_tiles = (pin.n + 31u) >> 5;
  k_tiles = (pin.k + 31u) >> 5;
  a_bytes = ((pin.flags & FH_V81_TILED_PROJ_F_A_IS_CROUTON) != 0u)
                ? ((uint64_t)m_tiles * k_tiles * 2048ull)
                : ((uint64_t)pin.m * pin.k * 2ull);
  c_bytes = ((pin.flags & FH_V81_TILED_PROJ_F_C_IS_CROUTON) != 0u)
                ? ((uint64_t)m_tiles * n_tiles * 2048ull)
                : ((uint64_t)pin.m * pin.n * 2ull);

  if (pra[1].buf == NULL || pra[2].buf == NULL ||
      (uint64_t)pra[1].len < a_bytes || (uint64_t)pra[2].len < c_bytes) {
    return FH_V81_TILED_EBADPARM;
  }

  fh_run_proj_core(in, pin.m, pin.n, pin.k, pin.flags, pin.cvt_ctrl, pra[1].buf,
                   pra[2].buf, 0u, &out);
  fh_memcpy(pra[3].buf, &out, (uint32_t)sizeof(out));
  return FH_V81_TILED_OK;
}

/* ------------------------------------------------------------------------- */
/* Method 7: SHUTDOWN                                                        */
/* ------------------------------------------------------------------------- */

static int fh_handle_shutdown(fh_v81_tiled_inst_t *in,
                              fh_v81_tiled_remote_arg_t *pra) {
  fh_v81_tiled_shutdown_in_t sin;
  fh_v81_tiled_shutdown_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(sin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) {
    return FH_V81_TILED_EBADPARM;
  }
  fh_memcpy(&sin, pra[0].buf, (uint32_t)sizeof(sin));
  if (sin.magic != FH_V81_TILED_MAGIC) return FH_V81_TILED_EBADPARM;

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_V81_TILED_MAGIC;
  out.status = FH_V81_TILED_OK;
  out.unmap_rc = (int32_t)fh_unmap_arena_internal(in);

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
  return FH_V81_TILED_OK;
}

/* ------------------------------------------------------------------------- */
/* FastRPC Dispatch & Exported Entrypoints                                   */
/* ------------------------------------------------------------------------- */

static int fh_dispatch(fh_v81_tiled_inst_t *in, uint32_t sc,
                       fh_v81_tiled_remote_arg_t *pra) {
  uint32_t method;
  if (sc == 0x00020001u || sc == 0x01000010u) return FH_V81_TILED_OK;
  if (pra == NULL) return FH_V81_TILED_EBADPARM;
  method = FH_V81_TILED_SCALARS_METHOD(sc);
  switch (method) {
    case FH_V81_TILED_METHOD_PING:
      return fh_handle_ping(in, pra);
    case FH_V81_TILED_METHOD_HMX_POWER:
      return fh_handle_hmx_power(in, pra);
    case FH_V81_TILED_METHOD_HMX_CRM:
      return fh_handle_hmx_crm(in, pra);
    case FH_V81_TILED_METHOD_HMX_NOP:
    case FH_V81_TILED_METHOD_HMX_GEMM:
      return fh_handle_hmx_run(in, pra, method);
    case FH_V81_TILED_METHOD_LOAD_W:
      return fh_handle_load_w(in, pra);
    case FH_V81_TILED_METHOD_RUN_PROJ_PRA:
      return fh_handle_run_proj_pra(in, pra);
    case FH_V81_TILED_METHOD_SHUTDOWN:
      return fh_handle_shutdown(in, pra);
    case FH_V81_TILED_METHOD_MAP_ARENA:
      return fh_handle_map_arena(in, pra);
    case FH_V81_TILED_METHOD_UNMAP_ARENA:
      return fh_handle_unmap_arena(in, pra);
    case FH_V81_TILED_METHOD_RUN_PROJ_VA:
      return fh_handle_run_proj_va(in, pra);
    default:
      return FH_V81_TILED_EUNSUPPORTED;
  }
}

__attribute__((visibility("default"))) int fh_v81_tiled_skel_invoke(
    uint32_t sc, fh_v81_tiled_remote_arg_t *pra) {
  return fh_dispatch(&g_inst[0], sc, pra);
}

__attribute__((visibility("default"))) int fh_v81_tiled_skel_handle_invoke(
    uint64_t h, uint32_t sc, fh_v81_tiled_remote_arg_t *pra) {
  uint32_t idx = (h == 2ull) ? 1u : 0u;
#if defined(__hexagon__)
  idx = 0u;
#endif
  return fh_dispatch(&g_inst[idx], sc, pra);
}

__attribute__((visibility("default"))) int skel_invoke(
    uint32_t sc, fh_v81_tiled_remote_arg_t *pra) {
  return fh_dispatch(&g_inst[0], sc, pra);
}
