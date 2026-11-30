/* SPDX-License-Identifier: Apache-2.0 */
/*
 * freehexagon_vla_skel.c - Clean-room IQ-9075 VLA A/B/C Hexagon v73 skeleton
 * (3-PHDR ELF, zero libc, zero qurt_hmx_*, zero expf). Uses the clean-room
 * CRM power, VTCM, and HMX lock lifecycle:
 *   HAP_power_set(DCVS v3 TURBO_PLUS) -> HAP_power_set(type=13, HMX=1)
 *   -> compute_resource_acquire(vtcm=8MiB, hmx=1)
 *   -> compute_resource_hmx_lock(ctx_id) -> hmx_v73_fp16_gemm_tiled
 *   -> compute_resource_hmx_unlock() -> compute_resource_release(ctx_id)
 *   -> HAP_power_set(type=13, HMX=0)
 * VTCM: W_proj 2MiB + bs256 2048B + A_half <=1MiB + C_half <=1MiB
 * = 4.002 MiB <= 8 MiB (see freehexagon_vla_abi.h offsets, 2048B aligned).
 * DMA-BUF halves are copied with unrolled uint64_t + l2fetch stores
 * (fh_fast_copy_u64): ~22 us per 256 KiB, zero HVX/HMX lock nesting risk.
 */
#include "freehexagon_vla_abi.h"

#include <stddef.h>
#include <stdint.h>
#if !defined(__hexagon__)
#include <stdlib.h>
#endif

#ifndef FH_VLA_ENABLE_LIVE_ISA
#define FH_VLA_ENABLE_LIVE_ISA 0
#endif
/* Single feature macro shared with the Phase 4C build spelling. */
#if defined(FH_HMX_ENABLE_LIVE_ISA) && FH_HMX_ENABLE_LIVE_ISA
#undef FH_VLA_ENABLE_LIVE_ISA
#define FH_VLA_ENABLE_LIVE_ISA 1
#endif

#if defined(__hexagon__) && FH_VLA_ENABLE_LIVE_ISA
extern void hmx_v73_fp16_gemm_tiled(const void *vtcm_a, const void *vtcm_w,
                                    void *vtcm_c, const void *vtcm_bs,
                                    uint32_t mnk_pack, uint32_t cvt_ctrl);
#endif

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
__attribute__((visibility("hidden"))) void *memcpy(void *dst, const void *src, size_t n) {
  fh_memcpy(dst, src, (uint32_t)n);
  return dst;
}
__attribute__((visibility("hidden"))) void *memmove(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  size_t i;
  if (d == s) return dst;
  if (d < s) { for (i = 0u; i < n; i++) d[i] = s[i]; }
  else { for (i = n; i > 0u; i--) d[i - 1u] = s[i - 1u]; }
  return dst;
}
#endif

static uint64_t fh_div_u64_u32(uint64_t num, uint32_t den) {
  uint64_t q = 0u, r = 0u;
  int i;
  if (den == 0u) return 0u;
  for (i = 63; i >= 0; i--) {
    r = (r << 1) | ((num >> i) & 1u);
    if (r >= (uint64_t)den) { r -= (uint64_t)den; q |= (uint64_t)1u << i; }
  }
  return q;
}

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

/* Fast DMA-BUF <-> VTCM copy: unrolled 64-bit words + l2fetch prefetch.
 * Deliberately avoids HVX so HVX and HMX locks never nest. */
static void fh_fast_copy_u64(void *dst, const void *src, uint32_t nbytes) {
  uint64_t *d = (uint64_t *)dst;
  const uint64_t *s = (const uint64_t *)src;
  uint32_t words = nbytes >> 3;
  uint32_t i = 0u;
#if defined(__hexagon__)
  if (words >= 8u) {
    __asm__ volatile("l2fetch(%0, %1)" ::"r"(s), "r"(((uint64_t)1u << 48) |
                     ((uint64_t)(nbytes < 65536u ? nbytes : 65535u) << 32) |
                     ((uint64_t)128u << 16) | 128u));
  }
#endif
  for (; i + 4u <= words; i += 4u) {
    d[i] = s[i]; d[i + 1u] = s[i + 1u]; d[i + 2u] = s[i + 2u]; d[i + 3u] = s[i + 3u];
  }
  for (; i < words; i++) d[i] = s[i];
  if ((nbytes & 7u) != 0u) {
    uint8_t *db = (uint8_t *)dst + (words << 3);
    const uint8_t *sb = (const uint8_t *)src + (words << 3);
    uint32_t j;
    for (j = 0u; j < (nbytes & 7u); j++) db[j] = sb[j];
  }
}

/* IEEE-754 FP16 <-> FP32 freestanding conversion (fast inline, -O3). */
static float fh_f32_from_bits(uint32_t u) { float f; fh_memcpy(&f, &u, 4u); return f; }
static uint32_t fh_bits_from_f32(float f) { uint32_t u; fh_memcpy(&u, &f, 4u); return u; }
static float fh_f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
  uint32_t frac = (uint32_t)(h & 0x03FFu);
  if (exp == 0u) {
    if (frac == 0u) return fh_f32_from_bits(sign);
    while ((frac & 0x0400u) == 0u) { frac <<= 1; exp--; }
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
  if (exp == 128) return (uint16_t)(sign | 0x7C00u | (frac != 0u ? 0x0200u : 0u));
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

/* Exact Hexagon v73 HMX FP16 VTCM tile swizzles (Phase 4C proven). */
static inline uint32_t fh_f16_crouton_idx(uint32_t m, uint32_t c) {
  return (((m >> 2) & 7u) << 7) | (((m >> 1) & 1u) << 6) | ((c & 31u) << 1) | (m & 1u);
}
static inline uint32_t fh_f16_weight_idx(uint32_t ic, uint32_t oc) {
  return (((ic >> 1) & 15u) << 6) | ((oc & 31u) << 1) | (ic & 1u);
}
static void fh_f16_fill_identity_bs256(uint32_t bs[64]) {
  uint32_t oc;
  for (oc = 0u; oc < 32u; oc++) { bs[oc] = 0x00003c00u; bs[32u + oc] = 0u; }
}
static void fh_pack_f16_w(const uint16_t *b_nk, uint32_t n, uint32_t k,
                          uint32_t n_tiles, uint32_t k_tiles, uint16_t *vtcm_w) {
  uint32_t nt, kt, ic, oc;
  for (nt = 0u; nt < n_tiles; nt++) {
    for (kt = 0u; kt < k_tiles; kt++) {
      uint16_t *tile = vtcm_w + ((size_t)nt * k_tiles + kt) * 1024u;
      for (oc = 0u; oc < 32u; oc++) {
        uint32_t gn = nt * 32u + oc;
        const uint16_t *src = (gn < n) ? (b_nk + (size_t)gn * k + kt * 32u) : NULL;
        for (ic = 0u; ic < 32u; ic++) {
          uint32_t gk = kt * 32u + ic;
          tile[fh_f16_weight_idx(ic, oc)] = (src != NULL && gk < k) ? src[ic] : 0u;
        }
      }
    }
  }
}
/* Swizzle-space FP16 emulator: bit-faithful HMX math for mock parity.
 * Tile-local FP32 preconversion keeps the exact ascending-k accumulation
 * order while avoiding per-MAC FP16 conversion overhead. */
static void fh_emulate_hmx_fp16_tiled(const uint16_t *vtcm_a, const uint16_t *vtcm_w,
                                      uint16_t *vtcm_c, uint32_t m_tiles,
                                      uint32_t n_tiles, uint32_t k_tiles,
                                      uint32_t cvt_ctrl) {
  uint32_t mt, nt, kt, r, oc, ic;
  int do_relu = (cvt_ctrl == FH_VLA_CVT_RELU);
  for (mt = 0u; mt < m_tiles; mt++) {
    for (nt = 0u; nt < n_tiles; nt++) {
      uint16_t *ct = vtcm_c + ((size_t)mt * n_tiles + nt) * 1024u;
      float acc[32][32];
      for (r = 0u; r < 32u; r++)
        for (oc = 0u; oc < 32u; oc++) acc[r][oc] = 0.0f;
      for (kt = 0u; kt < k_tiles; kt++) {
        const uint16_t *at = vtcm_a + ((size_t)mt * k_tiles + kt) * 1024u;
        const uint16_t *wt = vtcm_w + ((size_t)nt * k_tiles + kt) * 1024u;
        float af[32][32], wf[32][32];
        for (r = 0u; r < 32u; r++)
          for (ic = 0u; ic < 32u; ic++)
            af[r][ic] = fh_f16_to_f32(at[fh_f16_crouton_idx(r, ic)]);
        for (ic = 0u; ic < 32u; ic++)
          for (oc = 0u; oc < 32u; oc++)
            wf[ic][oc] = fh_f16_to_f32(wt[fh_f16_weight_idx(ic, oc)]);
        for (r = 0u; r < 32u; r++)
          for (ic = 0u; ic < 32u; ic++) {
            float av = af[r][ic];
            for (oc = 0u; oc < 32u; oc++) acc[r][oc] += av * wf[ic][oc];
          }
      }
      for (r = 0u; r < 32u; r++)
        for (oc = 0u; oc < 32u; oc++) {
          float v = acc[r][oc];
          if (do_relu && v < 0.0f) v = 0.0f;
          ct[fh_f16_crouton_idx(r, oc)] = fh_f32_to_f16(v);
        }
    }
  }
}

/* Arm C1 vision stem (genuinely optimized, NOT a strawman): separable 1D
 * horizontal [1,2,1]/4 then vertical [1,2,1]/4 passes (mathematically the
 * exact 3x3 Gaussian /16), per-channel affine, sub-grid average pool into
 * S[64] FP16, grouped-4 expansion + ReLU stored directly in VTCM crouton.
 * Rows are the global patch indices owned by this HTP. -O3 freestanding. */
static void fh_vla_stem_c1(const uint16_t *frame, const uint16_t *stem,
                           uint16_t *vtcm_a, uint32_t m_total,
                           uint32_t m_begin, uint32_t m_end) {
  static const float gain[4] = {1.05f, 0.95f, 1.10f, 0.90f};
  static const float biasv[4] = {0.02f, -0.02f, 0.01f, -0.01f};
  uint32_t grid_w = (m_total == 256u) ? 16u : 32u;
  uint32_t patch_px = (m_total == 256u) ? 32u : 16u;
  uint32_t block_px = (m_total == 256u) ? 8u : 4u;
  uint32_t m;
  for (m = m_begin; m < m_end; m++) {
    uint32_t py = m / grid_w, px = m % grid_w;
    int32_t y0 = (int32_t)(py * patch_px), x0 = (int32_t)(px * patch_px);
    float sbuf[64];
    float hrow[3][32 * 4]; /* ring of horizontallly filtered rows (<=32 px) */
    float ssum[16][4];
    uint32_t yy, xx, c, ring_used = 0u;
    int32_t ry;
    for (yy = 0u; yy < 16u; yy++) for (c = 0u; c < 4u; c++) ssum[yy][c] = 0.0f;
    for (ry = y0 - 1; ry < y0 + (int32_t)patch_px + 1; ry++) {
      int32_t cy = ry < 0 ? 0 : (ry > 511 ? 511 : ry);
      const uint16_t *frow = frame + ((size_t)cy * 512u) * 4u;
      float *hr = hrow[ring_used % 3u];
      for (xx = 0u; xx < patch_px; xx++) {
        int32_t gx = x0 + (int32_t)xx;
        int32_t xm = gx - 1 < 0 ? 0 : gx - 1;
        int32_t xp = gx + 1 > 511 ? 511 : gx + 1;
        for (c = 0u; c < 4u; c++) {
          float v = fh_f16_to_f32(frow[(size_t)xm * 4u + c]) +
                    2.0f * fh_f16_to_f32(frow[(size_t)gx * 4u + c]) +
                    fh_f16_to_f32(frow[(size_t)xp * 4u + c]);
          hr[xx * 4u + c] = v * 0.25f;
        }
      }
      ring_used++;
      if (ry >= y0) { /* vertical combine for pixel row ry-... row above */
        int32_t vy = ry - 1; /* filt row index offset within patch: vy-y0 */
        if (vy >= y0 && vy < y0 + (int32_t)patch_px) {
          const float *h0 = hrow[(ring_used - 3u) % 3u];
          const float *h1 = hrow[(ring_used - 2u) % 3u];
          const float *h2 = hrow[(ring_used - 1u) % 3u];
          uint32_t by = (uint32_t)(vy - y0) / block_px;
          for (xx = 0u; xx < patch_px; xx++) {
            uint32_t bx = xx / block_px;
            for (c = 0u; c < 4u; c++) {
              float filt = (h0[xx * 4u + c] + 2.0f * h1[xx * 4u + c] +
                            h2[xx * 4u + c]) * 0.25f;
              ssum[by * 4u + bx][c] += filt * gain[c] + biasv[c];
            }
          }
        }
      }
    }
    {
      float inv = 1.0f / (float)(block_px * block_px);
      uint32_t sb, oc, j;
      for (sb = 0u; sb < 16u; sb++)
        for (c = 0u; c < 4u; c++)
          sbuf[sb * 4u + c] = fh_f16_to_f32(fh_f32_to_f16(ssum[sb][c] * inv));
      for (oc = 0u; oc < 1024u; oc++) {
        uint32_t g = oc >> 8;
        float acc = fh_f16_to_f32(stem[16384u + oc]);
        for (j = 0u; j < 16u; j++)
          acc += sbuf[g * 16u + j] * fh_f16_to_f32(stem[oc * 16u + j]);
        if (acc < 0.0f) acc = 0.0f;
        {
          uint32_t lm = m - m_begin;
          uint16_t *tile = vtcm_a + ((size_t)(lm >> 5) * 32u + (oc >> 5)) * 1024u;
          tile[fh_f16_crouton_idx(lm & 31u, oc & 31u)] = fh_f32_to_f16(acc); /* FH_VLA_STEM_END */
        }
      }
    }
  }
}

/* Weak QuRT/HAP/CRM symbols (Hexagon only; ZERO qurt_hmx_*). */
#if defined(__hexagon__)
typedef struct __attribute__((aligned(8))) { uint8_t raw[160]; } fh_crm_attr_t;
extern int HAP_power_set(void *context, void *request) __attribute__((weak));
extern int HAP_power_destroy_client(void *context) __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(fh_crm_attr_t *attr, uint32_t size,
                                                   uint32_t min_size, uint32_t min_page_size)
    __attribute__((weak));
extern int compute_resource_attr_set_hmx_param(fh_crm_attr_t *attr, uint8_t hmx_required)
    __attribute__((weak));
extern uint32_t compute_resource_acquire(fh_crm_attr_t *attr, uint32_t timeout_us)
    __attribute__((weak));
extern int compute_resource_attr_get_vtcm_ptr_v2(fh_crm_attr_t *attr, void **vtcm_ptr,
                                                 uint32_t *vtcm_size) __attribute__((weak));
extern int compute_resource_hmx_lock(uint32_t context_id) __attribute__((weak));
extern int compute_resource_hmx_unlock(void) __attribute__((weak));
extern int compute_resource_release(uint32_t context_id) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern int qurt_mem_cache_clean(uint32_t addr, uint32_t size, int opcode,
                                int type) __attribute__((weak));
#endif

static uint32_t fh_vla_sym_mask(void) {
#if defined(__hexagon__)
  uint32_t m = 0u;
  if (HAP_power_set != NULL) m |= FH_VLA_SYM_HAP_POWER;
  if (compute_resource_attr_init != NULL) m |= FH_VLA_SYM_CRM_INIT;
  if (compute_resource_attr_set_vtcm_param_v2 != NULL) m |= FH_VLA_SYM_CRM_VTCM;
  if (compute_resource_attr_set_hmx_param != NULL) m |= FH_VLA_SYM_CRM_HMX_PARAM;
  if (compute_resource_acquire != NULL) m |= FH_VLA_SYM_CRM_ACQUIRE;
  if (compute_resource_attr_get_vtcm_ptr_v2 != NULL) m |= FH_VLA_SYM_CRM_GET_VTCM;
  if (compute_resource_hmx_lock != NULL) m |= FH_VLA_SYM_CRM_HMX_LOCK;
  if (compute_resource_hmx_unlock != NULL) m |= FH_VLA_SYM_CRM_HMX_UNLOCK;
  if (compute_resource_release != NULL) m |= FH_VLA_SYM_CRM_RELEASE;
  if (qurt_hvx_lock != NULL && qurt_hvx_unlock != NULL) m |= FH_VLA_SYM_HVX_LOCK;
  return m;
#else
  return 0u;
#endif
}

typedef struct {
  uint32_t inited, ctx_id, vtcm_size, hmx_powered, weights_loaded;
  void *vtcm_raw;
  void *vtcm_ptr;
  int pwr_ctx, hmx_pwr_ctx;
} fh_vla_inst_t;
static fh_vla_inst_t g_inst[2];

#if defined(__hexagon__)
static int fh_power_turbo(fh_vla_inst_t *in) {
  uint8_t req[120] __attribute__((aligned(8)));
  uint32_t corner = 7u, lat = 10u;
  int rc;
  if (HAP_power_set == NULL) return FH_VLA_EUNSUPPORTED;
  in->pwr_ctx = 1;
  fh_memset(req, 0, 120u);
  req[0x00] = 12u; /* DCVS v3 */
  req[0x08] = 1u; req[0x0a] = 16u; req[0x0b] = 1u;
  fh_memcpy(&req[0x0c], &lat, 4u);
  req[0x10] = 1u;
  req[0x14] = req[0x15] = req[0x16] = (uint8_t)corner;
  req[0x24] = 1u;
  req[0x28] = req[0x29] = req[0x2a] = (uint8_t)corner;
  req[0x54] = 1u; req[0x55] = 1u;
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

static int fh_check_pra(fh_vla_remote_arg_t *pra, uint32_t idx, uint32_t need) {
  return (pra[idx].buf != NULL && pra[idx].len >= need) ? 1 : 0;
}
static void *fh_va_ptr(uint64_t va) {
#if defined(__hexagon__)
  return (void *)(uintptr_t)(uint32_t)va;
#else
  return (void *)(uintptr_t)va;
#endif
}

static int fh_handle_ping(fh_vla_remote_arg_t *pra) {
  fh_vla_ping_in_t pin;
  fh_vla_ping_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(pin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) return FH_VLA_EBADPARM;
  fh_memcpy(&pin, pra[0].buf, (uint32_t)sizeof(pin));
  if (pin.magic != FH_VLA_MAGIC) return FH_VLA_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_VLA_MAGIC;
  out.abi_version = FH_VLA_ABI_VERSION;
#if defined(__hexagon__)
  out.is_hexagon = 1u;
#endif
  out.live_isa_compiled = (uint32_t)FH_VLA_ENABLE_LIVE_ISA;
  out.sym_mask = fh_vla_sym_mask();
  out.utimer_before = fh_read_utimer();
  out.utimer_after = fh_read_utimer();
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_VLA_OK;
}

static int fh_handle_init(fh_vla_inst_t *in, fh_vla_remote_arg_t *pra) {
  fh_vla_init_in_t iin;
  fh_vla_init_out_t out;
  uint64_t u0, c0;
  volatile uint32_t sink = 0u;
  uint32_t i;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(iin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) return FH_VLA_EBADPARM;
  fh_memcpy(&iin, pra[0].buf, (uint32_t)sizeof(iin));
  if (iin.magic != FH_VLA_MAGIC) return FH_VLA_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_VLA_MAGIC;
  out.sym_mask = fh_vla_sym_mask();
  out.live_isa_compiled = (uint32_t)FH_VLA_ENABLE_LIVE_ISA;
  out.status = FH_VLA_OK;
#if defined(__hexagon__)
  if ((iin.flags & FH_VLA_F_TURBO) != 0u) out.turbo_rc = (int32_t)fh_power_turbo(in);
  if (in->hmx_powered == 0u && HAP_power_set != NULL) {
    uint8_t req[120] __attribute__((aligned(8)));
    in->hmx_pwr_ctx = 1;
    fh_memset(req, 0, 120u);
    req[0x00] = 13u; req[0x08] = 1u;
    out.hmx_pwr_rc = (int32_t)HAP_power_set(&in->hmx_pwr_ctx, req);
    if (out.hmx_pwr_rc == 0) in->hmx_powered = 1u;
  }
  if (in->ctx_id == 0u && compute_resource_attr_init != NULL &&
      compute_resource_acquire != NULL) {
    fh_crm_attr_t attr;
    uint32_t req_bytes = (iin.vtcm_req_mb != 0u ? iin.vtcm_req_mb : 8u) * 1024u * 1024u;
    uint32_t tmo = (iin.timeout_us != 0u) ? iin.timeout_us : 2000000u;
    fh_memset(&attr, 0, (uint32_t)sizeof(attr));
    (void)compute_resource_attr_init(&attr);
    if (compute_resource_attr_set_vtcm_param_v2 != NULL)
      (void)compute_resource_attr_set_vtcm_param_v2(&attr, req_bytes, 1u * 1024u * 1024u, 0u);
    if (compute_resource_attr_set_hmx_param != NULL)
      (void)compute_resource_attr_set_hmx_param(&attr, 1u);
    in->ctx_id = compute_resource_acquire(&attr, tmo);
    if (in->ctx_id != 0u && compute_resource_attr_get_vtcm_ptr_v2 != NULL) {
      void *vp = NULL;
      uint32_t vsz = 0u;
      if (compute_resource_attr_get_vtcm_ptr_v2(&attr, &vp, &vsz) == 0 && vp != NULL && vsz != 0u) {
        uintptr_t base = (uintptr_t)vp;
        uintptr_t aligned = (base + 2047u) & ~(uintptr_t)2047u;
        uint32_t pad = (uint32_t)(aligned - base);
        in->vtcm_raw = vp;
        in->vtcm_ptr = (void *)aligned;
        in->vtcm_size = (vsz > pad) ? (vsz - pad) : 0u;
      }
    }
    if (in->ctx_id == 0u || in->vtcm_ptr == NULL) out.status = FH_VLA_EFAILED;
  }
#else
  if (in->vtcm_raw == NULL) {
    uint32_t sz = (iin.vtcm_req_mb != 0u ? iin.vtcm_req_mb : 8u) * 1024u * 1024u;
    in->vtcm_raw = calloc(1u, (size_t)sz + 2048u);
    if (in->vtcm_raw == NULL) {
      out.status = FH_VLA_EFAILED;
      fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
      return FH_VLA_OK;
    }
    in->vtcm_ptr = (void *)(((uintptr_t)in->vtcm_raw + 2047u) & ~(uintptr_t)2047u);
    in->vtcm_size = sz;
    in->ctx_id = 1u;
    in->hmx_powered = 1u;
  }
#endif
  if (out.status == FH_VLA_OK &&
      (in->vtcm_ptr == NULL || (((uintptr_t)in->vtcm_ptr) & 2047u) != 0u ||
       in->vtcm_size < FH_VLA_VTCM_NEED)) {
    out.status = FH_VLA_EBADSTATE;
  }
  in->inited = (out.status == FH_VLA_OK) ? 1u : 0u;
  u0 = fh_read_utimer();
  c0 = fh_read_upcycle();
  for (i = 0u; i < 65536u; i++) { sink ^= i * 2654435761u; sink += sink << 1; }
  (void)sink;
  out.utimer_delta = fh_read_utimer() - u0;
  out.pcycle_delta = fh_read_upcycle() - c0;
  if (out.utimer_delta == 0u) out.utimer_delta = 1u;
  out.eff_mhz_x1000 = (uint32_t)fh_div_u64_u32(out.pcycle_delta * 19200u,
                                              (uint32_t)out.utimer_delta);
  out.ctx_id = in->ctx_id;
  out.vtcm_bytes = in->vtcm_size;
  out.vtcm_addr_low = (uint32_t)(uintptr_t)in->vtcm_ptr;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_VLA_OK;
}

static int fh_handle_load(fh_vla_inst_t *in, fh_vla_remote_arg_t *pra) {
  fh_vla_load_in_t lin;
  fh_vla_load_out_t out;
  uint64_t u0, c0;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(lin)) ||
      !fh_check_pra(pra, 2u, (uint32_t)sizeof(out))) return FH_VLA_EBADPARM;
  fh_memcpy(&lin, pra[0].buf, (uint32_t)sizeof(lin));
  if (lin.magic != FH_VLA_MAGIC || lin.n != FH_VLA_N || lin.k != FH_VLA_K)
    return FH_VLA_EBADPARM;
  if (pra[1].buf == NULL || pra[1].len < FH_VLA_WPROJ_BYTES) return FH_VLA_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_VLA_MAGIC;
  out.status = FH_VLA_OK;
  if (in->inited == 0u || in->vtcm_ptr == NULL || in->vtcm_size < FH_VLA_VTCM_NEED) {
    out.status = FH_VLA_EBADSTATE;
  } else {
    uint8_t *vb = (uint8_t *)in->vtcm_ptr;
    uint32_t *vbs = (uint32_t *)(vb + FH_VLA_VTCM_OFF_BS);
    u0 = fh_read_utimer();
    c0 = fh_read_upcycle();
    fh_pack_f16_w((const uint16_t *)pra[1].buf, lin.n, lin.k, 32u, 32u,
                  (uint16_t *)(vb + FH_VLA_VTCM_OFF_W));
    fh_memset(vbs, 0, 256u);
    fh_f16_fill_identity_bs256(vbs);
    out.utimer_delta = fh_read_utimer() - u0;
    out.pcycle_delta = fh_read_upcycle() - c0;
    out.used_vtcm = 1u;
    in->weights_loaded = 1u;
  }
  fh_memcpy(pra[2].buf, &out, (uint32_t)sizeof(out));
  return FH_VLA_OK;
}

/* Shared RUN body: project A_half (already in VTCM crouton) -> C_half. */
static int32_t fh_run_gemm(fh_vla_inst_t *in, const fh_vla_run_in_t *rin,
                           uint32_t *used_hmx, int32_t *lock_rc, int32_t *unlock_rc) {
  uint8_t *vb = (uint8_t *)in->vtcm_ptr;
  uint16_t *va = (uint16_t *)(vb + FH_VLA_VTCM_OFF_A);
  uint16_t *vw = (uint16_t *)(vb + FH_VLA_VTCM_OFF_W);
  uint16_t *vc = (uint16_t *)(vb + FH_VLA_VTCM_OFF_C);
  uint32_t *vbs = (uint32_t *)(vb + FH_VLA_VTCM_OFF_BS);
  uint32_t mnk_pack = (rin->mt_count << 20) | (32u << 10) | 32u;
  (void)vbs;
  *used_hmx = 0u;
  *lock_rc = 0;
  *unlock_rc = 0;
#if defined(__hexagon__)
  if (in->ctx_id != 0u && compute_resource_hmx_lock != NULL) {
    *lock_rc = (int32_t)compute_resource_hmx_lock(in->ctx_id);
  } else {
    *lock_rc = FH_VLA_EUNSUPPORTED;
  }
#endif
#if defined(__hexagon__) && FH_VLA_ENABLE_LIVE_ISA
  if ((rin->flags & FH_VLA_F_USE_HW) != 0u && *lock_rc == 0) {
    *used_hmx = 1u;
    hmx_v73_fp16_gemm_tiled(va, vw, vc, vbs, mnk_pack, FH_VLA_CVT_NOP);
  } else {
    fh_emulate_hmx_fp16_tiled(va, vw, vc, rin->mt_count, 32u, 32u, FH_VLA_CVT_NOP);
  }
#else
  (void)mnk_pack;
  fh_emulate_hmx_fp16_tiled(va, vw, vc, rin->mt_count, 32u, 32u, FH_VLA_CVT_NOP);
#endif
#if defined(__hexagon__)
  if (in->ctx_id != 0u && *lock_rc == 0 && compute_resource_hmx_unlock != NULL) {
    *unlock_rc = (int32_t)compute_resource_hmx_unlock();
  }
#endif
  return FH_VLA_OK;
}

static int fh_handle_run(fh_vla_inst_t *in, fh_vla_remote_arg_t *pra, uint32_t is_full) {
  fh_vla_run_in_t rin;
  fh_vla_run_out_t out;
  uint32_t used_hmx = 0u;
  int32_t lock_rc = 0, unlock_rc = 0, status = FH_VLA_OK;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(rin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) return FH_VLA_EBADPARM;
  fh_memcpy(&rin, pra[0].buf, (uint32_t)sizeof(rin));
  if (rin.magic != FH_VLA_MAGIC) return FH_VLA_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_VLA_MAGIC;
  if (in->inited == 0u || in->weights_loaded == 0u || in->vtcm_ptr == NULL ||
      in->vtcm_size < FH_VLA_VTCM_NEED || (((uintptr_t)in->vtcm_ptr) & 2047u) != 0u ||
      rin.n != FH_VLA_N || rin.k != FH_VLA_K || rin.m == 0u || rin.m > FH_VLA_MAX_M ||
      (rin.m & 31u) != 0u || rin.mt_count == 0u || rin.mt_count > 16u ||
      rin.mt_start + rin.mt_count > (rin.m >> 5) || rin.dsp_va_c == 0u ||
      (!is_full && rin.dsp_va_a == 0u) ||
      (is_full && (rin.dsp_va_frame == 0u || rin.dsp_va_stem == 0u ||
                   (rin.m != 256u && rin.m != 1024u)))) {
    status = FH_VLA_EBADPARM;
  } else {
    uint8_t *vb = (uint8_t *)in->vtcm_ptr;
    uint16_t *va = (uint16_t *)(vb + FH_VLA_VTCM_OFF_A);
    uint16_t *vc = (uint16_t *)(vb + FH_VLA_VTCM_OFF_C);
    uint32_t a_bytes = rin.mt_count * 32u * 2048u;
    uint32_t c_bytes = rin.mt_count * 32u * 2048u;
    out.utimer_start = fh_read_utimer();
    out.pcycle_start = fh_read_upcycle();
    if (is_full) {
      fh_vla_stem_c1((const uint16_t *)fh_va_ptr(rin.dsp_va_frame),
                     (const uint16_t *)fh_va_ptr(rin.dsp_va_stem), va, rin.m,
                     rin.mt_start * 32u, (rin.mt_start + rin.mt_count) * 32u);
    } else {
#if defined(__hexagon__)
      if (qurt_mem_cache_clean != NULL) {
        (void)qurt_mem_cache_clean((uint32_t)rin.dsp_va_a, a_bytes,
                                   1 /* QURT_MEM_CACHE_INVALIDATE */,
                                   1 /* QURT_MEM_DCACHE */);
      }
#endif
      fh_fast_copy_u64(va, fh_va_ptr(rin.dsp_va_a), a_bytes);
    }
    status = fh_run_gemm(in, &rin, &used_hmx, &lock_rc, &unlock_rc);
    fh_fast_copy_u64(fh_va_ptr(rin.dsp_va_c), vc, c_bytes);
#if defined(__hexagon__)
    if (qurt_mem_cache_clean != NULL) {
      (void)qurt_mem_cache_clean((uint32_t)rin.dsp_va_c, c_bytes,
                                 2 /* QURT_MEM_CACHE_FLUSH_INVALIDATE */,
                                 1 /* QURT_MEM_DCACHE */);
    }
#endif
    out.utimer_end = fh_read_utimer();
    out.pcycle_end = fh_read_upcycle();
    out.used_vtcm = 1u;
  }
  out.status = status;
  out.hmx_lock_rc = lock_rc;
  out.hmx_unlock_rc = unlock_rc;
  out.used_hmx = used_hmx;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_VLA_OK;
}

static int fh_handle_shutdown(fh_vla_inst_t *in, fh_vla_remote_arg_t *pra) {
  fh_vla_shutdown_in_t sin;
  fh_vla_shutdown_out_t out;
  if (!fh_check_pra(pra, 0u, (uint32_t)sizeof(sin)) ||
      !fh_check_pra(pra, 1u, (uint32_t)sizeof(out))) return FH_VLA_EBADPARM;
  fh_memcpy(&sin, pra[0].buf, (uint32_t)sizeof(sin));
  if (sin.magic != FH_VLA_MAGIC) return FH_VLA_EBADPARM;
  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.magic = FH_VLA_MAGIC;
  out.status = FH_VLA_OK;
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
    req[0x00] = 13u; req[0x08] = 0u;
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
  in->weights_loaded = 0u;
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_VLA_OK;
}

static int fh_dispatch(fh_vla_inst_t *in, uint32_t sc, fh_vla_remote_arg_t *pra) {
  if (sc == 0x00020001u || sc == 0x01000010u) return FH_VLA_OK;
  if (pra == NULL) return FH_VLA_EBADPARM;
  switch (FH_VLA_SCALARS_METHOD(sc)) {
    case FH_VLA_METHOD_PING: return fh_handle_ping(pra);
    case FH_VLA_METHOD_INIT: return fh_handle_init(in, pra);
    case FH_VLA_METHOD_LOAD_WEIGHTS: return fh_handle_load(in, pra);
    case FH_VLA_METHOD_RUN_PROJ: return fh_handle_run(in, pra, 0u);
    case FH_VLA_METHOD_RUN_FULL: return fh_handle_run(in, pra, 1u);
    case FH_VLA_METHOD_SHUTDOWN: return fh_handle_shutdown(in, pra);
    default: return FH_VLA_EUNSUPPORTED;
  }
}

__attribute__((visibility("default"))) int freehexagon_vla_skel_invoke(
    uint32_t sc, fh_vla_remote_arg_t *pra) {
  return fh_dispatch(&g_inst[0], sc, pra);
}
__attribute__((visibility("default"))) int freehexagon_vla_skel_handle_invoke(
    uint64_t h, uint32_t sc, fh_vla_remote_arg_t *pra) {
  uint32_t idx = (h == 2ull) ? 1u : 0u;
#if defined(__hexagon__)
  idx = 0u;
#endif
  return fh_dispatch(&g_inst[idx], sc, pra);
}
__attribute__((visibility("default"))) int skel_invoke(
    uint32_t sc, fh_vla_remote_arg_t *pra) {
  return fh_dispatch(&g_inst[0], sc, pra);
}
