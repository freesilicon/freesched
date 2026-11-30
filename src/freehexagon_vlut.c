/*
 * freehexagon_vlut - 128B HVX 4-bit vlut simulator + scalar oracle +
 *                    passport bridge + golden-vector verifier.
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "freehexagon_vlut.h"

#include <math.h>
#include <string.h>

/* ---------- scalar helpers ---------- */
int fh_f32_is_finite(float v) { return isfinite(v) ? 1 : 0; }

float fh_f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)(h >> 15) & 1u) << 31;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << 13) | (mant ? 0x00400000u : 0u);
  } else if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x400u) == 0u) {
        m <<= 1;
        e--;
      }
      m &= 0x3FFu;
      bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
    }
  } else {
    bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

uint16_t fh_f32_to_f16(float v) {
  uint32_t x;
  memcpy(&x, &v, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int exp = (int)((x >> 23) & 0xFFu) - 112;
  uint32_t mant = x & 0x7FFFFFu;
  if (!fh_f32_is_finite(v)) {
    if (isnan(v)) return (uint16_t)(sign | 0x7E00u);
    return (uint16_t)(sign | 0x7C00u);
  }
  if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant |= 0x800000u;
    uint32_t shift = (uint32_t)(14 - exp);
    uint32_t half = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t mid = 1u << (shift - 1u);
    if (rem > mid || (rem == mid && (half & 1u))) half++;
    return (uint16_t)(sign | half);
  }
  uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
  return (uint16_t)half;
}

float fh_e8m0_to_f32(uint8_t b) {
  if (b == 0u) return 0.0f;
  if (b == 0xFFu) { /* 2^128 overflows binary32 -> +Inf, as ldexp gives */
    uint32_t bits = 0x7F800000u;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
  }
  uint32_t bits = (uint32_t)b << 23;
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

uint64_t fh_rng_next(uint64_t *state) {
  uint64_t x = state ? *state : 0x9E3779B97F4A7C15ull;
  if (x == 0u) x = 0x9E3779B97F4A7C15ull;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  if (state) *state = x;
  return x * 0x2545F4914F6CDD1Dull;
}

float fh_rng_range(uint64_t *state, float lo, float hi) {
  uint32_t u = (uint32_t)(fh_rng_next(state) >> 40); /* 24 bits */
  double t = (double)u / 16777216.0;
  return (float)((double)lo + ((double)hi - (double)lo) * t);
}

/* ---------- passport ---------- */
static int pow2_u32(uint32_t v) { return v && (v & (v - 1u)) == 0u; }
static int is_4bit(uint32_t q) {
  return q == FH_LUT_QUANT_Q4_0 || q == FH_LUT_QUANT_Q4_K || q == FH_LUT_QUANT_LUT4;
}
static int is_fp16_layout(uint32_t l) {
  return l == FH_LUT_SCALE_INLINE_FP16 || l == FH_LUT_SCALE_SEPARATED_FP16;
}
static int is_inline_layout(uint32_t l) {
  return l == FH_LUT_SCALE_INLINE_FP16 || l == FH_LUT_SCALE_INLINE_E8M0;
}

fs_status_t fh_passport_default(fh_passport_t *out) {
  if (!out) return FS_ERR_INVALID_ARG;
  memset(out, 0, sizeof(*out));
  out->version = FH_LUT_PASSPORT_VERSION;
  out->quant_format = FH_LUT_QUANT_Q4_0;
  out->nibble_order = FH_LUT_NIBBLE_LOW_FIRST;
  out->scale_layout = FH_LUT_SCALE_INLINE_FP16;
  out->rounding_mode = FH_LUT_ROUND_RNE;
  out->block_size = 32u;
  out->scale_element_bytes = 2u;
  out->data_align_bytes = 16u;
  out->scale_align_bytes = 16u;
  out->num_elements = 32u;
  return FS_OK;
}

fs_status_t fh_passport_validate(const fh_passport_t *d) {
  if (!d) return FS_ERR_INVALID_ARG;
  if (d->version != FH_LUT_PASSPORT_VERSION) return FS_ERR_INVALID_ARG;
  if (d->quant_format > FH_LUT_QUANT_INT8) return FS_ERR_INVALID_ARG;
  if (d->nibble_order > FH_LUT_NIBBLE_SPLIT_PLANE) return FS_ERR_INVALID_ARG;
  if (d->scale_layout > FH_LUT_SCALE_SEPARATED_E8M0) return FS_ERR_INVALID_ARG;
  if (d->rounding_mode > FH_LUT_ROUND_TRUNCATE) return FS_ERR_INVALID_ARG;
  if (!pow2_u32(d->block_size) || d->block_size < 8u || d->block_size > 256u)
    return FS_ERR_INVALID_ARG;
  if (d->scale_element_bytes != (is_fp16_layout(d->scale_layout) ? 2u : 1u))
    return FS_ERR_INVALID_ARG;
  if (!pow2_u32(d->data_align_bytes) || d->data_align_bytes > 128u) return FS_ERR_INVALID_ARG;
  if (!pow2_u32(d->scale_align_bytes) || d->scale_align_bytes > 128u) return FS_ERR_INVALID_ARG;
  if (d->row_stride_bytes != 0u && (d->row_stride_bytes % d->data_align_bytes) != 0u)
    return FS_ERR_INVALID_ARG;
  if (d->num_elements == 0u) return FS_ERR_INVALID_ARG;
  for (int i = 0; i < 4; i++)
    if (d->reserved[i] != 0u) return FS_ERR_INVALID_ARG;
  return FS_OK;
}

static size_t align_up_size(size_t v, size_t a) { return a <= 1u ? v : ((v + a - 1u) / a) * a; }

static uint64_t passport_nblocks(const fh_passport_t *d) {
  return (uint64_t)(((uint64_t)d->num_elements + d->block_size - 1u) / d->block_size);
}

fs_status_t fh_passport_payload_bytes(const fh_passport_t *d, size_t *out) {
  if (!out) return FS_ERR_INVALID_ARG;
  fs_status_t st = fh_passport_validate(d);
  if (st != FS_OK) return st;
  /* 64-bit block count: num_elements may be UINT32_MAX, where the
   * 32-bit (num+block-1) sum wraps and previously reported 0 bytes. */
  uint64_t nblk = passport_nblocks(d);
  size_t bytes;
  if (is_inline_layout(d->scale_layout)) {
    /* Closed form: block_size is even, so the per-block ceil(cnt/2)
     * sums to ceil(num/2); 8-bit data sums to num. Avoid a 500M
     * iteration loop for maximal num_elements. */
    uint64_t data = is_4bit(d->quant_format)
                        ? (((uint64_t)d->num_elements + 1u) / 2u)
                        : (uint64_t)d->num_elements;
    uint64_t total = nblk * d->scale_element_bytes + data;
    if (total > ~(uint64_t)0u / 2u) return FS_ERR_OVERFLOW;
    bytes = (size_t)total;
    if ((uint64_t)bytes != total) return FS_ERR_OVERFLOW;
  } else {
    uint64_t data = is_4bit(d->quant_format)
                        ? (((uint64_t)d->num_elements + 1u) / 2u)
                        : (uint64_t)d->num_elements;
    uint64_t scales_at = align_up_size((size_t)data, d->data_align_bytes);
    scales_at = align_up_size(scales_at, d->scale_align_bytes);
    uint64_t total = scales_at + nblk * d->scale_element_bytes;
    if ((uint64_t)sizeof(size_t) < 8u && total > (uint64_t)SIZE_MAX) return FS_ERR_OVERFLOW;
    bytes = (size_t)total;
  }
  *out = bytes;
  return FS_OK;
}

fs_status_t fh_passport_quantize_float(float value, float scale, uint32_t qf, uint32_t rm,
                                       int32_t *out_q) {
  if (!out_q) return FS_ERR_INVALID_ARG;
  if (qf > FH_LUT_QUANT_INT8 || rm > FH_LUT_ROUND_TRUNCATE) return FS_ERR_INVALID_ARG;
  if (!fh_f32_is_finite(value) || !fh_f32_is_finite(scale) || scale == 0.0f)
    return FS_ERR_INVALID_ARG;
  double r = (double)value / (double)scale;
  double q;
  if (rm == FH_LUT_ROUND_RNE) q = nearbyint(r);
  else if (rm == FH_LUT_ROUND_HALF_AWAY) q = round(r);
  else q = trunc(r);
  int32_t lo = is_4bit(qf) ? -8 : -128;
  int32_t hi = is_4bit(qf) ? 7 : 127;
  if (q < (double)lo) q = (double)lo;
  if (q > (double)hi) q = (double)hi;
  *out_q = (int32_t)q;
  return FS_OK;
}

/* ---------- nibble packing ---------- */
size_t fh_packed4_bytes(uint32_t n) { return (size_t)(n + 1u) / 2u; }

size_t fh_packed4_plane_bytes(uint32_t n, fh_lut_nibble_order_t order) {
  if (order != FH_LUT_NIBBLE_SPLIT_PLANE) return fh_packed4_bytes(n);
  return fh_packed4_bytes((n + 1u) / 2u) + fh_packed4_bytes(n / 2u);
}

uint8_t fh_packed4_at(const uint8_t *p, uint32_t n, fh_lut_nibble_order_t order, uint32_t i) {
  if (!p || i >= n) return 0u;
  if (order == FH_LUT_NIBBLE_SPLIT_PLANE) {
    uint32_t neven = (n + 1u) / 2u;
    uint32_t plane_bytes = (neven + 1u) / 2u;
    uint32_t k = i / 2u;
    const uint8_t *plane = (i % 2u == 0u) ? p : p + plane_bytes;
    uint8_t b = plane[k / 2u];
    return (uint8_t)((k % 2u == 0u) ? (b & 0xFu) : (b >> 4));
  }
  uint8_t b = p[i / 2u];
  int low = (order == FH_LUT_NIBBLE_LOW_FIRST) ? (i % 2u == 0u) : (i % 2u != 0u);
  return (uint8_t)(low ? (b & 0xFu) : (b >> 4));
}

fs_status_t fh_pack4(const uint8_t *idx, uint32_t n, fh_lut_nibble_order_t order, uint8_t *out,
                     size_t out_cap) {
  if (!idx || !out || order > FH_LUT_NIBBLE_SPLIT_PLANE) return FS_ERR_INVALID_ARG;
  size_t need;
  if (order == FH_LUT_NIBBLE_SPLIT_PLANE) {
    need = fh_packed4_bytes((n + 1u) / 2u) + fh_packed4_bytes(n / 2u);
  } else {
    need = fh_packed4_bytes(n);
  }
  if (out_cap < need) return FS_ERR_INVALID_ARG;
  for (uint32_t i = 0; i < n; i++)
    if (idx[i] > 15u) return FS_ERR_INVALID_ARG;
  memset(out, 0, need);
  for (uint32_t i = 0; i < n; i++) {
    uint8_t v = idx[i];
    if (order == FH_LUT_NIBBLE_SPLIT_PLANE) {
      uint32_t neven = (n + 1u) / 2u;
      uint32_t plane_bytes = (neven + 1u) / 2u;
      uint32_t k = i / 2u;
      uint8_t *plane = (i % 2u == 0u) ? out : out + plane_bytes;
      if (k % 2u == 0u) plane[k / 2u] |= v;
      else plane[k / 2u] |= (uint8_t)(v << 4);
    } else {
      int low = (order == FH_LUT_NIBBLE_LOW_FIRST) ? (i % 2u == 0u) : (i % 2u != 0u);
      out[i / 2u] |= (uint8_t)(low ? v : (v << 4));
    }
  }
  return FS_OK;
}

fs_status_t fh_unpack4(const uint8_t *packed, size_t packed_len, uint32_t n,
                       fh_lut_nibble_order_t order, uint8_t *out_idx) {
  if (!packed || !out_idx || order > FH_LUT_NIBBLE_SPLIT_PLANE) return FS_ERR_INVALID_ARG;
  size_t need = (order == FH_LUT_NIBBLE_SPLIT_PLANE)
                    ? fh_packed4_bytes((n + 1u) / 2u) + fh_packed4_bytes(n / 2u)
                    : fh_packed4_bytes(n);
  if (packed_len < need) return FS_ERR_INVALID_ARG;
  for (uint32_t i = 0; i < n; i++) out_idx[i] = fh_packed4_at(packed, n, order, i);
  return FS_OK;
}

/* ---------- codebook banks & decode ---------- */
static fs_status_t cb_validate_finite(const fh_codebook_t *cb) {
  if (!cb) return FS_ERR_INVALID_ARG;
  if (cb->kind == FH_CB_FP16) {
    for (uint32_t i = 0; i < FH_CB_ENTRIES; i++)
      if (((cb->e.f16[i] >> 10) & 0x1Fu) == 0x1Fu) return FS_ERR_INVALID_ARG;
  } else if (cb->kind == FH_CB_FP32) {
    for (uint32_t i = 0; i < FH_CB_ENTRIES; i++)
      if (!fh_f32_is_finite(cb->e.f32[i])) return FS_ERR_INVALID_ARG;
  } else if (cb->kind != FH_CB_INT8) {
    return FS_ERR_INVALID_ARG;
  }
  return FS_OK;
}

static float cb_at_f32(const fh_codebook_t *cb, uint8_t idx) {
  if (cb->kind == FH_CB_FP16) return fh_f16_to_f32(cb->e.f16[idx & 0xFu]);
  if (cb->kind == FH_CB_FP32) return cb->e.f32[idx & 0xFu];
  return (float)cb->e.i8[idx & 0xFu];
}

fs_status_t fh_vlut_build_bank16(const fh_codebook_t *cb, fh_vlut_bank16_t *out) {
  if (!cb || !out || cb->kind != FH_CB_FP16) return FS_ERR_INVALID_ARG;
  fs_status_t st = cb_validate_finite(cb);
  if (st != FS_OK) return st;
  for (uint32_t j = 0; j < 64u; j++) out->lane[j] = cb->e.f16[j % FH_CB_ENTRIES];
  return FS_OK;
}
fs_status_t fh_vlut_build_bank32(const fh_codebook_t *cb, fh_vlut_bank32_t *out) {
  if (!cb || !out || cb->kind != FH_CB_FP32) return FS_ERR_INVALID_ARG;
  fs_status_t st = cb_validate_finite(cb);
  if (st != FS_OK) return st;
  for (uint32_t j = 0; j < 32u; j++) out->lane[j] = cb->e.f32[j % FH_CB_ENTRIES];
  return FS_OK;
}
fs_status_t fh_vlut_build_banki8(const fh_codebook_t *cb, fh_vlut_banki8_t *out) {
  if (!cb || !out || cb->kind != FH_CB_INT8) return FS_ERR_INVALID_ARG;
  for (uint32_t j = 0; j < 128u; j++) out->lane[j] = cb->e.i8[j % FH_CB_ENTRIES];
  return FS_OK;
}

fs_status_t fh_vlut_nearest_index(const fh_codebook_t *cb, float v, float scale, float zp,
                                  fh_lut_rounding_mode_t rounding, uint8_t *out_idx) {
  if (!out_idx || rounding > FH_LUT_ROUND_TRUNCATE) return FS_ERR_INVALID_ARG;
  fs_status_t st = cb_validate_finite(cb);
  if (st != FS_OK) return st;
  if (!fh_f32_is_finite(v) || !fh_f32_is_finite(scale) || !fh_f32_is_finite(zp) || scale == 0.0f)
    return FS_ERR_INVALID_ARG;
  double target = (double)v;
  uint8_t best = 0;
  double best_err = 0.0;
  for (uint32_t i = 0; i < FH_CB_ENTRIES; i++) {
    double w = (double)scale * ((double)cb_at_f32(cb, (uint8_t)i) - (double)zp);
    double err = fabs(target - w);
    if (i == 0 || err < best_err) {
      best = (uint8_t)i;
      best_err = err;
    } else if (err == best_err) {
      /* Exact midpoint: RNE prefers the even index, HALF_AWAY the
       * larger-magnitude dequant, TRUNCATE the smaller-magnitude. */
      double wb = (double)scale * ((double)cb_at_f32(cb, best) - (double)zp);
      if (rounding == FH_LUT_ROUND_RNE && (best & 1u) && !(i & 1u)) best = (uint8_t)i;
      else if (rounding == FH_LUT_ROUND_HALF_AWAY && fabs(w) > fabs(wb)) best = (uint8_t)i;
      else if (rounding == FH_LUT_ROUND_TRUNCATE && fabs(w) < fabs(wb)) best = (uint8_t)i;
    }
  }
  *out_idx = best;
  return FS_OK;
}

/* ---------- GEMV validation ---------- */
static uint64_t gemv_groups_u64(const fh_vlut_gemv_desc_t *d) {
  uint64_t g = d->group_size ? d->group_size : d->cols;
  return (((uint64_t)d->cols + g - 1u) / g);
}
static size_t gemv_row_bytes(const fh_vlut_gemv_desc_t *d) {
  return d->row_stride_bytes ? d->row_stride_bytes
                             : fh_packed4_plane_bytes(d->cols, d->order);
}

static fs_status_t gemv_validate(const fh_vlut_gemv_desc_t *d, int int_path) {
  if (!d || !d->cb || !d->packed) return FS_ERR_INVALID_ARG;
  if (d->rows == 0u || d->cols == 0u) return FS_ERR_INVALID_ARG;
  if (d->order > FH_LUT_NIBBLE_SPLIT_PLANE) return FS_ERR_INVALID_ARG;
  if (d->group_size != 0u && (!pow2_u32(d->group_size) || d->group_size < 8u ||
                              d->group_size > 256u))
    return FS_ERR_INVALID_ARG;
  size_t rb = gemv_row_bytes(d);
  size_t plane = fh_packed4_plane_bytes(d->cols, d->order);
  if (rb < plane) return FS_ERR_INVALID_ARG;
  /* Checked packed extent: rb*(rows-1)+plane must not wrap size_t. */
  {
    uint64_t need = (uint64_t)rb * (uint64_t)(d->rows - 1u) + (uint64_t)plane;
    if (rb != 0u && (uint64_t)(d->rows - 1u) > (SIZE_MAX - (uint64_t)plane) / (uint64_t)rb)
      return FS_ERR_OVERFLOW;
    if ((uint64_t)d->packed_len < need) return FS_ERR_INVALID_ARG;
  }
  fs_status_t st = cb_validate_finite(d->cb);
  if (st != FS_OK) return st;
  if (int_path) {
    if (d->cb->kind != FH_CB_INT8 || !d->act_i8) return FS_ERR_INVALID_ARG;
    return FS_OK;
  }
  if (d->cb->kind == FH_CB_INT8 || !d->act_f32 || !d->scales) return FS_ERR_INVALID_ARG;
  if (d->affine && !d->zero_points) return FS_ERR_INVALID_ARG;
  /* Checked scale-group count: groups_per_row*rows must fit 64 bits
   * and addressable index range. */
  uint64_t ng = gemv_groups_u64(d) * (uint64_t)d->rows;
  if (ng > (uint64_t)SIZE_MAX / sizeof(float)) return FS_ERR_OVERFLOW;
  for (uint64_t i = 0; i < ng; i++) {
    if (!fh_f32_is_finite(d->scales[i])) return FS_ERR_INVALID_ARG;
    if (d->affine && !fh_f32_is_finite(d->zero_points[i])) return FS_ERR_INVALID_ARG;
  }
  for (uint32_t k = 0; k < d->cols; k++)
    if (!fh_f32_is_finite(d->act_f32[k])) return FS_ERR_INVALID_ARG;
  return FS_OK;
}

static float dequant_at(const fh_vlut_gemv_desc_t *d, uint32_t row, uint32_t k, float cbv) {
  uint32_t gsz = d->group_size ? d->group_size : d->cols;
  uint64_t gi = (uint64_t)row * gemv_groups_u64(d) + (uint64_t)k / gsz;
  float zp = d->affine ? d->zero_points[gi] : 0.0f;
  return (float)((double)d->scales[gi] * ((double)cbv - (double)zp));
}

/* Canonical striped accumulation shared by oracle and simulator; the
 * iterator differs (logical index vs bank lane), order does not. */
typedef float (*fh_elem_fn)(void *ctx, uint32_t k);

static double striped_dot(uint32_t cols, const float *act, fh_elem_fn fn, void *ctx) {
  double partial[FH_VLUT_STRIPES] = {0.0, 0.0, 0.0, 0.0};
  for (uint32_t base = 0; base < cols; base += FH_VLUT_LANE_ELEMS) {
    uint32_t chunk = cols - base;
    if (chunk > FH_VLUT_LANE_ELEMS) chunk = FH_VLUT_LANE_ELEMS;
    for (uint32_t s = 0; s < FH_VLUT_STRIPES; s++)
      for (uint32_t j = s; j < chunk; j += FH_VLUT_STRIPES)
        partial[s] += (double)fn(ctx, base + j) * (double)act[base + j];
  }
  return ((partial[0] + partial[1]) + partial[2]) + partial[3];
}

struct ref_ctx { const fh_vlut_gemv_desc_t *d; const uint8_t *rowp; uint32_t row; };
static float ref_elem(void *c, uint32_t k) {
  const struct ref_ctx *r = (const struct ref_ctx *)c;
  uint8_t idx = fh_packed4_at(r->rowp, r->d->cols, r->d->order, k);
  return dequant_at(r->d, r->row, k, cb_at_f32(r->d->cb, idx));
}

struct hvx_ctx {
  const fh_vlut_gemv_desc_t *d;
  uint32_t row;
  uint8_t idxbuf[FH_VLUT_LANE_ELEMS];
  fh_vlut_bank16_t b16;
  fh_vlut_bank32_t b32;
  const uint8_t *rowp;
};
/* Bank lookup: for group position j, stripe s = j%4 reads bank lanes
 * s, s+4, ...; lane (base_lane + (idx - base_lane%16 +16)%16)... the
 * simulator selects the lane whose striping slot matches idx within
 * the stripe's lane window - equivalent to cb[idx], reached through
 * the replicated bank rather than the codebook array. */
static float hvx_elem(void *c, uint32_t k) {
  struct hvx_ctx *h = (struct hvx_ctx *)c;
  uint32_t j = k % FH_VLUT_LANE_ELEMS;
  uint8_t idx = h->idxbuf[j];
  float cbv;
  if (h->d->cb->kind == FH_CB_FP16) {
    uint32_t lane = (j % 64u);
    lane = lane - (lane % FH_CB_ENTRIES) + idx; /* slot holding idx in this window */
    if (lane >= 64u) lane -= FH_CB_ENTRIES;
    cbv = fh_f16_to_f32(h->b16.lane[lane]);
  } else {
    uint32_t lane = (j % 32u);
    lane = lane - (lane % FH_CB_ENTRIES) + idx;
    if (lane >= 32u) lane -= FH_CB_ENTRIES;
    cbv = h->b32.lane[lane];
  }
  return dequant_at(h->d, h->row, k, cbv);
}

fs_status_t fh_vlut_gemv_ref(const fh_vlut_gemv_desc_t *d, float *out) {
  if (!out) return FS_ERR_INVALID_ARG;
  fs_status_t st = gemv_validate(d, 0);
  if (st != FS_OK) return st;
  size_t rb = gemv_row_bytes(d);
  for (uint32_t r = 0; r < d->rows; r++) {
    struct ref_ctx ctx = {d, d->packed + rb * r, r};
    out[r] = (float)striped_dot(d->cols, d->act_f32, ref_elem, &ctx);
  }
  return FS_OK;
}

fs_status_t fh_vlut_gemv_hvx(const fh_vlut_gemv_desc_t *d, float *out) {
  if (!out) return FS_ERR_INVALID_ARG;
  fs_status_t st = gemv_validate(d, 0);
  if (st != FS_OK) return st;
  struct hvx_ctx h;
  memset(&h, 0, sizeof(h));
  h.d = d;
  if (d->cb->kind == FH_CB_FP16) st = fh_vlut_build_bank16(d->cb, &h.b16);
  else st = fh_vlut_build_bank32(d->cb, &h.b32);
  if (st != FS_OK) return st;
  size_t rb = gemv_row_bytes(d);
  for (uint32_t r = 0; r < d->rows; r++) {
    h.row = r;
    h.rowp = d->packed + rb * r;
    /* Feed the engine one 128B lane-group at a time: striped_dot
     * walks chunks in order, so refresh the index buffer per chunk
     * by running chunk-wise through a wrapper loop here instead. */
    double partial[FH_VLUT_STRIPES] = {0.0, 0.0, 0.0, 0.0};
    for (uint32_t base = 0; base < d->cols; base += FH_VLUT_LANE_ELEMS) {
      uint32_t chunk = d->cols - base;
      if (chunk > FH_VLUT_LANE_ELEMS) chunk = FH_VLUT_LANE_ELEMS;
      for (uint32_t j = 0; j < chunk; j++)
        h.idxbuf[j] = fh_packed4_at(h.rowp, d->cols, d->order, base + j);
      for (uint32_t s = 0; s < FH_VLUT_STRIPES; s++)
        for (uint32_t j = s; j < chunk; j += FH_VLUT_STRIPES)
          partial[s] += (double)hvx_elem(&h, base + j) * (double)d->act_f32[base + j];
    }
    out[r] = (float)(((partial[0] + partial[1]) + partial[2]) + partial[3]);
  }
  return FS_OK;
}

fs_status_t fh_vlut_dequant_row_ref(const fh_vlut_gemv_desc_t *d, uint32_t row, float *out) {
  if (!out) return FS_ERR_INVALID_ARG;
  fs_status_t st = gemv_validate(d, 0);
  if (st != FS_OK) return st;
  if (row >= d->rows) return FS_ERR_INVALID_ARG;
  struct ref_ctx ctx = {d, d->packed + gemv_row_bytes(d) * row, row};
  for (uint32_t k = 0; k < d->cols; k++) out[k] = ref_elem(&ctx, k);
  return FS_OK;
}

fs_status_t fh_vlut_dequant_row_hvx(const fh_vlut_gemv_desc_t *d, uint32_t row, float *out) {
  if (!out) return FS_ERR_INVALID_ARG;
  fs_status_t st = gemv_validate(d, 0);
  if (st != FS_OK) return st;
  if (row >= d->rows) return FS_ERR_INVALID_ARG;
  struct hvx_ctx h;
  memset(&h, 0, sizeof(h));
  h.d = d;
  h.row = row;
  h.rowp = d->packed + gemv_row_bytes(d) * row;
  if (d->cb->kind == FH_CB_FP16) st = fh_vlut_build_bank16(d->cb, &h.b16);
  else st = fh_vlut_build_bank32(d->cb, &h.b32);
  if (st != FS_OK) return st;
  for (uint32_t base = 0; base < d->cols; base += FH_VLUT_LANE_ELEMS) {
    uint32_t chunk = d->cols - base;
    if (chunk > FH_VLUT_LANE_ELEMS) chunk = FH_VLUT_LANE_ELEMS;
    for (uint32_t j = 0; j < chunk; j++)
      h.idxbuf[j] = fh_packed4_at(h.rowp, d->cols, d->order, base + j);
    for (uint32_t j = 0; j < chunk; j++) out[base + j] = hvx_elem(&h, base + j);
  }
  return FS_OK;
}

/* ---------- integer-exact path ---------- */
static fs_status_t ilut_run(const fh_vlut_gemv_desc_t *d, int32_t *out, int *sat, int use_bank) {
  if (!out) return FS_ERR_INVALID_ARG;
  fs_status_t st = gemv_validate(d, 1);
  if (st != FS_OK) return st;
  fh_vlut_banki8_t bank;
  if (use_bank) {
    st = fh_vlut_build_banki8(d->cb, &bank);
    if (st != FS_OK) return st;
  }
  int any_sat = 0;
  size_t rb = gemv_row_bytes(d);
  for (uint32_t r = 0; r < d->rows; r++) {
    const uint8_t *rowp = d->packed + rb * r;
    int64_t partial[FH_VLUT_STRIPES] = {0, 0, 0, 0};
    for (uint32_t base = 0; base < d->cols; base += FH_VLUT_LANE_ELEMS) {
      uint32_t chunk = d->cols - base;
      if (chunk > FH_VLUT_LANE_ELEMS) chunk = FH_VLUT_LANE_ELEMS;
      for (uint32_t s = 0; s < FH_VLUT_STRIPES; s++) {
        for (uint32_t j = s; j < chunk; j += FH_VLUT_STRIPES) {
          uint8_t idx = fh_packed4_at(rowp, d->cols, d->order, base + j);
          int32_t w;
          if (use_bank) {
            uint32_t lane = (base + j) % 128u;
            lane = lane - (lane % FH_CB_ENTRIES) + idx;
            if (lane >= 128u) lane -= FH_CB_ENTRIES;
            w = bank.lane[lane];
          } else {
            w = d->cb->e.i8[idx];
          }
          partial[s] += (int64_t)w * (int64_t)d->act_i8[base + j];
        }
      }
    }
    int64_t total = partial[0] + partial[1] + partial[2] + partial[3];
    if (total > INT32_MAX) {
      total = INT32_MAX;
      any_sat = 1;
    } else if (total < INT32_MIN) {
      total = INT32_MIN;
      any_sat = 1;
    }
    out[r] = (int32_t)total;
  }
  if (sat) *sat = any_sat;
  return FS_OK;
}
fs_status_t fh_ilut_dot_ref(const fh_vlut_gemv_desc_t *d, int32_t *out, int *s) {
  return ilut_run(d, out, s, 0);
}
fs_status_t fh_ilut_dot_hvx(const fh_vlut_gemv_desc_t *d, int32_t *out, int *s) {
  return ilut_run(d, out, s, 1);
}

/* ---------- passport payload bridge (v1 consumer semantics) ---------- */
static float passport_read_scale(const uint8_t *p, uint32_t layout, int *ok) {
  *ok = 1;
  if (is_fp16_layout(layout)) {
    uint16_t raw = (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); /* little-endian */
    if (((raw >> 10) & 0x1Fu) == 0x1Fu) {
      *ok = 0;
      return 0.0f;
    }
    return fh_f16_to_f32(raw);
  }
  return fh_e8m0_to_f32(p[0]);
}

fs_status_t fh_passport_dot(const fh_passport_t *desc, const uint8_t *payload, size_t payload_len,
                            const int8_t *act, int32_t *out_dot, float *out_dequant) {
  if (!desc || !payload || !act || !out_dot) return FS_ERR_INVALID_ARG;
  fs_status_t st = fh_passport_validate(desc);
  if (st != FS_OK) return st;
  if (desc->data_align_bytes > 1u && ((uintptr_t)payload % desc->data_align_bytes) != 0u)
    return FS_ERR_INVALID_ARG;
  size_t need = 0;
  st = fh_passport_payload_bytes(desc, &need);
  if (st != FS_OK) return st;
  if (payload_len < need) return FS_ERR_INVALID_ARG;

  const int is4 = is_4bit(desc->quant_format);
  const int inl = is_inline_layout(desc->scale_layout);
  uint64_t nblk = passport_nblocks(desc);
  size_t data_bytes = is4 ? (desc->num_elements + 1u) / 2u : desc->num_elements;
  size_t scale_off = inl ? 0u : align_up_size(align_up_size(data_bytes, desc->data_align_bytes),
                                              desc->scale_align_bytes);

  /* Pass 1: validate every scale before writing anything. */
  size_t ioff = 0;
  for (uint64_t b = 0; b < nblk; b++) {
    uint32_t cnt = desc->block_size;
    if (b == nblk - 1u) cnt = desc->num_elements - (uint32_t)(b * desc->block_size);
    const uint8_t *sp = inl ? payload + ioff
                            : payload + scale_off + (size_t)(b * desc->scale_element_bytes);
    int ok = 1;
    (void)passport_read_scale(sp, desc->scale_layout, &ok);
    if (!ok) return FS_ERR_INVALID_ARG;
    if (inl) ioff += desc->scale_element_bytes + (is4 ? (cnt + 1u) / 2u : cnt);
  }

  /* Pass 2: decode (per-block inline / per-plane separated nibbles). */
  int64_t acc = 0;
  ioff = 0;
  for (uint64_t b = 0; b < nblk; b++) {
    uint32_t cnt = desc->block_size;
    if (b == nblk - 1u) cnt = desc->num_elements - (uint32_t)(b * desc->block_size);
    int ok = 1;
    const uint8_t *sp = inl ? payload + ioff
                            : payload + scale_off + (size_t)(b * desc->scale_element_bytes);
    float scale = passport_read_scale(sp, desc->scale_layout, &ok);
    const uint8_t *dp = inl ? payload + ioff + desc->scale_element_bytes : payload;
    for (uint32_t k = 0; k < cnt; k++) {
      uint32_t idx = (uint32_t)(b * desc->block_size) + k;
      int32_t w;
      if (!is4) {
        w = (int8_t)dp[inl ? k : idx];
      } else {
        uint8_t nib;
        uint32_t within = inl ? cnt : desc->num_elements;
        uint32_t pos = inl ? k : idx;
        nib = fh_packed4_at(dp, within, (fh_lut_nibble_order_t)desc->nibble_order, pos);
        w = nib >= 8u ? (int32_t)nib - 16 : (int32_t)nib;
      }
      acc += (int64_t)w * (int64_t)act[idx];
      if (out_dequant) out_dequant[idx] = scale * (float)w;
    }
    if (inl) ioff += desc->scale_element_bytes + (is4 ? (cnt + 1u) / 2u : cnt);
  }
  if (acc > INT32_MAX) acc = INT32_MAX;
  if (acc < INT32_MIN) acc = INT32_MIN;
  *out_dot = (int32_t)acc;
  return FS_OK;
}

/* ---------- golden vectors ---------- */
#define G_DESC(qf, no, sl, blk, seb, da, sa, n) \
  {1u, (qf), (no), (sl), 0u, (blk), (seb), (da), (sa), 0u, (n), {0u, 0u, 0u, 0u}}
static const uint8_t g_p1[] = {0x00, 0x3C, 0x10, 0x32, 0x54, 0x76};
static const uint8_t g_p2[] = {0x00, 0x40, 0x01, 0x23, 0x45, 0x67};
static const uint8_t g_p3[] = {0x00, 0x38, 0x98, 0xBA, 0xDC, 0xFE};
static const uint8_t g_p4[] = {128u, 0x77, 0x77, 0x77, 0x77};
static const uint8_t g_p5[] = {0x00, 0x3C, 0x80, 0x7F, 0xFF, 0x00, 0x01, 0x02, 0xFE, 0x03};
static const uint8_t g_p6[] = {0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE,
                               0, 0, 0, 0, 0, 0, 0, 0, 0x00, 0x3C, 0x00, 0x3C};
static const uint8_t g_p7[] = {0x00, 0x3C, 0x20, 0x64, 0x31, 0x75};
static const uint8_t g_p8[] = {0x00, 0x3C, 0x21, 0x43, 0x0F};
static const uint8_t g_p9[] = {0x00, 0x88, 0x88, 0x88, 0x88};
static const uint8_t g_p10[] = {0x00, 0x3C, 0x77, 0x77, 0x77, 0x77,
                                0x00, 0xBC, 0x88, 0x88, 0x88, 0x88};
static const int8_t g_a1[8] = {1, 1, 1, 1, 1, 1, 1, 1};
static const int8_t g_a2[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
static const int8_t g_a4[8] = {1, 2, 3, 4, 5, 6, 7, 8};
static const int8_t g_a5[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
static const int8_t g_a8[5] = {2, 2, 2, 2, 2};
static const int8_t g_a9[8] = {-16, -16, -16, -16, -16, -16, -16, -16};

static const fh_golden_case_t g_cases[] = {
    {"q4_0_inline_fp16_low_0to7", G_DESC(0, 0, 0, 8, 2, 1, 1, 8), g_p1, sizeof(g_p1), g_a1, 28},
    {"q4_0_inline_fp16_high_negact", G_DESC(0, 1, 0, 8, 2, 1, 1, 8), g_p2, sizeof(g_p2), g_a2,
     -28},
    {"q4_0_int4_negatives", G_DESC(0, 0, 0, 8, 2, 1, 1, 8), g_p3, sizeof(g_p3), g_a1, -36},
    {"lut4_inline_e8m0_all7", G_DESC(3, 0, 1, 8, 1, 1, 1, 8), g_p4, sizeof(g_p4), g_a4, 252},
    {"q8_0_inline_fp16_bounds", G_DESC(2, 0, 0, 8, 2, 1, 1, 8), g_p5, sizeof(g_p5), g_a1, 2},
    {"q4_0_separated_fp16_16", G_DESC(0, 0, 2, 8, 2, 16, 16, 16), g_p6, sizeof(g_p6), g_a5, -8},
    {"q4_0_split_plane_inline", G_DESC(0, 2, 0, 8, 2, 1, 1, 8), g_p7, sizeof(g_p7), g_a1, 28},
    {"q4_0_odd5_tail", G_DESC(0, 0, 0, 8, 2, 1, 1, 5), g_p8, sizeof(g_p8), g_a8, 18},
    {"lut4_e8m0_zero_scale_intdot", G_DESC(3, 0, 1, 8, 1, 1, 1, 8), g_p9, sizeof(g_p9), g_a9,
     1024},
    {"q4_k_multiblock_negscale", G_DESC(1, 0, 0, 8, 2, 1, 1, 16), g_p10, sizeof(g_p10), g_a5, -8},
};

const fh_golden_case_t *fh_golden_cases(uint32_t *out_count) {
  if (out_count) *out_count = (uint32_t)(sizeof(g_cases) / sizeof(g_cases[0]));
  return g_cases;
}

fs_status_t fh_golden_verify(uint32_t *out_passed, uint32_t *out_failed) {
  uint32_t passed = 0, failed = 0, n = 0;
  const fh_golden_case_t *cs = fh_golden_cases(&n);
  /* Payloads with data_align>1 need an aligned copy. Stack-local so
   * concurrent calls do not race (previously a shared static). */
  _Alignas(128) uint8_t aligned_buf[256];
  for (uint32_t i = 0; i < n; i++) {
    const uint8_t *pl = cs[i].payload;
    if (cs[i].desc.data_align_bytes > 1u) {
      memcpy(aligned_buf, pl, cs[i].payload_len);
      pl = aligned_buf;
    }
    float dq[64];
    int32_t dot = 0;
    fs_status_t st = fh_passport_dot(&cs[i].desc, pl, cs[i].payload_len, cs[i].act, &dot, dq);
    if (st == FS_OK && dot == cs[i].expect_dot) passed++;
    else failed++;
  }
  if (out_passed) *out_passed = passed;
  if (out_failed) *out_failed = failed;
  return failed == 0u ? FS_OK : FS_ERR_DEVICE;
}

/* ---------- mock session backend ---------- */
static fs_status_t mock_exec(void *ud, fh_htp_id_t htp, fh_job_t *job) {
  (void)ud;
  (void)htp;
  if (!job) return FS_ERR_INVALID_ARG;
  if (job->kind == FH_JOB_NOP) return FS_OK;
  if (job->kind != FH_JOB_VLUT_GEMV || !job->payload) return FS_ERR_UNSUPPORTED;
  fh_vlut_gemv_job_t *gj = (fh_vlut_gemv_job_t *)job->payload;
  if (!gj->out) return FS_ERR_INVALID_ARG;
  return fh_vlut_gemv_hvx(&gj->desc, gj->out);
}

fs_status_t fh_vlut_mock_backend(fh_backend_ops_t *ops) {
  if (!ops) return FS_ERR_INVALID_ARG;
  memset(ops, 0, sizeof(*ops));
  ops->struct_size = (uint32_t)sizeof(*ops);
  ops->name = "freehexagon-host-mock";
  ops->exec = mock_exec;
  return FS_OK;
}

/* ---------- dual-HTP sharded session dispatch ---------- */
static fs_status_t submit_shard(fh_session_t *s, const fh_vlut_gemv_desc_t *desc,
                                uint32_t begin, uint32_t shard_rows, fh_htp_id_t htp,
                                float *out) {
  fh_vlut_gemv_job_t gj;
  memset(&gj, 0, sizeof(gj));
  gj.desc = *desc;
  gj.desc.rows = shard_rows;
  if (begin != 0u) {
    /* Extents were checked by gemv_validate, so these 64-bit offsets
     * address inside the caller's packed/scale buffers. */
    uint64_t byte_off = (uint64_t)gemv_row_bytes(desc) * (uint64_t)begin;
    gj.desc.packed = desc->packed + (size_t)byte_off;
    gj.desc.packed_len = desc->packed_len - (size_t)byte_off;
    uint64_t grp_off = gemv_groups_u64(desc) * (uint64_t)begin;
    if (desc->scales) gj.desc.scales = desc->scales + (size_t)grp_off;
    if (desc->zero_points) gj.desc.zero_points = desc->zero_points + (size_t)grp_off;
  }
  gj.out = out;
  fh_job_t job = {0u, FH_JOB_VLUT_GEMV, htp, &gj, FH_JOB_QUEUED, FS_OK, 0u};
  return fh_session_submit_sync(s, &job);
}

fs_status_t fh_vlut_session_submit_sharded(fh_session_t *s,
                                           const fh_vlut_gemv_desc_t *desc, float *out,
                                           fh_vlut_sharded_result_t *out_res) {
  if (!s || !desc || !out) return FS_ERR_INVALID_ARG;
  /* Fail closed on any malformed descriptor before writing out. */
  fs_status_t st = gemv_validate(desc, 0);
  if (st != FS_OK) return st;
  fh_probe_t pr;
  st = fh_session_probe_info(s, &pr);
  if (st != FS_OK) return st;
  fh_vlut_sharded_result_t res;
  memset(&res, 0, sizeof(res));
  res.primary_htp = FH_HTP_CDSP0;
  uint32_t online = 0u;
  for (uint32_t i = 0; i < FH_HTP_COUNT; i++) {
    if (pr.htps[i].available) {
      res.active_htp_mask |= (1u << i);
      online++;
    }
  }
  if (res.active_htp_mask == 0u) {
    if (out_res) *out_res = res;
    return FS_ERR_DEVICE;
  }
  if (online == FH_HTP_COUNT && desc->rows >= 2u) {
    uint32_t begin[FH_HTP_COUNT], end[FH_HTP_COUNT];
    fh_shard_rows(desc->rows, begin, end);
    for (uint32_t h = 0; h < FH_HTP_COUNT; h++) {
      if (end[h] <= begin[h]) continue;
      st = submit_shard(s, desc, begin[h], end[h] - begin[h], (fh_htp_id_t)h,
                        out + begin[h]);
      if (st != FS_OK) return st;
      res.rows_per_htp[h] = end[h] - begin[h];
    }
    res.used_dual_htp = 1;
    res.primary_htp = FH_HTP_CDSP0;
    (void)fh_session_record_dispatch(s, 1, 0, 0);
  } else {
    res.primary_htp = (res.active_htp_mask & (1u << FH_HTP_CDSP0)) ? FH_HTP_CDSP0
                                                                   : FH_HTP_CDSP1;
    st = submit_shard(s, desc, 0u, desc->rows, res.primary_htp, out);
    if (st != FS_OK) return st;
    res.rows_per_htp[res.primary_htp] = desc->rows;
    /* A single row on a dual-HTP session is not a degradation. */
    if (online == 1u) {
      res.degraded_single_htp = 1;
      (void)fh_session_record_dispatch(s, 0, 1, 0);
    }
  }
  if (out_res) *out_res = res;
  return FS_OK;
}

