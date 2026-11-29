/*
 * LUT Layout Passport implementation (freesilicon/freesched#20).
 *
 * Implements versioned descriptor validation/negotiation plus three
 * independent consumers that must agree bit-for-bit on every valid payload:
 *   - reference CPU dequant + integer-dot (scalar, all layouts),
 *   - Volcanic DOT8 reference emulation (inline layouts, low/high nibble),
 *   - SME2 LUTI4 table-lookup with NEON/scalar fallback (low/split nibble).
 *
 * Hexagon HVX is a layout constraint only (see fs_lut_consumer_req_hvx);
 * this file contains no DSP loader and no FastRPC usage. LUTI4 is a
 * table-lookup decode path, never described as a matmul.
 */

#include "fs_lut_passport.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#include <sys/prctl.h>
#ifndef HWCAP2_SME
#define HWCAP2_SME (1u << 21)
#endif
#ifndef HWCAP2_SME2
#define HWCAP2_SME2 (1u << 22)
#endif
#endif

namespace {

bool is_pow2(uint32_t v) {
  return v != 0u && (v & (v - 1u)) == 0u;
}

bool quant_is_4bit(uint32_t fmt) {
  return fmt == FS_LUT_QUANT_Q4_0 || fmt == FS_LUT_QUANT_Q4_K ||
         fmt == FS_LUT_QUANT_LUT4;
}

bool scale_is_fp16(uint32_t layout) {
  return layout == FS_LUT_SCALE_INLINE_FP16 ||
         layout == FS_LUT_SCALE_SEPARATED_FP16;
}

bool scale_is_inline(uint32_t layout) {
  return layout == FS_LUT_SCALE_INLINE_FP16 ||
         layout == FS_LUT_SCALE_INLINE_E8M0;
}

bool align_up_checked(size_t v, uint32_t align, size_t* out) {
  if (out == nullptr) return false;
  if (align <= 1u) {
    *out = v;
    return true;
  }
  const uint64_t a = static_cast<uint64_t>(align);
  const uint64_t vv = static_cast<uint64_t>(v);
  const uint64_t r = (vv + a - 1u) & ~(a - 1u);
  if (r > static_cast<uint64_t>(SIZE_MAX)) return false;
  *out = static_cast<size_t>(r);
  return true;
}

float fp16_bits_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
  const uint32_t mant = static_cast<uint32_t>(h & 0x03ffu);
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t e = 1u;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0u) {
        m <<= 1u;
        e--;
      }
      m &= 0x03ffu;
      bits = sign | ((e + (127u - 15u)) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

/* Returns false (and sets *ok=false) for NaN/Inf FP16 scales and for
 * non-finite E8M0 scales (0xFF maps to 2^128, which overflows float). */
float read_scale(const uint8_t* p, uint32_t layout, bool* ok) {
  *ok = true;
  if (scale_is_fp16(layout)) {
    uint16_t raw = 0u;
    std::memcpy(&raw, p, sizeof(raw));
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
    /* Hosts in scope are little-endian; raw is the IEEE-754 binary16 bits. */
#endif
    const uint32_t exp  = (static_cast<uint32_t>(raw) >> 10) & 0x1fu;
    if (exp == 31u) { /* Inf or NaN: never activate with such a scale */
      *ok = false;
      return 0.0f;
    }
    const float v = fp16_bits_to_f32(raw);
    if (!std::isfinite(v)) {
      *ok = false;
      return 0.0f;
    }
    return v;
  }
  const uint8_t b = p[0];
  if (b == 0u) return 0.0f;
  const float v = std::ldexp(1.0f, static_cast<int>(b) - 127);
  if (!std::isfinite(v)) {
    *ok = false;
    return 0.0f;
  }
  return v;
}

/* Split-plane needs ceil(num_even/2)+ceil(num_odd/2) bytes, which exceeds
 * ceil(count/2) when count % 4 == 2 (e.g. count 2 or 6). Using the tight
 * ceil() size would let the encoder/decoder step one byte past the block
 * (OOB read/write and scale corruption). */
uint64_t packed_bytes_layout_u64(uint64_t count, bool is_4bit,
                                 uint32_t nibble_order) {
  if (!is_4bit) return count;
  if (nibble_order != FS_LUT_NIBBLE_SPLIT_PLANE) {
    return (count + 1u) / 2u;
  }
  const uint64_t num_even = (count + 1u) / 2u;
  const uint64_t num_odd = count / 2u;
  return (num_even + 1u) / 2u + (num_odd + 1u) / 2u;
}

/* ------------------------------------------------------------------ */
/* Common validation helpers (shared descriptor checks only; nibble    */
/* extraction and scale reads are duplicated per consumer below).       */
/* ------------------------------------------------------------------ */

fs_status_t separated_scale_offset(const fs_lut_passport_t* desc, size_t* out);
uint64_t num_blocks_u64(const fs_lut_passport_t* desc);

fs_status_t check_argv(const fs_lut_passport_t* desc, const uint8_t* payload,
                       size_t payload_len, const int8_t* activations,
                       int32_t* out_dot) {
  if (desc == nullptr || payload == nullptr || activations == nullptr ||
      out_dot == nullptr) {
    return FS_ERR_INVALID_ARG;
  }
  if (fs_lut_passport_validate(desc) != FS_OK) return FS_ERR_INVALID_ARG;
  const uintptr_t base = reinterpret_cast<uintptr_t>(payload);
  if (desc->data_align_bytes > 1u &&
      (base % desc->data_align_bytes) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  size_t need = 0u;
  const fs_status_t st = fs_lut_payload_bytes(desc, &need);
  if (st != FS_OK) return st;
  if (payload_len < need) return FS_ERR_INVALID_ARG;
  if (!scale_is_inline(desc->scale_layout) &&
      desc->scale_align_bytes > 1u) {
    size_t scale_off = 0u;
    if (separated_scale_offset(desc, &scale_off) != FS_OK) {
      return FS_ERR_OVERFLOW;
    }
    if ((base + scale_off) % desc->scale_align_bytes != 0u) {
      return FS_ERR_INVALID_ARG;
    }
  }
  return FS_OK;
}

uint64_t num_blocks_u64(const fs_lut_passport_t* desc) {
  const uint64_t n = static_cast<uint64_t>(desc->num_elements);
  const uint64_t b = static_cast<uint64_t>(desc->block_size);
  return (n + b - 1u) / b;
}

fs_status_t separated_scale_offset(const fs_lut_passport_t* desc,
                                   size_t* out) {
  if (desc == nullptr || out == nullptr) return FS_ERR_INVALID_ARG;
  if (fs_lut_passport_validate(desc) != FS_OK) return FS_ERR_INVALID_ARG;
  const bool is4 = quant_is_4bit(desc->quant_format);
  const uint64_t data_bytes = packed_bytes_layout_u64(
      static_cast<uint64_t>(desc->num_elements), is4, desc->nibble_order);
  if (data_bytes > static_cast<uint64_t>(SIZE_MAX)) return FS_ERR_OVERFLOW;
  size_t padded = 0u;
  if (!align_up_checked(static_cast<size_t>(data_bytes),
                        desc->data_align_bytes, &padded)) {
    return FS_ERR_OVERFLOW;
  }
  size_t off = 0u;
  if (!align_up_checked(padded, desc->scale_align_bytes, &off)) {
    return FS_ERR_OVERFLOW;
  }
  *out = off;
  return FS_OK;
}

size_t separated_scale_offset_unchecked(const fs_lut_passport_t* desc) {
  size_t off = 0u;
  if (separated_scale_offset(desc, &off) != FS_OK) return 0u;
  return off;
}

} /* namespace */

fs_status_t fs_lut_passport_default(fs_lut_passport_t* out) {
  if (out == nullptr) return FS_ERR_INVALID_ARG;
  std::memset(out, 0, sizeof(*out));
  out->version             = FS_LUT_PASSPORT_VERSION;
  out->quant_format        = FS_LUT_QUANT_Q4_0;
  out->nibble_order        = FS_LUT_NIBBLE_LOW_FIRST;
  out->scale_layout        = FS_LUT_SCALE_INLINE_FP16;
  out->rounding_mode       = FS_LUT_ROUND_RNE;
  out->block_size          = 32u;
  out->scale_element_bytes = 2u;
  out->data_align_bytes    = 16u;
  out->scale_align_bytes   = 2u;
  out->row_stride_bytes    = 0u;
  out->num_elements        = 32u;
  return FS_OK;
}

fs_status_t fs_lut_passport_validate(const fs_lut_passport_t* desc) {
  if (desc == nullptr) return FS_ERR_INVALID_ARG;
  if (desc->version != FS_LUT_PASSPORT_VERSION) return FS_ERR_INVALID_ARG;
  if (desc->quant_format > FS_LUT_QUANT_INT8) return FS_ERR_INVALID_ARG;
  if (desc->nibble_order > FS_LUT_NIBBLE_SPLIT_PLANE) return FS_ERR_INVALID_ARG;
  if (desc->scale_layout > FS_LUT_SCALE_SEPARATED_E8M0) return FS_ERR_INVALID_ARG;
  if (desc->rounding_mode > FS_LUT_ROUND_TRUNCATE) return FS_ERR_INVALID_ARG;
  if (!is_pow2(desc->block_size) || desc->block_size < 8u ||
      desc->block_size > 256u) {
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t expected_scale_bytes = scale_is_fp16(desc->scale_layout) ? 2u : 1u;
  if (desc->scale_element_bytes != expected_scale_bytes) {
    return FS_ERR_INVALID_ARG;
  }
  if (!is_pow2(desc->data_align_bytes) || desc->data_align_bytes > 128u) {
    return FS_ERR_INVALID_ARG;
  }
  if (!is_pow2(desc->scale_align_bytes) || desc->scale_align_bytes > 128u) {
    return FS_ERR_INVALID_ARG;
  }
  if (desc->row_stride_bytes != 0u &&
      (desc->row_stride_bytes % desc->data_align_bytes) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  if (desc->num_elements == 0u) return FS_ERR_INVALID_ARG;
  for (uint32_t i = 0u; i < 4u; ++i) {
    if (desc->reserved[i] != 0u) return FS_ERR_INVALID_ARG;
  }
  return FS_OK;
}

fs_status_t fs_lut_payload_bytes(const fs_lut_passport_t* desc,
                                 size_t*                out_bytes) {
  if (desc == nullptr || out_bytes == nullptr) return FS_ERR_INVALID_ARG;
  if (fs_lut_passport_validate(desc) != FS_OK) return FS_ERR_INVALID_ARG;
  const bool is4 = quant_is_4bit(desc->quant_format);
  if (scale_is_inline(desc->scale_layout)) {
    uint64_t total = 0u;
    const uint64_t n = static_cast<uint64_t>(desc->num_elements);
    const uint64_t block = static_cast<uint64_t>(desc->block_size);
    const uint64_t full_blocks = n / block;
    const uint64_t rem = n % block;
    const uint64_t per_full =
        static_cast<uint64_t>(desc->scale_element_bytes) +
        packed_bytes_layout_u64(block, is4, desc->nibble_order);
    const uint64_t per_rem = rem == 0u
                                 ? 0u
                                 : static_cast<uint64_t>(
                                       desc->scale_element_bytes) +
                                       packed_bytes_layout_u64(
                                           rem, is4, desc->nibble_order);
    /* O(1): check overflow before multiply. */
    if (full_blocks > 0u &&
        per_full > (static_cast<uint64_t>(SIZE_MAX) - per_rem) /
                       full_blocks) {
      return FS_ERR_OVERFLOW;
    }
    total = full_blocks * per_full + per_rem;
    if (total > static_cast<uint64_t>(SIZE_MAX)) return FS_ERR_OVERFLOW;
    *out_bytes = static_cast<size_t>(total);
    return FS_OK;
  }
  size_t scale_off = 0u;
  const fs_status_t ost = separated_scale_offset(desc, &scale_off);
  if (ost != FS_OK) return ost;
  const uint64_t scale_bytes =
      num_blocks_u64(desc) * static_cast<uint64_t>(desc->scale_element_bytes);
  const uint64_t total = static_cast<uint64_t>(scale_off) + scale_bytes;
  if (total > static_cast<uint64_t>(SIZE_MAX)) return FS_ERR_OVERFLOW;
  *out_bytes = static_cast<size_t>(total);
  return FS_OK;
}

void fs_lut_consumer_req_cpu(fs_lut_consumer_req_t* out) {
  if (out == nullptr) return;
  std::memset(out, 0, sizeof(*out));
  out->consumer_id          = FS_LUT_CONSUMER_CPU_REF;
  out->quant_format         = FS_LUT_QUANT_ANY;
  out->nibble_order         = FS_LUT_NIBBLE_ANY;
  out->scale_layout         = FS_LUT_SCALE_ANY;
  out->rounding_mode        = FS_LUT_ROUND_ANY;
  out->min_data_align_bytes = 1u;
  out->min_scale_align_bytes = 1u;
  out->row_stride_multiple_bytes = 0u;
  out->supported_nibble_mask = (1u << FS_LUT_NIBBLE_LOW_FIRST) |
                               (1u << FS_LUT_NIBBLE_HIGH_FIRST) |
                               (1u << FS_LUT_NIBBLE_SPLIT_PLANE);
  out->supported_scale_mask = (1u << FS_LUT_SCALE_INLINE_FP16) |
                              (1u << FS_LUT_SCALE_INLINE_E8M0) |
                              (1u << FS_LUT_SCALE_SEPARATED_FP16) |
                              (1u << FS_LUT_SCALE_SEPARATED_E8M0);
}

void fs_lut_consumer_req_volcanic(fs_lut_consumer_req_t* out) {
  if (out == nullptr) return;
  std::memset(out, 0, sizeof(*out));
  out->consumer_id          = FS_LUT_CONSUMER_VOLCANIC_DOT8;
  out->quant_format         = FS_LUT_QUANT_ANY;
  out->nibble_order         = FS_LUT_NIBBLE_ANY;
  out->scale_layout         = FS_LUT_SCALE_ANY;
  out->rounding_mode        = FS_LUT_ROUND_ANY;
  out->min_data_align_bytes = 4u; /* DOT8 paths need 4B (16B recommended). */
  out->min_scale_align_bytes = 2u;
  out->row_stride_multiple_bytes = 4u;
  out->supported_nibble_mask = (1u << FS_LUT_NIBBLE_LOW_FIRST) |
                               (1u << FS_LUT_NIBBLE_HIGH_FIRST);
  out->supported_scale_mask = (1u << FS_LUT_SCALE_INLINE_FP16) |
                              (1u << FS_LUT_SCALE_INLINE_E8M0);
}

void fs_lut_consumer_req_sme2(fs_lut_consumer_req_t* out) {
  if (out == nullptr) return;
  std::memset(out, 0, sizeof(*out));
  out->consumer_id          = FS_LUT_CONSUMER_SME2_LUTI4;
  out->quant_format         = FS_LUT_QUANT_ANY;
  out->nibble_order         = FS_LUT_NIBBLE_ANY;
  out->scale_layout         = FS_LUT_SCALE_ANY;
  out->rounding_mode        = FS_LUT_ROUND_ANY;
  out->min_data_align_bytes = fs_lut_sme2_vector_bytes();
  out->min_scale_align_bytes = 1u;
  out->row_stride_multiple_bytes = fs_lut_sme2_vector_bytes();
  out->supported_nibble_mask = (1u << FS_LUT_NIBBLE_LOW_FIRST) |
                               (1u << FS_LUT_NIBBLE_SPLIT_PLANE);
  out->supported_scale_mask = (1u << FS_LUT_SCALE_INLINE_FP16) |
                              (1u << FS_LUT_SCALE_INLINE_E8M0) |
                              (1u << FS_LUT_SCALE_SEPARATED_FP16) |
                              (1u << FS_LUT_SCALE_SEPARATED_E8M0);
}

void fs_lut_consumer_req_hvx(fs_lut_consumer_req_t* out) {
  if (out == nullptr) return;
  std::memset(out, 0, sizeof(*out));
  out->consumer_id          = FS_LUT_CONSUMER_HVX_PACKED;
  out->quant_format         = FS_LUT_QUANT_ANY;
  out->nibble_order         = FS_LUT_NIBBLE_ANY;
  out->scale_layout         = FS_LUT_SCALE_ANY;
  out->rounding_mode        = FS_LUT_ROUND_ANY;
  out->min_data_align_bytes = 128u; /* HVX 128B vector alignment. */
  out->min_scale_align_bytes = 128u;
  out->row_stride_multiple_bytes = 128u;
  out->supported_nibble_mask = (1u << FS_LUT_NIBBLE_LOW_FIRST) |
                               (1u << FS_LUT_NIBBLE_HIGH_FIRST) |
                               (1u << FS_LUT_NIBBLE_SPLIT_PLANE);
  out->supported_scale_mask = (1u << FS_LUT_SCALE_INLINE_FP16) |
                              (1u << FS_LUT_SCALE_INLINE_E8M0) |
                              (1u << FS_LUT_SCALE_SEPARATED_FP16) |
                              (1u << FS_LUT_SCALE_SEPARATED_E8M0);
}

fs_status_t fs_lut_passport_negotiate(const fs_lut_passport_t*  desc,
                                      const fs_lut_consumer_req_t* req,
                                      fs_lut_negotiation_t*     out_neg) {
  if (desc == nullptr || req == nullptr || out_neg == nullptr) {
    return FS_ERR_INVALID_ARG;
  }
  if (fs_lut_passport_validate(desc) != FS_OK) return FS_ERR_INVALID_ARG;
  if (req->consumer_id > FS_LUT_CONSUMER_CPU_DEFAULT) return FS_ERR_INVALID_ARG;
  if (req->quant_format != FS_LUT_QUANT_ANY &&
      req->quant_format > FS_LUT_QUANT_INT8) {
    return FS_ERR_INVALID_ARG;
  }
  if (req->nibble_order != FS_LUT_NIBBLE_ANY &&
      req->nibble_order > FS_LUT_NIBBLE_SPLIT_PLANE) {
    return FS_ERR_INVALID_ARG;
  }
  if (req->scale_layout != FS_LUT_SCALE_ANY &&
      req->scale_layout > FS_LUT_SCALE_SEPARATED_E8M0) {
    return FS_ERR_INVALID_ARG;
  }
  if (req->rounding_mode != FS_LUT_ROUND_ANY &&
      req->rounding_mode > FS_LUT_ROUND_TRUNCATE) {
    return FS_ERR_INVALID_ARG;
  }
  if (req->supported_nibble_mask == 0u || req->supported_scale_mask == 0u) {
    return FS_ERR_INVALID_ARG;
  }

  out_neg->consumer_id = req->consumer_id;
  auto reject = [&](uint32_t reason) {
    out_neg->decision = FS_LUT_DECISION_FALLBACK_CPU;
    out_neg->reason   = reason;
    return FS_OK;
  };

  if (req->quant_format != FS_LUT_QUANT_ANY &&
      req->quant_format != desc->quant_format) {
    return reject(FS_LUT_REASON_QUANT_MISMATCH);
  }
  if (req->nibble_order != FS_LUT_NIBBLE_ANY &&
      req->nibble_order != desc->nibble_order) {
    return reject(FS_LUT_REASON_NIBBLE_MISMATCH);
  }
  if (req->scale_layout != FS_LUT_SCALE_ANY &&
      req->scale_layout != desc->scale_layout) {
    return reject(FS_LUT_REASON_SCALE_MISMATCH);
  }
  if (req->rounding_mode != FS_LUT_ROUND_ANY &&
      req->rounding_mode != desc->rounding_mode) {
    return reject(FS_LUT_REASON_ROUNDING_MISMATCH);
  }
  if ((req->supported_nibble_mask & (1u << desc->nibble_order)) == 0u) {
    return reject(FS_LUT_REASON_UNSUPPORTED);
  }
  if ((req->supported_scale_mask & (1u << desc->scale_layout)) == 0u) {
    return reject(FS_LUT_REASON_UNSUPPORTED);
  }
  if (req->min_data_align_bytes > 1u &&
      (desc->data_align_bytes < req->min_data_align_bytes ||
       (desc->data_align_bytes % req->min_data_align_bytes) != 0u)) {
    return reject(FS_LUT_REASON_ALIGNMENT_MISMATCH);
  }
  if (req->min_scale_align_bytes > 1u &&
      (desc->scale_align_bytes < req->min_scale_align_bytes ||
       (desc->scale_align_bytes % req->min_scale_align_bytes) != 0u)) {
    return reject(FS_LUT_REASON_ALIGNMENT_MISMATCH);
  }
  if (req->row_stride_multiple_bytes > 1u && desc->row_stride_bytes != 0u &&
      (desc->row_stride_bytes % req->row_stride_multiple_bytes) != 0u) {
    return reject(FS_LUT_REASON_ALIGNMENT_MISMATCH);
  }
  out_neg->decision = FS_LUT_DECISION_ACCEPT;
  out_neg->reason   = FS_LUT_REASON_OK;
  return FS_OK;
}

int fs_lut_sme2_available(void) {
#if defined(__linux__) && defined(__aarch64__)
  const unsigned long hw = getauxval(AT_HWCAP2);
  return ((hw & HWCAP2_SME) != 0u && (hw & HWCAP2_SME2) != 0u) ? 1 : 0;
#else
  return 0;
#endif
}

uint32_t fs_lut_sme2_vector_bytes(void) {
#if defined(__linux__) && defined(__aarch64__)
  if (fs_lut_sme2_available()) {
#ifdef PR_SME_GET_VL
    const int vl = prctl(PR_SME_GET_VL, 0, 0, 0, 0);
    if (vl > 0) return static_cast<uint32_t>(vl);
#endif
  }
#endif
  /* Host fallback: NEON is 16 bytes; never assume a fixed handset VL. */
  return 16u;
}

/* ===================================================================== */
/* Consumer 1: reference CPU scalar dequant + integer dot.               */
/* ===================================================================== */
fs_status_t fs_lut_cpu_dot(const fs_lut_passport_t* desc,
                           const uint8_t*           payload,
                           size_t                   payload_len,
                           const int8_t*            activations,
                           int32_t*                 out_dot,
                           float*                   out_dequant) {
  const fs_status_t vst =
      check_argv(desc, payload, payload_len, activations, out_dot);
  if (vst != FS_OK) return vst;
  const bool is4 = quant_is_4bit(desc->quant_format);
  const bool inline_layout = scale_is_inline(desc->scale_layout);
  const size_t scale_off =
      inline_layout ? 0u : separated_scale_offset_unchecked(desc);

  int64_t acc = 0;
  uint32_t elem = 0u;
  size_t inline_off = 0u;
  uint32_t remaining = desc->num_elements;
  while (remaining > 0u) {
    const uint32_t count =
        remaining < desc->block_size ? remaining : desc->block_size;
    bool ok = true;
    const uint8_t* scale_ptr = inline_layout
                                   ? payload + inline_off
                                   : payload + scale_off +
                                         static_cast<size_t>(elem / desc->block_size) *
                                             desc->scale_element_bytes;
    const float scale = read_scale(scale_ptr, desc->scale_layout, &ok);
    if (!ok) return FS_ERR_INVALID_ARG;
    const uint8_t* data_ptr = inline_layout
                                  ? payload + inline_off +
                                        desc->scale_element_bytes
                                  : payload;
    for (uint32_t k = 0u; k < count; ++k) {
      const uint32_t idx = elem + k;
      int32_t w = 0;
      if (!is4) {
        w = static_cast<int32_t>(*reinterpret_cast<const int8_t*>(
            data_ptr + (inline_layout ? k : idx)));
      } else {
        uint8_t nibble = 0u;
        if (inline_layout) {
          if (desc->nibble_order == FS_LUT_NIBBLE_LOW_FIRST) {
            const uint8_t b = data_ptr[k / 2u];
            nibble = (k % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                    : static_cast<uint8_t>(b >> 4u);
          } else if (desc->nibble_order == FS_LUT_NIBBLE_HIGH_FIRST) {
            const uint8_t b = data_ptr[k / 2u];
            nibble = (k % 2u == 0u) ? static_cast<uint8_t>(b >> 4u)
                                    : static_cast<uint8_t>(b & 0x0Fu);
          } else {
            const uint32_t num_even = (count + 1u) / 2u;
            const uint32_t even_bytes = (num_even + 1u) / 2u;
            const uint32_t half = k / 2u;
            const uint32_t base = (k % 2u == 0u) ? 0u : even_bytes;
            const uint8_t b = data_ptr[base + half / 2u];
            nibble = (half % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                       : static_cast<uint8_t>(b >> 4u);
          }
        } else {
          if (desc->nibble_order == FS_LUT_NIBBLE_LOW_FIRST) {
            const uint8_t b = data_ptr[idx / 2u];
            nibble = (idx % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                      : static_cast<uint8_t>(b >> 4u);
          } else if (desc->nibble_order == FS_LUT_NIBBLE_HIGH_FIRST) {
            const uint8_t b = data_ptr[idx / 2u];
            nibble = (idx % 2u == 0u) ? static_cast<uint8_t>(b >> 4u)
                                      : static_cast<uint8_t>(b & 0x0Fu);
          } else {
            const uint32_t num_even = (desc->num_elements + 1u) / 2u;
            const uint32_t even_bytes = (num_even + 1u) / 2u;
            uint32_t half = 0u;
            uint32_t base = 0u;
            if (idx % 2u == 0u) {
              half = idx / 2u;
              base = 0u;
            } else {
              half = idx / 2u;
              base = even_bytes;
            }
            const uint8_t b = data_ptr[base + half / 2u];
            nibble = (half % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                       : static_cast<uint8_t>(b >> 4u);
          }
        }
        w = nibble >= 8u ? static_cast<int32_t>(nibble) - 16
                         : static_cast<int32_t>(nibble);
      }
      acc += static_cast<int64_t>(w) *
             static_cast<int64_t>(activations[idx]);
      if (out_dequant != nullptr) {
        out_dequant[idx] = scale * static_cast<float>(w);
      }
    }
    elem += count;
    remaining -= count;
    if (inline_layout) {
      inline_off += desc->scale_element_bytes +
                    static_cast<size_t>(packed_bytes_layout_u64(
                        count, is4, desc->nibble_order));
    }
  }
  if (acc < static_cast<int64_t>(INT32_MIN) ||
      acc > static_cast<int64_t>(INT32_MAX)) {
    return FS_ERR_OVERFLOW;
  }
  *out_dot = static_cast<int32_t>(acc);
  return FS_OK;
}

/* ===================================================================== */
/* Consumer 2: Volcanic DOT8 emulation. Expands nibbles to int8, then    */
/* accumulates groups of 8 with int32 (DOT8 group semantics); scalar     */
/* tail. Inline layouts only.                                            */
/* ===================================================================== */
fs_status_t fs_lut_volcanic_dot8(const fs_lut_passport_t* desc,
                                 const uint8_t*           payload,
                                 size_t                   payload_len,
                                 const int8_t*            activations,
                                 int32_t*                 out_dot,
                                 float*                   out_dequant) {
  const fs_status_t vst =
      check_argv(desc, payload, payload_len, activations, out_dot);
  if (vst != FS_OK) return vst;
  if (!scale_is_inline(desc->scale_layout)) return FS_ERR_UNSUPPORTED;
  if (desc->nibble_order == FS_LUT_NIBBLE_SPLIT_PLANE) {
    return FS_ERR_UNSUPPORTED;
  }
  if (desc->data_align_bytes < 4u) return FS_ERR_INVALID_ARG;
  if (desc->row_stride_bytes != 0u && (desc->row_stride_bytes % 4u) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const bool is4 = quant_is_4bit(desc->quant_format);

  /* Single walk: expand each block to int8, emit dequant, then emulate
   * DOT8 8-wide groups inside the block (partial group = scalar tail). */
  int64_t acc = 0;
  size_t inline_off = 0u;
  uint32_t done = 0u;
  uint32_t remaining = desc->num_elements;
  while (remaining > 0u) {
    const uint32_t count =
        remaining < desc->block_size ? remaining : desc->block_size;
    bool ok = true;
    const float scale =
        read_scale(payload + inline_off, desc->scale_layout, &ok);
    if (!ok) return FS_ERR_INVALID_ARG;
    const uint8_t* data_ptr = payload + inline_off + desc->scale_element_bytes;
    int8_t expanded[256];
    for (uint32_t k = 0u; k < count; ++k) {
      int32_t w = 0;
      if (!is4) {
        w = static_cast<int32_t>(
            *reinterpret_cast<const int8_t*>(data_ptr + k));
      } else {
        uint8_t nibble = 0u;
        if (desc->nibble_order == FS_LUT_NIBBLE_LOW_FIRST) {
          const uint8_t b = data_ptr[k / 2u];
          nibble = (k % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                  : static_cast<uint8_t>(b >> 4u);
        } else {
          const uint8_t b = data_ptr[k / 2u];
          nibble = (k % 2u == 0u) ? static_cast<uint8_t>(b >> 4u)
                                  : static_cast<uint8_t>(b & 0x0Fu);
        }
        w = nibble >= 8u ? static_cast<int32_t>(nibble) - 16
                         : static_cast<int32_t>(nibble);
      }
      expanded[k] = static_cast<int8_t>(w);
      if (out_dequant != nullptr) {
        out_dequant[done + k] = scale * static_cast<float>(w);
      }
    }
    uint32_t k = 0u;
    while (k + 7u < count) {
      int64_t group = 0;
      for (uint32_t g = 0u; g < 8u; ++g) {
        group += static_cast<int64_t>(expanded[k + g]) *
                 static_cast<int64_t>(activations[done + k + g]);
      }
      acc += group;
      k += 8u;
    }
    for (; k < count; ++k) {
      acc += static_cast<int64_t>(expanded[k]) *
             static_cast<int64_t>(activations[done + k]);
    }
    inline_off += desc->scale_element_bytes +
                  static_cast<size_t>(packed_bytes_layout_u64(
                      count, is4, desc->nibble_order));
    done += count;
    remaining -= count;
  }
  if (acc < static_cast<int64_t>(INT32_MIN) ||
      acc > static_cast<int64_t>(INT32_MAX)) {
    return FS_ERR_OVERFLOW;
  }
  *out_dot = static_cast<int32_t>(acc);
  return FS_OK;
}

/* ===================================================================== */
/* Consumer 3: SME2 LUTI4 table-lookup with NEON/scalar fallback.         */
/* ===================================================================== */
fs_status_t fs_lut_sme2_luti4_dot(const fs_lut_passport_t* desc,
                                  const uint8_t*           payload,
                                  size_t                   payload_len,
                                  const int8_t*            activations,
                                  int32_t*                 out_dot,
                                  float*                   out_dequant) {
  const fs_status_t vst =
      check_argv(desc, payload, payload_len, activations, out_dot);
  if (vst != FS_OK) return vst;
  if (desc->nibble_order == FS_LUT_NIBBLE_HIGH_FIRST) return FS_ERR_UNSUPPORTED;
  if (desc->data_align_bytes < fs_lut_sme2_vector_bytes()) {
    return FS_ERR_INVALID_ARG;
  }
  if (desc->row_stride_bytes != 0u &&
      (desc->row_stride_bytes % fs_lut_sme2_vector_bytes()) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const bool is4 = quant_is_4bit(desc->quant_format);
  const bool inline_layout = scale_is_inline(desc->scale_layout);
  const size_t scale_off =
      inline_layout ? 0u : separated_scale_offset_unchecked(desc);

  /* 16-entry LUTI4 table: nibble index -> signed int4 value. */
  static const int8_t kLut[16] = {0, 1, 2, 3, 4, 5, 6, 7,
                                  -8, -7, -6, -5, -4, -3, -2, -1};

  int64_t acc = 0;
  uint32_t elem = 0u;
  size_t inline_off = 0u;
  uint32_t remaining = desc->num_elements;
  while (remaining > 0u) {
    const uint32_t count =
        remaining < desc->block_size ? remaining : desc->block_size;
    bool ok = true;
    const uint8_t* scale_ptr = inline_layout
                                   ? payload + inline_off
                                   : payload + scale_off +
                                         static_cast<size_t>(elem / desc->block_size) *
                                             desc->scale_element_bytes;
    const float scale = read_scale(scale_ptr, desc->scale_layout, &ok);
    if (!ok) return FS_ERR_INVALID_ARG;
    const uint8_t* data_ptr = inline_layout
                                  ? payload + inline_off +
                                        desc->scale_element_bytes
                                  : payload;

    uint8_t indices[256];
    int8_t weights[256];
    for (uint32_t k = 0u; k < count; ++k) {
      const uint32_t idx = elem + k;
      if (!is4) {
        indices[k] = 0u;
        weights[k] = *reinterpret_cast<const int8_t*>(
            data_ptr + (inline_layout ? k : idx));
      } else {
        uint8_t nibble = 0u;
        if (inline_layout) {
          if (desc->nibble_order == FS_LUT_NIBBLE_LOW_FIRST) {
            const uint8_t b = data_ptr[k / 2u];
            nibble = (k % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                    : static_cast<uint8_t>(b >> 4u);
          } else {
            const uint32_t num_even = (count + 1u) / 2u;
            const uint32_t even_bytes = (num_even + 1u) / 2u;
            const uint32_t half = k / 2u;
            const uint32_t base = (k % 2u == 0u) ? 0u : even_bytes;
            const uint8_t b = data_ptr[base + half / 2u];
            nibble = (half % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                       : static_cast<uint8_t>(b >> 4u);
          }
        } else {
          if (desc->nibble_order == FS_LUT_NIBBLE_LOW_FIRST) {
            const uint8_t b = data_ptr[idx / 2u];
            nibble = (idx % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                      : static_cast<uint8_t>(b >> 4u);
          } else {
            const uint32_t num_even = (desc->num_elements + 1u) / 2u;
            const uint32_t even_bytes = (num_even + 1u) / 2u;
            const uint32_t half = idx / 2u;
            const uint32_t base =
                (idx % 2u == 0u) ? 0u : even_bytes;
            const uint8_t b = data_ptr[base + half / 2u];
            nibble = (half % 2u == 0u) ? static_cast<uint8_t>(b & 0x0Fu)
                                       : static_cast<uint8_t>(b >> 4u);
          }
        }
        indices[k] = nibble;
        weights[k] = 0; /* filled by the LUT lookup below */
      }
    }

    if (is4) {
#if defined(__aarch64__)
      /* NEON table lookup (LUTI4 equivalent): vtblq over the 16-entry
       * table. Falls through to scalar for the tail. */
      static const uint8_t kLutBytes[16] = {
          0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u,
          248u, 249u, 250u, 251u, 252u, 253u, 254u, 255u};
      const uint8x16_t lut = vld1q_u8(kLutBytes);
      uint32_t k = 0u;
      for (; k + 15u < count; k += 16u) {
        const uint8x16_t idx = vld1q_u8(indices + k);
        const uint8x16_t vals = vqtbl1q_u8(lut, idx);
        (void)vals;
        uint8_t tmp[16];
        vst1q_u8(tmp, vals);
        for (uint32_t t = 0u; t < 16u; ++t) {
          weights[k + t] = static_cast<int8_t>(tmp[t]);
        }
      }
      for (; k < count; ++k) weights[k] = kLut[indices[k]];
#else
      for (uint32_t k = 0u; k < count; ++k) weights[k] = kLut[indices[k]];
#endif
    }

    for (uint32_t k = 0u; k < count; ++k) {
      const uint32_t idx = elem + k;
      const int32_t w = static_cast<int32_t>(weights[k]);
      acc += static_cast<int64_t>(w) *
             static_cast<int64_t>(activations[idx]);
      if (out_dequant != nullptr) {
        out_dequant[idx] = scale * static_cast<float>(w);
      }
    }
    elem += count;
    remaining -= count;
    if (inline_layout) {
      inline_off += desc->scale_element_bytes +
                    static_cast<size_t>(packed_bytes_layout_u64(
                        count, is4, desc->nibble_order));
    }
  }
  if (acc < static_cast<int64_t>(INT32_MIN) ||
      acc > static_cast<int64_t>(INT32_MAX)) {
    return FS_ERR_OVERFLOW;
  }
  *out_dot = static_cast<int32_t>(acc);
  return FS_OK;
}

fs_status_t fs_lut_quantize_float(float    value,
                                  float    scale,
                                  uint32_t quant_format,
                                  uint32_t rounding_mode,
                                  int32_t* out_q) {
  if (out_q == nullptr) return FS_ERR_INVALID_ARG;
  if (quant_format > FS_LUT_QUANT_INT8) return FS_ERR_INVALID_ARG;
  if (rounding_mode > FS_LUT_ROUND_TRUNCATE) return FS_ERR_INVALID_ARG;
  if (scale == 0.0f || !std::isfinite(value) || !std::isfinite(scale)) {
    return FS_ERR_INVALID_ARG;
  }
  const float ratio = value / scale;
  if (!std::isfinite(ratio)) return FS_ERR_INVALID_ARG;
  float rounded = 0.0f;
  if (rounding_mode == FS_LUT_ROUND_RNE) {
    rounded = std::nearbyint(ratio);
  } else if (rounding_mode == FS_LUT_ROUND_HALF_AWAY) {
    rounded = std::copysign(std::floor(std::fabs(ratio) + 0.5f), ratio);
  } else {
    rounded = std::trunc(ratio);
  }
  int32_t lo = -128, hi = 127;
  if (quant_is_4bit(quant_format)) {
    lo = -8;
    hi = 7;
  }
  if (rounded < static_cast<float>(lo)) rounded = static_cast<float>(lo);
  if (rounded > static_cast<float>(hi)) rounded = static_cast<float>(hi);
  *out_q = static_cast<int32_t>(rounded);
  return FS_OK;
}

fs_status_t fs_lut_dot_with_fallback(const fs_lut_passport_t*   desc,
                                     const fs_lut_consumer_req_t* req,
                                     const uint8_t*             payload,
                                     size_t                     payload_len,
                                     const int8_t*              activations,
                                     int32_t*                   out_dot,
                                     float*                     out_dequant,
                                     uint32_t*                  out_used_consumer) {
  fs_lut_negotiation_t neg;
  if (fs_lut_passport_negotiate(desc, req, &neg) != FS_OK) {
    return FS_ERR_INVALID_ARG;
  }
  if (neg.decision != FS_LUT_DECISION_ACCEPT) {
    const fs_status_t st =
        fs_lut_cpu_dot(desc, payload, payload_len, activations, out_dot,
                       out_dequant);
    if (out_used_consumer != nullptr) {
      *out_used_consumer = FS_LUT_CONSUMER_CPU_DEFAULT;
    }
    return st;
  }
  fs_status_t st = FS_ERR_UNSUPPORTED;
  uint32_t used = FS_LUT_CONSUMER_CPU_DEFAULT;
  if (req->consumer_id == FS_LUT_CONSUMER_VOLCANIC_DOT8) {
    st = fs_lut_volcanic_dot8(desc, payload, payload_len, activations,
                              out_dot, out_dequant);
    used = FS_LUT_CONSUMER_VOLCANIC_DOT8;
  } else if (req->consumer_id == FS_LUT_CONSUMER_SME2_LUTI4) {
    st = fs_lut_sme2_luti4_dot(desc, payload, payload_len, activations,
                               out_dot, out_dequant);
    used = FS_LUT_CONSUMER_SME2_LUTI4;
  } else if (req->consumer_id == FS_LUT_CONSUMER_CPU_REF) {
    st = fs_lut_cpu_dot(desc, payload, payload_len, activations, out_dot,
                        out_dequant);
    used = FS_LUT_CONSUMER_CPU_REF;
  } else {
    /* HVX_PACKED / CPU_DEFAULT accept: host runs the CPU/default decode;
     * HVX execution stays with an authorized delegate (no loader here). */
    st = fs_lut_cpu_dot(desc, payload, payload_len, activations, out_dot,
                        out_dequant);
    used = FS_LUT_CONSUMER_CPU_DEFAULT;
  }
  if (out_used_consumer != nullptr) *out_used_consumer = used;
  return st;
}
