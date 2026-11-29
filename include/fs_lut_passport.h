/*
 * fs_lut_passport - LUT Layout Passport: versioned .fspack quantized
 *                   expert payload layout descriptor + consumer negotiation.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 header (zero external dependencies).
 *
 * Implements freesilicon/freesched#20. One .fspack quantized expert payload
 * must be readable by multiple consumers without a private repack step:
 *   - PowerVR Volcanic integer-dot (DOT8) kernels,
 *   - ARMv9 SME2 LUTI4 table-lookup (NOT a matmul) with NEON fallback,
 *   - Hexagon HVX packing constraints (layout constraint only for an
 *     authorized delegate; no DSP module loader, no FastRPC loader).
 *
 * Payload layout (single-tensor, row-major):
 *   - Inline scale layouts (INLINE_FP16 / INLINE_E8M0): per block of
 *     `block_size` elements (last block may be partial): one scale element
 *     followed by the block's packed data. Packed data per block is
 *     ceil(count/2) bytes for 4-bit formats, count bytes for 8-bit formats.
 *   - Separated scale layouts (SEPARATED_FP16 / SEPARATED_E8M0): data plane
 *     first (ceil(num_elements/2) bytes for 4-bit, num_elements for 8-bit),
 *     padded up to data_align_bytes, then the scale plane
 *     (num_blocks * scale_element_bytes bytes, base aligned to
 *     scale_align_bytes).
 *   - 4-bit nibble orders apply per block (inline) or per data plane
 *     (separated):
 *       LOW_FIRST:   byte i holds element 2*i in low nibble, 2*i+1 in high.
 *       HIGH_FIRST:  byte i holds element 2*i in high nibble, 2*i+1 in low.
 *       SPLIT_PLANE: even-indexed elements packed low-first into the first
 *                    half, odd-indexed elements into the second half.
 *   - Raw nibble 0..15 maps to signed int4 via two's complement
 *     (0..7 -> 0..7, 8..15 -> -8..-1). The SME2 LUTI4 consumer decodes
 *     through a 16-entry table; the Vulkan/Volcanic consumer expands to
 *     int8 and then emulates DOT8 groups of 8.
 *   - E8M0 scale bytes: 0x00 -> 0.0f, otherwise 2^(byte-127).
 *   - FP16 scale bytes: little-endian IEEE-754 binary16; NaN/Inf scales are
 *     rejected at decode time (payload never activated with such a scale).
 *   - `row_stride_bytes` is a layout constraint on an outer row tiling
 *     (0 = unconstrained); it is validated as a multiple of data_align_bytes
 *     when set, but single-tensor offset math uses tight packing.
 */
#ifndef FS_LUT_PASSPORT_H_
#define FS_LUT_PASSPORT_H_

#include "freesched.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Version & Constants
 * ========================================================================= */

#define FS_LUT_PASSPORT_VERSION 1u
#define FS_LUT_QUANT_ANY        0xFFFFFFFFu
#define FS_LUT_NIBBLE_ANY       0xFFFFFFFFu
#define FS_LUT_SCALE_ANY        0xFFFFFFFFu
#define FS_LUT_ROUND_ANY        0xFFFFFFFFu

/* =========================================================================
 * Descriptor Enumerations
 * ========================================================================= */

typedef enum fs_lut_quant_format {
  FS_LUT_QUANT_Q4_0 = 0,
  FS_LUT_QUANT_Q4_K = 1,
  FS_LUT_QUANT_Q8_0 = 2,
  FS_LUT_QUANT_LUT4 = 3,
  FS_LUT_QUANT_INT8 = 4
} fs_lut_quant_format_t;

typedef enum fs_lut_nibble_order {
  FS_LUT_NIBBLE_LOW_FIRST   = 0,
  FS_LUT_NIBBLE_HIGH_FIRST  = 1,
  FS_LUT_NIBBLE_SPLIT_PLANE = 2
} fs_lut_nibble_order_t;

typedef enum fs_lut_scale_layout {
  FS_LUT_SCALE_INLINE_FP16    = 0,
  FS_LUT_SCALE_INLINE_E8M0    = 1,
  FS_LUT_SCALE_SEPARATED_FP16 = 2,
  FS_LUT_SCALE_SEPARATED_E8M0 = 3
} fs_lut_scale_layout_t;

typedef enum fs_lut_rounding_mode {
  FS_LUT_ROUND_RNE        = 0, /* round to nearest, ties to even */
  FS_LUT_ROUND_HALF_AWAY  = 1, /* round half away from zero */
  FS_LUT_ROUND_TRUNCATE   = 2  /* truncate toward zero */
} fs_lut_rounding_mode_t;

typedef enum fs_lut_consumer {
  FS_LUT_CONSUMER_CPU_REF     = 0,
  FS_LUT_CONSUMER_VOLCANIC_DOT8 = 1,
  FS_LUT_CONSUMER_SME2_LUTI4  = 2,
  FS_LUT_CONSUMER_HVX_PACKED  = 3, /* layout constraint only; no loader */
  FS_LUT_CONSUMER_CPU_DEFAULT = 4  /* tested fallback path */
} fs_lut_consumer_t;

typedef enum fs_lut_decision {
  FS_LUT_DECISION_ACCEPT     = 0,
  FS_LUT_DECISION_FALLBACK_CPU = 1
} fs_lut_decision_t;

typedef enum fs_lut_reason {
  FS_LUT_REASON_OK                = 0,
  FS_LUT_REASON_VERSION_MISMATCH  = 1,
  FS_LUT_REASON_QUANT_MISMATCH    = 2,
  FS_LUT_REASON_NIBBLE_MISMATCH   = 3,
  FS_LUT_REASON_SCALE_MISMATCH    = 4,
  FS_LUT_REASON_ROUNDING_MISMATCH = 5,
  FS_LUT_REASON_ALIGNMENT_MISMATCH = 6,
  FS_LUT_REASON_UNSUPPORTED       = 7
} fs_lut_reason_t;

/* Versioned public layout descriptor. `reserved` must be zero in v1. */
typedef struct fs_lut_passport {
  uint32_t version;              /* FS_LUT_PASSPORT_VERSION */
  uint32_t quant_format;         /* fs_lut_quant_format_t */
  uint32_t nibble_order;         /* fs_lut_nibble_order_t */
  uint32_t scale_layout;         /* fs_lut_scale_layout_t */
  uint32_t rounding_mode;        /* fs_lut_rounding_mode_t */
  uint32_t block_size;           /* elements per scale block (pow2, 8..256) */
  uint32_t scale_element_bytes;  /* 2 for FP16 scales, 1 for E8M0 scales */
  uint32_t data_align_bytes;     /* payload base alignment (pow2) */
  uint32_t scale_align_bytes;    /* scale plane base alignment (pow2) */
  uint32_t row_stride_bytes;     /* 0 = unconstrained; else multiple of data_align */
  uint32_t num_elements;         /* total quantized elements in the tensor */
  uint32_t reserved[4];          /* must be zero */
} fs_lut_passport_t;

/* Consumer requirements used for compatibility negotiation. A field set to
 * the corresponding FS_LUT_*_ANY accepts any descriptor value there.
 * `supported_*_mask` bits are (1u << enum) for nibble/scale layouts. */
typedef struct fs_lut_consumer_req {
  uint32_t consumer_id;                 /* fs_lut_consumer_t */
  uint32_t quant_format;                /* required exact, or FS_LUT_QUANT_ANY */
  uint32_t nibble_order;                /* required exact, or FS_LUT_NIBBLE_ANY */
  uint32_t scale_layout;                /* required exact, or FS_LUT_SCALE_ANY */
  uint32_t rounding_mode;               /* required exact, or FS_LUT_ROUND_ANY */
  uint32_t min_data_align_bytes;        /* descriptor align must be >= and multiple */
  uint32_t min_scale_align_bytes;       /* descriptor align must be >= and multiple */
  uint32_t row_stride_multiple_bytes;   /* 0 = any; else row stride (if set) must be
                                         * a multiple of this, or data_align must be */
  uint32_t supported_nibble_mask;       /* bitmask of FS_LUT_NIBBLE_* */
  uint32_t supported_scale_mask;        /* bitmask of FS_LUT_SCALE_* */
} fs_lut_consumer_req_t;

typedef struct fs_lut_negotiation {
  uint32_t decision;   /* fs_lut_decision_t */
  uint32_t reason;     /* fs_lut_reason_t */
  uint32_t consumer_id;
} fs_lut_negotiation_t;

/* =========================================================================
 * Descriptor & Negotiation API
 * ========================================================================= */

/* Fills a valid v1 baseline descriptor (Q4_0, low-nibble-first, inline FP16,
 * round-to-nearest-even, block 32, 16-byte data alignment). Returns
 * FS_ERR_INVALID_ARG when `out` is NULL. */
fs_status_t fs_lut_passport_default(fs_lut_passport_t* out);

/* Strictly validates a descriptor: version, enum ranges, power-of-two
 * alignments, scale-element consistency, and reserved-zero. Unknown versions
 * and unknown enum values are rejected (FS_ERR_INVALID_ARG). */
fs_status_t fs_lut_passport_validate(const fs_lut_passport_t* desc);

/* Negotiates a descriptor against a consumer's requirements BEFORE payload
 * activation. Returns FS_OK with out->decision == ACCEPT or FALLBACK_CPU;
 * returns FS_ERR_INVALID_ARG when either input is malformed. A caller that
 * receives FALLBACK_CPU must use the CPU/default path. */
fs_status_t fs_lut_passport_negotiate(const fs_lut_passport_t*  desc,
                                      const fs_lut_consumer_req_t* req,
                                      fs_lut_negotiation_t*     out_neg);

/* Fills standard consumer requirement sets. HVX is layout-constraint only. */
void fs_lut_consumer_req_cpu(fs_lut_consumer_req_t* out);
void fs_lut_consumer_req_volcanic(fs_lut_consumer_req_t* out);
void fs_lut_consumer_req_sme2(fs_lut_consumer_req_t* out);
void fs_lut_consumer_req_hvx(fs_lut_consumer_req_t* out);

/* Computes the exact payload byte length for a descriptor. */
fs_status_t fs_lut_payload_bytes(const fs_lut_passport_t* desc,
                                 size_t*                out_bytes);

/* =========================================================================
 * Consumer Decode + Integer-Dot API
 *
 * All consumers validate the descriptor and payload alignment/NaN scales
 * BEFORE activating any payload; on failure they return an error and write
 * nothing. `activations` must hold exactly desc->num_elements int8 values.
 * `out_dot` receives the exact integer dot sum(weight_int, activation).
 * `out_dequant` (nullable) receives per-element scale * weight_int floats.
 * The three consumers must agree bit-for-bit on every valid payload.
 * ========================================================================= */

fs_status_t fs_lut_cpu_dot(const fs_lut_passport_t* desc,
                           const uint8_t*           payload,
                           size_t                   payload_len,
                           const int8_t*            activations,
                           int32_t*                 out_dot,
                           float*                   out_dequant);

fs_status_t fs_lut_volcanic_dot8(const fs_lut_passport_t* desc,
                                 const uint8_t*           payload,
                                 size_t                   payload_len,
                                 const int8_t*            activations,
                                 int32_t*                 out_dot,
                                 float*                   out_dequant);

fs_status_t fs_lut_sme2_luti4_dot(const fs_lut_passport_t* desc,
                                  const uint8_t*           payload,
                                  size_t                   payload_len,
                                  const int8_t*            activations,
                                  int32_t*                 out_dot,
                                  float*                   out_dequant);

/* SME2 host probe. On Linux aarch64 this reads getauxval(AT_HWCAP2) SME2 /
 * PR_SME_GET_VL; elsewhere it returns 0 (scalar/NEON fallback path). Never
 * assumes a fixed vector length: fs_lut_sme2_vector_bytes() reports the
 * queried VL, or 16 on hosts without the Linux aarch64 probe. */
int      fs_lut_sme2_available(void);
uint32_t fs_lut_sme2_vector_bytes(void);

/* Negotiate-then-execute with clean fallback: negotiates desc against req;
 * on ACCEPT runs the named consumer (or the CPU path for CPU consumers), on
 * FALLBACK_CPU runs the tested CPU/default path. `out_used_consumer` (if
 * non-NULL) reports which consumer actually executed. */
fs_status_t fs_lut_dot_with_fallback(const fs_lut_passport_t*   desc,
                                     const fs_lut_consumer_req_t* req,
                                     const uint8_t*             payload,
                                     size_t                     payload_len,
                                     const int8_t*              activations,
                                     int32_t*                   out_dot,
                                     float*                     out_dequant,
                                     uint32_t*                  out_used_consumer);

/* Single-value quantizer honoring the descriptor's rounding semantics:
 * q = round(value / scale), clamped to -8..7 (4-bit) or -128..127 (8-bit).
 * Returns FS_ERR_INVALID_ARG for zero scales or unknown enum values. */
fs_status_t fs_lut_quantize_float(float               value,
                                  float               scale,
                                  uint32_t            quant_format,
                                  uint32_t            rounding_mode,
                                  int32_t*            out_q);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_LUT_PASSPORT_H_ */
