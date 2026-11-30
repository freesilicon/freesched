/*
 * freehexagon_vlut - Clean-room host simulator + golden-vector verifier
 *                    for 4-bit codebook vector lookup on 128-byte HVX
 *                    vectors, bit-aligned with the freesched#20 LUT
 *                    Layout Passport (v1) descriptor.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 / C++17 header, zero external dependencies. The lookup
 * contract below is this project's own public spec (docs/FREEHEXAGON.md),
 * written from the public passport descriptor semantics and the public
 * fact that an HVX vector register is 128 bytes wide. It contains no
 * vendor instruction encodings and loads no DSP module.
 *
 * Passport compatibility: fh_passport_t is layout- and value-identical
 * to fs_lut_passport_t v1 (same field order, same enum values, 60
 * bytes) so a tree carrying include/fs_lut_passport.h can memcpy
 * between them; this header stays self-contained so it also builds
 * where that header is absent. fh_passport_validate applies the same
 * strict v1 rules (version, enum ranges, pow2 alignments 1..128,
 * block_size pow2 8..256, scale-element consistency, reserved zero,
 * row_stride multiple of data_align, num_elements >= 1).
 *
 * Lookup model (normative for this simulator):
 *   - A codebook has exactly 16 entries selected by a 4-bit index.
 *   - vlut16: entries are IEEE-754 binary16 bit patterns; vlut32:
 *     entries are binary32 floats; ilut: entries are int8 values.
 *   - One 128-byte HVX lane-group consumes 256 packed nibble indices
 *     (128 bytes). Lookup runs in 4 stripes of 64 elements - stripe s
 *     covers elements whose position in the group is == s (mod 4) -
 *     modelling the 64 halfword lanes of a 128-byte vector fed from a
 *     striped (interleaved) codebook bank built by fh_vlut_build_bank*.
 *   - Dequant per element i in group g = i / group_size:
 *       symmetric: w = scale[g] * cb[idx]
 *       affine:    w = scale[g] * (cb[idx] - zero_point[g])
 *     (integer path: no scale; dot over int8 codebook values.)
 *   - GEMV accumulation is canonical and deterministic: per-stripe
 *     double partials (float path) summed in stripe order, or exact
 *     int64 partials (integer path); both engines in this file use the
 *     same canonical order, so the HVX simulator and the scalar oracle
 *     agree bit-for-bit while exercising independent decode paths
 *     (packed-bank lookup vs direct logical indexing).
 *   - Fail-closed: any NaN/Inf codebook entry, scale, zero-point or
 *     activation, misaligned/short buffer, or invalid descriptor is
 *     rejected BEFORE any output byte is written.
 */
#ifndef FREEHEXAGON_VLUT_H_
#define FREEHEXAGON_VLUT_H_

#include "freehexagon.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define FH_STATIC_ASSERT static_assert
#else
#define FH_STATIC_ASSERT _Static_assert
#endif

#define FH_LUT_PASSPORT_VERSION 1u
#define FH_CB_ENTRIES 16u
#define FH_VLUT_STRIPES 4u
#define FH_VLUT_LANE_ELEMS 256u /* nibbles per 128-byte packed vector */

/* --- Passport-compatible enumerations (values identical to v1) --- */
typedef enum fh_lut_quant_format {
  FH_LUT_QUANT_Q4_0 = 0,
  FH_LUT_QUANT_Q4_K = 1,
  FH_LUT_QUANT_Q8_0 = 2,
  FH_LUT_QUANT_LUT4 = 3,
  FH_LUT_QUANT_INT8 = 4
} fh_lut_quant_format_t;

typedef enum fh_lut_nibble_order {
  FH_LUT_NIBBLE_LOW_FIRST = 0,
  FH_LUT_NIBBLE_HIGH_FIRST = 1,
  FH_LUT_NIBBLE_SPLIT_PLANE = 2
} fh_lut_nibble_order_t;

typedef enum fh_lut_scale_layout {
  FH_LUT_SCALE_INLINE_FP16 = 0,
  FH_LUT_SCALE_INLINE_E8M0 = 1,
  FH_LUT_SCALE_SEPARATED_FP16 = 2,
  FH_LUT_SCALE_SEPARATED_E8M0 = 3
} fh_lut_scale_layout_t;

typedef enum fh_lut_rounding_mode {
  FH_LUT_ROUND_RNE = 0,
  FH_LUT_ROUND_HALF_AWAY = 1,
  FH_LUT_ROUND_TRUNCATE = 2
} fh_lut_rounding_mode_t;

/* Layout-identical to fs_lut_passport_t v1 (60 bytes, reserved zero). */
typedef struct fh_passport {
  uint32_t version;
  uint32_t quant_format;
  uint32_t nibble_order;
  uint32_t scale_layout;
  uint32_t rounding_mode;
  uint32_t block_size;
  uint32_t scale_element_bytes;
  uint32_t data_align_bytes;
  uint32_t scale_align_bytes;
  uint32_t row_stride_bytes;
  uint32_t num_elements;
  uint32_t reserved[4];
} fh_passport_t;

FH_STATIC_ASSERT(sizeof(fh_passport_t) == 60u, "fh_passport_t must match passport v1 (60 B)");

fs_status_t fh_passport_default(fh_passport_t *out);
fs_status_t fh_passport_validate(const fh_passport_t *desc);
fs_status_t fh_passport_payload_bytes(const fh_passport_t *desc, size_t *out_bytes);

/* --- Codebook kinds & striped banks --- */
typedef enum fh_cb_kind {
  FH_CB_FP16 = 0, /* vlut16: 16 x binary16 */
  FH_CB_FP32 = 1, /* vlut32: 16 x binary32 */
  FH_CB_INT8 = 2 /* ilut: 16 x int8 (integer-exact path) */
} fh_cb_kind_t;

typedef struct fh_codebook {
  fh_cb_kind_t kind;
  union {
    uint16_t f16[FH_CB_ENTRIES];
    float f32[FH_CB_ENTRIES];
    int8_t i8[FH_CB_ENTRIES];
  } e;
} fh_codebook_t;

/* Striped 128-byte bank: lane j (0..63 halfwords / 0..31 words) holds
 * entry (j % 16), so stripe s reads lanes s, s+4, s+8, ... - the
 * interleaving this simulator defines for bank-resident lookup. */
typedef struct fh_vlut_bank16 { uint16_t lane[64]; } fh_vlut_bank16_t;
typedef struct fh_vlut_bank32 { float lane[32]; } fh_vlut_bank32_t;
typedef struct fh_vlut_banki8 { int8_t lane[128]; } fh_vlut_banki8_t;
FH_STATIC_ASSERT(sizeof(fh_vlut_bank16_t) == FH_HVX_VECTOR_BYTES, "bank16 is one HVX vector");
FH_STATIC_ASSERT(sizeof(fh_vlut_bank32_t) == FH_HVX_VECTOR_BYTES, "bank32 is one HVX vector");
FH_STATIC_ASSERT(sizeof(fh_vlut_banki8_t) == FH_HVX_VECTOR_BYTES, "banki8 is one HVX vector");

fs_status_t fh_vlut_build_bank16(const fh_codebook_t *cb, fh_vlut_bank16_t *out);
fs_status_t fh_vlut_build_bank32(const fh_codebook_t *cb, fh_vlut_bank32_t *out);
fs_status_t fh_vlut_build_banki8(const fh_codebook_t *cb, fh_vlut_banki8_t *out);

/* Exact binary16 -> binary32 (subnormals included; NaN payloads map to
 * a quiet NaN, Inf preserved) and checked decode helpers. */
float fh_f16_to_f32(uint16_t bits);
uint16_t fh_f32_to_f16(float v); /* RNE, saturating to Inf above max */
float fh_e8m0_to_f32(uint8_t byte); /* 0x00 -> 0, else 2^(byte-127) */
int fh_f32_is_finite(float v);

/* --- Nibble packing (passport orders, per packed plane) --- */
size_t fh_packed4_bytes(uint32_t n_elems); /* ceil(n/2) */
/* Exact bytes fh_pack4 writes for an order (split-plane pads each
 * parity plane to a whole byte; equal to fh_packed4_bytes otherwise,
 * and for split-plane whenever both planes hold an even count). */
size_t fh_packed4_plane_bytes(uint32_t n_elems, fh_lut_nibble_order_t order);
fs_status_t fh_pack4(const uint8_t *idx, uint32_t n, fh_lut_nibble_order_t order,
                     uint8_t *out, size_t out_cap);
fs_status_t fh_unpack4(const uint8_t *packed, size_t packed_len, uint32_t n,
                       fh_lut_nibble_order_t order, uint8_t *out_idx);
/* Single logical element's nibble without full unpack (oracle path). */
uint8_t fh_packed4_at(const uint8_t *packed, uint32_t n, fh_lut_nibble_order_t order,
                      uint32_t i);

/* --- Quantize one float to a codebook index by nearest entry -------- */
/* Picks argmin |v - dequant(entry)| with the descriptor rounding mode
 * breaking exact midpoints (RNE -> even entry value order tie to the
 * lower index on full equality). Rejects non-finite v/scale. */
fs_status_t fh_vlut_nearest_index(const fh_codebook_t *cb, float v, float scale,
                                  float zero_point, fh_lut_rounding_mode_t rounding,
                                  uint8_t *out_idx);

/* --- GEMV engines ---------------------------------------------------- */
typedef struct fh_vlut_gemv_desc {
  uint32_t rows; /* N output rows */
  uint32_t cols; /* K elements per row (>=1, any tail) */
  uint32_t group_size; /* passport block_size: pow2 8..256, or 0 -> cols */
  fh_lut_nibble_order_t order;
  int affine; /* 0 symmetric, 1 affine (zero_points required) */
  const fh_codebook_t *cb;
  const uint8_t *packed; /* rows * fh_packed4_bytes(cols), row-major */
  size_t packed_len;
  size_t row_stride_bytes; /* 0 -> tight fh_packed4_bytes(cols) */
  const float *scales; /* rows * ceil(cols/group_size); NULL on int path */
  const float *zero_points; /* same shape or NULL (symmetric) */
  const float *act_f32; /* cols activations (float path) */
  const int8_t *act_i8; /* cols activations (integer path) */
} fh_vlut_gemv_desc_t;

/* Float path (cb kind FP16/FP32). out = dequant(W) @ act_f32. */
fs_status_t fh_vlut_gemv_ref(const fh_vlut_gemv_desc_t *d, float *out);
fs_status_t fh_vlut_gemv_hvx(const fh_vlut_gemv_desc_t *d, float *out);
/* Dequant-only row materialisation (both engines; for parity checks). */
fs_status_t fh_vlut_dequant_row_ref(const fh_vlut_gemv_desc_t *d, uint32_t row, float *out);
fs_status_t fh_vlut_dequant_row_hvx(const fh_vlut_gemv_desc_t *d, uint32_t row, float *out);
/* Integer path (cb kind INT8): exact dot of codebook values with
 * act_i8, int64 internally, saturated to int32 with *out_saturated. */
fs_status_t fh_ilut_dot_ref(const fh_vlut_gemv_desc_t *d, int32_t *out, int *out_saturated);
fs_status_t fh_ilut_dot_hvx(const fh_vlut_gemv_desc_t *d, int32_t *out, int *out_saturated);

/* Passport-payload bridge: decode an inline/separated FP16/E8M0
 * payload (4-bit formats: raw nibble read as two's-complement int4
 * through an int8 codebook identity table is the caller's choice via
 * fh_passport_dot; 8-bit formats read bytes directly) and return the
 * exact integer dot + optional f32 dequant, matching passport v1
 * consumer semantics. Validates everything before writing. */
fs_status_t fh_passport_dot(const fh_passport_t *desc, const uint8_t *payload,
                            size_t payload_len, const int8_t *activations,
                            int32_t *out_dot, float *out_dequant);
fs_status_t fh_passport_quantize_float(float value, float scale, uint32_t quant_format,
                                       uint32_t rounding_mode, int32_t *out_q);

/* --- Golden vectors -------------------------------------------------- */
typedef struct fh_golden_case {
  const char *name;
  fh_passport_t desc;
  const uint8_t *payload;
  size_t payload_len;
  const int8_t *act;
  int32_t expect_dot;
} fh_golden_case_t;

/* Built-in deterministic suite (storage owned by the library). */
const fh_golden_case_t *fh_golden_cases(uint32_t *out_count);
/* Runs every case through fh_passport_dot and both GEMV engines where
 * applicable; returns FS_OK only if all match bit-for-bit. Reentrant:
 * safe to call concurrently (no shared mutable state). */
fs_status_t fh_golden_verify(uint32_t *out_passed, uint32_t *out_failed);

/* Deterministic xorshift64* generator for property tests. */
uint64_t fh_rng_next(uint64_t *state);
float fh_rng_range(uint64_t *state, float lo, float hi); /* finite, [lo,hi) */

/* Session job payload for FH_JOB_VLUT_GEMV (mock execution). */
typedef struct fh_vlut_gemv_job {
  fh_vlut_gemv_desc_t desc;
  float *out; /* rows floats (float path) */
} fh_vlut_gemv_job_t;

/* Installs the mock VLUT executor into a session backend table built
 * by the caller (sets ops->exec); returns FS_ERR_INVALID_ARG on NULL. */
fs_status_t fh_vlut_mock_backend(fh_backend_ops_t *ops);

/* --- Dual-HTP sharded session dispatch --- */
typedef struct fh_vlut_sharded_result {
  uint32_t active_htp_mask;
  uint32_t rows_per_htp[FH_HTP_COUNT];
  int degraded_single_htp;
  int used_dual_htp;
  fh_htp_id_t primary_htp;
} fh_vlut_sharded_result_t;

/* Run one GEMV through a session, sharding rows across online HTPs.
 * With both HTPs online and rows >= 2 the rows split per
 * fh_shard_rows (shard 0 to CDSP0, shard 1 to CDSP1); with a single
 * HTP online (or a single row) all rows go to that HTP and a
 * single-HTP degradation is recorded. With no HTP online this
 * returns FS_ERR_DEVICE. The descriptor is fully validated before
 * any output byte is written; out_res may be NULL. */
fs_status_t fh_vlut_session_submit_sharded(fh_session_t *s,
                                           const fh_vlut_gemv_desc_t *desc, float *out,
                                           fh_vlut_sharded_result_t *out_res);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FREEHEXAGON_VLUT_H_ */
