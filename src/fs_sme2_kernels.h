/*
 * freesched internal SME2 probe and streaming-mode micro-kernel declarations.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Every SME/SVE instruction in the library lives in fs_sme2_kernels.cpp behind
 * `.arch_extension` scoped inline assembly, so no build flag raises the ISA
 * baseline and binaries stay safe on ARMv8 cores. Callers must check
 * fs_sme2_probe().usable and fs_sme2_thread_ready() before entering a kernel.
 */
#ifndef FS_SME2_KERNELS_H_
#define FS_SME2_KERNELS_H_

#include <cstddef>
#include <cstdint>

/* SME2 assembly needs an LLVM 16+ / GCC 14+ era assembler. */
#if defined(__aarch64__) && !defined(__AARCH64EB__) && \
    ((defined(__clang__) && __clang_major__ >= 16) ||  \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 14))
#define FS_SME2_KERNELS_COMPILED 1
#else
#define FS_SME2_KERNELS_COMPILED 0
#endif

struct fs_sme2_caps {
  bool compiled; /* This build contains the SME2 kernels */
  bool sme;      /* FEAT_SME */
  bool sme2;     /* FEAT_SME2 */
  bool f32f32;   /* FMOPA  ZA.S <- F32 x F32 */
  bool f16f32;   /* FMOPA  ZA.S <- 2-way F16 x F16; the F16 kernel is optional */
  bool i8i32;    /* SMOPA  ZA.S <- 4-way I8 x I8 */
  bool i16i64;   /* Reported for diagnostics; no kernel depends on it */
  bool dotprod;  /* FEAT_DotProd (SDOT) for fast packed NEON decode */
  bool i8mm;     /* FEAT_I8MM (USDOT) for fast packed NEON decode */
  bool usable;   /* compiled && every feature the kernels need is present */
};

/* CPU/OS capability query. Cached after the first call; never executes an SME opcode. */
const fs_sme2_caps& fs_sme2_probe(void);

/*
 * True when the calling thread may enter a kernel: it is not in streaming mode
 * and owns no live or lazily saved ZA contents that a kernel would destroy.
 */
bool fs_sme2_thread_ready(void);

/* Streaming vector length of the calling thread in bytes (RDSVL). */
size_t fs_sme2_svl_bytes(void);

/*
 * Panel packing through ZA. L = SVL/4 is the number of 32-bit lanes. Missing rows and the
 * bytes past row_bytes are written as zero; no byte past row_bytes is read. Destinations are
 * written in groups of four vectors per tile, so they need the size rounded up accordingly.
 *
 *   x1:    rows <= L.    dst[w][r] = 32-bit word w of row r; one vector per word.
 *   x4:    rows <= 4 L.  dst[w][r] = 32-bit word w of row r; four vectors per word.
 *   bytes: rows <= SVL.  dst[c][r] = byte c of row r; one vector per byte column.
 */
void fs_sme2_pack_words_x1(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst);
void fs_sme2_pack_words_x4(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst);
void fs_sme2_pack_bytes(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                        void* dst);
/* Same result as x4 from fewer, longer row reads: faster for FP32 rows that stream from memory. */
void fs_sme2_pack_f32_x4(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                         void* dst);
/*
 * fs_sme2_pack_bytes() for Q4_0 records, with the 16 nibble columns of each block regrouped as
 * eight vectors for elements 0-15 and eight for 16-31. Each vector holds two elements of every
 * row, one nibble per row, in the order LUTI4 consumes them.
 */
void fs_sme2_pack_q4_0(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                       void* dst);
/*
 * Packs Q4_K super-blocks (144 bytes per 256 elements) into 148 vectors per super-block:
 *   [0..1]: d (binary16), [2..3]: dmin (binary16), [4..19]: interleaved 6-bit sc/mn bytes for
 *   the 8 sub-blocks, [20..147]: 128 LUTI4-ordered nibble vectors (16 per sub-block).
 * Destination must hold at least (row_bytes / 144) * 148 * SVL bytes.
 */
void fs_sme2_pack_q4_k(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                       void* dst);

/*
 * FP32 -> FP16 x1 activation panel packer for 2-way F16 -> F32 FMOPA.
 * Packs rows <= L of `count` FP32 values into ceil(count / 2) vectors where each 32-bit lane r
 * holds [f16(src[r][2t]), f16(src[r][2t+1])]. Missing rows and odd trailing halfword are zeroed.
 */
void fs_sme2_pack_f32_to_f16_x1(const float* src, size_t src_stride, size_t count, size_t rows,
                                void* dst);
/*
 * Packs Q4_0 blocks for 2-way F16 -> F32 FMOPA (18 vectors per 32-element block):
 *   [0..1]: d (binary16 across SVL columns), [2..17]: 16 nibble-pair vectors where byte c holds
 *   lo = q[col=c, 2t], hi = q[col=c, 2t+1] matching 16-bit LUTI4 order.
 */
void fs_sme2_pack_q4_0_f16(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst);
/*
 * Packs Q4_K super-blocks for 2-way F16 -> F32 FMOPA (160 vectors per 256-element super-block):
 *   [0..31]:  8 sub-blocks x (2 vecs d_s_f16, 2 vecs -m_s_f16),
 *   [32..159]: 128 nibble-pair vectors (16 per sub-block) in 16-bit LUTI4 order.
 * Destination must hold at least (row_bytes / 144) * 160 * SVL bytes.
 */
void fs_sme2_pack_q4_k_f16(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst);
/*
 * Packs Q6_K super-blocks for 2-way F16 -> F32 FMOPA (288 vectors per 256-element super-block):
 *   [0..31]:   16 sub-blocks x 2 vecs of d_s_f16 (SVL halfwords per sub-block),
 *   [32..287]: 128 K-pair steps x 2 vecs of signed int8_t pairs [q(col, 2t), q(col, 2t+1)].
 * Destination must hold at least (row_bytes / 210) * 288 * SVL bytes.
 */
void fs_sme2_pack_q6_k_f16(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst);

/*
 * fs_sme2_pack_words_x1() of FP32 rows narrowed to INT8 on the way. Returns false, with dst
 * unspecified, unless every one of the count values per row is an integer in [-128, 127].
 */
bool fs_sme2_pack_int8_x1(const float* src, size_t src_stride, size_t count, size_t rows,
                          void* dst);

/*
 * GEMM kernels: out[rows, cols] = A @ B^T for any number of rows and cols <= SVL.
 *   a: ceil(rows / L) consecutive x1 panels of `steps` vectors each.
 *   b: one x4 panel of `steps` groups of four vectors.
 * A step is one FP32 element, two F16 elements or four INT8 elements of K.
 * Output rows are out_stride bytes apart. Each call is one streaming-mode region. With `resume`
 * the FP32 kernels add to what out already holds, so K can be processed in blocks.
 *
 * f16f16 needs caps.f16f32. f16 widens B in place and takes FP32 A, two vectors per step.
 * i8 writes float(dot) * units[row] (units may be null); i8_i32 writes the raw dot.
 */
void fs_sme2_gemm_f32(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                      size_t rows, size_t cols, bool resume);
void fs_sme2_gemm_f16f16(size_t steps, const void* a, const void* b, float* out,
                         size_t out_stride, size_t rows, size_t cols, bool resume);
void fs_sme2_gemm_f16(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                      size_t rows, size_t cols, bool resume);
void fs_sme2_gemm_i8(size_t steps, const void* a, const void* b, const float* units, float* out,
                     size_t out_stride, size_t rows, size_t cols);
void fs_sme2_gemm_i8_i32(size_t steps, const void* a, const void* b, int32_t* out,
                         size_t out_stride, size_t rows, size_t cols);

/*
 * Same contract with quantized B. `steps` counts 32-element blocks, a holds 32 FP32 vectors per
 * block and b is one fs_sme2_pack_bytes() (Q8_0) or fs_sme2_pack_q4_0() panel of the ggml
 * records. Dequantization runs beside the outer products and forms exactly float(d) * float(q).
 */
void fs_sme2_gemm_q8_0(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                       size_t rows, size_t cols, bool resume);
void fs_sme2_gemm_q4_0(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                       size_t rows, size_t cols, bool resume);
/*
 * Same contract with Q4_K super-blocks. `steps` counts 256-element super-blocks, a holds 256
 * FP32 vectors per super-block and b is one fs_sme2_pack_q4_k() panel. Dequantization runs
 * beside the outer products via LUTI4 + FMAD, forming fma(d * sc, q, -(dmin * m)).
 */
void fs_sme2_gemm_q4_k(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                       size_t rows, size_t cols, bool resume);
/*
 * 2-way F16 -> F32 FMOPA kernels (needs caps.f16f32).
 * `a` holds FP16 x1 panels (16 vectors per 32-element block / 128 vectors per 256-element block);
 * `b` holds fs_sme2_pack_q4_0_f16() or fs_sme2_pack_q4_k_f16() panels.
 */
void fs_sme2_gemm_q4_0_f16(size_t steps, const void* a, const void* b, float* out,
                           size_t out_stride, size_t rows, size_t cols, bool resume);
void fs_sme2_gemm_q4_k_f16(size_t steps, const void* a, const void* b, float* out,
                           size_t out_stride, size_t rows, size_t cols, bool resume);
void fs_sme2_gemm_q6_k_f16(size_t steps, const void* a, const void* b, float* out,
                           size_t out_stride, size_t rows, size_t cols, bool resume);
/*
 * Single activation row (FP16 x[K]) against persistent F16-FMOPA packed panels using Z-register
 * FMLALB/FMLALT widening accumulate into FP32 (full 4*L column width at M == 1).
 */
void fs_sme2_gemv_q4_0_f16(size_t blocks, const uint16_t* x, const void* b, float* out,
                           size_t cols);
void fs_sme2_gemv_q4_k_f16(size_t blocks, const uint16_t* x, const void* b, float* out,
                           size_t cols);
void fs_sme2_gemv_q6_k_f16(size_t blocks, const uint16_t* x, const void* b, float* out,
                           size_t cols);

/*
 * Dequantizes and transposes Q8_0 rows through ZA in one pass:
 *   dst[(k * dst_stride) + 4 * r] = float(d) * float(q) of row r, element k
 * for 32 * blocks elements per row and rows <= SVL/4. Each source row is `blocks`
 * packed {binary16 d; int8_t q[32]} records; rows are src_stride bytes apart.
 * Missing rows are written as zero; every destination column receives SVL bytes.
 */
void fs_sme2_transpose_q8_0(const void* src, size_t src_stride, size_t blocks, size_t rows,
                            float* dst, size_t dst_stride);

/*
 * Expands a fs_sme2_pack_q4_0() panel into the FP32 x4 panel of 32 * blocks steps that
 * fs_sme2_gemm_f32() takes.
 */
void fs_sme2_expand_q4_0(size_t blocks, const void* packed, float* dst);
/*
 * Expands a fs_sme2_pack_q4_k() panel into the FP32 x4 panel of 256 * blocks steps that
 * fs_sme2_gemm_f32() takes.
 */
void fs_sme2_expand_q4_k(size_t blocks, const void* packed, float* dst);

/*
 * One activation row x[32 * blocks] against the same packed panel:
 * out[c] = sum(x[k] * B[c][k]). Block sums are formed before the scale is applied.
 */
void fs_sme2_gemv_q8_0(size_t blocks, const float* x, const void* b, float* out, size_t cols);
void fs_sme2_gemv_q4_0(size_t blocks, const float* x, const void* b, float* out, size_t cols);

/*
 * Q8_0 with INT8 A (x1 panels of 8 vectors per block): exact INT32 block sums, accumulated in
 * FP32 as acc += float(sum) * float(d), then out = acc * units[row]. acc is scratch for 4 L
 * vectors.
 */
void fs_sme2_gemm_q8_0_i8(size_t steps, const void* a, const void* b, const float* units,
                          float* acc, float* out, size_t out_stride, size_t rows, size_t cols);

#endif /* FS_SME2_KERNELS_H_ */
