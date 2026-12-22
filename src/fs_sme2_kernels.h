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
  bool i8i32;    /* SMOPA  ZA.S <- 4-way I8 x I8 */
  bool i16i64;   /* Reported for diagnostics; no kernel depends on it */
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
 * Transposes a matrix of 32-bit words through ZA:
 *   dst[(c * dst_stride) + 4 * r] = src[(r * src_stride) + 4 * c]
 * for rows <= SVL/4. Missing rows and the bytes past src_row_bytes in a partial
 * last word are written as zero; no byte past src_row_bytes is read. Every
 * destination column receives one full vector (SVL bytes).
 */
void fs_sme2_transpose_words(const void* src, size_t src_stride, size_t src_row_bytes,
                             size_t rows, void* dst, size_t dst_stride);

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
 * FP32 GEMM tile: out[rows, cols] = Apanel^T @ Bpanel over ZA0-ZA3.
 *   a: k vectors of SVL bytes, b: k groups of 4 vectors.
 *   rows <= SVL/4, cols <= SVL, out rows are out_stride bytes apart.
 */
void fs_sme2_fmopa_tile(size_t k, const float* a, const float* b, float* out, size_t out_stride,
                        size_t rows, size_t cols);

/*
 * INT8 GEMM tile: four row panels (one per ZA tile) against one column panel.
 *   a: words groups of 4 vectors, b: words vectors (4 consecutive K per word).
 *   out: tile_rows groups of 4 INT32 vectors, out[r][tile][lane].
 */
void fs_sme2_smopa_tile_i32(size_t words, const int8_t* a, const int8_t* b, int32_t* out,
                            size_t tile_rows);

/*
 * Block-scaled INT8 GEMM tile. Same panels as fs_sme2_smopa_tile_i32, but ZA is
 * drained every block_words words and accumulated into FP32:
 *   acc[r][tile][lane] += float(ZA[r][tile][lane]) * scale[block][lane]
 */
void fs_sme2_smopa_tile_scaled(size_t blocks, size_t block_words, const int8_t* a,
                               const int8_t* b, const float* scale, float* acc,
                               size_t tile_rows);

#endif /* FS_SME2_KERNELS_H_ */
