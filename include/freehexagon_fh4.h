/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * freehexagon_fh4.h - FreeHexagon 4-bit Group-128 Split-Half LLM Binary Format
 *                     (FH4M v1) & Tokenizer Format (FH4T v1)
 *
 * Shared verbatim by:
 *   - freehexagon_llm_runner (64-bit host C11 CPU + FastRPC orchestrator)
 *   - libfreehexagon_llm_skel.so (32-bit Hexagon v73 HVX 128B DSP skeleton)
 *
 * All offsets are 128-byte aligned, little-endian, fixed-width integers only,
 * with zero implicit struct padding on both 32-bit Hexagon and 64-bit host.
 */

#ifndef FREEHEXAGON_FH4_FORMAT_H
#define FREEHEXAGON_FH4_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define FH4_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define FH4_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#define FH4_MAGIC 0x4D344846u       /* "FH4M" little-endian */
#define FH4_VERSION 1u
#define FH4_GROUP_SIZE 128u
#define FH4_BLOCK_COLS 256u         /* 2 groups of 128 per 128B HVX packed load */
#define FH4_BLOCK_PACKED_BYTES 128u

#define FH4_FLAG_SPLIT_HALF_256 (1u << 0)

#define FH4_DTYPE_F32    0u
#define FH4_DTYPE_Q4G128 1u

typedef struct {
  uint32_t magic;              /* 0x4D344846 ("FH4M") */
  uint32_t version;            /* 1 */
  uint32_t vocab_size;         /* e.g. 151936 */
  uint32_t hidden_size;        /* e.g. 1024 */
  uint32_t intermediate_size;  /* e.g. 3072 */
  uint32_t num_layers;         /* e.g. 28 */
  uint32_t num_heads;          /* e.g. 16 */
  uint32_t num_kv_heads;       /* e.g. 8 */
  uint32_t head_dim;           /* e.g. 128 */
  uint32_t group_size;         /* 128 */
  uint32_t bos_token_id;
  uint32_t eos_token_id;
  float rms_norm_eps;          /* e.g. 1e-6f */
  float rope_theta;            /* e.g. 1000000.0f */
  uint32_t tie_embeddings;     /* 1 when lm_head ties token_embd */
  uint32_t flags;              /* bit 0 = split-half-256 HVX layout */
  int8_t codebook[16];         /* default 16-entry signed int8 LUT */
  uint32_t num_tensors;
  uint32_t tensor_dir_off;     /* 256 */
  uint64_t data_off;           /* 128B-aligned payload start */
  uint64_t total_file_bytes;   /* exact file size in bytes */
  uint8_t reserved[152];       /* zero-padded to 256 B */
} fh4_header_t;

typedef struct {
  char name[64];               /* NUL-terminated tensor name */
  uint32_t dtype;              /* 0 = F32, 1 = Q4G128 */
  uint32_t rows;
  uint32_t cols;
  uint32_t group_size;         /* 128 for Q4G128, 0 or 1 for F32 */
  uint64_t qdata_off;          /* 128B-aligned offset to F32 or packed Q4 */
  uint64_t qdata_bytes;        /* exact byte length */
  uint64_t scales_off;         /* 128B-aligned offset to FP32 scales (0 if F32) */
  uint64_t scales_bytes;       /* exact byte length (0 if F32) */
  int8_t codebook[16];         /* per-tensor 16-entry signed int8 LUT */
} fh4_tensor_desc_t;

/* Tokenizer binary format (FH4T v1):
 *   fh4_tok_header_t (32 B)
 *   uint32_t offsets[vocab_size + 1]
 *   uint8_t  utf8_pool[offsets[vocab_size]]
 */
#define FH4_TOK_MAGIC 0x54344846u /* "FH4T" little-endian */

typedef struct {
  uint32_t magic;        /* 0x54344846 ("FH4T") */
  uint32_t version;      /* 1 */
  uint32_t vocab_size;
  uint32_t bos_id;
  uint32_t eos_id;
  uint32_t im_start_id;
  uint32_t im_end_id;
  uint32_t think_end_id;
} fh4_tok_header_t;

FH4_STATIC_ASSERT(sizeof(fh4_header_t) == 256u, "fh4_header_t must be 256 B");
FH4_STATIC_ASSERT(offsetof(fh4_header_t, data_off) == 88u, "data_off @88");
FH4_STATIC_ASSERT(sizeof(fh4_tensor_desc_t) == 128u,
                  "fh4_tensor_desc_t must be 128 B");
FH4_STATIC_ASSERT(offsetof(fh4_tensor_desc_t, qdata_off) == 80u,
                  "qdata_off @80");
FH4_STATIC_ASSERT(offsetof(fh4_tensor_desc_t, codebook) == 112u,
                  "codebook @112");
FH4_STATIC_ASSERT(sizeof(fh4_tok_header_t) == 32u,
                  "fh4_tok_header_t must be 32 B");

#undef FH4_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* FREEHEXAGON_FH4_FORMAT_H */
