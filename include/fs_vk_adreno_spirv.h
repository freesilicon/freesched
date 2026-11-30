/*
 * freesched - Adreno 663 Vulkan SPIR-V Compute Library
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Clean-room public C11 API for embedded Vulkan 1.2 SPIR-V compute
 * shaders targeting Adreno 663 style GPUs: subgroup-64 packed int8
 * DP4A GEMM/GEMV and FP16 GEMM/GEMV with zero 8-bit storage buffer
 * access. Provides embedded SPIR-V blobs, packed-word helpers,
 * IEEE-754 FP16 conversion and CPU reference kernels.
 */
#ifndef FS_VK_ADRENO_SPIRV_H_
#define FS_VK_ADRENO_SPIRV_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum fs_vk_adreno_kernel_id_t {
  FS_VK_ADRENO_KERNEL_DP4A_GEMM_PREFILL = 0,
  FS_VK_ADRENO_KERNEL_DP4A_GEMV_SUBGROUP64 = 1,
  FS_VK_ADRENO_KERNEL_FP16_GEMM_PREFILL = 2,
  FS_VK_ADRENO_KERNEL_COUNT = 3
} fs_vk_adreno_kernel_id_t;

typedef struct fs_vk_adreno_spirv_blob_t {
  fs_vk_adreno_kernel_id_t id;
  const char *name;
  const uint32_t *words;
  size_t word_count;
  uint32_t local_size_x;
  uint32_t requires_int8_dot;
  uint32_t requires_float16;
  uint32_t requires_storage_16bit;
  uint32_t requires_storage_8bit;
} fs_vk_adreno_spirv_blob_t;

/* Returns 0 on success, non-zero on an out-of-range id or NULL out_blob. */
int fs_vk_adreno_get_spirv_blob(fs_vk_adreno_kernel_id_t id, fs_vk_adreno_spirv_blob_t *out_blob);

/* Returns 0 when words hold a structurally valid SPIR-V binary. */
int fs_vk_adreno_spirv_validate_words(const uint32_t *words, size_t word_count);

/* Returns 0 when every embedded blob validates. */
int fs_vk_adreno_spirv_validate_all(void);

/* Pack four signed int8 values little-endian into one 32-bit word. */
uint32_t fs_vk_pack_i8x4(int8_t v0, int8_t v1, int8_t v2, int8_t v3);

/* Extract lane 0..3 as a signed int8; out-of-range lanes yield 0. */
int32_t fs_vk_unpack_i8(uint32_t word, int lane);

/* IEEE-754 binary16 <-> binary32, round-to-nearest-even. */
float fs_vk_f16_to_f32(uint16_t h);
uint16_t fs_vk_f32_to_f16(float f);

/* Exact CPU reference: C[m,n] = sum over packed words of DP4A. */
void fs_vk_ref_gemm_i8_packed(const uint32_t *a, const uint32_t *b, int32_t *c,
                              uint32_t M, uint32_t N, uint32_t K_words);

/* CPU reference from binary16 inputs: C[m,n] = sum_k A[m,k] * B[n,k]. */
void fs_vk_ref_gemm_f16(const uint16_t *a, const uint16_t *b, float *c,
                        uint32_t M, uint32_t N, uint32_t K_vec4);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* FS_VK_ADRENO_SPIRV_H_ */
