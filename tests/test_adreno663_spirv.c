/*
 * freesched - Adreno 663 SPIR-V Library Tests
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure C11 offline unit tests for the embedded SPIR-V blobs, packed
 * int8 helpers, IEEE-754 FP16 conversion and CPU reference kernels.
 */
#define _POSIX_C_SOURCE 200809L

#include "fs_vk_adreno_spirv.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;

static uint64_t rng_next(void) {
  uint64_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  rng_state = x;
  return x;
}

static int8_t rng_i8(void) {
  return (int8_t)((int)(rng_next() % 16u) - 8);
}

static int is_nan_f16(uint16_t h) {
  return ((h >> 10) & 0x1fu) == 31u && (h & 0x3ffu) != 0u;
}

static int test_blobs(void) {
  const char *want_names[FS_VK_ADRENO_KERNEL_COUNT] = {
      "dp4a_gemm_prefill", "dp4a_gemv_subgroup64", "fp16_gemm_prefill"};
  int i;
  CHECK(fs_vk_adreno_spirv_validate_all() == 0);
  for (i = 0; i < (int)FS_VK_ADRENO_KERNEL_COUNT; i++) {
    fs_vk_adreno_spirv_blob_t blob;
    memset(&blob, 0, sizeof(blob));
    CHECK(fs_vk_adreno_get_spirv_blob((fs_vk_adreno_kernel_id_t)i, &blob) == 0);
    CHECK(blob.id == (fs_vk_adreno_kernel_id_t)i);
    CHECK(blob.name != NULL);
    CHECK(strcmp(blob.name, want_names[i]) == 0);
    CHECK(blob.words != NULL);
    CHECK(blob.word_count >= 5u);
    CHECK(blob.words[0] == 0x07230203u);
    CHECK((blob.words[1] >> 16) == 1u);
    CHECK(blob.local_size_x == 64u);
    CHECK(blob.requires_storage_8bit == 0u);
    CHECK(fs_vk_adreno_spirv_validate_words(blob.words, blob.word_count) == 0);
  }
  {
    fs_vk_adreno_spirv_blob_t g, v, f;
    CHECK(fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_DP4A_GEMM_PREFILL, &g) == 0);
    CHECK(fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_DP4A_GEMV_SUBGROUP64, &v) == 0);
    CHECK(fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_FP16_GEMM_PREFILL, &f) == 0);
    CHECK(g.requires_int8_dot == 1u && g.requires_float16 == 0u && g.requires_storage_16bit == 0u);
    CHECK(v.requires_int8_dot == 1u && v.requires_float16 == 0u && v.requires_storage_16bit == 0u);
    CHECK(f.requires_int8_dot == 0u && f.requires_float16 == 1u && f.requires_storage_16bit == 1u);
  }
  /* Negative tests. */
  {
    fs_vk_adreno_spirv_blob_t blob;
    uint32_t bad_magic[5] = {0xdeadbeefu, 0x00010500u, 0u, 0u, 0u};
    uint32_t bad_version[5] = {0x07230203u, 0x00020500u, 0u, 0u, 0u};
    CHECK(fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_COUNT, &blob) != 0);
    CHECK(fs_vk_adreno_get_spirv_blob((fs_vk_adreno_kernel_id_t)99, &blob) != 0);
    CHECK(fs_vk_adreno_get_spirv_blob((fs_vk_adreno_kernel_id_t)-1, &blob) != 0);
    CHECK(fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_DP4A_GEMM_PREFILL, NULL) != 0);
    CHECK(fs_vk_adreno_spirv_validate_words(NULL, 0) != 0);
    CHECK(fs_vk_adreno_spirv_validate_words(NULL, 10) != 0);
    CHECK(fs_vk_adreno_spirv_validate_words(bad_magic, 5) != 0);
    CHECK(fs_vk_adreno_spirv_validate_words(bad_version, 5) != 0);
    CHECK(fs_vk_adreno_get_spirv_blob(FS_VK_ADRENO_KERNEL_DP4A_GEMM_PREFILL, &blob) == 0);
    CHECK(fs_vk_adreno_spirv_validate_words(blob.words, 0) != 0);
    CHECK(fs_vk_adreno_spirv_validate_words(blob.words, 4) != 0);
  }
  return 0;
}

static int test_pack_unpack(void) {
  const int8_t vals[] = {-128, -1, 0, 1, 127};
  size_t i;
  int lane;
  for (i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
    for (lane = 0; lane < 4; lane++) {
      int8_t v[4] = {vals[i], vals[i], vals[i], vals[i]};
      uint32_t w = fs_vk_pack_i8x4(v[0], v[1], v[2], v[3]);
      CHECK(fs_vk_unpack_i8(w, lane) == (int32_t)v[lane]);
    }
  }
  {
    uint32_t w = fs_vk_pack_i8x4(-128, -1, 1, 127);
    CHECK(fs_vk_unpack_i8(w, 0) == -128);
    CHECK(fs_vk_unpack_i8(w, 1) == -1);
    CHECK(fs_vk_unpack_i8(w, 2) == 1);
    CHECK(fs_vk_unpack_i8(w, 3) == 127);
    CHECK(fs_vk_unpack_i8(w, -1) == 0);
    CHECK(fs_vk_unpack_i8(w, 4) == 0);
    CHECK(w == 0x7f01ff80u);
  }
  return 0;
}

static int test_f16_roundtrip(void) {
  uint32_t h;
  for (h = 0; h < 65536u; h++) {
    uint16_t in = (uint16_t)h;
    float f = fs_vk_f16_to_f32(in);
    uint16_t out = fs_vk_f32_to_f16(f);
    if (is_nan_f16(in)) {
      /* NaN payloads canonicalize; the result must remain a NaN. */
      CHECK(is_nan_f16(out));
    } else {
      if (out != in) {
        fprintf(stderr, "FAIL f16 roundtrip: in=0x%04x out=0x%04x f=%g\n", in, out, (double)f);
        return 1;
      }
    }
  }
  /* Special values: +-0, infinities, canonical NaN. */
  CHECK(fs_vk_f16_to_f32(0x0000) == 0.0f);
  CHECK(!signbit(fs_vk_f16_to_f32(0x0000)));
  CHECK(fs_vk_f16_to_f32(0x8000) == 0.0f);
  CHECK(signbit(fs_vk_f16_to_f32(0x8000)));
  CHECK(isinf(fs_vk_f16_to_f32(0x7c00)));
  CHECK(isinf(fs_vk_f16_to_f32(0xfc00)));
  CHECK(isnan(fs_vk_f16_to_f32(0x7e00)));
  CHECK(fs_vk_f32_to_f16(0.0f) == 0x0000);
  CHECK(fs_vk_f32_to_f16(-0.0f) == 0x8000);
  CHECK(fs_vk_f32_to_f16(INFINITY) == 0x7c00);
  CHECK(fs_vk_f32_to_f16(-INFINITY) == 0xfc00);
  CHECK(is_nan_f16(fs_vk_f32_to_f16(NAN)));
  /* Round-to-nearest-even ties: spacing above 1.0 is 2^-10. */
  {
    float tie_even = 1.0f + 0x1p-11f; /* halfway 1.0 / 1.0+2^-10 -> 1.0 */
    float tie_odd = 1.0f + 3.0f * 0x1p-11f; /* halfway -> even 0x3c02 */
    CHECK(fs_vk_f32_to_f16(tie_even) == 0x3c00);
    CHECK(fs_vk_f32_to_f16(tie_odd) == 0x3c02);
    CHECK(fs_vk_f32_to_f16(1.0f) == 0x3c00);
  }
  return 0;
}

static void naive_gemm_i8(const uint32_t *a, const uint32_t *b, int32_t *c,
                          uint32_t M, uint32_t N, uint32_t K_words) {
  uint32_t m, n, w;
  int lane;
  for (m = 0; m < M; m++) {
    for (n = 0; n < N; n++) {
      int64_t acc = 0;
      for (w = 0; w < K_words; w++) {
        for (lane = 0; lane < 4; lane++) {
          acc += (int64_t)fs_vk_unpack_i8(a[(size_t)m * K_words + w], lane) *
                 (int64_t)fs_vk_unpack_i8(b[(size_t)n * K_words + w], lane);
        }
      }
      c[(size_t)m * N + n] = (int32_t)acc;
    }
  }
}

static int test_gemm_i8(uint32_t M, uint32_t N, uint32_t K) {
  uint32_t K_words = K / 4u;
  size_t a_words = (size_t)M * K_words;
  size_t b_words = (size_t)N * K_words;
  size_t c_elems = (size_t)M * N;
  uint32_t *a = (uint32_t *)malloc(a_words * sizeof(uint32_t));
  uint32_t *b = (uint32_t *)malloc(b_words * sizeof(uint32_t));
  int32_t *got = (int32_t *)malloc(c_elems * sizeof(int32_t));
  int32_t *want = (int32_t *)malloc(c_elems * sizeof(int32_t));
  size_t i;
  int rc = 1;
  CHECK(a != NULL && b != NULL && got != NULL && want != NULL);
  for (i = 0; i < a_words; i++) a[i] = fs_vk_pack_i8x4(rng_i8(), rng_i8(), rng_i8(), rng_i8());
  for (i = 0; i < b_words; i++) b[i] = fs_vk_pack_i8x4(rng_i8(), rng_i8(), rng_i8(), rng_i8());
  fs_vk_ref_gemm_i8_packed(a, b, got, M, N, K_words);
  naive_gemm_i8(a, b, want, M, N, K_words);
  for (i = 0; i < c_elems; i++) {
    if (got[i] != want[i]) {
      fprintf(stderr, "FAIL gemm_i8 %ux%ux%u index %zu: got %d want %d\n", M, N, K, i, got[i], want[i]);
      goto done;
    }
  }
  rc = 0;
done:
  free(a);
  free(b);
  free(got);
  free(want);
  return rc;
}

static int test_gemm_f16(uint32_t M, uint32_t N, uint32_t K) {
  uint32_t K_vec4 = K / 4u;
  size_t a_elems = (size_t)M * K;
  size_t b_elems = (size_t)N * K;
  size_t c_elems = (size_t)M * N;
  uint16_t *a = (uint16_t *)malloc(a_elems * sizeof(uint16_t));
  uint16_t *b = (uint16_t *)malloc(b_elems * sizeof(uint16_t));
  float *got = (float *)malloc(c_elems * sizeof(float));
  float *want = (float *)malloc(c_elems * sizeof(float));
  size_t i;
  int rc = 1;
  CHECK(a != NULL && b != NULL && got != NULL && want != NULL);
  for (i = 0; i < a_elems; i++) {
    float v = (float)((int)(rng_next() % 17u) - 8) / 8.0f;
    a[i] = fs_vk_f32_to_f16(v);
  }
  for (i = 0; i < b_elems; i++) {
    float v = (float)((int)(rng_next() % 17u) - 8) / 8.0f;
    b[i] = fs_vk_f32_to_f16(v);
  }
  fs_vk_ref_gemm_f16(a, b, got, M, N, K_vec4);
  {
    uint32_t m, n, k;
    for (m = 0; m < M; m++) {
      for (n = 0; n < N; n++) {
        double acc = 0.0;
        for (k = 0; k < K; k++) {
          acc += (double)fs_vk_f16_to_f32(a[(size_t)m * K + k]) *
                 (double)fs_vk_f16_to_f32(b[(size_t)n * K + k]);
        }
        want[(size_t)m * N + n] = (float)acc;
      }
    }
  }
  for (i = 0; i < c_elems; i++) {
    double d = fabs((double)got[i] - (double)want[i]);
    if (d > 1e-6) {
      fprintf(stderr, "FAIL gemm_f16 %ux%ux%u index %zu: got %g want %g\n", M, N, K, i,
              (double)got[i], (double)want[i]);
      goto done;
    }
  }
  rc = 0;
done:
  free(a);
  free(b);
  free(got);
  free(want);
  return rc;
}

int main(void) {
  int rc = 0;
  rc |= test_blobs();
  rc |= test_pack_unpack();
  rc |= test_f16_roundtrip();
  rc |= test_gemm_i8(16u, 64u, 128u);
  rc |= test_gemm_i8(1u, 64u, 128u);
  rc |= test_gemm_f16(16u, 64u, 128u);
  rc |= test_gemm_f16(1u, 64u, 128u);
  if (rc != 0) {
    fprintf(stderr, "test_adreno663_spirv: FAIL\n");
    return 1;
  }
  printf("test_adreno663_spirv: PASS\n");
  return 0;
}
