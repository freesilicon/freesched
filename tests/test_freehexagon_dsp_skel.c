/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_freehexagon_dsp_skel.c - Hermetic host unit tests for the FreeHexagon
 * v73 HVX vlut32 DSP skeleton (scalar fallback path) and its shared ABI.
 *
 * Links src/freehexagon_vlut_skel.c directly and drives the exported
 * FastRPC-style entry points in-process.  GEMV results are checked
 * bit-exactly against an independent scalar oracle that decodes the
 * split-half packed layout one element at a time.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "freehexagon_dsp_abi.h"

int freehexagon_vlut_skel_invoke(uint32_t _sc, fh_remote_arg_t *_pra);
int freehexagon_vlut_skel_handle_invoke(uint64_t _h, uint32_t _sc,
                                        fh_remote_arg_t *_pra);
int skel_invoke(uint32_t _sc, fh_remote_arg_t *_pra);

static int g_failures = 0;

#define FH_CHECK(cond, msg)                                                  \
  do {                                                                       \
    if (!(cond)) {                                                           \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);          \
      g_failures++;                                                          \
    }                                                                        \
  } while (0)

static uint32_t fh_rand32(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x;
  return x;
}

static const int8_t k_codebook[16] = {-28, -20, -14, -8, -3, -1, 1, 2,
                                      5,   8,   12,  17, 23, 30, 37, 44};

static void fh_oracle_gemv(uint32_t batch, uint32_t rows, uint32_t cols,
                           const int8_t codebook[16], const uint8_t *packed,
                           const int8_t *act, int32_t *expected) {
  const uint32_t packed_row_bytes = cols / 2u;
  uint32_t b, r, c;
  for (b = 0u; b < batch; b++) {
    for (r = 0u; r < rows; r++) {
      const uint8_t *packed_row = packed + (size_t)r * packed_row_bytes;
      uint32_t acc = 0u;
      for (c = 0u; c < cols; c++) {
        uint32_t idx = fh_dsp_packed_index(packed_row, c);
        acc += (uint32_t)((int32_t)codebook[idx & 15u] *
                          (int32_t)act[(size_t)b * cols + c]);
      }
      expected[(size_t)b * rows + r] = (int32_t)acc;
    }
  }
}

static uint32_t fh_host_checksum(const int32_t *v, size_t n) {
  uint32_t cs = 0u;
  size_t i;
  for (i = 0u; i < n; i++) {
    uint32_t u = (uint32_t)v[i];
    cs ^= u;
    cs += u * 2654435761u;
  }
  return cs;
}

static int run_gemv(uint32_t batch, uint32_t rows, uint32_t cols,
                    uint32_t iters, const uint8_t *packed,
                    const int8_t *act, int32_t *out,
                    fh_dsp_vlut_receipt_t *receipt) {
  fh_dsp_vlut_desc_t desc;
  fh_remote_arg_t pra[5];
  memset(&desc, 0, sizeof(desc));
  desc.magic = FH_DSP_MAGIC;
  desc.batch = batch;
  desc.rows = rows;
  desc.cols = cols;
  desc.iters = iters;
  desc.use_hvx = 0u;
  memcpy(desc.codebook, k_codebook, sizeof(k_codebook));
  memset(receipt, 0, sizeof(*receipt));
  memset(pra, 0, sizeof(pra));
  pra[0].buf = &desc;
  pra[0].len = (uint32_t)sizeof(desc);
  pra[1].buf = (void *)packed;
  pra[1].len = (uint32_t)((size_t)rows * (cols / 2u));
  pra[2].buf = (void *)act;
  pra[2].len = (uint32_t)((size_t)batch * cols);
  pra[3].buf = out;
  pra[3].len = (uint32_t)((size_t)batch * rows * sizeof(int32_t));
  pra[4].buf = receipt;
  pra[4].len = (uint32_t)sizeof(*receipt);
  return freehexagon_vlut_skel_invoke(
      FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_VLUT4_GEMV, 3u, 2u), pra);
}

static void test_gemv_shape(uint32_t batch, uint32_t rows, uint32_t cols) {
  size_t packed_len = (size_t)rows * (cols / 2u);
  size_t act_len = (size_t)batch * cols;
  size_t out_len = (size_t)batch * rows;
  uint8_t *packed = (uint8_t *)malloc(packed_len);
  int8_t *act = (int8_t *)malloc(act_len);
  int32_t *out = (int32_t *)malloc(out_len * sizeof(int32_t));
  int32_t *expected = (int32_t *)malloc(out_len * sizeof(int32_t));
  fh_dsp_vlut_receipt_t receipt;
  uint32_t st = 0x46485633u;
  size_t i;
  int rc;
  FH_CHECK(packed != NULL && act != NULL && out != NULL && expected != NULL,
           "malloc");
  if (packed == NULL || act == NULL || out == NULL || expected == NULL) {
    free(packed); free(act); free(out); free(expected);
    return;
  }
  for (i = 0u; i < packed_len; i++) packed[i] = (uint8_t)(fh_rand32(&st) >> 24);
  for (i = 0u; i < act_len; i++) act[i] = (int8_t)(uint8_t)(fh_rand32(&st) >> 16);
  memset(out, 0, out_len * sizeof(int32_t));
  fh_oracle_gemv(batch, rows, cols, k_codebook, packed, act, expected);
  rc = run_gemv(batch, rows, cols, 2u, packed, act, out, &receipt);
  FH_CHECK(rc == 0, "gemv rc==0");
  FH_CHECK(receipt.magic == FH_DSP_MAGIC && receipt.status == 0,
           "receipt ok");
  FH_CHECK(memcmp(out, expected, out_len * sizeof(int32_t)) == 0,
           "gemv bit-exact vs oracle");
  FH_CHECK(receipt.checksum == fh_host_checksum(expected, out_len),
           "receipt checksum");
  free(packed); free(act); free(out); free(expected);
}

int main(void) {
  /* ABI sizes and offsets (mirrors the header static asserts). */
  FH_CHECK(sizeof(fh_dsp_ping_in_t) == 16u, "ping_in 16");
  FH_CHECK(sizeof(fh_dsp_ping_out_t) == 48u, "ping_out 48");
  FH_CHECK(sizeof(fh_dsp_vlut_desc_t) == 64u, "desc 64");
  FH_CHECK(sizeof(fh_dsp_vlut_receipt_t) == 48u, "receipt 48");
  FH_CHECK(sizeof(fh_dsp_hmx_probe_in_t) == 16u, "probe_in 16");
  FH_CHECK(sizeof(fh_dsp_hmx_probe_out_t) == 64u, "probe_out 64");
  FH_CHECK(offsetof(fh_dsp_vlut_desc_t, codebook) == 24u, "codebook @24");
  FH_CHECK(offsetof(fh_dsp_ping_out_t, pcycle_before) == 24u, "pcycle @24");

  /* Method 0: minimal ping + full ping + rejection paths. */
  {
    fh_dsp_ping_in_t in;
    fh_dsp_ping_out_t out;
    fh_remote_arg_t pra[2];
    memset(&in, 0, sizeof(in));
    in.magic = FH_DSP_MAGIC;
    in.probe_hvx_lock = 0u;
    memset(&out, 0, sizeof(out));
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &in; pra[0].len = (uint32_t)sizeof(in);
    pra[1].buf = &out; pra[1].len = (uint32_t)sizeof(out);
    FH_CHECK(freehexagon_vlut_skel_invoke(
                 FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_PING, 1u, 1u), pra) == 0,
             "minimal ping rc");
    FH_CHECK(out.magic == FH_DSP_MAGIC && out.abi_version == FH_DSP_ABI_VERSION,
             "minimal ping out");
    in.probe_hvx_lock = 1u;
    memset(&out, 0, sizeof(out));
    FH_CHECK(freehexagon_vlut_skel_invoke(
                 FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_PING, 1u, 1u), pra) == 0,
             "full ping rc");
    FH_CHECK(out.magic == FH_DSP_MAGIC, "full ping magic");
    in.magic = 0u;
    FH_CHECK(freehexagon_vlut_skel_invoke(
                 FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_PING, 1u, 1u), pra) != 0,
             "bad magic rejected");
    in.magic = FH_DSP_MAGIC;
    pra[0].len = 4u;
    FH_CHECK(freehexagon_vlut_skel_invoke(
                 FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_PING, 1u, 1u), pra) != 0,
             "short buffer rejected");
    pra[0].len = (uint32_t)sizeof(in);
    FH_CHECK(skel_invoke(FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_PING, 1u, 1u),
                         pra) == 0,
             "skel_invoke alias");
  }

  /* Method 1: GEMV shapes. */
  test_gemv_shape(1u, 256u, 256u);
  test_gemv_shape(1u, 512u, 512u);
  test_gemv_shape(4u, 128u, 512u);
  test_gemv_shape(16u, 64u, 256u);

  /* Dual-HTP 2-shard row split/merge equivalence. */
  {
    const uint32_t batch = 2u, rows = 256u, cols = 256u, half = 128u;
    size_t packed_len = (size_t)rows * (cols / 2u);
    size_t act_len = (size_t)batch * cols;
    size_t out_len = (size_t)batch * rows;
    uint8_t *packed = (uint8_t *)malloc(packed_len);
    int8_t *act = (int8_t *)malloc(act_len);
    int32_t *full = (int32_t *)malloc(out_len * sizeof(int32_t));
    int32_t *merged = (int32_t *)malloc(out_len * sizeof(int32_t));
    fh_dsp_vlut_receipt_t r0, r1, rf;
    uint32_t st = 0x1234u;
    size_t i;
    uint32_t b, r;
    FH_CHECK(packed != NULL && act != NULL && full != NULL && merged != NULL,
             "shard malloc");
    if (packed != NULL && act != NULL && full != NULL && merged != NULL) {
      for (i = 0u; i < packed_len; i++) packed[i] = (uint8_t)(fh_rand32(&st) >> 24);
      for (i = 0u; i < act_len; i++) act[i] = (int8_t)(uint8_t)(fh_rand32(&st) >> 16);
      FH_CHECK(run_gemv(batch, rows, cols, 1u, packed, act, full, &rf) == 0,
               "full gemv");
      /* Shard outputs are batch-major per shard; merge row-wise. */
      {
        int32_t *s0 = (int32_t *)malloc((size_t)batch * half * sizeof(int32_t));
        int32_t *s1 = (int32_t *)malloc((size_t)batch * half * sizeof(int32_t));
        FH_CHECK(s0 != NULL && s1 != NULL, "shard bufs");
        if (s0 != NULL && s1 != NULL) {
          FH_CHECK(run_gemv(batch, half, cols, 1u, packed, act, s0, &r0) == 0,
                   "shard0");
          FH_CHECK(run_gemv(batch, half, cols, 1u,
                            packed + (size_t)half * (cols / 2u), act, s1,
                            &r1) == 0,
                   "shard1");
          for (b = 0u; b < batch; b++) {
            for (r = 0u; r < half; r++) {
              merged[(size_t)b * rows + r] = s0[(size_t)b * half + r];
              merged[(size_t)b * rows + half + r] = s1[(size_t)b * half + r];
            }
          }
          FH_CHECK(memcmp(full, merged, out_len * sizeof(int32_t)) == 0,
                   "2-shard merge == full oracle");
        }
        free(s0); free(s1);
      }
    }
    free(packed); free(act); free(full); free(merged);
  }

  /* Method 1 error receipts: invalid cols, truncated buffer, iters=0. */
  {
    uint8_t packed[128];
    int8_t act[256];
    int32_t out[8];
    fh_dsp_vlut_receipt_t receipt;
    memset(packed, 0, sizeof(packed));
    memset(act, 0, sizeof(act));
    FH_CHECK(run_gemv(1u, 8u, 128u, 1u, packed, act, out, &receipt) != 0,
             "invalid cols rejected");
    FH_CHECK(run_gemv(1u, 8u, 256u, 0u, packed, act, out, &receipt) != 0,
             "iters=0 rejected");
    {
      fh_dsp_vlut_desc_t desc;
      fh_remote_arg_t pra[5];
      memset(&desc, 0, sizeof(desc));
      desc.magic = FH_DSP_MAGIC;
      desc.batch = 1u; desc.rows = 8u; desc.cols = 256u; desc.iters = 1u;
      memcpy(desc.codebook, k_codebook, sizeof(k_codebook));
      memset(pra, 0, sizeof(pra));
      pra[0].buf = &desc; pra[0].len = (uint32_t)sizeof(desc);
      pra[1].buf = packed; pra[1].len = 8u; /* truncated */
      pra[2].buf = act; pra[2].len = (uint32_t)sizeof(act);
      pra[3].buf = out; pra[3].len = (uint32_t)sizeof(out);
      pra[4].buf = &receipt; pra[4].len = (uint32_t)sizeof(receipt);
      FH_CHECK(freehexagon_vlut_skel_invoke(
                   FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_VLUT4_GEMV, 3u, 2u),
                   pra) != 0,
               "truncated buffer rejected");
    }
  }

  /* Method 2: VTCM/capability probe. */
  {
    fh_dsp_hmx_probe_in_t in;
    fh_dsp_hmx_probe_out_t out;
    fh_remote_arg_t pra[2];
    memset(&in, 0, sizeof(in));
    in.magic = FH_DSP_MAGIC;
    memset(&out, 0, sizeof(out));
    memset(pra, 0, sizeof(pra));
    pra[0].buf = &in; pra[0].len = (uint32_t)sizeof(in);
    pra[1].buf = &out; pra[1].len = (uint32_t)sizeof(out);
    FH_CHECK(freehexagon_vlut_skel_invoke(
                 FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_HMX_PROBE, 1u, 1u),
                 pra) == 0,
             "probe rc==0");
    FH_CHECK(out.magic == FH_DSP_MAGIC && out.abi_version == FH_DSP_ABI_VERSION,
             "probe magic/version");
  }

  /* Multi-domain handle lifecycle + unknown method. */
  {
    fh_remote_arg_t pra[3];
    uint64_t h = 0u;
    memset(pra, 0, sizeof(pra));
    /* open writes the handle into pra[2] storage directly. */
    FH_CHECK(freehexagon_vlut_skel_handle_invoke(0u, 0x00020001u, pra) == 0,
             "handle open rc");
    memcpy(&h, &pra[2], sizeof(h));
    FH_CHECK(h == 1u, "handle open h==1");
    {
      fh_dsp_ping_in_t in;
      fh_dsp_ping_out_t out;
      fh_remote_arg_t pp[2];
      memset(&in, 0, sizeof(in));
      in.magic = FH_DSP_MAGIC;
      memset(pp, 0, sizeof(pp));
      pp[0].buf = &in; pp[0].len = (uint32_t)sizeof(in);
      pp[1].buf = &out; pp[1].len = (uint32_t)sizeof(out);
      FH_CHECK(freehexagon_vlut_skel_handle_invoke(
                   1u, FH_REMOTE_SCALARS_MAKE(FH_DSP_METHOD_PING, 1u, 1u),
                   pp) == 0,
               "handle user invoke");
    }
    FH_CHECK(freehexagon_vlut_skel_handle_invoke(0u, 0x01000010u, pra) == 0,
             "handle close rc");
    FH_CHECK(freehexagon_vlut_skel_invoke(
                 FH_REMOTE_SCALARS_MAKE(7u, 1u, 1u), pra) ==
                 FH_AEE_EUNSUPPORTED,
             "unknown method unsupported");
  }

  if (g_failures != 0) {
    fprintf(stderr, "test_freehexagon_dsp_skel: %d failure(s)\n", g_failures);
    return 1;
  }
  printf("test_freehexagon_dsp_skel: PASS\n");
  return 0;
}
