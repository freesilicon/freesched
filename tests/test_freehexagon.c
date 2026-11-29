/*
 * Host test suite: FreeHexagon session scaffold + HVX vlut simulator.
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#define _POSIX_C_SOURCE 200809L

#include "freehexagon.h"
#include "freehexagon_vlut.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(fh_passport_t) == 60u, "passport v1 layout");
_Static_assert(FH_PROFILE_QCOM_IQ9075_VALUE == 4u, "IQ-9075 profile value");
_Static_assert(FH_QCOM_IQ9075_RAM_BYTES == 36000000000ULL, "36 GB ECC");
_Static_assert(FH_HVX_VECTOR_BYTES == 128u, "HVX 128B");

static int g_fail = 0;
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      g_fail++;                                                           \
      return;                                                             \
    }                                                                     \
  } while (0)

/* ---------- session ---------- */
static void test_session(void) {
  fh_probe_t pr;
  CHECK(fh_probe(1, NULL) == FS_ERR_INVALID_ARG);
  CHECK(fh_probe(1, &pr) == FS_OK);
  CHECK(pr.htp_count == 2u && pr.is_mock == 1);
  CHECK(pr.unified_ram_bytes == 36000000000ULL);
  CHECK(strcmp(pr.htps[0].name, "CDSP0") == 0 && strcmp(pr.htps[1].name, "CDSP1") == 0);
  CHECK(pr.htps[0].hvx_vector_bytes == 128u);
  CHECK((pr.htps[0].caps & FH_CAP_UNSIGNED_PD) != 0u);
  CHECK(strcmp(fh_pd_name(FH_PD_UNSIGNED), "UNSIGNED_PD") == 0);

  fh_session_t *s = NULL;
  fh_session_config_t bad = fh_session_config_default();
  bad.pd_type = (fh_pd_type_t)9;
  CHECK(fh_session_create(&bad, &s) == FS_ERR_INVALID_ARG && s == NULL);
  bad = fh_session_config_default();
  bad.queue_depth = FH_MAX_QUEUE_DEPTH + 1u;
  CHECK(fh_session_create(&bad, &s) == FS_ERR_INVALID_ARG);
  bad = fh_session_config_default();
  bad.enable_mask = 0x10u;
  CHECK(fh_session_create(&bad, &s) == FS_ERR_INVALID_ARG);

  fh_session_config_t cfg = fh_session_config_default();
  cfg.queue_depth = 2u;
  CHECK(fh_session_create(&cfg, &s) == FS_OK && fh_session_is_mock(s) == 1);

  /* Buffer registry: dup, misalign, bad args, find/unregister. */
  _Alignas(128) static uint8_t mem[512];
  fh_buf_reg_t reg;
  CHECK(fh_session_register_buf(s, -2, mem, 128, 128, FH_HTP_ANY, &reg) == FS_ERR_INVALID_ARG);
  CHECK(fh_session_register_buf(s, -1, mem + 1, 128, 128, FH_HTP_ANY, &reg) ==
        FS_ERR_INVALID_ARG);
  CHECK(fh_session_register_buf(s, -1, mem, 0, 128, FH_HTP_ANY, &reg) == FS_ERR_INVALID_ARG);
  CHECK(fh_session_register_buf(s, 7, mem, 256, 128, FH_HTP_CDSP0, &reg) == FS_OK);
  CHECK(reg.reg_id != 0u);
  fh_buf_reg_t dup;
  CHECK(fh_session_register_buf(s, 7, mem, 256, 128, FH_HTP_CDSP1, &dup) == FS_ERR_OWNERSHIP);
  fh_buf_reg_t found;
  CHECK(fh_session_find_buf(s, reg.reg_id, &found) == FS_OK && found.dmabuf_fd == 7);
  CHECK(fh_session_unregister_buf(s, 9999u) == FS_ERR_NOT_FOUND);
  CHECK(fh_session_unregister_buf(s, reg.reg_id) == FS_OK);
  CHECK(fh_session_find_buf(s, reg.reg_id, &found) == FS_ERR_NOT_FOUND);

  /* Queue: fill -> BUSY, drain executes FIFO via default NOP path. */
  fh_job_t j1 = {0, FH_JOB_NOP, FH_HTP_ANY, NULL, FH_JOB_QUEUED, FS_OK, 0};
  fh_job_t j2 = j1, j3 = j1;
  CHECK(fh_session_submit(s, &j1) == FS_OK && j1.job_id != 0u);
  CHECK(fh_session_submit(s, &j2) == FS_OK);
  CHECK(fh_session_submit(s, &j3) == FS_ERR_BUSY);
  uint32_t pend = 0, execd = 0;
  CHECK(fh_session_pending(s, &pend) == FS_OK && pend == 2u);
  CHECK(fh_session_drain(s, &execd) == FS_OK && execd == 2u);
  fh_telemetry_t tel;
  CHECK(fh_session_telemetry(s, &tel) == FS_OK);
  CHECK(tel.submitted == 2u && tel.completed == 2u && tel.queue_full_rejects == 1u);
  CHECK(tel.per_htp_completed[0] + tel.per_htp_completed[1] == 2u);

  /* VLUT job without backend -> unsupported; with mock backend -> runs. */
  fh_vlut_gemv_job_t gj;
  memset(&gj, 0, sizeof(gj));
  fh_job_t vj = {0, FH_JOB_VLUT_GEMV, FH_HTP_CDSP1, &gj, FH_JOB_QUEUED, FS_OK, 0};
  CHECK(fh_session_submit_sync(s, &vj) == FS_ERR_UNSUPPORTED);
  CHECK(vj.state == FH_JOB_ERROR && vj.target == FH_HTP_CDSP1);
  fh_backend_ops_t ops;
  CHECK(fh_vlut_mock_backend(&ops) == FS_OK);
  CHECK(fh_session_set_backend(s, &ops) == FS_OK);
  fh_session_destroy(s);
  fh_session_destroy(NULL);

  /* Disabled engine: targeted submit fails on drain, ANY reroutes. */
  cfg = fh_session_config_default();
  cfg.enable_mask = 1u; /* CDSP0 only */
  CHECK(fh_session_create(&cfg, &s) == FS_OK);
  fh_job_t dj = {0, FH_JOB_NOP, FH_HTP_CDSP1, NULL, FH_JOB_QUEUED, FS_OK, 0};
  CHECK(fh_session_submit_sync(s, &dj) == FS_ERR_DEVICE);
  fh_job_t aj = {0, FH_JOB_NOP, FH_HTP_ANY, NULL, FH_JOB_QUEUED, FS_OK, 0};
  CHECK(fh_session_submit_sync(s, &aj) == FS_OK && aj.target == FH_HTP_CDSP0);
  fh_session_destroy(s);

  uint32_t b[2], e[2];
  fh_shard_rows(7u, b, e);
  CHECK(b[0] == 0u && e[0] == 4u && b[1] == 4u && e[1] == 7u);
  fh_shard_rows(0u, b, e);
  CHECK(e[0] == 0u && e[1] == 0u);
  fh_shard_rows(0xFFFFFFFFu, b, e);
  CHECK(b[0] == 0u && b[1] == 2147483648u && e[0] == 2147483648u && e[1] == 0xFFFFFFFFu);
  printf("[PASS] session scaffold\n");
}

/* ---------- scalar formats & packing ---------- */
static void test_formats(void) {
  CHECK(fh_f16_to_f32(0x3C00u) == 1.0f);
  CHECK(fh_f16_to_f32(0xBC00u) == -1.0f);
  CHECK(fh_f16_to_f32(0x0001u) == 0x1p-24f); /* smallest subnormal */
  CHECK(fh_f16_to_f32(0x7BFFu) == 65504.0f);
  CHECK(fh_f16_to_f32(0x8000u) == 0.0f && signbit(fh_f16_to_f32(0x8000u)));
  CHECK(isinf(fh_f16_to_f32(0x7C00u)));
  for (uint32_t h = 0; h < 65536u; h++) {
    if (((h >> 10) & 0x1Fu) == 0x1Fu && (h & 0x3FFu)) continue; /* NaN: payload may quiet */
    CHECK(fh_f32_to_f16(fh_f16_to_f32((uint16_t)h)) == (uint16_t)h);
  }
  CHECK(fh_e8m0_to_f32(0u) == 0.0f);
  CHECK(fh_e8m0_to_f32(127u) == 1.0f);
  CHECK(fh_e8m0_to_f32(128u) == 2.0f);
  CHECK(fh_e8m0_to_f32(1u) == 0x1p-126f);
  int32_t q = 0;
  CHECK(fh_passport_quantize_float(2.5f, 1.0f, 0, 0, &q) == FS_OK && q == 2); /* RNE */
  CHECK(fh_passport_quantize_float(3.5f, 1.0f, 0, 0, &q) == FS_OK && q == 4);
  CHECK(fh_passport_quantize_float(-2.5f, 1.0f, 0, 1, &q) == FS_OK && q == -3); /* half away */
  CHECK(fh_passport_quantize_float(-2.9f, 1.0f, 0, 2, &q) == FS_OK && q == -2); /* trunc */
  CHECK(fh_passport_quantize_float(1e30f, 1.0f, 0, 0, &q) == FS_OK && q == 7); /* clamp */
  CHECK(fh_passport_quantize_float(1.0f, 0.0f, 0, 0, &q) == FS_ERR_INVALID_ARG);
  CHECK(fh_passport_quantize_float(NAN, 1.0f, 0, 0, &q) == FS_ERR_INVALID_ARG);

  uint64_t rng = 0x1234567ull;
  for (uint32_t t = 0; t < 300u; t++) {
    uint32_t n = 1u + (uint32_t)(fh_rng_next(&rng) % 300u);
    fh_lut_nibble_order_t ord = (fh_lut_nibble_order_t)(t % 3u);
    uint8_t idx[300], packed[320], back[300];
    for (uint32_t i = 0; i < n; i++) idx[i] = (uint8_t)(fh_rng_next(&rng) & 15u);
    size_t need = fh_packed4_plane_bytes(n, ord);
    CHECK(fh_pack4(idx, n, ord, packed, sizeof(packed)) == FS_OK);
    CHECK(fh_unpack4(packed, need, n, ord, back) == FS_OK);
    CHECK(memcmp(idx, back, n) == 0);
    CHECK(fh_pack4(idx, n, ord, packed, need - 1u) == FS_ERR_INVALID_ARG);
  }
  printf("[PASS] fp16/e8m0/quantize/packing\n");
}

/* ---------- passport & golden ---------- */
static void test_passport(void) {
  fh_passport_t d;
  CHECK(fh_passport_default(&d) == FS_OK && fh_passport_validate(&d) == FS_OK);
  fh_passport_t v = d;
  v.version = 2u;
  CHECK(fh_passport_validate(&v) != FS_OK);
  v = d; v.block_size = 24u;
  CHECK(fh_passport_validate(&v) != FS_OK);
  v = d; v.scale_element_bytes = 1u;
  CHECK(fh_passport_validate(&v) != FS_OK);
  v = d; v.reserved[2] = 1u;
  CHECK(fh_passport_validate(&v) != FS_OK);
  v = d; v.data_align_bytes = 24u;
  CHECK(fh_passport_validate(&v) != FS_OK);
  v = d; v.data_align_bytes = 256u;
  CHECK(fh_passport_validate(&v) != FS_OK);
  v = d; v.num_elements = 0u;
  CHECK(fh_passport_validate(&v) != FS_OK);
  size_t bytes = 0;
  CHECK(fh_passport_payload_bytes(&d, &bytes) == FS_OK && bytes == 18u); /* 1 blk: 2+16 */
  /* Maximal num_elements: 32-bit (num+block-1) once wrapped to 0
   * bytes; the fixed 64-bit accounting is nblk*2 + ceil(n/2). */
  {
    fh_passport_t big = d;
    big.num_elements = 0xFFFFFFFFu;
    big.block_size = 8u;
    bytes = 0;
    CHECK(fh_passport_payload_bytes(&big, &bytes) == FS_OK);
    CHECK(bytes == (size_t)3221225472ULL);
  }

  uint32_t np = 0, nf = 0, nc = 0;
  CHECK(fh_golden_verify(&np, &nf) == FS_OK && nf == 0u);
  const fh_golden_case_t *cs = fh_golden_cases(&nc);
  CHECK(np == nc && nc >= 10u);
  /* Independent oracle for case 0: scale 1.0, values 0..7, act 1. */
  float dq[64];
  int32_t dot = -777;
  CHECK(fh_passport_dot(&cs[0].desc, cs[0].payload, cs[0].payload_len, cs[0].act, &dot, dq) ==
        FS_OK);
  int32_t naive = 0;
  for (int i = 0; i < 8; i++) {
    CHECK(dq[i] == (float)i);
    naive += i * 1;
  }
  CHECK(dot == naive && dot == 28);
  /* NaN FP16 scale rejected before any write. */
  static const uint8_t nan_pl[] = {0x00, 0x7E, 0x10, 0x32, 0x54, 0x76};
  fh_passport_t nd = cs[0].desc;
  dot = -777;
  dq[0] = 12345.0f;
  CHECK(fh_passport_dot(&nd, nan_pl, sizeof(nan_pl), cs[0].act, &dot, dq) == FS_ERR_INVALID_ARG);
  CHECK(dot == -777 && dq[0] == 12345.0f);
  CHECK(fh_passport_dot(&nd, nan_pl, 3u, cs[0].act, &dot, dq) == FS_ERR_INVALID_ARG);
  printf("[PASS] passport + golden (%u cases)\n", nc);
}

/* ---------- GEMV known answers + sharded session run ---------- */
static void make_cb_seq(fh_codebook_t *cb) { /* entries idx-8 as fp32 */
  memset(cb, 0, sizeof(*cb));
  cb->kind = FH_CB_FP32;
  for (int i = 0; i < 16; i++) cb->e.f32[i] = (float)i - 8.0f;
}

static void test_gemv_known(void) {
  fh_codebook_t cb;
  make_cb_seq(&cb);
  enum { R = 3, K = 37 };
  uint8_t idx[R * K], packed[R * 32];
  float act[K], scales[R * 2], zps[R * 2];
  for (int i = 0; i < R * K; i++) idx[i] = 9u; /* value 1 */
  for (int r = 0; r < R; r++)
    CHECK(fh_pack4(idx + r * K, K, FH_LUT_NIBBLE_LOW_FIRST, packed + r * 19, 19) == FS_OK);
  for (int k = 0; k < K; k++) act[k] = 2.0f;
  for (int i = 0; i < R * 2; i++) {
    scales[i] = 1.0f;
    zps[i] = 0.0f;
  }
  fh_vlut_gemv_desc_t d;
  memset(&d, 0, sizeof(d));
  d.rows = R; d.cols = K; d.group_size = 32; d.order = FH_LUT_NIBBLE_LOW_FIRST;
  d.cb = &cb; d.packed = packed; d.packed_len = 19u * R; d.row_stride_bytes = 19;
  d.scales = scales; d.act_f32 = act;
  float o_ref[R], o_hvx[R];
  CHECK(fh_vlut_gemv_ref(&d, o_ref) == FS_OK);
  CHECK(fh_vlut_gemv_hvx(&d, o_hvx) == FS_OK);
  for (int r = 0; r < R; r++) CHECK(o_ref[r] == 74.0f && o_hvx[r] == 74.0f);
  /* affine: w = 2*(1 - 0.5)=1 -> same result */
  d.affine = 1;
  d.zero_points = zps;
  for (int i = 0; i < R * 2; i++) {
    scales[i] = 2.0f;
    zps[i] = 0.5f;
  }
  CHECK(fh_vlut_gemv_hvx(&d, o_hvx) == FS_OK);
  for (int r = 0; r < R; r++) CHECK(o_hvx[r] == 74.0f);
  /* dequant rows bit-identical */
  float dr[K], dh[K];
  CHECK(fh_vlut_dequant_row_ref(&d, 1, dr) == FS_OK);
  CHECK(fh_vlut_dequant_row_hvx(&d, 1, dh) == FS_OK);
  CHECK(memcmp(dr, dh, sizeof(dr)) == 0);
  /* fail-closed on NaN activation / Inf scale / short packed */
  float sentinel[R] = {9.0f, 9.0f, 9.0f};
  act[3] = NAN;
  CHECK(fh_vlut_gemv_hvx(&d, sentinel) == FS_ERR_INVALID_ARG && sentinel[0] == 9.0f);
  act[3] = 2.0f;
  scales[0] = INFINITY;
  CHECK(fh_vlut_gemv_ref(&d, sentinel) == FS_ERR_INVALID_ARG && sentinel[0] == 9.0f);
  scales[0] = 2.0f;
  fh_vlut_gemv_desc_t short_d = d;
  short_d.packed_len = 4u;
  CHECK(fh_vlut_gemv_hvx(&short_d, sentinel) == FS_ERR_INVALID_ARG && sentinel[0] == 9.0f);
  /* integer path */
  fh_codebook_t icb;
  memset(&icb, 0, sizeof(icb));
  icb.kind = FH_CB_INT8;
  for (int i = 0; i < 16; i++) icb.e.i8[i] = (int8_t)(i - 8);
  int8_t iact[K];
  for (int k = 0; k < K; k++) iact[k] = 3;
  fh_vlut_gemv_desc_t id_ = d;
  id_.cb = &icb; id_.act_i8 = iact; id_.act_f32 = NULL; id_.scales = NULL; id_.affine = 0;
  int32_t io1[R], io2[R];
  int sat = -1;
  CHECK(fh_ilut_dot_ref(&id_, io1, &sat) == FS_OK && sat == 0);
  CHECK(fh_ilut_dot_hvx(&id_, io2, NULL) == FS_OK);
  for (int r = 0; r < R; r++) CHECK(io1[r] == 37 * 3 && io2[r] == io1[r]); /* cb[9]=1 */

  /* Dual-HTP sharded execution through the session equals the oracle. */
  fh_session_t *s = NULL;
  fh_session_config_t cfg = fh_session_config_default();
  CHECK(fh_session_create(&cfg, &s) == FS_OK);
  fh_backend_ops_t ops;
  CHECK(fh_vlut_mock_backend(&ops) == FS_OK);
  CHECK(fh_session_set_backend(s, &ops) == FS_OK);
  uint32_t b[2], e[2];
  fh_shard_rows(R, b, e);
  float sharded[R] = {0, 0, 0};
  for (int h = 0; h < 2; h++) {
    if (e[h] <= b[h]) continue;
    fh_vlut_gemv_job_t gj;
    memset(&gj, 0, sizeof(gj));
    gj.desc = d;
    gj.desc.rows = e[h] - b[h];
    gj.desc.packed = packed + 19u * b[h];
    gj.desc.scales = scales + 2u * b[h];
    gj.desc.zero_points = zps + 2u * b[h];
    gj.out = sharded + b[h];
    fh_job_t job = {0, FH_JOB_VLUT_GEMV, (fh_htp_id_t)h, &gj, FH_JOB_QUEUED, FS_OK, 0};
    /* gj must outlive drain: submit_sync executes before returning. */
    CHECK(fh_session_submit_sync(s, &job) == FS_OK);
    CHECK(job.state == FH_JOB_DONE && job.target == (fh_htp_id_t)h);
  }
  fh_telemetry_t tel;
  CHECK(fh_session_telemetry(s, &tel) == FS_OK);
  CHECK(tel.per_htp_completed[0] == 1u && tel.per_htp_completed[1] == 1u);
  CHECK(fh_vlut_gemv_ref(&d, o_ref) == FS_OK);
  CHECK(memcmp(sharded, o_ref, sizeof(o_ref)) == 0);
  fh_session_destroy(s);
  printf("[PASS] gemv known answers + dual-HTP sharding\n");
}

/* ---------- randomized property fuzz (HVX sim vs scalar oracle) ---------- */
static void test_fuzz(void) {
  uint64_t rng = 0xC0FFEE123456789ull;
  static const uint32_t col_choices[] = {1, 5, 7, 8, 31, 32, 33, 63, 64, 100, 255, 256, 257, 300};
  static const uint32_t grp_choices[] = {8, 16, 32, 64, 128, 256};
  uint32_t iters = 50000u;
  for (uint32_t t = 0; t < iters; t++) {
    uint32_t rows = 1u + (uint32_t)(fh_rng_next(&rng) % 4u);
    uint32_t cols = col_choices[fh_rng_next(&rng) % 14u];
    uint32_t grp = grp_choices[fh_rng_next(&rng) % 6u];
    fh_lut_nibble_order_t ord = (fh_lut_nibble_order_t)(fh_rng_next(&rng) % 3u);
    int kind = (int)(fh_rng_next(&rng) % 3u);
    int affine = (int)(fh_rng_next(&rng) & 1u);
    uint32_t ngroups = ((cols + grp - 1u) / grp) * rows;
    fh_codebook_t cb;
    memset(&cb, 0, sizeof(cb));
    cb.kind = (fh_cb_kind_t)kind;
    for (int i = 0; i < 16; i++) {
      float v = fh_rng_range(&rng, -2.0f, 2.0f);
      if (kind == FH_CB_FP16) cb.e.f16[i] = fh_f32_to_f16(v);
      else if (kind == FH_CB_FP32) cb.e.f32[i] = v;
      else cb.e.i8[i] = (int8_t)(fh_rng_next(&rng) % 255u) - 127;
    }
    size_t rb = fh_packed4_plane_bytes(cols, ord);
    uint8_t *packed = (uint8_t *)malloc(rb * rows);
    uint8_t *idx = (uint8_t *)malloc(cols);
    float *act = (float *)malloc(cols * sizeof(float));
    int8_t *iact = (int8_t *)malloc(cols);
    float *scales = (float *)malloc(ngroups * sizeof(float));
    float *zps = (float *)malloc(ngroups * sizeof(float));
    float *o1 = (float *)malloc(rows * sizeof(float));
    float *o2 = (float *)malloc(rows * sizeof(float));
    CHECK(packed && idx && act && iact && scales && zps && o1 && o2);
    for (uint32_t r = 0; r < rows; r++) {
      for (uint32_t k = 0; k < cols; k++) idx[k] = (uint8_t)(fh_rng_next(&rng) & 15u);
      CHECK(fh_pack4(idx, cols, ord, packed + rb * r, rb) == FS_OK);
    }
    for (uint32_t k = 0; k < cols; k++) {
      act[k] = fh_rng_range(&rng, -1.5f, 1.5f);
      iact[k] = (int8_t)(fh_rng_next(&rng) % 255u) - 127;
    }
    for (uint32_t g = 0; g < ngroups; g++) {
      scales[g] = fh_rng_range(&rng, -1.0f, 1.0f);
      zps[g] = fh_rng_range(&rng, -1.0f, 1.0f);
    }
    fh_vlut_gemv_desc_t d;
    memset(&d, 0, sizeof(d));
    d.rows = rows; d.cols = cols; d.group_size = grp; d.order = ord; d.affine = affine;
    d.cb = &cb; d.packed = packed; d.packed_len = rb * rows;
    d.scales = scales; d.zero_points = zps; d.act_f32 = act; d.act_i8 = iact;
    if (kind == FH_CB_INT8) {
      int32_t io1[4], io2[4];
      CHECK(fh_ilut_dot_ref(&d, io1, NULL) == FS_OK);
      CHECK(fh_ilut_dot_hvx(&d, io2, NULL) == FS_OK);
      CHECK(memcmp(io1, io2, rows * sizeof(int32_t)) == 0);
      /* independent naive integer oracle */
      for (uint32_t r = 0; r < rows; r++) {
        int64_t naive = 0;
        for (uint32_t k = 0; k < cols; k++)
          naive += (int64_t)cb.e.i8[fh_packed4_at(packed + rb * r, cols, ord, k)] *
                   (int64_t)iact[k];
        CHECK((int64_t)io1[r] == naive);
      }
    } else {
      CHECK(fh_vlut_gemv_ref(&d, o1) == FS_OK);
      CHECK(fh_vlut_gemv_hvx(&d, o2) == FS_OK);
      CHECK(memcmp(o1, o2, rows * sizeof(float)) == 0); /* bit-exact */
      for (uint32_t r = 0; r < rows; r++) CHECK(fh_f32_is_finite(o1[r]));
    }
    free(packed); free(idx); free(act); free(iact);
    free(scales); free(zps); free(o1); free(o2);
    if (g_fail) return;
  }
  printf("[PASS] fuzz: %u randomized GEMV/ilut cases bit-exact\n", iters);
}

/* ---------- IQ4-style non-uniform codebook vs naive oracle ---------- */
static void test_iq4_style(void) {
  /* Non-uniform symmetric 16-entry codebook (IQ4_XS-style shape). */
  static const float vals[16] = {-1.0f, -0.7f, -0.5f, -0.35f, -0.25f, -0.15f, -0.08f, -0.02f,
                                 0.02f, 0.08f, 0.15f, 0.25f, 0.35f, 0.5f, 0.7f, 1.0f};
  fh_codebook_t cb;
  memset(&cb, 0, sizeof(cb));
  cb.kind = FH_CB_FP16;
  for (int i = 0; i < 16; i++) cb.e.f16[i] = fh_f32_to_f16(vals[i]);
  enum { K = 256 }; /* one IQ4-style block of 256 elements */
  uint64_t rng = 42u;
  uint8_t idx[K], packed[128];
  float act[K];
  for (int k = 0; k < K; k++) {
    idx[k] = (uint8_t)(fh_rng_next(&rng) & 15u);
    act[k] = fh_rng_range(&rng, -1.0f, 1.0f);
  }
  CHECK(fh_pack4(idx, K, FH_LUT_NIBBLE_LOW_FIRST, packed, sizeof(packed)) == FS_OK);
  float scale = 0.5f;
  fh_vlut_gemv_desc_t d;
  memset(&d, 0, sizeof(d));
  d.rows = 1; d.cols = K; d.group_size = 256; d.cb = &cb;
  d.packed = packed; d.packed_len = sizeof(packed); d.scales = &scale; d.act_f32 = act;
  float o = 0.0f;
  CHECK(fh_vlut_gemv_hvx(&d, &o) == FS_OK);
  double naive = 0.0;
  for (int k = 0; k < K; k++)
    naive += (double)(0.5f * fh_f16_to_f32(cb.e.f16[idx[k]])) * (double)act[k];
  CHECK(fabs((double)o - naive) <= 1e-4);
  /* nearest-index roundtrip recovers exact dequant values */
  for (uint32_t i = 0; i < 16u; i++) {
    uint8_t got = 99u;
    float w = 0.5f * fh_f16_to_f32(cb.e.f16[i]);
    CHECK(fh_vlut_nearest_index(&cb, w, 0.5f, 0.0f, FH_LUT_ROUND_RNE, &got) == FS_OK);
    CHECK(got == (uint8_t)i);
  }
  printf("[PASS] IQ4-style codebook + nearest-index\n");
}

/* Adversarial edge dims + malformed descriptors must fail closed
 * without writing outputs or reading out of bounds (run under
 * ASan/UBSan: any OOB here aborts the suite). */
static void test_adversarial(void) {
  fh_codebook_t cb;
  memset(&cb, 0, sizeof(cb));
  cb.kind = FH_CB_FP32;
  for (int i = 0; i < 16; i++) cb.e.f32[i] = (float)i - 8.0f;
  uint8_t packed[128];
  memset(packed, 0, sizeof(packed));
  float act[256], scales[4];
  for (int i = 0; i < 256; i++) act[i] = 1.0f;
  for (int i = 0; i < 4; i++) scales[i] = 1.0f;
  float sentinel[2] = {9.0f, 9.0f};
  fh_vlut_gemv_desc_t d;
  memset(&d, 0, sizeof(d));
  d.rows = 1; d.cols = 256; d.group_size = 256; d.cb = &cb;
  d.packed = packed; d.packed_len = sizeof(packed);
  d.scales = scales; d.act_f32 = act;
  /* Zero / huge dims. */
  fh_vlut_gemv_desc_t z = d;
  z.rows = 0;
  CHECK(fh_vlut_gemv_ref(&z, sentinel) == FS_ERR_INVALID_ARG && sentinel[0] == 9.0f);
  z = d;
  z.cols = 0;
  CHECK(fh_vlut_gemv_ref(&z, sentinel) == FS_ERR_INVALID_ARG && sentinel[0] == 9.0f);
  z = d;
  z.rows = 0xFFFFFFF0u;
  CHECK(fh_vlut_gemv_ref(&z, sentinel) == FS_ERR_INVALID_ARG && sentinel[0] == 9.0f);
  z = d;
  z.cols = 0xFFFFFFF0u;
  CHECK(fh_vlut_gemv_hvx(&z, sentinel) == FS_ERR_INVALID_ARG && sentinel[0] == 9.0f);
  /* Invalid order / group size / NaN codebook entry. */
  z = d;
  z.order = (fh_lut_nibble_order_t)99;
  CHECK(fh_vlut_gemv_ref(&z, sentinel) == FS_ERR_INVALID_ARG);
  z = d;
  z.group_size = 24u;
  CHECK(fh_vlut_gemv_ref(&z, sentinel) == FS_ERR_INVALID_ARG);
  fh_codebook_t nan_cb = cb;
  nan_cb.e.f32[3] = NAN;
  z = d;
  z.cb = &nan_cb;
  CHECK(fh_vlut_gemv_hvx(&z, sentinel) == FS_ERR_INVALID_ARG && sentinel[0] == 9.0f);
  /* Malformed passport descriptors: single-field mutations of a
   * valid default must all fail closed. */
  fh_passport_t good;
  CHECK(fh_passport_default(&good) == FS_OK);
  for (uint32_t f = 0; f < 10u; f++) {
    fh_passport_t v = good;
    uint32_t *fields[10] = {&v.version, &v.quant_format, &v.nibble_order, &v.scale_layout,
                            &v.rounding_mode, &v.block_size, &v.scale_element_bytes,
                            &v.data_align_bytes, &v.scale_align_bytes, &v.num_elements};
    *fields[f] ^= 0xFFFFu;
    if (fh_passport_validate(&v) == FS_OK) {
      size_t nb;
      CHECK(fh_passport_payload_bytes(&v, &nb) == FS_OK); /* must not crash on "valid" */
      continue;
    }
    size_t nb = 777;
    CHECK(fh_passport_payload_bytes(&v, &nb) == FS_ERR_INVALID_ARG && nb == 777u);
  }
  /* E8M0 edge bytes: only 0xFF is non-finite (+Inf). */
  for (uint32_t b8 = 0; b8 < 256u; b8++) {
    float f = fh_e8m0_to_f32((uint8_t)b8);
    if (b8 == 0xFFu) CHECK(isinf(f));
    else CHECK(fh_f32_is_finite(f));
  }
  printf("[PASS] adversarial edge dims + malformed descriptors\n");
}

/* Concurrent Dual-HTP session stress + reentrant golden verify.
 * Under TSan this surfaces any unsynchronized shared-state access. */
static void *worker_submit_sync(void *arg) {
  fh_session_t *s = (fh_session_t *)arg;
  for (int i = 0; i < 2000; i++) {
    fh_job_t j = {0, FH_JOB_NOP, FH_HTP_ANY, NULL, FH_JOB_QUEUED, FS_OK, 0};
    if (fh_session_submit_sync(s, &j) != FS_OK) return (void *)1;
    if (j.state != FH_JOB_DONE) return (void *)1;
  }
  return NULL;
}
static void *worker_golden(void *arg) {
  (void)arg;
  for (int i = 0; i < 500; i++) {
    uint32_t p = 0, f = 0;
    if (fh_golden_verify(&p, &f) != FS_OK || f != 0u) return (void *)1;
  }
  return NULL;
}
static void test_concurrency(void) {
  fh_session_config_t cfg = fh_session_config_default();
  cfg.queue_depth = 64u;
  fh_session_t *s = NULL;
  CHECK(fh_session_create(&cfg, &s) == FS_OK);
  pthread_t th[12];
  for (int i = 0; i < 8; i++) CHECK(pthread_create(&th[i], NULL, worker_submit_sync, s) == 0);
  for (int i = 8; i < 12; i++) CHECK(pthread_create(&th[i], NULL, worker_golden, NULL) == 0);
  for (int i = 0; i < 12; i++) {
    void *ret = NULL;
    CHECK(pthread_join(th[i], &ret) == 0 && ret == NULL);
  }
  fh_telemetry_t tel;
  CHECK(fh_session_telemetry(s, &tel) == FS_OK);
  CHECK(tel.submitted == 16000u && tel.completed == 16000u && tel.failed == 0u);
  CHECK(tel.per_htp_completed[0] + tel.per_htp_completed[1] == 16000u);
  fh_session_destroy(s);
  printf("[PASS] concurrent Dual-HTP session stress (8x2000 submit_sync) + golden\n");
}

/* Degradation defaults, the fs_dmabuf alignment bridge (host path),
 * and sharded submit over the mock backend (new live-ready APIs). */
static void test_degradation_and_sharded(void) {
  CHECK(FH_CAP_SIGNED_PD == (1u << 6) && FH_CAP_FASTRPC_LIVE == (1u << 7));
  fh_session_t *s = NULL;
  fh_session_config_t cfg = fh_session_config_default();
  CHECK(fh_session_create(&cfg, &s) == FS_OK);
  fh_session_degradation_t deg;
  CHECK(fh_session_degradation(s, &deg) == FS_OK);
  CHECK(deg.struct_size == sizeof(deg) && deg.active_htp_mask == 3u);
  CHECK(deg.degrade_flags == FH_DEGRADE_NONE);
  CHECK(deg.effective_pd[0] == FH_PD_UNSIGNED && deg.effective_pd[1] == FH_PD_UNSIGNED);
  CHECK(fh_session_degradation(NULL, &deg) == FS_ERR_INVALID_ARG);
  CHECK(fh_session_record_dispatch(s, 0, 1, 0) == FS_OK);
  CHECK(fh_session_degradation(s, &deg) == FS_OK && deg.single_htp_dispatches == 1u);
  CHECK((deg.degrade_flags & FH_DEGRADE_SINGLE_HTP) != 0u);

  /* fs_dmabuf bridge: 128B contract enforced before registration. */
  _Alignas(128) static uint8_t mem[512];
  fs_dmabuf_t buf;
  memset(&buf, 0, sizeof(buf));
  buf.dmabuf_fd = -1;
  buf.host_ptr = mem;
  buf.size = 256u;
  buf.min_align = 64u;
  fh_buf_reg_t reg;
  CHECK(fh_session_register_fs_dmabuf(s, &buf, FH_HTP_ANY, &reg) == FS_ERR_INVALID_ARG);
  buf.min_align = 0u; /* defaults to 128B HVX alignment */
  CHECK(fh_session_register_fs_dmabuf(s, &buf, FH_HTP_ANY, &reg) == FS_OK);
  CHECK(reg.align == (size_t)FH_HVX_VECTOR_BYTES);
  CHECK(fh_session_unregister_buf(s, reg.reg_id) == FS_OK);

  /* Sharded submit over the mock backend equals the scalar oracle. */
  fh_backend_ops_t ops;
  CHECK(fh_vlut_mock_backend(&ops) == FS_OK);
  CHECK(ops.map_buf == NULL && ops.unmap_buf == NULL); /* appended hooks */
  CHECK(fh_session_set_backend(s, &ops) == FS_OK);
  fh_codebook_t cb;
  memset(&cb, 0, sizeof(cb));
  cb.kind = FH_CB_FP32;
  for (int i = 0; i < 16; i++) cb.e.f32[i] = (float)i - 8.0f;
  uint8_t idx[4 * 32], packed[4 * 16];
  float act[32], scales[4];
  for (int i = 0; i < 4 * 32; i++) idx[i] = 9u; /* value 1 */
  for (int r = 0; r < 4; r++)
    CHECK(fh_pack4(idx + r * 32, 32, FH_LUT_NIBBLE_LOW_FIRST, packed + r * 16, 16) ==
          FS_OK);
  for (int k = 0; k < 32; k++) act[k] = 1.0f;
  for (int i = 0; i < 4; i++) scales[i] = 1.0f;
  fh_vlut_gemv_desc_t d;
  memset(&d, 0, sizeof(d));
  d.rows = 4; d.cols = 32; d.group_size = 32; d.cb = &cb;
  d.packed = packed; d.packed_len = sizeof(packed); d.row_stride_bytes = 16;
  d.scales = scales; d.act_f32 = act;
  float out[4] = {0, 0, 0, 0};
  fh_vlut_sharded_result_t shard;
  CHECK(fh_vlut_session_submit_sharded(s, &d, out, &shard) == FS_OK);
  for (int r = 0; r < 4; r++) CHECK(out[r] == 32.0f);
  CHECK(shard.used_dual_htp == 1 && shard.rows_per_htp[0] == 2u &&
        shard.rows_per_htp[1] == 2u);
  CHECK(fh_session_degradation(s, &deg) == FS_OK &&
        deg.dual_htp_sharded_dispatches == 1u);
  fh_session_destroy(s);
  printf("[PASS] degradation defaults + sharded submit\n");
}

int main(void) {
  test_session();
  test_formats();
  test_passport();
  test_gemv_known();
  test_adversarial();
  test_iq4_style();
  test_fuzz();
  test_concurrency();
  test_degradation_and_sharded();
  if (g_fail) {
    fprintf(stderr, "[FAIL] test_freehexagon: %d failing groups\n", g_fail);
    return 1;
  }
  printf("[PASS] test_freehexagon: all groups passed.\n");
  return 0;
}
