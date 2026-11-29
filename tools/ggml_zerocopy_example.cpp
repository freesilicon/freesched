/*
 * ggml_zerocopy_example - Zero-copy ggml_freesilicon adapter example (freesilicon/freesched#16).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Demonstrates how an external ggml-style tensor graph binds to
 * ggml_freesilicon.h with zero vendored llama.cpp/ggml headers:
 * a minimal self-contained mock tensor descriptor mirrors caller usage and
 * binds to a zero-copy tensor view over a shared fs_dmabuf_t, then the graph
 * is planned and executed with heterogeneous prefill -> decode dispatch.
 *
 * What this example proves at runtime (mock/host mode, no hardware needed):
 *   1. Upfront fs_dmabuf_reconcile() layout negotiation succeeds for
 *      GPU + TPU + CPU (LCM alignment/stride, pitch-linear layout).
 *   2. Layout mismatch (tiled-only vs linear-only) is detected up front as
 *      zero_copy_compatible == 0 with a conflict reason, not a silent copy.
 *   3. Prefill -> decode tensor-view handoff shares one backing buffer with
 *      zero fallback copies (fallback_copies == 0) while dispatching
 *      prefill to GPU and decode to TPU.
 *
 * Usage:
 *   ggml_zerocopy_example            # deterministic self-test (default)
 *   ggml_zerocopy_example --self-test
 *   ggml_zerocopy_example --json
 */

#include "ggml_freesilicon.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

/* --------------------------------------------------------------------------
 * Minimal mock ggml-style tensor descriptor (external-caller view).
 *
 * Intentionally self-contained: fields mirror how llama.cpp describes tensors
 * (name, dtype, element dims, byte strides) without including any real
 * llama.cpp/ggml headers. The binder below maps a mock tensor to the
 * ggml_freesilicon adapter view (ggml_fs_tensor_desc_t).
 * -------------------------------------------------------------------------- */
struct mock_tensor {
  const char*  name;
  fs_dtype_t   dtype;
  int64_t      ne[4]; /* GGML column-major element dims [ne0, ne1, ne2, ne3] */
  size_t       nb[4]; /* Byte strides */
  fs_dmabuf_t* buf;   /* Shared zero-copy backing */
};

static size_t mock_elem_bytes(fs_dtype_t dtype) {
  switch (dtype) {
    case FS_DTYPE_F32: return 4u;
    case FS_DTYPE_F16: return 2u;
    case FS_DTYPE_I8: return 1u;
    default: return 0u; /* Q8_0/Q4_0/I32 are not modeled by the example */
  }
}

static bool mock_mul_checked(size_t a, size_t b, size_t* out) {
  if (a != 0u && b > static_cast<size_t>(-1) / a) {
    return false;
  }
  *out = a * b;
  return true;
}

/* Fill ne/nb for a contiguous F32 2-D tensor. Fail-closed on non-positive,
 * overflowing, or buffer-exceeding shapes rather than wrapping strides. */
static int mock_init_2d(const char* name, int64_t inner, int64_t outer, fs_dmabuf_t* buf,
                        mock_tensor* out) {
  if (!out || !buf || !buf->host_ptr || buf->owner_dev == FS_DEV_NONE || buf->refcount == 0u ||
      inner <= 0 || outer <= 0 || inner > static_cast<int64_t>(UINT32_MAX) ||
      outer > static_cast<int64_t>(UINT32_MAX)) {
    return -1;
  }
  const size_t eb = mock_elem_bytes(FS_DTYPE_F32);
  if (eb == 0u) {
    return -1;
  }
  size_t nb1 = 0u;
  size_t nb2 = 0u;
  if (!mock_mul_checked(static_cast<size_t>(inner), eb, &nb1) ||
      !mock_mul_checked(nb1, static_cast<size_t>(outer), &nb2)) {
    return -1;
  }
  if (nb2 > static_cast<size_t>(-1) - buf->offset || nb2 + buf->offset > buf->size) {
    return -1;
  }
  std::memset(out, 0, sizeof(*out));
  out->name  = name;
  out->dtype = FS_DTYPE_F32;
  out->ne[0] = inner;
  out->ne[1] = outer;
  out->ne[2] = 1;
  out->ne[3] = 1;
  out->nb[0] = eb;
  out->nb[1] = nb1;
  out->nb[2] = nb2;
  out->nb[3] = nb2;
  out->buf   = buf;
  return 0;
}

/* Bind a mock tensor to the ggml_freesilicon adapter tensor view.
 * The view borrows the backing buffer: the caller must keep it alive (and
 * owned) until graph_compute returns; use fs_buffer_retain if the view
 * outlives the allocating scope. Validation mirrors the adapter: dims in
 * [1, UINT32_MAX], exact contiguous strides, span inside the buffer. */
static int mock_bind(const mock_tensor* mock, ggml_fs_tensor_desc_t* out) {
  if (!mock || !mock->buf || !mock->buf->host_ptr || mock->buf->owner_dev == FS_DEV_NONE ||
      mock->buf->refcount == 0u || !out) {
    return -1;
  }
  const size_t eb = mock_elem_bytes(mock->dtype);
  if (eb == 0u) {
    return -1;
  }
  for (int i = 0; i < 4; ++i) {
    if (mock->ne[i] <= 0 || mock->ne[i] > static_cast<int64_t>(UINT32_MAX)) {
      return -1;
    }
  }
  if (mock->nb[0] != eb) {
    return -1;
  }
  for (int i = 1; i < 4; ++i) {
    size_t expect = 0u;
    if (!mock_mul_checked(mock->nb[i - 1], static_cast<size_t>(mock->ne[i - 1]), &expect) ||
        mock->nb[i] != expect) {
      return -1;
    }
  }
  size_t span = 1u;
  for (int i = 0; i < 4; ++i) {
    if (!mock_mul_checked(span, static_cast<size_t>(mock->ne[i]), &span)) {
      return -1;
    }
  }
  if (!mock_mul_checked(span, eb, &span) || span > static_cast<size_t>(-1) - mock->buf->offset ||
      span + mock->buf->offset > mock->buf->size) {
    return -1;
  }
  std::memset(out, 0, sizeof(*out));
  out->name  = mock->name;
  out->dtype = mock->dtype;
  for (int i = 0; i < 4; ++i) {
    out->ne[i] = mock->ne[i];
    out->nb[i] = mock->nb[i];
  }
  out->buf = mock->buf;
  return 0;
}

/* Reference GEMM matching the freesched host executor:
 * C[M,N] = A[M,K] * B[N,K]^T with row-major A[M,K], B[N,K], C[M,N]. */
static void ref_gemm_f32(const float* a, const float* b, float* c, uint32_t m, uint32_t k,
                         uint32_t n) {
  for (uint32_t mi = 0; mi < m; ++mi) {
    for (uint32_t ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (uint32_t ki = 0; ki < k; ++ki) {
        acc += static_cast<double>(a[static_cast<size_t>(mi) * k + ki]) *
               static_cast<double>(b[static_cast<size_t>(ni) * k + ki]);
      }
      c[static_cast<size_t>(mi) * n + ni] = static_cast<float>(acc);
    }
  }
}

static int run_self_test(int json_out) {
  /* Backend init in mock mode (deterministic on macOS/Linux CI, no device). */
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;

  ggml_fs_backend_t* backend = ggml_fs_backend_init(&cfg);
  if (!backend) {
    std::fprintf(stderr, "ggml_fs_backend_init failed\n");
    return 1;
  }
  fs_context_t* ctx = ggml_fs_backend_context(backend);
  if (!ctx) {
    std::fprintf(stderr, "ggml_fs_backend_context failed\n");
    ggml_fs_backend_free(backend);
    return 1;
  }
  fs_context_set_device_enabled(ctx, FS_DEV_GPU_VK, 1);
  fs_context_set_device_enabled(ctx, FS_DEV_TPU, 1);

  const fs_topology_t* topo = fs_context_topology(ctx);
  const fs_dev_t       cpu_dev =
      fs_topology_has_device(topo, FS_DEV_CPU_SME2) ? FS_DEV_CPU_SME2 : FS_DEV_CPU_NEON;

  /* 1. Upfront 3-engine reconciliation (GPU + TPU + CPU). */
  fs_buf_attr_t shared_attrs[3] = {
      fs_buf_attr_default(FS_DEV_GPU_VK),
      fs_buf_attr_default(FS_DEV_TPU),
      fs_buf_attr_default(cpu_dev),
  };
  fs_buf_reconciled_t rec;
  int                 zc_ok = 0;
  if (fs_dmabuf_reconcile(shared_attrs, 3u, &rec, &zc_ok) != FS_OK || !zc_ok ||
      rec.min_align != 128u || rec.stride_align != 64u || rec.layout != FS_LAYOUT_LINEAR ||
      rec.zero_copy_compatible != 1 || rec.requires_dma_sync != 1) {
    std::fprintf(stderr, "3-engine reconciliation failed (zc_ok=%d align=%zu stride=%zu)\n",
                 zc_ok, rec.min_align, rec.stride_align);
    ggml_fs_backend_free(backend);
    return 1;
  }

  /* 2. Mismatch negotiation is rejected up front (tiled-only vs linear-only). */
  fs_buf_attr_t gpu_tiled  = fs_buf_attr_default(FS_DEV_GPU_VK);
  gpu_tiled.layout         = FS_LAYOUT_TILED;
  gpu_tiled.layout_mask    = FS_LAYOUT_BIT(FS_LAYOUT_TILED);
  fs_buf_attr_t tpu_linear = fs_buf_attr_default(FS_DEV_TPU);
  fs_buf_attr_t pair[2]    = {gpu_tiled, tpu_linear};
  fs_buf_reconciled_t rec_bad;
  int                 zc_bad = -1;
  if (fs_dmabuf_reconcile(pair, 2u, &rec_bad, &zc_bad) != FS_OK || zc_bad != 0 ||
      rec_bad.zero_copy_compatible != 0 || rec_bad.conflict_reason[0] == '\0') {
    std::fprintf(stderr, "mismatch reconciliation was not rejected up front\n");
    ggml_fs_backend_free(backend);
    return 1;
  }

  /* 3. Allocate reconciled zero-copy tensor buffers. */
  const uint32_t D       = 32u; /* hidden dim K == N */
  const uint32_t M_PRE   = 32u; /* prefill batch (routes to GPU) */
  const uint32_t M_DEC   = 1u;  /* decode batch (routes to TPU) */

  fs_dmabuf_t *b_w = nullptr, *b_x = nullptr, *b_pre = nullptr, *b_dec = nullptr;
  /* Weight first so it can be marked immutable. */
  if (fs_buffer_alloc_reconciled(ctx, D * D * sizeof(float), shared_attrs, 3u, FS_DEV_GPU_VK,
                                 FS_BUF_IMMUTABLE_WEIGHT, &b_w, nullptr) != FS_OK ||
      fs_buffer_alloc_reconciled(ctx, M_PRE * D * sizeof(float), shared_attrs, 3u, cpu_dev, 0u,
                                 &b_x, nullptr) != FS_OK ||
      fs_buffer_alloc_reconciled(ctx, M_PRE * D * sizeof(float), shared_attrs, 3u, FS_DEV_GPU_VK,
                                 0u, &b_pre, nullptr) != FS_OK ||
      fs_buffer_alloc_reconciled(ctx, M_DEC * D * sizeof(float), shared_attrs, 3u, FS_DEV_TPU,
                                 0u, &b_dec, nullptr) != FS_OK) {
    std::fprintf(stderr, "reconciled buffer allocation failed: %s\n", fs_context_last_error(ctx));
    ggml_fs_backend_free(backend);
    return 1;
  }

  auto* pw = static_cast<float*>(b_w->host_ptr);
  auto* px = static_cast<float*>(b_x->host_ptr);
  for (uint32_t i = 0; i < D * D; ++i) {
    pw[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.25f;
  }
  for (uint32_t i = 0; i < M_PRE * D; ++i) {
    px[i] = std::sin(static_cast<float>(i) * 0.03f) * 0.5f;
  }

  /* 4. Mock ggml-style tensor views over the shared buffers (zero-copy bind).
   * Views borrow their backing buffers: b_w/b_x/b_pre/b_dec stay alive
   * until after graph_compute below (see mock_bind ownership note). */
  mock_tensor w_mock, x_mock, pre_mock, dec_mock;
  if (mock_init_2d("W", D, D, b_w, &w_mock) != 0 || /* [K, N] weights */
      mock_init_2d("X_prefill", D, M_PRE, b_x, &x_mock) != 0 || /* [K, M_PRE] */
      mock_init_2d("Y_prefill", D, M_PRE, b_pre, &pre_mock) != 0) { /* [N, M_PRE] */
    std::fprintf(stderr, "mock tensor init failed\n");
    ggml_fs_backend_free(backend);
    return 1;
  }

  /* Decode input is a zero-copy VIEW of the prefill output's first row:
   * same backing dmabuf, narrowed to [K, 1] without any copy. */
  mock_tensor decode_view;
  if (mock_init_2d("Y_prefill[0]", D, 1, b_pre, &decode_view) != 0 ||
      mock_init_2d("Y_decode", D, M_DEC, b_dec, &dec_mock) != 0) {
    std::fprintf(stderr, "mock decode view init failed\n");
    ggml_fs_backend_free(backend);
    return 1;
  }

  ggml_fs_tensor_desc_t w_desc, x_desc, pre_desc, view_desc, dec_desc;
  if (mock_bind(&w_mock, &w_desc) != 0 || mock_bind(&x_mock, &x_desc) != 0 ||
      mock_bind(&pre_mock, &pre_desc) != 0 || mock_bind(&decode_view, &view_desc) != 0 ||
      mock_bind(&dec_mock, &dec_desc) != 0) {
    std::fprintf(stderr, "mock tensor bind failed\n");
    ggml_fs_backend_free(backend);
    return 1;
  }
  /* Zero-copy view invariant: same dmabuf pointer, different shape. */
  if (view_desc.buf != pre_desc.buf) {
    std::fprintf(stderr, "tensor view does not share its source buffer\n");
    ggml_fs_backend_free(backend);
    return 1;
  }

  /* 5. Heterogeneous dispatch: prefill MUL_MAT (GPU) -> decode MUL_MAT (TPU). */
  ggml_fs_node_t nodes[2];
  std::memset(nodes, 0, sizeof(nodes));
  nodes[0].op              = GGML_FS_OP_MUL_MAT;
  nodes[0].phase_hint      = FS_PHASE_PREFILL;
  nodes[0].src0            = &w_desc;
  nodes[0].src1            = &x_desc;
  nodes[0].dst             = &pre_desc;
  nodes[1].op              = GGML_FS_OP_MUL_MAT;
  nodes[1].phase_hint      = FS_PHASE_DECODE;
  nodes[1].src0            = &w_desc;
  nodes[1].src1            = &view_desc; /* shares prefill output buffer */
  nodes[1].dst             = &dec_desc;

  ggml_fs_cgraph_t graph;
  graph.nodes   = nodes;
  graph.n_nodes = 2u;

  fs_plan_t* plan = nullptr;
  if (ggml_fs_graph_plan(backend, &graph, &plan) != FS_OK) {
    std::fprintf(stderr, "ggml_fs_graph_plan failed\n");
    ggml_fs_backend_free(backend);
    return 1;
  }
  if (plan->num_steps != 2u || plan->steps[0].assigned_dev != FS_DEV_GPU_VK ||
      plan->steps[1].assigned_dev != FS_DEV_TPU) {
    std::fprintf(stderr, "unexpected dispatch: prefill->%d decode->%d\n",
                 static_cast<int>(plan->steps[0].assigned_dev),
                 static_cast<int>(plan->steps[1].assigned_dev));
    fs_plan_destroy(plan);
    ggml_fs_backend_free(backend);
    return 1;
  }

  fs_status_t st = ggml_fs_graph_compute(backend, &graph, nullptr);
  if (st != FS_OK) {
    std::fprintf(stderr, "ggml_fs_graph_compute failed: %s\n", fs_status_string(st));
    fs_plan_destroy(plan);
    ggml_fs_backend_free(backend);
    return 1;
  }

  /* 6. Runtime verification: zero fallback copies + numerical parity. */
  fs_telemetry_t tel;
  fs_context_get_telemetry(ctx, &tel);

  std::vector<float> r_pre(M_PRE * D), r_dec(M_DEC * D);
  ref_gemm_f32(px, pw, r_pre.data(), M_PRE, D, D);
  /* Decode reference consumes prefill output row 0 (the shared view). */
  ref_gemm_f32(r_pre.data(), pw, r_dec.data(), M_DEC, D, D);

  fs_parity_t par_pre, par_dec;
  fs_compute_parity_f32(static_cast<const float*>(b_pre->host_ptr), r_pre.data(), M_PRE * D,
                        &par_pre);
  fs_compute_parity_f32(static_cast<const float*>(b_dec->host_ptr), r_dec.data(), M_DEC * D,
                        &par_dec);

  const int pass = (par_pre.exact_match == 1 && par_dec.exact_match == 1 &&
                    tel.fallback_copies == 0u && tel.zero_copy_handoffs >= 1u &&
                    plan->planned_fallback_copies == 0u && plan->planned_zero_copy_handoffs >= 1u)
                       ? 1
                       : 0;

  if (json_out) {
    std::printf(
        "{\"pass\":%s,\"profile\":\"%s\",\"mock\":%s,"
        "\"reconciled_align\":%zu,\"reconciled_stride\":%zu,"
        "\"mismatch_rejected\":true,\"conflict\":\"%s\","
        "\"prefill_dev\":\"%s\",\"decode_dev\":\"%s\","
        "\"zero_copy_handoffs\":%llu,\"fallback_copies\":%llu,"
        "\"max_abs_err\":%.6f}\n",
        pass ? "true" : "false", topo->soc_name, fs_context_is_mock(ctx) ? "true" : "false",
        rec.min_align, rec.stride_align, rec_bad.conflict_reason,
        fs_dev_name(plan->steps[0].assigned_dev), fs_dev_name(plan->steps[1].assigned_dev),
        static_cast<unsigned long long>(tel.zero_copy_handoffs),
        static_cast<unsigned long long>(tel.fallback_copies), par_dec.max_abs_err);
  } else {
    std::printf(
        "[%s] ggml_zerocopy_example profile=%s mock=%d align=%zu stride=%zu "
        "mismatch_rejected=1 conflict=\"%s\" prefill=%s decode=%s "
        "zero_copy_handoffs=%llu fallback_copies=%llu max_abs_err=%.6f\n",
        pass ? "PASS" : "FAIL", topo->soc_name, fs_context_is_mock(ctx), rec.min_align,
        rec.stride_align, rec_bad.conflict_reason, fs_dev_name(plan->steps[0].assigned_dev),
        fs_dev_name(plan->steps[1].assigned_dev),
        static_cast<unsigned long long>(tel.zero_copy_handoffs),
        static_cast<unsigned long long>(tel.fallback_copies), par_dec.max_abs_err);
  }

  fs_plan_destroy(plan);
  ggml_fs_backend_free(backend);
  return pass ? 0 : 1;
}

int main(int argc, char** argv) {
  int json_out = 0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--json") == 0) {
      json_out = 1;
    } else if (std::strcmp(argv[i], "--self-test") == 0 || std::strcmp(argv[i], "--mock") == 0) {
      /* Mock/host mode is the deterministic default; flag is accepted for CI parity. */
      continue;
    } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      std::printf("Usage: ggml_zerocopy_example [--self-test] [--mock] [--json]\n");
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      return 1;
    }
  }
  return run_self_test(json_out);
}
