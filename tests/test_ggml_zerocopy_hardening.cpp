/*
 * ggml_zerocopy hardening: adversarial tensor-view validation for ggml_freesilicon.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Fail-closed cases: malformed shapes, overflowed strides, unaligned base,
 * zero/negative dimensions, unsupported dtypes, stale-buffer views, and
 * quantized block misalignment must be rejected before execution. A
 * deterministic fuzz loop mutates descriptors without crashing. Run under
 * ASan + UBSan for full effect.
 */
#include "ggml_freesilicon.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int g_fail = 0;

#define CHECK(cond, msg)                                                                 \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s [%s]\n", __FILE__, __LINE__, #cond, msg);  \
      ++g_fail;                                                                        \
    } else {                                                                           \
      std::printf("ok: %s\n", msg);                                                    \
    }                                                                                  \
  } while (0)

struct fixture {
  ggml_fs_backend_t* be;
  fs_context_t*      ctx;
  fs_dmabuf_t*       bw;
  fs_dmabuf_t*       bx;
  fs_dmabuf_t*       bo;
};

static ggml_fs_tensor_desc_t desc2d(const char* name, fs_dtype_t d, int64_t n0, int64_t n1,
                                    size_t nb0, size_t nb1, fs_dmabuf_t* buf) {
  /* Exact contiguous chain (matching the adapter contract):
   * nb[2] = nb1 * n1 and nb[3] = nb[2] (ne2 = ne3 = 1). */
  ggml_fs_tensor_desc_t t;
  std::memset(&t, 0, sizeof(t));
  t.name  = name;
  t.dtype = d;
  t.ne[0] = n0;
  t.ne[1] = n1;
  t.ne[2] = 1;
  t.ne[3] = 1;
  t.nb[0] = nb0;
  t.nb[1] = nb1;
  const size_t n1u = (n1 > 0) ? static_cast<size_t>(n1) : 0u;
  t.nb[2] = nb1 * n1u;
  t.nb[3] = t.nb[2];
  t.buf   = buf;
  return t;
}

static fs_status_t plan_one(ggml_fs_backend_t* be, ggml_fs_tensor_desc_t* w,
                            ggml_fs_tensor_desc_t* x, ggml_fs_tensor_desc_t* o, int* supports) {
  ggml_fs_node_t node;
  std::memset(&node, 0, sizeof(node));
  node.op         = GGML_FS_OP_MUL_MAT;
  node.phase_hint = FS_PHASE_DECODE;
  node.src0       = w;
  node.src1       = x;
  node.dst        = o;
  if (supports) {
    *supports = ggml_fs_supports_node(be, &node);
  }
  ggml_fs_cgraph_t graph;
  graph.nodes   = &node;
  graph.n_nodes = 1u;
  fs_plan_t* plan = nullptr;
  fs_status_t  st = ggml_fs_graph_plan(be, &graph, &plan);
  if (plan) {
    fs_plan_destroy(plan);
  }
  return st;
}

static uint32_t rng_next(uint32_t* s) {
  *s ^= *s << 13u;
  *s ^= *s >> 17u;
  *s ^= *s << 5u;
  return *s;
}

int main(void) {
  fs_config_t cfg = fs_config_default();
  cfg.mock_mode   = 1;
  cfg.profile     = FS_PROFILE_PIXEL10_LAGUNA;
  ggml_fs_backend_t* be = ggml_fs_backend_init(&cfg);
  CHECK(be != nullptr, "backend init");
  if (!be) {
    return 1;
  }
  fs_context_t* ctx = ggml_fs_backend_context(be);
  fixture f;
  f.be  = be;
  f.ctx = ctx;
  f.bw = nullptr;
  f.bx = nullptr;
  f.bo = nullptr;
  CHECK(fs_buffer_alloc(ctx, 4096, FS_DEV_GPU_VK, FS_BUF_ZERO_INIT, &f.bw) == FS_OK, "alloc W");
  CHECK(fs_buffer_alloc(ctx, 4096, FS_DEV_GPU_VK, FS_BUF_ZERO_INIT, &f.bx) == FS_OK, "alloc X");
  CHECK(fs_buffer_alloc(ctx, 4096, FS_DEV_GPU_VK, FS_BUF_ZERO_INIT, &f.bo) == FS_OK, "alloc O");

  /* Valid baseline: contiguous F32 32x32 MUL_MAT must still accept. */
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 0;
    CHECK(plan_one(be, &w, &x, &o, &sup) == FS_OK && sup == 1, "valid baseline accepted");
  }
  /* Zero-copy view alias: src1 aliases dst shape variant over same buffer. */
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("Xv", FS_DTYPE_F32, 32, 1, 4, 128, f.bo);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 0;
    CHECK(plan_one(be, &w, &x, &o, &sup) == FS_OK && sup == 1, "aliased view accepted");
    ggml_fs_node_t node;
    std::memset(&node, 0, sizeof(node));
    node.op         = GGML_FS_OP_MUL_MAT;
    node.phase_hint = FS_PHASE_DECODE;
    node.src0       = &w;
    node.src1       = &x;
    node.dst        = &o;
    ggml_fs_cgraph_t graph;
    graph.nodes   = &node;
    graph.n_nodes = 1u;
    CHECK(ggml_fs_graph_compute(be, &graph, nullptr) == FS_OK, "aliased view computes");
  }
  /* --- Malformed dimensions --- */
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, -1, 32, 4, 4, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "negative ne0 rejected");
  }
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 0, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "zero ne0 rejected");
  }
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 4294967296LL, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "over-UINT32 ne0 rejected");
  }
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, -2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "negative ne1 rejected");
  }
  /* --- Stride attacks --- */
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 8, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "wrong nb0 rejected");
  }
  {
    /* Transposed strides on X: nb0 > nb1. */
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 128, 4, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "transposed strides rejected");
  }
  {
    /* Stride claims far beyond the backing buffer. */
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 8192, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    w.nb[2] = w.nb[1] * 32u; /* keep chain exactly contiguous but overflowing the buffer */
    w.nb[3] = w.nb[2];
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "oversized span rejected");
  }
  {
    const size_t huge = static_cast<size_t>(-1) / 2u;
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, huge, f.bw);
    w.nb[2] = huge;
    w.nb[3] = huge;
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "SIZE_MAX-adjacent strides rejected");
  }
  /* --- Cross-shape attacks --- */
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 16, 2, 4, 64, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "K mismatch rejected");
  }
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, nullptr);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "null backing rejected");
  }
  /* --- Unsupported dtypes --- */
  {
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_I32, 32, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "I32 weight rejected");
  }
  /* Note: out-of-range fs_dtype_t enum bit patterns are caller UB (UBSan
   * flags the load itself), so "unsupported dtype" is exercised with the
   * valid I32 enum value above, which the executor cannot interpret. */
  /* --- Quantized block alignment --- */
  {
    /* Q8_0 inner not a multiple of FS_QK8_0. */
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_Q8_0, 33, 4, 34, 68, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "ragged Q8_0 inner rejected");
  }
  {
    /* Valid Q8_0: ne0=32 -> nb0=34, nb1=34. */
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_Q8_0, 32, 4, 34, 34, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 0;
    CHECK(plan_one(be, &w, &x, &o, &sup) == FS_OK && sup == 1, "well-formed Q8_0 accepted");
  }
  {
    /* Q4_0 with F32 pitch must be rejected (block pitch required). */
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_Q4_0, 32, 4, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "Q4_0 with F32 pitch rejected");
  }
  {
    /* Well-formed Q4_K: ne0=256 -> nb0=144, nb1=144. */
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_Q4_K, 256, 4, 144, 144, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 256, 2, 4, 1024, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 4, 2, 4, 16, f.bo);
    int sup = 0;
    CHECK(plan_one(be, &w, &x, &o, &sup) == FS_OK && sup == 1, "well-formed Q4_K accepted");
  }
  {
    /* Ragged Q4_K inner (128 is not a multiple of FS_QK_K=256) must be rejected. */
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_Q4_K, 128, 4, 144, 144, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 128, 2, 4, 512, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 4, 2, 4, 16, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "ragged Q4_K inner rejected");
  }
  {
    /* Q4_K with wrong nb0 (18 instead of 144) must be rejected. */
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_Q4_K, 256, 4, 18, 18, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 256, 2, 4, 1024, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 4, 2, 4, 16, f.bo);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "Q4_K wrong nb0 rejected");
  }
  /* --- Unaligned base: imported buffer at offset 1 --- */
  {
    void* mem = std::calloc(1, 8192);
    CHECK(mem != nullptr, "unaligned-test alloc");
    fs_dmabuf_t* odd = nullptr;
    CHECK(fs_buffer_import_dmabuf(ctx, -1, 4096, 1, mem, FS_DEV_GPU_VK, 0, &odd) == FS_OK,
          "import odd-offset buffer");
    if (odd) {
      ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
      ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
      ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, odd);
      int sup = 1;
      CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "unaligned base rejected");
      fs_buffer_release(ctx, odd);
    }
    std::free(mem);
  }
  /* --- Stale buffer: released backing must be rejected --- */
  {
    fs_dmabuf_t* stale = nullptr;
    CHECK(fs_buffer_alloc(ctx, 4096, FS_DEV_GPU_VK, FS_BUF_ZERO_INIT, &stale) == FS_OK,
          "alloc stale-candidate");
    fs_buffer_release(ctx, stale);
    ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
    ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
    ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, stale);
    int sup = 1;
    CHECK(plan_one(be, &w, &x, &o, &sup) != FS_OK && sup == 0, "released-buffer view rejected");
  }
  /* --- Graph-level guards --- */
  {
    ggml_fs_node_t node;
    std::memset(&node, 0, sizeof(node));
    ggml_fs_cgraph_t graph;
    graph.nodes   = &node;
    graph.n_nodes = 0u;
    fs_plan_t* plan = nullptr;
    CHECK(ggml_fs_graph_plan(be, &graph, &plan) == FS_ERR_INVALID_ARG, "zero-node graph rejected");
    graph.nodes   = nullptr;
    graph.n_nodes = 1u;
    CHECK(ggml_fs_graph_plan(be, &graph, &plan) == FS_ERR_INVALID_ARG, "null-node graph rejected");
  }
  /* --- Deterministic descriptor fuzz: must never crash --- */
  {
    uint32_t s = 0x9e3779b9u;
    int      accepted = 0;
    for (int iter = 0; iter < 5000; ++iter) {
      ggml_fs_tensor_desc_t w = desc2d("W", FS_DTYPE_F32, 32, 32, 4, 128, f.bw);
      ggml_fs_tensor_desc_t x = desc2d("X", FS_DTYPE_F32, 32, 2, 4, 128, f.bx);
      ggml_fs_tensor_desc_t o = desc2d("O", FS_DTYPE_F32, 32, 2, 4, 128, f.bo);
      ggml_fs_tensor_desc_t* slot[3] = {&w, &x, &o};
      const int field = static_cast<int>(rng_next(&s) % 20u);
      const int pick  = static_cast<int>(rng_next(&s) % 3u);
      ggml_fs_tensor_desc_t* t = slot[pick];
      switch (field) {
        case 0: t->ne[0] = static_cast<int64_t>(rng_next(&s)) - 1000; break;
        case 1: t->ne[1] = static_cast<int64_t>(rng_next(&s) % 4000u) - 100; break;
        case 2: t->nb[0] = static_cast<size_t>(rng_next(&s) % 500u); break;
        case 3: t->nb[1] = static_cast<size_t>(1ULL << (rng_next(&s) % 40u)); break;
        case 4: t->dtype = static_cast<fs_dtype_t>(rng_next(&s) % 7u); break; /* valid enums only */
        case 5: t->buf = (rng_next(&s) & 1u) ? f.bw : f.bo; break;
        case 6: t->ne[2] = static_cast<int64_t>(rng_next(&s) % 3u) - 1; break;
        default: break;
      }
      int sup = 0;
      fs_status_t st = plan_one(be, &w, &x, &o, &sup);
      if (st == FS_OK) {
        ++accepted;
        if (sup != 1) {
          std::fprintf(stderr, "FAIL fuzz iter %d: accepted but supports_node=0\n", iter);
          ++g_fail;
        }
      } else if (sup != 0) {
        std::fprintf(stderr, "FAIL fuzz iter %d: rejected but supports_node=1\n", iter);
        ++g_fail;
      }
    }
    std::printf("fuzz: 5000 mutated descriptors survived (accepted=%d)\n", accepted);
  }

  fs_buffer_release(ctx, f.bw);
  fs_buffer_release(ctx, f.bx);
  fs_buffer_release(ctx, f.bo);
  ggml_fs_backend_free(be);
  if (g_fail == 0) {
    std::printf("[PASS] test_ggml_zerocopy_hardening: all adversarial cases rejected, no crash.\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] test_ggml_zerocopy_hardening: %d failure(s)\n", g_fail);
  return 1;
}
