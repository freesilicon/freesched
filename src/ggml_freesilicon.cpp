/*
 * ggml_freesilicon - Thin llama.cpp / ggml backend adapter over freesched.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ggml_freesilicon.h"
#include "fs_internal.h"
#include "fs_sme2_kernels.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

struct ggml_fs_backend {
  fs_context_t* ctx;
};

/* --------------------------------------------------------------------------
 * Fail-closed tensor descriptor validation.
 *
 * The host executor assumes contiguous, pitch-linear tensors over live
 * DMA-BUF backings. Every descriptor that crosses this seam is therefore
 * validated before any dimension is narrowed to uint32_t:
 *   1. Buffer lifetime: descriptor pointer and backing fs_dmabuf_t must be
 *      non-NULL, host-mapped, owned, and still referenced (refcount > 0).
 *      A released/pooled buffer reports owner == FS_DEV_NONE, which is
 *      indistinguishable from a live buffer without this check.
 *   2. Dimensions: each ne[i] must lie in [1, UINT32_MAX]. Zero and
 *      negative values are rejected outright; values above UINT32_MAX are
 *      rejected as overflow instead of truncating into a valid range.
 *   3. Strides: tensors must be exactly contiguous (nb[0] == elem_bytes
 *      and nb[i+1] == nb[i] * ne[i]). Transposed or otherwise
 *      non-contiguous tensors are rejected, never silently reinterpreted.
 *   4. Quantized inners: Q8_0/Q4_0 require ne[0] % FS_QK8_0 == 0 and
 *      block-stride pitch (nb[0] == block bytes), matching the executor.
 *   5. Byte span: ne[] * elem_bytes is multiplied with overflow checks and
 *      must satisfy buf->offset + span <= buf->size.
 *   6. Alignment: (host_ptr + offset) must be aligned to the element
 *      (and to buf->min_align when set).
 *   7. Unsupported element types (I32 and out-of-range enum values) are
 *      rejected: the executor has no I32 path and would read it as F32.
 * -------------------------------------------------------------------------- */

static bool ggml_fs_mul_checked(size_t a, size_t b, size_t* out) {
  if (a != 0u && b > static_cast<size_t>(-1) / a) {
    return false;
  }
  *out = a * b;
  return true;
}

static fs_status_t ggml_fs_validate_desc(const ggml_fs_tensor_desc_t* desc, int require_fp_act) {
  if (!desc || !desc->buf) {
    return FS_ERR_INVALID_ARG;
  }
  const fs_dmabuf_t* buf = desc->buf;
  if (!buf->host_ptr || buf->owner_dev == FS_DEV_NONE || buf->refcount == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  switch (desc->dtype) {
    case FS_DTYPE_F32:
    case FS_DTYPE_F16:
    case FS_DTYPE_I8:
    case FS_DTYPE_Q8_0:
    case FS_DTYPE_Q4_0:
    case FS_DTYPE_Q4_K:
      break;
    default:
      return FS_ERR_INVALID_ARG;
  }
  if (require_fp_act && desc->dtype != FS_DTYPE_F32 && desc->dtype != FS_DTYPE_F16) {
    return FS_ERR_INVALID_ARG;
  }
  const bool is_quant =
      (desc->dtype == FS_DTYPE_Q8_0 || desc->dtype == FS_DTYPE_Q4_0 || desc->dtype == FS_DTYPE_Q4_K);
  size_t elem      = 0u;
  size_t blk_bytes = 0u;
  size_t blk_elems = 1u;
  if (is_quant) {
    if (desc->dtype == FS_DTYPE_Q8_0) {
      blk_bytes = sizeof(fs_block_q8_0_t);
      blk_elems = FS_QK8_0;
    } else if (desc->dtype == FS_DTYPE_Q4_0) {
      blk_bytes = sizeof(fs_block_q4_0_t);
      blk_elems = FS_QK8_0;
    } else {
      blk_bytes = sizeof(fs_block_q4_k_t);
      blk_elems = FS_QK_K;
    }
    elem = 1u; /* placeholder; span is block-based below */
  } else {
    switch (desc->dtype) {
      case FS_DTYPE_F32: elem = sizeof(float); break;
      case FS_DTYPE_F16: elem = sizeof(uint16_t); break;
      default:           elem = sizeof(int8_t); break; /* FS_DTYPE_I8 */
    }
  }
  if (is_quant && (desc->ne[0] <= 0 || (static_cast<uint64_t>(desc->ne[0]) % blk_elems) != 0u)) {
    return FS_ERR_INVALID_ARG;
  }
  for (int i = 0; i < 4; ++i) {
    if (desc->ne[i] <= 0 || desc->ne[i] > static_cast<int64_t>(UINT32_MAX)) {
      return (desc->ne[i] > static_cast<int64_t>(UINT32_MAX)) ? FS_ERR_OVERFLOW : FS_ERR_INVALID_ARG;
    }
  }
  size_t want_nb = is_quant ? blk_bytes : elem;
  if (desc->nb[0] != want_nb) {
    return FS_ERR_INVALID_ARG;
  }
  for (int i = 1; i < 4; ++i) {
    size_t factor = static_cast<size_t>(desc->ne[i - 1]);
    if (i == 1 && is_quant) {
      factor /= blk_elems;
    }
    size_t expect = 0u;
    if (!ggml_fs_mul_checked(desc->nb[i - 1], factor, &expect)) {
      return FS_ERR_OVERFLOW;
    }
    if (desc->nb[i] != expect) {
      return FS_ERR_INVALID_ARG;
    }
  }
  /* Total byte span with overflow checks (quant: blocks * block bytes). */
  size_t span = 1u;
  if (!ggml_fs_mul_checked(span, static_cast<size_t>(desc->ne[0]), &span)) {
    return FS_ERR_OVERFLOW;
  }
  if (is_quant) {
    span /= blk_elems;
  }
  for (int i = 1; i < 4; ++i) {
    if (!ggml_fs_mul_checked(span, static_cast<size_t>(desc->ne[i]), &span)) {
      return FS_ERR_OVERFLOW;
    }
  }
  if (is_quant ? !ggml_fs_mul_checked(span, blk_bytes, &span)
               : !ggml_fs_mul_checked(span, elem, &span)) {
    return FS_ERR_OVERFLOW;
  }
  if (span == 0u) {
    return FS_ERR_OVERFLOW;
  }
  size_t end = buf->offset;
  if (span > static_cast<size_t>(-1) - end) {
    return FS_ERR_OVERFLOW;
  }
  end += span;
  if (end > buf->size) {
    return FS_ERR_OVERFLOW;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(buf->host_ptr) + buf->offset;
  const size_t    align = is_quant ? 2u : elem;
  if ((base % align) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  if (buf->min_align > 0u && (base % buf->min_align) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  return FS_OK;
}

static fs_status_t ggml_fs_node_to_op(const ggml_fs_backend_t* backend,
                                      uint32_t                 op_id,
                                      const ggml_fs_node_t*    node,
                                      fs_op_desc_t*            out_op) {
  if (!backend || !node || !out_op || !node->dst) {
    return FS_ERR_INVALID_ARG;
  }
  fs_status_t st = ggml_fs_validate_desc(node->dst, 1 /* dst is always a FP activation */);
  if (st != FS_OK) {
    return st;
  }
  std::memset(out_op, 0, sizeof(*out_op));
  out_op->op_id         = op_id;
  out_op->phase         = node->phase_hint;
  out_op->route_flags   = node->route_flags;
  out_op->preferred_dev = node->preferred_dev;
  out_op->aux_param     = node->aux_param;
  out_op->pos_offset    = node->pos_offset;
  out_op->output        = node->dst->buf;
  out_op->act_dtype     = node->dst->dtype;
  out_op->label         = node->dst->name;

  const fs_topology_t* topo = fs_context_topology(backend->ctx);
  const uint32_t       prefill_thresh =
      (topo && topo->prefill_m_threshold > 0u) ? topo->prefill_m_threshold : FS_DEFAULT_PREFILL_M;

  switch (node->op) {
    case GGML_FS_OP_MUL_MAT: {
      /* GGML convention: src0 is W[K, N] (ne0=K, ne1=N), src1 is X[K, M] (ne0=K, ne1=M) */
      if (!node->src0 || !node->src1) {
        return FS_ERR_INVALID_ARG;
      }
      if ((st = ggml_fs_validate_desc(node->src0, 0)) != FS_OK) {
        return st;
      }
      if ((st = ggml_fs_validate_desc(node->src1, 1)) != FS_OK) {
        return st;
      }
      if (node->src0->ne[0] != node->src1->ne[0]) {
        return FS_ERR_INVALID_ARG;
      }
      const uint32_t k_dim = static_cast<uint32_t>(node->src0->ne[0]);
      const uint32_t n_dim = static_cast<uint32_t>(node->src0->ne[1]);
      const uint32_t m_dim = static_cast<uint32_t>(node->src1->ne[1]);
      out_op->m_dim        = m_dim;
      out_op->k_dim        = k_dim;
      out_op->n_dim        = n_dim;
      out_op->act_dtype    = node->src1->dtype;
      out_op->weight_dtype = node->src0->dtype;
      out_op->input_a      = node->src1->buf;
      out_op->input_b      = node->src0->buf;
      if (node->phase_hint == FS_PHASE_PREFILL || m_dim >= prefill_thresh) {
        out_op->type = FS_OP_PREFILL_GEMM;
      } else {
        out_op->type = FS_OP_DECODE_GEMV;
      }
      return FS_OK;
    }

    case GGML_FS_OP_SWIGLU: {
      if (!node->src0 || !node->src1 || !node->src2 || !node->src3) {
        return FS_ERR_INVALID_ARG;
      }
      if ((st = ggml_fs_validate_desc(node->src0, 1)) != FS_OK) {
        return st;
      }
      if ((st = ggml_fs_validate_desc(node->src1, 0)) != FS_OK) {
        return st;
      }
      if ((st = ggml_fs_validate_desc(node->src2, 0)) != FS_OK) {
        return st;
      }
      if ((st = ggml_fs_validate_desc(node->src3, 0)) != FS_OK) {
        return st;
      }
      if (node->src0->ne[0] != node->src1->ne[0] || node->src0->ne[0] != node->src2->ne[0] ||
          node->src1->ne[1] != node->src2->ne[1]) {
        return FS_ERR_INVALID_ARG;
      }
      out_op->type         = FS_OP_SWIGLU;
      out_op->m_dim        = static_cast<uint32_t>(node->src0->ne[1]);
      out_op->k_dim        = static_cast<uint32_t>(node->src0->ne[0]);
      out_op->h_dim        = static_cast<uint32_t>(node->src1->ne[1]);
      out_op->n_dim        = static_cast<uint32_t>(node->src3->ne[1]);
      out_op->act_dtype    = node->src0->dtype;
      out_op->weight_dtype = node->src1->dtype;
      out_op->input_a      = node->src0->buf; /* X */
      out_op->input_b      = node->src1->buf; /* W_gate */
      out_op->input_c      = node->src2->buf; /* W_up */
      out_op->input_d      = node->src3->buf; /* W_down */
      return FS_OK;
    }

    case GGML_FS_OP_SOFT_MAX: {
      if (!node->src0) return FS_ERR_INVALID_ARG;
      if ((st = ggml_fs_validate_desc(node->src0, 1)) != FS_OK) {
        return st;
      }
      out_op->type      = FS_OP_ATTN_SOFTMAX;
      out_op->n_dim     = static_cast<uint32_t>(node->src0->ne[0]);
      out_op->m_dim     = static_cast<uint32_t>(node->src0->ne[1]);
      out_op->act_dtype = node->src0->dtype;
      out_op->input_a   = node->src0->buf;
      return FS_OK;
    }

    case GGML_FS_OP_ROPE: {
      if (!node->src0) return FS_ERR_INVALID_ARG;
      if ((st = ggml_fs_validate_desc(node->src0, 1)) != FS_OK) {
        return st;
      }
      out_op->type      = FS_OP_ROPE;
      out_op->n_dim     = static_cast<uint32_t>(node->src0->ne[0]);
      out_op->m_dim     = static_cast<uint32_t>(node->src0->ne[1]);
      out_op->h_dim     = static_cast<uint32_t>(node->src0->ne[2]);
      out_op->act_dtype = node->src0->dtype;
      out_op->input_a   = node->src0->buf;
      return FS_OK;
    }

    case GGML_FS_OP_RMS_NORM: {
      if (!node->src0) return FS_ERR_INVALID_ARG;
      if ((st = ggml_fs_validate_desc(node->src0, 1)) != FS_OK) {
        return st;
      }
      if (node->src1 && (st = ggml_fs_validate_desc(node->src1, 0)) != FS_OK) {
        return st;
      }
      out_op->type         = FS_OP_RMS_NORM;
      out_op->n_dim        = static_cast<uint32_t>(node->src0->ne[0]);
      out_op->m_dim        = static_cast<uint32_t>(node->src0->ne[1]);
      out_op->act_dtype    = node->src0->dtype;
      out_op->weight_dtype = node->src1 ? node->src1->dtype : FS_DTYPE_F32;
      out_op->input_a      = node->src0->buf;
      out_op->input_b      = node->src1 ? node->src1->buf : nullptr;
      return FS_OK;
    }

    case GGML_FS_OP_SILU:
    case GGML_FS_OP_GELU: {
      if (!node->src0) return FS_ERR_INVALID_ARG;
      if ((st = ggml_fs_validate_desc(node->src0, 1)) != FS_OK) {
        return st;
      }
      out_op->type       = FS_OP_ELEMENTWISE;
      out_op->n_dim      = static_cast<uint32_t>(node->src0->ne[0]);
      out_op->m_dim      = static_cast<uint32_t>(node->src0->ne[1]);
      out_op->act_dtype  = node->src0->dtype;
      out_op->activation = (node->op == GGML_FS_OP_SILU) ? FS_ACT_SILU : FS_ACT_GELU;
      out_op->input_a    = node->src0->buf;
      return FS_OK;
    }

    case GGML_FS_OP_IM2COL: {
      if (!node->src0 || !node->src1) return FS_ERR_INVALID_ARG;
      if ((st = ggml_fs_validate_desc(node->src0, 0)) != FS_OK) {
        return st;
      }
      if ((st = ggml_fs_validate_desc(node->src1, 1)) != FS_OK) {
        return st;
      }
      if (node->src0->ne[0] != node->src1->ne[0]) {
        return FS_ERR_INVALID_ARG;
      }
      out_op->type         = FS_OP_VISION_CONV;
      out_op->phase        = FS_PHASE_VISION;
      out_op->k_dim        = static_cast<uint32_t>(node->src0->ne[0]);
      out_op->n_dim        = static_cast<uint32_t>(node->src0->ne[1]);
      out_op->m_dim        = static_cast<uint32_t>(node->src1->ne[1]);
      out_op->act_dtype    = node->src1->dtype;
      out_op->weight_dtype = node->src0->dtype;
      out_op->input_a      = node->src1->buf;
      out_op->input_b      = node->src0->buf;
      return FS_OK;
    }

    case GGML_FS_OP_NONE:
    default:
      return FS_ERR_UNSUPPORTED;
  }
}

extern "C" {

ggml_fs_backend_t* ggml_fs_backend_init(const fs_config_t* cfg) {
  auto* backend = static_cast<ggml_fs_backend_t*>(std::calloc(1u, sizeof(ggml_fs_backend_t)));
  if (!backend) {
    return nullptr;
  }
  if (fs_context_create(cfg, &backend->ctx) != FS_OK) {
    std::free(backend);
    return nullptr;
  }
  return backend;
}

void ggml_fs_backend_free(ggml_fs_backend_t* backend) {
  if (!backend) {
    return;
  }
  fs_context_destroy(backend->ctx);
  std::free(backend);
}

const char* ggml_fs_backend_name(const ggml_fs_backend_t* backend) {
  (void)backend;
  return "FreeSilicon";
}

int ggml_fs_backend_is_mock(const ggml_fs_backend_t* backend) {
  return backend ? fs_context_is_mock(backend->ctx) : 0;
}

fs_context_t* ggml_fs_backend_context(ggml_fs_backend_t* backend) {
  return backend ? backend->ctx : nullptr;
}

fs_status_t ggml_fs_buffer_alloc(ggml_fs_backend_t* backend,
                                 size_t             nbytes,
                                 fs_dev_t           initial_owner,
                                 uint32_t           flags,
                                 fs_dmabuf_t**      out_buf) {
  if (!backend || !backend->ctx || !out_buf) {
    return FS_ERR_INVALID_ARG;
  }
  return fs_buffer_alloc(backend->ctx, nbytes, initial_owner, flags, out_buf);
}

void ggml_fs_buffer_free(ggml_fs_backend_t* backend, fs_dmabuf_t* buf) {
  if (!backend || !backend->ctx || !buf) {
    return;
  }
  fs_buffer_release(backend->ctx, buf);
}

int ggml_fs_supports_node(const ggml_fs_backend_t* backend, const ggml_fs_node_t* node) {
  if (!backend || !node) {
    return 0;
  }
  fs_op_desc_t op;
  return ggml_fs_node_to_op(backend, 0u, node, &op) == FS_OK ? 1 : 0;
}

/* calloc-backed op array: std::vector would throw with -fno-exceptions. */
static fs_op_desc_t* ggml_fs_alloc_ops(uint32_t n_nodes) {
  if (n_nodes == 0u || n_nodes > static_cast<uint32_t>(static_cast<size_t>(-1) / sizeof(fs_op_desc_t))) {
    return nullptr;
  }
  return static_cast<fs_op_desc_t*>(std::calloc(n_nodes, sizeof(fs_op_desc_t)));
}

fs_status_t ggml_fs_graph_plan(ggml_fs_backend_t*      backend,
                               const ggml_fs_cgraph_t* cgraph,
                               fs_plan_t**             out_plan) {
  if (!backend || !backend->ctx || !cgraph || !cgraph->nodes || cgraph->n_nodes == 0u ||
      !out_plan) {
    return FS_ERR_INVALID_ARG;
  }
  fs_op_desc_t* ops = ggml_fs_alloc_ops(cgraph->n_nodes);
  if (!ops) {
    return FS_ERR_NO_MEMORY;
  }
  for (uint32_t i = 0; i < cgraph->n_nodes; ++i) {
    fs_status_t st = ggml_fs_node_to_op(backend, i, &cgraph->nodes[i], &ops[i]);
    if (st != FS_OK) {
      std::free(ops);
      return st;
    }
  }
  fs_status_t st = fs_plan_create(backend->ctx, ops, cgraph->n_nodes, out_plan);
  std::free(ops);
  return st;
}

fs_status_t ggml_fs_graph_compute(ggml_fs_backend_t*      backend,
                                  const ggml_fs_cgraph_t* cgraph,
                                  fs_plan_t**             out_plan_opt) {
  if (!backend || !backend->ctx || !cgraph || !cgraph->nodes || cgraph->n_nodes == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  fs_op_desc_t* ops = ggml_fs_alloc_ops(cgraph->n_nodes);
  if (!ops) {
    return FS_ERR_NO_MEMORY;
  }
  for (uint32_t i = 0; i < cgraph->n_nodes; ++i) {
    fs_status_t st = ggml_fs_node_to_op(backend, i, &cgraph->nodes[i], &ops[i]);
    if (st != FS_OK) {
      std::free(ops);
      return st;
    }
  }

  fs_plan_t*  plan = nullptr;
  fs_status_t st   = fs_plan_create(backend->ctx, ops, cgraph->n_nodes, &plan);
  if (st != FS_OK) {
    std::free(ops);
    return st;
  }

  st = fs_execute_plan(backend->ctx, plan, ops, cgraph->n_nodes);
  std::free(ops);
  if (st != FS_OK) {
    fs_plan_destroy(plan);
    return st;
  }

  if (out_plan_opt) {
    *out_plan_opt = plan;
  } else {
    fs_plan_destroy(plan);
  }
  return FS_OK;
}

fs_status_t ggml_fs_get_telemetry(const ggml_fs_backend_t* backend, fs_telemetry_t* out_telemetry) {
  if (!backend || !backend->ctx || !out_telemetry) {
    return FS_ERR_INVALID_ARG;
  }
  return fs_context_get_telemetry(backend->ctx, out_telemetry);
}

int ggml_fs_sme2_available(void) {
  return fs_sme2_probe().usable ? 1 : 0;
}

size_t ggml_fs_sme2_svl_bytes(void) {
  return fs_sme2_probe().usable ? fs_sme2_svl_bytes() : 0u;
}

fs_status_t ggml_fs_mul_mat_sme2(const void* src0,
                                 fs_dtype_t  src0_dtype,
                                 size_t      src0_row_bytes,
                                 const void* src1,
                                 fs_dtype_t  src1_dtype,
                                 size_t      src1_row_bytes,
                                 void*       dst,
                                 fs_dtype_t  dst_dtype,
                                 size_t      dst_row_bytes,
                                 uint32_t    m_dim,
                                 uint32_t    n_dim,
                                 uint32_t    k_dim,
                                 uint32_t    n_threads) {
  return fs_sme2_gemm_direct(src0, src0_dtype, src0_row_bytes, src1, src1_dtype, src1_row_bytes,
                             dst, dst_dtype, dst_row_bytes, m_dim, n_dim, k_dim, n_threads,
                             nullptr);
}

} /* extern "C" */
