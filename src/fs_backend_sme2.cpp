/*
 * freesched ARMv9 SME2 CPU backend (FS_DEV_CPU_SME2).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * GEMM shapes C[M,N] = A[M,K] @ B[N,K]^T map onto ZA outer products:
 *
 *   - F32 / F16 / Q4_0 weights, and Q8_0 with float activations: FMOPA on FP32
 *     panels (1 row panel x 4 column panels). Q8_0 dequantizes while it packs.
 *   - I8 weights, and Q8_0 with INT8-valued activations: 4-way SMOPA (4 row panels x
 *     1 column panel). Activations arrive as F32/F16, so each row is split into
 *     signed base-256 digits times a power-of-two unit. One digit is enough when the
 *     row already holds INT8 values; I8 uses four digits (30 bits) otherwise.
 *
 * I8 results are bit-identical to the reference: SMOPA is used only when the
 * digit split is lossless, and the remaining rows take an FP64 lane kernel that
 * performs the reference's operations in the reference's order.
 *
 * Buffers are used in place through fs_dmabuf_t::host_ptr, which already points
 * at the usable bytes (fs_dmabuf_t::offset locates them inside the dmabuf_fd).
 * DMA_BUF_IOCTL_SYNC bracketing and ownership stay with fs_buffer_handoff().
 */
#include "fs_internal.h"
#include "fs_sme2_kernels.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

constexpr size_t kTiles        = 4u;   /* ZA0.S - ZA3.S */
constexpr size_t kMaxLimbs     = 4u;   /* base-256 digits per activation */
constexpr size_t kChunkPanels  = 16u;  /* row panels sharing one packing of B */
constexpr size_t kExactLanes   = 8u;
constexpr size_t kQ8BlockWords = FS_QK8_0 / 4u;

/* Bounds both the INT32 ZA accumulator and the 53-bit FP64 recombination. */
constexpr size_t kMaxExactK = 65535u;

/* Uninitialized 64-byte aligned scratch; data == nullptr after a failed allocation. */
template <typename T>
struct scratch {
  T* data = nullptr;

  explicit scratch(size_t count) {
    void* ptr = nullptr;
    if (count <= SIZE_MAX / sizeof(T) &&
        posix_memalign(&ptr, 64u, count == 0u ? 64u : count * sizeof(T)) == 0) {
      data = static_cast<T*>(ptr);
    }
  }
  ~scratch() { std::free(data); }
  scratch(const scratch&)            = delete;
  scratch& operator=(const scratch&) = delete;
};

size_t min_size(size_t a, size_t b) { return a < b ? a : b; }

size_t div_ceil(size_t a, size_t b) { return (a + b - 1u) / b; }

bool has_host(const fs_dmabuf_t* buf) { return buf != nullptr && buf->host_ptr != nullptr; }

/* FP32 view of `count` activations; converts through tmp only for F16. */
const float* load_act(const fs_dmabuf_t* buf, fs_dtype_t dtype, size_t first, size_t count,
                      float* tmp) {
  if (dtype != FS_DTYPE_F16) {
    return static_cast<const float*>(buf->host_ptr) + first;
  }
  const uint16_t* src = static_cast<const uint16_t*>(buf->host_ptr) + first;
  for (size_t i = 0; i < count; ++i) {
    tmp[i] = fs_f16_to_f32(src[i]);
  }
  return tmp;
}

/* src may alias the destination when the output is FP32. */
void store_act(const fs_op_desc_t* op, fs_activation_t act, size_t first, const float* src,
               size_t count) {
  if (op->act_dtype == FS_DTYPE_F16) {
    uint16_t* dst = static_cast<uint16_t*>(op->output->host_ptr) + first;
    for (size_t i = 0; i < count; ++i) {
      dst[i] = fs_f32_to_f16(fs_ref_apply_activation(src[i], act));
    }
    return;
  }
  float* dst = static_cast<float*>(op->output->host_ptr) + first;
  if (act == FS_ACT_NONE) {
    if (dst != src) {
      std::memcpy(dst, src, count * sizeof(float));
    }
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    dst[i] = fs_ref_apply_activation(src[i], act);
  }
}

/* Largest |a[i]| as raw FP32 bits; >= kInfBits when any value is Inf or NaN. */
constexpr uint32_t kInfBits = 0x7f800000u;

uint32_t max_abs_bits(const float* a, size_t count) {
  uint32_t max_bits = 0u;
  for (size_t i = 0; i < count; ++i) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &a[i], sizeof(bits));
    bits &= 0x7fffffffu;
    max_bits = bits > max_bits ? bits : max_bits;
  }
  return max_bits;
}

/* -------------------------------------------------------------------------
 * FP32 FMOPA GEMM
 * ------------------------------------------------------------------------- */

/* FP32 view of F32/F16/Q4_0 weight rows [n0, n0 + rows); converts through tmp when needed. */
const float* load_weight_rows(const fs_op_desc_t* op, size_t n0, size_t rows, float* tmp) {
  const size_t k_dim = op->k_dim;
  if (op->weight_dtype == FS_DTYPE_F32) {
    return static_cast<const float*>(op->input_b->host_ptr) + n0 * k_dim;
  }
  if (op->weight_dtype == FS_DTYPE_F16) {
    const uint16_t* src = static_cast<const uint16_t*>(op->input_b->host_ptr) + n0 * k_dim;
    for (size_t i = 0; i < rows * k_dim; ++i) {
      tmp[i] = fs_f16_to_f32(src[i]);
    }
    return tmp;
  }
  const size_t           blocks = k_dim / FS_QK8_0;
  const fs_block_q4_0_t* blk =
      static_cast<const fs_block_q4_0_t*>(op->input_b->host_ptr) + n0 * blocks;
  for (size_t i = 0; i < rows * blocks; ++i) {
    const float scale = fs_f16_to_f32(blk[i].d);
    float*      dst   = tmp + i * FS_QK8_0;
    for (size_t j = 0; j < FS_QK8_0 / 2u; ++j) {
      const int packed              = blk[i].qs[j];
      dst[j]                        = scale * static_cast<float>((packed & 0x0f) - 8);
      dst[j + FS_QK8_0 / 2u]        = scale * static_cast<float>((packed >> 4) - 8);
    }
  }
  return tmp;
}

/* Packs weight rows [n0, n0 + nc) as K groups of kTiles FP32 vectors. */
void pack_f32_weights(const fs_op_desc_t* op, size_t n0, size_t nc, size_t svl, float* row_tmp,
                      float* b_pack) {
  const size_t k_dim = op->k_dim;
  const size_t lanes = svl / 4u;
  if (op->weight_dtype == FS_DTYPE_Q8_0) {
    const size_t           blocks = k_dim / FS_QK8_0;
    const fs_block_q8_0_t* blk =
        static_cast<const fs_block_q8_0_t*>(op->input_b->host_ptr) + n0 * blocks;
    for (size_t c = 0; c < nc; c += lanes) {
      fs_sme2_transpose_q8_0(blk + c * blocks, blocks * sizeof(*blk), blocks,
                             min_size(lanes, nc - c), b_pack + c, kTiles * svl);
    }
    return;
  }
  const float* b = load_weight_rows(op, n0, nc, row_tmp);
  for (size_t c = 0; c < nc; c += lanes) {
    fs_sme2_transpose_words(b + c * k_dim, k_dim * 4u, k_dim * 4u, min_size(lanes, nc - c),
                            b_pack + c, kTiles * svl);
  }
}

/* Computes output rows [m_begin, M). */
bool gemm_fmopa(const fs_op_desc_t* op, size_t svl, size_t m_begin) {
  const size_t lanes   = svl / 4u;
  const size_t cols    = kTiles * lanes;
  const size_t m_dim   = op->m_dim;
  const size_t n_dim   = op->n_dim;
  const size_t k_dim   = op->k_dim;
  const size_t chunk   = min_size(kChunkPanels * lanes, m_dim - m_begin);
  const bool   f16_act = op->act_dtype == FS_DTYPE_F16;
  const bool   b_conv  = op->weight_dtype == FS_DTYPE_F16 || op->weight_dtype == FS_DTYPE_Q4_0;

  scratch<float> a_pack(div_ceil(chunk, lanes) * lanes * k_dim);
  scratch<float> b_pack(cols * k_dim);
  scratch<float> a_tmp(f16_act ? chunk * k_dim : 0u);
  scratch<float> b_tmp(b_conv ? min_size(cols, n_dim) * k_dim : 0u);
  scratch<float> c_tmp(f16_act ? lanes * cols : 0u);
  if (!a_pack.data || !b_pack.data || !a_tmp.data || !b_tmp.data || !c_tmp.data) {
    return false;
  }

  for (size_t m0 = m_begin; m0 < m_dim; m0 += chunk) {
    const size_t rows = min_size(chunk, m_dim - m0);
    const float* a    = load_act(op->input_a, op->act_dtype, m0 * k_dim, rows * k_dim, a_tmp.data);
    if (op->weight_dtype == FS_DTYPE_Q8_0 && max_abs_bits(a, rows * k_dim) >= kInfBits) {
      return false; /* NaN/Inf activations: the reference defines propagation */
    }
    for (size_t r = 0; r < rows; r += lanes) {
      fs_sme2_transpose_words(a + r * k_dim, k_dim * 4u, k_dim * 4u, min_size(lanes, rows - r),
                              a_pack.data + r * k_dim, svl);
    }
    for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
      const size_t nc = min_size(cols, n_dim - n0);
      pack_f32_weights(op, n0, nc, svl, b_tmp.data, b_pack.data);
      for (size_t r = 0; r < rows; r += lanes) {
        const size_t nr    = min_size(lanes, rows - r);
        const size_t first = (m0 + r) * n_dim + n0;
        float*       dst   = c_tmp.data;
        size_t       ldc   = cols;
        if (!f16_act) {
          dst = static_cast<float*>(op->output->host_ptr) + first;
          ldc = n_dim;
        }
        fs_sme2_fmopa_tile(k_dim, a_pack.data + r * k_dim, b_pack.data, dst, ldc * 4u, nr, nc);
        if (f16_act || op->activation != FS_ACT_NONE) {
          for (size_t i = 0; i < nr; ++i) {
            store_act(op, op->activation, first + i * n_dim, dst + i * ldc, nc);
          }
        }
      }
    }
  }
  return true;
}

/* -------------------------------------------------------------------------
 * INT8 / Q8_0 SMOPA GEMM
 * ------------------------------------------------------------------------- */

/*
 * Splits one row into `limbs` signed base-256 digit rows of k_dim bytes:
 *   a[k] == unit * sum(digits[l][k] * 256^l)
 * Returns false for non-finite input or when any value would be rounded.
 */
bool split_row(const float* a, size_t k_dim, size_t limbs, int8_t* digits, double* unit) {
  const uint32_t max_bits = max_abs_bits(a, k_dim);
  if (max_bits >= kInfBits) {
    return false;
  }
  float max_abs = 0.0f;
  int   exp2    = 0;
  std::memcpy(&max_abs, &max_bits, sizeof(max_abs));
  (void)std::frexp(max_abs, &exp2); /* max_abs < 2^exp2 */

  /* One digit: try plain integers first so that -128 stays representable. */
  const int    tries      = limbs == 1u ? 2 : 1;
  const int    shift_hi   = (limbs == 1u ? 7 : 30) - exp2;
  const double digit_low  = limbs == 1u ? -128.0 : -1073741824.0;
  const double digit_high = limbs == 1u ? 127.0 : 1073741824.0;
  for (int t = 0; t < tries; ++t) {
    const int    shift = (limbs == 1u && t == 0) ? 0 : shift_hi;
    const double scale = std::ldexp(1.0, shift);
    int          lossy = 0;
    if (max_abs * scale > 1073741824.0) {
      continue;
    }
    for (size_t k = 0; k < k_dim; ++k) {
      const double x = static_cast<double>(a[k]) * scale;
      const double r = std::nearbyint(x);
      lossy |= static_cast<int>(r != x) | static_cast<int>(r < digit_low) |
               static_cast<int>(r > digit_high);
      int32_t q = static_cast<int32_t>(r);
      for (size_t l = 0; l < limbs; ++l) {
        const int8_t d          = static_cast<int8_t>(q & 0xff);
        digits[l * k_dim + k]   = d;
        q                       = (q - d) / 256;
      }
    }
    if (lossy == 0) {
      *unit = std::ldexp(1.0, -shift);
      return true;
    }
  }
  return false;
}

bool split_rows(const float* a, size_t rows, size_t k_dim, size_t limbs, int8_t* digits,
                double* units) {
  for (size_t m = 0; m < rows; ++m) {
    if (!split_row(a + m * k_dim, k_dim, limbs, digits + m * limbs * k_dim, &units[m])) {
      return false;
    }
  }
  return true;
}

/*
 * I8 rows whose activations do not fit a 31-bit grid. The FP32 x INT8 product is
 * exact in FP64 and every lane accumulates in K order, so this matches the
 * reference bit for bit while running kExactLanes outputs at once.
 */
void gemm_i8_exact_lanes(const fs_op_desc_t* op, const float* a, size_t m0, size_t rows) {
  const size_t  n_dim = op->n_dim;
  const size_t  k_dim = op->k_dim;
  const int8_t* b     = static_cast<const int8_t*>(op->input_b->host_ptr);
  for (size_t m = 0; m < rows; ++m) {
    const float* a_row = a + m * k_dim;
    for (size_t n0 = 0; n0 < n_dim; n0 += kExactLanes) {
      const size_t nc               = min_size(kExactLanes, n_dim - n0);
      double       acc[kExactLanes] = {};
      for (size_t k = 0; k < k_dim; ++k) {
        const double x = static_cast<double>(a_row[k]);
        for (size_t j = 0; j < nc; ++j) {
          acc[j] += x * static_cast<double>(b[(n0 + j) * k_dim + k]);
        }
      }
      float out[kExactLanes];
      for (size_t j = 0; j < nc; ++j) {
        out[j] = static_cast<float>(acc[j]);
      }
      store_act(op, op->activation, (m0 + m) * n_dim + n0, out, nc);
    }
  }
}

/* Packs weight rows [n0, n0 + nc) as 4-byte K groups; Q8_0 also yields block scales. */
void pack_int8_weights(const fs_op_desc_t* op, size_t n0, size_t nc, size_t svl, int8_t* row_tmp,
                       int8_t* b_pack, float* scales) {
  const size_t  k_dim = op->k_dim;
  const size_t  lanes = svl / 4u;
  const int8_t* src   = row_tmp;
  if (op->weight_dtype == FS_DTYPE_I8) {
    src = static_cast<const int8_t*>(op->input_b->host_ptr) + n0 * k_dim;
  } else {
    const size_t           blocks = k_dim / FS_QK8_0;
    const fs_block_q8_0_t* blk =
        static_cast<const fs_block_q8_0_t*>(op->input_b->host_ptr) + n0 * blocks;
    std::memset(scales, 0, blocks * svl);
    for (size_t n = 0; n < nc; ++n) {
      for (size_t i = 0; i < blocks; ++i) {
        scales[i * lanes + n] = fs_f16_to_f32(blk[n * blocks + i].d);
        std::memcpy(row_tmp + n * k_dim + i * FS_QK8_0, blk[n * blocks + i].qs, FS_QK8_0);
      }
    }
  }
  fs_sme2_transpose_words(src, k_dim, k_dim, nc, b_pack, svl);
}

/* Recombines digit rows into FP32: unit * sum(tile[l] * 256^l). */
void combine_i32(const int32_t* const* tile, size_t limbs, double unit, size_t cols, float* out) {
  if (limbs == 1u) {
    for (size_t n = 0; n < cols; ++n) {
      out[n] = static_cast<float>(static_cast<double>(tile[0][n]) * unit);
    }
    return;
  }
  for (size_t n = 0; n < cols; ++n) {
    const int64_t sum = static_cast<int64_t>(tile[0][n]) +
                        static_cast<int64_t>(tile[1][n]) * 256 +
                        static_cast<int64_t>(tile[2][n]) * 65536 +
                        static_cast<int64_t>(tile[3][n]) * 16777216;
    out[n] = static_cast<float>(static_cast<double>(sum) * unit);
  }
}

void scale_f32(const float* tile, double unit, size_t cols, float* out) {
  for (size_t n = 0; n < cols; ++n) {
    out[n] = static_cast<float>(static_cast<double>(tile[n]) * unit);
  }
}

/* Q8_0 chunks whose activations are not INT8-valued continue on gemm_fmopa(). */
bool gemm_smopa(const fs_op_desc_t* op, size_t svl, fs_sme2_path_t* path) {
  const size_t lanes  = svl / 4u;
  const size_t m_dim  = op->m_dim;
  const size_t n_dim  = op->n_dim;
  const size_t k_dim  = op->k_dim;
  const size_t words  = div_ceil(k_dim, 4u);
  const size_t panel  = kTiles * lanes; /* digit rows per kernel call */
  const size_t chunk  = min_size(kChunkPanels * lanes, m_dim);
  const bool   is_q8  = op->weight_dtype == FS_DTYPE_Q8_0;
  const size_t blocks = is_q8 ? k_dim / FS_QK8_0 : 0u;
  const size_t planes = is_q8 ? 1u : kMaxLimbs;

  scratch<float>   a_tmp(op->act_dtype == FS_DTYPE_F16 ? chunk * k_dim : 0u);
  scratch<int8_t>  digits(chunk * planes * k_dim);
  scratch<double>  units(chunk);
  scratch<int8_t>  a_pack(div_ceil(chunk * planes, panel) * kTiles * svl * words);
  scratch<int8_t>  b_tmp(is_q8 ? min_size(lanes, n_dim) * k_dim : 0u);
  scratch<int8_t>  b_pack(svl * words);
  scratch<float>   scales(blocks * lanes);
  scratch<int32_t> acc_i32(is_q8 ? 0u : panel * lanes);
  scratch<float>   acc_f32(is_q8 ? panel * lanes : 0u);
  scratch<float>   out(lanes);
  if (!a_tmp.data || !digits.data || !units.data || !a_pack.data || !b_tmp.data || !b_pack.data ||
      !scales.data || !acc_i32.data || !acc_f32.data || !out.data) {
    return false;
  }

  /* Offset of digit row v in the kernels' out[row][tile][lane] layout. */
  const auto tile_row = [lanes](size_t v) { return ((v % lanes) * kTiles + v / lanes) * lanes; };

  *path = FS_SME2_PATH_SMOPA;
  for (size_t m0 = 0; m0 < m_dim; m0 += chunk) {
    const size_t rows  = min_size(chunk, m_dim - m0);
    const float* a     = load_act(op->input_a, op->act_dtype, m0 * k_dim, rows * k_dim, a_tmp.data);
    size_t       limbs = 1u;
    if ((!is_q8 && k_dim > kMaxExactK) ||
        !split_rows(a, rows, k_dim, limbs, digits.data, units.data)) {
      if (is_q8) {
        *path = FS_SME2_PATH_FMOPA;
        return gemm_fmopa(op, svl, m0);
      }
      limbs = kMaxLimbs;
      if (k_dim > kMaxExactK || !split_rows(a, rows, k_dim, limbs, digits.data, units.data)) {
        gemm_i8_exact_lanes(op, a, m0, rows);
        *path = FS_SME2_PATH_EXACT_LANES;
        continue;
      }
    }

    const size_t digit_rows = rows * limbs;
    for (size_t v = 0; v < digit_rows; v += lanes) {
      const size_t p = v / panel;
      const size_t t = (v % panel) / lanes;
      fs_sme2_transpose_words(digits.data + v * k_dim, k_dim, k_dim,
                              min_size(lanes, digit_rows - v),
                              a_pack.data + (p * words * kTiles + t) * svl, kTiles * svl);
    }

    for (size_t n0 = 0; n0 < n_dim; n0 += lanes) {
      const size_t nc = min_size(lanes, n_dim - n0);
      pack_int8_weights(op, n0, nc, svl, b_tmp.data, b_pack.data, scales.data);
      for (size_t v0 = 0; v0 < digit_rows; v0 += panel) {
        const size_t  nv        = min_size(panel, digit_rows - v0);
        const size_t  tile_rows = min_size(lanes, nv);
        const int8_t* ap        = a_pack.data + (v0 / panel) * words * kTiles * svl;
        if (is_q8) {
          std::memset(acc_f32.data, 0, panel * lanes * sizeof(float));
          fs_sme2_smopa_tile_scaled(blocks, kQ8BlockWords, ap, b_pack.data, scales.data,
                                    acc_f32.data, tile_rows);
        } else {
          fs_sme2_smopa_tile_i32(words, ap, b_pack.data, acc_i32.data, tile_rows);
        }
        for (size_t v = 0; v < nv; v += limbs) {
          const size_t m = (v0 + v) / limbs;
          if (is_q8) {
            scale_f32(acc_f32.data + tile_row(v), units.data[m], nc, out.data);
          } else {
            const int32_t* digit[kMaxLimbs] = {};
            for (size_t l = 0; l < limbs; ++l) {
              digit[l] = acc_i32.data + tile_row(v + l);
            }
            combine_i32(digit, limbs, units.data[m], nc, out.data);
          }
          store_act(op, op->activation, (m0 + m) * n_dim + n0, out.data, nc);
        }
      }
    }
  }
  return true;
}

/* Returns false when the reference must handle the op (shape, dtype, or scratch). */
bool run_gemm(const fs_op_desc_t* op, fs_sme2_path_t* path) {
  if (!has_host(op->input_a) || !has_host(op->input_b) || !has_host(op->output) ||
      op->m_dim == 0u || op->n_dim == 0u || op->k_dim == 0u || !fs_sme2_thread_ready()) {
    return false;
  }
  const bool blocked = op->weight_dtype == FS_DTYPE_Q8_0 || op->weight_dtype == FS_DTYPE_Q4_0;
  if (blocked && (op->k_dim % FS_QK8_0) != 0u) {
    return false;
  }
  /* Read per call: Linux lets each thread select its own streaming vector length. */
  const size_t svl = fs_sme2_svl_bytes();
  switch (op->weight_dtype) {
    case FS_DTYPE_F32:
    case FS_DTYPE_F16:
    case FS_DTYPE_Q4_0:
      *path = FS_SME2_PATH_FMOPA;
      return gemm_fmopa(op, svl, 0u);
    case FS_DTYPE_I8:
    case FS_DTYPE_Q8_0:
      return gemm_smopa(op, svl, path);
    default:
      return false;
  }
}

/* -------------------------------------------------------------------------
 * Attention & control ops
 *
 * FP64 transcendentals dominate these, and their contract is bit-exact parity.
 * They keep the reference's evaluation order and gain by evaluating each
 * exp/pow once and by leaving the elementwise passes auto-vectorizable.
 * ------------------------------------------------------------------------- */

bool row_op_ready(const fs_op_desc_t* op) {
  return has_host(op->input_a) && has_host(op->output) && op->n_dim != 0u;
}

bool run_softmax(const fs_op_desc_t* op) {
  if (!row_op_ready(op)) {
    return false;
  }
  const size_t    n_dim = op->n_dim;
  const size_t    rows  = op->m_dim > 0u ? op->m_dim : 1u;
  const float     scale = op->aux_param > 0.0f ? op->aux_param : 1.0f;
  scratch<float>  tmp(n_dim);
  scratch<double> weight(n_dim);
  if (!tmp.data || !weight.data) {
    return false;
  }
  for (size_t r = 0; r < rows; ++r) {
    const float* x  = load_act(op->input_a, op->act_dtype, r * n_dim, n_dim, tmp.data);
    float        mx = -1e30f;
    for (size_t c = 0; c < n_dim; ++c) {
      const float v = x[c] * scale;
      mx            = v > mx ? v : mx;
    }
    double sum = 0.0;
    for (size_t c = 0; c < n_dim; ++c) {
      const float v  = x[c] * scale;
      weight.data[c] = std::exp(static_cast<double>(v - mx));
      sum += weight.data[c];
    }
    const double inv = sum > 0.0 ? 1.0 / sum : 0.0;
    for (size_t c = 0; c < n_dim; ++c) {
      tmp.data[c] = static_cast<float>(weight.data[c] * inv);
    }
    store_act(op, FS_ACT_NONE, r * n_dim, tmp.data, n_dim);
  }
  return true;
}

bool run_rms_norm(const fs_op_desc_t* op) {
  if (!row_op_ready(op)) {
    return false;
  }
  const size_t   n_dim = op->n_dim;
  const size_t   rows  = op->m_dim > 0u ? op->m_dim : 1u;
  const float    eps   = op->aux_param > 0.0f ? op->aux_param : 1e-5f;
  scratch<float> tmp(n_dim);
  scratch<float> weight_tmp(n_dim);
  if (!tmp.data || !weight_tmp.data) {
    return false;
  }
  const float* weight = nullptr;
  if (has_host(op->input_b)) {
    weight = load_act(op->input_b, op->weight_dtype, 0u, n_dim, weight_tmp.data);
  }
  for (size_t r = 0; r < rows; ++r) {
    const float* x  = load_act(op->input_a, op->act_dtype, r * n_dim, n_dim, tmp.data);
    double       ss = 0.0;
    for (size_t c = 0; c < n_dim; ++c) {
      const double v = static_cast<double>(x[c]);
      ss += v * v;
    }
    const float inv_rms =
        static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(op->n_dim) + eps));
    for (size_t c = 0; c < n_dim; ++c) {
      tmp.data[c] = weight ? x[c] * inv_rms * weight[c] : x[c] * inv_rms;
    }
    store_act(op, FS_ACT_NONE, r * n_dim, tmp.data, n_dim);
  }
  return true;
}

bool run_rope(const fs_op_desc_t* op) {
  if (!row_op_ready(op) || (op->n_dim % 2u) != 0u) {
    return false;
  }
  const size_t    n_dim      = op->n_dim;
  const uint32_t  rows       = op->m_dim > 0u ? op->m_dim : 1u;
  const uint32_t  head_dim   = (op->h_dim > 0u && (op->h_dim % 2u) == 0u) ? op->h_dim : op->n_dim;
  const double    theta_base = op->aux_param > 1.0f ? static_cast<double>(op->aux_param) : 10000.0;
  scratch<float>  tmp(n_dim);
  scratch<double> freq(n_dim / 2u);
  if (!tmp.data || !freq.data) {
    return false;
  }
  for (size_t c = 0; c < n_dim; c += 2u) {
    const uint32_t pair_idx = static_cast<uint32_t>(c) % head_dim;
    freq.data[c / 2u]       = std::pow(theta_base, -static_cast<double>(pair_idx) / head_dim);
  }
  for (uint32_t r = 0; r < rows; ++r) {
    const double pos   = static_cast<double>(op->pos_offset + r);
    const size_t first = static_cast<size_t>(r) * n_dim;
    const float* x     = load_act(op->input_a, op->act_dtype, first, n_dim, tmp.data);
    for (size_t c = 0; c < n_dim; c += 2u) {
      const double angle = pos * freq.data[c / 2u];
      const double ca    = std::cos(angle);
      const double sa    = std::sin(angle);
      const double x0    = x[c];
      const double x1    = x[c + 1u];
      tmp.data[c]        = static_cast<float>(x0 * ca - x1 * sa);
      tmp.data[c + 1u]   = static_cast<float>(x0 * sa + x1 * ca);
    }
    store_act(op, FS_ACT_NONE, first, tmp.data, n_dim);
  }
  return true;
}

/* -------------------------------------------------------------------------
 * Vtable
 * ------------------------------------------------------------------------- */

int sme2_supports(void* user_data, const fs_op_desc_t* op) {
  (void)user_data;
  return op != nullptr ? 1 : 0;
}

fs_status_t reference_run(const fs_op_desc_t* op) { return fs_ref_execute_any_internal(op); }

fs_status_t native_run(const fs_op_desc_t* op) { return fs_sme2_execute(op, nullptr); }

template <fs_status_t (*Run)(const fs_op_desc_t*)>
fs_status_t sme2_execute_op(void*               user_data,
                            const fs_op_desc_t* op,
                            const fs_fence_t*   wait_fence,
                            fs_fence_t*         out_signal_fence,
                            uint64_t*           out_hw_us) {
  (void)user_data;
  if (!op) {
    return FS_ERR_INVALID_ARG;
  }
  if (wait_fence) {
    const fs_status_t wst = fs_fence_wait(wait_fence, 5000u);
    if (wst != FS_OK) {
      return wst;
    }
  }
  const uint64_t    t0 = fs_now_us();
  const fs_status_t st = Run(op);
  const uint64_t    t1 = fs_now_us();
  if (st != FS_OK) {
    return st;
  }
  if (out_hw_us) {
    *out_hw_us = (t1 > t0) ? (t1 - t0) : 1u;
  }
  if (out_signal_fence) {
    *out_signal_fence = fs_fence_init(FS_DEV_CPU_SME2);
    fs_fence_signal(out_signal_fence, -1);
  }
  return FS_OK;
}

} /* namespace */

fs_status_t fs_sme2_execute(const fs_op_desc_t* op, fs_sme2_path_t* out_path) {
  const fs_status_t bounds = fs_ref_check_op_bounds(op);
  if (bounds != FS_OK) {
    return bounds;
  }
  fs_sme2_path_t path = FS_SME2_PATH_VECTOR;
  bool           done = false;
  if (fs_sme2_probe().usable) {
    switch (op->type) {
      case FS_OP_GEMM:
      case FS_OP_PREFILL_GEMM:
      case FS_OP_DECODE_GEMV:
      case FS_OP_VISION_CONV:
        done = run_gemm(op, &path);
        break;
      case FS_OP_ATTN_SOFTMAX:
        done = run_softmax(op);
        break;
      case FS_OP_RMS_NORM:
        done = run_rms_norm(op);
        break;
      case FS_OP_ROPE:
        done = run_rope(op);
        break;
      default:
        break;
    }
  }
  if (out_path) {
    *out_path = done ? path : FS_SME2_PATH_REFERENCE;
  }
  return done ? FS_OK : fs_ref_execute_any_internal(op);
}

fs_backend_ops_t fs_backend_sme2_ops(bool allow_native) {
  const bool       native = allow_native && fs_sme2_probe().usable;
  fs_backend_ops_t ops;
  std::memset(&ops, 0, sizeof(ops));
  ops.struct_size = static_cast<uint32_t>(sizeof(ops));
  ops.dev         = FS_DEV_CPU_SME2;
  ops.name        = native ? "builtin_cpu_sme2" : "builtin_cpu_sme2_fallback";
  ops.supports_op = sme2_supports;
  ops.execute_op  = native ? sme2_execute_op<native_run> : sme2_execute_op<reference_run>;
  return ops;
}
