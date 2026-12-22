/*
 * freesched ARMv9 SME2 CPU backend (FS_DEV_CPU_SME2).
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * GEMM shapes C[M,N] = A[M,K] @ B[N,K]^T map onto ZA outer products:
 *
 *   - F32 / F16 / Q4_0 weights, and Q8_0 with float activations: FMOPA. Panels keep
 *     the weights' own dtype and the kernel widens them beside the outer products,
 *     which costs no extra time. F16 x F16 uses the 2-way widening FMOPA.
 *   - I8 weights, and Q8_0 with INT8-valued activations: 4-way SMOPA. Activations
 *     arrive as F32/F16, so each row is split into signed base-256 digits times a
 *     power-of-two unit. One digit is enough when the row already holds INT8 values;
 *     I8 uses four digits (30 bits) otherwise.
 *
 * Every kernel takes one row panel x four column panels, ZA0.S - ZA3.S. Ops with only
 * a few activation rows skip packing or ZA; see gemm_dot() and fmopa_plan::gemv.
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

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr size_t kTiles        = 4u;   /* ZA0.S - ZA3.S */
constexpr size_t kMaxLimbs     = 4u;   /* base-256 digits per activation */
constexpr size_t kChunkPanels  = 16u;  /* row panels sharing one packing of B */
constexpr size_t kExactLanes   = 8u;

/*
 * Most row panels for which kernels dequantize in the loop. Arm's SME2 unit converts and scales
 * vectors beside MOPA for free, so there is no limit. On Apple cores those operations take the
 * place of outer products, so only a single row panel is worth it; larger ops widen each column
 * panel to FP32 once, while packing.
 */
#if defined(__APPLE__)
constexpr size_t kFusedPanels = 1u;
#else
constexpr size_t kFusedPanels = SIZE_MAX;
#endif

/* Bounds both the INT32 ZA accumulator and the 53-bit FP64 recombination. */
constexpr size_t kMaxExactK = 65535u;

/*
 * Per-thread cache of released scratch blocks. Without it every op maps, faults in and unmaps
 * its panels. What a thread keeps between ops is bounded by kScratchKeepBytes.
 */
constexpr size_t kScratchSlots     = 12u;
constexpr size_t kScratchKeepBytes = size_t{8} << 20;

struct scratch_block {
  void*  ptr   = nullptr;
  size_t bytes = 0u;
};

struct scratch_cache {
  scratch_block slot[kScratchSlots];
  size_t        kept = 0u;

  ~scratch_cache() {
    for (scratch_block& s : slot) {
      std::free(s.ptr);
    }
  }

  /* Smallest cached block that fits, else a new one; ptr == nullptr when out of memory. */
  scratch_block take(size_t bytes) {
    scratch_block* best = nullptr;
    for (scratch_block& s : slot) {
      if (s.ptr != nullptr && s.bytes >= bytes && (best == nullptr || s.bytes < best->bytes)) {
        best = &s;
      }
    }
    scratch_block out;
    if (best != nullptr) {
      out   = *best;
      *best = scratch_block();
      kept -= out.bytes;
    } else if (posix_memalign(&out.ptr, 64u, bytes) == 0) {
      out.bytes = bytes;
    } else {
      out.ptr = nullptr;
    }
    return out;
  }

  /* Keeps the block when it fits the budget, replacing the smallest one if every slot is used. */
  void give(scratch_block block) {
    if (block.ptr == nullptr) {
      return;
    }
    scratch_block* to = &slot[0];
    for (scratch_block& s : slot) {
      to = s.bytes < to->bytes ? &s : to; /* empty slots hold 0 bytes */
    }
    if (to->bytes < block.bytes && kept - to->bytes + block.bytes <= kScratchKeepBytes) {
      kept += block.bytes - to->bytes;
      const scratch_block old = *to;
      *to                     = block;
      block                   = old;
    }
    std::free(block.ptr);
  }
};

thread_local scratch_cache t_scratch;

/* Uninitialized 64-byte aligned scratch; data == nullptr after a failed allocation. */
template <typename T>
struct scratch {
  T*            data = nullptr;
  scratch_block block;

  explicit scratch(size_t count) {
    if (count <= SIZE_MAX / sizeof(T)) {
      block = t_scratch.take(count == 0u ? 64u : count * sizeof(T));
      data  = static_cast<T*>(block.ptr);
    }
  }
  ~scratch() { t_scratch.give(block); }
  scratch(const scratch&)            = delete;
  scratch& operator=(const scratch&) = delete;
};

size_t min_size(size_t a, size_t b) { return a < b ? a : b; }

size_t div_ceil(size_t a, size_t b) { return (a + b - 1u) / b; }

bool has_host(const fs_dmabuf_t* buf) { return buf != nullptr && buf->host_ptr != nullptr; }

void widen_f16(const uint16_t* src, size_t count, float* dst) {
  size_t i = 0;
#if defined(__aarch64__)
  for (; i + 8u <= count; i += 8u) {
    const uint16x8_t h = vld1q_u16(src + i);
    vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))));
    vst1q_f32(dst + i + 4u, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h))));
  }
#endif
  for (; i < count; ++i) {
    dst[i] = fs_f16_to_f32(src[i]);
  }
}

#if defined(__aarch64__)
/*
 * fs_f32_to_f16() for four lanes that are zero or have a normal F16 exponent. It rounds ties
 * away from zero, which FCVTN cannot do. Clears *ok when a lane needs the scalar code.
 */
uint16x4_t narrow_f16_lanes(float32x4_t x, uint32x4_t* ok) {
  const uint32x4_t bits   = vreinterpretq_u32_f32(x);
  const uint32x4_t mag    = vandq_u32(bits, vdupq_n_u32(0x7fffffffu));
  const uint32x4_t zero   = vceqq_u32(mag, vdupq_n_u32(0u));
  const uint32x4_t normal = vandq_u32(vcgeq_u32(mag, vdupq_n_u32(0x38800000u)),
                                      vcltq_u32(mag, vdupq_n_u32(0x47800000u)));
  const uint32x4_t half   = vsubq_u32(vshrq_n_u32(vaddq_u32(mag, vdupq_n_u32(0x1000u)), 13),
                                      vdupq_n_u32(112u << 10));
  const uint32x4_t sign   = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(0x8000u));
  *ok                     = vandq_u32(*ok, vorrq_u32(zero, normal));
  return vmovn_u32(vorrq_u32(sign, vbicq_u32(half, zero)));
}
#endif

/* Same results as fs_f32_to_f16() for every input. */
void narrow_f16(const float* src, size_t count, uint16_t* dst) {
  size_t i = 0;
#if defined(__aarch64__)
  for (; i + 8u <= count; i += 8u) {
    uint32x4_t       ok = vdupq_n_u32(~0u);
    const uint16x4_t lo = narrow_f16_lanes(vld1q_f32(src + i), &ok);
    const uint16x4_t hi = narrow_f16_lanes(vld1q_f32(src + i + 4u), &ok);
    if (vminvq_u32(ok) != 0u) {
      vst1q_u16(dst + i, vcombine_u16(lo, hi));
      continue;
    }
    for (size_t j = i; j < i + 8u; ++j) {
      dst[j] = fs_f32_to_f16(src[j]);
    }
  }
#endif
  for (; i < count; ++i) {
    dst[i] = fs_f32_to_f16(src[i]);
  }
}

/* FP32 view of `count` activations; converts through tmp only for F16. */
const float* load_act(const fs_dmabuf_t* buf, fs_dtype_t dtype, size_t first, size_t count,
                      float* tmp) {
  if (dtype != FS_DTYPE_F16) {
    return static_cast<const float*>(buf->host_ptr) + first;
  }
  widen_f16(static_cast<const uint16_t*>(buf->host_ptr) + first, count, tmp);
  return tmp;
}

/* src may alias the destination when the output is FP32. */
void store_act(const fs_op_desc_t* op, fs_activation_t act, size_t first, const float* src,
               size_t count) {
  if (op->act_dtype == FS_DTYPE_F16) {
    uint16_t* dst = static_cast<uint16_t*>(op->output->host_ptr) + first;
    if (act == FS_ACT_NONE) {
      narrow_f16(src, count, dst);
      return;
    }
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

/* Where a kernel writes FP32 results: the output itself, or scratch when it holds F16. */
struct out_panel {
  float* data;
  size_t stride; /* in elements */
};

out_panel output_panel(const fs_op_desc_t* op, size_t m0, size_t n0, size_t cols, float* tmp) {
  if (op->act_dtype == FS_DTYPE_F16) {
    return {tmp, cols};
  }
  return {static_cast<float*>(op->output->host_ptr) + m0 * op->n_dim + n0, op->n_dim};
}

/* Applies the activation and narrows to F16 where the kernel could not store in place. */
void finish_panel(const fs_op_desc_t* op, const out_panel& out, size_t m0, size_t n0, size_t rows,
                  size_t nc) {
  if (op->act_dtype != FS_DTYPE_F16 && op->activation == FS_ACT_NONE) {
    return;
  }
  for (size_t i = 0; i < rows; ++i) {
    store_act(op, op->activation, (m0 + i) * op->n_dim + n0, out.data + i * out.stride, nc);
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

/* How one dtype pair is packed and which kernel consumes it, per kernel step. */
struct fmopa_plan {
  size_t k_step;    /* K elements per step */
  size_t b_block;   /* source bytes per 32 elements of a weight row */
  size_t b_vectors; /* packed vectors per column panel */
  size_t a_vectors; /* packed vectors per row panel */
  size_t a_elem;    /* bytes per packed activation: FP32, or F16 kept as is */
  void (*pack)(const void*, size_t, size_t, size_t, void*);
  void (*gemm)(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool);
  void (*gemv)(size_t, const float*, const void*, float*, size_t); /* M == 1, or null */
};

/* Q8_0 rows as an FP32 panel. */
void pack_q8_0_f32(const void* src, size_t src_stride, size_t row_bytes, size_t rows, void* dst) {
  const size_t svl   = fs_sme2_svl_bytes();
  const size_t lanes = svl / 4u;
  for (size_t r = 0; r < rows; r += lanes) {
    fs_sme2_transpose_q8_0(static_cast<const uint8_t*>(src) + r * src_stride, src_stride,
                           row_bytes / sizeof(fs_block_q8_0_t), min_size(lanes, rows - r),
                           static_cast<float*>(dst) + r, kTiles * svl);
  }
}

/* Q4_0 rows as an FP32 panel; the nibble panel goes behind it in dst. */
void pack_q4_0_f32(const void* src, size_t src_stride, size_t row_bytes, size_t rows, void* dst) {
  const size_t blocks  = row_bytes / sizeof(fs_block_q4_0_t);
  uint8_t*     nibbles = static_cast<uint8_t*>(dst) + blocks * 32u * kTiles * fs_sme2_svl_bytes();
  fs_sme2_pack_q4_0(src, src_stride, row_bytes, rows, nibbles);
  fs_sme2_expand_q4_0(blocks, nibbles, static_cast<float*>(dst));
}

fmopa_plan plan_fmopa(const fs_op_desc_t* op, size_t row_panels) {
  const bool expand = row_panels > kFusedPanels;
  switch (op->weight_dtype) {
    case FS_DTYPE_Q8_0:
      if (expand) {
        return {1u, sizeof(fs_block_q8_0_t), kTiles, 1u, 4u, pack_q8_0_f32, fs_sme2_gemm_f32,
                nullptr};
      }
      return {32u, sizeof(fs_block_q8_0_t), sizeof(fs_block_q8_0_t), 32u, 4u,
              fs_sme2_pack_bytes, fs_sme2_gemm_q8_0, fs_sme2_gemv_q8_0};
    case FS_DTYPE_Q4_0:
      if (expand) {
        /* One vector more than the FP32 panel needs: room for 18/32 nibble vectors. */
        return {1u, sizeof(fs_block_q4_0_t), kTiles + 1u, 1u, 4u, pack_q4_0_f32,
                fs_sme2_gemm_f32, nullptr};
      }
      return {32u, sizeof(fs_block_q4_0_t), sizeof(fs_block_q4_0_t), 32u, 4u,
              fs_sme2_pack_q4_0, fs_sme2_gemm_q4_0, fs_sme2_gemv_q4_0};
    case FS_DTYPE_F16:
      if (op->act_dtype == FS_DTYPE_F16 && fs_sme2_probe().f16f32) {
        return {2u, 64u, kTiles, 1u, 2u, fs_sme2_pack_words_x4, fs_sme2_gemm_f16f16, nullptr};
      }
      return {2u, 64u, kTiles, 2u, 4u, fs_sme2_pack_words_x4, fs_sme2_gemm_f16, nullptr};
    default:
      return {1u, 128u, kTiles, 1u, 4u, fs_sme2_pack_f32_x4, fs_sme2_gemm_f32, nullptr};
  }
}

/* K elements per block, a multiple of 32: keeps the panels of a block in L2. */
constexpr size_t kFmopaK = 1024u;

/* Computes output rows [m_begin, M). */
bool gemm_fmopa(const fs_op_desc_t* op, size_t svl, size_t m_begin) {
  const size_t     lanes   = svl / 4u;
  const size_t     cols    = kTiles * lanes;
  const size_t     m_dim   = op->m_dim;
  const size_t     n_dim   = op->n_dim;
  const size_t     k_dim   = op->k_dim;
  const size_t     chunk   = min_size(kChunkPanels * lanes, m_dim - m_begin);
  const bool       f16_act = op->act_dtype == FS_DTYPE_F16;
  const fmopa_plan plan    = plan_fmopa(op, div_ceil(chunk, lanes));
  const bool       gemv    = m_dim - m_begin == 1u && plan.gemv != nullptr;
  const size_t     k_block = !gemv && k_dim > kFmopaK + kFmopaK / 2u ? kFmopaK : k_dim;
  const size_t     steps   = div_ceil(k_block, plan.k_step); /* of the largest block */
  const size_t     a_row   = k_dim * plan.a_elem;
  const size_t     b_row   = k_dim * plan.b_block / 32u;
  const uint8_t*   b       = static_cast<const uint8_t*>(op->input_b->host_ptr);
  /* F16 outputs keep FP32 partial sums for every column until the last K block. */
  const size_t     c_cols  = k_block < k_dim ? div_ceil(n_dim, cols) * cols : cols;

  /* Packers write groups of four vectors per tile; at most three groups are padding. */
  const size_t     a_vecs = gemv ? 0u : div_ceil(chunk, lanes) * steps * plan.a_vectors + 3u;
  scratch<uint8_t> a_pack(a_vecs * svl);
  scratch<uint8_t> b_pack((steps * plan.b_vectors + 3u * kTiles) * svl);
  scratch<float>   a_tmp(f16_act && plan.a_elem == 4u ? chunk * k_dim : 0u);
  scratch<float>   c_tmp(f16_act ? chunk * c_cols : 0u);
  if (!a_pack.data || !b_pack.data || !a_tmp.data || !c_tmp.data) {
    return false;
  }

  for (size_t m0 = m_begin; m0 < m_dim; m0 += chunk) {
    const size_t rows = min_size(chunk, m_dim - m0);
    const void*  a    = nullptr;
    if (plan.a_elem == 4u) {
      const float* x = load_act(op->input_a, op->act_dtype, m0 * k_dim, rows * k_dim, a_tmp.data);
      if (op->weight_dtype == FS_DTYPE_Q8_0 && max_abs_bits(x, rows * k_dim) >= kInfBits) {
        return false; /* NaN/Inf activations: the reference defines propagation */
      }
      a = x;
    } else {
      a = static_cast<const uint16_t*>(op->input_a->host_ptr) + m0 * k_dim;
    }
    for (size_t k0 = 0; k0 < k_dim; k0 += k_block) {
      const size_t kc      = min_size(k_block, k_dim - k0);
      const size_t kc_step = div_ceil(kc, plan.k_step);
      const size_t a_panel = kc_step * plan.a_vectors * svl;
      const size_t b_bytes = kc * plan.b_block / 32u;
      for (size_t r = 0; r < rows && !gemv; r += lanes) {
        fs_sme2_pack_words_x1(static_cast<const uint8_t*>(a) + r * a_row + k0 * plan.a_elem, a_row,
                              kc * plan.a_elem, min_size(lanes, rows - r),
                              a_pack.data + (r / lanes) * a_panel);
      }
      for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
        const size_t nc = min_size(cols, n_dim - n0);
        plan.pack(b + n0 * b_row + k0 * plan.b_block / 32u, b_row, b_bytes, nc, b_pack.data);
        const out_panel out =
            output_panel(op, m0, n0, cols, c_tmp.data + (c_cols > cols ? n0 * chunk : 0u));
        if (gemv) {
          plan.gemv(kc_step, static_cast<const float*>(a), b_pack.data, out.data, nc);
        } else {
          plan.gemm(kc_step, a_pack.data, b_pack.data, out.data, out.stride * 4u, rows, nc,
                    k0 != 0u);
        }
        if (k0 + kc == k_dim) {
          finish_panel(op, out, m0, n0, rows, nc);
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
    for (size_t k = 0; k < k_dim && lossy == 0; ++k) {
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

/*
 * Packs rows as x1 panels of INT8 digits, `limbs` digit rows per activation row, and sets the
 * row units. False when a row cannot be represented exactly.
 *
 * INT8-valued activations go straight from FP32 to the panels in streaming mode. Everything else
 * is split on the core first, for the whole chunk: streaming loads of lines the core has just
 * written are slow, so the two sides must not alternate per panel.
 */
bool pack_digits(const float* a, size_t rows, size_t k_dim, size_t limbs, size_t svl,
                 double* units, int8_t* a_pack) {
  const size_t lanes = svl / 4u;
  const size_t panel = div_ceil(k_dim, 4u) * svl;
  if (limbs == 1u) {
    bool exact = true;
    for (size_t r = 0; r < rows && exact; r += lanes) {
      exact = fs_sme2_pack_int8_x1(a + r * k_dim, k_dim * 4u, k_dim, min_size(lanes, rows - r),
                                   a_pack + (r / lanes) * panel);
    }
    if (exact) {
      for (size_t m = 0; m < rows; ++m) {
        units[m] = 1.0;
      }
      return true;
    }
  }
  scratch<int8_t> digits(rows * limbs * k_dim);
  if (!digits.data) {
    return false;
  }
  for (size_t m = 0; m < rows; ++m) {
    if (!split_row(a + m * k_dim, k_dim, limbs, digits.data + m * limbs * k_dim, &units[m])) {
      return false;
    }
  }
  for (size_t v = 0; v < rows * limbs; v += lanes) {
    fs_sme2_pack_words_x1(digits.data + v * k_dim, k_dim, k_dim, min_size(lanes, rows * limbs - v),
                          a_pack + (v / lanes) * panel);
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

/*
 * FP32 copies of the row units, or false when the kernel's float(dot) * unit could differ from
 * the reference: a subnormal unit may round twice.
 */
bool float_units(const double* units, size_t rows, float* out, bool* all_one) {
  *all_one = true;
  for (size_t m = 0; m < rows; ++m) {
    if (!(units[m] >= static_cast<double>(FLT_MIN))) {
      return false;
    }
    out[m]   = static_cast<float>(units[m]);
    *all_one = *all_one && units[m] == 1.0;
  }
  return true;
}

/* I8 weights, bit-identical to the reference for every activation. */
bool gemm_i8(const fs_op_desc_t* op, size_t svl, fs_sme2_path_t* path) {
  const size_t  lanes = svl / 4u;
  const size_t  cols  = kTiles * lanes;
  const size_t  m_dim = op->m_dim;
  const size_t  n_dim = op->n_dim;
  const size_t  k_dim = op->k_dim;
  const size_t  words = div_ceil(k_dim, 4u);
  const size_t  chunk = min_size(kChunkPanels * lanes, m_dim);
  const bool    f16   = op->act_dtype == FS_DTYPE_F16;
  const int8_t* b     = static_cast<const int8_t*>(op->input_b->host_ptr);

  /* Bytes of the packed activation panels at a given digit count. */
  const auto a_bytes = [&](size_t limbs) {
    return (div_ceil(chunk * limbs, lanes) * words + 3u) * svl;
  };
  scratch<float>  a_tmp(f16 ? chunk * k_dim : 0u);
  scratch<double> units(chunk);
  scratch<float>  units_f32(chunk);
  scratch<int8_t> a_one(a_bytes(1u));
  scratch<int8_t> b_pack(fs_align_up(words, 4u) * kTiles * svl);
  scratch<float>  c_tmp(f16 ? chunk * cols : 0u);
  if (!a_tmp.data || !units.data || !units_f32.data || !a_one.data || !b_pack.data ||
      !c_tmp.data) {
    return false;
  }

  *path = FS_SME2_PATH_SMOPA;
  for (size_t m0 = 0; m0 < m_dim; m0 += chunk) {
    const size_t rows = min_size(chunk, m_dim - m0);
    const float* a    = load_act(op->input_a, op->act_dtype, m0 * k_dim, rows * k_dim, a_tmp.data);
    const bool   one  = k_dim <= kMaxExactK &&
                     pack_digits(a, rows, k_dim, 1u, svl, units.data, a_one.data);
    const size_t     limbs = one ? 1u : kMaxLimbs;
    scratch<int8_t>  a_wide(one ? 0u : a_bytes(kMaxLimbs));
    scratch<int32_t> acc(one ? chunk * cols : chunk * kMaxLimbs * cols);
    scratch<float>   out_row(cols);
    if (!a_wide.data || !acc.data || !out_row.data) {
      return false;
    }
    if (!one && (k_dim > kMaxExactK ||
                 !pack_digits(a, rows, k_dim, kMaxLimbs, svl, units.data, a_wide.data))) {
      gemm_i8_exact_lanes(op, a, m0, rows);
      *path = FS_SME2_PATH_EXACT_LANES;
      continue;
    }
    const int8_t* a_pack     = one ? a_one.data : a_wide.data;
    const size_t  digit_rows = rows * limbs;
    bool          all_one    = false;
    const bool    direct = one && float_units(units.data, rows, units_f32.data, &all_one);

    for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
      const size_t nc = min_size(cols, n_dim - n0);
      fs_sme2_pack_words_x4(b + n0 * k_dim, k_dim, k_dim, nc, b_pack.data);
      if (direct) {
        const out_panel out = output_panel(op, m0, n0, cols, c_tmp.data);
        fs_sme2_gemm_i8(words, a_pack, b_pack.data, all_one ? nullptr : units_f32.data,
                        out.data, out.stride * 4u, rows, nc);
        finish_panel(op, out, m0, n0, rows, nc);
        continue;
      }
      fs_sme2_gemm_i8_i32(words, a_pack, b_pack.data, acc.data, cols * 4u, digit_rows, nc);
      for (size_t m = 0; m < rows; ++m) {
        const int32_t* digit[kMaxLimbs] = {};
        for (size_t l = 0; l < limbs; ++l) {
          digit[l] = acc.data + (m * limbs + l) * cols;
        }
        combine_i32(digit, limbs, units.data[m], nc, out_row.data);
        store_act(op, op->activation, (m0 + m) * n_dim + n0, out_row.data, nc);
      }
    }
  }
  return true;
}

/* Q8_0 chunks whose activations are not INT8-valued continue on gemm_fmopa(). */
bool gemm_q8_smopa(const fs_op_desc_t* op, size_t svl, fs_sme2_path_t* path) {
  const size_t lanes  = svl / 4u;
  const size_t cols   = kTiles * lanes;
  const size_t m_dim  = op->m_dim;
  const size_t n_dim  = op->n_dim;
  const size_t k_dim  = op->k_dim;
  const size_t words  = k_dim / 4u;
  const size_t chunk  = min_size(kChunkPanels * lanes, m_dim);
  const size_t blocks = k_dim / FS_QK8_0;
  const size_t b_row  = blocks * sizeof(fs_block_q8_0_t);
  const auto*  b      = static_cast<const uint8_t*>(op->input_b->host_ptr);
  const bool   f16    = op->act_dtype == FS_DTYPE_F16;

  scratch<float>   a_tmp(f16 ? chunk * k_dim : 0u);
  scratch<double>  units(chunk);
  scratch<float>   units_f32(chunk);
  scratch<int8_t>  a_pack((div_ceil(chunk, lanes) * words + 3u) * svl);
  scratch<uint8_t> b_pack(fs_align_up(b_row, 4u) * svl);
  scratch<float>   acc(cols * lanes);
  scratch<float>   c_tmp(f16 ? chunk * cols : 0u);
  if (!a_tmp.data || !units.data || !units_f32.data || !a_pack.data || !b_pack.data ||
      !acc.data || !c_tmp.data) {
    return false;
  }

  *path = FS_SME2_PATH_SMOPA;
  for (size_t m0 = 0; m0 < m_dim; m0 += chunk) {
    const size_t rows = min_size(chunk, m_dim - m0);
    const float* a    = load_act(op->input_a, op->act_dtype, m0 * k_dim, rows * k_dim, a_tmp.data);
    bool         ones = false;
    if (!pack_digits(a, rows, k_dim, 1u, svl, units.data, a_pack.data) ||
        !float_units(units.data, rows, units_f32.data, &ones)) {
      *path = FS_SME2_PATH_FMOPA;
      return gemm_fmopa(op, svl, m0);
    }
    for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
      const size_t nc = min_size(cols, n_dim - n0);
      fs_sme2_pack_bytes(b + n0 * b_row, b_row, b_row, nc, b_pack.data);
      const out_panel out = output_panel(op, m0, n0, cols, c_tmp.data);
      fs_sme2_gemm_q8_0_i8(blocks, a_pack.data, b_pack.data, units_f32.data, acc.data, out.data,
                           out.stride * 4u, rows, nc);
      finish_panel(op, out, m0, n0, rows, nc);
    }
  }
  return true;
}

/* -------------------------------------------------------------------------
 * Row-by-row dot products for a few activation rows
 *
 * With M far below the tile height, packing B costs more than the outer products
 * save. These kernels read the weights once, in order, on the core's own vector
 * unit, and leave the shared SME unit alone.
 * ------------------------------------------------------------------------- */

#if defined(__aarch64__)

/* Lossless narrowing of a row that already holds INT8 values. */
bool narrow_row(const float* a, size_t k_dim, int8_t* digits) {
  size_t k = 0;
  for (; k + 16u <= k_dim; k += 16u) {
    const float32x4x4_t x  = vld1q_f32_x4(a + k);
    const int16x8_t     lo = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(x.val[0])),
                                          vqmovn_s32(vcvtnq_s32_f32(x.val[1])));
    const int16x8_t     hi = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(x.val[2])),
                                          vqmovn_s32(vcvtnq_s32_f32(x.val[3])));
    const int8x16_t     q  = vcombine_s8(vqmovn_s16(lo), vqmovn_s16(hi));
    /* Widening back must reproduce every input: catches fractions, range and NaN. */
    const int16x8_t  wl = vmovl_s8(vget_low_s8(q));
    const int16x8_t  wh = vmovl_s8(vget_high_s8(q));
    const uint32x4_t e0 = vceqq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wl))), x.val[0]);
    const uint32x4_t e1 = vceqq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wl))), x.val[1]);
    const uint32x4_t e2 = vceqq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wh))), x.val[2]);
    const uint32x4_t e3 = vceqq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wh))), x.val[3]);
    if (vminvq_u32(vandq_u32(vandq_u32(e0, e1), vandq_u32(e2, e3))) == 0u) {
      return false;
    }
    vst1q_s8(digits + k, q);
  }
  for (; k < k_dim; ++k) {
    if (!(a[k] >= -128.0f && a[k] <= 127.0f)) {
      return false;
    }
    digits[k] = static_cast<int8_t>(a[k]);
    if (static_cast<float>(digits[k]) != a[k]) {
      return false;
    }
  }
  return true;
}

/* Eight accumulators keep two FMLA pipes busy across the instruction's latency. */
constexpr size_t kDotLanes = 8u;

float sum_lanes(const float32x4_t* acc) {
  const float32x4_t lo = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
  const float32x4_t hi = vaddq_f32(vaddq_f32(acc[4], acc[5]), vaddq_f32(acc[6], acc[7]));
  return vaddvq_f32(vaddq_f32(lo, hi));
}

float dot_f32(const float* a, const float* b, size_t k_dim) {
  float32x4_t acc[kDotLanes] = {};
  size_t      k              = 0;
  for (; k + 4u * kDotLanes <= k_dim; k += 4u * kDotLanes) {
    for (size_t i = 0; i < kDotLanes; ++i) {
      acc[i] = vfmaq_f32(acc[i], vld1q_f32(a + k + 4u * i), vld1q_f32(b + k + 4u * i));
    }
  }
  float sum = sum_lanes(acc);
  for (; k < k_dim; ++k) {
    sum = std::fma(a[k], b[k], sum);
  }
  return sum;
}

float dot_f16(const float* a, const uint16_t* b, size_t k_dim) {
  float32x4_t acc[kDotLanes] = {};
  size_t      k              = 0;
  for (; k + 4u * kDotLanes <= k_dim; k += 4u * kDotLanes) {
    for (size_t i = 0; i < kDotLanes; ++i) {
      const float16x4_t h = vreinterpret_f16_u16(vld1_u16(b + k + 4u * i));
      acc[i]              = vfmaq_f32(acc[i], vld1q_f32(a + k + 4u * i), vcvt_f32_f16(h));
    }
  }
  float sum = sum_lanes(acc);
  for (; k < k_dim; ++k) {
    sum = std::fma(a[k], fs_f16_to_f32(b[k]), sum);
  }
  return sum;
}

/* FEAT_SME implies Armv9, where the dot-product instructions are mandatory. */
#define FS_DOTPROD __attribute__((target("+dotprod")))

FS_DOTPROD int32_t dot_i8(const int8_t* a, const int8_t* b, size_t k_dim) {
  int32x4_t acc[kDotLanes] = {};
  size_t    k              = 0;
  for (; k + 16u * kDotLanes <= k_dim; k += 16u * kDotLanes) {
    for (size_t i = 0; i < kDotLanes; ++i) {
      acc[i] = vdotq_s32(acc[i], vld1q_s8(a + k + 16u * i), vld1q_s8(b + k + 16u * i));
    }
  }
  int32_t sum = 0;
  for (const int32x4_t& lanes : acc) {
    sum += vaddvq_s32(lanes);
  }
  for (; k < k_dim; ++k) {
    sum += static_cast<int32_t>(a[k]) * b[k];
  }
  return sum;
}

/* Exact INT32 block sums, scaled and accumulated in FP32 like fs_sme2_gemm_q8_0_i8(). */
FS_DOTPROD float dot_q8_0(const int8_t* a, const fs_block_q8_0_t* b, size_t blocks) {
  float32x4_t acc[kDotLanes] = {};
  for (size_t i = 0; i < blocks; ++i) {
    int32x4_t s = vdupq_n_s32(0);
    s           = vdotq_s32(s, vld1q_s8(a + i * FS_QK8_0), vld1q_s8(b[i].qs));
    s           = vdotq_s32(s, vld1q_s8(a + i * FS_QK8_0 + 16u), vld1q_s8(b[i].qs + 16));
    const float32x4_t d  = vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(b[i].d)));
    float32x4_t&      to = acc[i % kDotLanes];
    to                   = vfmaq_f32(to, vcvtq_f32_s32(s), d);
  }
  return sum_lanes(acc);
}

/* Most activation rows for which reading B in order beats packing it. */
#if defined(__APPLE__)
constexpr size_t kDotRowsF32 = 1u;
#else
constexpr size_t kDotRowsF32 = 4u;
#endif

size_t dot_row_limit(fs_dtype_t weights) {
  switch (weights) {
    case FS_DTYPE_F32:  return kDotRowsF32;
    case FS_DTYPE_F16:
    case FS_DTYPE_I8:
    case FS_DTYPE_Q8_0: return 1u;
    default:            return 0u;
  }
}

/* False when the op has too many rows for this path or its activations need another kernel. */
bool gemm_dot(const fs_op_desc_t* op, fs_sme2_path_t* path) {
  const size_t m_dim  = op->m_dim;
  const size_t n_dim  = op->n_dim;
  const size_t k_dim  = op->k_dim;
  const size_t blocks = k_dim / FS_QK8_0;
  const void*  b      = op->input_b->host_ptr;
  const bool   digits = op->weight_dtype == FS_DTYPE_I8 || op->weight_dtype == FS_DTYPE_Q8_0;
  if (m_dim > dot_row_limit(op->weight_dtype) || (digits && k_dim > kMaxExactK)) {
    return false;
  }
  scratch<float>  a_tmp(m_dim * k_dim);
  scratch<int8_t> a_int(digits ? m_dim * k_dim : 0u);
  scratch<float>  out(m_dim * n_dim);
  if (!a_tmp.data || !a_int.data || !out.data) {
    return false;
  }
  const float* a = load_act(op->input_a, op->act_dtype, 0u, m_dim * k_dim, a_tmp.data);
  if (digits) {
    for (size_t m = 0; m < m_dim; ++m) {
      if (!narrow_row(a + m * k_dim, k_dim, a_int.data + m * k_dim)) {
        return false;
      }
    }
  }
  for (size_t n = 0; n < n_dim; ++n) {
    for (size_t m = 0; m < m_dim; ++m) {
      const float*  af = a + m * k_dim;
      const int8_t* ai = a_int.data + m * k_dim;
      float         y  = 0.0f;
      switch (op->weight_dtype) {
        case FS_DTYPE_I8:
          y = static_cast<float>(dot_i8(ai, static_cast<const int8_t*>(b) + n * k_dim, k_dim));
          break;
        case FS_DTYPE_Q8_0:
          y = dot_q8_0(ai, static_cast<const fs_block_q8_0_t*>(b) + n * blocks, blocks);
          break;
        case FS_DTYPE_F16:
          y = dot_f16(af, static_cast<const uint16_t*>(b) + n * k_dim, k_dim);
          break;
        default:
          y = dot_f32(af, static_cast<const float*>(b) + n * k_dim, k_dim);
          break;
      }
      out.data[m * n_dim + n] = y;
    }
  }
  store_act(op, op->activation, 0u, out.data, m_dim * n_dim);
  *path = FS_SME2_PATH_DOT;
  return true;
}

#else

bool gemm_dot(const fs_op_desc_t*, fs_sme2_path_t*) { return false; }

#endif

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
  if (gemm_dot(op, path)) {
    return true;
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
      return gemm_i8(op, svl, path);
    case FS_DTYPE_Q8_0:
      return gemm_q8_smopa(op, svl, path);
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
