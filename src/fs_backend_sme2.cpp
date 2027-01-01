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

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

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
  size_t stride_bytes; /* bytes between rows */
};

struct gemm_view {
  const void*     a;
  fs_dtype_t      a_dtype;
  size_t          a_stride;
  const void*     b;
  fs_dtype_t      b_dtype;
  size_t          b_stride;
  void*           c;
  fs_dtype_t      c_dtype;
  size_t          c_stride;
  fs_activation_t activation;
  size_t          m_dim;
  size_t          n_dim;
  size_t          k_dim;
};

void store_act_ptr(void* dst_base, fs_dtype_t dtype, fs_activation_t act, const float* src,
                   size_t count) {
  if (dtype == FS_DTYPE_F16) {
    uint16_t* dst = static_cast<uint16_t*>(dst_base);
    if (act == FS_ACT_NONE) {
      narrow_f16(src, count, dst);
      return;
    }
    for (size_t i = 0; i < count; ++i) {
      dst[i] = fs_f32_to_f16(fs_ref_apply_activation(src[i], act));
    }
    return;
  }
  float* dst = static_cast<float*>(dst_base);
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

out_panel output_panel_view(const gemm_view& v, size_t m0, size_t n0, size_t cols, float* tmp) {
  if (v.c_dtype == FS_DTYPE_F16) {
    return {tmp, cols * sizeof(float)};
  }
  uint8_t* row = static_cast<uint8_t*>(v.c) + m0 * v.c_stride;
  return {reinterpret_cast<float*>(row) + n0, v.c_stride};
}

/* Applies the activation and narrows to F16 where the kernel could not store in place. */
void finish_panel_view(const gemm_view& v, const out_panel& out, size_t m0, size_t n0, size_t rows,
                       size_t nc) {
  if (v.c_dtype != FS_DTYPE_F16 && v.activation == FS_ACT_NONE) {
    return;
  }
  const size_t c_elem = v.c_dtype == FS_DTYPE_F16 ? 2u : 4u;
  for (size_t i = 0; i < rows; ++i) {
    uint8_t*     dst = static_cast<uint8_t*>(v.c) + (m0 + i) * v.c_stride + n0 * c_elem;
    const float* src = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(out.data) + i * out.stride_bytes);
    store_act_ptr(dst, v.c_dtype, v.activation, src, nc);
  }
}

/* Largest |a[i]| as raw FP32 bits; >= kInfBits when any value is Inf or NaN. */
constexpr uint32_t kInfBits = 0x7f800000u;

uint32_t max_abs_bits_rows(const uint8_t* base, size_t stride, size_t rows, size_t cols) {
  uint32_t max_bits = 0u;
#if defined(__aarch64__)
  const uint32x4_t mask7f = vdupq_n_u32(0x7fffffffu);
  uint32x4_t       m0     = vdupq_n_u32(0u);
  uint32x4_t       m1     = vdupq_n_u32(0u);
  uint32x4_t       m2     = vdupq_n_u32(0u);
  uint32x4_t       m3     = vdupq_n_u32(0u);
  for (size_t r = 0; r < rows; ++r) {
    const float* row = reinterpret_cast<const float*>(base + r * stride);
    size_t       i   = 0u;
    for (; i + 16u <= cols; i += 16u) {
      m0 = vmaxq_u32(m0, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(row + i + 0u)), mask7f));
      m1 = vmaxq_u32(m1, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(row + i + 4u)), mask7f));
      m2 = vmaxq_u32(m2, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(row + i + 8u)), mask7f));
      m3 = vmaxq_u32(m3, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(row + i + 12u)), mask7f));
    }
    for (; i + 4u <= cols; i += 4u) {
      m0 = vmaxq_u32(m0, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(row + i)), mask7f));
    }
    for (; i < cols; ++i) {
      uint32_t raw_bits = 0u;
      std::memcpy(&raw_bits, row + i, sizeof(raw_bits));
      const uint32_t bits = raw_bits & 0x7fffffffu;
      max_bits            = bits > max_bits ? bits : max_bits;
    }
  }
  const uint32_t vmax = vmaxvq_u32(vmaxq_u32(vmaxq_u32(m0, m1), vmaxq_u32(m2, m3)));
  return vmax > max_bits ? vmax : max_bits;
#else
  for (size_t r = 0; r < rows; ++r) {
    const float* row = reinterpret_cast<const float*>(base + r * stride);
    for (size_t i = 0; i < cols; ++i) {
      uint32_t bits = 0u;
      std::memcpy(&bits, &row[i], sizeof(bits));
      bits &= 0x7fffffffu;
      max_bits = bits > max_bits ? bits : max_bits;
    }
  }
  return max_bits;
#endif
}

uint32_t max_abs_bits(const float* a, size_t count) {
  return max_abs_bits_rows(reinterpret_cast<const uint8_t*>(a), 0u, 1u, count);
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

static_assert(sizeof(fs_block_q4_k_t) * 32u == 18u * FS_QK_K,
              "Q4_K bytes per 32 elements must be exact");

/* Q4_K rows as an FP32 panel; the packed super-block panel goes behind it in dst. */
void pack_q4_k_f32(const void* src, size_t src_stride, size_t row_bytes, size_t rows, void* dst) {
  const size_t blocks = row_bytes / sizeof(fs_block_q4_k_t);
  uint8_t*     packed = static_cast<uint8_t*>(dst) + blocks * FS_QK_K * kTiles * fs_sme2_svl_bytes();
  fs_sme2_pack_q4_k(src, src_stride, row_bytes, rows, packed);
  fs_sme2_expand_q4_k(blocks, packed, static_cast<float*>(dst));
}

fmopa_plan plan_fmopa(fs_dtype_t weight_dtype, fs_dtype_t act_dtype, size_t row_panels) {
  const bool expand = row_panels > kFusedPanels;
  switch (weight_dtype) {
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
    case FS_DTYPE_Q4_K:
      if (expand) {
        /* One vector more than the FP32 panel needs: room for 148/256 packed vectors. */
        return {1u, 18u, kTiles + 1u, 1u, 4u, pack_q4_k_f32, fs_sme2_gemm_f32, nullptr};
      }
      return {FS_QK_K, 18u, 148u, FS_QK_K, 4u, fs_sme2_pack_q4_k, fs_sme2_gemm_q4_k, nullptr};
    case FS_DTYPE_F16:
      if (act_dtype == FS_DTYPE_F16 && fs_sme2_probe().f16f32) {
        return {2u, 64u, kTiles, 1u, 2u, fs_sme2_pack_words_x4, fs_sme2_gemm_f16f16, nullptr};
      }
      return {2u, 64u, kTiles, 2u, 4u, fs_sme2_pack_words_x4, fs_sme2_gemm_f16, nullptr};
    default:
      return {1u, 128u, kTiles, 1u, 4u, fs_sme2_pack_f32_x4, fs_sme2_gemm_f32, nullptr};
  }
}

/* K elements per block, a multiple of 256: keeps the panels of a block in L2. */
constexpr size_t kFmopaK = 1024u;

/* Computes output rows [m_begin, M) for a strided GEMM view. */
bool gemm_fmopa(const gemm_view& v, size_t svl, size_t m_begin) {
  const size_t     lanes   = svl / 4u;
  const size_t     cols    = kTiles * lanes;
  const size_t     m_dim   = v.m_dim;
  const size_t     n_dim   = v.n_dim;
  const size_t     k_dim   = v.k_dim;
  const size_t     chunk   = min_size(kChunkPanels * lanes, m_dim - m_begin);
  const bool       f16_in  = v.a_dtype == FS_DTYPE_F16;
  const bool       f16_out = v.c_dtype == FS_DTYPE_F16;
  const fmopa_plan plan    = plan_fmopa(v.b_dtype, v.a_dtype, div_ceil(chunk, lanes));
  const bool       gemv    = m_dim - m_begin == 1u && plan.gemv != nullptr;
  const size_t     k_block = !gemv && k_dim > kFmopaK + kFmopaK / 2u ? kFmopaK : k_dim;
  const size_t     steps   = div_ceil(k_block, plan.k_step); /* of the largest block */
  const uint8_t*   b       = static_cast<const uint8_t*>(v.b);
  /* F16 outputs keep FP32 partial sums for every column until the last K block. */
  const size_t     c_cols  = k_block < k_dim ? div_ceil(n_dim, cols) * cols : cols;

  /* Packers write groups of four vectors per tile; at most three groups are padding. */
  const size_t     a_vecs = gemv ? 0u : div_ceil(chunk, lanes) * steps * plan.a_vectors + 3u;
  scratch<uint8_t> a_pack(a_vecs * svl);
  scratch<uint8_t> b_pack((steps * plan.b_vectors + 3u * kTiles) * svl);
  scratch<float>   a_tmp(f16_in && plan.a_elem == 4u ? chunk * k_dim : 0u);
  scratch<float>   c_tmp(f16_out ? chunk * c_cols : 0u);
  if (!a_pack.data || !b_pack.data || !a_tmp.data || !c_tmp.data) {
    return false;
  }

  for (size_t m0 = m_begin; m0 < m_dim; m0 += chunk) {
    const size_t   rows  = min_size(chunk, m_dim - m0);
    const uint8_t* a     = nullptr;
    size_t         a_row = 0u;
    if (plan.a_elem == 4u) {
      if (f16_in) {
        for (size_t r = 0; r < rows; ++r) {
          const auto* src = reinterpret_cast<const uint16_t*>(
              static_cast<const uint8_t*>(v.a) + (m0 + r) * v.a_stride);
          widen_f16(src, k_dim, a_tmp.data + r * k_dim);
        }
        a     = reinterpret_cast<const uint8_t*>(a_tmp.data);
        a_row = k_dim * sizeof(float);
      } else {
        a     = static_cast<const uint8_t*>(v.a) + m0 * v.a_stride;
        a_row = v.a_stride;
      }
      if ((v.b_dtype == FS_DTYPE_Q8_0 || v.b_dtype == FS_DTYPE_Q4_K) &&
          max_abs_bits_rows(a, a_row, rows, k_dim) >= kInfBits) {
        return false; /* NaN/Inf activations: the reference defines propagation */
      }
    } else {
      a     = static_cast<const uint8_t*>(v.a) + m0 * v.a_stride;
      a_row = v.a_stride;
    }
    for (size_t k0 = 0; k0 < k_dim; k0 += k_block) {
      const size_t kc      = min_size(k_block, k_dim - k0);
      const size_t kc_step = div_ceil(kc, plan.k_step);
      const size_t a_panel = kc_step * plan.a_vectors * svl;
      const size_t b_bytes = kc * plan.b_block / 32u;
      for (size_t r = 0; r < rows && !gemv; r += lanes) {
        fs_sme2_pack_words_x1(a + r * a_row + k0 * plan.a_elem, a_row, kc * plan.a_elem,
                              min_size(lanes, rows - r), a_pack.data + (r / lanes) * a_panel);
      }
      for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
        const size_t nc = min_size(cols, n_dim - n0);
        plan.pack(b + n0 * v.b_stride + k0 * plan.b_block / 32u, v.b_stride, b_bytes, nc,
                  b_pack.data);
        const out_panel out =
            output_panel_view(v, m0, n0, cols, c_tmp.data + (c_cols > cols ? n0 * chunk : 0u));
        if (gemv) {
          plan.gemv(kc_step, reinterpret_cast<const float*>(a), b_pack.data, out.data, nc);
        } else {
          plan.gemm(kc_step, a_pack.data, b_pack.data, out.data, out.stride_bytes, rows, nc,
                    k0 != 0u);
        }
        if (k0 + kc == k_dim) {
          finish_panel_view(v, out, m0, n0, rows, nc);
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

size_t tight_weight_row_bytes(fs_dtype_t dtype, size_t k_dim) {
  switch (dtype) {
    case FS_DTYPE_F32:  return k_dim * sizeof(float);
    case FS_DTYPE_F16:  return k_dim * sizeof(uint16_t);
    case FS_DTYPE_I8:   return k_dim;
    case FS_DTYPE_Q8_0: return (k_dim / FS_QK8_0) * sizeof(fs_block_q8_0_t);
    case FS_DTYPE_Q4_0: return (k_dim / FS_QK8_0) * sizeof(fs_block_q4_0_t);
    case FS_DTYPE_Q4_K: return (k_dim / FS_QK_K) * sizeof(fs_block_q4_k_t);
    case FS_DTYPE_Q6_K: return (k_dim / FS_QK_K) * sizeof(fs_block_q6_k_t);
    default:            return 0u;
  }
}

gemm_view view_from_op(const fs_op_desc_t* op) {
  const size_t a_elem = op->act_dtype == FS_DTYPE_F16 ? 2u : 4u;
  return {op->input_a->host_ptr,
          op->act_dtype,
          static_cast<size_t>(op->k_dim) * a_elem,
          op->input_b->host_ptr,
          op->weight_dtype,
          tight_weight_row_bytes(op->weight_dtype, op->k_dim),
          op->output->host_ptr,
          op->act_dtype,
          static_cast<size_t>(op->n_dim) * a_elem,
          op->activation,
          op->m_dim,
          op->n_dim,
          op->k_dim};
}

const float* load_act_rows(const gemm_view& v, size_t m0, size_t rows, float* tmp) {
  if (v.a_dtype == FS_DTYPE_F32 && v.a_stride == v.k_dim * sizeof(float)) {
    return static_cast<const float*>(v.a) + m0 * v.k_dim;
  }
  const auto* base = static_cast<const uint8_t*>(v.a) + m0 * v.a_stride;
  for (size_t r = 0; r < rows; ++r) {
    if (v.a_dtype == FS_DTYPE_F16) {
      widen_f16(reinterpret_cast<const uint16_t*>(base + r * v.a_stride), v.k_dim,
                tmp + r * v.k_dim);
    } else {
      std::memcpy(tmp + r * v.k_dim, base + r * v.a_stride, v.k_dim * sizeof(float));
    }
  }
  return tmp;
}

void store_view_row(const gemm_view& v, size_t m, size_t n0, const float* src, size_t count) {
  const size_t c_elem = v.c_dtype == FS_DTYPE_F16 ? 2u : 4u;
  uint8_t*     dst    = static_cast<uint8_t*>(v.c) + m * v.c_stride + n0 * c_elem;
  store_act_ptr(dst, v.c_dtype, v.activation, src, count);
}

/*
 * I8 rows whose activations do not fit a 31-bit grid. The FP32 x INT8 product is
 * exact in FP64 and every lane accumulates in K order, so this matches the
 * reference bit for bit while running kExactLanes outputs at once.
 */
void gemm_i8_exact_lanes(const gemm_view& v, const float* a, size_t m0, size_t rows) {
  const size_t   n_dim = v.n_dim;
  const size_t   k_dim = v.k_dim;
  const uint8_t* b     = static_cast<const uint8_t*>(v.b);
  for (size_t m = 0; m < rows; ++m) {
    const float* a_row = a + m * k_dim;
    for (size_t n0 = 0; n0 < n_dim; n0 += kExactLanes) {
      const size_t nc               = min_size(kExactLanes, n_dim - n0);
      double       acc[kExactLanes] = {};
      for (size_t k = 0; k < k_dim; ++k) {
        const double x = static_cast<double>(a_row[k]);
        for (size_t j = 0; j < nc; ++j) {
          const int8_t w = reinterpret_cast<const int8_t*>(b + (n0 + j) * v.b_stride)[k];
          acc[j] += x * static_cast<double>(w);
        }
      }
      float out[kExactLanes];
      for (size_t j = 0; j < nc; ++j) {
        out[j] = static_cast<float>(acc[j]);
      }
      store_view_row(v, m0 + m, n0, out, nc);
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
bool gemm_i8(const gemm_view& v, size_t svl, fs_sme2_path_t* path) {
  const size_t   lanes   = svl / 4u;
  const size_t   cols    = kTiles * lanes;
  const size_t   m_dim   = v.m_dim;
  const size_t   n_dim   = v.n_dim;
  const size_t   k_dim   = v.k_dim;
  const size_t   words   = div_ceil(k_dim, 4u);
  const size_t   chunk   = min_size(kChunkPanels * lanes, m_dim);
  const bool     need_a  = v.a_dtype == FS_DTYPE_F16 || v.a_stride != k_dim * sizeof(float);
  const bool     f16_out = v.c_dtype == FS_DTYPE_F16;
  const uint8_t* b       = static_cast<const uint8_t*>(v.b);

  /* Bytes of the packed activation panels at a given digit count. */
  const auto a_bytes = [&](size_t limbs) {
    return (div_ceil(chunk * limbs, lanes) * words + 3u) * svl;
  };
  scratch<float>  a_tmp(need_a ? chunk * k_dim : 0u);
  scratch<double> units(chunk);
  scratch<float>  units_f32(chunk);
  scratch<int8_t> a_one(a_bytes(1u));
  scratch<int8_t> b_pack(fs_align_up(words, 4u) * kTiles * svl);
  scratch<float>  c_tmp(f16_out ? chunk * cols : 0u);
  if (!a_tmp.data || !units.data || !units_f32.data || !a_one.data || !b_pack.data ||
      !c_tmp.data) {
    return false;
  }

  *path = FS_SME2_PATH_SMOPA;
  for (size_t m0 = 0; m0 < m_dim; m0 += chunk) {
    const size_t rows = min_size(chunk, m_dim - m0);
    const float* a    = load_act_rows(v, m0, rows, a_tmp.data);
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
      gemm_i8_exact_lanes(v, a, m0, rows);
      *path = FS_SME2_PATH_EXACT_LANES;
      continue;
    }
    const int8_t* a_pack     = one ? a_one.data : a_wide.data;
    const size_t  digit_rows = rows * limbs;
    bool          all_one    = false;
    const bool    direct = one && float_units(units.data, rows, units_f32.data, &all_one);

    for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
      const size_t nc = min_size(cols, n_dim - n0);
      fs_sme2_pack_words_x4(b + n0 * v.b_stride, v.b_stride, k_dim, nc, b_pack.data);
      if (direct) {
        const out_panel out = output_panel_view(v, m0, n0, cols, c_tmp.data);
        fs_sme2_gemm_i8(words, a_pack, b_pack.data, all_one ? nullptr : units_f32.data,
                        out.data, out.stride_bytes, rows, nc);
        finish_panel_view(v, out, m0, n0, rows, nc);
        continue;
      }
      fs_sme2_gemm_i8_i32(words, a_pack, b_pack.data, acc.data, cols * 4u, digit_rows, nc);
      for (size_t m = 0; m < rows; ++m) {
        const int32_t* digit[kMaxLimbs] = {};
        for (size_t l = 0; l < limbs; ++l) {
          digit[l] = acc.data + (m * limbs + l) * cols;
        }
        combine_i32(digit, limbs, units.data[m], nc, out_row.data);
        store_view_row(v, m0 + m, n0, out_row.data, nc);
      }
    }
  }
  return true;
}

/* Q8_0 chunks whose activations are not INT8-valued continue on gemm_fmopa(). */
bool gemm_q8_smopa(const gemm_view& v, size_t svl, fs_sme2_path_t* path) {
  const size_t lanes   = svl / 4u;
  const size_t cols    = kTiles * lanes;
  const size_t m_dim   = v.m_dim;
  const size_t n_dim   = v.n_dim;
  const size_t k_dim   = v.k_dim;
  const size_t words   = k_dim / 4u;
  const size_t chunk   = min_size(kChunkPanels * lanes, m_dim);
  const size_t blocks  = k_dim / FS_QK8_0;
  const size_t b_row   = blocks * sizeof(fs_block_q8_0_t);
  const auto*  b       = static_cast<const uint8_t*>(v.b);
  const bool   need_a  = v.a_dtype == FS_DTYPE_F16 || v.a_stride != k_dim * sizeof(float);
  const bool   f16_out = v.c_dtype == FS_DTYPE_F16;

  scratch<float>   a_tmp(need_a ? chunk * k_dim : 0u);
  scratch<double>  units(chunk);
  scratch<float>   units_f32(chunk);
  scratch<int8_t>  a_pack((div_ceil(chunk, lanes) * words + 3u) * svl);
  scratch<uint8_t> b_pack(fs_align_up(b_row, 4u) * svl);
  scratch<float>   acc(cols * lanes);
  scratch<float>   c_tmp(f16_out ? chunk * cols : 0u);
  if (!a_tmp.data || !units.data || !units_f32.data || !a_pack.data || !b_pack.data ||
      !acc.data || !c_tmp.data) {
    return false;
  }

  *path = FS_SME2_PATH_SMOPA;
  for (size_t m0 = 0; m0 < m_dim; m0 += chunk) {
    const size_t rows = min_size(chunk, m_dim - m0);
    const float* a    = load_act_rows(v, m0, rows, a_tmp.data);
    bool         ones = false;
    if (!pack_digits(a, rows, k_dim, 1u, svl, units.data, a_pack.data) ||
        !float_units(units.data, rows, units_f32.data, &ones)) {
      *path = FS_SME2_PATH_FMOPA;
      return gemm_fmopa(v, svl, m0);
    }
    for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
      const size_t nc = min_size(cols, n_dim - n0);
      fs_sme2_pack_bytes(b + n0 * v.b_stride, v.b_stride, b_row, nc, b_pack.data);
      const out_panel out = output_panel_view(v, m0, n0, cols, c_tmp.data);
      fs_sme2_gemm_q8_0_i8(blocks, a_pack.data, b_pack.data, units_f32.data, acc.data, out.data,
                           out.stride_bytes, rows, nc);
      finish_panel_view(v, out, m0, n0, rows, nc);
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
bool gemm_dot(const gemm_view& v, fs_sme2_path_t* path) {
  const size_t   m_dim  = v.m_dim;
  const size_t   n_dim  = v.n_dim;
  const size_t   k_dim  = v.k_dim;
  const size_t   blocks = k_dim / FS_QK8_0;
  const uint8_t* b      = static_cast<const uint8_t*>(v.b);
  const bool     digits = v.b_dtype == FS_DTYPE_I8 || v.b_dtype == FS_DTYPE_Q8_0;
  if (m_dim > dot_row_limit(v.b_dtype) || (digits && k_dim > kMaxExactK)) {
    return false;
  }
  scratch<float>  a_tmp(m_dim * k_dim);
  scratch<int8_t> a_int(digits ? m_dim * k_dim : 0u);
  scratch<float>  out(m_dim * n_dim);
  if (!a_tmp.data || !a_int.data || !out.data) {
    return false;
  }
  const float* a = load_act_rows(v, 0u, m_dim, a_tmp.data);
  if (digits) {
    for (size_t m = 0; m < m_dim; ++m) {
      if (!narrow_row(a + m * k_dim, k_dim, a_int.data + m * k_dim)) {
        return false;
      }
    }
  }
  for (size_t n = 0; n < n_dim; ++n) {
    const uint8_t* b_row = b + n * v.b_stride;
    for (size_t m = 0; m < m_dim; ++m) {
      const float*  af = a + m * k_dim;
      const int8_t* ai = a_int.data + m * k_dim;
      float         y  = 0.0f;
      switch (v.b_dtype) {
        case FS_DTYPE_I8:
          y = static_cast<float>(dot_i8(ai, reinterpret_cast<const int8_t*>(b_row), k_dim));
          break;
        case FS_DTYPE_Q8_0:
          y = dot_q8_0(ai, reinterpret_cast<const fs_block_q8_0_t*>(b_row), blocks);
          break;
        case FS_DTYPE_F16:
          y = dot_f16(af, reinterpret_cast<const uint16_t*>(b_row), k_dim);
          break;
        default:
          y = dot_f32(af, reinterpret_cast<const float*>(b_row), k_dim);
          break;
      }
      out.data[m * n_dim + n] = y;
    }
  }
  for (size_t m = 0; m < m_dim; ++m) {
    store_view_row(v, m, 0u, out.data + m * n_dim, n_dim);
  }
  *path = FS_SME2_PATH_DOT;
  return true;
}

#else

bool gemm_dot(const gemm_view&, fs_sme2_path_t*) { return false; }

#endif

/* Returns false when the reference must handle the view (shape, dtype, or scratch). */
bool run_gemm_view(const gemm_view& v, fs_sme2_path_t* path) {
  if (!v.a || !v.b || !v.c || v.m_dim == 0u || v.n_dim == 0u || v.k_dim == 0u ||
      !fs_sme2_thread_ready()) {
    return false;
  }
  if ((v.b_dtype == FS_DTYPE_Q8_0 || v.b_dtype == FS_DTYPE_Q4_0) && (v.k_dim % FS_QK8_0) != 0u) {
    return false;
  }
  if (v.b_dtype == FS_DTYPE_Q4_K && (v.k_dim % FS_QK_K) != 0u) {
    return false;
  }
  if (gemm_dot(v, path)) {
    return true;
  }
  /* Read per call: Linux lets each thread select its own streaming vector length. */
  const size_t svl = fs_sme2_svl_bytes();
  switch (v.b_dtype) {
    case FS_DTYPE_F32:
    case FS_DTYPE_F16:
    case FS_DTYPE_Q4_0:
    case FS_DTYPE_Q4_K:
      *path = FS_SME2_PATH_FMOPA;
      return gemm_fmopa(v, svl, 0u);
    case FS_DTYPE_I8:
      return gemm_i8(v, svl, path);
    case FS_DTYPE_Q8_0:
      return gemm_q8_smopa(v, svl, path);
    default:
      return false;
  }
}

bool run_gemm(const fs_op_desc_t* op, fs_sme2_path_t* path) {
  if (!has_host(op->input_a) || !has_host(op->input_b) || !has_host(op->output)) {
    return false;
  }
  return run_gemm_view(view_from_op(op), path);
}

/* Portable strided fallback when SME2 is unavailable or a caller holds live ZA. */
bool gemm_ref_view(const gemm_view& v) {
  scratch<float> a_row_buf(v.k_dim);
  scratch<float> out_row(v.n_dim);
  if (!a_row_buf.data || !out_row.data) {
    return false;
  }
  const auto* a_base = static_cast<const uint8_t*>(v.a);
  const auto* b_base = static_cast<const uint8_t*>(v.b);
  for (size_t m = 0; m < v.m_dim; ++m) {
    const float* a_row = nullptr;
    if (v.a_dtype == FS_DTYPE_F32) {
      a_row = reinterpret_cast<const float*>(a_base + m * v.a_stride);
    } else {
      widen_f16(reinterpret_cast<const uint16_t*>(a_base + m * v.a_stride), v.k_dim,
                a_row_buf.data);
      a_row = a_row_buf.data;
    }
    for (size_t n = 0; n < v.n_dim; ++n) {
      out_row.data[n] = fs_dot_row(a_row, FS_DTYPE_F32, b_base + n * v.b_stride, v.b_dtype, 0u,
                                   static_cast<uint32_t>(v.k_dim));
    }
    store_view_row(v, m, 0u, out_row.data, v.n_dim);
  }
  return true;
}

/* Largest finite IEEE-754 binary16 magnitude (65504.0f) as FP32 bits. */
constexpr uint32_t kF16MaxBits = 0x477fe000u;

bool f16_act_rows_safe(const uint8_t* base, fs_dtype_t dtype, size_t stride, size_t rows,
                       size_t cols) {
  if (dtype == FS_DTYPE_F16) {
#if defined(__aarch64__)
    const uint16x8_t exp_mask = vdupq_n_u16(0x7c00u);
#endif
    for (size_t r = 0; r < rows; ++r) {
      const auto* row = reinterpret_cast<const uint16_t*>(base + r * stride);
      size_t      c   = 0u;
#if defined(__aarch64__)
      uint16x8_t bad = vdupq_n_u16(0u);
      for (; c + 8u <= cols; c += 8u) {
        bad = vorrq_u16(bad, vceqq_u16(vandq_u16(vld1q_u16(row + c), exp_mask), exp_mask));
      }
      if (vmaxvq_u16(bad) != 0u) {
        return false;
      }
#endif
      for (; c < cols; ++c) {
        if ((row[c] & 0x7c00u) == 0x7c00u) {
          return false;
        }
      }
    }
    return true;
  }
  return max_abs_bits_rows(base, stride, rows, cols) <= kF16MaxBits;
}

/*
 * Verifies every Q4_0 / Q4_K / Q6_K block scale is finite and bounded so pre-multiplied FP16
 * sub-block scales and dequantized FP16 weights cannot overflow binary16 (65504.0f):
 *   Q4_0: |d| <= 4096.0f (0x6c00) -> |q - 8| * |d| <= 32768 < 65504.
 *   Q4_K: |d| <= 32.0f (0x5000), |dmin| <= 512.0f (0x6000) -> |15*63*d| + |63*dmin| <= 62496.
 *   Q6_K: |d| <= 15.0f (0x4b80) -> |32 * 128 * d| <= 61440 < 65504.
 * Binary16 magnitude bits (u & 0x7fffu) order finite values monotonically and place Inf/NaN >= 0x7c00.
 */
bool q4_scales_f16_safe(const uint8_t* b, size_t b_stride, fs_dtype_t dtype, size_t rows,
                        size_t k_dim) {
  if (dtype == FS_DTYPE_Q4_0) {
    const size_t blocks = k_dim / FS_QK8_0;
    for (size_t r = 0; r < rows; ++r) {
      const auto* row = reinterpret_cast<const fs_block_q4_0_t*>(b + r * b_stride);
      for (size_t bi = 0; bi < blocks; ++bi) {
        if ((row[bi].d & 0x7fffu) > 0x6c00u) {
          return false;
        }
      }
    }
    return true;
  }
  if (dtype == FS_DTYPE_Q4_K) {
    const size_t blocks = k_dim / FS_QK_K;
    for (size_t r = 0; r < rows; ++r) {
      const auto* row = reinterpret_cast<const fs_block_q4_k_t*>(b + r * b_stride);
      for (size_t bi = 0; bi < blocks; ++bi) {
        if ((row[bi].d & 0x7fffu) > 0x5000u || (row[bi].dmin & 0x7fffu) > 0x6000u) {
          return false;
        }
      }
    }
    return true;
  }
  if (dtype == FS_DTYPE_Q6_K) {
    const size_t blocks = k_dim / FS_QK_K;
    for (size_t r = 0; r < rows; ++r) {
      const auto* row = reinterpret_cast<const fs_block_q6_k_t*>(b + r * b_stride);
      for (size_t bi = 0; bi < blocks; ++bi) {
        if ((row[bi].d & 0x7fffu) > 0x4b80u) {
          return false;
        }
      }
    }
    return true;
  }
  return false;
}

/*
 * Fast 2-way F16 -> F32 FMOPA GEMM for on-demand Q4_0 / Q4_K / Q6_K weights (needs caps.f16f32).
 * Returns false (letting caller fall back to exact FP32 FMOPA / reference) if any activation or
 * block scale falls outside the safe finite binary16 range or scratch allocation fails.
 */
bool gemm_q4_f16_ondemand(const gemm_view& v, size_t svl) {
  if (!fs_sme2_probe().f16f32 ||
      (v.b_dtype != FS_DTYPE_Q4_0 && v.b_dtype != FS_DTYPE_Q4_K && v.b_dtype != FS_DTYPE_Q6_K) ||
      v.m_dim == 0u || v.n_dim == 0u || v.k_dim == 0u) {
    return false;
  }
  const uint8_t* a_base = static_cast<const uint8_t*>(v.a);
  const uint8_t* b_base = static_cast<const uint8_t*>(v.b);
  if (!f16_act_rows_safe(a_base, v.a_dtype, v.a_stride, v.m_dim, v.k_dim) ||
      !q4_scales_f16_safe(b_base, v.b_stride, v.b_dtype, v.n_dim, v.k_dim)) {
    return false;
  }

  const size_t lanes      = svl / 4u;
  const size_t cols       = kTiles * lanes;
  const bool   is_q4_k    = v.b_dtype == FS_DTYPE_Q4_K;
  const bool   is_q6_k    = v.b_dtype == FS_DTYPE_Q6_K;
  const size_t blk_elems  = (is_q4_k || is_q6_k) ? FS_QK_K : FS_QK8_0;
  const size_t blk_bytes  = is_q6_k   ? sizeof(fs_block_q6_k_t)
                            : is_q4_k ? sizeof(fs_block_q4_k_t)
                                      : sizeof(fs_block_q4_0_t);
  const size_t b_blk_vecs = is_q6_k ? 210u : (is_q4_k ? 144u : 18u);
  const size_t a_blk_vecs = blk_elems / 2u;
  const size_t m_dim      = v.m_dim;
  const size_t n_dim      = v.n_dim;
  const size_t k_dim      = v.k_dim;
  const bool   f16_in     = v.a_dtype == FS_DTYPE_F16;
  const bool   f16_out    = v.c_dtype == FS_DTYPE_F16;
  const bool   gemv       = m_dim == 1u;
  const size_t chunk      = min_size(kChunkPanels * lanes, m_dim);
  const size_t k_block    = !gemv && k_dim > kFmopaK + kFmopaK / 2u ? kFmopaK : k_dim;
  const size_t max_blocks = k_block / blk_elems;
  const size_t c_cols     = k_block < k_dim ? div_ceil(n_dim, cols) * cols : cols;

  const size_t       b_fmopa_vecs = is_q6_k ? 288u : (is_q4_k ? 160u : 18u);
  const size_t       a_vecs       = gemv ? 0u : div_ceil(chunk, lanes) * max_blocks * a_blk_vecs + 3u;
  scratch<uint8_t>   a_pack(a_vecs * svl);
  scratch<uint16_t>  a_row16(gemv && !f16_in ? k_dim : 0u);
  scratch<uint8_t>   b_pack((max_blocks * b_blk_vecs + 3u * kTiles) * svl);
  scratch<uint8_t>   b_unpacked((max_blocks * b_fmopa_vecs + 4u) * svl);
  scratch<float>     c_tmp(f16_out ? chunk * c_cols : 0u);
  if (!a_pack.data || !a_row16.data || !b_pack.data || !b_unpacked.data || !c_tmp.data) {
    return false;
  }

  if (gemv) {
    const uint16_t* x16 = nullptr;
    if (f16_in) {
      x16 = static_cast<const uint16_t*>(v.a);
    } else {
      narrow_f16(static_cast<const float*>(v.a), k_dim, a_row16.data);
      x16 = a_row16.data;
    }
    const size_t blocks  = k_dim / blk_elems;
    const size_t b_bytes = blocks * blk_bytes;
    for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
      const size_t nc = min_size(cols, n_dim - n0);
      if (is_q6_k) {
        fs_sme2_pack_q6_k_f16(b_base + n0 * v.b_stride, v.b_stride, b_bytes, nc, b_pack.data);
        fs_sme2_unpack_q6_k_f16_panel(blocks, b_pack.data, b_unpacked.data);
      } else if (is_q4_k) {
        fs_sme2_pack_q4_k_f16(b_base + n0 * v.b_stride, v.b_stride, b_bytes, nc, b_pack.data);
        fs_sme2_unpack_q4_k_f16_panel(blocks, b_pack.data, b_unpacked.data);
      } else {
        fs_sme2_pack_q4_0_f16(b_base + n0 * v.b_stride, v.b_stride, b_bytes, nc, b_pack.data);
        fs_sme2_unpack_q4_0_f16_panel(blocks, b_pack.data, b_unpacked.data);
      }
      const out_panel out = output_panel_view(v, 0u, n0, cols, c_tmp.data);
      if (is_q6_k) {
        fs_sme2_gemv_q6_k_f16(blocks, x16, b_unpacked.data, out.data, nc);
      } else if (is_q4_k) {
        fs_sme2_gemv_q4_k_f16(blocks, x16, b_unpacked.data, out.data, nc);
      } else {
        fs_sme2_gemv_q4_0_f16(blocks, x16, b_unpacked.data, out.data, nc);
      }
      finish_panel_view(v, out, 0u, n0, 1u, nc);
    }
    return true;
  }

  for (size_t m0 = 0; m0 < m_dim; m0 += chunk) {
    const size_t rows = min_size(chunk, m_dim - m0);
    for (size_t k0 = 0; k0 < k_dim; k0 += k_block) {
      const size_t kc      = min_size(k_block, k_dim - k0);
      const size_t blocks  = kc / blk_elems;
      const size_t a_panel = blocks * a_blk_vecs * svl;
      const size_t b_bytes = blocks * blk_bytes;
      const size_t b_off   = (k0 / blk_elems) * blk_bytes;
      for (size_t r = 0; r < rows; r += lanes) {
        const size_t mr = min_size(lanes, rows - r);
        uint8_t*     ap = a_pack.data + (r / lanes) * a_panel;
        if (f16_in) {
          fs_sme2_pack_words_x1(a_base + (m0 + r) * v.a_stride + k0 * 2u, v.a_stride, kc * 2u, mr,
                                ap);
        } else {
          fs_sme2_pack_f32_to_f16_x1(
              reinterpret_cast<const float*>(a_base + (m0 + r) * v.a_stride) + k0, v.a_stride, kc,
              mr, ap);
        }
      }
      for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
        const size_t    nc  = min_size(cols, n_dim - n0);
        const out_panel out =
            output_panel_view(v, m0, n0, cols, c_tmp.data + (c_cols > cols ? n0 * chunk : 0u));
        if (is_q6_k) {
          fs_sme2_pack_q6_k_f16(b_base + n0 * v.b_stride + b_off, v.b_stride, b_bytes, nc,
                                b_pack.data);
          fs_sme2_gemm_q6_k_f16_compact(blocks, a_pack.data, b_pack.data, b_unpacked.data,
                                        out.data, out.stride_bytes, rows, nc, k0 != 0u);
        } else if (is_q4_k) {
          fs_sme2_pack_q4_k_f16(b_base + n0 * v.b_stride + b_off, v.b_stride, b_bytes, nc,
                                b_pack.data);
          fs_sme2_gemm_q4_k_f16_compact(blocks, a_pack.data, b_pack.data, b_unpacked.data,
                                        out.data, out.stride_bytes, rows, nc, k0 != 0u);
        } else {
          fs_sme2_pack_q4_0_f16(b_base + n0 * v.b_stride + b_off, v.b_stride, b_bytes, nc,
                                b_pack.data);
          fs_sme2_gemm_q4_0_f16_compact(blocks, a_pack.data, b_pack.data, b_unpacked.data,
                                        out.data, out.stride_bytes, rows, nc, k0 != 0u);
        }
        if (k0 + kc == k_dim) {
          finish_panel_view(v, out, m0, n0, rows, nc);
        }
      }
    }
  }
  return true;
}

/* -------------------------------------------------------------------------
 * Persistent pre-packed F16-FMOPA weight buffers (caller-owned lifetime)
 * ------------------------------------------------------------------------- */

constexpr uint64_t kPackedMagic = 0x4653504b46313632ULL; /* "FSPKF162" */

struct fs_sme2_packed_hdr_t {
  uint64_t magic;
  uint32_t abi_version;
  uint32_t svl_bytes;
  uint32_t weight_dtype;
  uint32_t n_dim;
  uint32_t k_dim;
  uint32_t flags;
  uint64_t panel_bytes;
  uint64_t total_bytes;
  uint64_t reserved[2];
};

static_assert(sizeof(fs_sme2_packed_hdr_t) == 64u, "packed header must be 64 bytes");

bool compute_packed_layout(fs_dtype_t weight_dtype, uint32_t n_dim, uint32_t k_dim, size_t svl,
                           size_t* out_panel_bytes, size_t* out_total_bytes) {
  if (svl < 16u || svl > 256u || (svl & (svl - 1u)) != 0u || n_dim == 0u || k_dim == 0u) {
    return false;
  }
  size_t blocks    = 0u;
  size_t blk_vecs  = 0u;
  if (weight_dtype == FS_DTYPE_Q4_0) {
    if ((k_dim % FS_QK8_0) != 0u) {
      return false;
    }
    blocks   = k_dim / FS_QK8_0;
    blk_vecs = 18u;
  } else if (weight_dtype == FS_DTYPE_Q4_K) {
    if ((k_dim % FS_QK_K) != 0u) {
      return false;
    }
    blocks   = k_dim / FS_QK_K;
    blk_vecs = 144u;
  } else if (weight_dtype == FS_DTYPE_Q6_K) {
    if ((k_dim % FS_QK_K) != 0u) {
      return false;
    }
    blocks   = k_dim / FS_QK_K;
    blk_vecs = 210u;
  } else {
    return false;
  }
  if (blocks > SIZE_MAX / blk_vecs) {
    return false;
  }
  /* fs_sme2_pack_bytes writes in 4-vector groups; round panel vector count up to 4 so
   * odd Q4_0 block counts (18 * odd) never overrun the final panel. */
  const size_t raw_vecs = blocks * blk_vecs;
  if (raw_vecs > SIZE_MAX - 3u) {
    return false;
  }
  const size_t panel_vecs = fs_align_up(raw_vecs, 4u);
  if (panel_vecs > SIZE_MAX / svl) {
    return false;
  }
  const size_t panel_bytes = panel_vecs * svl;
  const size_t n_panels    = div_ceil(n_dim, svl);
  if (n_panels > (SIZE_MAX - sizeof(fs_sme2_packed_hdr_t)) / panel_bytes) {
    return false;
  }
  *out_panel_bytes = panel_bytes;
  *out_total_bytes = sizeof(fs_sme2_packed_hdr_t) + n_panels * panel_bytes;
  return true;
}

/*
 * Portable CPU fallback over a persistent packed F16-FMOPA weight buffer so contention on
 * Sme2LaneGuard (without RETURN_BUSY_ON_CONTENTION) or unavailable ZA always produces exact
 * compatible results without requiring access to the original raw weights.
 */
bool gemm_packed_ref_view(const fs_sme2_packed_hdr_t& hdr, const uint8_t* panels_base,
                          const void* src1, fs_dtype_t src1_dtype, size_t src1_stride,
                          void* dst, fs_dtype_t dst_dtype, size_t dst_stride, uint32_t m_dim) {
  const size_t     svl    = hdr.svl_bytes;
  const size_t     n_dim  = hdr.n_dim;
  const size_t     k_dim  = hdr.k_dim;
  const fs_dtype_t wdtype = static_cast<fs_dtype_t>(hdr.weight_dtype);
  const size_t     blocks = (wdtype == FS_DTYPE_Q4_0) ? (k_dim / FS_QK8_0) : (k_dim / FS_QK_K);

  scratch<float> a_row_f(k_dim);
  scratch<float> out_row(n_dim);
  if (!a_row_f.data || !out_row.data) {
    return false;
  }
  const auto* a_base = static_cast<const uint8_t*>(src1);
  const auto* c_base = static_cast<uint8_t*>(dst);
  const bool safe_f16_acts =
      (src1_dtype == FS_DTYPE_F16) ||
      f16_act_rows_safe(a_base, src1_dtype, src1_stride, m_dim, k_dim);
  for (size_t m = 0; m < m_dim; ++m) {
    if (src1_dtype == FS_DTYPE_F16) {
      widen_f16(reinterpret_cast<const uint16_t*>(a_base + m * src1_stride), k_dim, a_row_f.data);
    } else if (safe_f16_acts) {
      const auto* af = reinterpret_cast<const float*>(a_base + m * src1_stride);
      for (size_t k = 0; k < k_dim; ++k) {
        a_row_f.data[k] = fs_f16_to_f32(fs_f32_to_f16(af[k]));
      }
    } else {
      std::memcpy(a_row_f.data, a_base + m * src1_stride, k_dim * sizeof(float));
    }
    for (size_t n = 0; n < n_dim; ++n) {
      const size_t   np    = n / svl;
      const size_t   col   = n % svl;
      const uint8_t* panel = panels_base + np * static_cast<size_t>(hdr.panel_bytes);
      double         acc   = 0.0;
      if (wdtype == FS_DTYPE_Q4_K) {
        for (size_t bi = 0; bi < blocks; ++bi) {
          const uint8_t* sb      = panel + bi * 144u * svl;
          uint16_t       d_bits  = 0u, dmin_bits = 0u;
          std::memcpy(&d_bits, sb + col * 2u, sizeof(d_bits));
          std::memcpy(&dmin_bits, sb + 2u * svl + col * 2u, sizeof(dmin_bits));
          const float    d_f32    = fs_f16_to_f32(d_bits);
          const float    ndmin_f  = -fs_f16_to_f32(dmin_bits);
          const uint8_t* sc_base  = sb + 4u * svl;
          const uint8_t* nibbles  = sb + 16u * svl;
          for (size_t s = 0; s < 8u; ++s) {
            uint8_t sc = 0u, mn = 0u;
            if (s < 4u) {
              sc = sc_base[s * svl + col] & 63u;
              mn = sc_base[(s + 4u) * svl + col] & 63u;
            } else {
              const size_t  k  = s - 4u;
              const uint8_t s8 = sc_base[(k + 8u) * svl + col];
              sc = static_cast<uint8_t>((s8 & 0x0fu) | ((sc_base[k * svl + col] >> 6u) << 4u));
              mn = static_cast<uint8_t>((s8 >> 4u) | ((sc_base[(k + 4u) * svl + col] >> 6u) << 4u));
            }
            const float    ds    = fs_f16_to_f32(fs_f32_to_f16(d_f32 * static_cast<float>(sc)));
            const float    ms    = fs_f16_to_f32(fs_f32_to_f16(ndmin_f * static_cast<float>(mn)));
            const uint8_t* sn    = nibbles + s * 16u * svl;
            const size_t   k_off = bi * FS_QK_K + s * 32u;
            for (size_t t = 0; t < 16u; ++t) {
              const uint8_t pair = sn[(t / 4u) * 4u * svl + 4u * col + (t & 3u)];
              const float   w0   = fs_f16_to_f32(fs_f32_to_f16(
                  std::fma(static_cast<float>(pair & 0x0fu), ds, ms)));
              const float   w1   = fs_f16_to_f32(fs_f32_to_f16(
                  std::fma(static_cast<float>(pair >> 4u), ds, ms)));
              acc += static_cast<double>(a_row_f.data[k_off + 2u * t]) * w0 +
                     static_cast<double>(a_row_f.data[k_off + 2u * t + 1u]) * w1;
            }
          }
        }
      } else if (wdtype == FS_DTYPE_Q6_K) {
        const size_t   q_step = svl / 4u;
        const size_t   qt     = col / q_step;
        const size_t   cq     = col % q_step;
        const bool     hi_n   = (qt & 1u) != 0u;
        const unsigned sh_h   = static_cast<unsigned>(2u * qt);
        for (size_t bi = 0; bi < blocks; ++bi) {
          const uint8_t* sb     = panel + bi * 210u * svl;
          uint16_t       d_bits = 0u;
          std::memcpy(&d_bits, sb + col * 2u, sizeof(d_bits));
          const float    d_f32  = fs_f16_to_f32(d_bits);
          const int8_t*  sc_p   = reinterpret_cast<const int8_t*>(sb + 2u * svl);
          const uint8_t* quants = sb + 18u * svl;
          for (size_t s = 0; s < 16u; ++s) {
            const float    ds    = fs_f16_to_f32(fs_f32_to_f16(d_f32 * static_cast<float>(sc_p[s * svl + col])));
            const uint8_t* sq    = quants + s * 12u * svl;
            const size_t   k_off = bi * FS_QK_K + s * 16u;
            for (size_t g = 0; g < 4u; ++g) {
              const uint8_t* qg   = sq + g * 3u * svl;
              const uint8_t* ql_p = qg + (qt >= 2u ? svl : 0u) + 4u * cq;
              const uint8_t* qh_p = qg + 2u * svl + 4u * cq;
              for (size_t j = 0; j < 4u; ++j) {
                const unsigned ql = hi_n ? (ql_p[j] >> 4u) : (ql_p[j] & 0x0fu);
                const unsigned qh = ((qh_p[j] >> sh_h) & 3u) ^ 2u;
                const int8_t   qv = static_cast<int8_t>(static_cast<int>(ql | (qh << 4u)) - 32);
                const float    wv = fs_f16_to_f32(fs_f32_to_f16(static_cast<float>(qv) * ds));
                acc += static_cast<double>(a_row_f.data[k_off + 4u * g + j]) * wv;
              }
            }
          }
        }
      } else {
        for (size_t bi = 0; bi < blocks; ++bi) {
          const uint8_t* blk     = panel + bi * 18u * svl;
          uint16_t       d_bits  = 0u;
          std::memcpy(&d_bits, blk + col * 2u, sizeof(d_bits));
          const float    d       = fs_f16_to_f32(d_bits);
          const uint8_t* nibbles = blk + 2u * svl;
          const size_t   k_off   = bi * FS_QK8_0;
          for (size_t t = 0; t < 16u; ++t) {
            const uint8_t pair = nibbles[(t / 4u) * 4u * svl + 4u * col + (t & 3u)];
            const float   w0   = fs_f16_to_f32(fs_f32_to_f16(
                static_cast<float>(static_cast<int>(pair & 0x0fu) - 8) * d));
            const float   w1   = fs_f16_to_f32(fs_f32_to_f16(
                static_cast<float>(static_cast<int>(pair >> 4u) - 8) * d));
            acc += static_cast<double>(a_row_f.data[k_off + 2u * t]) * w0 +
                   static_cast<double>(a_row_f.data[k_off + 2u * t + 1u]) * w1;
          }
        }
      }
      out_row.data[n] = static_cast<float>(acc);
    }
    store_act_ptr(const_cast<uint8_t*>(c_base) + m * dst_stride, dst_dtype, FS_ACT_NONE,
                  out_row.data, n_dim);
  }
  return true;
}

/* Query Linux per-thread streaming vector length directly (may change via prctl). */
inline size_t cached_svl_bytes() {
  return fs_sme2_svl_bytes();
}

bool gemm_packed_sme2(const fs_sme2_packed_hdr_t& hdr, const uint8_t* panels_base,
                      const void* src1, fs_dtype_t src1_dtype, size_t src1_stride,
                      void* dst, fs_dtype_t dst_dtype, size_t dst_stride, uint32_t m_dim) {
  const size_t svl = cached_svl_bytes();
  if (svl != hdr.svl_bytes || !fs_sme2_thread_ready()) {
    return false;
  }
  const uint8_t* a_base = static_cast<const uint8_t*>(src1);
  if (!f16_act_rows_safe(a_base, src1_dtype, src1_stride, m_dim, hdr.k_dim)) {
    return false;
  }
  const size_t     lanes       = svl / 4u;
  const size_t     cols        = kTiles * lanes;
  const fs_dtype_t wdtype      = static_cast<fs_dtype_t>(hdr.weight_dtype);
  const bool       is_q4_k     = wdtype == FS_DTYPE_Q4_K;
  const bool       is_q6_k     = wdtype == FS_DTYPE_Q6_K;
  const size_t     blk_elems   = (is_q4_k || is_q6_k) ? FS_QK_K : FS_QK8_0;
  const size_t     a_blk_vecs  = blk_elems / 2u;
  const size_t     n_dim       = hdr.n_dim;
  const size_t     k_dim       = hdr.k_dim;
  const size_t     blocks      = k_dim / blk_elems;
  const bool       f16_in      = src1_dtype == FS_DTYPE_F16;
  const bool       f16_out     = dst_dtype == FS_DTYPE_F16;
  const size_t     panel_bytes = static_cast<size_t>(hdr.panel_bytes);

  const gemm_view v = {src1, src1_dtype, src1_stride, nullptr, wdtype, 0u,
                       dst,  dst_dtype,  dst_stride,  FS_ACT_NONE,
                       m_dim, n_dim,     k_dim};

  if (m_dim == 1u) {
    const size_t      b_fmopa_vecs = is_q6_k ? 288u : (is_q4_k ? 160u : 18u);
    scratch<uint16_t> a_row16(f16_in ? 0u : k_dim);
    scratch<uint8_t>  b_unpacked((blocks * b_fmopa_vecs + 4u) * svl);
    scratch<float>    c_tmp(f16_out ? cols : 0u);
    if (!a_row16.data || !b_unpacked.data || !c_tmp.data) {
      return false;
    }
    const uint16_t* x16 = nullptr;
    if (f16_in) {
      x16 = static_cast<const uint16_t*>(src1);
    } else {
      narrow_f16(static_cast<const float*>(src1), k_dim, a_row16.data);
      x16 = a_row16.data;
    }
    for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
      const size_t    nc    = min_size(cols, n_dim - n0);
      const uint8_t*  panel = panels_base + (n0 / cols) * panel_bytes;
      const out_panel out   = output_panel_view(v, 0u, n0, cols, c_tmp.data);
      if (is_q6_k) {
        fs_sme2_unpack_q6_k_f16_panel(blocks, panel, b_unpacked.data);
        fs_sme2_gemv_q6_k_f16(blocks, x16, b_unpacked.data, out.data, nc);
      } else if (is_q4_k) {
        fs_sme2_unpack_q4_k_f16_panel(blocks, panel, b_unpacked.data);
        fs_sme2_gemv_q4_k_f16(blocks, x16, b_unpacked.data, out.data, nc);
      } else {
        fs_sme2_unpack_q4_0_f16_panel(blocks, panel, b_unpacked.data);
        fs_sme2_gemv_q4_0_f16(blocks, x16, b_unpacked.data, out.data, nc);
      }
      finish_panel_view(v, out, 0u, n0, 1u, nc);
    }
    return true;
  }

  /* Amortize compact->FMOPA panel unpack across up to 32 row panels (M <= 512 in one pass) and
   * fuse all N-panels + batched A-packing into ~1 SMSTART/SMSTOP per K-block (k_block=2048 so
   * K <= 3072 runs in a single K-pass with zero C-tile resume traffic). */
  constexpr size_t kPackedChunkPanels = 32u;
  constexpr size_t kCompactFmopaK     = 2048u;
  const size_t     chunk              = min_size(kPackedChunkPanels * lanes, m_dim);
  const size_t     k_block            = k_dim > kCompactFmopaK + kCompactFmopaK / 2u
                                            ? kCompactFmopaK
                                            : k_dim;
  const size_t     max_blocks         = k_block / blk_elems;
  const size_t     b_blk_vecs         = is_q6_k ? 210u : (is_q4_k ? 144u : 18u);
  const size_t     b_fmopa_vecs       = is_q6_k ? 288u : (is_q4_k ? 160u : 18u);
  const size_t     c_cols             = k_block < k_dim ? div_ceil(n_dim, cols) * cols : cols;
  const size_t     a_vecs             = div_ceil(chunk, lanes) * max_blocks * a_blk_vecs + 3u;
  scratch<uint8_t> a_pack(a_vecs * svl);
  scratch<uint8_t> b_unpacked((max_blocks * b_fmopa_vecs + 4u) * svl);
  scratch<float>   c_tmp(f16_out ? chunk * c_cols : 0u);
  if (!a_pack.data || !b_unpacked.data || !c_tmp.data) {
    return false;
  }
  for (size_t m0 = 0; m0 < m_dim; m0 += chunk) {
    const size_t rows = min_size(chunk, m_dim - m0);
    for (size_t k0 = 0; k0 < k_dim; k0 += k_block) {
      const size_t kc         = min_size(k_block, k_dim - k0);
      const size_t kc_blocks  = kc / blk_elems;
      const size_t a_panel    = kc_blocks * a_blk_vecs * svl;
      const size_t b_blk_off  = (k0 / blk_elems) * b_blk_vecs * svl;
      if (f16_in) {
        for (size_t r = 0; r < rows; r += lanes) {
          const size_t mr = min_size(lanes, rows - r);
          fs_sme2_pack_words_x1(a_base + (m0 + r) * src1_stride + k0 * 2u, src1_stride, kc * 2u,
                                mr, a_pack.data + (r / lanes) * a_panel);
        }
      } else {
        fs_sme2_pack_f32_to_f16_x1_panels(
            reinterpret_cast<const float*>(a_base + m0 * src1_stride) + k0, src1_stride, kc, rows,
            a_pack.data, a_panel);
      }
      if (!f16_out) {
        auto* out_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(dst) + m0 * dst_stride);
        if (is_q6_k) {
          fs_sme2_gemm_q6_k_f16_compact_panels(kc_blocks, a_pack.data, panels_base + b_blk_off,
                                               panel_bytes, b_unpacked.data, out_f32, dst_stride,
                                               rows, n_dim, k0 != 0u);
        } else if (is_q4_k) {
          fs_sme2_gemm_q4_k_f16_compact_panels(kc_blocks, a_pack.data, panels_base + b_blk_off,
                                               panel_bytes, b_unpacked.data, out_f32, dst_stride,
                                               rows, n_dim, k0 != 0u);
        } else {
          fs_sme2_gemm_q4_0_f16_compact_panels(kc_blocks, a_pack.data, panels_base + b_blk_off,
                                               panel_bytes, b_unpacked.data, out_f32, dst_stride,
                                               rows, n_dim, k0 != 0u);
        }
        continue;
      }
      for (size_t n0 = 0; n0 < n_dim; n0 += cols) {
        const size_t    nc    = min_size(cols, n_dim - n0);
        const uint8_t*  panel = panels_base + (n0 / cols) * panel_bytes + b_blk_off;
        const out_panel out   =
            output_panel_view(v, m0, n0, cols, c_tmp.data + (c_cols > cols ? n0 * chunk : 0u));
        if (is_q6_k) {
          fs_sme2_gemm_q6_k_f16_compact(kc_blocks, a_pack.data, panel, b_unpacked.data, out.data,
                                        out.stride_bytes, rows, nc, k0 != 0u);
        } else if (is_q4_k) {
          fs_sme2_gemm_q4_k_f16_compact(kc_blocks, a_pack.data, panel, b_unpacked.data, out.data,
                                        out.stride_bytes, rows, nc, k0 != 0u);
        } else {
          fs_sme2_gemm_q4_0_f16_compact(kc_blocks, a_pack.data, panel, b_unpacked.data, out.data,
                                        out.stride_bytes, rows, nc, k0 != 0u);
        }
        if (k0 + kc == k_dim) {
          finish_panel_view(v, out, m0, n0, rows, nc);
        }
      }
    }
  }
  return true;
}

/*
 * Stateless, pure-NEON (or portable scalar) M == 1 GEMV over a caller-selected slice of
 * persistent packed panels. Uses zero SME2/ZA instructions and zero shared locks so multiple
 * caller threads saturate multi-core LPDDR bandwidth during token decode.
 */
#if defined(__aarch64__)
static inline void neon_load_f16_16(const uint16_t* src, float32x4_t& f0, float32x4_t& f1,
                                    float32x4_t& f2, float32x4_t& f3) {
  const uint16x8_t h0 = vld1q_u16(src);
  const uint16x8_t h1 = vld1q_u16(src + 8);
  f0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0)));
  f1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0)));
  f2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1)));
  f3 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1)));
}

/*
 * Fast baseline ARMv8 NEON SMLAL (8-bit signed activation x 4/6-bit weight -> int16 -> FP32)
 * inner loops for M == 1 decode over persistent packed panels.
 *
 * Quantizes each 32- or 16-element activation sub-block to exact 8-bit signed qx in [-127, 127]
 * (matching Q8_K precision) so every int16 partial sum is strictly bounded:
 *   Q4_K / Q4_0: 32 * 8 * 127 = 32512 < 32767 (q biased by -8 -> [-8, 7]),
 *   Q6_K:         8 * 32 * 127 = 32512 < 32767 (two 4-pair halves widened to int32).
 */

/* Single-pass register-resident NEON finite/subnormal check + Q8 sub-block activation quantization.
 * Loads each 16- or 32-element sub-block into NEON registers once (zero pass-2 reload) and returns
 * false (triggering exact FP32 scalar fallback) if any element is non-finite or subnormal. */
static bool quantize_x_subblocks_checked(const float* x, size_t k_dim, size_t sub_len,
                                         int8_t* out_qx, float* out_dx, int32_t* out_qisum) {
  const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
  const uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
  const uint32x4_t min_norm = vdupq_n_u32(0x0da24260u); /* 1e-30f */
  const uint32x4_t zero_u   = vdupq_n_u32(0u);
  const int32x4_t  vlo      = vdupq_n_s32(-127);
  const int32x4_t  vhi      = vdupq_n_s32(127);

  auto check_and_max = [&](float32x4_t xv, float32x4_t& vmax, uint32x4_t& vbad) {
    const uint32x4_t au = vandq_u32(vreinterpretq_u32_f32(xv), abs_mask);
    const uint32x4_t nf = vceqq_u32(vandq_u32(au, exp_mask), exp_mask);
    const uint32x4_t sn = vandq_u32(vcgtq_u32(au, zero_u), vcltq_u32(au, min_norm));
    vbad = vorrq_u32(vbad, vorrq_u32(nf, sn));
    vmax = vmaxq_f32(vmax, vreinterpretq_f32_u32(au));
  };

  const size_t n_sub = k_dim / sub_len;
  if (sub_len == 32u) {
    for (size_t g = 0; g < n_sub; ++g) {
      const float*      xg   = x + g * 32u;
      int8_t*           qxg  = out_qx + g * 32u;
      const float32x4_t x0   = vld1q_f32(xg + 0u);
      const float32x4_t x1   = vld1q_f32(xg + 4u);
      const float32x4_t x2   = vld1q_f32(xg + 8u);
      const float32x4_t x3   = vld1q_f32(xg + 12u);
      const float32x4_t x4   = vld1q_f32(xg + 16u);
      const float32x4_t x5   = vld1q_f32(xg + 20u);
      const float32x4_t x6   = vld1q_f32(xg + 24u);
      const float32x4_t x7   = vld1q_f32(xg + 28u);
      float32x4_t       vmax = vdupq_n_f32(0.0f);
      uint32x4_t        vbad = vdupq_n_u32(0u);
      check_and_max(x0, vmax, vbad);
      check_and_max(x1, vmax, vbad);
      check_and_max(x2, vmax, vbad);
      check_and_max(x3, vmax, vbad);
      check_and_max(x4, vmax, vbad);
      check_and_max(x5, vmax, vbad);
      check_and_max(x6, vmax, vbad);
      check_and_max(x7, vmax, vbad);
      if (vmaxvq_u32(vbad) != 0u) {
        return false;
      }
      const float x_max = vmaxvq_f32(vmax);
      if (x_max < 1e-30f) {
        out_dx[g] = 0.0f;
        if (out_qisum) out_qisum[g] = 0;
        vst1q_s8(qxg + 0u, vdupq_n_s8(0));
        vst1q_s8(qxg + 16u, vdupq_n_s8(0));
        continue;
      }
      const float       inv  = 127.0f / x_max;
      const float       dx   = x_max / 127.0f;
      out_dx[g]              = dx;
      const float32x4_t vinv = vdupq_n_f32(inv);
      const int32x4_t   q0   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x0, vinv)), vlo), vhi);
      const int32x4_t   q1   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x1, vinv)), vlo), vhi);
      const int32x4_t   q2   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x2, vinv)), vlo), vhi);
      const int32x4_t   q3   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x3, vinv)), vlo), vhi);
      const int32x4_t   q4   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x4, vinv)), vlo), vhi);
      const int32x4_t   q5   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x5, vinv)), vlo), vhi);
      const int32x4_t   q6   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x6, vinv)), vlo), vhi);
      const int32x4_t   q7   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x7, vinv)), vlo), vhi);
      const int16x8_t   s01  = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
      const int16x8_t   s23  = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
      const int16x8_t   s45  = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
      const int16x8_t   s67  = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));
      vst1q_s8(qxg + 0u,  vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
      vst1q_s8(qxg + 16u, vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)));
      if (out_qisum) {
        const int32x4_t sum03 = vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3));
        const int32x4_t sum47 = vaddq_s32(vaddq_s32(q4, q5), vaddq_s32(q6, q7));
        out_qisum[g]          = vaddvq_s32(vaddq_s32(sum03, sum47));
      }
    }
    return true;
  }

  if (sub_len == 16u) {
    for (size_t g = 0; g < n_sub; ++g) {
      const float*      xg   = x + g * 16u;
      int8_t*           qxg  = out_qx + g * 16u;
      const float32x4_t x0   = vld1q_f32(xg + 0u);
      const float32x4_t x1   = vld1q_f32(xg + 4u);
      const float32x4_t x2   = vld1q_f32(xg + 8u);
      const float32x4_t x3   = vld1q_f32(xg + 12u);
      float32x4_t       vmax = vdupq_n_f32(0.0f);
      uint32x4_t        vbad = vdupq_n_u32(0u);
      check_and_max(x0, vmax, vbad);
      check_and_max(x1, vmax, vbad);
      check_and_max(x2, vmax, vbad);
      check_and_max(x3, vmax, vbad);
      if (vmaxvq_u32(vbad) != 0u) {
        return false;
      }
      const float x_max = vmaxvq_f32(vmax);
      if (x_max < 1e-30f) {
        out_dx[g] = 0.0f;
        if (out_qisum) out_qisum[g] = 0;
        vst1q_s8(qxg, vdupq_n_s8(0));
        continue;
      }
      const float       inv  = 127.0f / x_max;
      const float       dx   = x_max / 127.0f;
      out_dx[g]              = dx;
      const float32x4_t vinv = vdupq_n_f32(inv);
      const int32x4_t   q0   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x0, vinv)), vlo), vhi);
      const int32x4_t   q1   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x1, vinv)), vlo), vhi);
      const int32x4_t   q2   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x2, vinv)), vlo), vhi);
      const int32x4_t   q3   = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(x3, vinv)), vlo), vhi);
      const int16x8_t   s01  = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
      const int16x8_t   s23  = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
      vst1q_s8(qxg, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
      if (out_qisum) {
        out_qisum[g] = vaddvq_s32(vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
      }
    }
    return true;
  }

  for (size_t g = 0; g < n_sub; ++g) {
    const float* xg   = x + g * sub_len;
    int8_t*      qxg  = out_qx + g * sub_len;
    float32x4_t  vmax = vdupq_n_f32(0.0f);
    uint32x4_t   vbad = vdupq_n_u32(0u);
    for (size_t j = 0; j < sub_len; j += 4u) {
      check_and_max(vld1q_f32(xg + j), vmax, vbad);
    }
    if (vmaxvq_u32(vbad) != 0u) {
      return false;
    }
    const float x_max = vmaxvq_f32(vmax);
    if (x_max < 1e-30f) {
      out_dx[g] = 0.0f;
      if (out_qisum) out_qisum[g] = 0;
      std::memset(qxg, 0, sub_len);
      continue;
    }
    const float       inv   = 127.0f / x_max;
    const float       dx    = x_max / 127.0f;
    out_dx[g]               = dx;
    const float32x4_t vinv  = vdupq_n_f32(inv);
    int32x4_t         visum = vdupq_n_s32(0);
    for (size_t j = 0; j < sub_len; j += 8u) {
      const int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xg + j), vinv)), vlo), vhi);
      const int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xg + j + 4u), vinv)), vlo), vhi);
      visum              = vaddq_s32(visum, vaddq_s32(q0, q1));
      const int16x8_t q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
      vst1_s8(qxg + j, vqmovn_s16(q16));
    }
    if (out_qisum) out_qisum[g] = vaddvq_s32(visum);
  }
  return true;
}

#if defined(__AARCH64EB__)
#undef FS_NEON_DOT_DISPATCH
#define FS_NEON_DOT_DISPATCH 0
#elif !defined(FS_NEON_DOT_DISPATCH)
#if (defined(__clang__) && __clang_major__ >= 14) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11)
#define FS_NEON_DOT_DISPATCH 1
#else
#define FS_NEON_DOT_DISPATCH 0
#endif
#endif

#if FS_NEON_DOT_DISPATCH
/*
 * Zero-zip ARMv8.6 USDOT / ARMv8.2 SDOT decode micro-kernels operating directly on the
 * compact 4-K-grouped packed weight layouts (Q4_K 144-vec, Q4_0 18-vec, Q6_K 210-vec).
 * Running 16 columns (4 accumulators) per pass keeps live NEON state within the 32
 * architectural Q-registers (0 stack spills, 0 vzip permutes across all three dtypes).
 */
template <bool LowHalf>
__attribute__((target("+i8mm"), always_inline)) static inline void q4k_usdot_subblock_cols(
    const uint8_t* sn, const uint8_t* sc0_p, size_t step4, size_t cols_aligned,
    uint8x16_t mask0f, uint8x16_t mask3f,
    int8x16_t qx_even, int8x16_t qx_odd, float fisum, float32x4_t vdx,
    const float* dm_tmp, float* acc) {
  for (size_t c0 = 0; c0 < cols_aligned; c0 += 16u) {
    const uint8_t* sp0 = sc0_p + c0;
    const uint8_t* sp1 = sp0 + step4;
    uint8x16_t sc_u8, mn_u8;
    if constexpr (LowHalf) {
      sc_u8 = vandq_u8(vld1q_u8(sp0), mask3f);
      mn_u8 = vandq_u8(vld1q_u8(sp1), mask3f);
    } else {
      const uint8x16_t s_lo = vld1q_u8(sp1 + step4);
      sc_u8 = vsliq_n_u8(s_lo, vshrq_n_u8(vld1q_u8(sp0), 6), 4);
      mn_u8 = vsliq_n_u8(vshrq_n_u8(s_lo, 4), vshrq_n_u8(vld1q_u8(sp1), 6), 4);
    }

    const uint8_t* pg = sn + 4u * c0;
    int32x4_t u0 = vdupq_n_s32(0), u1 = vdupq_n_s32(0);
    int32x4_t u2 = vdupq_n_s32(0), u3 = vdupq_n_s32(0);
#define FS_USDOT_4X16_ITER(LANE)                                                   \
  do {                                                                             \
    const uint8x16_t w0 = vld1q_u8(pg + 0u);                                       \
    const uint8x16_t w1 = vld1q_u8(pg + 16u);                                      \
    const uint8x16_t w2 = vld1q_u8(pg + 32u);                                      \
    const uint8x16_t w3 = vld1q_u8(pg + 48u);                                      \
    u0 = vusdotq_laneq_s32(u0, vandq_u8(w0, mask0f), qx_even, LANE);               \
    u0 = vusdotq_laneq_s32(u0, vshrq_n_u8(w0, 4),    qx_odd,  LANE);               \
    u1 = vusdotq_laneq_s32(u1, vandq_u8(w1, mask0f), qx_even, LANE);               \
    u1 = vusdotq_laneq_s32(u1, vshrq_n_u8(w1, 4),    qx_odd,  LANE);               \
    u2 = vusdotq_laneq_s32(u2, vandq_u8(w2, mask0f), qx_even, LANE);               \
    u2 = vusdotq_laneq_s32(u2, vshrq_n_u8(w2, 4),    qx_odd,  LANE);               \
    u3 = vusdotq_laneq_s32(u3, vandq_u8(w3, mask0f), qx_even, LANE);               \
    u3 = vusdotq_laneq_s32(u3, vshrq_n_u8(w3, 4),    qx_odd,  LANE);               \
    pg += step4;                                                                   \
  } while (0)
    FS_USDOT_4X16_ITER(0);
    FS_USDOT_4X16_ITER(1);
    FS_USDOT_4X16_ITER(2);
    FS_USDOT_4X16_ITER(3);
#undef FS_USDOT_4X16_ITER

    /* Preserve bit-exact FP16 scale round-trip on d*sc and -dmin*mn (with -dmin pre-negated
     * once per superblock in dm_tmp) for exact greedy multi-turn parity. Multiply by vdx
     * AFTER subtraction so d*dx never overflows to Inf. */
    const float* dm = dm_tmp + 2u * c0;
    {
      const uint16x8_t  sc01 = vmovl_u8(vget_low_u8(sc_u8));
      const uint16x8_t  mn01 = vmovl_u8(vget_low_u8(mn_u8));
      const float32x4_t d0   = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(
          vcvtq_f32_u32(vmovl_u16(vget_low_u16(sc01))), vld1q_f32(dm + 0u))));
      const float32x4_t m0   = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(
          vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn01))), vld1q_f32(dm + 16u))));
      vst1q_f32(acc + c0 + 0u,
                vfmaq_f32(vld1q_f32(acc + c0 + 0u),
                          vfmaq_n_f32(vmulq_f32(vcvtq_f32_s32(u0), d0), m0, fisum), vdx));
      const float32x4_t d1   = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(
          vcvtq_f32_u32(vmovl_u16(vget_high_u16(sc01))), vld1q_f32(dm + 4u))));
      const float32x4_t m1   = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(
          vcvtq_f32_u32(vmovl_u16(vget_high_u16(mn01))), vld1q_f32(dm + 20u))));
      vst1q_f32(acc + c0 + 4u,
                vfmaq_f32(vld1q_f32(acc + c0 + 4u),
                          vfmaq_n_f32(vmulq_f32(vcvtq_f32_s32(u1), d1), m1, fisum), vdx));
    }
    {
      const uint16x8_t  sc23 = vmovl_u8(vget_high_u8(sc_u8));
      const uint16x8_t  mn23 = vmovl_u8(vget_high_u8(mn_u8));
      const float32x4_t d2   = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(
          vcvtq_f32_u32(vmovl_u16(vget_low_u16(sc23))), vld1q_f32(dm + 8u))));
      const float32x4_t m2   = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(
          vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn23))), vld1q_f32(dm + 24u))));
      vst1q_f32(acc + c0 + 8u,
                vfmaq_f32(vld1q_f32(acc + c0 + 8u),
                          vfmaq_n_f32(vmulq_f32(vcvtq_f32_s32(u2), d2), m2, fisum), vdx));
      const float32x4_t d3   = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(
          vcvtq_f32_u32(vmovl_u16(vget_high_u16(sc23))), vld1q_f32(dm + 12u))));
      const float32x4_t m3   = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(
          vcvtq_f32_u32(vmovl_u16(vget_high_u16(mn23))), vld1q_f32(dm + 28u))));
      vst1q_f32(acc + c0 + 12u,
                vfmaq_f32(vld1q_f32(acc + c0 + 12u),
                          vfmaq_n_f32(vmulq_f32(vcvtq_f32_s32(u3), d3), m3, fisum), vdx));
    }
  }
}

__attribute__((target("+i8mm"), noinline)) static void gemv_q4k_panel_usdot(
    const uint8_t* panel, size_t blocks, size_t svl, size_t cols_aligned,
    const int8_t* qx_all, const float* dx_all, const int32_t* q_isum,
    float* dm_tmp, float* acc) {
  if (blocks == 0u || cols_aligned == 0u) return;
  const uint8x16_t mask0f = vdupq_n_u8(0x0fu);
  const uint8x16_t mask3f = vdupq_n_u8(0x3fu);
  const size_t     step4  = 4u * svl;
  const size_t     step16 = 16u * svl;

  for (const uint8_t* sb = panel; blocks > 0u; --blocks) {
    const uint8_t* sn        = sb + step16;
    bool           dm_loaded = false;
    for (size_t s = 0; s < 8u; ++s, sn += step16, qx_all += 32u, ++dx_all, ++q_isum) {
      const float dx = *dx_all;
      if (dx == 0.0f) continue;
      if (!dm_loaded) {
        dm_loaded = true;
        const uint16_t* dp = reinterpret_cast<const uint16_t*>(sb);
        const uint16_t* mp = reinterpret_cast<const uint16_t*>(sb + 2u * svl);
        for (size_t c = 0; c < cols_aligned; c += 16u) {
          float32x4_t f0, f1, f2, f3;
          float*      dm = dm_tmp + 2u * c;
          neon_load_f16_16(dp + c, f0, f1, f2, f3);
          vst1q_f32(dm + 0u,  f0);
          vst1q_f32(dm + 4u,  f1);
          vst1q_f32(dm + 8u,  f2);
          vst1q_f32(dm + 12u, f3);
          neon_load_f16_16(mp + c, f0, f1, f2, f3);
          vst1q_f32(dm + 16u, vnegq_f32(f0));
          vst1q_f32(dm + 20u, vnegq_f32(f1));
          vst1q_f32(dm + 24u, vnegq_f32(f2));
          vst1q_f32(dm + 28u, vnegq_f32(f3));
        }
      }
      if (s + 1u < 8u || blocks > 1u) {
        const uint8_t* pf = sn + step16;
        __builtin_prefetch(pf + 0u * step4, 0, 1);
        __builtin_prefetch(pf + 1u * step4, 0, 1);
        __builtin_prefetch(pf + 2u * step4, 0, 1);
        __builtin_prefetch(pf + 3u * step4, 0, 1);
      }
      const int8x16x2_t qx_eo   = vld2q_s8(qx_all);
      const int8x16_t   qx_even = qx_eo.val[0];
      const int8x16_t   qx_odd  = qx_eo.val[1];
      const float       fisum   = static_cast<float>(*q_isum);
      const float32x4_t vdx     = vdupq_n_f32(dx);
      const uint8_t*    sc0_p   = sb + (4u + (s & 3u)) * svl;

      if (s < 4u) {
        q4k_usdot_subblock_cols<true>(sn, sc0_p, step4, cols_aligned, mask0f, mask3f,
                                      qx_even, qx_odd, fisum, vdx, dm_tmp, acc);
      } else {
        q4k_usdot_subblock_cols<false>(sn, sc0_p, step4, cols_aligned, mask0f, mask3f,
                                       qx_even, qx_odd, fisum, vdx, dm_tmp, acc);
      }
    }
    sb = sn;
  }
}

__attribute__((target("+i8mm"), noinline)) static void gemv_q40_panel_usdot(
    const uint8_t* panel, size_t blocks, size_t svl, size_t cols_aligned,
    const int8_t* qx_all, const float* dx_all, const int32_t* q_isum, float* acc) {
  if (blocks == 0u || cols_aligned == 0u) return;
  const uint8x16_t mask0f = vdupq_n_u8(0x0fu);
  const size_t     step4  = 4u * svl;
  const size_t     step18 = 18u * svl;

  for (const uint8_t* blk = panel; blocks > 0u; --blocks, blk += step18, qx_all += FS_QK8_0, ++dx_all, ++q_isum) {
    const float dx = *dx_all;
    if (dx == 0.0f) continue;
    const uint16_t* d_p     = reinterpret_cast<const uint16_t*>(blk);
    const uint8_t*  nibbles = blk + 2u * svl;
    if (blocks > 1u) {
      __builtin_prefetch(blk + step18, 0, 0);
      __builtin_prefetch(blk + step18 + step4, 0, 0);
    }
    const int8x16x2_t qx_eo   = vld2q_s8(qx_all);
    const int8x16_t   qx_even = qx_eo.val[0];
    const int8x16_t   qx_odd  = qx_eo.val[1];
    /* Exact integer bias subtraction (sum(q*qx) - 8*sum(qx)) guarantees q == 8 cancels to 0. */
    const int32x4_t   vbias8  = vdupq_n_s32(8 * (*q_isum));
    const float32x4_t vdx     = vdupq_n_f32(dx);

    for (size_t c0 = 0; c0 < cols_aligned; c0 += 16u) {
      const uint8_t* pg = nibbles + 4u * c0;
      int32x4_t u0 = vdupq_n_s32(0), u1 = vdupq_n_s32(0), u2 = vdupq_n_s32(0), u3 = vdupq_n_s32(0);
#define FS_Q40_USDOT_4X16(LANE)                                                    \
  do {                                                                             \
    const uint8x16_t w0 = vld1q_u8(pg + 0u);                                       \
    const uint8x16_t w1 = vld1q_u8(pg + 16u);                                      \
    const uint8x16_t w2 = vld1q_u8(pg + 32u);                                      \
    const uint8x16_t w3 = vld1q_u8(pg + 48u);                                      \
    u0 = vusdotq_laneq_s32(u0, vandq_u8(w0, mask0f), qx_even, LANE);               \
    u0 = vusdotq_laneq_s32(u0, vshrq_n_u8(w0, 4),    qx_odd,  LANE);               \
    u1 = vusdotq_laneq_s32(u1, vandq_u8(w1, mask0f), qx_even, LANE);               \
    u1 = vusdotq_laneq_s32(u1, vshrq_n_u8(w1, 4),    qx_odd,  LANE);               \
    u2 = vusdotq_laneq_s32(u2, vandq_u8(w2, mask0f), qx_even, LANE);               \
    u2 = vusdotq_laneq_s32(u2, vshrq_n_u8(w2, 4),    qx_odd,  LANE);               \
    u3 = vusdotq_laneq_s32(u3, vandq_u8(w3, mask0f), qx_even, LANE);               \
    u3 = vusdotq_laneq_s32(u3, vshrq_n_u8(w3, 4),    qx_odd,  LANE);               \
  } while (0)
      FS_Q40_USDOT_4X16(0);
      pg += step4;
      FS_Q40_USDOT_4X16(1);
      pg += step4;
      FS_Q40_USDOT_4X16(2);
      pg += step4;
      FS_Q40_USDOT_4X16(3);
#undef FS_Q40_USDOT_4X16
      float32x4_t d0, d1, d2, d3;
      neon_load_f16_16(d_p + c0, d0, d1, d2, d3);
      /* Multiply bounded dot by d BEFORE vdx so large d*dx never overflows to Inf and yields 0*Inf=NaN. */
      vst1q_f32(acc + c0 + 0u,  vfmaq_f32(vld1q_f32(acc + c0 + 0u),  vmulq_f32(vcvtq_f32_s32(vsubq_s32(u0, vbias8)), d0), vdx));
      vst1q_f32(acc + c0 + 4u,  vfmaq_f32(vld1q_f32(acc + c0 + 4u),  vmulq_f32(vcvtq_f32_s32(vsubq_s32(u1, vbias8)), d1), vdx));
      vst1q_f32(acc + c0 + 8u,  vfmaq_f32(vld1q_f32(acc + c0 + 8u),  vmulq_f32(vcvtq_f32_s32(vsubq_s32(u2, vbias8)), d2), vdx));
      vst1q_f32(acc + c0 + 12u, vfmaq_f32(vld1q_f32(acc + c0 + 12u), vmulq_f32(vcvtq_f32_s32(vsubq_s32(u3, vbias8)), d3), vdx));
    }
  }
}

template <int Lane>
__attribute__((target("+dotprod"), always_inline)) static inline int32x4_t neon_sdot_lane(
    int32x4_t acc, int8x16_t a, int8x16_t b) {
  __asm__("sdot %0.4s, %1.16b, %2.4b[%c3]"
          : "+w"(acc)
          : "w"(a), "x"(b), "i"(Lane));
  return acc;
}

template <int Lane>
__attribute__((target("+dotprod"), always_inline)) static inline void q6k_4k_sdot_quad(
    const uint8_t* p, size_t svl, size_t svl2, uint8x16_t mask_c0, int8x16_t qxv,
    int32x4_t& u0, int32x4_t& u1, int32x4_t& u2, int32x4_t& u3) {
  const uint8x16_t ql0 = vld1q_u8(p);
  const uint8x16_t ql1 = vld1q_u8(p + svl);
  const uint8x16_t qh  = vld1q_u8(p + svl2);
  const int8x16_t  w0  = vshrq_n_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshlq_n_u8(ql0, 2), qh, 6)), 2);
  const int8x16_t  w1  = vshrq_n_s8(vreinterpretq_s8_u8(vbslq_u8(mask_c0, vshlq_n_u8(qh, 4), vshrq_n_u8(ql0, 2))), 2);
  const int8x16_t  w2  = vshrq_n_s8(vreinterpretq_s8_u8(vbslq_u8(mask_c0, vshlq_n_u8(qh, 2), vshlq_n_u8(ql1, 2))), 2);
  const int8x16_t  w3  = vshrq_n_s8(vreinterpretq_s8_u8(vbslq_u8(mask_c0, qh, vshrq_n_u8(ql1, 2))), 2);
  u0 = neon_sdot_lane<Lane>(u0, w0, qxv);
  u1 = neon_sdot_lane<Lane>(u1, w1, qxv);
  u2 = neon_sdot_lane<Lane>(u2, w2, qxv);
  u3 = neon_sdot_lane<Lane>(u3, w3, qxv);
}

static inline void q6k_acc_quarter4(float* acc, const int8_t* sc_p, const float* d_tmp,
                                    size_t col, int32x4_t u, float32x4_t vdx) {
  uint32_t sc_u32 = 0u;
  std::memcpy(&sc_u32, sc_p + col, sizeof(sc_u32));
  const int8x8_t    sc_s8  = vreinterpret_s8_u32(vdup_n_u32(sc_u32));
  const int16x8_t   sc_s16 = vmovl_s8(sc_s8);
  const float32x4_t sc_f32 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(sc_s16)));
  const float32x4_t d_f32  = vld1q_f32(d_tmp + col);
  /* Match stock FP32 d*scale in the SDOT fast path (<= 6.5e-5 vs FP16-rounded ref). */
  const float32x4_t ds     = vmulq_f32(sc_f32, d_f32);
  vst1q_f32(acc + col, vfmaq_f32(vld1q_f32(acc + col), vmulq_f32(vcvtq_f32_s32(u), ds), vdx));
}

__attribute__((target("+dotprod"), noinline)) static void gemv_q6k_panel_sdot(
    const uint8_t* panel, size_t blocks, size_t svl, size_t cols_aligned,
    const int8_t* qx_all, const float* dx_all, float* d_tmp, float* acc) {
  const size_t q_step = svl / 4u;
  if (blocks == 0u || cols_aligned == 0u || q_step == 0u) return;
  const uint8x16_t mask_c0 = vdupq_n_u8(0xc0u);
  const size_t     svl2    = 2u * svl;
  const size_t     step3   = 3u * svl;
  const size_t     step12  = 12u * svl;

  for (const uint8_t* sb = panel; blocks > 0u; --blocks) {
    const int8_t*  sc_p     = reinterpret_cast<const int8_t*>(sb + svl2);
    const uint8_t* sq       = sb + 18u * svl;
    bool           d_loaded = false;
    for (size_t s = 0; s < 16u; ++s, sq += step12, sc_p += svl, qx_all += 16u, ++dx_all) {
      const float dx = *dx_all;
      if (dx == 0.0f) continue;
      if (!d_loaded) {
        d_loaded = true;
        const uint16_t* d_p = reinterpret_cast<const uint16_t*>(sb);
        for (size_t c = 0; c < svl; c += 16u) {
          float32x4_t f0, f1, f2, f3;
          neon_load_f16_16(d_p + c, f0, f1, f2, f3);
          vst1q_f32(d_tmp + c + 0u,  f0);
          vst1q_f32(d_tmp + c + 4u,  f1);
          vst1q_f32(d_tmp + c + 8u,  f2);
          vst1q_f32(d_tmp + c + 12u, f3);
        }
      }
      if (s + 1u < 16u || blocks > 1u) {
        const uint8_t* pf = sq + step12;
        __builtin_prefetch(pf, 0, 1);
        __builtin_prefetch(pf + svl, 0, 1);
        __builtin_prefetch(pf + svl2, 0, 1);
      }
      const int8x16_t   qxv = vld1q_s8(qx_all);
      const float32x4_t vdx = vdupq_n_f32(dx);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
      for (size_t q = 0; q < q_step; q += 4u) {
        const uint8_t* p = sq + 4u * q;
        __asm__("" : "+r"(p));
        int32x4_t u0 = vdupq_n_s32(0), u1 = vdupq_n_s32(0);
        int32x4_t u2 = vdupq_n_s32(0), u3 = vdupq_n_s32(0);
        q6k_4k_sdot_quad<0>(p, svl, svl2, mask_c0, qxv, u0, u1, u2, u3);
        p += step3;
        q6k_4k_sdot_quad<1>(p, svl, svl2, mask_c0, qxv, u0, u1, u2, u3);
        p += step3;
        q6k_4k_sdot_quad<2>(p, svl, svl2, mask_c0, qxv, u0, u1, u2, u3);
        p += step3;
        q6k_4k_sdot_quad<3>(p, svl, svl2, mask_c0, qxv, u0, u1, u2, u3);

        size_t col = q;
        __asm__("" : "+r"(col));
        q6k_acc_quarter4(acc, sc_p, d_tmp, col, u0, vdx);
        col += q_step;
        __asm__("" : "+r"(col));
        q6k_acc_quarter4(acc, sc_p, d_tmp, col, u1, vdx);
        col += q_step;
        __asm__("" : "+r"(col));
        q6k_acc_quarter4(acc, sc_p, d_tmp, col, u2, vdx);
        col += q_step;
        __asm__("" : "+r"(col));
        q6k_acc_quarter4(acc, sc_p, d_tmp, col, u3, vdx);
      }
    }
    sb = sq;
  }
}
#endif /* FS_NEON_DOT_DISPATCH */

__attribute__((noinline)) static void gemv_q4k_panel_smlal(
    const uint8_t* panel, size_t blocks, size_t svl, size_t cols_aligned,
    const int8_t* qx_all, const float* dx_all, const int32_t* q_isum, float* acc) {
  const uint8x16_t mask0f = vdupq_n_u8(0x0fu);
  const uint8x16_t mask3f = vdupq_n_u8(0x3fu);
  const int8x16_t  v8     = vdupq_n_s8(8);
  for (size_t bi = 0; bi < blocks; ++bi) {
    const uint8_t*  sb      = panel + bi * 144u * svl;
    const uint16_t* d_p     = reinterpret_cast<const uint16_t*>(sb);
    const uint16_t* dmin_p  = reinterpret_cast<const uint16_t*>(sb + 2u * svl);
    const uint8_t*  sc_base = sb + 4u * svl;
    const uint8_t*  nibbles = sb + 16u * svl;
    for (size_t s = 0; s < 8u; ++s) {
      const size_t g  = bi * 8u + s;
      const float  dx = dx_all[g];
      if (dx == 0.0f) continue;
      const int32x4_t   vbias8 = vdupq_n_s32(8 * q_isum[g]);
      const float       fisum  = static_cast<float>(q_isum[g]);
      const float32x4_t vdx    = vdupq_n_f32(dx);
      const int8_t*     qx     = qx_all + g * 32u;
      const uint8_t*    sn     = nibbles + s * 16u * svl;

      for (size_t c0 = 0; c0 < cols_aligned; c0 += 16u) {
        int16x8_t u0 = vdupq_n_s16(0), u1 = vdupq_n_s16(0);
        for (size_t gr = 0; gr < 4u; ++gr) {
          const uint8x16x4_t rows4 = vld4q_u8(sn + gr * 4u * svl + 4u * c0);
          for (size_t r = 0; r < 4u; ++r) {
            const size_t     t      = gr * 4u + r;
            const int8x16_t  vx0    = vdupq_n_s8(qx[2u * t]);
            const int8x8_t   vx0_lo = vget_low_s8(vx0);
            const int8x16_t  vx1    = vdupq_n_s8(qx[2u * t + 1u]);
            const int8x8_t   vx1_lo = vget_low_s8(vx1);
            const uint8x16_t raw    = rows4.val[r];
            const int8x16_t  lo     = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), v8);
            const int8x16_t  hi     = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
            u0 = vmlal_s8(u0, vget_low_s8(lo), vx0_lo);
            u1 = vmlal_high_s8(u1, lo, vx0);
            u0 = vmlal_s8(u0, vget_low_s8(hi), vx1_lo);
            u1 = vmlal_high_s8(u1, hi, vx1);
          }
        }
        float32x4_t bd0, bd1, bd2, bd3, bm0, bm1, bm2, bm3;
        neon_load_f16_16(d_p + c0, bd0, bd1, bd2, bd3);
        neon_load_f16_16(dmin_p + c0, bm0, bm1, bm2, bm3);
        bm0 = vnegq_f32(bm0); bm1 = vnegq_f32(bm1); bm2 = vnegq_f32(bm2); bm3 = vnegq_f32(bm3);
        uint8x16_t sc_u8, mn_u8;
        if (s < 4u) {
          sc_u8 = vandq_u8(vld1q_u8(sc_base + s * svl + c0), mask3f);
          mn_u8 = vandq_u8(vld1q_u8(sc_base + (s + 4u) * svl + c0), mask3f);
        } else {
          const size_t     k    = s - 4u;
          const uint8x16_t s_lo = vld1q_u8(sc_base + (k + 8u) * svl + c0);
          sc_u8 = vsliq_n_u8(s_lo, vshrq_n_u8(vld1q_u8(sc_base + k * svl + c0), 6), 4);
          mn_u8 = vsliq_n_u8(vshrq_n_u8(s_lo, 4),
                             vshrq_n_u8(vld1q_u8(sc_base + (k + 4u) * svl + c0), 6), 4);
        }
        const uint16x8_t  sc_lo16 = vmovl_u8(vget_low_u8(sc_u8));
        const uint16x8_t  sc_hi16 = vmovl_u8(vget_high_u8(sc_u8));
        const uint16x8_t  mn_lo16 = vmovl_u8(vget_low_u8(mn_u8));
        const uint16x8_t  mn_hi16 = vmovl_u8(vget_high_u8(mn_u8));
        const float32x4_t d0 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(sc_lo16))),  bd0)));
        const float32x4_t d1 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(sc_lo16))), bd1)));
        const float32x4_t d2 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(sc_hi16))),  bd2)));
        const float32x4_t d3 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(sc_hi16))), bd3)));
        const float32x4_t m0 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn_lo16))),  bm0)));
        const float32x4_t m1 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(mn_lo16))), bm1)));
        const float32x4_t m2 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(mn_hi16))),  bm2)));
        const float32x4_t m3 = vcvt_f32_f16(vcvt_f16_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(mn_hi16))), bm3)));
        const float32x4_t t0 = vfmaq_n_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(vmovl_s16(vget_low_s16(u0)),  vbias8)), d0), m0, fisum);
        const float32x4_t t1 = vfmaq_n_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(vmovl_s16(vget_high_s16(u0)), vbias8)), d1), m1, fisum);
        const float32x4_t t2 = vfmaq_n_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(vmovl_s16(vget_low_s16(u1)),  vbias8)), d2), m2, fisum);
        const float32x4_t t3 = vfmaq_n_f32(vmulq_f32(vcvtq_f32_s32(vaddq_s32(vmovl_s16(vget_high_s16(u1)), vbias8)), d3), m3, fisum);
        vst1q_f32(acc + c0 + 0u,  vfmaq_f32(vld1q_f32(acc + c0 + 0u),  t0, vdx));
        vst1q_f32(acc + c0 + 4u,  vfmaq_f32(vld1q_f32(acc + c0 + 4u),  t1, vdx));
        vst1q_f32(acc + c0 + 8u,  vfmaq_f32(vld1q_f32(acc + c0 + 8u),  t2, vdx));
        vst1q_f32(acc + c0 + 12u, vfmaq_f32(vld1q_f32(acc + c0 + 12u), t3, vdx));
      }
    }
  }
}

__attribute__((noinline)) static void gemv_q40_panel_smlal(
    const uint8_t* panel, size_t blocks, size_t svl, size_t cols_aligned,
    const int8_t* qx_all, const float* dx_all, float* acc) {
  const uint8x16_t mask0f = vdupq_n_u8(0x0fu);
  const int8x16_t  v8     = vdupq_n_s8(8);
  for (size_t bi = 0; bi < blocks; ++bi) {
    const float dx = dx_all[bi];
    if (dx == 0.0f) continue;
    const uint8_t*    blk     = panel + bi * 18u * svl;
    const uint16_t*   d_p     = reinterpret_cast<const uint16_t*>(blk);
    const uint8_t*    nibbles = blk + 2u * svl;
    const int8_t*     qx      = qx_all + bi * FS_QK8_0;
    const float32x4_t vdx     = vdupq_n_f32(dx);
    for (size_t c0 = 0; c0 < cols_aligned; c0 += 16u) {
      int16x8_t u0 = vdupq_n_s16(0), u1 = vdupq_n_s16(0);
      for (size_t gr = 0; gr < 4u; ++gr) {
        const uint8x16x4_t rows4 = vld4q_u8(nibbles + gr * 4u * svl + 4u * c0);
        for (size_t j = 0; j < 4u; ++j) {
          const size_t    t      = gr * 4u + j;
          const int8x16_t vx0    = vdupq_n_s8(qx[2u * t]);
          const int8x8_t  vx0_lo = vget_low_s8(vx0);
          const int8x16_t vx1    = vdupq_n_s8(qx[2u * t + 1u]);
          const int8x8_t  vx1_lo = vget_low_s8(vx1);
          const uint8x16_t raw   = rows4.val[j];
          const int8x16_t  lo    = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), v8);
          const int8x16_t  hi    = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), v8);
          u0 = vmlal_s8(u0, vget_low_s8(lo), vx0_lo);
          u1 = vmlal_high_s8(u1, lo, vx0);
          u0 = vmlal_s8(u0, vget_low_s8(hi), vx1_lo);
          u1 = vmlal_high_s8(u1, hi, vx1);
        }
      }
      float32x4_t d0, d1, d2, d3;
      neon_load_f16_16(d_p + c0, d0, d1, d2, d3);
      vst1q_f32(acc + c0 + 0u,  vfmaq_f32(vld1q_f32(acc + c0 + 0u),  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(u0))),  d0), vdx));
      vst1q_f32(acc + c0 + 4u,  vfmaq_f32(vld1q_f32(acc + c0 + 4u),  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(u0))), d1), vdx));
      vst1q_f32(acc + c0 + 8u,  vfmaq_f32(vld1q_f32(acc + c0 + 8u),  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(u1))),  d2), vdx));
      vst1q_f32(acc + c0 + 12u, vfmaq_f32(vld1q_f32(acc + c0 + 12u), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(u1))), d3), vdx));
    }
  }
}

__attribute__((noinline)) static void gemv_q6k_panel_smlal(
    const uint8_t* panel, size_t blocks, size_t svl, size_t cols_aligned,
    const int8_t* qx_all, const float* dx_all, float* acc) {
  if (blocks == 0u || cols_aligned == 0u) return;
  const size_t q_step = svl / 4u;
  for (size_t bi = 0; bi < blocks; ++bi) {
    const uint8_t*  sb     = panel + bi * 210u * svl;
    const uint16_t* d_p    = reinterpret_cast<const uint16_t*>(sb);
    const int8_t*   sc_all = reinterpret_cast<const int8_t*>(sb + 2u * svl);
    const uint8_t*  quants = sb + 18u * svl;
    for (size_t s = 0; s < 16u; ++s) {
      const size_t g  = bi * 16u + s;
      const float  dx = dx_all[g];
      if (dx == 0.0f) continue;
      const int8_t*  qx   = qx_all + g * 16u;
      const uint8_t* sq   = quants + s * 12u * svl;
      const int8_t*  sc_p = sc_all + s * svl;
      for (size_t q = 0; q < q_step; q += 4u) {
        int32_t sum_i[16] = {};
        for (size_t qg = 0; qg < 4u; ++qg) {
          const uint8_t*   sp  = sq + qg * 3u * svl + 4u * q;
          const uint8x16_t ql0 = vld1q_u8(sp);
          const uint8x16_t ql1 = vld1q_u8(sp + svl);
          const uint8x16_t qh  = vld1q_u8(sp + 2u * svl);
          int8_t wbuf[64];
          vst1q_s8(wbuf + 0,  vshrq_n_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshlq_n_u8(ql0, 2), qh, 6)), 2));
          vst1q_s8(wbuf + 16, vshrq_n_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshrq_n_u8(ql0, 2), vshrq_n_u8(qh, 2), 6)), 2));
          vst1q_s8(wbuf + 32, vshrq_n_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshlq_n_u8(ql1, 2), vshrq_n_u8(qh, 4), 6)), 2));
          vst1q_s8(wbuf + 48, vshrq_n_s8(vreinterpretq_s8_u8(vsliq_n_u8(vshrq_n_u8(ql1, 2), vshrq_n_u8(qh, 6), 6)), 2));
          for (size_t ci = 0; ci < 16u; ++ci) {
            sum_i[ci] += static_cast<int32_t>(wbuf[4u * ci + 0u]) * qx[4u * qg + 0u] +
                         static_cast<int32_t>(wbuf[4u * ci + 1u]) * qx[4u * qg + 1u] +
                         static_cast<int32_t>(wbuf[4u * ci + 2u]) * qx[4u * qg + 2u] +
                         static_cast<int32_t>(wbuf[4u * ci + 3u]) * qx[4u * qg + 3u];
          }
        }
        for (size_t qt = 0; qt < 4u; ++qt) {
          for (size_t ci = 0; ci < 4u; ++ci) {
            const size_t col = q + qt * q_step + ci;
            const float  ds  = fs_f16_to_f32(fs_f32_to_f16(fs_f16_to_f32(d_p[col]) * static_cast<float>(sc_p[col])));
            acc[col] += static_cast<float>(sum_i[qt * 4u + ci]) * ds * dx;
          }
        }
      }
    }
  }
}
#endif

__attribute__((noinline)) static bool gemv_packed_panel_fallback(
    fs_dtype_t wdtype, const uint8_t* panel, size_t k_dim, size_t svl, size_t nc,
    size_t cols_aligned, const float* x, const float* x_sum_p, float* acc) {
  (void)cols_aligned;
  (void)x_sum_p;
  if (wdtype == FS_DTYPE_Q4_K) {
    const size_t blocks = k_dim / FS_QK_K;
    for (size_t bi = 0; bi < blocks; ++bi) {
      const uint8_t*  sb      = panel + bi * 144u * svl;
      const uint16_t* d_p     = reinterpret_cast<const uint16_t*>(sb);
      const uint16_t* dmin_p  = reinterpret_cast<const uint16_t*>(sb + 2u * svl);
      const uint8_t*  sc_base = sb + 4u * svl;
      const uint8_t*  nibbles = sb + 16u * svl;
      for (size_t s = 0; s < 8u; ++s) {
        const float*   x_sub = x + bi * FS_QK_K + s * 32u;
        const uint8_t* sn    = nibbles + s * 16u * svl;
        for (size_t c = 0; c < nc; ++c) {
          uint8_t sc = 0u, mn = 0u;
          if (s < 4u) {
            sc = sc_base[s * svl + c] & 63u;
            mn = sc_base[(s + 4u) * svl + c] & 63u;
          } else {
            const size_t  k  = s - 4u;
            const uint8_t s8 = sc_base[(k + 8u) * svl + c];
            sc = static_cast<uint8_t>((s8 & 0x0fu) | ((sc_base[k * svl + c] >> 6u) << 4u));
            mn = static_cast<uint8_t>((s8 >> 4u) | ((sc_base[(k + 4u) * svl + c] >> 6u) << 4u));
          }
          const float ds = fs_f16_to_f32(fs_f32_to_f16(fs_f16_to_f32(d_p[c]) * static_cast<float>(sc)));
          const float ms = fs_f16_to_f32(fs_f32_to_f16(-fs_f16_to_f32(dmin_p[c]) * static_cast<float>(mn)));
          double      sum = 0.0, xs_d = 0.0;
          for (size_t t = 0; t < 16u; ++t) {
            const uint8_t pair = sn[(t / 4u) * 4u * svl + 4u * c + (t & 3u)];
            const double  x0   = static_cast<double>(x_sub[2u * t]);
            const double  x1   = static_cast<double>(x_sub[2u * t + 1u]);
            sum  += x0 * static_cast<double>(pair & 0x0fu) +
                    x1 * static_cast<double>(pair >> 4u);
            xs_d += x0 + x1;
          }
          acc[c] += static_cast<float>(sum * static_cast<double>(ds) +
                                       xs_d * static_cast<double>(ms));
        }
      }
    }
    return true;
  }
  if (wdtype == FS_DTYPE_Q4_0) {
    const size_t blocks = k_dim / FS_QK8_0;
    for (size_t bi = 0; bi < blocks; ++bi) {
      const uint8_t*  blk     = panel + bi * 18u * svl;
      const uint16_t* d_p     = reinterpret_cast<const uint16_t*>(blk);
      const uint8_t*  nibbles = blk + 2u * svl;
      const float*    x_sub   = x + bi * FS_QK8_0;
      for (size_t c = 0; c < nc; ++c) {
        double sum = 0.0;
        for (size_t t = 0; t < 16u; ++t) {
          const uint8_t pair = nibbles[(t / 4u) * 4u * svl + 4u * c + (t & 3u)];
          sum += static_cast<double>(x_sub[2u * t]) * static_cast<double>(static_cast<int>(pair & 0x0fu) - 8) +
                 static_cast<double>(x_sub[2u * t + 1u]) * static_cast<double>(static_cast<int>(pair >> 4u) - 8);
        }
        acc[c] += static_cast<float>(sum * static_cast<double>(fs_f16_to_f32(d_p[c])));
      }
    }
    return true;
  }
  if (wdtype == FS_DTYPE_Q6_K) {
    const size_t blocks = k_dim / FS_QK_K;
    const size_t q_step = svl / 4u;
    for (size_t bi = 0; bi < blocks; ++bi) {
      const uint8_t*  sb     = panel + bi * 210u * svl;
      const uint16_t* d_p    = reinterpret_cast<const uint16_t*>(sb);
      const int8_t*   sc_all = reinterpret_cast<const int8_t*>(sb + 2u * svl);
      const uint8_t*  quants = sb + 18u * svl;
      for (size_t s = 0; s < 16u; ++s) {
        const float*   x_sub = x + bi * FS_QK_K + s * 16u;
        const uint8_t* sq    = quants + s * 12u * svl;
        const int8_t*  sc_p  = sc_all + s * svl;
        for (size_t c = 0; c < nc; ++c) {
          const size_t   qt   = c / q_step;
          const size_t   cq   = c % q_step;
          const bool     hi_n = (qt & 1u) != 0u;
          const unsigned sh_h = static_cast<unsigned>(2u * qt);
          const float    ds   = fs_f16_to_f32(fs_f32_to_f16(fs_f16_to_f32(d_p[c]) * static_cast<float>(sc_p[c])));
          float          sum  = 0.0f;
          for (size_t g = 0; g < 4u; ++g) {
            const uint8_t* qg   = sq + g * 3u * svl;
            const uint8_t* ql_p = qg + (qt >= 2u ? svl : 0u) + 4u * cq;
            const uint8_t* qh_p = qg + 2u * svl + 4u * cq;
            for (size_t j = 0; j < 4u; ++j) {
              const unsigned ql = hi_n ? (ql_p[j] >> 4u) : (ql_p[j] & 0x0fu);
              const unsigned qh = ((qh_p[j] >> sh_h) & 3u) ^ 2u;
              const int8_t   qv = static_cast<int8_t>(static_cast<int>(ql | (qh << 4u)) - 32);
              sum += x_sub[4u * g + j] * static_cast<float>(qv);
            }
          }
          acc[c] += sum * ds;
        }
      }
    }
    return true;
  }
  return false;
}

bool gemv_packed_slice_cpu(const fs_sme2_packed_hdr_t& hdr, const uint8_t* panels_base,
                           const void* src1, fs_dtype_t src1_dtype, void* dst,
                           fs_dtype_t dst_dtype, size_t p_begin, size_t p_end) {
  if (p_begin >= p_end) {
    return true;
  }
  const size_t     svl         = hdr.svl_bytes;
  const size_t     n_dim       = hdr.n_dim;
  const size_t     k_dim       = hdr.k_dim;
  const fs_dtype_t wdtype      = static_cast<fs_dtype_t>(hdr.weight_dtype);
  const size_t     panel_bytes = static_cast<size_t>(hdr.panel_bytes);
  const size_t     c_elem      = dst_dtype == FS_DTYPE_F16 ? 2u : 4u;

#if defined(__aarch64__)
  const size_t sub_len = (wdtype == FS_DTYPE_Q6_K) ? 16u : 32u;
  const size_t n_sub   = k_dim / sub_len;
  const size_t n_xsum  = (wdtype == FS_DTYPE_Q6_K) ? 0u : n_sub;

  /* Single combined scratch allocation avoids per-slice allocator traffic across 1000+ calls/tok. */
  const size_t off_xsum  = fs_align_up(src1_dtype == FS_DTYPE_F16 ? k_dim * sizeof(float) : 0u, 64u);
  const size_t off_qx    = fs_align_up(off_xsum + n_xsum * sizeof(float), 64u);
  const size_t off_dx    = fs_align_up(off_qx + k_dim * sizeof(int8_t), 64u);
  const size_t off_qisum = fs_align_up(off_dx + n_sub * sizeof(float), 64u);
  const size_t off_dtmp  = fs_align_up(off_qisum + n_sub * sizeof(int32_t), 64u);
  const size_t dm_bytes  = (wdtype == FS_DTYPE_Q4_K ? 2u : 1u) * svl * sizeof(float);
  const size_t total_buf = off_dtmp + dm_bytes;
#else
  const size_t raw_buf   = src1_dtype == FS_DTYPE_F16 ? k_dim * sizeof(float) : 0u;
  const size_t total_buf = raw_buf > 0u ? raw_buf : 64u;
#endif
  /* Thread-local grow-only 64B-aligned scratch avoids per-slice take/give scans across
   * 1000+ calls/tok while freeing cleanly on thread exit and failing closed on OOM. */
  struct GemvWorkBuf {
    uint8_t* ptr = nullptr;
    size_t   cap = 0u;

    ~GemvWorkBuf() { std::free(ptr); }

    uint8_t* ensure(size_t bytes) {
      const size_t need = bytes > 0u ? bytes : 64u;
      if (need <= cap && ptr != nullptr) {
        return ptr;
      }
      void* next = nullptr;
      if (posix_memalign(&next, 64u, need) != 0 || next == nullptr) {
        return nullptr;
      }
      std::free(ptr);
      ptr = static_cast<uint8_t*>(next);
      cap = need;
      return ptr;
    }
  };
  thread_local GemvWorkBuf tl_work;
  uint8_t* const work_data = tl_work.ensure(total_buf);
  if (!work_data) {
    return false;
  }
  const float* x = nullptr;
  if (src1_dtype == FS_DTYPE_F32) {
    x = static_cast<const float*>(src1);
  } else {
    float* a_tmp = reinterpret_cast<float*>(work_data);
    widen_f16(static_cast<const uint16_t*>(src1), k_dim, a_tmp);
    x = a_tmp;
  }

#if defined(__aarch64__)
  float*   x_sum_p = reinterpret_cast<float*>(work_data + off_xsum);
  int8_t*  qx_p    = reinterpret_cast<int8_t*>(work_data + off_qx);
  float*   dx_p    = reinterpret_cast<float*>(work_data + off_dx);
  int32_t* qisum_p = reinterpret_cast<int32_t*>(work_data + off_qisum);
  float*   d_tmp_p = reinterpret_cast<float*>(work_data + off_dtmp);
#if FS_NEON_DOT_DISPATCH
  const fs_sme2_caps& caps = fs_sme2_probe();
#endif
  const bool x_all_normal = quantize_x_subblocks_checked(
      x, k_dim, sub_len, qx_p, dx_p,
      (wdtype == FS_DTYPE_Q4_K || wdtype == FS_DTYPE_Q4_0) ? qisum_p : nullptr);
#else
  const float* x_sum_p = nullptr;
#endif

  float acc[256];
  auto* dst_bytes = static_cast<uint8_t*>(dst);

  for (size_t p = p_begin; p < p_end; ++p) {
    const size_t   n0           = p * svl;
    const size_t   nc           = min_size(svl, n_dim - n0);
    const size_t   cols_aligned = fs_align_up(nc, 16u);
    const uint8_t* panel        = panels_base + p * panel_bytes;
    std::memset(acc, 0, svl * sizeof(float));

#if defined(__aarch64__)
    if (x_all_normal) {
      if (wdtype == FS_DTYPE_Q4_K) {
        const size_t blocks = k_dim / FS_QK_K;
#if FS_NEON_DOT_DISPATCH
        if (caps.i8mm) {
          gemv_q4k_panel_usdot(panel, blocks, svl, cols_aligned, qx_p, dx_p, qisum_p,
                               d_tmp_p, acc);
        } else
#endif
        {
          gemv_q4k_panel_smlal(panel, blocks, svl, cols_aligned, qx_p, dx_p, qisum_p, acc);
        }
      } else if (wdtype == FS_DTYPE_Q4_0) {
        const size_t blocks = k_dim / FS_QK8_0;
#if FS_NEON_DOT_DISPATCH
        if (caps.i8mm) {
          gemv_q40_panel_usdot(panel, blocks, svl, cols_aligned, qx_p, dx_p, qisum_p, acc);
        } else
#endif
        {
          gemv_q40_panel_smlal(panel, blocks, svl, cols_aligned, qx_p, dx_p, acc);
        }
      } else if (wdtype == FS_DTYPE_Q6_K) {
        const size_t blocks = k_dim / FS_QK_K;
#if FS_NEON_DOT_DISPATCH
        if (caps.dotprod) {
          gemv_q6k_panel_sdot(panel, blocks, svl, cols_aligned, qx_p, dx_p, d_tmp_p, acc);
        } else
#endif
        {
          gemv_q6k_panel_smlal(panel, blocks, svl, cols_aligned, qx_p, dx_p, acc);
        }
      } else {
        return false;
      }
      store_act_ptr(dst_bytes + n0 * c_elem, dst_dtype, FS_ACT_NONE, acc, nc);
      continue;
    }
#endif
    if (!gemv_packed_panel_fallback(wdtype, panel, k_dim, svl, nc, cols_aligned, x, x_sum_p, acc)) {
      return false;
    }
    store_act_ptr(dst_bytes + n0 * c_elem, dst_dtype, FS_ACT_NONE, acc, nc);
  }
  return true;
}

/*
 * Single process-wide non-blocking admission guard for Tensor G6's single
 * shared 512-bit SME2 unit. Both graph-API execution (fs_sme2_execute) and
 * private plugin dispatch (fs_priv_sme2_mul_mat_v1 / _packed_v1) share this
 * one atomic in libfreesched.so so concurrent callers never contend on ZA hardware.
 */
std::atomic<bool> g_sme2_lane_busy{false};

struct Sme2LaneGuard {
  bool owned = false;

  Sme2LaneGuard() {
    owned = !g_sme2_lane_busy.exchange(true, std::memory_order_acquire);
  }
  ~Sme2LaneGuard() {
    if (owned) {
      g_sme2_lane_busy.store(false, std::memory_order_release);
    }
  }
  Sme2LaneGuard(const Sme2LaneGuard&)            = delete;
  Sme2LaneGuard& operator=(const Sme2LaneGuard&) = delete;
};

fs_status_t run_gemm_slice(const gemm_view& v, bool fast_f16, bool return_busy_on_contention,
                           fs_sme2_path_t* out_path) {
  fs_sme2_path_t path = FS_SME2_PATH_REFERENCE;
  bool           done = false;
  if (fs_sme2_probe().usable) {
    Sme2LaneGuard lane;
    if (lane.owned) {
      if (fast_f16 && fs_sme2_probe().f16f32 &&
          (v.b_dtype == FS_DTYPE_Q4_K || v.b_dtype == FS_DTYPE_Q4_0 ||
           v.b_dtype == FS_DTYPE_Q6_K) &&
          fs_sme2_thread_ready()) {
        done = gemm_q4_f16_ondemand(v, fs_sme2_svl_bytes());
        if (done) {
          path = FS_SME2_PATH_FMOPA;
        }
      }
      if (!done) {
        done = run_gemm_view(v, &path);
      }
    } else if (return_busy_on_contention) {
      if (out_path) {
        *out_path = FS_SME2_PATH_REFERENCE;
      }
      return FS_ERR_BUSY;
    }
  }
  if (!done) {
    if (!gemm_ref_view(v)) {
      return FS_ERR_NO_MEMORY;
    }
    path = FS_SME2_PATH_REFERENCE;
  }
  if (out_path) {
    *out_path = path;
  }
  return FS_OK;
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

fs_status_t gemm_direct_impl(const void* src0, fs_dtype_t src0_dtype, size_t src0_row_bytes,
                             const void* src1, fs_dtype_t src1_dtype, size_t src1_row_bytes,
                             void* dst, fs_dtype_t dst_dtype, size_t dst_row_bytes,
                             uint32_t m_dim, uint32_t n_dim, uint32_t k_dim, bool fast_f16,
                             bool return_busy_on_contention, fs_sme2_path_t* out_path) {
  if (!src0 || !src1 || !dst || m_dim == 0u || n_dim == 0u || k_dim == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  if ((src1_dtype != FS_DTYPE_F32 && src1_dtype != FS_DTYPE_F16) ||
      (dst_dtype != FS_DTYPE_F32 && dst_dtype != FS_DTYPE_F16)) {
    return FS_ERR_INVALID_ARG;
  }
  switch (src0_dtype) {
    case FS_DTYPE_F32:
    case FS_DTYPE_F16:
    case FS_DTYPE_I8:
      break;
    case FS_DTYPE_Q8_0:
    case FS_DTYPE_Q4_0:
      if ((k_dim % FS_QK8_0) != 0u) {
        return FS_ERR_INVALID_ARG;
      }
      break;
    case FS_DTYPE_Q4_K:
    case FS_DTYPE_Q6_K:
      if ((k_dim % FS_QK_K) != 0u) {
        return FS_ERR_INVALID_ARG;
      }
      break;
    default:
      return FS_ERR_INVALID_ARG;
  }

  const size_t min_b_row = tight_weight_row_bytes(src0_dtype, k_dim);
  const size_t min_a_row = static_cast<size_t>(k_dim) * (src1_dtype == FS_DTYPE_F16 ? 2u : 4u);
  const size_t min_c_row = static_cast<size_t>(n_dim) * (dst_dtype == FS_DTYPE_F16 ? 2u : 4u);
  const size_t b_stride  = src0_row_bytes == 0u ? min_b_row : src0_row_bytes;
  const size_t a_stride  = src1_row_bytes == 0u ? min_a_row : src1_row_bytes;
  const size_t c_stride  = dst_row_bytes == 0u ? min_c_row : dst_row_bytes;
  if (b_stride < min_b_row || a_stride < min_a_row || c_stride < min_c_row) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t a_align = src1_dtype == FS_DTYPE_F16 ? 2u : 4u;
  const size_t c_align = dst_dtype == FS_DTYPE_F16 ? 2u : 4u;
  const size_t b_align = (src0_dtype == FS_DTYPE_F32)  ? 4u
                         : (src0_dtype == FS_DTYPE_I8) ? 1u
                                                       : 2u;
  if ((reinterpret_cast<uintptr_t>(src0) % b_align) != 0u ||
      (reinterpret_cast<uintptr_t>(src1) % a_align) != 0u ||
      (reinterpret_cast<uintptr_t>(dst) % c_align) != 0u ||
      (b_stride % b_align) != 0u || (a_stride % a_align) != 0u || (c_stride % c_align) != 0u) {
    return FS_ERR_INVALID_ARG;
  }

  const gemm_view view = {src1, src1_dtype, a_stride, src0, src0_dtype, b_stride,
                          dst,  dst_dtype,  c_stride, FS_ACT_NONE, m_dim, n_dim, k_dim};
  return run_gemm_slice(view, fast_f16, return_busy_on_contention, out_path);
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
      case FS_OP_VISION_CONV: {
        Sme2LaneGuard lane;
        if (lane.owned) {
          done = run_gemm(op, &path);
        }
        break;
      }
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

fs_status_t fs_sme2_gemm_direct(const void* src0, fs_dtype_t src0_dtype, size_t src0_row_bytes,
                                const void* src1, fs_dtype_t src1_dtype, size_t src1_row_bytes,
                                void* dst, fs_dtype_t dst_dtype, size_t dst_row_bytes,
                                uint32_t m_dim, uint32_t n_dim, uint32_t k_dim,
                                bool return_busy_on_contention, fs_sme2_path_t* out_path) {
  return gemm_direct_impl(src0, src0_dtype, src0_row_bytes, src1, src1_dtype, src1_row_bytes, dst,
                          dst_dtype, dst_row_bytes, m_dim, n_dim, k_dim, false,
                          return_busy_on_contention, out_path);
}

extern "C" int fs_priv_sme2_supports_v1(uint32_t   abi_version,
                                        fs_dtype_t weight_dtype,
                                        uint32_t   m_dim,
                                        uint32_t   n_dim,
                                        uint32_t   k_dim,
                                        uint32_t   flags) {
  if (abi_version != FS_PRIV_SME2_ABI_V1 || m_dim == 0u || n_dim == 0u || k_dim == 0u) {
    return 0;
  }
  const uint32_t known_flags = FS_PRIV_SME2_FLAG_ENABLE_Q4_K_FP32 |
                               FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION |
                               FS_PRIV_SME2_FLAG_FAST_F16;
  const fs_sme2_caps& caps = fs_sme2_probe();
  if ((flags & ~known_flags) != 0u || !caps.usable) {
    return 0;
  }
  if ((flags & FS_PRIV_SME2_FLAG_FAST_F16) != 0u && !caps.f16f32) {
    return 0;
  }
  switch (weight_dtype) {
    case FS_DTYPE_F32:
    case FS_DTYPE_F16:
    case FS_DTYPE_I8:
      return 1;
    case FS_DTYPE_Q8_0:
    case FS_DTYPE_Q4_0:
      return (k_dim % FS_QK8_0) == 0u ? 1 : 0;
    case FS_DTYPE_Q4_K:
      if ((k_dim % FS_QK_K) != 0u) {
        return 0;
      }
      /* Keep flags=0 rejecting dense Q4_K so callers explicitly opt in to either
       * FS_PRIV_SME2_FLAG_FAST_F16 (2-way F16-FMOPA) or FS_PRIV_SME2_FLAG_ENABLE_Q4_K_FP32. */
      if (m_dim > 1u &&
          (flags & (FS_PRIV_SME2_FLAG_ENABLE_Q4_K_FP32 | FS_PRIV_SME2_FLAG_FAST_F16)) == 0u) {
        return 0;
      }
      return 1;
    case FS_DTYPE_Q6_K:
      return ((k_dim % FS_QK_K) == 0u && caps.f16f32 &&
              (flags & FS_PRIV_SME2_FLAG_FAST_F16) != 0u)
                 ? 1
                 : 0;
    default:
      return 0;
  }
}

extern "C" fs_status_t fs_priv_sme2_mul_mat_v1(const fs_priv_sme2_mul_mat_v1_args_t* args) {
  if (!args || args->struct_size != sizeof(*args) || args->abi_version != FS_PRIV_SME2_ABI_V1 ||
      args->reserved != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t known_flags = FS_PRIV_SME2_FLAG_ENABLE_Q4_K_FP32 |
                               FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION |
                               FS_PRIV_SME2_FLAG_FAST_F16;
  if ((args->flags & ~known_flags) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  return gemm_direct_impl(args->src0, args->src0_dtype, args->src0_row_bytes,
                          args->src1, args->src1_dtype, args->src1_row_bytes,
                          args->dst, args->dst_dtype, args->dst_row_bytes,
                          args->m_dim, args->n_dim, args->k_dim,
                          (args->flags & FS_PRIV_SME2_FLAG_FAST_F16) != 0u,
                          (args->flags & FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION) != 0u,
                          nullptr);
}

extern "C" size_t fs_priv_sme2_packed_size_v1(uint32_t   abi_version,
                                              fs_dtype_t weight_dtype,
                                              uint32_t   n_dim,
                                              uint32_t   k_dim,
                                              uint32_t   flags) {
  if (abi_version != FS_PRIV_SME2_ABI_V1) {
    return 0u;
  }
  const uint32_t known_flags = FS_PRIV_SME2_FLAG_FAST_F16;
  const fs_sme2_caps& caps   = fs_sme2_probe();
  if ((flags & ~known_flags) != 0u || !caps.usable || !caps.f16f32) {
    return 0u;
  }
  size_t panel_bytes = 0u, total_bytes = 0u;
  if (!compute_packed_layout(weight_dtype, n_dim, k_dim, cached_svl_bytes(), &panel_bytes,
                             &total_bytes)) {
    return 0u;
  }
  return total_bytes;
}

extern "C" fs_status_t fs_priv_sme2_pack_weights_v1(
    const fs_priv_sme2_pack_weights_v1_args_t* args) {
  if (!args || args->struct_size != sizeof(*args) || args->abi_version != FS_PRIV_SME2_ABI_V1 ||
      args->reserved != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t known_flags = FS_PRIV_SME2_FLAG_FAST_F16;
  if ((args->flags & ~known_flags) != 0u || !args->src0 || !args->dst || args->n_dim == 0u ||
      args->k_dim == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const fs_sme2_caps& caps = fs_sme2_probe();
  if (!caps.usable || !caps.f16f32) {
    return FS_ERR_UNSUPPORTED;
  }
  if (args->src0_dtype != FS_DTYPE_Q4_0 && args->src0_dtype != FS_DTYPE_Q4_K &&
      args->src0_dtype != FS_DTYPE_Q6_K) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t min_b_row = tight_weight_row_bytes(args->src0_dtype, args->k_dim);
  if (min_b_row == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t b_stride = args->src0_row_bytes == 0u ? min_b_row : args->src0_row_bytes;
  if (b_stride < min_b_row || (reinterpret_cast<uintptr_t>(args->src0) % 2u) != 0u ||
      (b_stride % 2u) != 0u || (reinterpret_cast<uintptr_t>(args->dst) % 2u) != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t svl         = cached_svl_bytes();
  size_t       panel_bytes = 0u, total_bytes = 0u;
  if (!compute_packed_layout(args->src0_dtype, args->n_dim, args->k_dim, svl, &panel_bytes,
                             &total_bytes)) {
    return FS_ERR_INVALID_ARG;
  }
  if (args->dst_bytes < total_bytes) {
    return FS_ERR_INVALID_ARG;
  }
  const auto* b_base = static_cast<const uint8_t*>(args->src0);
  if (!q4_scales_f16_safe(b_base, b_stride, args->src0_dtype, args->n_dim, args->k_dim)) {
    return FS_ERR_UNSUPPORTED;
  }
  if (!fs_sme2_thread_ready()) {
    return FS_ERR_BUSY;
  }

  fs_sme2_packed_hdr_t hdr{};
  hdr.magic        = kPackedMagic;
  hdr.abi_version  = FS_PRIV_SME2_ABI_V1;
  hdr.svl_bytes    = static_cast<uint32_t>(svl);
  hdr.weight_dtype = static_cast<uint32_t>(args->src0_dtype);
  hdr.n_dim        = args->n_dim;
  hdr.k_dim        = args->k_dim;
  hdr.flags        = args->flags | FS_PRIV_SME2_FLAG_FAST_F16;
  hdr.panel_bytes  = panel_bytes;
  hdr.total_bytes  = total_bytes;
  std::memcpy(args->dst, &hdr, sizeof(hdr));

  uint8_t*     panels_out = static_cast<uint8_t*>(args->dst) + sizeof(hdr);
  const size_t cols       = svl;
  const bool   is_q4_k    = args->src0_dtype == FS_DTYPE_Q4_K;
  const bool   is_q6_k    = args->src0_dtype == FS_DTYPE_Q6_K;
  if (is_q6_k) {
    for (size_t n0 = 0; n0 < args->n_dim; n0 += cols) {
      const size_t nc  = min_size(cols, args->n_dim - n0);
      uint8_t*     out = panels_out + (n0 / cols) * panel_bytes;
      fs_sme2_pack_q6_k_f16(b_base + n0 * b_stride, b_stride, min_b_row, nc, out);
    }
    return FS_OK;
  }
  while (g_sme2_lane_busy.exchange(true, std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  struct PackLaneRelease {
    ~PackLaneRelease() { g_sme2_lane_busy.store(false, std::memory_order_release); }
  } release_lane;
  for (size_t n0 = 0; n0 < args->n_dim; n0 += cols) {
    const size_t nc  = min_size(cols, args->n_dim - n0);
    uint8_t*     out = panels_out + (n0 / cols) * panel_bytes;
    if (is_q4_k) {
      fs_sme2_pack_q4_k_f16(b_base + n0 * b_stride, b_stride, min_b_row, nc, out);
    } else {
      fs_sme2_pack_q4_0_f16(b_base + n0 * b_stride, b_stride, min_b_row, nc, out);
    }
  }
  return FS_OK;
}

extern "C" fs_status_t fs_priv_sme2_mul_mat_packed_v1(
    const fs_priv_sme2_mul_mat_packed_v1_args_t* args) {
  if (!args || args->struct_size != sizeof(*args) || args->abi_version != FS_PRIV_SME2_ABI_V1 ||
      args->reserved != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t known_flags =
      FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION | FS_PRIV_SME2_FLAG_FAST_F16;
  if ((args->flags & ~known_flags) != 0u || !args->packed_src0 || !args->src1 || !args->dst ||
      args->packed_src0_bytes < sizeof(fs_sme2_packed_hdr_t) || args->m_dim == 0u ||
      args->n_dim == 0u || args->k_dim == 0u) {
    return FS_ERR_INVALID_ARG;
  }
  if ((args->src1_dtype != FS_DTYPE_F32 && args->src1_dtype != FS_DTYPE_F16) ||
      (args->dst_dtype != FS_DTYPE_F32 && args->dst_dtype != FS_DTYPE_F16)) {
    return FS_ERR_INVALID_ARG;
  }

  fs_sme2_packed_hdr_t hdr{};
  std::memcpy(&hdr, args->packed_src0, sizeof(hdr));
  if (hdr.magic != kPackedMagic || hdr.abi_version != FS_PRIV_SME2_ABI_V1 ||
      hdr.n_dim != args->n_dim || hdr.k_dim != args->k_dim ||
      args->packed_src0_bytes < hdr.total_bytes) {
    return FS_ERR_INVALID_ARG;
  }
  size_t expect_panel = 0u, expect_total = 0u;
  if (!compute_packed_layout(static_cast<fs_dtype_t>(hdr.weight_dtype), hdr.n_dim, hdr.k_dim,
                             hdr.svl_bytes, &expect_panel, &expect_total) ||
      hdr.panel_bytes != expect_panel || hdr.total_bytes != expect_total) {
    return FS_ERR_INVALID_ARG;
  }

  const size_t min_a_row =
      static_cast<size_t>(args->k_dim) * (args->src1_dtype == FS_DTYPE_F16 ? 2u : 4u);
  const size_t min_c_row =
      static_cast<size_t>(args->n_dim) * (args->dst_dtype == FS_DTYPE_F16 ? 2u : 4u);
  const size_t a_stride  = args->src1_row_bytes == 0u ? min_a_row : args->src1_row_bytes;
  const size_t c_stride  = args->dst_row_bytes == 0u ? min_c_row : args->dst_row_bytes;
  if (a_stride < min_a_row || c_stride < min_c_row) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t a_align = args->src1_dtype == FS_DTYPE_F16 ? 2u : 4u;
  const size_t c_align = args->dst_dtype == FS_DTYPE_F16 ? 2u : 4u;
  if ((reinterpret_cast<uintptr_t>(args->src1) % a_align) != 0u ||
      (reinterpret_cast<uintptr_t>(args->dst) % c_align) != 0u ||
      (a_stride % a_align) != 0u || (c_stride % c_align) != 0u) {
    return FS_ERR_INVALID_ARG;
  }

  const uint8_t* panels_base =
      static_cast<const uint8_t*>(args->packed_src0) + sizeof(fs_sme2_packed_hdr_t);
  const bool busy_on_contention =
      (args->flags & FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION) != 0u;
  bool done = false;
  if (fs_sme2_probe().usable && fs_sme2_probe().f16f32) {
    Sme2LaneGuard lane;
    if (lane.owned) {
      done = gemm_packed_sme2(hdr, panels_base, args->src1, args->src1_dtype, a_stride,
                              args->dst, args->dst_dtype, c_stride, args->m_dim);
    } else if (busy_on_contention) {
      return FS_ERR_BUSY;
    }
  }
  if (!done) {
    if (!gemm_packed_ref_view(hdr, panels_base, args->src1, args->src1_dtype, a_stride,
                              args->dst, args->dst_dtype, c_stride, args->m_dim)) {
      return FS_ERR_NO_MEMORY;
    }
  }
  return FS_OK;
}

extern "C" fs_status_t fs_priv_sme2_gemv_packed_slice_v1(
    const fs_priv_sme2_gemv_packed_slice_v1_args_t* args) {
  if (!args || args->struct_size != sizeof(*args) || args->abi_version != FS_PRIV_SME2_ABI_V1 ||
      args->reserved != 0u) {
    return FS_ERR_INVALID_ARG;
  }
  const uint32_t known_flags = FS_PRIV_SME2_FLAG_FAST_F16;
  if ((args->flags & ~known_flags) != 0u || !args->packed_src0 || !args->src1 || !args->dst ||
      args->packed_src0_bytes < sizeof(fs_sme2_packed_hdr_t) || args->n_dim == 0u ||
      args->k_dim == 0u || args->slice_count == 0u || args->slice_idx >= args->slice_count) {
    return FS_ERR_INVALID_ARG;
  }
  if ((args->src1_dtype != FS_DTYPE_F32 && args->src1_dtype != FS_DTYPE_F16) ||
      (args->dst_dtype != FS_DTYPE_F32 && args->dst_dtype != FS_DTYPE_F16)) {
    return FS_ERR_INVALID_ARG;
  }
  const size_t a_align = args->src1_dtype == FS_DTYPE_F16 ? 2u : 4u;
  const size_t c_align = args->dst_dtype == FS_DTYPE_F16 ? 2u : 4u;
  if ((reinterpret_cast<uintptr_t>(args->src1) % a_align) != 0u ||
      (reinterpret_cast<uintptr_t>(args->dst) % c_align) != 0u) {
    return FS_ERR_INVALID_ARG;
  }

  fs_sme2_packed_hdr_t hdr{};
  std::memcpy(&hdr, args->packed_src0, sizeof(hdr));
  if (hdr.magic != kPackedMagic || hdr.abi_version != FS_PRIV_SME2_ABI_V1 ||
      hdr.n_dim != args->n_dim || hdr.k_dim != args->k_dim ||
      args->packed_src0_bytes < hdr.total_bytes) {
    return FS_ERR_INVALID_ARG;
  }
  size_t expect_panel = 0u, expect_total = 0u;
  if (!compute_packed_layout(static_cast<fs_dtype_t>(hdr.weight_dtype), hdr.n_dim, hdr.k_dim,
                             hdr.svl_bytes, &expect_panel, &expect_total) ||
      hdr.panel_bytes != expect_panel || hdr.total_bytes != expect_total) {
    return FS_ERR_INVALID_ARG;
  }

  const size_t   total_panels = div_ceil(hdr.n_dim, hdr.svl_bytes);
  const size_t   p_begin      = (total_panels * args->slice_idx) / args->slice_count;
  const size_t   p_end        = (total_panels * (args->slice_idx + 1u)) / args->slice_count;
  const uint8_t* panels_base =
      static_cast<const uint8_t*>(args->packed_src0) + sizeof(fs_sme2_packed_hdr_t);
  if (!gemv_packed_slice_cpu(hdr, panels_base, args->src1, args->src1_dtype, args->dst,
                             args->dst_dtype, p_begin, p_end)) {
    return FS_ERR_NO_MEMORY;
  }
  return FS_OK;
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
