/*
 * SME2 CPU backend tests: probe, registration, kernel parity and zero-copy handoff.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * On CPUs with SME2 the parity sweep executes the real ZA kernels and asserts
 * which kernel ran; elsewhere the same sweep pins the reference fallback.
 * Tensors end flush against a PROT_NONE page because sanitizers do not see
 * loads and stores issued by assembly.
 */
#include "fs_internal.h"
#include "fs_sme2_kernels.h"
#include "ggml_freesilicon.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int      g_fails  = 0;
uint64_t g_checks = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    ++g_checks;                                                            \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_fails;                                                           \
    }                                                                      \
  } while (0)

/* Mapping whose last usable byte is followed by an inaccessible page. */
struct guarded {
  uint8_t*    base   = nullptr;
  size_t      mapped = 0u;
  fs_dmabuf_t buf;

  explicit guarded(size_t bytes) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t body = fs_align_up(bytes == 0u ? 1u : bytes, page);
    mapped            = body + page;
    void* map = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map == MAP_FAILED || mprotect(static_cast<uint8_t*>(map) + body, page, PROT_NONE) != 0) {
      std::fprintf(stderr, "guard mapping failed\n");
      std::abort();
    }
    base = static_cast<uint8_t*>(map);
    std::memset(&buf, 0, sizeof(buf));
    buf.size     = bytes;
    buf.host_ptr = base + (body - bytes);
  }
  ~guarded() { munmap(base, mapped); }
  guarded(const guarded&)            = delete;
  guarded& operator=(const guarded&) = delete;

  template <typename T>
  T* as() {
    return static_cast<T*>(buf.host_ptr);
  }
};

struct rng {
  uint32_t state;
  uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  float unit() { return static_cast<float>(next() >> 8) / 8388608.0f - 1.0f; } /* [-1, 1) */
  int   i8() { return static_cast<int>(next() & 0xffu) - 128; }
};

enum act_kind {
  ACT_UNIT,  /* [-1, 1) on a 2^-23 grid */
  ACT_INT8,  /* integers in [-128, 127] */
  ACT_GRID8, /* 8-bit integers on a power-of-two grid that differs per row */
  ACT_FIXED, /* Q3.12 fixed point */
  ACT_SPLIT, /* {-1, 0, 1} in the first kSplitRow rows, then ACT_UNIT */
  ACT_WIDE   /* full FP32 mantissas over many binades; not representable on any one grid */
};

/* Worst |error| allowed against FP64 over the Q8_0 sweep. */
constexpr double kQ8Limit = 2.1e-5;

constexpr size_t kSplitRow = 256u; /* a row-chunk boundary at every SVL up to 512 bits */

size_t weight_bytes(fs_dtype_t dtype, size_t n, size_t k) {
  switch (dtype) {
    case FS_DTYPE_F16:  return n * k * 2u;
    case FS_DTYPE_I8:   return n * k;
    case FS_DTYPE_Q8_0: return n * (k / FS_QK8_0) * sizeof(fs_block_q8_0_t);
    case FS_DTYPE_Q4_0: return n * (k / FS_QK8_0) * sizeof(fs_block_q4_0_t);
    case FS_DTYPE_Q4_K: return n * (k / FS_QK_K) * sizeof(fs_block_q4_k_t);
    case FS_DTYPE_Q6_K: return n * (k / FS_QK_K) * sizeof(fs_block_q6_k_t);
    default:            return n * k * 4u;
  }
}

void fill_weights(void* dst, fs_dtype_t dtype, size_t n, size_t k, rng* r) {
  if (dtype == FS_DTYPE_F32) {
    for (size_t i = 0; i < n * k; ++i) static_cast<float*>(dst)[i] = r->unit();
  } else if (dtype == FS_DTYPE_F16) {
    for (size_t i = 0; i < n * k; ++i) static_cast<uint16_t*>(dst)[i] = fs_f32_to_f16(r->unit());
  } else if (dtype == FS_DTYPE_I8) {
    for (size_t i = 0; i < n * k; ++i) static_cast<int8_t*>(dst)[i] = static_cast<int8_t>(r->i8());
  } else if (dtype == FS_DTYPE_Q8_0) {
    fs_block_q8_0_t* blk = static_cast<fs_block_q8_0_t*>(dst);
    for (size_t i = 0; i < n * (k / FS_QK8_0); ++i) {
      blk[i].d = fs_f32_to_f16((0.25f + 0.75f * std::fabs(r->unit())) / 127.0f);
      for (int8_t& q : blk[i].qs) q = static_cast<int8_t>(r->i8());
    }
  } else if (dtype == FS_DTYPE_Q4_0) {
    fs_block_q4_0_t* blk = static_cast<fs_block_q4_0_t*>(dst);
    for (size_t i = 0; i < n * (k / FS_QK8_0); ++i) {
      blk[i].d = fs_f32_to_f16((0.25f + 0.75f * std::fabs(r->unit())) / 8.0f);
      for (uint8_t& q : blk[i].qs) q = static_cast<uint8_t>(r->next());
    }
  } else if (dtype == FS_DTYPE_Q4_K) {
    fs_block_q4_k_t* blk = static_cast<fs_block_q4_k_t*>(dst);
    for (size_t i = 0; i < n * (k / FS_QK_K); ++i) {
      blk[i].d    = fs_f32_to_f16((0.25f + 0.75f * std::fabs(r->unit())) / 960.0f);
      blk[i].dmin = fs_f32_to_f16((0.25f + 0.75f * std::fabs(r->unit())) / 960.0f);
      for (uint8_t& s : blk[i].scales) s = static_cast<uint8_t>(r->next());
      for (uint8_t& q : blk[i].qs) q = static_cast<uint8_t>(r->next());
    }
  } else {
    fs_block_q6_k_t* blk = static_cast<fs_block_q6_k_t*>(dst);
    for (size_t i = 0; i < n * (k / FS_QK_K); ++i) {
      blk[i].d = fs_f32_to_f16((0.25f + 0.75f * std::fabs(r->unit())) / 4096.0f);
      for (uint8_t& v : blk[i].ql) v = static_cast<uint8_t>(r->next());
      for (uint8_t& v : blk[i].qh) v = static_cast<uint8_t>(r->next());
      for (int8_t& s : blk[i].scales) s = static_cast<int8_t>(r->i8());
    }
  }
}

float act_value(act_kind kind, rng* r) {
  switch (kind) {
    case ACT_INT8:  return static_cast<float>(r->i8());
    case ACT_GRID8: return static_cast<float>(r->i8() | 1) / 64.0f; /* never -128 */
    case ACT_FIXED: return static_cast<float>(static_cast<int>(r->next() % 65536u) - 32768) / 4096.0f;
    case ACT_WIDE: {
      const float u = r->unit();
      return u * u * u;
    }
    default: return r->unit();
  }
}

void set_act(void* dst, fs_dtype_t dtype, size_t i, float v) {
  if (dtype == FS_DTYPE_F16) {
    static_cast<uint16_t*>(dst)[i] = fs_f32_to_f16(v);
  } else {
    static_cast<float*>(dst)[i] = v;
  }
}

float get_act(const void* src, fs_dtype_t dtype, size_t i) {
  return dtype == FS_DTYPE_F16 ? fs_f16_to_f32(static_cast<const uint16_t*>(src)[i])
                               : static_cast<const float*>(src)[i];
}

/* Test-local FP64 weight decode, independent of the library's reference path. */
double weight_at(const void* b, fs_dtype_t dtype, size_t n, size_t k, size_t k_dim) {
  switch (dtype) {
    case FS_DTYPE_F16: return fs_f16_to_f32(static_cast<const uint16_t*>(b)[n * k_dim + k]);
    case FS_DTYPE_I8:  return static_cast<const int8_t*>(b)[n * k_dim + k];
    case FS_DTYPE_Q8_0: {
      const fs_block_q8_0_t& blk =
          static_cast<const fs_block_q8_0_t*>(b)[n * (k_dim / FS_QK8_0) + k / FS_QK8_0];
      return static_cast<double>(fs_f16_to_f32(blk.d)) * blk.qs[k % FS_QK8_0];
    }
    case FS_DTYPE_Q4_0: {
      const fs_block_q4_0_t& blk =
          static_cast<const fs_block_q4_0_t*>(b)[n * (k_dim / FS_QK8_0) + k / FS_QK8_0];
      const size_t j      = k % FS_QK8_0;
      const int    packed = blk.qs[j % 16u];
      return static_cast<double>(fs_f16_to_f32(blk.d)) * ((j < 16u ? packed & 15 : packed >> 4) - 8);
    }
    case FS_DTYPE_Q4_K: {
      const fs_block_q4_k_t& blk =
          static_cast<const fs_block_q4_k_t*>(b)[n * (k_dim / FS_QK_K) + k / FS_QK_K];
      const size_t in_blk = k % FS_QK_K;
      const size_t g      = in_blk / 64u;
      const size_t rem    = in_blk % 64u;
      const size_t is     = 2u * g + (rem >= 32u ? 1u : 0u);
      uint8_t      sc     = 0u;
      uint8_t      mn     = 0u;
      if (is < 4u) {
        sc = static_cast<uint8_t>(blk.scales[is] & 63u);
        mn = static_cast<uint8_t>(blk.scales[is + 4u] & 63u);
      } else {
        sc = static_cast<uint8_t>((blk.scales[is + 4u] & 0x0fu) |
                                  ((blk.scales[is - 4u] >> 6u) << 4u));
        mn = static_cast<uint8_t>((blk.scales[is + 4u] >> 4u) | ((blk.scales[is] >> 6u) << 4u));
      }
      const uint8_t packed = blk.qs[g * 32u + (rem % 32u)];
      const int     q      = rem < 32u ? (packed & 0x0f) : (packed >> 4);
      const float   d_s    = fs_f16_to_f32(blk.d) * static_cast<float>(sc);
      const float   m_s    = fs_f16_to_f32(blk.dmin) * static_cast<float>(mn);
      return static_cast<double>(d_s * static_cast<float>(q) - m_s);
    }
    case FS_DTYPE_Q6_K: {
      const fs_block_q6_k_t& blk =
          static_cast<const fs_block_q6_k_t*>(b)[n * (k_dim / FS_QK_K) + k / FS_QK_K];
      const size_t  in_blk = k % FS_QK_K;
      const size_t  half   = in_blk / 128u;
      const size_t  rem    = in_blk % 128u;
      const size_t  quad   = rem / 32u;
      const size_t  l      = rem % 32u;
      const uint8_t ql_b   = blk.ql[half * 64u + (quad & 1u) * 32u + l];
      const uint8_t qh_b   = blk.qh[half * 32u + l];
      const uint8_t lo4    = (quad < 2u) ? (ql_b & 0x0fu) : (ql_b >> 4u);
      const uint8_t hi2    = (qh_b >> (2u * quad)) & 3u;
      const int     q      = static_cast<int>(lo4 | (hi2 << 4u)) - 32;
      const int8_t  sc     = blk.scales[in_blk / 16u];
      return static_cast<double>(fs_f16_to_f32(blk.d)) * static_cast<double>(sc) *
             static_cast<double>(q);
    }
    default: return static_cast<const float*>(b)[n * k_dim + k];
  }
}

fs_op_desc_t make_op(fs_op_type_t type, uint32_t m, uint32_t n, uint32_t k) {
  fs_op_desc_t op;
  std::memset(&op, 0, sizeof(op));
  op.type          = type;
  op.phase         = FS_PHASE_DECODE;
  op.m_dim         = m;
  op.n_dim         = n;
  op.k_dim         = k;
  op.act_dtype     = FS_DTYPE_F32;
  op.weight_dtype  = FS_DTYPE_F32;
  op.route_flags   = FS_ROUTE_FORCE_DEVICE;
  op.preferred_dev = FS_DEV_CPU_SME2;
  return op;
}

struct sweep_stats {
  uint64_t cases       = 0u;
  double   max_abs_err = 0.0;
};

/* Few-row ops leave ZA, except integer weights whose activations are not INT8-valued. */
bool uses_dot(uint32_t m, fs_dtype_t weight_dtype, act_kind kind) {
  switch (weight_dtype) {
#if defined(__APPLE__)
    case FS_DTYPE_F32:  return m == 1u;
#else
    case FS_DTYPE_F32:  return m <= 4u;
#endif
    case FS_DTYPE_F16:  return m == 1u;
    case FS_DTYPE_I8:
    case FS_DTYPE_Q8_0: return m == 1u && kind == ACT_INT8;
    default:            return false;
  }
}

/* Runs one GEMM and compares it to an FP64 evaluation; exact cases also match the reference. */
void check_gemm(fs_op_type_t type, uint32_t m, uint32_t n, uint32_t k, fs_dtype_t act_dtype,
                fs_dtype_t weight_dtype, fs_activation_t activation, act_kind kind,
                fs_sme2_path_t native_path, bool exact, sweep_stats* stats) {
  rng          r{0x9e3779b9u ^ (m * 73856093u) ^ (n * 19349663u) ^ (k * 83492791u)};
  const size_t elem = act_dtype == FS_DTYPE_F16 ? 2u : 4u;
  guarded      a(static_cast<size_t>(m) * k * elem);
  guarded      b(weight_bytes(weight_dtype, n, k));
  guarded      c(static_cast<size_t>(m) * n * elem);
  guarded      ref(static_cast<size_t>(m) * n * elem);
  for (size_t i = 0; i < static_cast<size_t>(m) * k; ++i) {
    const bool ternary = kind == ACT_SPLIT && i / k < kSplitRow;
    const float grid = kind == ACT_GRID8 ? std::ldexp(1.0f, -static_cast<int>(i / k % 3u)) : 1.0f;
    set_act(a.buf.host_ptr, act_dtype, i,
            ternary ? static_cast<float>(static_cast<int>(r.next() % 3u) - 1)
                    : grid * act_value(kind, &r));
  }
  fill_weights(b.buf.host_ptr, weight_dtype, n, k, &r);

  fs_op_desc_t op = make_op(type, m, n, k);
  op.act_dtype    = act_dtype;
  op.weight_dtype = weight_dtype;
  op.activation   = activation;
  op.input_a      = &a.buf;
  op.input_b      = &b.buf;
  op.output       = &c.buf;

  fs_sme2_path_t path = FS_SME2_PATH_VECTOR;
  CHECK(fs_sme2_execute(&op, &path) == FS_OK);
  const fs_sme2_path_t native = uses_dot(m, weight_dtype, kind) ? FS_SME2_PATH_DOT : native_path;
  CHECK(path == (fs_sme2_probe().usable ? native : FS_SME2_PATH_REFERENCE));

  double worst = 0.0;
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (size_t x = 0; x < k; ++x) {
        acc += static_cast<double>(get_act(a.buf.host_ptr, act_dtype, i * k + x)) *
               weight_at(b.buf.host_ptr, weight_dtype, j, x, k);
      }
      float want = fs_ref_apply_activation(static_cast<float>(acc), activation);
      if (act_dtype == FS_DTYPE_F16) {
        want = fs_f16_to_f32(fs_f32_to_f16(want));
      }
      const double err = std::fabs(static_cast<double>(want) - get_act(c.buf.host_ptr, act_dtype, i * n + j));
      worst            = err > worst || std::isnan(err) ? err : worst;
    }
  }
  /* An FP32 difference below 1e-4 can still cross one F16 rounding boundary (|c| < 64). */
  const double limit = exact ? 0.0 : (act_dtype == FS_DTYPE_F16 ? 1e-4 + 0.03125 : 1e-4);
  if (!(worst <= limit)) {
    std::fprintf(stderr, "  M=%u N=%u K=%u act=%d weight=%d fn=%d err=%g\n", m, n, k,
                 static_cast<int>(act_dtype), static_cast<int>(weight_dtype),
                 static_cast<int>(activation), worst);
  }
  CHECK(worst <= limit);
  if (exact) {
    op.output = &ref.buf;
    CHECK(fs_ref_execute_any_internal(&op) == FS_OK);
    CHECK(std::memcmp(c.buf.host_ptr, ref.buf.host_ptr, c.buf.size) == 0);
  }
  stats->cases++;
  if (act_dtype != FS_DTYPE_F16) {
    stats->max_abs_err = worst > stats->max_abs_err ? worst : stats->max_abs_err;
  }
}

void test_probe() {
  const fs_sme2_caps& caps = fs_sme2_probe();
  std::printf("sme2 probe: compiled=%d sme=%d sme2=%d f32f32=%d i8i32=%d i16i64=%d usable=%d\n",
              caps.compiled, caps.sme, caps.sme2, caps.f32f32, caps.i8i32, caps.i16i64,
              caps.usable);
  if (!caps.usable) {
    return;
  }
  const size_t svl = fs_sme2_svl_bytes();
  std::printf("streaming vector length: %zu bits\n", svl * 8u);
  CHECK(svl >= 16u && svl <= 256u && (svl & (svl - 1u)) == 0u);
  CHECK(fs_sme2_thread_ready());
}

void test_gemm_sweep() {
  const uint32_t        ms[]   = {1u, 3u, 15u, 16u, 17u, 33u, 64u};
  const uint32_t        ns[]   = {1u, 7u, 16u, 31u, 64u};
  const uint32_t        ks[]   = {1u, 5u, 32u, 64u, 128u};
  const fs_activation_t acts[] = {FS_ACT_NONE, FS_ACT_RELU, FS_ACT_RELU6, FS_ACT_SILU, FS_ACT_GELU};
  const fs_op_type_t types[] = {FS_OP_GEMM, FS_OP_PREFILL_GEMM, FS_OP_DECODE_GEMV};

  sweep_stats f32, i8_int, i8_fixed, i8_wide, q8_float, q8_int, other, long_k;
  uint32_t    turn = 0u;
  for (uint32_t m : ms) {
    for (uint32_t n : ns) {
      for (uint32_t k : ks) {
        const fs_op_type_t    type = types[turn % 3u];
        const fs_activation_t fn   = acts[turn % 5u];
        ++turn;
        for (fs_activation_t act : acts) {
          check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_F32, act, ACT_UNIT, FS_SME2_PATH_FMOPA,
                     false, &f32);
          check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_I8, act, ACT_INT8, FS_SME2_PATH_SMOPA,
                     true, &i8_int);
        }
        for (act_kind kind : {ACT_GRID8, ACT_FIXED}) {
          check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_I8, fn, kind, FS_SME2_PATH_SMOPA, true,
                     &i8_fixed);
        }
        check_gemm(type, m, n, k, FS_DTYPE_F16, FS_DTYPE_F32, fn, ACT_UNIT, FS_SME2_PATH_FMOPA,
                   false, &other);
        check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_F16, fn, ACT_UNIT, FS_SME2_PATH_FMOPA,
                   false, &other);
        check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_I8, fn, ACT_UNIT, FS_SME2_PATH_SMOPA,
                   true, &i8_fixed);
        check_gemm(type, m, n, k, FS_DTYPE_F16, FS_DTYPE_F16, fn, ACT_UNIT, FS_SME2_PATH_FMOPA,
                   false, &other);
        if (k >= 64u) { /* grids are per row, so K sets how many values can miss */
          check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_I8, fn, ACT_WIDE,
                     FS_SME2_PATH_EXACT_LANES, true, &i8_wide);
        }
        if (k % FS_QK8_0 == 0u) {
          for (fs_activation_t act : acts) {
            check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_Q8_0, act, ACT_UNIT,
                       FS_SME2_PATH_FMOPA, false, &q8_float);
          }
          check_gemm(type, m, n, k, FS_DTYPE_F16, FS_DTYPE_Q8_0, fn, ACT_UNIT, FS_SME2_PATH_FMOPA,
                     false, &other);
          for (fs_dtype_t act_dtype : {FS_DTYPE_F32, FS_DTYPE_F16}) {
            check_gemm(type, m, n, k, act_dtype, FS_DTYPE_Q4_0, fn, ACT_UNIT, FS_SME2_PATH_FMOPA,
                       false, &other);
          }
          check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_Q8_0, fn, ACT_GRID8, FS_SME2_PATH_SMOPA,
                     false, &q8_int);
          /* INT8-valued activations reach |c| ~ 1e3, so compare after RELU6 clamps to 6. */
          check_gemm(type, m, n, k, FS_DTYPE_F32, FS_DTYPE_Q8_0, FS_ACT_RELU6, ACT_INT8,
                     FS_SME2_PATH_SMOPA, false, &q8_int);
        }
      }
    }
  }
  /* Crosses the row-chunk and column-panel boundaries at every SVL up to 512 bits. */
  check_gemm(FS_OP_PREFILL_GEMM, 270u, 70u, 96u, FS_DTYPE_F32, FS_DTYPE_F32, FS_ACT_NONE, ACT_UNIT,
             FS_SME2_PATH_FMOPA, false, &f32);
  check_gemm(FS_OP_PREFILL_GEMM, 270u, 70u, 97u, FS_DTYPE_F32, FS_DTYPE_I8, FS_ACT_NONE, ACT_INT8,
             FS_SME2_PATH_SMOPA, true, &i8_int);
  check_gemm(FS_OP_PREFILL_GEMM, 270u, 70u, 96u, FS_DTYPE_F32, FS_DTYPE_Q8_0, FS_ACT_NONE,
             ACT_UNIT, FS_SME2_PATH_FMOPA, false, &q8_float);
  /* INT8-valued rows start on SMOPA; the first float chunk moves the rest to FMOPA. */
  check_gemm(FS_OP_PREFILL_GEMM, 270u, 70u, 96u, FS_DTYPE_F32, FS_DTYPE_Q8_0, FS_ACT_NONE,
             ACT_SPLIT, FS_SME2_PATH_FMOPA, false, &q8_float);
  /* K beyond one block: partial sums resume from the output, or from scratch for F16 outputs. */
  for (uint32_t m : {1u, 5u, 18u}) {
    for (fs_dtype_t weights :
         {FS_DTYPE_F32, FS_DTYPE_F16, FS_DTYPE_Q8_0, FS_DTYPE_Q4_0, FS_DTYPE_Q4_K}) {
      for (fs_dtype_t acts16 : {FS_DTYPE_F32, FS_DTYPE_F16}) {
        const uint32_t k = weights == FS_DTYPE_F32 || weights == FS_DTYPE_F16 ? 2083u
                           : weights == FS_DTYPE_Q4_K                         ? 2560u
                                                                              : 2592u;
        check_gemm(FS_OP_PREFILL_GEMM, m, 70u, k, acts16, weights, FS_ACT_RELU, ACT_UNIT,
                   FS_SME2_PATH_FMOPA, false, &long_k);
      }
    }
  }
  /* Q4_K sweep covering M=1 (gemv), M<=lanes (fused fmopa), M>lanes, and all 8 sub-blocks. */
  sweep_stats q4_k;
  for (uint32_t m : {1u, 3u, 15u, 16u, 17u, 33u}) {
    for (uint32_t n : {1u, 7u, 16u, 64u, 70u}) {
      for (uint32_t k : {256u, 512u}) {
        for (fs_dtype_t act_dtype : {FS_DTYPE_F32, FS_DTYPE_F16}) {
          check_gemm(FS_OP_PREFILL_GEMM, m, n, k, act_dtype, FS_DTYPE_Q4_K, FS_ACT_SILU, ACT_UNIT,
                     FS_SME2_PATH_FMOPA, false, &q4_k);
        }
      }
    }
  }
  CHECK(q8_float.max_abs_err <= kQ8Limit);
  CHECK(q8_int.max_abs_err <= kQ8Limit);

  const struct {
    const char*        name;
    const sweep_stats* s;
  } rows[] = {{"F32 x F32", &f32},           {"INT8 x I8", &i8_int},
              {"fixed-point x I8", &i8_fixed}, {"wide FP32 x I8", &i8_wide},
              {"F32 x Q8_0", &q8_float},     {"INT8 x Q8_0", &q8_int},
              {"F16 / Q4_0 mixes", &other},  {"Q4_K sweep", &q4_k},
              {"K > one block", &long_k}};
  for (const auto& row : rows) {
    std::printf("%-18s cases=%llu max_abs_err=%.3g\n", row.name,
                static_cast<unsigned long long>(row.s->cases), row.s->max_abs_err);
  }
}

/* ZA packers against scalar transposition, at every row count and partial word. */
void test_pack_kernels() {
  if (!fs_sme2_probe().usable) {
    return;
  }
  const size_t svl = fs_sme2_svl_bytes();
  rng          r{31337u};
  for (size_t kind = 0; kind < 4u; ++kind) { /* x1, x4, bytes, x4 for long rows */
    const size_t max_rows = kind == 0u ? svl / 4u : svl;
    const size_t word     = kind == 2u ? 1u : 4u;
    const size_t width    = kind == 0u ? svl : (kind == 2u ? svl : 4u * svl);
    for (size_t rows = 1u; rows <= max_rows; ++rows) {
      const size_t         row_bytes = 1u + r.next() % (6u * svl + 5u);
      const size_t         stride    = row_bytes + r.next() % 7u;
      const size_t         groups    = (row_bytes + word - 1u) / word;
      guarded              src((rows - 1u) * stride + row_bytes);
      std::vector<uint8_t> dst(fs_align_up(groups, 4u) * width, 0xa5u);
      for (size_t i = 0; i < src.buf.size; ++i) {
        src.as<uint8_t>()[i] = static_cast<uint8_t>(r.next());
      }
      const auto pack = kind == 0u   ? fs_sme2_pack_words_x1
                        : kind == 1u ? fs_sme2_pack_words_x4
                        : kind == 2u ? fs_sme2_pack_bytes
                                     : fs_sme2_pack_f32_x4;
      pack(src.buf.host_ptr, stride, row_bytes, rows, dst.data());
      size_t bad = 0u;
      for (size_t g = 0; g < groups; ++g) {
        for (size_t i = 0; i < width; ++i) {
          const size_t  row    = i / word;
          const size_t  col    = g * word + i % word;
          const bool    inside = row < rows && col < row_bytes;
          const uint8_t want   = inside ? src.as<uint8_t>()[row * stride + col] : 0u;
          bad += dst[g * width + i] != want ? 1u : 0u;
        }
      }
      CHECK(bad == 0u);
    }
  }
}

/* The INT8 packer accepts exactly the integers in [-128, 127], wherever the odd value sits. */
void test_pack_int8() {
  if (!fs_sme2_probe().usable) {
    return;
  }
  const size_t        svl = fs_sme2_svl_bytes();
  const size_t        k = svl + 7u, rows = 3u;
  rng                 r{4711u};
  guarded             src(rows * k * 4u);
  std::vector<int8_t> dst(fs_align_up((k + 3u) / 4u, 4u) * svl);
  for (size_t i = 0; i < rows * k; ++i) src.as<float>()[i] = static_cast<float>(r.i8());
  src.as<float>()[1] = -0.0f;
  CHECK(fs_sme2_pack_int8_x1(src.as<float>(), k * 4u, k, rows, dst.data()));
  size_t bad = 0u;
  for (size_t row = 0; row < rows; ++row) {
    for (size_t i = 0; i < k; ++i) {
      const float got = static_cast<float>(dst[(i / 4u) * svl + row * 4u + i % 4u]);
      bad += got != src.as<float>()[row * k + i] ? 1u : 0u;
    }
  }
  CHECK(bad == 0u);
  for (float v : {0.5f, 127.5f, 128.0f, -129.0f, 1e-30f, 3e9f, INFINITY, -INFINITY, NAN}) {
    for (size_t at : {size_t{0}, k - 1u, rows * k - 1u}) {
      const float keep    = src.as<float>()[at];
      src.as<float>()[at] = v;
      CHECK(!fs_sme2_pack_int8_x1(src.as<float>(), k * 4u, k, rows, dst.data()));
      src.as<float>()[at] = keep;
    }
  }
}

/* The fused kernels must scale with exactly float(d) * q, for every class of binary16 scale. */
void test_block_scales() {
  if (!fs_sme2_probe().usable) {
    return;
  }
  /* Zero, subnormal (min, max), min normal, 1/3, -1.5, max finite. */
  const uint16_t scales[] = {0x0000u, 0x0001u, 0x03ffu, 0x0400u, 0x3555u, 0xbe00u, 0x7bffu};
  rng            r{99u};
  for (fs_dtype_t dtype : {FS_DTYPE_Q8_0, FS_DTYPE_Q4_0}) {
    for (uint32_t hot = 0; hot < 64u; ++hot) { /* one-hot rows read single elements back */
      const uint32_t m = 6u, n = 70u, k = 64u;
      guarded        a(m * k * 4u), b(weight_bytes(dtype, n, k)), c(m * n * 4u);
      std::memset(a.buf.host_ptr, 0, a.buf.size);
      for (uint32_t i = 0; i < m; ++i) a.as<float>()[i * k + (hot + 11u * i) % k] = 1.5f;
      fill_weights(b.buf.host_ptr, dtype, n, k, &r);
      const size_t rec = dtype == FS_DTYPE_Q8_0 ? sizeof(fs_block_q8_0_t) : sizeof(fs_block_q4_0_t);
      for (size_t i = 0; i < n * 2u; ++i) {
        std::memcpy(b.as<uint8_t>() + i * rec, &scales[r.next() % 7u], 2u);
      }
      for (uint32_t rows : {m, 1u}) {
        fs_op_desc_t op = make_op(FS_OP_GEMM, rows, n, k);
        op.weight_dtype = dtype;
        op.input_a      = &a.buf;
        op.input_b      = &b.buf;
        op.output       = &c.buf;
        CHECK(fs_sme2_execute(&op, nullptr) == FS_OK);
        size_t bad = 0u;
        for (uint32_t i = 0; i < rows; ++i) {
          for (uint32_t j = 0; j < n; ++j) {
            const double w = weight_at(b.buf.host_ptr, dtype, j, (hot + 11u * i) % k, k);
            bad += c.as<float>()[i * n + j] != static_cast<float>(1.5 * w) ? 1u : 0u;
          }
        }
        CHECK(bad == 0u);
      }
    }
  }
}

/* The streaming Q8_0 packer must equal scale * q bit for bit at every row count and scale class. */
void test_q8_0_pack_kernel() {
  if (!fs_sme2_probe().usable) {
    return;
  }
  /* Zero, subnormal (min, max), min normal, 1/3, -1.5, max finite. */
  const uint16_t scales[] = {0x0000u, 0x0001u, 0x03ffu, 0x0400u, 0x3555u, 0xbe00u, 0x7bffu};
  const size_t   lanes    = fs_sme2_svl_bytes() / 4u;
  rng            r{31337u};
  for (size_t blocks = 1u; blocks <= 3u; ++blocks) {
    for (size_t rows = 1u; rows <= lanes; ++rows) {
      const size_t     k_dim = blocks * FS_QK8_0;
      guarded          src(rows * blocks * sizeof(fs_block_q8_0_t)), dst(k_dim * lanes * 4u);
      fs_block_q8_0_t* blk = src.as<fs_block_q8_0_t>();
      for (size_t i = 0; i < rows * blocks; ++i) {
        blk[i].d = scales[r.next() % 7u];
        for (int8_t& q : blk[i].qs) q = static_cast<int8_t>(r.i8());
      }
      std::memset(dst.buf.host_ptr, 0xa5, dst.buf.size);
      fs_sme2_transpose_q8_0(blk, blocks * sizeof(*blk), blocks, rows, dst.as<float>(), lanes * 4u);
      size_t bad = 0u;
      for (size_t k = 0; k < k_dim; ++k) {
        for (size_t n = 0; n < lanes; ++n) {
          float want = 0.0f;
          if (n < rows) {
            const fs_block_q8_0_t& b = blk[n * blocks + k / FS_QK8_0];
            want                     = fs_f16_to_f32(b.d) * static_cast<float>(b.qs[k % FS_QK8_0]);
          }
          bad += std::memcmp(&want, dst.as<float>() + k * lanes + n, sizeof(want)) != 0 ? 1u : 0u;
        }
      }
      CHECK(bad == 0u);
    }
  }
}

/* The Q4_0 expander must hold float(d) * nibble bit for bit, whichever path the core uses. */
void test_q4_0_expand_kernel() {
  if (!fs_sme2_probe().usable) {
    return;
  }
  const uint16_t scales[] = {0x0000u, 0x0001u, 0x03ffu, 0x0400u, 0x3555u, 0xbe00u, 0x7bffu};
  const size_t   svl      = fs_sme2_svl_bytes();
  const size_t   rec      = sizeof(fs_block_q4_0_t);
  rng            r{5150u};
  for (size_t blocks = 1u; blocks <= 3u; ++blocks) {
    for (size_t rows : {size_t{1}, svl / 4u + 1u, svl}) {
      const size_t k = blocks * 32u;
      guarded      src(rows * blocks * rec), dst(k * 4u * svl);
      fill_weights(src.buf.host_ptr, FS_DTYPE_Q4_0, rows, k, &r);
      for (size_t i = 0; i < rows * blocks; ++i) {
        src.as<fs_block_q4_0_t>()[i].d = scales[r.next() % 7u];
      }
      std::vector<uint8_t> packed(fs_align_up(blocks * rec, 4u) * svl);
      fs_sme2_pack_q4_0(src.buf.host_ptr, blocks * rec, blocks * rec, rows, packed.data());
      fs_sme2_expand_q4_0(blocks, packed.data(), dst.as<float>());
      size_t bad = 0u;
      for (size_t x = 0; x < k; ++x) {
        for (size_t row = 0; row < svl; ++row) {
          const float want =
              row < rows ? static_cast<float>(weight_at(src.buf.host_ptr, FS_DTYPE_Q4_0, row, x, k))
                         : 0.0f;
          bad += dst.as<float>()[x * svl + row] != want ? 1u : 0u;
        }
      }
      CHECK(bad == 0u);
    }
  }
}

/* Direct test of Q4_K packing, expansion, fused fmopa (with resume), and gemv kernels. */
void test_q4_k_kernels() {
  if (!fs_sme2_probe().usable) {
    return;
  }
  const uint16_t scales[] = {0x0000u, 0x0001u, 0x03ffu, 0x0400u, 0x3555u, 0xbe00u, 0x7bffu};
  const size_t   svl      = fs_sme2_svl_bytes();
  const size_t   lanes    = svl / 4u;
  const size_t   rec      = sizeof(fs_block_q4_k_t);
  rng            r{8086u};
  for (size_t blocks = 1u; blocks <= 3u; ++blocks) {
    for (size_t rows : {size_t{1}, lanes + 1u, svl}) {
      const size_t k = blocks * FS_QK_K;
      guarded      src(rows * blocks * rec), dst(k * 4u * svl);
      fill_weights(src.buf.host_ptr, FS_DTYPE_Q4_K, rows, k, &r);
      for (size_t i = 0; i < rows * blocks; ++i) {
        src.as<fs_block_q4_k_t>()[i].d    = scales[r.next() % 7u];
        src.as<fs_block_q4_k_t>()[i].dmin = scales[r.next() % 7u];
      }
      std::vector<uint8_t> packed((blocks * 148u + 12u) * svl, 0xa5u);
      fs_sme2_pack_q4_k(src.buf.host_ptr, blocks * rec, blocks * rec, rows, packed.data());
      fs_sme2_expand_q4_k(blocks, packed.data(), dst.as<float>());
      size_t bad = 0u;
      for (size_t x = 0; x < k; ++x) {
        for (size_t row = 0; row < svl; ++row) {
          float want = 0.0f;
          if (row < rows) {
            const fs_block_q4_k_t& blk    = src.as<fs_block_q4_k_t>()[row * blocks + x / FS_QK_K];
            const size_t           in_blk = x % FS_QK_K;
            const size_t           g      = in_blk / 64u;
            const size_t           rem    = in_blk % 64u;
            const size_t           is     = 2u * g + (rem >= 32u ? 1u : 0u);
            uint8_t                sc = 0u, mn = 0u;
            if (is < 4u) {
              sc = static_cast<uint8_t>(blk.scales[is] & 63u);
              mn = static_cast<uint8_t>(blk.scales[is + 4u] & 63u);
            } else {
              sc = static_cast<uint8_t>((blk.scales[is + 4u] & 0x0fu) |
                                        ((blk.scales[is - 4u] >> 6u) << 4u));
              mn = static_cast<uint8_t>((blk.scales[is + 4u] >> 4u) |
                                        ((blk.scales[is] >> 6u) << 4u));
            }
            const uint8_t p  = blk.qs[g * 32u + (rem % 32u)];
            const int     q  = rem < 32u ? (p & 0x0f) : (p >> 4);
            const float   ds = fs_f16_to_f32(blk.d) * static_cast<float>(sc);
            const float   ms = -fs_f16_to_f32(blk.dmin) * static_cast<float>(mn);
            want             = std::fma(static_cast<float>(q), ds, ms);
          }
          const float got = dst.as<float>()[x * svl + row];
          bad += (got != want && !(std::isnan(got) && std::isnan(want))) ? 1u : 0u;
        }
      }
      CHECK(bad == 0u);
    }
  }

  /* Directly exercise fused fs_sme2_gemm_q4_k() across multiple row panels + K resume (even on
   * Apple hosts where gemm_fmopa expands multi-panel ops). */
  const size_t m = lanes + 5u, n = svl - 3u, k = 512u;
  guarded      a(m * k * 4u), b(weight_bytes(FS_DTYPE_Q4_K, n, k)), c(m * n * 4u);
  for (size_t i = 0; i < m * k; ++i) a.as<float>()[i] = r.unit();
  fill_weights(b.buf.host_ptr, FS_DTYPE_Q4_K, n, k, &r);
  std::vector<uint8_t> a_pack((((m + lanes - 1u) / lanes) * 256u + 3u) * svl);
  std::vector<uint8_t> b_pack((148u + 12u) * svl);
  for (size_t blk = 0; blk < 2u; ++blk) {
    for (size_t rr = 0; rr < m; rr += lanes) {
      fs_sme2_pack_words_x1(a.as<float>() + rr * k + blk * FS_QK_K, k * 4u, FS_QK_K * 4u,
                            std::min(lanes, m - rr), a_pack.data() + (rr / lanes) * 256u * svl);
    }
    fs_sme2_pack_q4_k(b.as<uint8_t>() + blk * rec, 2u * rec, rec, n, b_pack.data());
    fs_sme2_gemm_q4_k(1u, a_pack.data(), b_pack.data(), c.as<float>(), n * 4u, m, n, blk != 0u);
  }
  double worst = 0.0;
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (size_t x = 0; x < k; ++x) {
        acc += static_cast<double>(a.as<float>()[i * k + x]) *
               weight_at(b.buf.host_ptr, FS_DTYPE_Q4_K, j, x, k);
      }
      const double err = std::fabs(acc - c.as<float>()[i * n + j]);
      worst            = err > worst ? err : worst;
    }
  }
  CHECK(worst <= 1e-4);
}

/* Private version-checked SME2 dispatch bridge: dtypes, strided rows, Q4_K gating, and fallback. */
void test_ggml_mul_mat_bridge() {
  const auto call_priv = [](const void* src0, fs_dtype_t src0_dtype, size_t src0_row_bytes,
                            const void* src1, fs_dtype_t src1_dtype, size_t src1_row_bytes,
                            void* dst, fs_dtype_t dst_dtype, size_t dst_row_bytes,
                            uint32_t m_dim, uint32_t n_dim, uint32_t k_dim,
                            uint32_t flags = FS_PRIV_SME2_FLAG_NONE) -> fs_status_t {
    fs_priv_sme2_mul_mat_v1_args_t a{};
    a.struct_size    = static_cast<uint32_t>(sizeof(a));
    a.abi_version    = FS_PRIV_SME2_ABI_V1;
    a.flags          = flags;
    a.reserved       = 0u;
    a.src0           = src0;
    a.src0_dtype     = src0_dtype;
    a.src0_row_bytes = src0_row_bytes;
    a.src1           = src1;
    a.src1_dtype     = src1_dtype;
    a.src1_row_bytes = src1_row_bytes;
    a.dst            = dst;
    a.dst_dtype      = dst_dtype;
    a.dst_row_bytes  = dst_row_bytes;
    a.m_dim          = m_dim;
    a.n_dim          = n_dim;
    a.k_dim          = k_dim;
    return fs_priv_sme2_mul_mat_v1(&a);
  };

  /* Selective dispatch policy (D6): Q4_0 wins by default; dense Q4_K prefill (m_dim > 1) and Q6_K
   * require explicit opt-in flags (FAST_F16 or ENABLE_Q4_K_FP32 for Q4_K). */
  const fs_sme2_caps& caps   = fs_sme2_probe();
  const int           usable = caps.usable ? 1 : 0;
  const int           f16ok  = (caps.usable && caps.f16f32) ? 1 : 0;
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_0, 256u, 256u, 256u,
                                 FS_PRIV_SME2_FLAG_NONE) == usable);
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 1u, 256u, 256u,
                                 FS_PRIV_SME2_FLAG_NONE) == usable);
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 256u, 256u, 256u,
                                 FS_PRIV_SME2_FLAG_NONE) == 0);
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 256u, 256u, 256u,
                                 FS_PRIV_SME2_FLAG_ENABLE_Q4_K_FP32) == usable);
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 256u, 256u, 256u,
                                 FS_PRIV_SME2_FLAG_FAST_F16) == f16ok);
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1 + 1u, FS_DTYPE_Q4_0, 16u, 16u, 32u,
                                 FS_PRIV_SME2_FLAG_NONE) == 0);
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_0, 16u, 16u, 32u,
                                 0x80000000u) == 0);

  rng r{20261228u};
  for (fs_dtype_t wtype : {FS_DTYPE_Q4_K, FS_DTYPE_Q4_0, FS_DTYPE_Q8_0, FS_DTYPE_F16, FS_DTYPE_F32}) {
    const uint32_t k = wtype == FS_DTYPE_Q4_K ? 512u : 128u;
    const uint32_t n = 197u; /* non-multiple of SVL so tail columns are exercised */
    for (uint32_t m : {1u, 19u}) {
      const size_t w_row_tight = weight_bytes(wtype, 1u, k);
      const size_t w_stride    = w_row_tight + 16u; /* deliberate padded row stride */
      const size_t a_stride    = (k + 4u) * sizeof(float);
      const size_t c_stride    = (n + 5u) * sizeof(float);

      std::vector<uint8_t> w_pad(n * w_stride, 0x5au);
      std::vector<uint8_t> w_tight(n * w_row_tight);
      fill_weights(w_tight.data(), wtype, n, k, &r);
      for (uint32_t j = 0; j < n; ++j) {
        std::memcpy(w_pad.data() + j * w_stride, w_tight.data() + j * w_row_tight, w_row_tight);
      }

      std::vector<uint8_t> a_pad(m * a_stride, 0x3cu);
      for (uint32_t i = 0; i < m; ++i) {
        float* row = reinterpret_cast<float*>(a_pad.data() + i * a_stride);
        for (uint32_t x = 0; x < k; ++x) row[x] = r.unit();
      }

      std::vector<uint8_t> c_pad(m * c_stride, 0x7eu);
      CHECK(call_priv(w_pad.data(), wtype, w_stride, a_pad.data(), FS_DTYPE_F32,
                      a_stride, c_pad.data(), FS_DTYPE_F32, c_stride, m, n, k) == FS_OK);
      double worst = 0.0;
      for (uint32_t i = 0; i < m; ++i) {
        const float* a_row = reinterpret_cast<const float*>(a_pad.data() + i * a_stride);
        const float* c_row = reinterpret_cast<const float*>(c_pad.data() + i * c_stride);
        for (uint32_t j = 0; j < n; ++j) {
          double acc = 0.0;
          for (uint32_t x = 0; x < k; ++x) {
            acc += static_cast<double>(a_row[x]) * weight_at(w_tight.data(), wtype, j, x, k);
          }
          const double err = std::fabs(acc - c_row[j]);
          worst            = err > worst || std::isnan(err) ? err : worst;
        }
      }
      CHECK(worst <= 1e-4);
    }
  }

  /* Fail-closed argument & version validation */
  float dummy[16] = {};
  CHECK(fs_priv_sme2_mul_mat_v1(nullptr) == FS_ERR_INVALID_ARG);
  {
    fs_priv_sme2_mul_mat_v1_args_t bad{};
    bad.struct_size = static_cast<uint32_t>(sizeof(bad) - 4u);
    bad.abi_version = FS_PRIV_SME2_ABI_V1;
    CHECK(fs_priv_sme2_mul_mat_v1(&bad) == FS_ERR_INVALID_ARG);
    bad.struct_size = static_cast<uint32_t>(sizeof(bad));
    bad.abi_version = FS_PRIV_SME2_ABI_V1 + 1u;
    CHECK(fs_priv_sme2_mul_mat_v1(&bad) == FS_ERR_INVALID_ARG);
    bad.abi_version = FS_PRIV_SME2_ABI_V1;
    bad.reserved    = 1u;
    CHECK(fs_priv_sme2_mul_mat_v1(&bad) == FS_ERR_INVALID_ARG);
    bad.reserved    = 0u;
    bad.flags       = 0x80000000u;
    CHECK(fs_priv_sme2_mul_mat_v1(&bad) == FS_ERR_INVALID_ARG);
  }
  CHECK(call_priv(nullptr, FS_DTYPE_Q4_K, 0u, dummy, FS_DTYPE_F32, 0u, dummy,
                  FS_DTYPE_F32, 0u, 1u, 1u, 256u) == FS_ERR_INVALID_ARG);
  CHECK(call_priv(dummy, FS_DTYPE_Q4_K, 0u, dummy, FS_DTYPE_F32, 0u, dummy,
                  FS_DTYPE_F32, 0u, 1u, 1u, 128u) == FS_ERR_INVALID_ARG);
  CHECK(call_priv(dummy, FS_DTYPE_I32, 0u, dummy, FS_DTYPE_F32, 0u, dummy,
                  FS_DTYPE_F32, 0u, 1u, 1u, 32u) == FS_ERR_INVALID_ARG);
  CHECK(call_priv(dummy, FS_DTYPE_F32, 4u, dummy, FS_DTYPE_F32, 0u, dummy,
                  FS_DTYPE_F32, 0u, 1u, 1u, 4u) == FS_ERR_INVALID_ARG);
  /* Misaligned weight row strides (F32/F16) must be rejected before typed row loads. */
  CHECK(call_priv(dummy, FS_DTYPE_F32, 5u, dummy, FS_DTYPE_F32, 0u, dummy,
                  FS_DTYPE_F32, 0u, 1u, 2u, 1u) == FS_ERR_INVALID_ARG);
  CHECK(call_priv(dummy, FS_DTYPE_F16, 3u, dummy, FS_DTYPE_F32, 0u, dummy,
                  FS_DTYPE_F32, 0u, 1u, 2u, 1u) == FS_ERR_INVALID_ARG);

  /* Q4_K M=1 zero-weight cancellation: every decoded weight is exactly 0 (q*d - dmin = 0),
   * so large canceling activations must still produce exact 0.0f. */
  {
    fs_block_q4_k_t blk{};
    blk.d         = fs_f32_to_f16(1.0f);
    blk.dmin      = fs_f32_to_f16(1.0f);
    blk.scales[0] = 1u;
    blk.scales[4] = 1u;
    for (size_t i = 0; i < 32u; ++i) {
      blk.qs[i] = 0x01u;
    }
    std::vector<float> act(FS_QK_K, 0.0f);
    act[0] = 33554432.0f;
    act[1] = 1.0f;
    act[2] = -33554432.0f;
    act[3] = 1.0f;
    float out = 123.0f;
    CHECK(call_priv(&blk, FS_DTYPE_Q4_K, 0u, act.data(), FS_DTYPE_F32, 0u, &out,
                    FS_DTYPE_F32, 0u, 1u, 1u, FS_QK_K) == FS_OK);
    CHECK(out == 0.0f);
  }

  /* Mixed F16 input -> F32 output and F32 input -> F16 output on Q4_K. */
  {
    const uint32_t m = 5u, n = 20u, k = 256u;
    std::vector<uint8_t>  w(weight_bytes(FS_DTYPE_Q4_K, n, k));
    std::vector<uint16_t> a16(m * k);
    std::vector<float>    a32(m * k);
    std::vector<float>    c32(m * n);
    std::vector<uint16_t> c16(m * n);
    fill_weights(w.data(), FS_DTYPE_Q4_K, n, k, &r);
    for (size_t i = 0; i < m * k; ++i) {
      const float v = r.unit();
      a16[i]        = fs_f32_to_f16(v);
      a32[i]        = fs_f16_to_f32(a16[i]);
    }
    CHECK(call_priv(w.data(), FS_DTYPE_Q4_K, 0u, a16.data(), FS_DTYPE_F16, 0u,
                    c32.data(), FS_DTYPE_F32, 0u, m, n, k) == FS_OK);
    CHECK(call_priv(w.data(), FS_DTYPE_Q4_K, 0u, a32.data(), FS_DTYPE_F32, 0u,
                    c16.data(), FS_DTYPE_F16, 0u, m, n, k) == FS_OK);
    for (size_t i = 0; i < m * n; ++i) {
      CHECK(std::fabs(c32[i] - fs_f16_to_f32(c16[i])) <= 0.03125f + 1e-4f);
    }
  }

  /* ggml_fs_graph_compute prefill/decode dispatch to FS_DEV_CPU_SME2 (and NEON fallback when
   * SME2 is disabled), with zero GPU/TPU required. */
  for (int sme2_on : {1, 0}) {
    fs_config_t cfg = fs_config_default();
    cfg.profile     = FS_PROFILE_PIXEL11_MALIBU;
    cfg.mock_mode   = 1;
    cfg.enable_gpu  = 0;
    cfg.enable_tpu  = 0;
    cfg.enable_sme2 = sme2_on;
    ggml_fs_backend_t* be = ggml_fs_backend_init(&cfg);
    CHECK(be != nullptr);
    fs_context_t* ctx = ggml_fs_backend_context(be);
    if (sme2_on) {
      const fs_backend_ops_t ops = fs_backend_sme2_ops(true);
      CHECK(fs_context_register_backend(ctx, &ops) == FS_OK);
    }
    for (fs_dtype_t wtype : {FS_DTYPE_Q4_K, FS_DTYPE_Q4_0}) {
      const uint32_t k         = wtype == FS_DTYPE_Q4_K ? 256u : 64u;
      const uint32_t n         = 16u;
      const size_t   blk_bytes = wtype == FS_DTYPE_Q4_K ? sizeof(fs_block_q4_k_t)
                                                        : sizeof(fs_block_q4_0_t);
      const size_t   blk_elems = wtype == FS_DTYPE_Q4_K ? FS_QK_K : FS_QK8_0;
      const size_t   w_row     = (k / blk_elems) * blk_bytes;
      for (uint32_t m : {32u, 1u}) {
        fs_dmabuf_t *bw = nullptr, *bx = nullptr, *bo = nullptr;
        CHECK(ggml_fs_buffer_alloc(be, n * w_row, FS_DEV_CPU_NEON, FS_BUF_IMMUTABLE_WEIGHT,
                                   &bw) == FS_OK);
        CHECK(ggml_fs_buffer_alloc(be, m * k * 4u, FS_DEV_CPU_NEON, 0u, &bx) == FS_OK);
        CHECK(ggml_fs_buffer_alloc(be, m * n * 4u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &bo) ==
              FS_OK);
        fill_weights(bw->host_ptr, wtype, n, k, &r);
        for (size_t i = 0; i < static_cast<size_t>(m) * k; ++i) {
          static_cast<float*>(bx->host_ptr)[i] = r.unit();
        }
        ggml_fs_tensor_desc_t tw{}, tx{}, to{};
        tw.name = "W"; tw.dtype = wtype; tw.ne[0] = k; tw.ne[1] = n; tw.ne[2] = 1; tw.ne[3] = 1;
        tw.nb[0] = blk_bytes; tw.nb[1] = w_row; tw.nb[2] = w_row * n; tw.nb[3] = tw.nb[2];
        tw.buf = bw;
        tx.name = "X"; tx.dtype = FS_DTYPE_F32; tx.ne[0] = k; tx.ne[1] = m; tx.ne[2] = 1; tx.ne[3] = 1;
        tx.nb[0] = 4u; tx.nb[1] = k * 4u; tx.nb[2] = tx.nb[1] * m; tx.nb[3] = tx.nb[2];
        tx.buf = bx;
        to.name = "O"; to.dtype = FS_DTYPE_F32; to.ne[0] = n; to.ne[1] = m; to.ne[2] = 1; to.ne[3] = 1;
        to.nb[0] = 4u; to.nb[1] = n * 4u; to.nb[2] = to.nb[1] * m; to.nb[3] = to.nb[2];
        to.buf = bo;

        ggml_fs_node_t node{};
        node.op         = GGML_FS_OP_MUL_MAT;
        node.phase_hint = m >= 32u ? FS_PHASE_PREFILL : FS_PHASE_DECODE;
        node.src0       = &tw;
        node.src1       = &tx;
        node.dst        = &to;
        ggml_fs_cgraph_t g{&node, 1u};
        fs_plan_t*       plan = nullptr;
        CHECK(ggml_fs_supports_node(be, &node) == 1);
        CHECK(ggml_fs_graph_compute(be, &g, &plan) == FS_OK);
        CHECK(plan != nullptr && plan->num_steps == 1u);
        CHECK(plan->steps[0].assigned_dev == (sme2_on ? FS_DEV_CPU_SME2 : FS_DEV_CPU_NEON));
        fs_plan_destroy(plan);

        double worst = 0.0;
        for (uint32_t i = 0; i < m; ++i) {
          for (uint32_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (uint32_t x = 0; x < k; ++x) {
              acc += static_cast<double>(static_cast<const float*>(bx->host_ptr)[i * k + x]) *
                     weight_at(bw->host_ptr, wtype, j, x, k);
            }
            const double err = std::fabs(acc - static_cast<const float*>(bo->host_ptr)[i * n + j]);
            worst            = err > worst ? err : worst;
          }
        }
        CHECK(worst <= 1e-4);
        ggml_fs_buffer_free(be, bw);
        ggml_fs_buffer_free(be, bx);
        ggml_fs_buffer_free(be, bo);
      }
    }
    ggml_fs_backend_free(be);
  }
}

/* F16 outputs must round like the reference: ties away from zero, subnormals, overflow. */
void test_f16_output_rounding() {
  if (!fs_sme2_probe().usable) {
    return;
  }
  const uint32_t n = 4099u, m = 8u;
  guarded        a(m * 2u), b(n * 4u), c(m * n * 2u);
  rng            r{2718u};
  for (uint32_t i = 0; i < m; ++i) a.as<uint16_t>()[i] = 0x3c00u; /* 1.0 */
  const uint32_t edges[] = {0x00000000u, 0x32ffffffu, 0x33000000u, 0x33000001u, 0x387fe000u,
                            0x387fffffu, 0x38800000u, 0x3f801000u, 0x3f803000u, 0x477fe000u,
                            0x477fefffu, 0x477ff000u, 0x47800000u, 0x7f800000u, 0xff800000u};
  for (uint32_t i = 0; i < n; ++i) {
    /* Random bits with exponents around the binary16 range, half of them exact ties. */
    uint32_t bits = i < 15u ? edges[i]
                            : ((r.next() & 0x807fffffu) | ((100u + r.next() % 46u) << 23));
    if (i >= 15u && (i & 1u) != 0u) bits = (bits & ~0x1fffu) | 0x1000u;
    std::memcpy(&b.as<float>()[i], &bits, sizeof(bits));
  }
  fs_op_desc_t op = make_op(FS_OP_GEMM, m, n, 1u);
  op.act_dtype    = FS_DTYPE_F16;
  op.input_a      = &a.buf;
  op.input_b      = &b.buf;
  op.output       = &c.buf;
  CHECK(fs_sme2_execute(&op, nullptr) == FS_OK);
  size_t bad = 0u;
  for (uint32_t i = 0; i < m * n; ++i) {
    bad += c.as<uint16_t>()[i] != fs_f32_to_f16(b.as<float>()[i % n]) ? 1u : 0u;
  }
  CHECK(bad == 0u);
}

/* Saturated INT8 extremes: -128 * -128 over a long K is the INT32 accumulator's worst case. */
void test_int8_extremes() {
  const uint32_t k = 65535u;
  for (uint32_t m : {1u, 5u}) { /* dot product, ZA tiles */
    guarded a(static_cast<size_t>(m) * k * 4u);
    guarded b(static_cast<size_t>(k) * 2u);
    guarded c(m * 2u * sizeof(float));
    for (size_t i = 0; i < static_cast<size_t>(m) * k; ++i) a.as<float>()[i] = -128.0f;
    for (uint32_t i = 0; i < k; ++i) {
      b.as<int8_t>()[i]     = -128;
      b.as<int8_t>()[k + i] = 127;
    }
    fs_op_desc_t op = make_op(FS_OP_GEMM, m, 2u, k);
    op.weight_dtype = FS_DTYPE_I8;
    op.input_a      = &a.buf;
    op.input_b      = &b.buf;
    op.output       = &c.buf;
    CHECK(fs_sme2_execute(&op, nullptr) == FS_OK);
    for (uint32_t i = 0; i < m; ++i) {
      CHECK(c.as<float>()[2u * i] == static_cast<float>(65535.0 * 16384.0));
      CHECK(c.as<float>()[2u * i + 1u] == static_cast<float>(65535.0 * -16256.0));
    }
  }
}

void test_edge_semantics() {
  const float special[] = {INFINITY, -INFINITY, NAN};
  for (fs_dtype_t dtype : {FS_DTYPE_I8, FS_DTYPE_Q8_0, FS_DTYPE_Q4_K}) {
    const uint32_t k = dtype == FS_DTYPE_Q4_K ? 256u : 32u;
    for (float v : special) {
      rng     r{77u};
      guarded a(2u * k * 4u), b(weight_bytes(dtype, 5u, k)), c(2u * 5u * 4u), ref(2u * 5u * 4u);
      for (size_t i = 0; i < 2u * k; ++i) a.as<float>()[i] = r.unit();
      a.as<float>()[40] = v;
      fill_weights(b.buf.host_ptr, dtype, 5u, k, &r);
      fs_op_desc_t op = make_op(FS_OP_GEMM, 2u, 5u, k);
      op.weight_dtype = dtype;
      op.input_a      = &a.buf;
      op.input_b      = &b.buf;
      op.output       = &c.buf;
      CHECK(fs_sme2_execute(&op, nullptr) == FS_OK);
      op.output = &ref.buf;
      CHECK(fs_ref_execute_any_internal(&op) == FS_OK);
      for (size_t i = 0; i < 10u; ++i) {
        const float got = c.as<float>()[i], want = ref.as<float>()[i];
        CHECK(std::isnan(want) ? std::isnan(got) : got == want);
      }
    }
  }

  /* An outlier 10^4 times its neighbours must not swamp Q8_0 results that exclude it. */
  {
    guarded a(32u * 4u), b(sizeof(fs_block_q8_0_t)), c(4u);
    for (size_t i = 0; i < 32u; ++i) a.as<float>()[i] = 0.3f;
    a.as<float>()[7]       = 1e4f;
    fs_block_q8_0_t* blk = b.as<fs_block_q8_0_t>();
    blk->d               = fs_f32_to_f16(1.0f / 128.0f);
    for (int8_t& q : blk->qs) q = 64;
    blk->qs[7]      = 0;
    fs_op_desc_t op = make_op(FS_OP_DECODE_GEMV, 1u, 1u, 32u);
    op.weight_dtype = FS_DTYPE_Q8_0;
    op.input_a      = &a.buf;
    op.input_b      = &b.buf;
    op.output       = &c.buf;
    CHECK(fs_sme2_execute(&op, nullptr) == FS_OK);
    CHECK(std::fabs(c.as<float>()[0] - 31.0f * 0.15f) <= 1e-4f);
  }

  guarded      a(64u * 4u), b(64u * 4u), c(16u * 4u);
  fs_op_desc_t op = make_op(FS_OP_GEMM, 1u, 1u, 33u);
  op.weight_dtype = FS_DTYPE_Q8_0;
  op.input_a      = &a.buf;
  op.input_b      = &b.buf;
  op.output       = &c.buf;
  CHECK(fs_sme2_execute(&op, nullptr) == FS_ERR_INVALID_ARG); /* K not block aligned */
  op = make_op(FS_OP_GEMM, 1u, 17u, 1u);
  op.input_a = &a.buf;
  op.input_b = &b.buf;
  op.output  = &c.buf;
  CHECK(fs_sme2_execute(&op, nullptr) == FS_ERR_OVERFLOW); /* output too small */
  op.n_dim          = 4u;
  c.buf.host_ptr    = nullptr;
  CHECK(fs_sme2_execute(&op, nullptr) == FS_ERR_INVALID_ARG);
}

void test_attention_ops() {
  for (fs_dtype_t dtype : {FS_DTYPE_F32, FS_DTYPE_F16}) {
    const size_t elem = dtype == FS_DTYPE_F16 ? 2u : 4u;
    for (uint32_t m : {0u, 1u, 3u, 17u}) {
      for (uint32_t n : {1u, 2u, 7u, 16u, 34u, 130u}) {
        for (fs_op_type_t type : {FS_OP_ATTN_SOFTMAX, FS_OP_RMS_NORM, FS_OP_ROPE}) {
          if (type == FS_OP_ROPE && (n % 2u) != 0u) {
            continue;
          }
          rng          r{1234567u + m * 131u + n};
          const size_t count = static_cast<size_t>(m > 0u ? m : 1u) * n;
          guarded      x(count * elem), w(n * elem), got(count * elem), want(count * elem);
          for (size_t i = 0; i < count; ++i) set_act(x.buf.host_ptr, dtype, i, 4.0f * r.unit());
          for (size_t i = 0; i < n; ++i) set_act(w.buf.host_ptr, dtype, i, r.unit());
          fs_op_desc_t op = make_op(type, m, n, 0u);
          op.act_dtype    = dtype;
          op.weight_dtype = dtype;
          op.pos_offset   = 1021u;
          op.h_dim        = type == FS_OP_ROPE && n >= 34u ? 16u : 0u;
          op.aux_param    = type == FS_OP_ATTN_SOFTMAX ? 0.125f : 0.0f;
          op.input_a      = &x.buf;
          op.input_b      = type == FS_OP_RMS_NORM && (n % 2u) == 0u ? &w.buf : nullptr;
          op.output       = &want.buf;
          CHECK(fs_ref_execute_any_internal(&op) == FS_OK);
          op.output           = &got.buf;
          fs_sme2_path_t path = FS_SME2_PATH_FMOPA;
          CHECK(fs_sme2_execute(&op, &path) == FS_OK);
          CHECK(path == (fs_sme2_probe().usable ? FS_SME2_PATH_VECTOR : FS_SME2_PATH_REFERENCE));
          CHECK(std::memcmp(got.buf.host_ptr, want.buf.host_ptr, count * elem) == 0);
          op.output = &x.buf; /* in place */
          CHECK(fs_sme2_execute(&op, nullptr) == FS_OK);
          CHECK(std::memcmp(x.buf.host_ptr, want.buf.host_ptr, count * elem) == 0);
        }
      }
    }
  }
}

/* Kernels must not run over a caller's live ZA, and must leave SM/ZA off afterwards. */
void test_za_hygiene() {
#if FS_SME2_KERNELS_COMPILED
  if (!fs_sme2_probe().usable) {
    return;
  }
  constexpr uint32_t kRows = 8u; /* enough rows to need a ZA kernel */
  guarded            a(kRows * 16u * 4u), b(16u * 4u), c(kRows * 4u);
  for (size_t i = 0; i < kRows * 16u; ++i) a.as<float>()[i] = 1.0f;
  for (size_t i = 0; i < 16u; ++i) b.as<float>()[i] = 2.0f;
  fs_op_desc_t op = make_op(FS_OP_GEMM, kRows, 1u, 16u);
  op.input_a      = &a.buf;
  op.input_b      = &b.buf;
  op.output       = &c.buf;

  fs_sme2_path_t path = FS_SME2_PATH_VECTOR;
  __asm__ volatile(".arch_extension sme2\n\tsmstart za\n\t" ::: "memory");
  const bool        ready = fs_sme2_thread_ready();
  const fs_status_t st    = fs_sme2_execute(&op, &path);
  __asm__ volatile(".arch_extension sme2\n\tsmstop za\n\t" ::: "memory");
  CHECK(!ready);
  CHECK(st == FS_OK && path == FS_SME2_PATH_REFERENCE && c.as<float>()[0] == 32.0f);

  CHECK(fs_sme2_execute(&op, &path) == FS_OK);
  CHECK(path == FS_SME2_PATH_FMOPA && c.as<float>()[0] == 32.0f);
  CHECK(fs_sme2_thread_ready());
#endif
}

void test_registration() {
  setenv("FREESCHED_MOCK", "1", 1);
  fs_config_t cfg = fs_config_default();
  cfg.profile     = FS_PROFILE_PIXEL11_MALIBU;
  cfg.mock_mode   = 1;

  fs_context_t* ctx = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);
  const fs_topology_t* topo = fs_context_topology(ctx);
  CHECK(topo->devices[FS_DEV_CPU_SME2].available == 1);
  CHECK((topo->devices[FS_DEV_CPU_SME2].caps & FS_CAP_SME2_MATMUL) != 0u);
  CHECK((topo->global_caps & FS_CAP_SME2_MATMUL) != 0u);
  /* Mock contexts stay deterministic: reference execution even on SME2 hosts. */
  CHECK(std::strcmp(ctx->backends[FS_DEV_CPU_SME2].ops.name, "builtin_cpu_sme2_fallback") == 0);
  CHECK(ctx->backends[FS_DEV_CPU_SME2].registered == 1);
  fs_context_destroy(ctx);

  cfg.enable_sme2 = 0;
  ctx             = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);
  CHECK(fs_topology_has_device(fs_context_topology(ctx), FS_DEV_CPU_SME2) == 0);
  fs_dmabuf_t* x = nullptr;
  fs_dmabuf_t* y = nullptr;
  CHECK(fs_buffer_alloc(ctx, 64u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &x) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, 64u, FS_DEV_CPU_NEON, FS_BUF_ZERO_INIT, &y) == FS_OK);
  fs_op_desc_t op = make_op(FS_OP_ATTN_SOFTMAX, 1u, 16u, 0u);
  op.input_a      = x;
  op.output       = y;
  CHECK(fs_execute_op(ctx, &op, nullptr) != FS_OK); /* forced onto a disabled device */
  op.route_flags = FS_ROUTE_AUTO;
  fs_plan_step_t step;
  CHECK(fs_execute_op(ctx, &op, &step) == FS_OK);
  CHECK(step.assigned_dev == FS_DEV_CPU_NEON);
  fs_buffer_release(ctx, x);
  fs_buffer_release(ctx, y);
  fs_context_destroy(ctx);

  /* Outside mock mode the advertised capability follows the runtime probe. */
  unsetenv("FREESCHED_MOCK");
  fs_topology_t live;
  CHECK(fs_topology_probe(FS_PROFILE_PIXEL11_MALIBU, &live) == FS_OK);
  const int usable = fs_sme2_probe().usable ? 1 : 0;
  if ((live.global_caps & FS_CAP_MOCK) == 0u) {
    CHECK(live.devices[FS_DEV_CPU_SME2].available == usable);
    CHECK(((live.devices[FS_DEV_CPU_SME2].caps & FS_CAP_SME2_MATMUL) != 0u) == (usable == 1));
    cfg             = fs_config_default();
    cfg.profile     = FS_PROFILE_PIXEL11_MALIBU;
    cfg.enable_sme2 = -1;
    ctx             = nullptr;
    CHECK(fs_context_create(&cfg, &ctx) == FS_OK);
    CHECK(std::strcmp(ctx->backends[FS_DEV_CPU_SME2].ops.name,
                      usable ? "builtin_cpu_sme2" : "builtin_cpu_sme2_fallback") == 0);
    fs_context_destroy(ctx);
  }
  setenv("FREESCHED_MOCK", "1", 1);
  CHECK(fs_backend_sme2_ops(false).dev == FS_DEV_CPU_SME2);
}

/* GPU -> SME2 -> TPU -> SME2 through the scheduler on one set of zero-copy buffers. */
void test_zero_copy_handoff() {
  constexpr uint32_t kM = 19u, kD = 32u;
  fs_config_t        cfg = fs_config_default();
  cfg.profile            = FS_PROFILE_HOST_MOCK;
  cfg.mock_mode          = 1;
  fs_context_t* ctx      = nullptr;
  CHECK(fs_context_create(&cfg, &ctx) == FS_OK);
  /* Mock GPU/TPU peers, but the real SME2 kernels when this CPU has them. */
  const fs_backend_ops_t ops = fs_backend_sme2_ops(true);
  CHECK(fs_context_register_backend(ctx, &ops) == FS_OK);

  const size_t act_bytes = static_cast<size_t>(kM) * kD * sizeof(float);
  /* Imported view 64 bytes into a larger allocation: host_ptr already includes offset. */
  std::vector<float> backing(16u + static_cast<size_t>(kM) * kD + 16u, 7.5f);
  fs_dmabuf_t *      x = nullptr, *w = nullptr, *h0 = nullptr, *h1 = nullptr, *y = nullptr;
  CHECK(fs_buffer_import_dmabuf(ctx, -1, act_bytes, 64u, backing.data() + 16, FS_DEV_CPU_NEON, 0u,
                                &x) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, weight_bytes(FS_DTYPE_Q8_0, kD, kD), FS_DEV_CPU_NEON,
                        FS_BUF_IMMUTABLE_WEIGHT, &w) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, act_bytes, FS_DEV_CPU_NEON, 0u, &h0) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, act_bytes, FS_DEV_CPU_NEON, 0u, &h1) == FS_OK);
  CHECK(fs_buffer_alloc(ctx, act_bytes, FS_DEV_CPU_NEON, 0u, &y) == FS_OK);
  rng r{4242u};
  for (size_t i = 0; i < static_cast<size_t>(kM) * kD; ++i) {
    static_cast<float*>(x->host_ptr)[i] = r.unit();
  }
  fill_weights(w->host_ptr, FS_DTYPE_Q8_0, kD, kD, &r);

  fs_op_desc_t   chain[4];
  const fs_dev_t devs[4]    = {FS_DEV_GPU_VK, FS_DEV_CPU_SME2, FS_DEV_TPU, FS_DEV_CPU_SME2};
  fs_dmabuf_t*   buffers[5] = {x, h0, h1, y, x};
  for (size_t i = 0; i < 4u; ++i) {
    chain[i]               = make_op(FS_OP_GEMM, kM, kD, kD);
    chain[i].op_id         = static_cast<uint32_t>(i);
    chain[i].preferred_dev = devs[i];
    chain[i].weight_dtype  = FS_DTYPE_Q8_0;
    chain[i].input_a       = buffers[i];
    chain[i].input_b       = w;
    chain[i].output        = buffers[i + 1u];
  }
  std::vector<float> want(backing.begin() + 16, backing.begin() + 16 + kM * kD);
  std::vector<float> next(want.size());
  for (size_t i = 0; i < 4u; ++i) {
    fs_dmabuf_t in = *x, out = *h0;
    in.host_ptr       = want.data();
    out.host_ptr      = next.data();
    fs_op_desc_t host = chain[i];
    host.input_a      = &in;
    host.output       = &out;
    CHECK(fs_ref_execute_any_internal(&host) == FS_OK);
    want.swap(next);
  }

  fs_plan_t* plan = nullptr;
  CHECK(fs_plan_create(ctx, chain, 4u, &plan) == FS_OK);
  CHECK(plan->planned_fallback_copies == 0u);
  CHECK(fs_execute_plan(ctx, plan, chain, 4u) == FS_OK);
  for (size_t i = 0; i < 4u; ++i) {
    CHECK(plan->steps[i].assigned_dev == devs[i]);
  }
  fs_plan_destroy(plan);

  fs_telemetry_t tel;
  CHECK(fs_context_get_telemetry(ctx, &tel) == FS_OK);
  CHECK(tel.fallback_copies == 0u);
  CHECK(tel.zero_copy_handoffs >= 4u);
  CHECK(tel.cpu_ops == 2u && tel.gpu_ops == 1u && tel.tpu_ops == 1u);
  CHECK(tel.dma_sync_calls > 0u);
  CHECK(x->owner_dev == FS_DEV_CPU_SME2 && x->host_ptr == backing.data() + 16);
  fs_parity_t parity;
  CHECK(fs_compute_parity_f32(static_cast<const float*>(x->host_ptr), want.data(), want.size(),
                              &parity) == FS_OK);
  CHECK(parity.max_abs_err <= 1e-3f); /* four chained layers amplify each 1e-4 bound */
  for (size_t i = 0; i < 16u; ++i) {
    CHECK(backing[i] == 7.5f && backing[backing.size() - 1u - i] == 7.5f);
  }

  /* Explicit handoffs keep one owner, bump the generation and never move the pages. */
  void* const    ptr  = x->host_ptr;
  const fs_dev_t hops[] = {FS_DEV_GPU_VK, FS_DEV_CPU_SME2, FS_DEV_TPU, FS_DEV_CPU_SME2};
  for (fs_dev_t to : hops) {
    const fs_dev_t from  = x->owner_dev;
    const uint64_t gen   = x->generation;
    const uint64_t syncs = x->dma_sync_count;
    fs_fence_t     fence = fs_fence_init(from);
    CHECK(fs_buffer_handoff(ctx, x, from, to, &fence) == FS_OK);
    CHECK(x->owner_dev == to && x->generation == gen + 1u && x->host_ptr == ptr);
    CHECK(x->dma_sync_count > syncs);
    CHECK(fs_buffer_handoff(ctx, x, from, to, nullptr) == FS_ERR_OWNERSHIP);
    CHECK(fs_buffer_acquire_access(ctx, x, from, 0u) == FS_ERR_OWNERSHIP);
    fs_fence_close(&fence);
  }
  CHECK(fs_buffer_acquire_access(ctx, x, FS_DEV_CPU_SME2, 0u) == FS_OK);
  CHECK(fs_buffer_handoff(ctx, x, FS_DEV_CPU_SME2, FS_DEV_TPU, nullptr) == FS_ERR_OWNERSHIP);
  CHECK(fs_buffer_release_access(ctx, x, FS_DEV_CPU_SME2) == FS_OK);
  CHECK(fs_context_get_telemetry(ctx, &tel) == FS_OK);
  CHECK(tel.fallback_copies == 0u);

  /* The vtable rejects an errored wait fence and signals its own on success. */
  fs_fence_t bad = fs_fence_init(FS_DEV_GPU_VK);
  bad.state      = FS_FENCE_ERROR;
  CHECK(ops.execute_op(ops.user_data, &chain[1], &bad, nullptr, nullptr) != FS_OK);
  fs_fence_t done  = fs_fence_init(FS_DEV_NONE);
  uint64_t   hw_us = 0u;
  CHECK(ops.execute_op(ops.user_data, &chain[1], nullptr, &done, &hw_us) == FS_OK);
  CHECK(done.state == FS_FENCE_SIGNALED && done.producer_dev == FS_DEV_CPU_SME2 && hw_us > 0u);
  fs_fence_close(&done);

  for (fs_dmabuf_t* b : {x, w, h0, h1, y}) {
    fs_buffer_release(ctx, b);
  }
  fs_context_destroy(ctx);
}

/* Single-lane SME2 admission: concurrent callers must never corrupt ZA state,
 * producing bit-exact SME2 output when admitted and bit-exact reference output on fallback. */
void test_concurrent_kernels() {
  constexpr uint32_t kM = 33u, kN = 40u, kK = 96u;
  rng                r{99u};
  guarded            a(kM * kK * 4u), b(weight_bytes(FS_DTYPE_Q8_0, kN, kK));
  guarded            want_sme2(kM * kN * 4u), want_ref(kM * kN * 4u);
  for (size_t i = 0; i < kM * kK; ++i) a.as<float>()[i] = r.unit();
  fill_weights(b.buf.host_ptr, FS_DTYPE_Q8_0, kN, kK, &r);
  fs_op_desc_t op = make_op(FS_OP_GEMM, kM, kN, kK);
  op.weight_dtype = FS_DTYPE_Q8_0;
  op.input_a      = &a.buf;
  op.input_b      = &b.buf;
  op.output       = &want_sme2.buf;
  CHECK(fs_sme2_execute(&op, nullptr) == FS_OK);
  op.output = &want_ref.buf;
  CHECK(fs_ref_execute_any_internal(&op) == FS_OK);

  int                      bad[4] = {0, 0, 0, 0};
  std::vector<std::thread> pool;
  for (int& slot : bad) {
    pool.emplace_back([&slot, &op, &want_sme2, &want_ref]() {
      guarded      c(kM * kN * 4u);
      fs_op_desc_t mine = op;
      mine.output       = &c.buf;
      for (int it = 0; it < 50; ++it) {
        fs_sme2_path_t used_path = FS_SME2_PATH_REFERENCE;
        if (fs_sme2_execute(&mine, &used_path) != FS_OK) {
          ++slot;
          continue;
        }
        const void* expected = (used_path == FS_SME2_PATH_REFERENCE)
                                   ? want_ref.buf.host_ptr
                                   : want_sme2.buf.host_ptr;
        if (std::memcmp(c.buf.host_ptr, expected, c.buf.size) != 0) {
          ++slot;
        }
      }
    });
  }
  for (std::thread& t : pool) t.join();
  for (int slot : bad) CHECK(slot == 0);
}

/* 4-thread simultaneous graph (fs_sme2_execute) + private plugin (fs_priv_sme2_mul_mat_v1)
 * submission verifying process-wide single-lane SME2 admission and clean contention fallback. */
void test_concurrent_graph_and_plugin_admission() {
  constexpr uint32_t kM = 17u, kN = 33u, kK = 256u;
  rng                r{20261229u};
  guarded            a(kM * kK * sizeof(float));
  guarded            b(weight_bytes(FS_DTYPE_Q4_K, kN, kK));
  guarded            want(kM * kN * sizeof(float));
  {
    float* a_f = static_cast<float*>(a.buf.host_ptr);
    for (uint32_t i = 0; i < kM * kK; ++i) a_f[i] = r.unit();
  }
  fill_weights(b.buf.host_ptr, FS_DTYPE_Q4_K, kN, kK, &r);

  fs_op_desc_t op{};
  op.type         = FS_OP_GEMM;
  op.act_dtype    = FS_DTYPE_F32;
  op.weight_dtype = FS_DTYPE_Q4_K;
  op.m_dim        = kM;
  op.n_dim        = kN;
  op.k_dim        = kK;
  op.input_a      = &a.buf;
  op.input_b      = &b.buf;
  op.output       = &want.buf;
  CHECK(fs_ref_execute_any_internal(&op) == FS_OK);

  const float* want_f = static_cast<const float*>(want.buf.host_ptr);
  int          bad[4] = {};
  std::vector<std::thread> pool;
  for (int tid = 0; tid < 4; ++tid) {
    pool.emplace_back([&, tid]() {
      guarded c(kM * kN * sizeof(float));
      for (int it = 0; it < 40; ++it) {
        fs_status_t st = FS_OK;
        if ((tid & 1) == 0) {
          fs_op_desc_t mine = op;
          mine.output       = &c.buf;
          st                = fs_sme2_execute(&mine, nullptr);
        } else {
          fs_priv_sme2_mul_mat_v1_args_t pa{};
          pa.struct_size    = static_cast<uint32_t>(sizeof(pa));
          pa.abi_version    = FS_PRIV_SME2_ABI_V1;
          pa.flags          = (it % 4 == 0) ? FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION
                                            : FS_PRIV_SME2_FLAG_NONE;
          pa.src0           = b.buf.host_ptr;
          pa.src0_dtype     = FS_DTYPE_Q4_K;
          pa.src1           = a.buf.host_ptr;
          pa.src1_dtype     = FS_DTYPE_F32;
          pa.dst            = c.buf.host_ptr;
          pa.dst_dtype      = FS_DTYPE_F32;
          pa.m_dim          = kM;
          pa.n_dim          = kN;
          pa.k_dim          = kK;
          st                = fs_priv_sme2_mul_mat_v1(&pa);
          if (st == FS_ERR_BUSY && (pa.flags & FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION) != 0u) {
            continue;
          }
        }
        if (st != FS_OK) {
          ++bad[tid];
          continue;
        }
        const float* got = static_cast<const float*>(c.buf.host_ptr);
        for (uint32_t i = 0; i < kM * kN; ++i) {
          const double err = std::fabs(static_cast<double>(got[i]) - static_cast<double>(want_f[i]));
          if (std::isnan(err) || err > 1e-4) {
            ++bad[tid];
            break;
          }
        }
      }
    });
  }
  for (std::thread& t : pool) t.join();
  for (int slot : bad) CHECK(slot == 0);
}

/* Direct tests of 2-way F16->F32 FMOPA Q4_0/Q4_K pack, GEMM (with resume), and GEMV kernels. */
void test_q4_f16_kernels() {
  const fs_sme2_caps& caps = fs_sme2_probe();
  if (!caps.usable || !caps.f16f32) {
    return;
  }
  const size_t svl   = fs_sme2_svl_bytes();
  const size_t lanes = svl / 4u;
  rng          r{818181u};

  /* 1. fs_sme2_pack_f32_to_f16_x1 across odd/even K and tail rows with guard page. */
  for (size_t rows : {size_t{1}, lanes - 1u, lanes}) {
    for (size_t count : {size_t{1}, size_t{3}, size_t{31}, size_t{32}, size_t{65}}) {
      const size_t pairs = (count + 1u) / 2u;
      guarded      src(rows * count * sizeof(float));
      for (size_t i = 0; i < rows * count; ++i) src.as<float>()[i] = r.unit();
      std::vector<uint16_t> dst((pairs + 3u) * (svl / 2u), 0xbeefu);
      fs_sme2_pack_f32_to_f16_x1(src.as<float>(), count * sizeof(float), count, rows, dst.data());
      size_t bad = 0u;
      for (size_t t = 0; t < pairs; ++t) {
        for (size_t rr = 0; rr < lanes; ++rr) {
          const float    v0    = (rr < rows && 2u * t < count) ? src.as<float>()[rr * count + 2u * t] : 0.0f;
          const float    v1    = (rr < rows && 2u * t + 1u < count) ? src.as<float>()[rr * count + 2u * t + 1u] : 0.0f;
          const uint16_t got0  = dst[t * (svl / 2u) + 2u * rr];
          const uint16_t got1  = dst[t * (svl / 2u) + 2u * rr + 1u];
          const float    diff0 = std::fabs(fs_f16_to_f32(got0) - v0);
          const float    diff1 = std::fabs(fs_f16_to_f32(got1) - v1);
          if (diff0 > 1e-3f || diff1 > 1e-3f) ++bad;
        }
      }
      CHECK(bad == 0u);
    }
  }

  /* 2. Q4_0 and Q4_K F16-FMOPA GEMM (multi-panel + K resume) and GEMV parity vs FP64 ref. */
  for (fs_dtype_t wtype : {FS_DTYPE_Q4_0, FS_DTYPE_Q4_K}) {
    const bool   is_q4_k  = wtype == FS_DTYPE_Q4_K;
    const size_t blk_elem = is_q4_k ? FS_QK_K : FS_QK8_0;
    const size_t blk_rec  = is_q4_k ? sizeof(fs_block_q4_k_t) : sizeof(fs_block_q4_0_t);
    const size_t b_vecs   = is_q4_k ? 160u : 18u;
    const size_t m        = lanes + 5u;
    const size_t n        = svl - 3u;
    const size_t k        = 512u;
    const size_t blks     = k / blk_elem;
    const size_t half_b   = blks / 2u;

    guarded a(m * k * sizeof(float)), b(weight_bytes(wtype, n, k)), c(m * n * sizeof(float));
    for (size_t i = 0; i < m * k; ++i) a.as<float>()[i] = r.unit();
    fill_weights(b.buf.host_ptr, wtype, n, k, &r);

    std::vector<uint8_t> a_pack((((m + lanes - 1u) / lanes) * (k / 4u) + 3u) * svl);
    std::vector<uint8_t> b_pack((half_b * b_vecs + 12u) * svl);
    for (size_t seg = 0; seg < 2u; ++seg) {
      const size_t k_off = seg * (k / 2u);
      for (size_t rr = 0; rr < m; rr += lanes) {
        fs_sme2_pack_f32_to_f16_x1(a.as<float>() + rr * k + k_off, k * sizeof(float), k / 2u,
                                   std::min(lanes, m - rr),
                                   a_pack.data() + (rr / lanes) * (k / 4u) * svl);
      }
      if (is_q4_k) {
        std::vector<uint8_t> b_fmopa((half_b * 160u + 4u) * svl);
        fs_sme2_pack_q4_k_f16(b.as<uint8_t>() + seg * half_b * blk_rec, blks * blk_rec,
                              half_b * blk_rec, n, b_pack.data());
        fs_sme2_unpack_q4_k_f16_panel(half_b, b_pack.data(), b_fmopa.data());
        fs_sme2_gemm_q4_k_f16(half_b, a_pack.data(), b_fmopa.data(), c.as<float>(),
                              n * sizeof(float), m, n, seg != 0u);
      } else {
        std::vector<uint8_t> b_fmopa((half_b * 18u + 4u) * svl);
        fs_sme2_pack_q4_0_f16(b.as<uint8_t>() + seg * half_b * blk_rec, blks * blk_rec,
                              half_b * blk_rec, n, b_pack.data());
        fs_sme2_gemm_q4_0_f16_compact(half_b, a_pack.data(), b_pack.data(), b_fmopa.data(),
                                      c.as<float>(), n * sizeof(float), m, n, seg != 0u);
      }
    }

    double worst_gemm = 0.0;
    for (size_t i = 0; i < m; ++i) {
      for (size_t j = 0; j < n; ++j) {
        double acc = 0.0;
        for (size_t x = 0; x < k; ++x) {
          acc += static_cast<double>(a.as<float>()[i * k + x]) *
                 weight_at(b.buf.host_ptr, wtype, j, x, k);
        }
        const double err = std::fabs(acc - c.as<float>()[i * n + j]);
        worst_gemm       = err > worst_gemm || std::isnan(err) ? err : worst_gemm;
      }
    }
    CHECK(worst_gemm <= 1e-2);

    /* GEMV (row 0) against full packed B. */
    std::vector<uint8_t>  b_full((blks * b_vecs + 12u) * svl);
    std::vector<uint16_t> x16(k);
    for (size_t x = 0; x < k; ++x) x16[x] = fs_f32_to_f16(a.as<float>()[x]);
    std::vector<float> y(n, 0.0f);
    if (is_q4_k) {
      std::vector<uint8_t> b_fmopa((blks * 160u + 4u) * svl);
      fs_sme2_pack_q4_k_f16(b.buf.host_ptr, blks * blk_rec, blks * blk_rec, n, b_full.data());
      fs_sme2_unpack_q4_k_f16_panel(blks, b_full.data(), b_fmopa.data());
      fs_sme2_gemv_q4_k_f16(blks, x16.data(), b_fmopa.data(), y.data(), n);
    } else {
      std::vector<uint8_t> b_fmopa((blks * 18u + 4u) * svl);
      fs_sme2_pack_q4_0_f16(b.buf.host_ptr, blks * blk_rec, blks * blk_rec, n, b_full.data());
      fs_sme2_unpack_q4_0_f16_panel(blks, b_full.data(), b_fmopa.data());
      fs_sme2_gemv_q4_0_f16(blks, x16.data(), b_fmopa.data(), y.data(), n);
    }
    double worst_gemv = 0.0;
    for (size_t j = 0; j < n; ++j) {
      const double err = std::fabs(static_cast<double>(y[j]) - c.as<float>()[j]);
      worst_gemv       = err > worst_gemv || std::isnan(err) ? err : worst_gemv;
    }
    CHECK(worst_gemv <= 1e-3);
  }
}

/* Persistent pre-packed private bridge: packing, GEMM/GEMV parity, fail-closed guards,
 * on-demand FAST_F16 fallback, and 4-thread simultaneous packed + graph contention. */
void test_priv_sme2_packed_bridge() {
  const fs_sme2_caps& caps  = fs_sme2_probe();
  const bool          f16ok = caps.usable && caps.f16f32;
  rng                 r{20261230u};

  /* Fail-closed packed_size checks */
  CHECK(fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1 + 1u, FS_DTYPE_Q4_K, 64u, 256u, 0u) == 0u);
  CHECK(fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 64u, 128u, 0u) == 0u);
  CHECK(fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_F32, 64u, 256u, 0u) == 0u);
  CHECK(fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 64u, 256u, 0x80000000u) ==
        0u);
  CHECK((fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 64u, 256u, 0u) != 0u) ==
        f16ok);
  CHECK((fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_0, 64u, 256u, 0u) != 0u) ==
        f16ok);

  if (!f16ok) {
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version = FS_PRIV_SME2_ABI_V1;
    uint8_t dummy[144] = {};
    pa.src0       = dummy;
    pa.src0_dtype = FS_DTYPE_Q4_K;
    pa.dst        = dummy;
    pa.dst_bytes  = sizeof(dummy);
    pa.n_dim      = 1u;
    pa.k_dim      = 256u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_ERR_UNSUPPORTED);
    return;
  }

  for (fs_dtype_t wtype : {FS_DTYPE_Q4_K, FS_DTYPE_Q4_0}) {
    const uint32_t k           = wtype == FS_DTYPE_Q4_K ? 512u : 256u;
    const uint32_t n           = 197u;
    const size_t   w_row_tight = weight_bytes(wtype, 1u, k);
    const size_t   w_stride    = w_row_tight + 16u;
    const size_t   packed_sz   = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, wtype, n, k, 0u);
    CHECK(packed_sz > 64u);

    std::vector<uint8_t> w_tight(n * w_row_tight);
    std::vector<uint8_t> w_pad(n * w_stride, 0x5au);
    fill_weights(w_tight.data(), wtype, n, k, &r);
    for (uint32_t j = 0; j < n; ++j) {
      std::memcpy(w_pad.data() + j * w_stride, w_tight.data() + j * w_row_tight, w_row_tight);
    }

    std::vector<uint8_t> packed(packed_sz, 0u);
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size    = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version    = FS_PRIV_SME2_ABI_V1;
    pa.src0           = w_pad.data();
    pa.src0_dtype     = wtype;
    pa.src0_row_bytes = w_stride;
    pa.dst            = packed.data();
    pa.dst_bytes      = packed.size();
    pa.n_dim          = n;
    pa.k_dim          = k;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

    /* Truncated dst_bytes must fail closed. */
    pa.dst_bytes = packed.size() - 1u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_ERR_INVALID_ARG);
    pa.dst_bytes = packed.size();

    for (uint32_t m : {1u, 19u, 33u}) {
      const size_t a_stride = (k + 4u) * sizeof(float);
      const size_t c_stride = (n + 5u) * sizeof(float);
      std::vector<uint8_t> a_pad(m * a_stride, 0x3cu);
      for (uint32_t i = 0; i < m; ++i) {
        float* row = reinterpret_cast<float*>(a_pad.data() + i * a_stride);
        for (uint32_t x = 0; x < k; ++x) row[x] = r.unit();
      }
      std::vector<uint8_t> c_packed(m * c_stride, 0x7eu);
      std::vector<uint8_t> c_fast(m * c_stride, 0x7eu);

      fs_priv_sme2_mul_mat_packed_v1_args_t ma{};
      ma.struct_size       = static_cast<uint32_t>(sizeof(ma));
      ma.abi_version       = FS_PRIV_SME2_ABI_V1;
      ma.packed_src0       = packed.data();
      ma.packed_src0_bytes = packed.size();
      ma.src1              = a_pad.data();
      ma.src1_dtype        = FS_DTYPE_F32;
      ma.src1_row_bytes    = a_stride;
      ma.dst               = c_packed.data();
      ma.dst_dtype         = FS_DTYPE_F32;
      ma.dst_row_bytes     = c_stride;
      ma.m_dim             = m;
      ma.n_dim             = n;
      ma.k_dim             = k;
      CHECK(fs_priv_sme2_mul_mat_packed_v1(&ma) == FS_OK);

      /* Compare with on-demand FS_PRIV_SME2_FLAG_FAST_F16: must agree tightly. */
      fs_priv_sme2_mul_mat_v1_args_t da{};
      da.struct_size    = static_cast<uint32_t>(sizeof(da));
      da.abi_version    = FS_PRIV_SME2_ABI_V1;
      da.flags          = FS_PRIV_SME2_FLAG_FAST_F16;
      da.src0           = w_pad.data();
      da.src0_dtype     = wtype;
      da.src0_row_bytes = w_stride;
      da.src1           = a_pad.data();
      da.src1_dtype     = FS_DTYPE_F32;
      da.src1_row_bytes = a_stride;
      da.dst            = c_fast.data();
      da.dst_dtype      = FS_DTYPE_F32;
      da.dst_row_bytes  = c_stride;
      da.m_dim          = m;
      da.n_dim          = n;
      da.k_dim          = k;
      CHECK(fs_priv_sme2_mul_mat_v1(&da) == FS_OK);

      double worst_ref = 0.0, worst_diff = 0.0;
      for (uint32_t i = 0; i < m; ++i) {
        const float* a_row = reinterpret_cast<const float*>(a_pad.data() + i * a_stride);
        const float* cp    = reinterpret_cast<const float*>(c_packed.data() + i * c_stride);
        const float* cf    = reinterpret_cast<const float*>(c_fast.data() + i * c_stride);
        for (uint32_t j = 0; j < n; ++j) {
          double acc = 0.0;
          for (uint32_t x = 0; x < k; ++x) {
            acc += static_cast<double>(a_row[x]) * weight_at(w_tight.data(), wtype, j, x, k);
          }
          const double e_ref  = std::fabs(acc - cp[j]);
          const double e_diff = std::fabs(static_cast<double>(cp[j]) - cf[j]);
          worst_ref           = e_ref > worst_ref || std::isnan(e_ref) ? e_ref : worst_ref;
          worst_diff          = e_diff > worst_diff || std::isnan(e_diff) ? e_diff : worst_diff;
        }
      }
      CHECK(worst_ref <= 1.5e-2);
      CHECK(worst_diff <= 1e-4);
    }

    /* Corrupt header magic / dim mismatch must fail closed. */
    std::vector<uint8_t> bad_packed = packed;
    bad_packed[0] ^= 0xffu;
    float dummy_a[512] = {}, dummy_c[256] = {};
    fs_priv_sme2_mul_mat_packed_v1_args_t ma{};
    ma.struct_size       = static_cast<uint32_t>(sizeof(ma));
    ma.abi_version       = FS_PRIV_SME2_ABI_V1;
    ma.packed_src0       = bad_packed.data();
    ma.packed_src0_bytes = bad_packed.size();
    ma.src1              = dummy_a;
    ma.src1_dtype        = FS_DTYPE_F32;
    ma.dst               = dummy_c;
    ma.dst_dtype         = FS_DTYPE_F32;
    ma.m_dim             = 1u;
    ma.n_dim             = n;
    ma.k_dim             = k;
    CHECK(fs_priv_sme2_mul_mat_packed_v1(&ma) == FS_ERR_INVALID_ARG);
    ma.packed_src0 = packed.data();
    ma.n_dim       = n - 1u;
    CHECK(fs_priv_sme2_mul_mat_packed_v1(&ma) == FS_ERR_INVALID_ARG);
  }

  /* Odd Q4_0 block counts (k=32, 96) backed directly against a PROT_NONE guard page to prove
   * fs_sme2_pack_bytes 4-vector stores never write past fs_priv_sme2_packed_size_v1(). */
  for (uint32_t odd_k : {32u, 96u}) {
    const uint32_t odd_n = 65u;
    const size_t   sz =
        fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_0, odd_n, odd_k, 0u);
    CHECK(sz > 64u);
    guarded src(weight_bytes(FS_DTYPE_Q4_0, odd_n, odd_k));
    guarded dst_packed(sz);
    fill_weights(src.buf.host_ptr, FS_DTYPE_Q4_0, odd_n, odd_k, &r);
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version = FS_PRIV_SME2_ABI_V1;
    pa.src0        = src.buf.host_ptr;
    pa.src0_dtype  = FS_DTYPE_Q4_0;
    pa.dst         = dst_packed.buf.host_ptr;
    pa.dst_bytes   = sz;
    pa.n_dim       = odd_n;
    pa.k_dim       = odd_k;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

    std::vector<float> a_in(5u * odd_k), c_out(5u * odd_n);
    for (float& v : a_in) v = r.unit();
    fs_priv_sme2_mul_mat_packed_v1_args_t ma{};
    ma.struct_size       = static_cast<uint32_t>(sizeof(ma));
    ma.abi_version       = FS_PRIV_SME2_ABI_V1;
    ma.packed_src0       = dst_packed.buf.host_ptr;
    ma.packed_src0_bytes = sz;
    ma.src1              = a_in.data();
    ma.src1_dtype        = FS_DTYPE_F32;
    ma.dst               = c_out.data();
    ma.dst_dtype         = FS_DTYPE_F32;
    ma.m_dim             = 5u;
    ma.n_dim             = odd_n;
    ma.k_dim             = odd_k;
    CHECK(fs_priv_sme2_mul_mat_packed_v1(&ma) == FS_OK);
    double worst = 0.0;
    for (uint32_t i = 0; i < 5u; ++i) {
      for (uint32_t j = 0; j < odd_n; ++j) {
        double acc = 0.0;
        for (uint32_t x = 0; x < odd_k; ++x) {
          acc += static_cast<double>(a_in[i * odd_k + x]) *
                 weight_at(src.buf.host_ptr, FS_DTYPE_Q4_0, j, x, odd_k);
        }
        const double err = std::fabs(acc - c_out[i * odd_n + j]);
        worst            = err > worst || std::isnan(err) ? err : worst;
      }
    }
    CHECK(worst <= 1.5e-2);
  }

  /* Scale-overflow rejection during pack + graceful FP32 fallback on FAST_F16 on-demand. */
  {
    fs_block_q4_k_t blk{};
    blk.d         = fs_f32_to_f16(100.0f); /* > 32.0f safe FP16 limit */
    blk.dmin      = fs_f32_to_f16(1.0f);
    blk.scales[0] = 1u;
    for (uint8_t& q : blk.qs) q = 0x11u;
    const size_t sz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 1u, 256u, 0u);
    std::vector<uint8_t> dst(sz);
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version = FS_PRIV_SME2_ABI_V1;
    pa.src0        = &blk;
    pa.src0_dtype  = FS_DTYPE_Q4_K;
    pa.dst         = dst.data();
    pa.dst_bytes   = dst.size();
    pa.n_dim       = 1u;
    pa.k_dim       = 256u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_ERR_UNSUPPORTED);

    std::vector<float> act(256u, 0.25f);
    float out_fast = 0.0f;
    fs_priv_sme2_mul_mat_v1_args_t da{};
    da.struct_size = static_cast<uint32_t>(sizeof(da));
    da.abi_version = FS_PRIV_SME2_ABI_V1;
    da.flags       = FS_PRIV_SME2_FLAG_FAST_F16;
    da.src0        = &blk;
    da.src0_dtype  = FS_DTYPE_Q4_K;
    da.src1        = act.data();
    da.src1_dtype  = FS_DTYPE_F32;
    da.dst         = &out_fast;
    da.dst_dtype   = FS_DTYPE_F32;
    da.m_dim       = 1u;
    da.n_dim       = 1u;
    da.k_dim       = 256u;
    CHECK(fs_priv_sme2_mul_mat_v1(&da) == FS_OK);
    /* Sub-block 0 has 32 elements with w = 100.0 * 1 * 1 - 0 = 100.0; dot = 32 * 25 = 800. */
    CHECK(std::fabs(out_fast - 800.0f) <= 1e-3f);
  }

  /* 4-thread simultaneous packed execution + graph execution: tests contention fallback on
   * persistent packed buffers (D5) and RETURN_BUSY_ON_CONTENTION with zero data races. */
  {
    constexpr uint32_t kM = 17u, kN = 65u, kK = 256u;
    guarded            a(kM * kK * sizeof(float));
    guarded            b(weight_bytes(FS_DTYPE_Q4_K, kN, kK));
    for (uint32_t i = 0; i < kM * kK; ++i) a.as<float>()[i] = r.unit();
    fill_weights(b.buf.host_ptr, FS_DTYPE_Q4_K, kN, kK, &r);

    const size_t sz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, kN, kK, 0u);
    std::vector<uint8_t> packed(sz);
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version = FS_PRIV_SME2_ABI_V1;
    pa.src0        = b.buf.host_ptr;
    pa.src0_dtype  = FS_DTYPE_Q4_K;
    pa.dst         = packed.data();
    pa.dst_bytes   = packed.size();
    pa.n_dim       = kN;
    pa.k_dim       = kK;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

    std::vector<float> want(kM * kN);
    fs_priv_sme2_mul_mat_packed_v1_args_t ref_ma{};
    ref_ma.struct_size       = static_cast<uint32_t>(sizeof(ref_ma));
    ref_ma.abi_version       = FS_PRIV_SME2_ABI_V1;
    ref_ma.packed_src0       = packed.data();
    ref_ma.packed_src0_bytes = packed.size();
    ref_ma.src1              = a.buf.host_ptr;
    ref_ma.src1_dtype        = FS_DTYPE_F32;
    ref_ma.dst               = want.data();
    ref_ma.dst_dtype         = FS_DTYPE_F32;
    ref_ma.m_dim             = kM;
    ref_ma.n_dim             = kN;
    ref_ma.k_dim             = kK;
    CHECK(fs_priv_sme2_mul_mat_packed_v1(&ref_ma) == FS_OK);

    int                      bad[4] = {};
    std::vector<std::thread> pool;
    for (int tid = 0; tid < 4; ++tid) {
      pool.emplace_back([&, tid]() {
        std::vector<float> c(kM * kN);
        for (int it = 0; it < 40; ++it) {
          fs_priv_sme2_mul_mat_packed_v1_args_t ma = ref_ma;
          ma.dst                                   = c.data();
          ma.flags = (tid == 3 && (it % 2 == 0)) ? FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION
                                                 : FS_PRIV_SME2_FLAG_NONE;
          const fs_status_t st = fs_priv_sme2_mul_mat_packed_v1(&ma);
          if (st == FS_ERR_BUSY && (ma.flags & FS_PRIV_SME2_FLAG_RETURN_BUSY_ON_CONTENTION) != 0u) {
            continue;
          }
          if (st != FS_OK) {
            ++bad[tid];
            continue;
          }
          for (uint32_t i = 0; i < kM * kN; ++i) {
            const double err = std::fabs(static_cast<double>(c[i]) - want[i]);
            if (std::isnan(err) || err > 5e-3) {
              ++bad[tid];
              break;
            }
          }
        }
      });
    }
    for (std::thread& t : pool) t.join();
    for (int slot : bad) CHECK(slot == 0);
  }
}

void test_q6_k_and_gemv_slice() {
  const fs_sme2_caps& caps = fs_sme2_probe();
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q6_K, 16u, 64u, 255u,
                                 FS_PRIV_SME2_FLAG_FAST_F16) == 0);
  /* Default flags=0 rejects Q6_K and dense Q4_K; FAST_F16 explicitly admits both. */
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q6_K, 16u, 64u, 256u, 0u) == 0);
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 16u, 64u, 256u, 0u) == 0);
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q6_K, 16u, 64u, 256u,
                                 FS_PRIV_SME2_FLAG_FAST_F16) ==
        ((caps.usable && caps.f16f32) ? 1 : 0));
  CHECK(fs_priv_sme2_supports_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, 16u, 64u, 256u,
                                 FS_PRIV_SME2_FLAG_FAST_F16) ==
        ((caps.usable && caps.f16f32) ? 1 : 0));

  if (!caps.usable || !caps.f16f32) {
    return;
  }

  rng r = {0x6b6b1234u};

  /* 1. Q6_K packed GEMM + GEMV parity across F32/F16 I/O and non-aligned shapes. */
  const uint32_t ms[] = {1u, 17u, 33u};
  const uint32_t ns[] = {1u, 19u, 65u};
  const uint32_t ks[] = {256u, 512u};
  for (uint32_t k : ks) {
    for (uint32_t n : ns) {
      guarded b(weight_bytes(FS_DTYPE_Q6_K, n, k));
      fill_weights(b.buf.host_ptr, FS_DTYPE_Q6_K, n, k, &r);
      const size_t sz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q6_K, n, k, 0u);
      CHECK(sz > 64u);
      guarded packed(sz);
      fs_priv_sme2_pack_weights_v1_args_t pa{};
      pa.struct_size = static_cast<uint32_t>(sizeof(pa));
      pa.abi_version = FS_PRIV_SME2_ABI_V1;
      pa.src0        = b.buf.host_ptr;
      pa.src0_dtype  = FS_DTYPE_Q6_K;
      pa.dst         = packed.buf.host_ptr;
      pa.dst_bytes   = sz;
      pa.n_dim       = n;
      pa.k_dim       = k;
      CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

      for (uint32_t m : ms) {
        for (int io = 0; io < 2; ++io) {
          const fs_dtype_t at = (io == 0) ? FS_DTYPE_F32 : FS_DTYPE_F16;
          const fs_dtype_t ct = (io == 0) ? FS_DTYPE_F32 : FS_DTYPE_F16;
          guarded          a(m * k * (at == FS_DTYPE_F16 ? 2u : 4u));
          guarded          c(m * n * (ct == FS_DTYPE_F16 ? 2u : 4u));
          for (uint32_t i = 0; i < m * k; ++i) set_act(a.buf.host_ptr, at, i, r.unit());

          fs_priv_sme2_mul_mat_packed_v1_args_t ma{};
          ma.struct_size       = static_cast<uint32_t>(sizeof(ma));
          ma.abi_version       = FS_PRIV_SME2_ABI_V1;
          ma.packed_src0       = packed.buf.host_ptr;
          ma.packed_src0_bytes = sz;
          ma.src1              = a.buf.host_ptr;
          ma.src1_dtype        = at;
          ma.dst               = c.buf.host_ptr;
          ma.dst_dtype         = ct;
          ma.m_dim             = m;
          ma.n_dim             = n;
          ma.k_dim             = k;
          CHECK(fs_priv_sme2_mul_mat_packed_v1(&ma) == FS_OK);

          double worst = 0.0;
          for (uint32_t row = 0; row < m; ++row) {
            for (uint32_t col = 0; col < n; ++col) {
              double ref = 0.0;
              for (uint32_t kk = 0; kk < k; ++kk) {
                ref += static_cast<double>(get_act(a.buf.host_ptr, at, row * k + kk)) *
                       weight_at(b.buf.host_ptr, FS_DTYPE_Q6_K, col, kk, k);
              }
              const double got = static_cast<double>(get_act(c.buf.host_ptr, ct, row * n + col));
              const double err = std::fabs(got - ref);
              if (err > worst) worst = err;
            }
          }
          CHECK(worst < 0.05);
        }
      }
    }
  }

  /* 1b. Multi-K-block resume path (K = 2048 > kFmopaK * 1.5) for Q4_K, Q4_0, and Q6_K. */
  const fs_dtype_t kblk_dtypes[] = {FS_DTYPE_Q4_K, FS_DTYPE_Q4_0, FS_DTYPE_Q6_K};
  for (fs_dtype_t dt : kblk_dtypes) {
    constexpr uint32_t kM = 5u, kN = 65u, kK = 2048u;
    guarded            b(weight_bytes(dt, kN, kK));
    fill_weights(b.buf.host_ptr, dt, kN, kK, &r);
    const size_t sz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, dt, kN, kK, 0u);
    CHECK(sz > 64u);
    guarded packed(sz);
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version = FS_PRIV_SME2_ABI_V1;
    pa.src0        = b.buf.host_ptr;
    pa.src0_dtype  = dt;
    pa.dst         = packed.buf.host_ptr;
    pa.dst_bytes   = sz;
    pa.n_dim       = kN;
    pa.k_dim       = kK;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

    for (int io = 0; io < 2; ++io) {
      const fs_dtype_t at = (io == 0) ? FS_DTYPE_F32 : FS_DTYPE_F16;
      const fs_dtype_t ct = (io == 0) ? FS_DTYPE_F32 : FS_DTYPE_F16;
      guarded          a(kM * kK * (at == FS_DTYPE_F16 ? 2u : 4u));
      guarded          c(kM * kN * (ct == FS_DTYPE_F16 ? 2u : 4u));
      for (uint32_t i = 0; i < kM * kK; ++i) set_act(a.buf.host_ptr, at, i, r.unit());

      fs_priv_sme2_mul_mat_packed_v1_args_t ma{};
      ma.struct_size       = static_cast<uint32_t>(sizeof(ma));
      ma.abi_version       = FS_PRIV_SME2_ABI_V1;
      ma.packed_src0       = packed.buf.host_ptr;
      ma.packed_src0_bytes = sz;
      ma.src1              = a.buf.host_ptr;
      ma.src1_dtype        = at;
      ma.dst               = c.buf.host_ptr;
      ma.dst_dtype         = ct;
      ma.m_dim             = kM;
      ma.n_dim             = kN;
      ma.k_dim             = kK;
      CHECK(fs_priv_sme2_mul_mat_packed_v1(&ma) == FS_OK);

      double worst = 0.0;
      for (uint32_t row = 0; row < kM; ++row) {
        for (uint32_t col = 0; col < kN; ++col) {
          double ref = 0.0;
          for (uint32_t kk = 0; kk < kK; ++kk) {
            ref += static_cast<double>(get_act(a.buf.host_ptr, at, row * kK + kk)) *
                   weight_at(b.buf.host_ptr, dt, col, kk, kK);
          }
          const double got = static_cast<double>(get_act(c.buf.host_ptr, ct, row * kN + col));
          const double err = std::fabs(got - ref);
          if (err > worst) worst = err;
        }
      }
      CHECK(worst < 0.15);
    }
  }

  /* 2. Q6_K scale-overflow guard: |d| > 15.0f rejected on pack, falls back cleanly on direct. */
  {
    fs_block_q6_k_t blk{};
    blk.d         = fs_f32_to_f16(20.0f);
    blk.scales[0] = 1;
    for (uint8_t& v : blk.ql) v = 0x11u; /* q = 1 - 32 = -31 */
    for (uint8_t& v : blk.qh) v = 0u;
    const size_t         sz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q6_K, 1u, 256u, 0u);
    std::vector<uint8_t> packed(sz);
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version = FS_PRIV_SME2_ABI_V1;
    pa.src0        = &blk;
    pa.src0_dtype  = FS_DTYPE_Q6_K;
    pa.dst         = packed.data();
    pa.dst_bytes   = packed.size();
    pa.n_dim       = 1u;
    pa.k_dim       = 256u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_ERR_UNSUPPORTED);

    std::vector<float> a(256u, 0.0f);
    a[0] = 1.0f;
    float out_direct = 0.0f;
    fs_priv_sme2_mul_mat_v1_args_t da{};
    da.struct_size = static_cast<uint32_t>(sizeof(da));
    da.abi_version = FS_PRIV_SME2_ABI_V1;
    da.flags       = FS_PRIV_SME2_FLAG_FAST_F16;
    da.src0        = &blk;
    da.src0_dtype  = FS_DTYPE_Q6_K;
    da.src1        = a.data();
    da.src1_dtype  = FS_DTYPE_F32;
    da.dst         = &out_direct;
    da.dst_dtype   = FS_DTYPE_F32;
    da.m_dim       = 1u;
    da.n_dim       = 1u;
    da.k_dim       = 256u;
    CHECK(fs_priv_sme2_mul_mat_v1(&da) == FS_OK);
    /* k=0: ql[0]&0xf = 1, qh=0 -> q = 1 - 32 = -31, sc[0] = 1, d = 20 -> w = -620. */
    CHECK(std::fabs(out_direct - (-620.0f)) <= 1e-3f);
  }

  /* 3. Stateless multi-thread pure-NEON fs_priv_sme2_gemv_packed_slice_v1 across Q4_K, Q4_0, Q6_K. */
  const fs_dtype_t slice_dtypes[] = {FS_DTYPE_Q4_K, FS_DTYPE_Q4_0, FS_DTYPE_Q6_K};
  const uint32_t   slice_ns[]     = {19u, 130u, 257u};
  for (fs_dtype_t dt : slice_dtypes) {
    const uint32_t k = (dt == FS_DTYPE_Q4_0) ? 96u : 512u;
    for (uint32_t n : slice_ns) {
      guarded b(weight_bytes(dt, n, k));
      fill_weights(b.buf.host_ptr, dt, n, k, &r);
      const size_t sz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, dt, n, k, 0u);
      CHECK(sz > 64u);
      guarded packed(sz);
      fs_priv_sme2_pack_weights_v1_args_t pa{};
      pa.struct_size = static_cast<uint32_t>(sizeof(pa));
      pa.abi_version = FS_PRIV_SME2_ABI_V1;
      pa.src0        = b.buf.host_ptr;
      pa.src0_dtype  = dt;
      pa.dst         = packed.buf.host_ptr;
      pa.dst_bytes   = sz;
      pa.n_dim       = n;
      pa.k_dim       = k;
      CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

      for (int io = 0; io < 2; ++io) {
        const fs_dtype_t at = (io == 0) ? FS_DTYPE_F32 : FS_DTYPE_F16;
        const fs_dtype_t ct = (io == 0) ? FS_DTYPE_F32 : FS_DTYPE_F16;
        guarded          a(k * (at == FS_DTYPE_F16 ? 2u : 4u));
        guarded          c(n * (ct == FS_DTYPE_F16 ? 2u : 4u));
        for (uint32_t i = 0; i < k; ++i) set_act(a.buf.host_ptr, at, i, r.unit());

        /* Test slice_count = 4 (and 8 when n=19 so some slices are empty no-ops). */
        const uint32_t n_slices = (n == 19u) ? 8u : 4u;
        int            bad[8]   = {};
        std::vector<std::thread> pool;
        for (uint32_t si = 0; si < n_slices; ++si) {
          pool.emplace_back([&, si]() {
            fs_priv_sme2_gemv_packed_slice_v1_args_t sa{};
            sa.struct_size       = static_cast<uint32_t>(sizeof(sa));
            sa.abi_version       = FS_PRIV_SME2_ABI_V1;
            sa.packed_src0       = packed.buf.host_ptr;
            sa.packed_src0_bytes = sz;
            sa.src1              = a.buf.host_ptr;
            sa.src1_dtype        = at;
            sa.dst               = c.buf.host_ptr;
            sa.dst_dtype         = ct;
            sa.n_dim             = n;
            sa.k_dim             = k;
            sa.slice_idx         = si;
            sa.slice_count       = n_slices;
            if (fs_priv_sme2_gemv_packed_slice_v1(&sa) != FS_OK) {
              ++bad[si];
            }
          });
        }
        for (std::thread& t : pool) t.join();
        for (uint32_t si = 0; si < n_slices; ++si) CHECK(bad[si] == 0);

        double worst = 0.0;
        for (uint32_t col = 0; col < n; ++col) {
          double ref = 0.0;
          for (uint32_t kk = 0; kk < k; ++kk) {
            ref += static_cast<double>(get_act(a.buf.host_ptr, at, kk)) *
                   weight_at(b.buf.host_ptr, dt, col, kk, k);
          }
          const double got = static_cast<double>(get_act(c.buf.host_ptr, ct, col));
          const double err = std::fabs(got - ref);
          if (err > worst) worst = err;
        }
        CHECK(worst < 0.05);
      }

      /* Invalid slice args fail closed. */
      fs_priv_sme2_gemv_packed_slice_v1_args_t bad_sa{};
      bad_sa.struct_size       = static_cast<uint32_t>(sizeof(bad_sa));
      bad_sa.abi_version       = FS_PRIV_SME2_ABI_V1;
      bad_sa.packed_src0       = packed.buf.host_ptr;
      bad_sa.packed_src0_bytes = sz;
      std::vector<float> ax(k, 0.0f), cy(n, 0.0f);
      bad_sa.src1        = ax.data();
      bad_sa.src1_dtype  = FS_DTYPE_F32;
      bad_sa.dst         = cy.data();
      bad_sa.dst_dtype   = FS_DTYPE_F32;
      bad_sa.n_dim       = n;
      bad_sa.k_dim       = k;
      bad_sa.slice_idx   = 0u;
      bad_sa.slice_count = 0u;
      CHECK(fs_priv_sme2_gemv_packed_slice_v1(&bad_sa) == FS_ERR_INVALID_ARG);
      bad_sa.slice_idx   = 4u;
      bad_sa.slice_count = 4u;
      CHECK(fs_priv_sme2_gemv_packed_slice_v1(&bad_sa) == FS_ERR_INVALID_ARG);
    }
  }

  /* 4. Exact zero-weight cancellation in Q4_K SMLAL slice (both 64-col and general branches):
   *    (a) d=1, dmin=0, scales[0]=1, qs=0 -> all weights 0;
   *    (b) d=dmin=1, scales[0]=scales[4]=1, qs[0..31]=0x01 -> d_s*q - m_s = 1*1 - 1*1 = 0.
   * With x[0]=1, x[1..31]=0.003 (which quantize to 0 under Q8 sub-block scaling), both cases
   * must cancel identically to 0. */
  for (int zero_mode = 0; zero_mode < 2; ++zero_mode) {
    for (uint32_t zn : {1u, 64u}) {
      std::vector<fs_block_q4_k_t> zblk(zn);
      std::memset(zblk.data(), 0, zblk.size() * sizeof(fs_block_q4_k_t));
      for (uint32_t i = 0; i < zn; ++i) {
        zblk[i].d         = fs_f32_to_f16(1.0f);
        zblk[i].scales[0] = 1u;
        if (zero_mode == 1) {
          zblk[i].dmin      = fs_f32_to_f16(1.0f);
          zblk[i].scales[4] = 1u;
          for (uint32_t j = 0u; j < 32u; ++j) zblk[i].qs[j] = 0x01u;
        }
      }
      const size_t         zsz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, zn, 256u, 0u);
      std::vector<uint8_t> zpacked(zsz);
      fs_priv_sme2_pack_weights_v1_args_t zpa{};
      zpa.struct_size = static_cast<uint32_t>(sizeof(zpa));
      zpa.abi_version = FS_PRIV_SME2_ABI_V1;
      zpa.src0        = zblk.data();
      zpa.src0_dtype  = FS_DTYPE_Q4_K;
      zpa.dst         = zpacked.data();
      zpa.dst_bytes   = zpacked.size();
      zpa.n_dim       = zn;
      zpa.k_dim       = 256u;
      CHECK(fs_priv_sme2_pack_weights_v1(&zpa) == FS_OK);

      std::vector<float> zx(256u, 0.0f), zy(zn, 1.0f);
      zx[0] = 1.0f;
      for (uint32_t j = 1u; j < 32u; ++j) zx[j] = 0.003f;
      fs_priv_sme2_gemv_packed_slice_v1_args_t zsa{};
      zsa.struct_size       = static_cast<uint32_t>(sizeof(zsa));
      zsa.abi_version       = FS_PRIV_SME2_ABI_V1;
      zsa.packed_src0       = zpacked.data();
      zsa.packed_src0_bytes = zpacked.size();
      zsa.src1              = zx.data();
      zsa.src1_dtype        = FS_DTYPE_F32;
      zsa.dst               = zy.data();
      zsa.dst_dtype         = FS_DTYPE_F32;
      zsa.n_dim             = zn;
      zsa.k_dim             = 256u;
      zsa.slice_idx         = 0u;
      zsa.slice_count       = 1u;
      CHECK(fs_priv_sme2_gemv_packed_slice_v1(&zsa) == FS_OK);
      for (uint32_t i = 0; i < zn; ++i) {
        CHECK(std::fabs(zy[i]) <= 1e-6f);
      }
    }
  }

  /* 5. Out-of-range F32 activations (> 65504) on packed Q4_0 fallback must not produce NaN. */
  {
    fs_block_q4_0_t blk{};
    blk.d = fs_f32_to_f16(1.0f);
    for (uint8_t& q : blk.qs) q = 0x88u; /* all nibbles == 8 -> weight == 0 */
    const size_t         osz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_0, 1u, 32u, 0u);
    std::vector<uint8_t> opacked(osz);
    fs_priv_sme2_pack_weights_v1_args_t opa{};
    opa.struct_size = static_cast<uint32_t>(sizeof(opa));
    opa.abi_version = FS_PRIV_SME2_ABI_V1;
    opa.src0        = &blk;
    opa.src0_dtype  = FS_DTYPE_Q4_0;
    opa.dst         = opacked.data();
    opa.dst_bytes   = opacked.size();
    opa.n_dim       = 1u;
    opa.k_dim       = 32u;
    CHECK(fs_priv_sme2_pack_weights_v1(&opa) == FS_OK);

    std::vector<float> ox(32u, 0.0f);
    ox[0]     = 70000.0f;
    float out = 1.0f;
    fs_priv_sme2_mul_mat_packed_v1_args_t oma{};
    oma.struct_size       = static_cast<uint32_t>(sizeof(oma));
    oma.abi_version       = FS_PRIV_SME2_ABI_V1;
    oma.packed_src0       = opacked.data();
    oma.packed_src0_bytes = opacked.size();
    oma.src1              = ox.data();
    oma.src1_dtype        = FS_DTYPE_F32;
    oma.dst               = &out;
    oma.dst_dtype         = FS_DTYPE_F32;
    oma.m_dim             = 1u;
    oma.n_dim             = 1u;
    oma.k_dim             = 32u;
    CHECK(fs_priv_sme2_mul_mat_packed_v1(&oma) == FS_OK);
    CHECK(std::isfinite(out) && out == 0.0f);
  }

  /* 6. Exact zero-weight cancellation for Q4_0 (qs=0x88) and Q6_K (q6=32 -> 0) across both
   * 64-col and general column branches of fs_priv_sme2_gemv_packed_slice_v1 (USDOT/SDOT/SMLAL). */
  for (uint32_t zn : {1u, 64u}) {
    /* Q4_0: d=1, all nibbles == 8 -> weight == 0 */
    std::vector<fs_block_q4_0_t> z40(zn);
    for (uint32_t i = 0; i < zn; ++i) {
      z40[i].d = fs_f32_to_f16(1.0f);
      for (uint8_t& q : z40[i].qs) q = 0x88u;
    }
    const size_t         sz40 = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_0, zn, 32u, 0u);
    std::vector<uint8_t> pk40(sz40);
    fs_priv_sme2_pack_weights_v1_args_t pa40{};
    pa40.struct_size = static_cast<uint32_t>(sizeof(pa40));
    pa40.abi_version = FS_PRIV_SME2_ABI_V1;
    pa40.src0        = z40.data();
    pa40.src0_dtype  = FS_DTYPE_Q4_0;
    pa40.dst         = pk40.data();
    pa40.dst_bytes   = pk40.size();
    pa40.n_dim       = zn;
    pa40.k_dim       = 32u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa40) == FS_OK);

    std::vector<float> zx40(32u, 0.003f), zy40(zn, 1.0f);
    zx40[0] = 1.0f;
    fs_priv_sme2_gemv_packed_slice_v1_args_t sa40{};
    sa40.struct_size       = static_cast<uint32_t>(sizeof(sa40));
    sa40.abi_version       = FS_PRIV_SME2_ABI_V1;
    sa40.packed_src0       = pk40.data();
    sa40.packed_src0_bytes = pk40.size();
    sa40.src1              = zx40.data();
    sa40.src1_dtype        = FS_DTYPE_F32;
    sa40.dst               = zy40.data();
    sa40.dst_dtype         = FS_DTYPE_F32;
    sa40.n_dim             = zn;
    sa40.k_dim             = 32u;
    sa40.slice_idx         = 0u;
    sa40.slice_count       = 1u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa40) == FS_OK);
    for (uint32_t i = 0; i < zn; ++i) {
      CHECK(std::isfinite(zy40[i]) && zy40[i] == 0.0f);
    }

    /* Q6_K: d=1, scales=1, ql=0, qh=0xaa (every 2-bit high part == 2 -> q6 == 32 -> q6-32 == 0) */
    std::vector<fs_block_q6_k_t> z6k(zn);
    std::memset(z6k.data(), 0, z6k.size() * sizeof(fs_block_q6_k_t));
    for (uint32_t i = 0; i < zn; ++i) {
      z6k[i].d = fs_f32_to_f16(1.0f);
      for (int8_t& sc : z6k[i].scales) sc = 1;
      for (uint8_t& h : z6k[i].qh) h = 0xaau;
    }
    const size_t         sz6k = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q6_K, zn, 256u, 0u);
    std::vector<uint8_t> pk6k(sz6k);
    fs_priv_sme2_pack_weights_v1_args_t pa6k{};
    pa6k.struct_size = static_cast<uint32_t>(sizeof(pa6k));
    pa6k.abi_version = FS_PRIV_SME2_ABI_V1;
    pa6k.src0        = z6k.data();
    pa6k.src0_dtype  = FS_DTYPE_Q6_K;
    pa6k.dst         = pk6k.data();
    pa6k.dst_bytes   = pk6k.size();
    pa6k.n_dim       = zn;
    pa6k.k_dim       = 256u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa6k) == FS_OK);

    std::vector<float> zx6k(256u, 0.003f), zy6k(zn, 1.0f);
    zx6k[0] = 1.0f;
    fs_priv_sme2_gemv_packed_slice_v1_args_t sa6k{};
    sa6k.struct_size       = static_cast<uint32_t>(sizeof(sa6k));
    sa6k.abi_version       = FS_PRIV_SME2_ABI_V1;
    sa6k.packed_src0       = pk6k.data();
    sa6k.packed_src0_bytes = pk6k.size();
    sa6k.src1              = zx6k.data();
    sa6k.src1_dtype        = FS_DTYPE_F32;
    sa6k.dst               = zy6k.data();
    sa6k.dst_dtype         = FS_DTYPE_F32;
    sa6k.n_dim             = zn;
    sa6k.k_dim             = 256u;
    sa6k.slice_idx         = 0u;
    sa6k.slice_count       = 1u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa6k) == FS_OK);
    for (uint32_t i = 0; i < zn; ++i) {
      CHECK(std::isfinite(zy6k[i]) && zy6k[i] == 0.0f);
    }
  }

  /* 7. Slice-count invariance (D7): uneven tail N=197 and slice_count > panels (1..16)
   * produce identical output across Q4_K, Q4_0, and Q6_K. */
  {
    rng sr{20261229u};
    for (fs_dtype_t wt : {FS_DTYPE_Q4_K, FS_DTYPE_Q4_0, FS_DTYPE_Q6_K}) {
      const uint32_t sn = 197u;
      const uint32_t sk = 256u;
      std::vector<uint8_t> raw(weight_bytes(wt, sn, sk));
      fill_weights(raw.data(), wt, sn, sk, &sr);
      const size_t         psz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, wt, sn, sk, 0u);
      std::vector<uint8_t> pk(psz);
      fs_priv_sme2_pack_weights_v1_args_t pa{};
      pa.struct_size = static_cast<uint32_t>(sizeof(pa));
      pa.abi_version = FS_PRIV_SME2_ABI_V1;
      pa.src0        = raw.data();
      pa.src0_dtype  = wt;
      pa.dst         = pk.data();
      pa.dst_bytes   = pk.size();
      pa.n_dim       = sn;
      pa.k_dim       = sk;
      CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

      std::vector<float> sx(sk), y_ref(sn, 0.0f);
      for (float& v : sx) v = sr.unit();
      fs_priv_sme2_gemv_packed_slice_v1_args_t sa{};
      sa.struct_size       = static_cast<uint32_t>(sizeof(sa));
      sa.abi_version       = FS_PRIV_SME2_ABI_V1;
      sa.packed_src0       = pk.data();
      sa.packed_src0_bytes = pk.size();
      sa.src1              = sx.data();
      sa.src1_dtype        = FS_DTYPE_F32;
      sa.dst               = y_ref.data();
      sa.dst_dtype         = FS_DTYPE_F32;
      sa.n_dim             = sn;
      sa.k_dim             = sk;
      sa.slice_idx         = 0u;
      sa.slice_count       = 1u;
      CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa) == FS_OK);

      for (uint32_t sc : {2u, 3u, 5u, 16u}) {
        std::vector<float> y_sc(sn, -999.0f);
        std::vector<std::thread> ths;
        ths.reserve(sc);
        std::atomic<int> err{0};
        for (uint32_t si = 0u; si < sc; ++si) {
          ths.emplace_back([&, si, sc]() {
            fs_priv_sme2_gemv_packed_slice_v1_args_t la = sa;
            la.dst         = y_sc.data();
            la.slice_idx   = si;
            la.slice_count = sc;
            if (fs_priv_sme2_gemv_packed_slice_v1(&la) != FS_OK) {
              err.fetch_add(1);
            }
          });
        }
        for (auto& th : ths) th.join();
        CHECK(err.load() == 0);
        for (uint32_t i = 0; i < sn; ++i) {
          CHECK(y_sc[i] == y_ref[i]);
        }
      }
    }
  }

  /* 8. Roundtable D2/D3/D4 exact-cancellation & scale-product overflow regressions:
   * - Q4_K exact zero-weight cancellation (q=3, d=1, m=-3, x0=127+2^-16) -> exact 0.0f
   * - Q4_K nonzero prior accumulator + zero-weight second block -> preserves prior acc bit-for-bit
   * - Q4_K m==0 with q_isum*dx overflowing FP32 (32 lanes = 2^125) -> exact 0.0f (no 0*Inf NaN)
   * - Q4_0 and Q6_K d*dx overflow (d=4096, x0=2^124) across 1, 16, 32, and 64 columns -> exact 0.0f */
  auto fill_q4k_zero_q3 = [](fs_block_q4_k_t& b) {
    std::memset(&b, 0, sizeof(b));
    b.d    = fs_f32_to_f16(1.0f);
    b.dmin = fs_f32_to_f16(1.0f);
    for (int i = 0; i < 4; ++i) b.scales[i] = 1u;      /* sc[0..3]=1 */
    for (int i = 4; i < 8; ++i) b.scales[i] = 3u;      /* m[0..3]=3 */
    for (int i = 8; i < 12; ++i) b.scales[i] = 0x31u;  /* sc[4..7]=1, m[4..7]=3 */
    for (uint8_t& q : b.qs) q = 0x33u;                 /* all nibbles q=3 -> 1*3 - 3 == 0 */
  };
  for (uint32_t zn : {1u, 64u}) {
    /* 8a. Q4_K D2 exact cancellation */
    std::vector<fs_block_q4_k_t> z4k(zn);
    for (uint32_t i = 0; i < zn; ++i) fill_q4k_zero_q3(z4k[i]);
    const size_t         sz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, zn, 256u, 0u);
    std::vector<uint8_t> pk(sz);
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version = FS_PRIV_SME2_ABI_V1;
    pa.src0        = z4k.data();
    pa.src0_dtype  = FS_DTYPE_Q4_K;
    pa.dst         = pk.data();
    pa.dst_bytes   = pk.size();
    pa.n_dim       = zn;
    pa.k_dim       = 256u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

    std::vector<float> x_d2(256u, 0.0f), y_d2(zn, 1.0f);
    x_d2[0] = 127.0f + std::ldexp(1.0f, -16);
    fs_priv_sme2_gemv_packed_slice_v1_args_t sa{};
    sa.struct_size       = static_cast<uint32_t>(sizeof(sa));
    sa.abi_version       = FS_PRIV_SME2_ABI_V1;
    sa.packed_src0       = pk.data();
    sa.packed_src0_bytes = pk.size();
    sa.src1              = x_d2.data();
    sa.src1_dtype        = FS_DTYPE_F32;
    sa.dst               = y_d2.data();
    sa.dst_dtype         = FS_DTYPE_F32;
    sa.n_dim             = zn;
    sa.k_dim             = 256u;
    sa.slice_idx         = 0u;
    sa.slice_count       = 1u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa) == FS_OK);
    for (uint32_t i = 0; i < zn; ++i) {
      CHECK(std::isfinite(y_d2[i]) && y_d2[i] == 0.0f);
    }

    /* 8b. Q4_K D3 nonzero prior accumulator preservation (K=512: block 0 nonzero, block 1 zero) */
    std::vector<fs_block_q4_k_t> b2(static_cast<size_t>(zn) * 2u);
    std::vector<fs_block_q4_k_t> b1(zn);
    for (uint32_t i = 0; i < zn; ++i) {
      std::memset(&b1[i], 0, sizeof(fs_block_q4_k_t));
      b1[i].d = fs_f32_to_f16(1.0f);
      for (int j = 0; j < 4; ++j) b1[i].scales[j] = 1u;
      for (int j = 8; j < 12; ++j) b1[i].scales[j] = 0x01u;
      for (uint8_t& q : b1[i].qs) q = 0x11u; /* w == 1.0 */
      b2[i * 2u + 0u] = b1[i];
      fill_q4k_zero_q3(b2[i * 2u + 1u]);
    }
    const size_t         sz1 = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, zn, 256u, 0u);
    const size_t         sz2 = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_K, zn, 512u, 0u);
    std::vector<uint8_t> pk1(sz1), pk2(sz2);
    pa.src0 = b1.data(); pa.dst = pk1.data(); pa.dst_bytes = pk1.size(); pa.k_dim = 256u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);
    pa.src0 = b2.data(); pa.dst = pk2.data(); pa.dst_bytes = pk2.size(); pa.k_dim = 512u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

    std::vector<float> x_1(256u, 0.25f), x_2(512u, 0.0f);
    for (size_t k = 0; k < 256u; ++k) x_2[k] = 0.25f;
    x_2[256u] = 127.0f + std::ldexp(1.0f, -16);
    std::vector<float> y_1(zn, 0.0f), y_2(zn, 0.0f);
    sa.packed_src0 = pk1.data(); sa.packed_src0_bytes = pk1.size(); sa.src1 = x_1.data(); sa.dst = y_1.data(); sa.k_dim = 256u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa) == FS_OK);
    sa.packed_src0 = pk2.data(); sa.packed_src0_bytes = pk2.size(); sa.src1 = x_2.data(); sa.dst = y_2.data(); sa.k_dim = 512u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa) == FS_OK);
    for (uint32_t i = 0; i < zn; ++i) {
      CHECK(std::isfinite(y_1[i]) && y_1[i] != 0.0f);
      CHECK(std::isfinite(y_2[i]) && y_2[i] == y_1[i]);
    }

    /* 8c. Q4_K D3 m==0 with q_isum * dx overflowing FP32 (32 lanes = 2^125 -> 2^130 > FLT_MAX) */
    std::vector<fs_block_q4_k_t> z4k_m0(zn);
    std::memset(z4k_m0.data(), 0, z4k_m0.size() * sizeof(fs_block_q4_k_t));
    for (uint32_t i = 0; i < zn; ++i) {
      z4k_m0[i].d = fs_f32_to_f16(1.0f);
      for (int j = 0; j < 4; ++j) z4k_m0[i].scales[j] = 1u;
      for (int j = 8; j < 12; ++j) z4k_m0[i].scales[j] = 0x01u;
      /* m==0, qs==0 -> weight == 0 */
    }
    pa.src0 = z4k_m0.data(); pa.dst = pk.data(); pa.dst_bytes = pk.size(); pa.k_dim = 256u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);
    std::vector<float> x_big(256u, 0.0f), y_big(zn, 1.0f);
    for (size_t k = 0; k < 32u; ++k) x_big[k] = std::ldexp(1.0f, 125);
    sa.packed_src0 = pk.data(); sa.packed_src0_bytes = pk.size(); sa.src1 = x_big.data(); sa.dst = y_big.data(); sa.k_dim = 256u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa) == FS_OK);
    for (uint32_t i = 0; i < zn; ++i) {
      CHECK(std::isfinite(y_big[i]) && y_big[i] == 0.0f);
    }
  }

  /* 8d. Q4_0 and Q6_K D4 scale-product overflow (d=4096, x0=2^124 -> d*dx > FLT_MAX)
   * covering 1, 16, 32, and 64 columns (both 16-col and 32/64-col kernel branches). */
  for (uint32_t zn : {1u, 16u, 32u, 64u}) {
    std::vector<fs_block_q4_0_t> z40(zn);
    for (uint32_t i = 0; i < zn; ++i) {
      z40[i].d = fs_f32_to_f16(4096.0f);
      for (uint8_t& q : z40[i].qs) q = 0x88u;
    }
    const size_t         sz40 = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q4_0, zn, 32u, 0u);
    std::vector<uint8_t> pk40(sz40);
    fs_priv_sme2_pack_weights_v1_args_t pa40{};
    pa40.struct_size = static_cast<uint32_t>(sizeof(pa40));
    pa40.abi_version = FS_PRIV_SME2_ABI_V1;
    pa40.src0        = z40.data();
    pa40.src0_dtype  = FS_DTYPE_Q4_0;
    pa40.dst         = pk40.data();
    pa40.dst_bytes   = pk40.size();
    pa40.n_dim       = zn;
    pa40.k_dim       = 32u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa40) == FS_OK);

    std::vector<float> x40(32u, 0.0f), y40(zn, 1.0f);
    x40[0] = std::ldexp(1.0f, 124);
    fs_priv_sme2_gemv_packed_slice_v1_args_t sa40{};
    sa40.struct_size       = static_cast<uint32_t>(sizeof(sa40));
    sa40.abi_version       = FS_PRIV_SME2_ABI_V1;
    sa40.packed_src0       = pk40.data();
    sa40.packed_src0_bytes = pk40.size();
    sa40.src1              = x40.data();
    sa40.src1_dtype        = FS_DTYPE_F32;
    sa40.dst               = y40.data();
    sa40.dst_dtype         = FS_DTYPE_F32;
    sa40.n_dim             = zn;
    sa40.k_dim             = 32u;
    sa40.slice_idx         = 0u;
    sa40.slice_count       = 1u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa40) == FS_OK);
    for (uint32_t i = 0; i < zn; ++i) {
      CHECK(std::isfinite(y40[i]) && y40[i] == 0.0f);
    }

    std::vector<fs_block_q6_k_t> z6k(zn);
    std::memset(z6k.data(), 0, z6k.size() * sizeof(fs_block_q6_k_t));
    for (uint32_t i = 0; i < zn; ++i) {
      /* d=8 <= 15 (pack F16 guard) and sc=127 -> d_s=1016; with x0=2^126, d_s*dx = 2^129 > FLT_MAX. */
      z6k[i].d = fs_f32_to_f16(8.0f);
      for (int8_t& sc : z6k[i].scales) sc = 127;
      for (uint8_t& h : z6k[i].qh) h = 0xaau;
    }
    const size_t         sz6k = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, FS_DTYPE_Q6_K, zn, 256u, 0u);
    std::vector<uint8_t> pk6k(sz6k);
    fs_priv_sme2_pack_weights_v1_args_t pa6k{};
    pa6k.struct_size = static_cast<uint32_t>(sizeof(pa6k));
    pa6k.abi_version = FS_PRIV_SME2_ABI_V1;
    pa6k.src0        = z6k.data();
    pa6k.src0_dtype  = FS_DTYPE_Q6_K;
    pa6k.dst         = pk6k.data();
    pa6k.dst_bytes   = pk6k.size();
    pa6k.n_dim       = zn;
    pa6k.k_dim       = 256u;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa6k) == FS_OK);

    std::vector<float> x6k(256u, 0.0f), y6k(zn, 1.0f);
    x6k[0] = std::ldexp(1.0f, 126);
    fs_priv_sme2_gemv_packed_slice_v1_args_t sa6k{};
    sa6k.struct_size       = static_cast<uint32_t>(sizeof(sa6k));
    sa6k.abi_version       = FS_PRIV_SME2_ABI_V1;
    sa6k.packed_src0       = pk6k.data();
    sa6k.packed_src0_bytes = pk6k.size();
    sa6k.src1              = x6k.data();
    sa6k.src1_dtype        = FS_DTYPE_F32;
    sa6k.dst               = y6k.data();
    sa6k.dst_dtype         = FS_DTYPE_F32;
    sa6k.n_dim             = zn;
    sa6k.k_dim             = 256u;
    sa6k.slice_idx         = 0u;
    sa6k.slice_count       = 1u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&sa6k) == FS_OK);
    for (uint32_t i = 0; i < zn; ++i) {
      CHECK(std::isfinite(y6k[i]) && y6k[i] == 0.0f);
    }
  }
}

/* Verifies zero-bloat compact panel sizing, fused compact GEMM vs standalone unpack+GEMM
 * bit-exact parity (Q4_0, Q4_K, Q6_K), and M=1 slice_count invariance across tail N. */
void test_compact_panel_unpack_and_slice_invariance() {
  const fs_sme2_caps& caps = fs_sme2_probe();
  if (!caps.usable || !caps.f16f32) {
    return;
  }
  const size_t svl   = fs_sme2_svl_bytes();
  const size_t lanes = svl / 4u;
  rng          r{0x6c0a5571u};

  struct DtypeSpec {
    fs_dtype_t dt;
    size_t     blk_elems;
    size_t     blk_bytes;
    size_t     compact_vecs;
    size_t     fmopa_vecs;
  };
  const DtypeSpec specs[] = {
      {FS_DTYPE_Q4_0, FS_QK8_0, sizeof(fs_block_q4_0_t), 18u, 18u},
      {FS_DTYPE_Q4_K, FS_QK_K, sizeof(fs_block_q4_k_t), 144u, 160u},
      {FS_DTYPE_Q6_K, FS_QK_K, sizeof(fs_block_q6_k_t), 210u, 288u},
  };

  for (const DtypeSpec& sp : specs) {
    /* 1. Zero-bloat packed size check: packed payload equals blocks * compact_vecs * svl. */
    const uint32_t n_exact = static_cast<uint32_t>(svl * 3u);
    const uint32_t k_exact = 512u;
    const size_t   sz      = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, sp.dt, n_exact,
                                                         k_exact, FS_PRIV_SME2_FLAG_FAST_F16);
    const size_t   expect  = 64u + 3u * (k_exact / sp.blk_elems) * sp.compact_vecs * svl;
    CHECK(sz == expect);

    /* 2. Fused compact GEMM == standalone unpack + GEMM (exact bit parity, resume=false/true). */
    const size_t m      = lanes + 5u;
    const size_t n      = svl - 7u; /* non-multiple tail cols */
    const size_t k      = 512u;
    const size_t blks   = k / sp.blk_elems;
    const size_t half_b = blks / 2u;

    guarded a(m * k * sizeof(float)), b(weight_bytes(sp.dt, n, k));
    guarded c_fused(m * n * sizeof(float)), c_split(m * n * sizeof(float));
    for (size_t i = 0; i < m * k; ++i) a.as<float>()[i] = r.unit();
    fill_weights(b.buf.host_ptr, sp.dt, n, k, &r);

    std::vector<uint8_t> a_pack((((m + lanes - 1u) / lanes) * (k / 4u) + 3u) * svl);
    std::vector<uint8_t> b_compact((half_b * sp.compact_vecs + 12u) * svl);
    std::vector<uint8_t> b_scratch((half_b * sp.fmopa_vecs + 4u) * svl);

    for (size_t seg = 0; seg < 2u; ++seg) {
      const size_t k_off = seg * (k / 2u);
      for (size_t rr = 0; rr < m; rr += lanes) {
        fs_sme2_pack_f32_to_f16_x1(a.as<float>() + rr * k + k_off, k * sizeof(float), k / 2u,
                                   std::min(lanes, m - rr),
                                   a_pack.data() + (rr / lanes) * (k / 4u) * svl);
      }
      const uint8_t* b_seg = b.as<uint8_t>() + seg * half_b * sp.blk_bytes;
      if (sp.dt == FS_DTYPE_Q4_0) {
        fs_sme2_pack_q4_0_f16(b_seg, blks * sp.blk_bytes, half_b * sp.blk_bytes, n, b_compact.data());
        fs_sme2_unpack_q4_0_f16_panel(half_b, b_compact.data(), b_scratch.data());
        fs_sme2_gemm_q4_0_f16(half_b, a_pack.data(), b_scratch.data(), c_split.as<float>(),
                              n * sizeof(float), m, n, seg != 0u);
        fs_sme2_gemm_q4_0_f16_compact(half_b, a_pack.data(), b_compact.data(), b_scratch.data(),
                                      c_fused.as<float>(), n * sizeof(float), m, n, seg != 0u);
      } else if (sp.dt == FS_DTYPE_Q4_K) {
        fs_sme2_pack_q4_k_f16(b_seg, blks * sp.blk_bytes, half_b * sp.blk_bytes, n, b_compact.data());
        fs_sme2_unpack_q4_k_f16_panel(half_b, b_compact.data(), b_scratch.data());
        fs_sme2_gemm_q4_k_f16(half_b, a_pack.data(), b_scratch.data(), c_split.as<float>(),
                              n * sizeof(float), m, n, seg != 0u);
        fs_sme2_gemm_q4_k_f16_compact(half_b, a_pack.data(), b_compact.data(), b_scratch.data(),
                                      c_fused.as<float>(), n * sizeof(float), m, n, seg != 0u);
      } else {
        fs_sme2_pack_q6_k_f16(b_seg, blks * sp.blk_bytes, half_b * sp.blk_bytes, n, b_compact.data());
        fs_sme2_unpack_q6_k_f16_panel(half_b, b_compact.data(), b_scratch.data());
        fs_sme2_gemm_q6_k_f16(half_b, a_pack.data(), b_scratch.data(), c_split.as<float>(),
                              n * sizeof(float), m, n, seg != 0u);
        fs_sme2_gemm_q6_k_f16_compact(half_b, a_pack.data(), b_compact.data(), b_scratch.data(),
                                      c_fused.as<float>(), n * sizeof(float), m, n, seg != 0u);
      }
    }
    CHECK(std::memcmp(c_fused.buf.host_ptr, c_split.buf.host_ptr, m * n * sizeof(float)) == 0);

    /* 2b. Multi-N-panel fused compact GEMM + batched A-packer across non-multiple N=2*svl+17. */
    {
      const uint32_t nm = static_cast<uint32_t>(2u * svl + 17u);
      const uint32_t km = 512u;
      const uint32_t mm = static_cast<uint32_t>(lanes + 9u);
      guarded        am(mm * km * sizeof(float)), wm(weight_bytes(sp.dt, nm, km));
      guarded        cm_fast(mm * nm * sizeof(float)), cm_ref(mm * nm * sizeof(float));
      for (size_t i = 0; i < static_cast<size_t>(mm) * km; ++i) am.as<float>()[i] = r.unit();
      fill_weights(wm.buf.host_ptr, sp.dt, nm, km, &r);
      const size_t psz_m = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, sp.dt, nm, km,
                                                       FS_PRIV_SME2_FLAG_FAST_F16);
      std::vector<uint8_t> pk_m(psz_m);
      fs_priv_sme2_pack_weights_v1_args_t pam{};
      pam.struct_size = static_cast<uint32_t>(sizeof(pam));
      pam.abi_version = FS_PRIV_SME2_ABI_V1;
      pam.flags       = FS_PRIV_SME2_FLAG_FAST_F16;
      pam.src0        = wm.buf.host_ptr;
      pam.src0_dtype  = sp.dt;
      pam.dst         = pk_m.data();
      pam.dst_bytes   = pk_m.size();
      pam.n_dim       = nm;
      pam.k_dim       = km;
      CHECK(fs_priv_sme2_pack_weights_v1(&pam) == FS_OK);

      fs_priv_sme2_mul_mat_packed_v1_args_t mma{};
      mma.struct_size       = static_cast<uint32_t>(sizeof(mma));
      mma.abi_version       = FS_PRIV_SME2_ABI_V1;
      mma.flags             = FS_PRIV_SME2_FLAG_FAST_F16;
      mma.packed_src0       = pk_m.data();
      mma.packed_src0_bytes = pk_m.size();
      mma.src1              = am.buf.host_ptr;
      mma.src1_dtype        = FS_DTYPE_F32;
      mma.src1_row_bytes    = static_cast<size_t>(km) * sizeof(float);
      mma.dst               = cm_fast.buf.host_ptr;
      mma.dst_dtype         = FS_DTYPE_F32;
      mma.dst_row_bytes     = static_cast<size_t>(nm) * sizeof(float);
      mma.m_dim             = mm;
      mma.n_dim             = nm;
      mma.k_dim             = km;
      CHECK(fs_priv_sme2_mul_mat_packed_v1(&mma) == FS_OK);

      double worst_mp = 0.0;
      for (uint32_t i = 0; i < mm; ++i) {
        for (uint32_t j = 0; j < nm; ++j) {
          double acc = 0.0;
          for (uint32_t xk = 0; xk < km; ++xk) {
            acc += static_cast<double>(am.as<float>()[i * km + xk]) *
                   weight_at(wm.buf.host_ptr, sp.dt, j, xk, km);
          }
          const double err = std::fabs(acc - cm_fast.as<float>()[i * nm + j]);
          worst_mp         = err > worst_mp || std::isnan(err) ? err : worst_mp;
        }
      }
      CHECK(worst_mp <= 1.5e-2);
    }

    /* 3. M=1 static slice-count invariance across non-panel-multiple N=205. */
    const uint32_t       ns = 205u;
    const uint32_t       ks = 512u;
    guarded              ws(weight_bytes(sp.dt, ns, ks));
    fill_weights(ws.buf.host_ptr, sp.dt, ns, ks, &r);
    const size_t         psz = fs_priv_sme2_packed_size_v1(FS_PRIV_SME2_ABI_V1, sp.dt, ns, ks,
                                                           FS_PRIV_SME2_FLAG_FAST_F16);
    std::vector<uint8_t> pk(psz);
    fs_priv_sme2_pack_weights_v1_args_t pa{};
    pa.struct_size = static_cast<uint32_t>(sizeof(pa));
    pa.abi_version = FS_PRIV_SME2_ABI_V1;
    pa.flags       = FS_PRIV_SME2_FLAG_FAST_F16;
    pa.src0        = ws.buf.host_ptr;
    pa.src0_dtype  = sp.dt;
    pa.dst         = pk.data();
    pa.dst_bytes   = pk.size();
    pa.n_dim       = ns;
    pa.k_dim       = ks;
    CHECK(fs_priv_sme2_pack_weights_v1(&pa) == FS_OK);

    std::vector<float> x(ks), y_ref(ns, 0.0f);
    for (float& xv : x) xv = r.unit();
    fs_priv_sme2_gemv_packed_slice_v1_args_t ga{};
    ga.struct_size       = static_cast<uint32_t>(sizeof(ga));
    ga.abi_version       = FS_PRIV_SME2_ABI_V1;
    ga.flags             = FS_PRIV_SME2_FLAG_FAST_F16;
    ga.packed_src0       = pk.data();
    ga.packed_src0_bytes = pk.size();
    ga.src1              = x.data();
    ga.src1_dtype        = FS_DTYPE_F32;
    ga.dst               = y_ref.data();
    ga.dst_dtype         = FS_DTYPE_F32;
    ga.n_dim             = ns;
    ga.k_dim             = ks;
    ga.slice_idx         = 0u;
    ga.slice_count       = 1u;
    CHECK(fs_priv_sme2_gemv_packed_slice_v1(&ga) == FS_OK);

    const uint32_t slice_counts[] = {2u, 4u, 7u, 8u};
    for (uint32_t sc : slice_counts) {
      std::vector<float> y_s(ns, -999.0f);
      ga.dst         = y_s.data();
      ga.slice_count = sc;
      for (uint32_t si = 0; si < sc; ++si) {
        ga.slice_idx = si;
        CHECK(fs_priv_sme2_gemv_packed_slice_v1(&ga) == FS_OK);
      }
      CHECK(std::memcmp(y_s.data(), y_ref.data(), ns * sizeof(float)) == 0);
    }
  }
}

} /* namespace */

int main() {
  test_probe();
  test_registration();
  test_gemm_sweep();
  test_pack_kernels();
  test_pack_int8();
  test_block_scales();
  test_q8_0_pack_kernel();
  test_q4_0_expand_kernel();
  test_q4_k_kernels();
  test_q4_f16_kernels();
  test_ggml_mul_mat_bridge();
  test_priv_sme2_packed_bridge();
  test_q6_k_and_gemv_slice();
  test_compact_panel_unpack_and_slice_invariance();
  test_f16_output_rounding();
  test_int8_extremes();
  test_edge_semantics();
  test_attention_ops();
  test_za_hygiene();
  test_zero_copy_handoff();
  test_concurrent_kernels();
  test_concurrent_graph_and_plugin_admission();
  if (g_fails != 0) {
    std::fprintf(stderr, "test_backend_sme2: %d of %llu checks FAILED\n", g_fails,
                 static_cast<unsigned long long>(g_checks));
    return 1;
  }
  std::printf("test_backend_sme2: %llu checks PASS (%s)\n",
              static_cast<unsigned long long>(g_checks),
              fs_sme2_probe().usable ? "SME2 kernels executed" : "reference fallback");
  return 0;
}
