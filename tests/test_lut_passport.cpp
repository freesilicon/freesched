/*
 * Golden-vector + multi-consumer equivalence + negative tests for the
 * LUT Layout Passport (freesilicon/freesched#20).
 *
 * Synthetic deterministic vectors only. Proves reference CPU, Volcanic
 * DOT8 emulation, and SME2 LUTI4/NEON fallback produce bit-identical
 * results on every golden vector, and that invalid/mismatched layouts
 * are rejected BEFORE payload activation with clean CPU fallback.
 */

#include "fs_lut_passport.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

bool is_4bit(uint32_t fmt) {
  return fmt == FS_LUT_QUANT_Q4_0 || fmt == FS_LUT_QUANT_Q4_K ||
         fmt == FS_LUT_QUANT_LUT4;
}

bool is_fp16_scale(uint32_t layout) {
  return layout == FS_LUT_SCALE_INLINE_FP16 ||
         layout == FS_LUT_SCALE_SEPARATED_FP16;
}

bool is_inline_scale(uint32_t layout) {
  return layout == FS_LUT_SCALE_INLINE_FP16 ||
         layout == FS_LUT_SCALE_INLINE_E8M0;
}

size_t align_up_test(size_t v, uint32_t align) {
  if (align <= 1u) return v;
  const size_t a = static_cast<size_t>(align);
  return (v + a - 1u) & ~(a - 1u);
}

uint32_t packed_bytes_test(uint32_t count, bool is4) {
  return is4 ? (count + 1u) / 2u : count;
}

float e8m0_to_f32(uint8_t b) {
  if (b == 0u) return 0.0f;
  return std::ldexp(1.0f, static_cast<int>(b) - 127);
}

struct GoldenCase {
  const char*          name;
  fs_lut_passport_t    desc;
  std::vector<uint16_t> fp16_scales; /* per block (FP16 layouts) */
  std::vector<uint8_t>   e8m0_scales; /* per block (E8M0 layouts) */
  std::vector<int32_t>   weights;     /* signed quantized ints, len = N */
  std::vector<int8_t>    acts;        /* activations, len = N */
};

uint32_t pack_order_nibble(const GoldenCase& gc, uint32_t pos,
                           const std::vector<int32_t>& seq) {
  (void)gc;
  return static_cast<uint32_t>(seq[pos] & 0xF);
}

std::vector<uint8_t> encode_payload(const GoldenCase& gc) {
  const uint32_t n = gc.desc.num_elements;
  const uint32_t bs = gc.desc.block_size;
  const bool is4 = is_4bit(gc.desc.quant_format);
  const uint32_t nblocks = (n + bs - 1u) / bs;
  std::vector<uint8_t> out;
  size_t total = 0u;
  if (fs_lut_payload_bytes(&gc.desc, &total) != FS_OK) {
    std::fprintf(stderr, "encode: payload_bytes failed for %s\n", gc.name);
    return out;
  }
  out.assign(total, 0u);

  auto write_scale = [&](size_t off, uint32_t block) {
    if (is_fp16_scale(gc.desc.scale_layout)) {
      const uint16_t raw = gc.fp16_scales[block];
      std::memcpy(out.data() + off, &raw, sizeof(raw));
    } else {
      out[off] = gc.e8m0_scales[block];
    }
  };

  auto pack_sequence = [&](const uint8_t* base, uint32_t count,
                           uint32_t order, const std::vector<int32_t>& seq) {
    if (!is4) {
      for (uint32_t k = 0u; k < count; ++k) {
        const_cast<uint8_t*>(base)[k] =
            static_cast<uint8_t>(seq[k] & 0xFF);
      }
      return;
    }
    uint8_t* dst = const_cast<uint8_t*>(base);
    if (order == FS_LUT_NIBBLE_LOW_FIRST) {
      for (uint32_t i = 0u; i < count; i += 2u) {
        const uint8_t lo = pack_order_nibble(gc, i, seq);
        const uint8_t hi =
            (i + 1u < count) ? pack_order_nibble(gc, i + 1u, seq) : 0u;
        dst[i / 2u] = static_cast<uint8_t>(lo | (hi << 4u));
      }
    } else if (order == FS_LUT_NIBBLE_HIGH_FIRST) {
      for (uint32_t i = 0u; i < count; i += 2u) {
        const uint8_t hi = pack_order_nibble(gc, i, seq);
        const uint8_t lo =
            (i + 1u < count) ? pack_order_nibble(gc, i + 1u, seq) : 0u;
        dst[i / 2u] = static_cast<uint8_t>(lo | (hi << 4u));
      }
    } else {
      const uint32_t num_even = (count + 1u) / 2u;
      const uint32_t even_bytes = (num_even + 1u) / 2u;
      for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t half = i / 2u;
        const uint32_t base_off = (i % 2u == 0u) ? 0u : even_bytes;
        const uint8_t nib = pack_order_nibble(gc, i, seq);
        uint8_t& byte = dst[base_off + half / 2u];
        if (half % 2u == 0u) {
          byte = static_cast<uint8_t>((byte & 0xF0u) | nib);
        } else {
          byte = static_cast<uint8_t>((byte & 0x0Fu) | (nib << 4u));
        }
      }
    }
  };

  if (is_inline_scale(gc.desc.scale_layout)) {
    size_t off = 0u;
    uint32_t elem = 0u;
    for (uint32_t b = 0u; b < nblocks; ++b) {
      const uint32_t count =
          std::min(bs, n - elem);
      write_scale(off, b);
      std::vector<int32_t> seq(gc.weights.begin() + elem,
                               gc.weights.begin() + elem + count);
      pack_sequence(out.data() + off + gc.desc.scale_element_bytes, count,
                    gc.desc.nibble_order, seq);
      off += gc.desc.scale_element_bytes + packed_bytes_test(count, is4);
      elem += count;
    }
  } else {
    pack_sequence(out.data(), n, gc.desc.nibble_order, gc.weights);
    const size_t data_bytes = is4 ? ((n + 1u) / 2u) : n;
    const size_t scale_off = align_up_test(
        align_up_test(data_bytes, gc.desc.data_align_bytes),
        gc.desc.scale_align_bytes);
    for (uint32_t b = 0u; b < nblocks; ++b) {
      write_scale(scale_off + static_cast<size_t>(b) *
                                  gc.desc.scale_element_bytes,
                  b);
    }
  }
  return out;
}

fs_lut_passport_t base_desc(uint32_t fmt, uint32_t nib, uint32_t scale,
                            uint32_t block, uint32_t n) {
  fs_lut_passport_t d;
  fs_lut_passport_default(&d);
  d.quant_format = fmt;
  d.nibble_order = nib;
  d.scale_layout = scale;
  d.block_size = block;
  d.num_elements = n;
  d.scale_element_bytes = is_fp16_scale(scale) ? 2u : 1u;
  return d;
}

bool run_case(const GoldenCase& gc, bool expect_volcanic,
              bool expect_sme2) {
  const fs_lut_passport_t& d = gc.desc;
  CHECK(fs_lut_passport_validate(&d) == FS_OK);
  std::vector<uint8_t> payload = encode_payload(gc);
  CHECK(!payload.empty());

  const uint32_t n = d.num_elements;
  const uint32_t nblocks = (n + d.block_size - 1u) / d.block_size;
  std::vector<float> scales(nblocks);
  for (uint32_t b = 0u; b < nblocks; ++b) {
    scales[b] = is_fp16_scale(d.scale_layout)
                    ? fs_f16_to_f32(gc.fp16_scales[b])
                    : e8m0_to_f32(gc.e8m0_scales[b]);
  }
  int32_t oracle_dot = 0;
  std::vector<float> oracle_deq(n);
  for (uint32_t i = 0u; i < n; ++i) {
    oracle_dot += gc.weights[i] * static_cast<int32_t>(gc.acts[i]);
    oracle_deq[i] =
        scales[i / d.block_size] * static_cast<float>(gc.weights[i]);
  }

  std::vector<float> dq_cpu(n, 0.0f), dq_v(n, 0.0f), dq_s(n, 0.0f);
  int32_t dot_cpu = 0, dot_v = 0, dot_s = 0;
  CHECK(fs_lut_cpu_dot(&d, payload.data(), payload.size(), gc.acts.data(),
                       &dot_cpu, dq_cpu.data()) == FS_OK);
  CHECK(dot_cpu == oracle_dot);
  CHECK(std::memcmp(dq_cpu.data(), oracle_deq.data(),
                    n * sizeof(float)) == 0);

  if (expect_volcanic) {
    CHECK(fs_lut_volcanic_dot8(&d, payload.data(), payload.size(),
                               gc.acts.data(), &dot_v, dq_v.data()) == FS_OK);
    CHECK(dot_v == oracle_dot);
    CHECK(std::memcmp(dq_v.data(), oracle_deq.data(),
                      n * sizeof(float)) == 0);
  } else {
    CHECK(fs_lut_volcanic_dot8(&d, payload.data(), payload.size(),
                               gc.acts.data(), &dot_v, dq_v.data()) ==
          FS_ERR_UNSUPPORTED);
  }
  if (expect_sme2) {
    CHECK(fs_lut_sme2_luti4_dot(&d, payload.data(), payload.size(),
                                gc.acts.data(), &dot_s, dq_s.data()) == FS_OK);
    CHECK(dot_s == oracle_dot);
    CHECK(std::memcmp(dq_s.data(), oracle_deq.data(),
                      n * sizeof(float)) == 0);
  } else {
    CHECK(fs_lut_sme2_luti4_dot(&d, payload.data(), payload.size(),
                                gc.acts.data(), &dot_s, dq_s.data()) ==
          FS_ERR_UNSUPPORTED ||
          fs_lut_sme2_luti4_dot(&d, payload.data(), payload.size(),
                                gc.acts.data(), &dot_s, dq_s.data()) ==
              FS_ERR_INVALID_ARG);
  }
  std::printf("[PASS] golden %s (dot=%d)\n", gc.name, oracle_dot);
  return true;
}

std::vector<int32_t> pattern_int4(uint32_t n) {
  std::vector<int32_t> w(n);
  for (uint32_t i = 0u; i < n; ++i) {
    w[i] = static_cast<int32_t>((i * 7u) % 15u) - 7;
  }
  return w;
}

std::vector<int8_t> pattern_act(uint32_t n) {
  std::vector<int8_t> a(n);
  for (uint32_t i = 0u; i < n; ++i) {
    a[i] = static_cast<int8_t>(static_cast<int32_t>((i * 5u) % 33u) - 16);
  }
  return a;
}

bool test_golden_vectors() {
  {
    GoldenCase gc;
    gc.name = "zero_scales";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 32u);
    gc.fp16_scales = {0x0000u};
    gc.weights = pattern_int4(32u);
    gc.weights[0] = -8;
    gc.weights[1] = 7;
    gc.acts = pattern_act(32u);
    CHECK(run_case(gc, true, true));
  }
  {
    GoldenCase gc;
    gc.name = "subnormal_negative_scales";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 16u, 32u);
    gc.fp16_scales = {0x0001u, 0xBC00u}; /* subnormal, -1.0 */
    gc.weights = pattern_int4(32u);
    gc.acts = pattern_act(32u);
    CHECK(run_case(gc, true, true));
  }
  {
    GoldenCase gc;
    gc.name = "int4_boundaries_high_first";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_HIGH_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 16u);
    gc.fp16_scales = {0x3C00u}; /* 1.0 */
    gc.weights = {-8, 7, -8, 7, -1, 0, 1, -8,
                  7, -7, 6, -6, 5, -5, 4, -4};
    gc.acts = {127, -128, 127, -128, 64, -64, 32, -32,
               16, -16, 8, -8, 4, -4, 2, -2};
    CHECK(run_case(gc, true, false)); /* SME2 rejects HIGH_FIRST */
  }
  {
    GoldenCase gc;
    gc.name = "int8_boundaries";
    gc.desc = base_desc(FS_LUT_QUANT_Q8_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 40u);
    gc.fp16_scales = {0x3C00u, 0x4000u}; /* 1.0, 2.0 */
    gc.weights.assign(40u, 0);
    for (uint32_t i = 0u; i < 40u; ++i) {
      gc.weights[i] = (i % 2u == 0u) ? -128 : 127;
    }
    gc.acts.assign(40u, 1);
    CHECK(run_case(gc, true, true));
  }
  {
    GoldenCase gc;
    gc.name = "odd_nibbles_31";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 31u);
    gc.fp16_scales = {0x3800u}; /* 0.5 */
    gc.weights = pattern_int4(31u);
    gc.acts = pattern_act(31u);
    CHECK(run_case(gc, true, true));
  }
  {
    GoldenCase gc;
    gc.name = "odd_nibbles_5";
    gc.desc = base_desc(FS_LUT_QUANT_LUT4, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 8u, 5u);
    gc.fp16_scales = {0x3400u}; /* 0.25 */
    gc.weights = {-8, 7, -1, 1, 0};
    gc.acts = {10, 20, 30, 40, 50};
    CHECK(run_case(gc, true, true));
  }
  {
    GoldenCase gc;
    gc.name = "split_plane_inline";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_SPLIT_PLANE,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 31u);
    gc.fp16_scales = {0x3C00u};
    gc.weights = pattern_int4(31u);
    gc.acts = pattern_act(31u);
    CHECK(run_case(gc, false, true)); /* Volcanic rejects split-plane */
  }
  {
    GoldenCase gc;
    gc.name = "split_plane_separated";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_SPLIT_PLANE,
                        FS_LUT_SCALE_SEPARATED_FP16, 32u, 25u);
    gc.fp16_scales = {0x3C00u};
    gc.weights = pattern_int4(25u);
    gc.acts = pattern_act(25u);
    CHECK(run_case(gc, false, true));
  }
  {
    GoldenCase gc;
    gc.name = "separated_low";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_SEPARATED_FP16, 32u, 33u);
    gc.fp16_scales = {0x3C00u, 0xBC00u};
    gc.weights = pattern_int4(33u);
    gc.acts = pattern_act(33u);
    CHECK(run_case(gc, false, true)); /* Volcanic: inline only */
  }
  {
    GoldenCase gc;
    gc.name = "e8m0_inline";
    gc.desc = base_desc(FS_LUT_QUANT_LUT4, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_E8M0, 16u, 24u);
    gc.e8m0_scales = {127u, 124u}; /* 1.0, 0.125 */
    gc.weights = pattern_int4(24u);
    gc.acts = pattern_act(24u);
    CHECK(run_case(gc, true, true));
  }
  {
    GoldenCase gc;
    gc.name = "e8m0_separated";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_SEPARATED_E8M0, 16u, 20u);
    gc.e8m0_scales = {130u, 0u}; /* 8.0, 0.0 */
    gc.weights = pattern_int4(20u);
    gc.acts = pattern_act(20u);
    CHECK(run_case(gc, false, true));
  }
  {
    GoldenCase gc;
    gc.name = "q4k_multiblock";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_K, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 256u, 300u);
    gc.fp16_scales = {0x2C00u, 0xBC00u};
    gc.weights = pattern_int4(300u);
    gc.acts = pattern_act(300u);
    CHECK(run_case(gc, true, true));
  }
  {
    GoldenCase gc;
    gc.name = "boundary_aligned_16";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 32u);
    gc.desc.data_align_bytes = 16u;
    gc.fp16_scales = {0x7BFFu}; /* FP16 max (large but finite) */
    gc.weights = pattern_int4(32u);
    gc.acts = pattern_act(32u);
    CHECK(run_case(gc, true, true));
  }
  {
    GoldenCase gc;
    gc.name = "aligned_128_hvx";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 32u);
    gc.desc.data_align_bytes = 128u;
    gc.desc.scale_align_bytes = 128u;
    gc.fp16_scales = {0x3C00u};
    gc.weights = pattern_int4(32u);
    gc.acts = pattern_act(32u);
    /* Encode with a 128-aligned buffer and prove HVX negotiation accepts. */
    std::vector<uint8_t> tmp = encode_payload(gc);
    const size_t alloc = (tmp.size() + 128u + 127u) & ~static_cast<size_t>(127u);
    uint8_t* mem = static_cast<uint8_t*>(std::aligned_alloc(128u, alloc));
    CHECK(mem != nullptr);
    std::memcpy(mem, tmp.data(), tmp.size());
    CHECK((reinterpret_cast<uintptr_t>(mem) % 128u) == 0u);
    fs_lut_consumer_req_t hvx;
    fs_lut_consumer_req_hvx(&hvx);
    fs_lut_negotiation_t neg;
    CHECK(fs_lut_passport_negotiate(&gc.desc, &hvx, &neg) == FS_OK);
    CHECK(neg.decision == FS_LUT_DECISION_ACCEPT);
    int32_t dot = 0;
    CHECK(fs_lut_cpu_dot(&gc.desc, mem, tmp.size(), gc.acts.data(), &dot,
                         nullptr) == FS_OK);
    std::free(mem);
    std::printf("[PASS] golden %s (dot=%d)\n", gc.name, dot);
  }
  std::printf("[PASS] test_golden_vectors\n");
  return true;
}

bool test_negotiation() {
  fs_lut_passport_t d;
  CHECK(fs_lut_passport_default(&d) == FS_OK);
  CHECK(fs_lut_passport_validate(&d) == FS_OK);

  fs_lut_consumer_req_t cpu, volc, sme, hvx;
  fs_lut_consumer_req_cpu(&cpu);
  fs_lut_consumer_req_volcanic(&volc);
  fs_lut_consumer_req_sme2(&sme);
  fs_lut_consumer_req_hvx(&hvx);
  fs_lut_negotiation_t neg;

  CHECK(fs_lut_passport_negotiate(&d, &cpu, &neg) == FS_OK);
  CHECK(neg.decision == FS_LUT_DECISION_ACCEPT);
  CHECK(fs_lut_passport_negotiate(&d, &volc, &neg) == FS_OK);
  CHECK(neg.decision == FS_LUT_DECISION_ACCEPT);
  CHECK(fs_lut_passport_negotiate(&d, &sme, &neg) == FS_OK);
  CHECK(neg.decision == FS_LUT_DECISION_ACCEPT);
  /* HVX needs 128B: baseline 16B must fall back. */
  CHECK(fs_lut_passport_negotiate(&d, &hvx, &neg) == FS_OK);
  CHECK(neg.decision == FS_LUT_DECISION_FALLBACK_CPU);
  CHECK(neg.reason == FS_LUT_REASON_ALIGNMENT_MISMATCH);

  /* Changed scale layout: separated descriptor vs Volcanic (inline-only). */
  d.scale_layout = FS_LUT_SCALE_SEPARATED_FP16;
  CHECK(fs_lut_passport_negotiate(&d, &volc, &neg) == FS_OK);
  CHECK(neg.decision == FS_LUT_DECISION_FALLBACK_CPU);

  /* Changed nibble order: high-first vs SME2 (low/split only). */
  d.scale_layout = FS_LUT_SCALE_INLINE_FP16;
  d.nibble_order = FS_LUT_NIBBLE_HIGH_FIRST;
  CHECK(fs_lut_passport_negotiate(&d, &sme, &neg) == FS_OK);
  CHECK(neg.decision == FS_LUT_DECISION_FALLBACK_CPU);

  /* Changed rounding: exact-match requirement mismatches. */
  fs_lut_passport_default(&d);
  cpu = fs_lut_consumer_req_t{};
  fs_lut_consumer_req_cpu(&cpu);
  cpu.rounding_mode = FS_LUT_ROUND_TRUNCATE;
  CHECK(fs_lut_passport_negotiate(&d, &cpu, &neg) == FS_OK);
  CHECK(neg.decision == FS_LUT_DECISION_FALLBACK_CPU);
  CHECK(neg.reason == FS_LUT_REASON_ROUNDING_MISMATCH);

  std::printf("[PASS] test_negotiation\n");
  return true;
}

bool test_negative() {
  fs_lut_passport_t d;
  CHECK(fs_lut_passport_default(&d) == FS_OK);
  fs_lut_consumer_req_t cpu;
  fs_lut_consumer_req_cpu(&cpu);
  fs_lut_negotiation_t neg;

  /* Unknown version. */
  {
    fs_lut_passport_t bad = d;
    bad.version = 999u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    CHECK(fs_lut_passport_negotiate(&bad, &cpu, &neg) == FS_ERR_INVALID_ARG);
    std::vector<uint8_t> p(64u, 0u);
    std::vector<int8_t> a(32u, 1);
    int32_t dot = 0;
    CHECK(fs_lut_cpu_dot(&bad, p.data(), p.size(), a.data(), &dot,
                         nullptr) == FS_ERR_INVALID_ARG);
    CHECK(fs_lut_dot_with_fallback(&bad, &cpu, p.data(), p.size(), a.data(),
                                   &dot, nullptr, nullptr) ==
          FS_ERR_INVALID_ARG);
  }
  /* Unknown rounding. */
  {
    fs_lut_passport_t bad = d;
    bad.rounding_mode = 99u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
  }
  /* Unknown quant / nibble / scale enums. */
  {
    fs_lut_passport_t bad = d;
    bad.quant_format = 42u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    bad = d;
    bad.nibble_order = 42u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    bad = d;
    bad.scale_layout = 42u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
  }
  /* Invalid alignments. */
  {
    fs_lut_passport_t bad = d;
    bad.data_align_bytes = 3u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    bad = d;
    bad.data_align_bytes = 0u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    bad = d;
    bad.scale_align_bytes = 7u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    bad = d;
    bad.row_stride_bytes = 6u; /* not a multiple of 16 */
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    bad = d;
    bad.block_size = 24u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    bad = d;
    bad.scale_element_bytes = 1u; /* FP16 layout needs 2 */
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
    bad = d;
    bad.reserved[0] = 1u;
    CHECK(fs_lut_passport_validate(&bad) == FS_ERR_INVALID_ARG);
  }
  /* Misaligned payload pointer + truncated payload + NaN scale. */
  {
    GoldenCase gc;
    gc.name = "neg";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_LOW_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 32u);
    gc.fp16_scales = {0x3C00u};
    gc.weights = pattern_int4(32u);
    gc.acts = pattern_act(32u);
    std::vector<uint8_t> payload = encode_payload(gc);
    std::vector<uint8_t> padded(payload.size() + 1u, 0u);
    std::memcpy(padded.data() + 1, payload.data(), payload.size());
    int32_t dot = 0;
    /* Offset by 1 (16B-aligned base assumed); must reject BEFORE decode.
     * aligned_alloc base in practice: use a fresh aligned buffer. */
    std::vector<uint8_t> aligned(payload.size() + 16u, 0u);
    uint8_t* base_ptr = nullptr;
    for (size_t i = 0u; i < 16u; ++i) {
      if ((reinterpret_cast<uintptr_t>(aligned.data() + i) % 16u) == 0u) {
        base_ptr = aligned.data() + i;
        break;
      }
    }
    CHECK(base_ptr != nullptr);
    std::memcpy(base_ptr, payload.data(), payload.size());
    CHECK(fs_lut_cpu_dot(&gc.desc, base_ptr, payload.size(), gc.acts.data(),
                         &dot, nullptr) == FS_OK);
    CHECK(fs_lut_cpu_dot(&gc.desc, base_ptr + 1, payload.size() - 1u,
                         gc.acts.data(), &dot, nullptr) ==
          FS_ERR_INVALID_ARG);
    CHECK(fs_lut_cpu_dot(&gc.desc, base_ptr, payload.size() - 1u,
                         gc.acts.data(), &dot, nullptr) ==
          FS_ERR_INVALID_ARG);
    /* NaN scale must be rejected before activation. */
    uint16_t nan = 0x7E00u;
    std::memcpy(base_ptr, &nan, sizeof(nan));
    CHECK(fs_lut_cpu_dot(&gc.desc, base_ptr, payload.size(), gc.acts.data(),
                         &dot, nullptr) == FS_ERR_INVALID_ARG);
  }
  /* Dispatch falls back cleanly to the CPU/default path on mismatch. */
  {
    GoldenCase gc;
    gc.name = "fallback";
    gc.desc = base_desc(FS_LUT_QUANT_Q4_0, FS_LUT_NIBBLE_HIGH_FIRST,
                        FS_LUT_SCALE_INLINE_FP16, 32u, 32u);
    gc.fp16_scales = {0x3C00u};
    gc.weights = pattern_int4(32u);
    gc.acts = pattern_act(32u);
    std::vector<uint8_t> payload = encode_payload(gc);
    /* Align the payload for the 16B requirement. */
    std::vector<uint8_t> buf(payload.size() + 16u, 0u);
    uint8_t* base_ptr = nullptr;
    for (size_t i = 0u; i < 16u; ++i) {
      if ((reinterpret_cast<uintptr_t>(buf.data() + i) % 16u) == 0u) {
        base_ptr = buf.data() + i;
        break;
      }
    }
    CHECK(base_ptr != nullptr);
    std::memcpy(base_ptr, payload.data(), payload.size());
    int32_t dot = 0;
    uint32_t used = 0u;
    fs_lut_consumer_req_t sme;
    fs_lut_consumer_req_sme2(&sme);
    /* HIGH_FIRST is unsupported by SME2: dispatch must use CPU/default. */
    CHECK(fs_lut_dot_with_fallback(&gc.desc, &sme, base_ptr, payload.size(),
                                   gc.acts.data(), &dot, nullptr, &used) ==
          FS_OK);
    CHECK(used == FS_LUT_CONSUMER_CPU_DEFAULT);
    int32_t oracle = 0;
    for (uint32_t i = 0u; i < 32u; ++i) {
      oracle += gc.weights[i] * static_cast<int32_t>(gc.acts[i]);
    }
    CHECK(dot == oracle);
    /* Supported layout must actually run on the named consumer. */
    gc.desc.nibble_order = FS_LUT_NIBBLE_LOW_FIRST;
    std::vector<uint8_t> payload2 = encode_payload(gc);
    std::memcpy(base_ptr, payload2.data(), payload2.size());
    CHECK(fs_lut_dot_with_fallback(&gc.desc, &sme, base_ptr, payload2.size(),
                                   gc.acts.data(), &dot, nullptr, &used) ==
          FS_OK);
    CHECK(used == FS_LUT_CONSUMER_SME2_LUTI4);
    CHECK(dot == oracle);
  }
  std::printf("[PASS] test_negative\n");
  return true;
}

bool test_rounding() {
  int32_t q = 0;
  CHECK(fs_lut_quantize_float(2.5f, 1.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_RNE, &q) == FS_OK);
  CHECK(q == 2);
  CHECK(fs_lut_quantize_float(3.5f, 1.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_RNE, &q) == FS_OK);
  CHECK(q == 4);
  CHECK(fs_lut_quantize_float(-2.5f, 1.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_RNE, &q) == FS_OK);
  CHECK(q == -2);
  CHECK(fs_lut_quantize_float(2.5f, 1.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_HALF_AWAY, &q) == FS_OK);
  CHECK(q == 3);
  CHECK(fs_lut_quantize_float(-2.5f, 1.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_HALF_AWAY, &q) == FS_OK);
  CHECK(q == -3);
  CHECK(fs_lut_quantize_float(2.9f, 1.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_TRUNCATE, &q) == FS_OK);
  CHECK(q == 2);
  CHECK(fs_lut_quantize_float(-2.9f, 1.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_TRUNCATE, &q) == FS_OK);
  CHECK(q == -2);
  /* Clamp + zero-scale rejection. */
  CHECK(fs_lut_quantize_float(100.0f, 1.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_RNE, &q) == FS_OK);
  CHECK(q == 7);
  CHECK(fs_lut_quantize_float(-200.0f, 1.0f, FS_LUT_QUANT_Q8_0,
                              FS_LUT_ROUND_RNE, &q) == FS_OK);
  CHECK(q == -128);
  CHECK(fs_lut_quantize_float(1.0f, 0.0f, FS_LUT_QUANT_Q4_0,
                              FS_LUT_ROUND_RNE, &q) == FS_ERR_INVALID_ARG);
  CHECK(fs_lut_quantize_float(1.0f, 1.0f, FS_LUT_QUANT_Q4_0, 99u, &q) ==
        FS_ERR_INVALID_ARG);
  std::printf("[PASS] test_rounding\n");
  return true;
}

bool test_probe() {
  const int avail = fs_lut_sme2_available();
  const uint32_t vl = fs_lut_sme2_vector_bytes();
  CHECK(avail == 0 || avail == 1);
  CHECK(vl != 0u);
  std::printf("SME2 available=%d vector_bytes=%u\n", avail, vl);
  std::printf("[PASS] test_probe\n");
  return true;
}

} /* namespace */

int main() {
  if (!test_probe()) return 1;
  if (!test_golden_vectors()) return 1;
  if (!test_negotiation()) return 1;
  if (!test_negative()) return 1;
  if (!test_rounding()) return 1;
  std::printf("All LUT Layout Passport tests passed.\n");
  return 0;
}
