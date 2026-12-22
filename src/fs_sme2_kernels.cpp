/*
 * freesched SME2 capability probe and streaming-mode ZA micro-kernels.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * Kernels are extended inline assembly that raise the ISA only for their own
 * statement, so this TU builds with the library's baseline flags and the
 * compiler can never emit SVE/SME outside a runtime-checked kernel.
 *
 * Each kernel is a private-ZA region: SMSTART (which zeroes the vector state)
 * -> ZERO {za} -> work -> SMSTOP. SMSTOP clears PSTATE.SM and PSTATE.ZA, so no
 * ZA contents outlive the call.
 */
#include "fs_sme2_kernels.h"

#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#elif defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace {

#if defined(__aarch64__) && defined(__linux__)
/* Linux arm64 uapi asm/hwcap.h AT_HWCAP2 bits, spelled out for older sysroots. */
constexpr unsigned long kHwcap2Sme       = 1UL << 23;
constexpr unsigned long kHwcap2SmeI16I64 = 1UL << 24;
constexpr unsigned long kHwcap2SmeI8I32  = 1UL << 26;
constexpr unsigned long kHwcap2SmeF32F32 = 1UL << 29;
constexpr unsigned long kHwcap2Sme2      = 1UL << 37;
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#elif defined(__aarch64__) && defined(__APPLE__)
bool sysctl_flag(const char* name) {
  int    value = 0;
  size_t len   = sizeof(value);
  return sysctlbyname(name, &value, &len, nullptr, 0) == 0 && value != 0;
}
#endif

fs_sme2_caps detect_caps(void) {
  fs_sme2_caps caps = {};
  caps.compiled     = FS_SME2_KERNELS_COMPILED != 0;
#if defined(__aarch64__) && defined(__linux__)
  const unsigned long hwcap2 = getauxval(AT_HWCAP2);
  caps.sme                   = (hwcap2 & kHwcap2Sme) != 0UL;
  caps.sme2                  = (hwcap2 & kHwcap2Sme2) != 0UL;
  caps.f32f32                = (hwcap2 & kHwcap2SmeF32F32) != 0UL;
  caps.i8i32                 = (hwcap2 & kHwcap2SmeI8I32) != 0UL;
  caps.i16i64                = (hwcap2 & kHwcap2SmeI16I64) != 0UL;
#elif defined(__aarch64__) && defined(__APPLE__)
  caps.sme    = sysctl_flag("hw.optional.arm.FEAT_SME");
  caps.sme2   = sysctl_flag("hw.optional.arm.FEAT_SME2");
  caps.f32f32 = sysctl_flag("hw.optional.arm.SME_F32F32");
  caps.i8i32  = sysctl_flag("hw.optional.arm.SME_I8I32");
  caps.i16i64 = sysctl_flag("hw.optional.arm.FEAT_SME_I16I64");
#endif
  caps.usable = caps.compiled && caps.sme && caps.sme2 && caps.f32f32 && caps.i8i32;
  return caps;
}

} /* namespace */

const fs_sme2_caps& fs_sme2_probe(void) {
  static const fs_sme2_caps caps = detect_caps();
  return caps;
}

#if FS_SME2_KERNELS_COMPILED

#define FS_SME2_ASM ".arch_extension sme2\n\t"

/* SMSTART/SMSTOP zero every Z/P register; v8-v15 keep the AAPCS64 d8-d15 promise. */
#define FS_SME2_CLOBBERS                                                                    \
  "x8", "x9", "x10", "x11", "x12", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",    \
      "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",    \
      "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "p0",    \
      "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13",     \
      "p14", "p15", "cc", "memory"

bool fs_sme2_thread_ready(void) {
  uint64_t svcr   = 0u;
  uint64_t tpidr2 = 0u;
  __asm__ volatile(FS_SME2_ASM
                   "mrs %[svcr], SVCR\n\t"
                   "mrs %[tpidr2], TPIDR2_EL0\n\t"
                   : [svcr] "=r"(svcr), [tpidr2] "=r"(tpidr2));
  return (svcr & 3u) == 0u && tpidr2 == 0u;
}

size_t fs_sme2_svl_bytes(void) {
  uint64_t svl = 0u;
  __asm__ volatile(FS_SME2_ASM "rdsvl %[svl], #1\n\t" : [svl] "=r"(svl));
  return static_cast<size_t>(svl);
}

void fs_sme2_transpose_words(const void* src, size_t src_stride, size_t src_row_bytes,
                             size_t rows, void* dst, size_t dst_stride) {
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.s\n\t"
      "mov     x8, #0\n\t"
      "1:\n\t"
      "whilelt p1.b, x8, %[nbytes]\n\t"
      "b.eq    4f\n\t"
      "zero    {za0.s}\n\t"
      "add     x9, %[src], x8\n\t"
      "mov     x12, #0\n\t"
      "2:\n\t"
      "ld1b    {z0.b}, p1/z, [x9]\n\t"
      "mova    za0h.s[w12, 0], p0/m, z0.s\n\t"
      "add     x9, x9, %[sstride]\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, %[rows]\n\t"
      "b.lo    2b\n\t"
      /* Columns in this block: min(SVL/4, ceil(remaining bytes / 4)). */
      "sub     x10, %[nbytes], x8\n\t"
      "add     x10, x10, #3\n\t"
      "lsr     x10, x10, #2\n\t"
      "cntw    x11\n\t"
      "cmp     x10, x11\n\t"
      "csel    x10, x10, x11, lo\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "st1w    {za0v.s[w12, 0]}, p0, [%[dst]]\n\t"
      "add     %[dst], %[dst], %[dstride]\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, x10\n\t"
      "b.lo    3b\n\t"
      "incb    x8\n\t"
      "b       1b\n\t"
      "4:\n\t"
      "smstop\n\t"
      : [dst] "+&r"(dst)
      : [src] "r"(src), [sstride] "r"(src_stride), [nbytes] "r"(src_row_bytes), [rows] "r"(rows),
        [dstride] "r"(dst_stride)
      : FS_SME2_CLOBBERS);
}

void fs_sme2_transpose_q8_0(const void* src, size_t src_stride, size_t blocks, size_t rows,
                            float* dst, size_t dst_stride) {
  if (blocks == 0u || rows == 0u) {
    return;
  }
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.s\n\t"
      /* x8: byte offset of the next q within the 34-byte block; x11: min(SVL/4, 32). */
      "mov     x10, #34\n\t"
      "mov     x11, #32\n\t"
      "cntw    x9\n\t"
      "cmp     x9, x11\n\t"
      "csel    x11, x9, x11, lo\n\t"
      "1:\n\t"
      "mov     x8, #2\n\t"
      "2:\n\t"
      "whilelo p1.s, x8, x10\n\t"
      "zero    {za0.s}\n\t"
      "mov     x9, %[src]\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "ld1rh   {z1.s}, p0/z, [x9]\n\t"
      "ld1sb   {z0.s}, p1/z, [x9, x8]\n\t"
      "fcvt    z1.s, p0/m, z1.h\n\t"
      "scvtf   z0.s, p0/m, z0.s\n\t"
      "fmul    z0.s, z0.s, z1.s\n\t"
      "mova    za0h.s[w12, 0], p0/m, z0.s\n\t"
      "add     x9, x9, %[sstride]\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, %[rows]\n\t"
      "b.lo    3b\n\t"
      "mov     x12, #0\n\t"
      "4:\n\t"
      "st1w    {za0v.s[w12, 0]}, p0, [%[dst]]\n\t"
      "add     %[dst], %[dst], %[dstride]\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, x11\n\t"
      "b.lo    4b\n\t"
      "add     x8, x8, x11\n\t"
      "cmp     x8, x10\n\t"
      "b.lo    2b\n\t"
      "add     %[src], %[src], #34\n\t"
      "subs    %[blocks], %[blocks], #1\n\t"
      "b.ne    1b\n\t"
      "smstop\n\t"
      : [src] "+&r"(src), [blocks] "+&r"(blocks), [dst] "+&r"(dst)
      : [sstride] "r"(src_stride), [rows] "r"(rows), [dstride] "r"(dst_stride)
      : FS_SME2_CLOBBERS);
}

void fs_sme2_fmopa_tile(size_t k, const float* a, const float* b, float* out, size_t out_stride,
                        size_t rows, size_t cols) {
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.s\n\t"
      "ptrue   pn8.s\n\t"
      "whilelt pn9.s, xzr, %[cols], vlx4\n\t"
      "zero    {za}\n\t"
      "cbz     %[k], 2f\n\t"
      "1:\n\t"
      "ld1w    {z0.s}, p0/z, [%[a]]\n\t"
      "ld1w    {z4.s-z7.s}, pn8/z, [%[b]]\n\t"
      "fmopa   za0.s, p0/m, p0/m, z0.s, z4.s\n\t"
      "fmopa   za1.s, p0/m, p0/m, z0.s, z5.s\n\t"
      "fmopa   za2.s, p0/m, p0/m, z0.s, z6.s\n\t"
      "fmopa   za3.s, p0/m, p0/m, z0.s, z7.s\n\t"
      "addvl   %[a], %[a], #1\n\t"
      "addvl   %[b], %[b], #4\n\t"
      "subs    %[k], %[k], #1\n\t"
      "b.ne    1b\n\t"
      "2:\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "mova    z0.s, p0/m, za0h.s[w12, 0]\n\t"
      "mova    z1.s, p0/m, za1h.s[w12, 0]\n\t"
      "mova    z2.s, p0/m, za2h.s[w12, 0]\n\t"
      "mova    z3.s, p0/m, za3h.s[w12, 0]\n\t"
      "st1w    {z0.s-z3.s}, pn9, [%[out]]\n\t"
      "add     %[out], %[out], %[ostride]\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, %[rows]\n\t"
      "b.lo    3b\n\t"
      "smstop\n\t"
      : [k] "+&r"(k), [a] "+&r"(a), [b] "+&r"(b), [out] "+&r"(out)
      : [ostride] "r"(out_stride), [rows] "r"(rows), [cols] "r"(cols)
      : FS_SME2_CLOBBERS);
}

/* One 4-way INT8 outer-product step: four row panels (z0-z3) x one column panel (z4). */
#define FS_SME2_SMOPA_STEP                     \
  "ld1b    {z0.b-z3.b}, pn8/z, [%[a]]\n\t"     \
  "ld1b    {z4.b}, p0/z, [%[b]]\n\t"           \
  "smopa   za0.s, p0/m, p0/m, z0.b, z4.b\n\t"  \
  "smopa   za1.s, p0/m, p0/m, z1.b, z4.b\n\t"  \
  "smopa   za2.s, p0/m, p0/m, z2.b, z4.b\n\t"  \
  "smopa   za3.s, p0/m, p0/m, z3.b, z4.b\n\t"  \
  "addvl   %[a], %[a], #4\n\t"                 \
  "addvl   %[b], %[b], #1\n\t"

#define FS_SME2_READ_ROW                       \
  "mova    z0.s, p0/m, za0h.s[w12, 0]\n\t"     \
  "mova    z1.s, p0/m, za1h.s[w12, 0]\n\t"     \
  "mova    z2.s, p0/m, za2h.s[w12, 0]\n\t"     \
  "mova    z3.s, p0/m, za3h.s[w12, 0]\n\t"

void fs_sme2_smopa_tile_i32(size_t words, const int8_t* a, const int8_t* b, int32_t* out,
                            size_t tile_rows) {
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "zero    {za}\n\t"
      "cbz     %[words], 2f\n\t"
      "1:\n\t" FS_SME2_SMOPA_STEP
      "subs    %[words], %[words], #1\n\t"
      "b.ne    1b\n\t"
      "2:\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t" FS_SME2_READ_ROW
      "st1w    {z0.s-z3.s}, pn8, [%[out]]\n\t"
      "addvl   %[out], %[out], #4\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, %[rows]\n\t"
      "b.lo    3b\n\t"
      "smstop\n\t"
      : [words] "+&r"(words), [a] "+&r"(a), [b] "+&r"(b), [out] "+&r"(out)
      : [rows] "r"(tile_rows)
      : FS_SME2_CLOBBERS);
}

void fs_sme2_smopa_tile_scaled(size_t blocks, size_t block_words, const int8_t* a,
                               const int8_t* b, const float* scale, float* acc,
                               size_t tile_rows) {
  if (blocks == 0u || block_words == 0u) {
    return;
  }
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "1:\n\t"
      "zero    {za}\n\t"
      "mov     x8, %[words]\n\t"
      "2:\n\t" FS_SME2_SMOPA_STEP
      "subs    x8, x8, #1\n\t"
      "b.ne    2b\n\t"
      "ld1w    {z5.s}, p0/z, [%[scale]]\n\t"
      "addvl   %[scale], %[scale], #1\n\t"
      "mov     x9, %[acc]\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t" FS_SME2_READ_ROW
      "scvtf   {z0.s-z3.s}, {z0.s-z3.s}\n\t"
      "ld1w    {z8.s-z11.s}, pn8/z, [x9]\n\t"
      "fmla    z8.s, p0/m, z0.s, z5.s\n\t"
      "fmla    z9.s, p0/m, z1.s, z5.s\n\t"
      "fmla    z10.s, p0/m, z2.s, z5.s\n\t"
      "fmla    z11.s, p0/m, z3.s, z5.s\n\t"
      "st1w    {z8.s-z11.s}, pn8, [x9]\n\t"
      "addvl   x9, x9, #4\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, %[rows]\n\t"
      "b.lo    3b\n\t"
      "subs    %[blocks], %[blocks], #1\n\t"
      "b.ne    1b\n\t"
      "smstop\n\t"
      : [blocks] "+&r"(blocks), [a] "+&r"(a), [b] "+&r"(b), [scale] "+&r"(scale)
      : [words] "r"(block_words), [acc] "r"(acc), [rows] "r"(tile_rows)
      : FS_SME2_CLOBBERS);
}

#else /* !FS_SME2_KERNELS_COMPILED */

/* Unreachable: fs_sme2_probe().usable is false in this configuration. */
bool fs_sme2_thread_ready(void) { return false; }

size_t fs_sme2_svl_bytes(void) { return 0u; }

void fs_sme2_transpose_words(const void*, size_t, size_t, size_t, void*, size_t) {}

void fs_sme2_transpose_q8_0(const void*, size_t, size_t, size_t, float*, size_t) {}

void fs_sme2_fmopa_tile(size_t, const float*, const float*, float*, size_t, size_t, size_t) {}

void fs_sme2_smopa_tile_i32(size_t, const int8_t*, const int8_t*, int32_t*, size_t) {}

void fs_sme2_smopa_tile_scaled(size_t, size_t, const int8_t*, const int8_t*, const float*, float*,
                               size_t) {}

#endif /* FS_SME2_KERNELS_COMPILED */
