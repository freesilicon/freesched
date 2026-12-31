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
#include "fs_internal.h"

#include <cstring>
#include <memory>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#elif defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace {

#if defined(__aarch64__) && defined(__linux__)
/* Linux arm64 uapi asm/hwcap.h AT_HWCAP / AT_HWCAP2 bits, spelled out for older sysroots. */
constexpr unsigned long kHwcapAsimddp    = 1UL << 20;
constexpr unsigned long kHwcap2I8mm      = 1UL << 13;
constexpr unsigned long kHwcap2Sme       = 1UL << 23;
constexpr unsigned long kHwcap2SmeI16I64 = 1UL << 24;
constexpr unsigned long kHwcap2SmeI8I32  = 1UL << 26;
#ifdef HWCAP2_SME_F16F32
constexpr unsigned long kHwcap2SmeF16F32 = HWCAP2_SME_F16F32;
static_assert(kHwcap2SmeF16F32 == (1UL << 27), "HWCAP2_SME_F16F32 must match Linux arm64 bit 27");
#else
constexpr unsigned long kHwcap2SmeF16F32 = 1UL << 27;
#endif
constexpr unsigned long kHwcap2SmeF32F32 = 1UL << 29;
constexpr unsigned long kHwcap2Sme2      = 1UL << 37;
#ifndef AT_HWCAP
#define AT_HWCAP 16
#endif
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
  const unsigned long hwcap  = getauxval(AT_HWCAP);
  const unsigned long hwcap2 = getauxval(AT_HWCAP2);
  caps.sme                   = (hwcap2 & kHwcap2Sme) != 0UL;
  caps.sme2                  = (hwcap2 & kHwcap2Sme2) != 0UL;
  caps.f32f32                = (hwcap2 & kHwcap2SmeF32F32) != 0UL;
  caps.f16f32                = (hwcap2 & kHwcap2SmeF16F32) != 0UL;
  caps.i8i32                 = (hwcap2 & kHwcap2SmeI8I32) != 0UL;
  caps.i16i64                = (hwcap2 & kHwcap2SmeI16I64) != 0UL;
  caps.dotprod               = (hwcap & kHwcapAsimddp) != 0UL;
  caps.i8mm                  = (hwcap2 & kHwcap2I8mm) != 0UL;
#elif defined(__aarch64__) && defined(__APPLE__)
  caps.sme     = sysctl_flag("hw.optional.arm.FEAT_SME");
  caps.sme2    = sysctl_flag("hw.optional.arm.FEAT_SME2");
  caps.f32f32  = sysctl_flag("hw.optional.arm.SME_F32F32");
  caps.f16f32  = sysctl_flag("hw.optional.arm.SME_F16F32");
  caps.i8i32   = sysctl_flag("hw.optional.arm.SME_I8I32");
  caps.i16i64  = sysctl_flag("hw.optional.arm.FEAT_SME_I16I64");
  caps.dotprod = sysctl_flag("hw.optional.arm.FEAT_DotProd");
  caps.i8mm    = sysctl_flag("hw.optional.arm.FEAT_I8MM");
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
  "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "v0", "v1", "v2", "v3", "v4", "v5", \
      "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17",       \
      "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",   \
      "v30", "v31", "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10",      \
      "p11", "p12", "p13", "p14", "p15", "cc", "memory"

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

/*
 * Loads up to x10 rows of the current block (p1) from x9 into tile TILE, four horizontal
 * slices per move, and advances x9/x10. Rows that do not exist keep their zeroed slices.
 */
#define FS_SME2_LOAD_ROWS(TILE, T, DIM)            \
  "mov     x12, #0\n\t"                            \
  "10:\n\t"                                        \
  "cmp     x10, #4\n\t"                            \
  "b.lo    11f\n\t"                                \
  "add     x14, x9, %[sstride]\n\t"                \
  "add     x15, x14, %[sstride]\n\t"               \
  "ld1b    {z0.b}, p1/z, [x9]\n\t"                 \
  "ld1b    {z1.b}, p1/z, [x14]\n\t"                \
  "add     x14, x15, %[sstride]\n\t"               \
  "ld1b    {z2.b}, p1/z, [x15]\n\t"                \
  "ld1b    {z3.b}, p1/z, [x14]\n\t"                \
  "add     x9, x14, %[sstride]\n\t"                \
  "mova    " TILE "h." T "[w12, 0:3], {z0." T "-z3." T "}\n\t" \
  "sub     x10, x10, #4\n\t"                       \
  "add     x12, x12, #4\n\t"                       \
  "cmp     x12, " DIM "\n\t"                       \
  "b.lo    10b\n\t"                                \
  "b       12f\n\t"                                \
  "11:\n\t"                                        \
  "cbz     x10, 12f\n\t"                           \
  "ld1b    {z0.b}, p1/z, [x9]\n\t"                 \
  "mova    " TILE "h." T "[w12, 0], p0/m, z0." T "\n\t" \
  "add     x9, x9, %[sstride]\n\t"                 \
  "sub     x10, x10, #1\n\t"                       \
  "add     x12, x12, #1\n\t"                       \
  "b       11b\n\t"                                \
  "12:\n\t"

void fs_sme2_pack_words_x1(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst) {
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "cntw    x11\n\t"
      "mov     x8, #0\n\t"
      "1:\n\t"
      "whilelo p1.b, x8, %[nbytes]\n\t"
      "b.eq    4f\n\t"
      "zero    {za0.s}\n\t"
      "add     x9, %[src], x8\n\t"
      "mov     x10, %[rows]\n\t"
      FS_SME2_LOAD_ROWS("za0", "s", "x11")
      "sub     x13, %[nbytes], x8\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "mova    {z0.s-z3.s}, za0v.s[w12, 0:3]\n\t"
      "st1b    {z0.b-z3.b}, pn8, [%[dst]]\n\t"
      "addvl   %[dst], %[dst], #4\n\t"
      "add     x12, x12, #4\n\t"
      "cmp     x12, x11\n\t"
      "b.hs    2f\n\t"
      "subs    x13, x13, #16\n\t"
      "b.hi    3b\n\t"
      "2:\n\t"
      "incb    x8\n\t"
      "b       1b\n\t"
      "4:\n\t"
      "smstop\n\t"
      : [dst] "+&r"(dst)
      : [src] "r"(src), [sstride] "r"(src_stride), [nbytes] "r"(row_bytes), [rows] "r"(rows)
      : FS_SME2_CLOBBERS);
}

bool fs_sme2_pack_int8_x1(const float* src, size_t src_stride, size_t count, size_t rows,
                          void* dst) {
  uint64_t lossy = 0u;
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "cntw    x11\n\t"
      "mov     x8, #0\n\t"
      "mov     z24.s, #0\n\t"
      "mov     z25.s, #0\n\t"
      "mov     z26.s, #0\n\t"
      "mov     z27.s, #0\n\t"
      "1:\n\t"
      "whilelo pn9.s, x8, %[count], vlx4\n\t"
      "zero    {za0.s}\n\t"
      "add     x9, %[src], x8, lsl #2\n\t"
      "mov     x12, #0\n\t"
      "2:\n\t"
      "ld1w    {z0.s-z3.s}, pn9/z, [x9]\n\t"
      "add     x9, x9, %[sstride]\n\t"
      "fcvtzs  {z4.s-z7.s}, {z0.s-z3.s}\n\t"
      "sqcvt   z8.b, {z4.s-z7.s}\n\t"
      "mova    za0h.s[w12, 0], p0/m, z8.s\n\t"
      /* Widening back must reproduce every input: catches fractions, range and NaN. */
      "sunpk   {z8.h-z9.h}, z8.b\n\t"
      "sunpk   {z4.s-z7.s}, {z8.h-z9.h}\n\t"
      "scvtf   {z4.s-z7.s}, {z4.s-z7.s}\n\t"
      "fabd    z4.s, p0/m, z4.s, z0.s\n\t"
      "fabd    z5.s, p0/m, z5.s, z1.s\n\t"
      "fabd    z6.s, p0/m, z6.s, z2.s\n\t"
      "fabd    z7.s, p0/m, z7.s, z3.s\n\t"
      "umax    {z24.s-z27.s}, {z24.s-z27.s}, {z4.s-z7.s}\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, %[rows]\n\t"
      "b.lo    2b\n\t"
      "sub     x13, %[count], x8\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "mova    {z0.s-z3.s}, za0v.s[w12, 0:3]\n\t"
      "st1b    {z0.b-z3.b}, pn8, [%[dst]]\n\t"
      "addvl   %[dst], %[dst], #4\n\t"
      "add     x12, x12, #4\n\t"
      "cmp     x12, x11\n\t"
      "b.hs    4f\n\t"
      "subs    x13, x13, #16\n\t"
      "b.hi    3b\n\t"
      "4:\n\t"
      "incb    x8\n\t"
      "cmp     x8, %[count]\n\t"
      "b.lo    1b\n\t"
      "umax    {z24.s-z25.s}, {z24.s-z25.s}, {z26.s-z27.s}\n\t"
      "umax    z24.s, p0/m, z24.s, z25.s\n\t"
      "umaxv   s0, p0, z24.s\n\t"
      "fmov    %w[lossy], s0\n\t"
      "smstop\n\t"
      : [dst] "+&r"(dst), [lossy] "=&r"(lossy)
      : [src] "r"(src), [sstride] "r"(src_stride), [count] "r"(count), [rows] "r"(rows)
      : FS_SME2_CLOBBERS);
  return lossy == 0u;
}

void fs_sme2_pack_words_x4(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst) {
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "cntw    x11\n\t"
      "mov     x8, #0\n\t"
      "1:\n\t"
      "whilelo p1.b, x8, %[nbytes]\n\t"
      "b.eq    4f\n\t"
      "zero    {za}\n\t"
      "add     x9, %[src], x8\n\t"
      "mov     x10, %[rows]\n\t"
      FS_SME2_LOAD_ROWS("za0", "s", "x11")
      FS_SME2_LOAD_ROWS("za1", "s", "x11")
      FS_SME2_LOAD_ROWS("za2", "s", "x11")
      FS_SME2_LOAD_ROWS("za3", "s", "x11")
      "sub     x13, %[nbytes], x8\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "mova    {z0.s-z3.s}, za0v.s[w12, 0:3]\n\t"
      "mova    {z4.s-z7.s}, za1v.s[w12, 0:3]\n\t"
      "mova    {z8.s-z11.s}, za2v.s[w12, 0:3]\n\t"
      "mova    {z12.s-z15.s}, za3v.s[w12, 0:3]\n\t"
      "st1b    {z0.b, z4.b, z8.b, z12.b}, pn8, [%[dst]]\n\t"
      "st1b    {z1.b, z5.b, z9.b, z13.b}, pn8, [%[dst], #4, mul vl]\n\t"
      "st1b    {z2.b, z6.b, z10.b, z14.b}, pn8, [%[dst], #8, mul vl]\n\t"
      "st1b    {z3.b, z7.b, z11.b, z15.b}, pn8, [%[dst], #12, mul vl]\n\t"
      "addvl   %[dst], %[dst], #16\n\t"
      "add     x12, x12, #4\n\t"
      "cmp     x12, x11\n\t"
      "b.hs    2f\n\t"
      "subs    x13, x13, #16\n\t"
      "b.hi    3b\n\t"
      "2:\n\t"
      "incb    x8\n\t"
      "b       1b\n\t"
      "4:\n\t"
      "smstop\n\t"
      : [dst] "+&r"(dst)
      : [src] "r"(src), [sstride] "r"(src_stride), [nbytes] "r"(row_bytes), [rows] "r"(rows)
      : FS_SME2_CLOBBERS);
}

/* Words of tile T, column by column, into every fourth vector from x14 on. */
#define FS_SME2_SCATTER_TILE(T)                    \
  "mov     x12, #0\n\t"                            \
  "5:\n\t"                                         \
  "mova    {z0.s-z3.s}, za" T "v.s[w12, 0:3]\n\t"  \
  "st1b    {z0.b}, p0, [x14]\n\t"                  \
  "st1b    {z1.b}, p0, [x14, #4, mul vl]\n\t"      \
  "addvl   x14, x14, #8\n\t"                       \
  "st1b    {z2.b}, p0, [x14]\n\t"                  \
  "st1b    {z3.b}, p0, [x14, #4, mul vl]\n\t"      \
  "addvl   x14, x14, #8\n\t"                       \
  "subs    x10, x10, #16\n\t"                      \
  "b.ls    6f\n\t"                                 \
  "add     x12, x12, #4\n\t"                       \
  "cmp     x12, x11\n\t"                           \
  "b.lo    5b\n\t"

/*
 * Each ZA fill covers L rows by four vectors of consecutive words, one vector per tile, so rows
 * are read 4 SVL bytes at a time from only L address streams. x15 counts the quarter panels.
 */
void fs_sme2_pack_f32_x4(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                         void* dst) {
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "cntw    x11\n\t"
      "mov     x15, #0\n\t"
      "1:\n\t"
      "mov     x8, #0\n\t"
      "mov     x7, %[src]\n\t"
      "mov     x13, %[dst]\n\t"
      "2:\n\t"
      "whilelo pn9.b, x8, %[nbytes], vlx4\n\t"
      "zero    {za}\n\t"
      "add     x9, x7, x8\n\t"
      "mov     x12, #0\n\t"
      "mov     x10, %[rows]\n\t"
      "3:\n\t"
      "cbz     x10, 4f\n\t"
      "ld1b    {z0.b-z3.b}, pn9/z, [x9]\n\t"
      "add     x9, x9, %[sstride]\n\t"
      "mova    za0h.s[w12, 0], p0/m, z0.s\n\t"
      "mova    za1h.s[w12, 0], p0/m, z1.s\n\t"
      "mova    za2h.s[w12, 0], p0/m, z2.s\n\t"
      "mova    za3h.s[w12, 0], p0/m, z3.s\n\t"
      "sub     x10, x10, #1\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, x11\n\t"
      "b.lo    3b\n\t"
      "4:\n\t"
      /* Tiles hold consecutive word ranges; stop after the last word of the row. */
      "sub     x10, %[nbytes], x8\n\t"
      "mov     x14, x13\n\t"
      FS_SME2_SCATTER_TILE("0")
      FS_SME2_SCATTER_TILE("1")
      FS_SME2_SCATTER_TILE("2")
      FS_SME2_SCATTER_TILE("3")
      "6:\n\t"
      "mov     x13, x14\n\t"
      "incb    x8, all, mul #4\n\t"
      "cmp     x8, %[nbytes]\n\t"
      "b.lo    2b\n\t"
      /* Next L rows, next vector of every group. */
      "madd    %[src], x11, %[sstride], %[src]\n\t"
      "addvl   %[dst], %[dst], #1\n\t"
      "subs    %[rows], %[rows], x11\n\t"
      "csel    %[rows], %[rows], xzr, hi\n\t"
      "add     x15, x15, #1\n\t"
      "cmp     x15, #4\n\t"
      "b.lo    1b\n\t"
      "smstop\n\t"
      : [dst] "+&r"(dst), [src] "+&r"(src), [rows] "+&r"(rows)
      : [sstride] "r"(src_stride), [nbytes] "r"(row_bytes)
      : "x7", FS_SME2_CLOBBERS);
}

void fs_sme2_pack_bytes(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                        void* dst) {
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "cntb    x11\n\t"
      "mov     x8, #0\n\t"
      "1:\n\t"
      "whilelo p1.b, x8, %[nbytes]\n\t"
      "b.eq    4f\n\t"
      "zero    {za}\n\t"
      "add     x9, %[src], x8\n\t"
      "mov     x10, %[rows]\n\t"
      FS_SME2_LOAD_ROWS("za0", "b", "x11")
      "sub     x13, %[nbytes], x8\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "mova    {z0.b-z3.b}, za0v.b[w12, 0:3]\n\t"
      "st1b    {z0.b-z3.b}, pn8, [%[dst]]\n\t"
      "addvl   %[dst], %[dst], #4\n\t"
      "add     x12, x12, #4\n\t"
      "cmp     x12, x11\n\t"
      "b.hs    2f\n\t"
      "subs    x13, x13, #4\n\t"
      "b.hi    3b\n\t"
      "2:\n\t"
      "incb    x8\n\t"
      "b       1b\n\t"
      "4:\n\t"
      "smstop\n\t"
      : [dst] "+&r"(dst)
      : [src] "r"(src), [sstride] "r"(src_stride), [nbytes] "r"(row_bytes), [rows] "r"(rows)
      : FS_SME2_CLOBBERS);
}

/*
 * GEMM frame shared by every kernel below. One streaming region covers all row panels:
 *   x9 walks B (reset per row panel), x10 counts K steps, %[a] runs through the panels.
 * Each row panel ends by reading ZA four slices per tile and storing whole output rows.
 */
#define FS_SME2_GEMM_ENTER                         \
  "smstart\n\t"                                    \
  "ptrue   p0.b\n\t"                               \
  "ptrue   pn8.b\n\t"                              \
  "whilelo pn9.s, xzr, %[cols], vlx4\n\t"          \
  "cntw    x11\n\t"

#define FS_SME2_PANEL_BEGIN                        \
  "1:\n\t"                                         \
  "zero    {za}\n\t"                               \
  "mov     x9, %[b]\n\t"                           \
  "mov     x10, %[steps]\n\t"

/* FP32 panels can resume from the partial sums an earlier K block left in the output. */
#define FS_SME2_PANEL_RESUME                       \
  "cbz     %w[resume], 22f\n\t"                    \
  "cmp     %[rows], x11\n\t"                       \
  "csel    x8, %[rows], x11, lo\n\t"               \
  "mov     x14, %[out]\n\t"                        \
  "mov     x12, #0\n\t"                            \
  "21:\n\t"                                        \
  "ld1w    {z0.s-z3.s}, pn9/z, [x14]\n\t"          \
  "add     x14, x14, %[ostride]\n\t"               \
  "mova    za0h.s[w12, 0], p0/m, z0.s\n\t"         \
  "mova    za1h.s[w12, 0], p0/m, z1.s\n\t"         \
  "mova    za2h.s[w12, 0], p0/m, z2.s\n\t"         \
  "mova    za3h.s[w12, 0], p0/m, z3.s\n\t"         \
  "add     x12, x12, #1\n\t"                       \
  "cmp     x12, x8\n\t"                            \
  "b.lo    21b\n\t"                                \
  "22:\n\t"

#define FS_SME2_ZA_ROWS                            \
  "mova    {z0.s-z3.s}, za0h.s[w12, 0:3]\n\t"      \
  "mova    {z4.s-z7.s}, za1h.s[w12, 0:3]\n\t"      \
  "mova    {z8.s-z11.s}, za2h.s[w12, 0:3]\n\t"     \
  "mova    {z12.s-z15.s}, za3h.s[w12, 0:3]\n\t"

#define FS_SME2_CVT_ROWS                           \
  "scvtf   {z0.s-z3.s}, {z0.s-z3.s}\n\t"           \
  "scvtf   {z4.s-z7.s}, {z4.s-z7.s}\n\t"           \
  "scvtf   {z8.s-z11.s}, {z8.s-z11.s}\n\t"         \
  "scvtf   {z12.s-z15.s}, {z12.s-z15.s}\n\t"

/* Row R of the group times its activation unit. */
#define FS_SME2_UNIT_ROW(A, B, C, D)               \
  "ld1rw   {z16.s}, p0/z, [%[units]]\n\t"          \
  "add     %[units], %[units], #4\n\t"             \
  "fmul    z" A ".s, z" A ".s, z16.s\n\t"          \
  "fmul    z" B ".s, z" B ".s, z16.s\n\t"          \
  "fmul    z" C ".s, z" C ".s, z16.s\n\t"          \
  "fmul    z" D ".s, z" D ".s, z16.s\n\t"

#define FS_SME2_NO_UNIT(A, B, C, D) ""

#define FS_SME2_STORE_ROW(UNIT, A, B, C, D)        \
  UNIT(A, B, C, D)                                 \
  "st1w    {z" A ".s, z" B ".s, z" C ".s, z" D ".s}, pn9, [%[out]]\n\t" \
  "add     %[out], %[out], %[ostride]\n\t"         \
  "subs    x8, x8, #1\n\t"                         \
  "b.eq    8f\n\t"

#define FS_SME2_PANEL_END_BODY(CVT, UNIT)          \
  "cmp     %[rows], x11\n\t"                       \
  "csel    x8, %[rows], x11, lo\n\t"               \
  "mov     x12, #0\n\t"                            \
  "7:\n\t" FS_SME2_ZA_ROWS CVT                     \
  FS_SME2_STORE_ROW(UNIT, "0", "4", "8", "12")     \
  FS_SME2_STORE_ROW(UNIT, "1", "5", "9", "13")     \
  FS_SME2_STORE_ROW(UNIT, "2", "6", "10", "14")    \
  FS_SME2_STORE_ROW(UNIT, "3", "7", "11", "15")    \
  "add     x12, x12, #4\n\t"                       \
  "b       7b\n\t"                                 \
  "8:\n\t"                                         \
  "subs    %[rows], %[rows], x11\n\t"              \
  "b.hi    1b\n\t"

#define FS_SME2_PANEL_END(CVT, UNIT)               \
  FS_SME2_PANEL_END_BODY(CVT, UNIT)                \
  "smstop\n\t"

/* One row vector against four column vectors, one per ZA tile. */
#define FS_SME2_MOPA_X4(OP, T, A)                  \
  OP "   za0.s, p0/m, p0/m, " A "." T ", z4." T "\n\t" \
  OP "   za1.s, p0/m, p0/m, " A "." T ", z5." T "\n\t" \
  OP "   za2.s, p0/m, p0/m, " A "." T ", z6." T "\n\t" \
  OP "   za3.s, p0/m, p0/m, " A "." T ", z7." T "\n\t"

/* Both panels already hold the operand type, so every step is a load and four outer products. */
#define FS_SME2_PACKED_STEPS(OP, T)                \
  "subs    x10, x10, #4\n\t"                       \
  "b.lo    3f\n\t"                                 \
  "2:\n\t"                                         \
  "ld1b    {z0.b-z3.b}, pn8/z, [%[a]]\n\t"         \
  "ld1b    {z4.b-z7.b}, pn8/z, [x9]\n\t"           \
  FS_SME2_MOPA_X4(OP, T, "z0")                     \
  "ld1b    {z4.b-z7.b}, pn8/z, [x9, #4, mul vl]\n\t" \
  FS_SME2_MOPA_X4(OP, T, "z1")                     \
  "ld1b    {z4.b-z7.b}, pn8/z, [x9, #8, mul vl]\n\t" \
  FS_SME2_MOPA_X4(OP, T, "z2")                     \
  "ld1b    {z4.b-z7.b}, pn8/z, [x9, #12, mul vl]\n\t" \
  FS_SME2_MOPA_X4(OP, T, "z3")                     \
  "addvl   %[a], %[a], #4\n\t"                     \
  "addvl   x9, x9, #16\n\t"                        \
  "subs    x10, x10, #4\n\t"                       \
  "b.hs    2b\n\t"                                 \
  "3:\n\t"                                         \
  "adds    x10, x10, #4\n\t"                       \
  "b.eq    5f\n\t"                                 \
  "4:\n\t"                                         \
  "ld1b    {z0.b}, p0/z, [%[a]]\n\t"               \
  "ld1b    {z4.b-z7.b}, pn8/z, [x9]\n\t"           \
  FS_SME2_MOPA_X4(OP, T, "z0")                     \
  "addvl   %[a], %[a], #1\n\t"                     \
  "addvl   x9, x9, #4\n\t"                         \
  "subs    x10, x10, #1\n\t"                       \
  "b.ne    4b\n\t"                                 \
  "5:\n\t"

#define FS_SME2_GEMM_OPERANDS                                                                \
  [a] "+&r"(a), [out] "+&r"(out), [rows] "+&r"(rows)
#define FS_SME2_GEMM_INPUTS                                                                  \
  [b] "r"(b), [steps] "r"(steps), [ostride] "r"(out_stride), [cols] "r"(cols)

void fs_sme2_gemm_f32(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                      size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   FS_SME2_PACKED_STEPS("fmopa", "s")
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_f16f16(size_t steps, const void* a, const void* b, float* out,
                         size_t out_stride, size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   FS_SME2_PACKED_STEPS("fmopa", "h")
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_f16(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                      size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   "ld1w    {z0.s-z1.s}, pn8/z, [%[a]]\n\t"
                   "ld1h    {z16.h-z19.h}, pn8/z, [x9]\n\t"
                   "fcvt    z4.s, p0/m, z16.h\n\t"
                   "fcvt    z5.s, p0/m, z17.h\n\t"
                   "fcvt    z6.s, p0/m, z18.h\n\t"
                   "fcvt    z7.s, p0/m, z19.h\n\t"
                   FS_SME2_MOPA_X4("fmopa", "s", "z0")
                   "fcvtlt  z4.s, p0/m, z16.h\n\t"
                   "fcvtlt  z5.s, p0/m, z17.h\n\t"
                   "fcvtlt  z6.s, p0/m, z18.h\n\t"
                   "fcvtlt  z7.s, p0/m, z19.h\n\t"
                   FS_SME2_MOPA_X4("fmopa", "s", "z1")
                   "addvl   %[a], %[a], #2\n\t"
                   "addvl   x9, x9, #4\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_i8(size_t steps, const void* a, const void* b, const float* units, float* out,
                     size_t out_stride, size_t rows, size_t cols) {
  if (units == nullptr) {
    __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                     FS_SME2_PANEL_BEGIN
                     FS_SME2_PACKED_STEPS("smopa", "b")
                     FS_SME2_PANEL_END(FS_SME2_CVT_ROWS, FS_SME2_NO_UNIT)
                     : FS_SME2_GEMM_OPERANDS
                     : FS_SME2_GEMM_INPUTS
                     : FS_SME2_CLOBBERS);
    return;
  }
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PACKED_STEPS("smopa", "b")
                   FS_SME2_PANEL_END(FS_SME2_CVT_ROWS, FS_SME2_UNIT_ROW)
                   : FS_SME2_GEMM_OPERANDS, [units] "+&r"(units)
                   : FS_SME2_GEMM_INPUTS
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_i8_i32(size_t steps, const void* a, const void* b, int32_t* out,
                         size_t out_stride, size_t rows, size_t cols) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PACKED_STEPS("smopa", "b")
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS
                   : FS_SME2_CLOBBERS);
}

/*
 * Block scales of a byte-packed record: the first two byte columns hold the binary16 scale of
 * every B column. Leaves them as FP32 in z20-z23 and moves x9 to the quantized bytes.
 */
#define FS_SME2_BLOCK_SCALES                       \
  "ld1b    {z16.b-z17.b}, pn8/z, [x9]\n\t"         \
  "addvl   x9, x9, #2\n\t"                         \
  "zip     {z16.b-z17.b}, z16.b, z17.b\n\t"        \
  "uunpk   {z20.s-z23.s}, {z16.h-z17.h}\n\t"       \
  "fcvt    z20.s, p0/m, z20.h\n\t"                 \
  "fcvt    z21.s, p0/m, z21.h\n\t"                 \
  "fcvt    z22.s, p0/m, z22.h\n\t"                 \
  "fcvt    z23.s, p0/m, z23.h\n\t"

#define FS_SME2_SCALE_COLS                         \
  "fmul    z4.s, z4.s, z20.s\n\t"                  \
  "fmul    z5.s, z5.s, z21.s\n\t"                  \
  "fmul    z6.s, z6.s, z22.s\n\t"                  \
  "fmul    z7.s, z7.s, z23.s\n\t"

/* One Q8_0 element column: sign-extending loads of its four quarters, scale, one FP32 step. */
#define FS_SME2_Q8_STEP(A, O0, O1, O2, O3)         \
  "ld1sb   {z4.s}, p0/z, [x9, #" O0 ", mul vl]\n\t" \
  "ld1sb   {z5.s}, p0/z, [x9, #" O1 ", mul vl]\n\t" \
  "ld1sb   {z6.s}, p0/z, [x9, #" O2 ", mul vl]\n\t" \
  "ld1sb   {z7.s}, p0/z, [x9, #" O3 ", mul vl]\n\t" \
  "scvtf   {z4.s-z7.s}, {z4.s-z7.s}\n\t"           \
  FS_SME2_SCALE_COLS                               \
  FS_SME2_MOPA_X4("fmopa", "s", A)

void fs_sme2_gemm_q8_0(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                       size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t" FS_SME2_BLOCK_SCALES
                   "mov     x13, #8\n\t"
                   "3:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   FS_SME2_Q8_STEP("z0", "0", "1", "2", "3")
                   FS_SME2_Q8_STEP("z1", "4", "5", "6", "7")
                   "addvl   x9, x9, #4\n\t"
                   FS_SME2_Q8_STEP("z2", "-8", "-7", "-6", "-5")
                   FS_SME2_Q8_STEP("z3", "-4", "-3", "-2", "-1")
                   "addvl   %[a], %[a], #4\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume)
                   : FS_SME2_CLOBBERS);
}

/* Column pair in zE/zO: LO gets the low nibbles and zO the high nibbles, two rows per byte. */
#define FS_SME2_Q4_PAIR(E, O, LO)                  \
  "uzp     {z" E ".b-z" O ".b}, z" E ".b, z" O ".b\n\t" \
  "mov     " LO ".d, z" E ".d\n\t"                 \
  "sli     " LO ".b, z" O ".b, #4\n\t"             \
  "sri     z" O ".b, z" E ".b, #4\n\t"

void fs_sme2_pack_q4_0(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                       void* dst) {
  fs_sme2_pack_bytes(src, src_stride, row_bytes, rows, dst);
  size_t blocks = row_bytes / 18u; /* sizeof(fs_block_q4_0_t) */
  __asm__ volatile(
      FS_SME2_ASM
      "smstart sm\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "1:\n\t"
      "addvl   %[dst], %[dst], #2\n\t"
      "ld1b    {z0.b-z3.b}, pn8/z, [%[dst]]\n\t"
      "ld1b    {z4.b-z7.b}, pn8/z, [%[dst], #4, mul vl]\n\t"
      "ld1b    {z8.b-z11.b}, pn8/z, [%[dst], #8, mul vl]\n\t"
      "ld1b    {z12.b-z15.b}, pn8/z, [%[dst], #12, mul vl]\n\t"
      FS_SME2_Q4_PAIR("0", "1", "z16")
      FS_SME2_Q4_PAIR("2", "3", "z17")
      FS_SME2_Q4_PAIR("4", "5", "z18")
      FS_SME2_Q4_PAIR("6", "7", "z19")
      FS_SME2_Q4_PAIR("8", "9", "z20")
      FS_SME2_Q4_PAIR("10", "11", "z21")
      FS_SME2_Q4_PAIR("12", "13", "z22")
      FS_SME2_Q4_PAIR("14", "15", "z23")
      "st1b    {z16.b-z19.b}, pn8, [%[dst]]\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[dst], #4, mul vl]\n\t"
      "addvl   %[dst], %[dst], #8\n\t"
      "st1b    {z1.b}, p0, [%[dst]]\n\t"
      "st1b    {z3.b}, p0, [%[dst], #1, mul vl]\n\t"
      "st1b    {z5.b}, p0, [%[dst], #2, mul vl]\n\t"
      "st1b    {z7.b}, p0, [%[dst], #3, mul vl]\n\t"
      "st1b    {z9.b}, p0, [%[dst], #4, mul vl]\n\t"
      "st1b    {z11.b}, p0, [%[dst], #5, mul vl]\n\t"
      "st1b    {z13.b}, p0, [%[dst], #6, mul vl]\n\t"
      "st1b    {z15.b}, p0, [%[dst], #7, mul vl]\n\t"
      "addvl   %[dst], %[dst], #8\n\t"
      "subs    %[blocks], %[blocks], #1\n\t"
      "b.ne    1b\n\t"
      "smstop  sm\n\t"
      : [dst] "+&r"(dst), [blocks] "+&r"(blocks)
      :
      : FS_SME2_CLOBBERS);
}

/* FP32 value of every biased nibble, looked up through ZT0. */
alignas(64) const float kNibbleValues[16] = {-8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f,
                                             -2.0f, -1.0f, 0.0f,  1.0f,  2.0f,  3.0f,
                                             4.0f,  5.0f,  6.0f,  7.0f};

/* FP32 value of every unsigned Q4_K nibble [0..15], looked up through ZT0. */
alignas(64) const float kUnsignedNibbleValues[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f};

/*
 * 16-bit LUTI4 reads entry i from the low 16 bits of 32-bit slot i in ZT0 (offset 4*i bytes).
 * Slot i holds IEEE-754 binary16(i - 8) for Q4_0 and binary16(i) for Q4_K.
 */
alignas(64) const uint16_t kSignedNibbleF16[32] = {
    0xc800u, 0u, 0xc700u, 0u, 0xc600u, 0u, 0xc500u, 0u,
    0xc400u, 0u, 0xc200u, 0u, 0xc000u, 0u, 0xbc00u, 0u,
    0x0000u, 0u, 0x3c00u, 0u, 0x4000u, 0u, 0x4200u, 0u,
    0x4400u, 0u, 0x4500u, 0u, 0x4600u, 0u, 0x4700u, 0u};

alignas(64) const uint16_t kUnsignedNibbleF16[32] = {
    0x0000u, 0u, 0x3c00u, 0u, 0x4000u, 0u, 0x4200u, 0u,
    0x4400u, 0u, 0x4500u, 0u, 0x4600u, 0u, 0x4700u, 0u,
    0x4800u, 0u, 0x4880u, 0u, 0x4900u, 0u, 0x4980u, 0u,
    0x4a00u, 0u, 0x4a80u, 0u, 0x4b00u, 0u, 0x4b80u, 0u};

void fs_sme2_pack_f32_to_f16_x1(const float* src, size_t src_stride, size_t count, size_t rows,
                                void* dst) {
  if (count == 0u || rows == 0u) {
    return;
  }
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "cntw    x11\n\t"
      "mov     x8, #0\n\t"
      "1:\n\t"
      "whilelo pn9.s, x8, %[count], vlx2\n\t"
      "zero    {za0.s}\n\t"
      "add     x9, %[src], x8, lsl #2\n\t"
      "mov     x12, #0\n\t"
      "2:\n\t"
      "ld1w    {z0.s-z1.s}, pn9/z, [x9]\n\t"
      "add     x9, x9, %[sstride]\n\t"
      "fcvt    z2.h, {z0.s-z1.s}\n\t"
      "mova    za0h.s[w12, 0], p0/m, z2.s\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, %[rows]\n\t"
      "b.lo    2b\n\t"
      "sub     x13, %[count], x8\n\t"
      "add     x13, x13, #1\n\t"
      "lsr     x13, x13, #1\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "mova    {z0.s-z3.s}, za0v.s[w12, 0:3]\n\t"
      "st1b    {z0.b-z3.b}, pn8, [%[dst]]\n\t"
      "addvl   %[dst], %[dst], #4\n\t"
      "add     x12, x12, #4\n\t"
      "cmp     x12, x11\n\t"
      "b.hs    4f\n\t"
      "subs    x13, x13, #4\n\t"
      "b.hi    3b\n\t"
      "4:\n\t"
      "incw    x8, all, mul #2\n\t"
      "cmp     x8, %[count]\n\t"
      "b.lo    1b\n\t"
      "smstop\n\t"
      : [dst] "+&r"(dst)
      : [src] "r"(src), [sstride] "r"(src_stride), [count] "r"(count), [rows] "r"(rows)
      : FS_SME2_CLOBBERS);
}

void fs_sme2_pack_f32_to_f16_x1_panels(const float* src, size_t src_stride, size_t count,
                                       size_t total_rows, void* dst, size_t panel_bytes) {
  if (count == 0u || total_rows == 0u) {
    return;
  }
  const auto* src_p = reinterpret_cast<const uint8_t*>(src);
  auto*       dst_p = static_cast<uint8_t*>(dst);
  __asm__ volatile(
      FS_SME2_ASM
      "smstart\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "cntw    x11\n\t"
      "5:\n\t"
      "cmp     %[rows], x11\n\t"
      "csel    x14, %[rows], x11, lo\n\t"
      "mov     x15, %[dst_p]\n\t"
      "mov     x8, #0\n\t"
      "1:\n\t"
      "whilelo pn9.s, x8, %[count], vlx2\n\t"
      "zero    {za0.s}\n\t"
      "add     x9, %[src_p], x8, lsl #2\n\t"
      "mov     x12, #0\n\t"
      "2:\n\t"
      "ld1w    {z0.s-z1.s}, pn9/z, [x9]\n\t"
      "add     x9, x9, %[sstride]\n\t"
      "fcvt    z2.h, {z0.s-z1.s}\n\t"
      "mova    za0h.s[w12, 0], p0/m, z2.s\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, x14\n\t"
      "b.lo    2b\n\t"
      "sub     x13, %[count], x8\n\t"
      "add     x13, x13, #1\n\t"
      "lsr     x13, x13, #1\n\t"
      "mov     x12, #0\n\t"
      "3:\n\t"
      "mova    {z0.s-z3.s}, za0v.s[w12, 0:3]\n\t"
      "st1b    {z0.b-z3.b}, pn8, [x15]\n\t"
      "addvl   x15, x15, #4\n\t"
      "add     x12, x12, #4\n\t"
      "cmp     x12, x11\n\t"
      "b.hs    4f\n\t"
      "subs    x13, x13, #4\n\t"
      "b.hi    3b\n\t"
      "4:\n\t"
      "incw    x8, all, mul #2\n\t"
      "cmp     x8, %[count]\n\t"
      "b.lo    1b\n\t"
      "madd    %[src_p], x11, %[sstride], %[src_p]\n\t"
      "add     %[dst_p], %[dst_p], %[pbytes]\n\t"
      "subs    %[rows], %[rows], x11\n\t"
      "b.hi    5b\n\t"
      "smstop\n\t"
      : [src_p] "+&r"(src_p), [dst_p] "+&r"(dst_p), [rows] "+&r"(total_rows)
      : [sstride] "r"(src_stride), [count] "r"(count), [pbytes] "r"(panel_bytes)
      : FS_SME2_CLOBBERS);
}

/*
 * Column pair in zE/zO without cross-lane shuffle: for each column c,
 * LO[c] = (lo(O[c]) << 4) | lo(E[c]) and zO[c] = (hi(O[c]) << 4) | hi(E[c]),
 * matching 16-bit LUTI4 lane ordering (lo -> even halfword 2t, hi -> odd halfword 2t+1).
 */
#define FS_SME2_Q4_F16_PAIR(E, O, LO)              \
  "mov     " LO ".d, z" E ".d\n\t"                 \
  "sli     " LO ".b, z" O ".b, #4\n\t"             \
  "sri     z" O ".b, z" E ".b, #4\n\t"

/*
 * 4-K-grouped byte interleave across 4 vectors (V0..V3 = K-pairs 0..3 across SVL columns):
 * After ZIP4, V0 holds cols 0..SVL/4-1 with 4 consecutive pair bytes per col, V1 holds
 * SVL/4..SVL/2-1, V2 holds SVL/2..3*SVL/4-1, V3 holds 3*SVL/4..SVL-1.
 */
#define FS_SME2_ZIP4_GROUP(V0, V1, V2, V3, T0, T1, T2, T3) \
  "zip     {" T0 ".b-" T1 ".b}, " V0 ".b, " V2 ".b\n\t"     \
  "zip     {" T2 ".b-" T3 ".b}, " V1 ".b, " V3 ".b\n\t"     \
  "zip     {" V0 ".b-" V1 ".b}, " T0 ".b, " T2 ".b\n\t"     \
  "zip     {" V2 ".b-" V3 ".b}, " T1 ".b, " T3 ".b\n\t"

/* Exact inverse of FS_SME2_ZIP4_GROUP: unpacks pair 0->z16, pair 2->z17, pair 1->z18, pair 3->z19. */
#define FS_SME2_UZP4_Z16_19(T0, T1, T2, T3)        \
  "uzp     {" T0 ".b-" T1 ".b}, z16.b, z17.b\n\t"   \
  "uzp     {" T2 ".b-" T3 ".b}, z18.b, z19.b\n\t"   \
  "uzp     {z16.b-z17.b}, " T0 ".b, " T2 ".b\n\t"  \
  "uzp     {z18.b-z19.b}, " T1 ".b, " T3 ".b\n\t"

/* Dual-group UZP4 unpack of 8 vectors (2 x 4-K groups) with zero mov-swaps. */
#define FS_SME2_UNPACK_8_ZIP4_VECS(SRC, DST)       \
  "ld1b    {z16.b-z19.b}, pn8/z, [" SRC "]\n\t"    \
  "ld1b    {z20.b-z23.b}, pn8/z, [" SRC ", #4, mul vl]\n\t" \
  "addvl   " SRC ", " SRC ", #8\n\t"               \
  "uzp     {z0.b-z1.b}, z16.b, z17.b\n\t"          \
  "uzp     {z4.b-z5.b}, z20.b, z21.b\n\t"          \
  "uzp     {z2.b-z3.b}, z18.b, z19.b\n\t"          \
  "uzp     {z6.b-z7.b}, z22.b, z23.b\n\t"          \
  "uzp     {z16.b-z17.b}, z0.b, z2.b\n\t"          \
  "uzp     {z20.b-z21.b}, z4.b, z6.b\n\t"          \
  "uzp     {z18.b-z19.b}, z1.b, z3.b\n\t"          \
  "uzp     {z22.b-z23.b}, z5.b, z7.b\n\t"          \
  "st1b    {z16.b}, p0, [" DST "]\n\t"             \
  "st1b    {z18.b}, p0, [" DST ", #1, mul vl]\n\t" \
  "st1b    {z17.b}, p0, [" DST ", #2, mul vl]\n\t" \
  "st1b    {z19.b}, p0, [" DST ", #3, mul vl]\n\t" \
  "st1b    {z20.b}, p0, [" DST ", #4, mul vl]\n\t" \
  "st1b    {z22.b}, p0, [" DST ", #5, mul vl]\n\t" \
  "st1b    {z21.b}, p0, [" DST ", #6, mul vl]\n\t" \
  "st1b    {z23.b}, p0, [" DST ", #7, mul vl]\n\t" \
  "addvl   " DST ", " DST ", #8\n\t"

/* Unpacks CNT compact 18-vec Q4_0 blocks from SRC into DST (18 vecs/block, LUTI4-native). */
#define FS_SME2_UNPACK_Q4_0_BLOCKS(SRC, DST, CNT)  \
  "30:\n\t"                                        \
  "ld1b    {z0.b-z1.b}, pn8/z, [" SRC "]\n\t"      \
  "addvl   " SRC ", " SRC ", #2\n\t"               \
  "st1b    {z0.b-z1.b}, pn8, [" DST "]\n\t"        \
  "addvl   " DST ", " DST ", #2\n\t"               \
  FS_SME2_UNPACK_8_ZIP4_VECS(SRC, DST)             \
  FS_SME2_UNPACK_8_ZIP4_VECS(SRC, DST)             \
  "subs    " CNT ", " CNT ", #1\n\t"               \
  "b.ne    30b\n\t"

/* Converts byte vectors sc (z20.b) and mn (z24.b) to fp16 d_s (z20-z21) and -m_s (z22-z23) and stores 4 vecs. */
#define FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)      \
  "uunpk   {z20.h-z21.h}, z20.b\n\t"               \
  "uunpk   {z20.s-z23.s}, {z20.h-z21.h}\n\t"       \
  "scvtf   {z20.s-z23.s}, {z20.s-z23.s}\n\t"       \
  "fmul    z20.s, z20.s, z12.s\n\t"                \
  "fmul    z21.s, z21.s, z13.s\n\t"                \
  "fmul    z22.s, z22.s, z14.s\n\t"                \
  "fmul    z23.s, z23.s, z15.s\n\t"                \
  "fcvt    z20.h, {z20.s-z21.s}\n\t"               \
  "fcvt    z21.h, {z22.s-z23.s}\n\t"               \
  "uunpk   {z24.h-z25.h}, z24.b\n\t"               \
  "uunpk   {z24.s-z27.s}, {z24.h-z25.h}\n\t"       \
  "scvtf   {z24.s-z27.s}, {z24.s-z27.s}\n\t"       \
  "fmul    z24.s, z24.s, z16.s\n\t"                \
  "fmul    z25.s, z25.s, z17.s\n\t"                \
  "fmul    z26.s, z26.s, z18.s\n\t"                \
  "fmul    z27.s, z27.s, z19.s\n\t"                \
  "fcvt    z22.h, {z24.s-z25.s}\n\t"               \
  "fcvt    z23.h, {z26.s-z27.s}\n\t"               \
  "st1h    {z20.h-z23.h}, pn8, [" DST "]\n\t"      \
  "addvl   " DST ", " DST ", #4\n\t"

/* Unpacks CNT compact 144-vec Q4_K blocks from SRC into DST (160 vecs/block, FMOPA-ready). */
#define FS_SME2_UNPACK_Q4_K_BLOCKS(SRC, DST, CNT)        \
  "mov     z28.b, #63\n\t"                               \
  "30:\n\t"                                              \
  "ld1h    {z20.h-z23.h}, pn8/z, [" SRC "]\n\t"          \
  "addvl   " SRC ", " SRC ", #4\n\t"                     \
  "uunpk   {z12.s-z15.s}, {z20.h-z21.h}\n\t"             \
  "fcvt    z12.s, p0/m, z12.h\n\t"                       \
  "fcvt    z13.s, p0/m, z13.h\n\t"                       \
  "fcvt    z14.s, p0/m, z14.h\n\t"                       \
  "fcvt    z15.s, p0/m, z15.h\n\t"                       \
  "uunpk   {z16.s-z19.s}, {z22.h-z23.h}\n\t"             \
  "fcvt    z16.s, p0/m, z16.h\n\t"                       \
  "fcvt    z17.s, p0/m, z17.h\n\t"                       \
  "fcvt    z18.s, p0/m, z18.h\n\t"                       \
  "fcvt    z19.s, p0/m, z19.h\n\t"                       \
  "fneg    z16.s, p0/m, z16.s\n\t"                       \
  "fneg    z17.s, p0/m, z17.s\n\t"                       \
  "fneg    z18.s, p0/m, z18.s\n\t"                       \
  "fneg    z19.s, p0/m, z19.s\n\t"                       \
  "ld1b    {z0.b-z3.b}, pn8/z, [" SRC "]\n\t"            \
  "ld1b    {z4.b-z7.b}, pn8/z, [" SRC ", #4, mul vl]\n\t" \
  "ld1b    {z8.b-z11.b}, pn8/z, [" SRC ", #8, mul vl]\n\t" \
  "addvl   " SRC ", " SRC ", #12\n\t"                    \
  "and     z20.d, z0.d, z28.d\n\t"                       \
  "and     z24.d, z4.d, z28.d\n\t"                       \
  FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)                  \
  "and     z20.d, z1.d, z28.d\n\t"                       \
  "and     z24.d, z5.d, z28.d\n\t"                       \
  FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)                  \
  "and     z20.d, z2.d, z28.d\n\t"                       \
  "and     z24.d, z6.d, z28.d\n\t"                       \
  FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)                  \
  "and     z20.d, z3.d, z28.d\n\t"                       \
  "and     z24.d, z7.d, z28.d\n\t"                       \
  FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)                  \
  "lsr     z29.b, z0.b, #6\n\t"                          \
  "mov     z20.d, z8.d\n\t"                              \
  "sli     z20.b, z29.b, #4\n\t"                         \
  "lsr     z29.b, z4.b, #6\n\t"                          \
  "lsr     z24.b, z8.b, #4\n\t"                          \
  "sli     z24.b, z29.b, #4\n\t"                         \
  FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)                  \
  "lsr     z29.b, z1.b, #6\n\t"                          \
  "mov     z20.d, z9.d\n\t"                              \
  "sli     z20.b, z29.b, #4\n\t"                         \
  "lsr     z29.b, z5.b, #6\n\t"                          \
  "lsr     z24.b, z9.b, #4\n\t"                          \
  "sli     z24.b, z29.b, #4\n\t"                         \
  FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)                  \
  "lsr     z29.b, z2.b, #6\n\t"                          \
  "mov     z20.d, z10.d\n\t"                             \
  "sli     z20.b, z29.b, #4\n\t"                         \
  "lsr     z29.b, z6.b, #6\n\t"                          \
  "lsr     z24.b, z10.b, #4\n\t"                         \
  "sli     z24.b, z29.b, #4\n\t"                         \
  FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)                  \
  "lsr     z29.b, z3.b, #6\n\t"                          \
  "mov     z20.d, z11.d\n\t"                             \
  "sli     z20.b, z29.b, #4\n\t"                         \
  "lsr     z29.b, z7.b, #6\n\t"                          \
  "lsr     z24.b, z11.b, #4\n\t"                         \
  "sli     z24.b, z29.b, #4\n\t"                         \
  FS_SME2_Q4_K_EMIT_F16_SUB_SCALES(DST)                  \
  "mov     x12, #16\n\t"                                 \
  "31:\n\t"                                              \
  FS_SME2_UNPACK_8_ZIP4_VECS(SRC, DST)                   \
  "subs    x12, x12, #1\n\t"                             \
  "b.ne    31b\n\t"                                      \
  "subs    " CNT ", " CNT ", #1\n\t"                     \
  "b.ne    30b\n\t"

/* Converts int8 scale vector ZSC to 2 F16 vectors (d * sc via FP32) and stores to DST. */
#define FS_SME2_Q6_K_EMIT_F16_SCALE(ZSC, DST)      \
  "sunpk   {z20.h-z21.h}, " ZSC ".b\n\t"           \
  "sunpk   {z20.s-z23.s}, {z20.h-z21.h}\n\t"       \
  "scvtf   {z20.s-z23.s}, {z20.s-z23.s}\n\t"       \
  "fmul    z20.s, z20.s, z12.s\n\t"                \
  "fmul    z21.s, z21.s, z13.s\n\t"                \
  "fmul    z22.s, z22.s, z14.s\n\t"                \
  "fmul    z23.s, z23.s, z15.s\n\t"                \
  "fcvt    z20.h, {z20.s-z21.s}\n\t"               \
  "fcvt    z21.h, {z22.s-z23.s}\n\t"               \
  "st1h    {z20.h-z21.h}, pn8, [" DST "]\n\t"      \
  "addvl   " DST ", " DST ", #2\n\t"

/* Unpacks CNT compact 210-vec Q6_K blocks (3-vec quarter-col) from SRC into DST (288 vecs/block). */
#define FS_SME2_UNPACK_Q6_K_BLOCKS(SRC, DST, CNT)        \
  "30:\n\t"                                              \
  "ld1h    {z20.h-z21.h}, pn8/z, [" SRC "]\n\t"          \
  "addvl   " SRC ", " SRC ", #2\n\t"                     \
  "uunpk   {z12.s-z15.s}, {z20.h-z21.h}\n\t"             \
  "fcvt    z12.s, p0/m, z12.h\n\t"                       \
  "fcvt    z13.s, p0/m, z13.h\n\t"                       \
  "fcvt    z14.s, p0/m, z14.h\n\t"                       \
  "fcvt    z15.s, p0/m, z15.h\n\t"                       \
  "mov     x12, #4\n\t"                                  \
  "31:\n\t"                                              \
  "ld1b    {z0.b-z3.b}, pn8/z, [" SRC "]\n\t"            \
  "addvl   " SRC ", " SRC ", #4\n\t"                     \
  FS_SME2_Q6_K_EMIT_F16_SCALE("z0", DST)                 \
  FS_SME2_Q6_K_EMIT_F16_SCALE("z1", DST)                 \
  FS_SME2_Q6_K_EMIT_F16_SCALE("z2", DST)                 \
  FS_SME2_Q6_K_EMIT_F16_SCALE("z3", DST)                 \
  "subs    x12, x12, #1\n\t"                             \
  "b.ne    31b\n\t"                                      \
  "mov     z28.b, #0xc0\n\t"                             \
  "mov     x12, #64\n\t"                                 \
  "32:\n\t"                                              \
  "ld1b    {z0.b}, p0/z, [" SRC "]\n\t"                  \
  "ld1b    {z1.b}, p0/z, [" SRC ", #1, mul vl]\n\t"      \
  "ld1b    {z2.b}, p0/z, [" SRC ", #2, mul vl]\n\t"      \
  "addvl   " SRC ", " SRC ", #3\n\t"                     \
  "lsl     z4.b, z0.b, #2\n\t"                           \
  "sli     z4.b, z2.b, #6\n\t"                           \
  "asr     z4.b, z4.b, #2\n\t"                           \
  "lsr     z5.b, z0.b, #2\n\t"                           \
  "lsr     z8.b, z2.b, #2\n\t"                           \
  "sli     z5.b, z8.b, #6\n\t"                           \
  "asr     z5.b, z5.b, #2\n\t"                           \
  "lsl     z6.b, z1.b, #2\n\t"                           \
  "lsr     z8.b, z2.b, #4\n\t"                           \
  "sli     z6.b, z8.b, #6\n\t"                           \
  "asr     z6.b, z6.b, #2\n\t"                           \
  "lsr     z7.b, z1.b, #2\n\t"                           \
  "and     z8.d, z2.d, z28.d\n\t"                        \
  "orr     z7.d, z7.d, z8.d\n\t"                         \
  "asr     z7.b, z7.b, #2\n\t"                           \
  "uzp     {z16.h-z17.h}, z4.h, z5.h\n\t"                \
  "uzp     {z18.h-z19.h}, z6.h, z7.h\n\t"                \
  "st1b    {z16.b}, p0, [" DST "]\n\t"                   \
  "st1b    {z18.b}, p0, [" DST ", #1, mul vl]\n\t"       \
  "st1b    {z17.b}, p0, [" DST ", #2, mul vl]\n\t"       \
  "st1b    {z19.b}, p0, [" DST ", #3, mul vl]\n\t"       \
  "addvl   " DST ", " DST ", #4\n\t"                     \
  "subs    x12, x12, #1\n\t"                             \
  "b.ne    32b\n\t"                                      \
  "subs    " CNT ", " CNT ", #1\n\t"                     \
  "b.ne    30b\n\t"

void fs_sme2_pack_q4_0_f16(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst) {
  size_t blocks = row_bytes / 18u; /* sizeof(fs_block_q4_0_t) */
  if (blocks == 0u) {
    return;
  }
  fs_sme2_pack_bytes(src, src_stride, row_bytes, rows, dst);
  __asm__ volatile(
      FS_SME2_ASM
      "smstart sm\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "1:\n\t"
      "ld1b    {z0.b-z1.b}, pn8/z, [%[dst]]\n\t"
      "zip     {z0.b-z1.b}, z0.b, z1.b\n\t"
      "st1b    {z0.b-z1.b}, pn8, [%[dst]]\n\t"
      "addvl   %[dst], %[dst], #2\n\t"
      "ld1b    {z0.b-z3.b}, pn8/z, [%[dst]]\n\t"
      "ld1b    {z4.b-z7.b}, pn8/z, [%[dst], #4, mul vl]\n\t"
      "ld1b    {z8.b-z11.b}, pn8/z, [%[dst], #8, mul vl]\n\t"
      "ld1b    {z12.b-z15.b}, pn8/z, [%[dst], #12, mul vl]\n\t"
      FS_SME2_Q4_F16_PAIR("0", "1", "z16")
      FS_SME2_Q4_F16_PAIR("2", "3", "z17")
      FS_SME2_Q4_F16_PAIR("4", "5", "z18")
      FS_SME2_Q4_F16_PAIR("6", "7", "z19")
      FS_SME2_Q4_F16_PAIR("8", "9", "z20")
      FS_SME2_Q4_F16_PAIR("10", "11", "z21")
      FS_SME2_Q4_F16_PAIR("12", "13", "z22")
      FS_SME2_Q4_F16_PAIR("14", "15", "z23")
      "mov     z24.d, z1.d\n\t"
      "mov     z25.d, z3.d\n\t"
      "mov     z26.d, z5.d\n\t"
      "mov     z27.d, z7.d\n\t"
      "mov     z28.d, z9.d\n\t"
      "mov     z29.d, z11.d\n\t"
      "mov     z30.d, z13.d\n\t"
      "mov     z31.d, z15.d\n\t"
      FS_SME2_ZIP4_GROUP("z16", "z17", "z18", "z19", "z0", "z1", "z2", "z3")
      FS_SME2_ZIP4_GROUP("z20", "z21", "z22", "z23", "z0", "z1", "z2", "z3")
      FS_SME2_ZIP4_GROUP("z24", "z25", "z26", "z27", "z0", "z1", "z2", "z3")
      FS_SME2_ZIP4_GROUP("z28", "z29", "z30", "z31", "z0", "z1", "z2", "z3")
      "st1b    {z16.b-z19.b}, pn8, [%[dst]]\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[dst], #4, mul vl]\n\t"
      "st1b    {z24.b-z27.b}, pn8, [%[dst], #8, mul vl]\n\t"
      "st1b    {z28.b-z31.b}, pn8, [%[dst], #12, mul vl]\n\t"
      "addvl   %[dst], %[dst], #16\n\t"
      "subs    %[blocks], %[blocks], #1\n\t"
      "b.ne    1b\n\t"
      "smstop  sm\n\t"
      : [dst] "+&r"(dst), [blocks] "+&r"(blocks)
      :
      : FS_SME2_CLOBBERS);
}

void fs_sme2_unpack_q4_0_f16_panel(size_t blocks, const void* src, void* dst) {
  if (blocks == 0u) {
    return;
  }
  const auto* s = static_cast<const uint8_t*>(src);
  auto*       d = static_cast<uint8_t*>(dst);
  __asm__ volatile(
      FS_SME2_ASM
      "smstart sm\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      FS_SME2_UNPACK_Q4_0_BLOCKS("%[s]", "%[d]", "%[blocks]")
      "smstop  sm\n\t"
      : [s] "+&r"(s), [d] "+&r"(d), [blocks] "+&r"(blocks)
      :
      : FS_SME2_CLOBBERS);
}

void fs_sme2_pack_q4_k_f16(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst) {
  size_t blocks = row_bytes / 144u; /* sizeof(fs_block_q4_k_t) */
  if (blocks == 0u) {
    return;
  }
  /* Compact 144-vec layout (0% bloat): pack_bytes writes in-place, then d/dmin are byte-zipped,
   * scales[0..11] stay untouched, and each 32-vec qs group is nibble-paired + 4-K-grouped in-place. */
  uint8_t* d = static_cast<uint8_t*>(dst);
  fs_sme2_pack_bytes(src, src_stride, row_bytes, rows, d);
  __asm__ volatile(
      FS_SME2_ASM
      "smstart sm\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "1:\n\t"
      "ld1b    {z0.b-z3.b}, pn8/z, [%[d]]\n\t"
      "zip     {z0.b-z1.b}, z0.b, z1.b\n\t"
      "zip     {z2.b-z3.b}, z2.b, z3.b\n\t"
      "st1b    {z0.b-z3.b}, pn8, [%[d]]\n\t"
      "addvl   %[d], %[d], #16\n\t"
      "mov     x12, #4\n\t"
      "2:\n\t"
      "mov     x13, %[d]\n\t"
      "addvl   x13, x13, #16\n\t"
      "ld1b    {z0.b-z3.b}, pn8/z, [%[d]]\n\t"
      "ld1b    {z4.b-z7.b}, pn8/z, [%[d], #4, mul vl]\n\t"
      "ld1b    {z8.b-z11.b}, pn8/z, [%[d], #8, mul vl]\n\t"
      "ld1b    {z12.b-z15.b}, pn8/z, [%[d], #12, mul vl]\n\t"
      FS_SME2_Q4_F16_PAIR("0", "1", "z16")
      FS_SME2_Q4_F16_PAIR("2", "3", "z17")
      FS_SME2_Q4_F16_PAIR("4", "5", "z18")
      FS_SME2_Q4_F16_PAIR("6", "7", "z19")
      FS_SME2_Q4_F16_PAIR("8", "9", "z20")
      FS_SME2_Q4_F16_PAIR("10", "11", "z21")
      FS_SME2_Q4_F16_PAIR("12", "13", "z22")
      FS_SME2_Q4_F16_PAIR("14", "15", "z23")
      "mov     z24.d, z1.d\n\t"
      "mov     z25.d, z3.d\n\t"
      "mov     z26.d, z5.d\n\t"
      "mov     z27.d, z7.d\n\t"
      "mov     z28.d, z9.d\n\t"
      "mov     z29.d, z11.d\n\t"
      "mov     z30.d, z13.d\n\t"
      "mov     z31.d, z15.d\n\t"
      FS_SME2_ZIP4_GROUP("z16", "z17", "z18", "z19", "z0", "z1", "z2", "z3")
      FS_SME2_ZIP4_GROUP("z20", "z21", "z22", "z23", "z0", "z1", "z2", "z3")
      "st1b    {z16.b-z19.b}, pn8, [%[d]]\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[d], #4, mul vl]\n\t"
      "ld1b    {z0.b-z3.b}, pn8/z, [x13]\n\t"
      "ld1b    {z4.b-z7.b}, pn8/z, [x13, #4, mul vl]\n\t"
      "ld1b    {z8.b-z11.b}, pn8/z, [x13, #8, mul vl]\n\t"
      "ld1b    {z12.b-z15.b}, pn8/z, [x13, #12, mul vl]\n\t"
      FS_SME2_Q4_F16_PAIR("0", "1", "z16")
      FS_SME2_Q4_F16_PAIR("2", "3", "z17")
      FS_SME2_Q4_F16_PAIR("4", "5", "z18")
      FS_SME2_Q4_F16_PAIR("6", "7", "z19")
      FS_SME2_Q4_F16_PAIR("8", "9", "z20")
      FS_SME2_Q4_F16_PAIR("10", "11", "z21")
      FS_SME2_Q4_F16_PAIR("12", "13", "z22")
      FS_SME2_Q4_F16_PAIR("14", "15", "z23")
      "mov     z0.d, z1.d\n\t"
      "mov     z1.d, z3.d\n\t"
      "mov     z2.d, z5.d\n\t"
      "mov     z3.d, z7.d\n\t"
      "mov     z4.d, z9.d\n\t"
      "mov     z5.d, z11.d\n\t"
      "mov     z6.d, z13.d\n\t"
      "mov     z7.d, z15.d\n\t"
      FS_SME2_ZIP4_GROUP("z16", "z17", "z18", "z19", "z8", "z9", "z10", "z11")
      FS_SME2_ZIP4_GROUP("z20", "z21", "z22", "z23", "z8", "z9", "z10", "z11")
      "st1b    {z16.b-z19.b}, pn8, [%[d], #8, mul vl]\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[d], #12, mul vl]\n\t"
      FS_SME2_ZIP4_GROUP("z24", "z25", "z26", "z27", "z8", "z9", "z10", "z11")
      FS_SME2_ZIP4_GROUP("z28", "z29", "z30", "z31", "z8", "z9", "z10", "z11")
      "st1b    {z24.b-z27.b}, pn8, [x13]\n\t"
      "st1b    {z28.b-z31.b}, pn8, [x13, #4, mul vl]\n\t"
      FS_SME2_ZIP4_GROUP("z0", "z1", "z2", "z3", "z8", "z9", "z10", "z11")
      FS_SME2_ZIP4_GROUP("z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11")
      "st1b    {z0.b-z3.b}, pn8, [x13, #8, mul vl]\n\t"
      "st1b    {z4.b-z7.b}, pn8, [x13, #12, mul vl]\n\t"
      "addvl   %[d], x13, #16\n\t"
      "subs    x12, x12, #1\n\t"
      "b.ne    2b\n\t"
      "subs    %[blocks], %[blocks], #1\n\t"
      "b.ne    1b\n\t"
      "smstop  sm\n\t"
      : [d] "+&r"(d), [blocks] "+&r"(blocks)
      :
      : FS_SME2_CLOBBERS);
}

void fs_sme2_unpack_q4_k_f16_panel(size_t blocks, const void* src, void* dst) {
  if (blocks == 0u) {
    return;
  }
  const auto* s = static_cast<const uint8_t*>(src);
  auto*       d = static_cast<uint8_t*>(dst);
  __asm__ volatile(
      FS_SME2_ASM
      "smstart sm\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      FS_SME2_UNPACK_Q4_K_BLOCKS("%[s]", "%[d]", "%[blocks]")
      "smstop  sm\n\t"
      : [s] "+&r"(s), [d] "+&r"(d), [blocks] "+&r"(blocks)
      :
      : FS_SME2_CLOBBERS);
}

void fs_sme2_pack_q4_k(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                       void* dst) {
  size_t blocks = row_bytes / 144u; /* sizeof(fs_block_q4_k_t) */
  if (blocks == 0u) {
    return;
  }
  const size_t svl     = fs_sme2_svl_bytes();
  uint8_t*     s       = static_cast<uint8_t*>(dst) + blocks * 4u * svl;
  uint8_t*     d       = static_cast<uint8_t*>(dst);
  fs_sme2_pack_bytes(src, src_stride, row_bytes, rows, s);
  __asm__ volatile(
      FS_SME2_ASM
      "smstart sm\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      "1:\n\t"
      /* Copy d (2 vecs) and dmin (2 vecs). */
      "ld1b    {z0.b-z3.b}, pn8/z, [%[s]]\n\t"
      "addvl   %[s], %[s], #4\n\t"
      "st1b    {z0.b-z3.b}, pn8, [%[d]]\n\t"
      "addvl   %[d], %[d], #4\n\t"
      /* Read all 12 packed scale/min vectors before writing 16 unpacked vectors. */
      "ld1b    {z0.b-z3.b}, pn8/z, [%[s]]\n\t"
      "ld1b    {z4.b-z7.b}, pn8/z, [%[s], #4, mul vl]\n\t"
      "ld1b    {z8.b-z11.b}, pn8/z, [%[s], #8, mul vl]\n\t"
      "addvl   %[s], %[s], #12\n\t"
      "mov     z16.b, #63\n\t"
      /* Sub-blocks 0, 1: sc = scales[0..1] & 63, mn = scales[4..5] & 63. */
      "and     z20.d, z0.d, z16.d\n\t"
      "and     z21.d, z4.d, z16.d\n\t"
      "and     z22.d, z1.d, z16.d\n\t"
      "and     z23.d, z5.d, z16.d\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[d]]\n\t"
      /* Sub-blocks 2, 3: sc = scales[2..3] & 63, mn = scales[6..7] & 63. */
      "and     z20.d, z2.d, z16.d\n\t"
      "and     z21.d, z6.d, z16.d\n\t"
      "and     z22.d, z3.d, z16.d\n\t"
      "and     z23.d, z7.d, z16.d\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[d], #4, mul vl]\n\t"
      /* Sub-blocks 4, 5: low 4 bits in scales[8..9], top 2 bits in scales[0..1]/[4..5]. */
      "lsr     z19.b, z0.b, #6\n\t"
      "mov     z20.d, z8.d\n\t"
      "sli     z20.b, z19.b, #4\n\t"
      "lsr     z19.b, z4.b, #6\n\t"
      "lsr     z21.b, z8.b, #4\n\t"
      "sli     z21.b, z19.b, #4\n\t"
      "lsr     z19.b, z1.b, #6\n\t"
      "mov     z22.d, z9.d\n\t"
      "sli     z22.b, z19.b, #4\n\t"
      "lsr     z19.b, z5.b, #6\n\t"
      "lsr     z23.b, z9.b, #4\n\t"
      "sli     z23.b, z19.b, #4\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[d], #8, mul vl]\n\t"
      /* Sub-blocks 6, 7: low 4 bits in scales[10..11], top 2 bits in scales[2..3]/[6..7]. */
      "lsr     z19.b, z2.b, #6\n\t"
      "mov     z20.d, z10.d\n\t"
      "sli     z20.b, z19.b, #4\n\t"
      "lsr     z19.b, z6.b, #6\n\t"
      "lsr     z21.b, z10.b, #4\n\t"
      "sli     z21.b, z19.b, #4\n\t"
      "lsr     z19.b, z3.b, #6\n\t"
      "mov     z22.d, z11.d\n\t"
      "sli     z22.b, z19.b, #4\n\t"
      "lsr     z19.b, z7.b, #6\n\t"
      "lsr     z23.b, z11.b, #4\n\t"
      "sli     z23.b, z19.b, #4\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[d], #12, mul vl]\n\t"
      "addvl   %[d], %[d], #16\n\t"
      /* Four 64-element groups: each reads 32 qs vectors and emits 16 LO then 16 HI vectors. */
      "mov     x12, #4\n\t"
      "2:\n\t"
      "ld1b    {z0.b-z3.b}, pn8/z, [%[s]]\n\t"
      "ld1b    {z4.b-z7.b}, pn8/z, [%[s], #4, mul vl]\n\t"
      "ld1b    {z8.b-z11.b}, pn8/z, [%[s], #8, mul vl]\n\t"
      "ld1b    {z12.b-z15.b}, pn8/z, [%[s], #12, mul vl]\n\t"
      "addvl   %[s], %[s], #16\n\t"
      FS_SME2_Q4_PAIR("0", "1", "z16")
      FS_SME2_Q4_PAIR("2", "3", "z17")
      FS_SME2_Q4_PAIR("4", "5", "z18")
      FS_SME2_Q4_PAIR("6", "7", "z19")
      FS_SME2_Q4_PAIR("8", "9", "z20")
      FS_SME2_Q4_PAIR("10", "11", "z21")
      FS_SME2_Q4_PAIR("12", "13", "z22")
      FS_SME2_Q4_PAIR("14", "15", "z23")
      "st1b    {z16.b-z19.b}, pn8, [%[d]]\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[d], #4, mul vl]\n\t"
      "mov     z24.d, z1.d\n\t"
      "mov     z25.d, z3.d\n\t"
      "mov     z26.d, z5.d\n\t"
      "mov     z27.d, z7.d\n\t"
      "mov     z28.d, z9.d\n\t"
      "mov     z29.d, z11.d\n\t"
      "mov     z30.d, z13.d\n\t"
      "mov     z31.d, z15.d\n\t"
      "ld1b    {z0.b-z3.b}, pn8/z, [%[s]]\n\t"
      "ld1b    {z4.b-z7.b}, pn8/z, [%[s], #4, mul vl]\n\t"
      "ld1b    {z8.b-z11.b}, pn8/z, [%[s], #8, mul vl]\n\t"
      "ld1b    {z12.b-z15.b}, pn8/z, [%[s], #12, mul vl]\n\t"
      "addvl   %[s], %[s], #16\n\t"
      FS_SME2_Q4_PAIR("0", "1", "z16")
      FS_SME2_Q4_PAIR("2", "3", "z17")
      FS_SME2_Q4_PAIR("4", "5", "z18")
      FS_SME2_Q4_PAIR("6", "7", "z19")
      FS_SME2_Q4_PAIR("8", "9", "z20")
      FS_SME2_Q4_PAIR("10", "11", "z21")
      FS_SME2_Q4_PAIR("12", "13", "z22")
      FS_SME2_Q4_PAIR("14", "15", "z23")
      "st1b    {z16.b-z19.b}, pn8, [%[d], #8, mul vl]\n\t"
      "st1b    {z20.b-z23.b}, pn8, [%[d], #12, mul vl]\n\t"
      "addvl   %[d], %[d], #16\n\t"
      "st1b    {z24.b-z27.b}, pn8, [%[d]]\n\t"
      "st1b    {z28.b-z31.b}, pn8, [%[d], #4, mul vl]\n\t"
      "addvl   %[d], %[d], #8\n\t"
      "st1b    {z1.b}, p0, [%[d]]\n\t"
      "st1b    {z3.b}, p0, [%[d], #1, mul vl]\n\t"
      "st1b    {z5.b}, p0, [%[d], #2, mul vl]\n\t"
      "st1b    {z7.b}, p0, [%[d], #3, mul vl]\n\t"
      "st1b    {z9.b}, p0, [%[d], #4, mul vl]\n\t"
      "st1b    {z11.b}, p0, [%[d], #5, mul vl]\n\t"
      "st1b    {z13.b}, p0, [%[d], #6, mul vl]\n\t"
      "st1b    {z15.b}, p0, [%[d], #7, mul vl]\n\t"
      "addvl   %[d], %[d], #8\n\t"
      "subs    x12, x12, #1\n\t"
      "b.ne    2b\n\t"
      "subs    %[blocks], %[blocks], #1\n\t"
      "b.ne    1b\n\t"
      "smstop  sm\n\t"
      : [s] "+&r"(s), [d] "+&r"(d), [blocks] "+&r"(blocks)
      :
      : FS_SME2_CLOBBERS);
}

static inline void neon_zip4_u8(uint8x16_t r0, uint8x16_t r1, uint8x16_t r2, uint8x16_t r3,
                                uint8x16_t& c0, uint8x16_t& c1, uint8x16_t& c2, uint8x16_t& c3) {
  const uint16x8_t t0 = vreinterpretq_u16_u8(vzip1q_u8(r0, r1));
  const uint16x8_t t2 = vreinterpretq_u16_u8(vzip1q_u8(r2, r3));
  c0 = vreinterpretq_u8_u16(vzip1q_u16(t0, t2));
  c1 = vreinterpretq_u8_u16(vzip2q_u16(t0, t2));
  const uint16x8_t t1 = vreinterpretq_u16_u8(vzip2q_u8(r0, r1));
  const uint16x8_t t3 = vreinterpretq_u16_u8(vzip2q_u8(r2, r3));
  c2 = vreinterpretq_u8_u16(vzip1q_u16(t1, t3));
  c3 = vreinterpretq_u8_u16(vzip2q_u16(t1, t3));
}

void fs_sme2_pack_q6_k_f16(const void* src, size_t src_stride, size_t row_bytes, size_t rows,
                           void* dst) {
  const size_t blocks = row_bytes / sizeof(fs_block_q6_k_t);
  if (blocks == 0u) {
    return;
  }
  const size_t svl = fs_sme2_svl_bytes();
  auto*        dst_base = static_cast<uint8_t*>(dst);
  fs_sme2_pack_bytes(src, src_stride, row_bytes, rows, dst_base);

  alignas(64) uint8_t        stack_tmp[210u * 64u];
  std::unique_ptr<uint8_t[]> heap_tmp;
  uint8_t*                   tmp = stack_tmp;
  if (svl > 64u) {
    heap_tmp.reset(new uint8_t[210u * svl]);
    tmp = heap_tmp.get();
  }

  const uint8x16_t m0f  = vdupq_n_u8(0x0fu);
  const uint8x16_t m03  = vdupq_n_u8(0x03u);
  const uint8x16_t vxor = vdupq_n_u8(0x02u);

  for (size_t bi = 0; bi < blocks; ++bi) {
    uint8_t* sb = dst_base + bi * 210u * svl;
    std::memcpy(tmp, sb, 210u * svl);

    /* [0..1]: zip d low/high bytes into F16 halfwords. */
    const uint8_t* d_lo = tmp + 208u * svl;
    const uint8_t* d_hi = tmp + 209u * svl;
    for (size_t c = 0; c < svl; c += 16u) {
      const uint8x16_t lo = vld1q_u8(d_lo + c);
      const uint8x16_t hi = vld1q_u8(d_hi + c);
      vst1q_u8(sb + 2u * c, vzip1q_u8(lo, hi));
      vst1q_u8(sb + 2u * c + 16u, vzip2q_u8(lo, hi));
    }

    /* [2..17]: raw int8_t scales[0..15] transposed across columns. */
    std::memcpy(sb + 2u * svl, tmp + 192u * svl, 16u * svl);

    /* [18..209]: 16 sub-blocks x 4 K-quads x 3 contiguous SVL-byte vectors (ql0, ql1, qh^2).
     * Quarter-column layout: byte (4*cq + t) of ql0 holds cols (cq, q_step+cq), ql1 holds
     * (2*q_step+cq, 3*q_step+cq), and qh holds all 4 quarters' high-2-bit pairs ^ 2. */
    const size_t q_step = svl / 4u;
    for (size_t h = 0; h < 2u; ++h) {
      const uint8_t* raw_ql_h = tmp + (h * 64u) * svl;
      const uint8_t* raw_qh_h = tmp + (128u + h * 32u) * svl;
      for (size_t q = 0; q < 4u; ++q) {
        const uint8_t* raw_ql_q = raw_ql_h + ((q & 1u) * 32u) * svl;
        const bool     hi_nib   = (q >= 2u);
        const int      qh_sh    = static_cast<int>(2u * q);
        auto load_ql = [&](const uint8_t* ptr) -> uint8x16_t {
          const uint8x16_t v = vld1q_u8(ptr);
          return hi_nib ? vshrq_n_u8(v, 4) : vandq_u8(v, m0f);
        };
        auto load_qh = [&](const uint8_t* ptr) -> uint8x16_t {
          uint8x16_t v = vld1q_u8(ptr);
          if (qh_sh == 2) v = vshrq_n_u8(v, 2);
          else if (qh_sh == 4) v = vshrq_n_u8(v, 4);
          else if (qh_sh == 6) v = vshrq_n_u8(v, 6);
          return veorq_u8(vandq_u8(v, m03), vxor);
        };
        for (size_t sq = 0; sq < 2u; ++sq) {
          const size_t s       = h * 8u + q * 2u + sq;
          const size_t ebase   = sq * 16u;
          uint8_t*     sub_dst = sb + (18u + s * 12u) * svl;
          for (size_t g = 0; g < 4u; ++g) {
            const size_t   l0   = ebase + 4u * g;
            const uint8_t* qrow = raw_ql_q + l0 * svl;
            const uint8_t* hrow = raw_qh_h + l0 * svl;
            uint8_t*       qdst = sub_dst + g * 3u * svl;
            if ((q_step % 16u) == 0u) {
              for (size_t b0 = 0; b0 < q_step; b0 += 16u) {
                uint8x16_t ql[4][4], qh[4][4];
                for (size_t qt = 0; qt < 4u; ++qt) {
                  const size_t off = qt * q_step + b0;
                  neon_zip4_u8(load_ql(qrow + 0u * svl + off), load_ql(qrow + 1u * svl + off),
                               load_ql(qrow + 2u * svl + off), load_ql(qrow + 3u * svl + off),
                               ql[qt][0], ql[qt][1], ql[qt][2], ql[qt][3]);
                  neon_zip4_u8(load_qh(hrow + 0u * svl + off), load_qh(hrow + 1u * svl + off),
                               load_qh(hrow + 2u * svl + off), load_qh(hrow + 3u * svl + off),
                               qh[qt][0], qh[qt][1], qh[qt][2], qh[qt][3]);
                }
                for (size_t k = 0; k < 4u; ++k) {
                  const size_t out_off = 4u * b0 + 16u * k;
                  vst1q_u8(qdst + 0u * svl + out_off, vsliq_n_u8(ql[0][k], ql[1][k], 4));
                  vst1q_u8(qdst + 1u * svl + out_off, vsliq_n_u8(ql[2][k], ql[3][k], 4));
                  vst1q_u8(qdst + 2u * svl + out_off,
                           vorrq_u8(vorrq_u8(qh[0][k], vshlq_n_u8(qh[1][k], 2)),
                                    vorrq_u8(vshlq_n_u8(qh[2][k], 4), vshlq_n_u8(qh[3][k], 6))));
                }
              }
            } else {
              for (size_t cq = 0; cq < q_step; ++cq) {
                for (size_t t = 0; t < 4u; ++t) {
                  const uint8_t* qr = qrow + t * svl;
                  const uint8_t* hr = hrow + t * svl;
                  auto get_ql = [&](size_t col) -> uint8_t {
                    return hi_nib ? static_cast<uint8_t>(qr[col] >> 4u)
                                  : static_cast<uint8_t>(qr[col] & 0x0fu);
                  };
                  auto get_qh = [&](size_t col) -> uint8_t {
                    return static_cast<uint8_t>(((hr[col] >> static_cast<unsigned>(qh_sh)) & 3u) ^ 2u);
                  };
                  const size_t idx = 4u * cq + t;
                  const size_t c0 = cq, c1 = cq + q_step, c2 = cq + 2u * q_step, c3 = cq + 3u * q_step;
                  qdst[0u * svl + idx] = static_cast<uint8_t>(get_ql(c0) | (get_ql(c1) << 4u));
                  qdst[1u * svl + idx] = static_cast<uint8_t>(get_ql(c2) | (get_ql(c3) << 4u));
                  qdst[2u * svl + idx] = static_cast<uint8_t>(
                      get_qh(c0) | (get_qh(c1) << 2u) | (get_qh(c2) << 4u) | (get_qh(c3) << 6u));
                }
              }
            }
          }
        }
      }
    }
  }
}

void fs_sme2_unpack_q6_k_f16_panel(size_t blocks, const void* src, void* dst) {
  if (blocks == 0u) {
    return;
  }
  const auto* s = static_cast<const uint8_t*>(src);
  auto*       d = static_cast<uint8_t*>(dst);
  __asm__ volatile(
      FS_SME2_ASM
      "smstart sm\n\t"
      "ptrue   p0.b\n\t"
      "ptrue   pn8.b\n\t"
      FS_SME2_UNPACK_Q6_K_BLOCKS("%[s]", "%[d]", "%[blocks]")
      "smstop  sm\n\t"
      : [s] "+&r"(s), [d] "+&r"(d), [blocks] "+&r"(blocks)
      :
      : FS_SME2_CLOBBERS);
}

/* One dequantized Q4_0 element column in z4-z7: half HALF of the nibble vector in z16. */
#define FS_SME2_Q4_COLUMN(HALF)                    \
  "luti4   {z4.s-z7.s}, zt0, z16[" HALF "]\n\t"    \
  FS_SME2_SCALE_COLS

#define FS_SME2_Q4_STEP(A, HALF)                   \
  FS_SME2_Q4_COLUMN(HALF)                          \
  FS_SME2_MOPA_X4("fmopa", "s", A)

void fs_sme2_gemm_q4_0(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                       size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   "ldr     zt0, [%[table]]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t" FS_SME2_BLOCK_SCALES
                   "mov     x13, #8\n\t"
                   "3:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b}, p0/z, [x9]\n\t"
                   FS_SME2_Q4_STEP("z0", "0")
                   FS_SME2_Q4_STEP("z1", "1")
                   "ld1b    {z16.b}, p0/z, [x9, #1, mul vl]\n\t"
                   FS_SME2_Q4_STEP("z2", "0")
                   FS_SME2_Q4_STEP("z3", "1")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #2\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume), [table] "r"(kNibbleValues)
                   : FS_SME2_CLOBBERS);
}

/* Super-block d (z8-z11) and -dmin (z12-z15); x14 -> unpacked sc/mn, x9 -> nibbles. */
#define FS_SME2_Q4_K_SUPER_SCALES                  \
  "ld1b    {z16.b-z17.b}, pn8/z, [x9]\n\t"         \
  "addvl   x9, x9, #2\n\t"                         \
  "zip     {z16.b-z17.b}, z16.b, z17.b\n\t"        \
  "uunpk   {z8.s-z11.s}, {z16.h-z17.h}\n\t"        \
  "fcvt    z8.s, p0/m, z8.h\n\t"                   \
  "fcvt    z9.s, p0/m, z9.h\n\t"                   \
  "fcvt    z10.s, p0/m, z10.h\n\t"                 \
  "fcvt    z11.s, p0/m, z11.h\n\t"                 \
  "ld1b    {z16.b-z17.b}, pn8/z, [x9]\n\t"         \
  "addvl   x9, x9, #2\n\t"                         \
  "zip     {z16.b-z17.b}, z16.b, z17.b\n\t"        \
  "uunpk   {z12.s-z15.s}, {z16.h-z17.h}\n\t"       \
  "fcvt    z12.s, p0/m, z12.h\n\t"                 \
  "fcvt    z13.s, p0/m, z13.h\n\t"                 \
  "fcvt    z14.s, p0/m, z14.h\n\t"                 \
  "fcvt    z15.s, p0/m, z15.h\n\t"                 \
  "fneg    z12.s, p0/m, z12.s\n\t"                 \
  "fneg    z13.s, p0/m, z13.s\n\t"                 \
  "fneg    z14.s, p0/m, z14.s\n\t"                 \
  "fneg    z15.s, p0/m, z15.s\n\t"                 \
  "mov     x14, x9\n\t"                            \
  "addvl   x9, x9, #16\n\t"

/* Sub-block scale d_s = d * sc in z20-z23, negated min -m_s = (-dmin) * mn in z24-z27. */
#define FS_SME2_Q4_K_SUB_SCALES                    \
  "ld1b    {z20.s}, p0/z, [x14]\n\t"               \
  "ld1b    {z21.s}, p0/z, [x14, #1, mul vl]\n\t"   \
  "ld1b    {z22.s}, p0/z, [x14, #2, mul vl]\n\t"   \
  "ld1b    {z23.s}, p0/z, [x14, #3, mul vl]\n\t"   \
  "scvtf   {z20.s-z23.s}, {z20.s-z23.s}\n\t"       \
  "fmul    z20.s, z20.s, z8.s\n\t"                 \
  "fmul    z21.s, z21.s, z9.s\n\t"                 \
  "fmul    z22.s, z22.s, z10.s\n\t"                \
  "fmul    z23.s, z23.s, z11.s\n\t"                \
  "ld1b    {z24.s}, p0/z, [x14, #4, mul vl]\n\t"   \
  "ld1b    {z25.s}, p0/z, [x14, #5, mul vl]\n\t"   \
  "ld1b    {z26.s}, p0/z, [x14, #6, mul vl]\n\t"   \
  "ld1b    {z27.s}, p0/z, [x14, #7, mul vl]\n\t"   \
  "addvl   x14, x14, #2\n\t"                       \
  "scvtf   {z24.s-z27.s}, {z24.s-z27.s}\n\t"       \
  "fmul    z24.s, z24.s, z12.s\n\t"                \
  "fmul    z25.s, z25.s, z13.s\n\t"                \
  "fmul    z26.s, z26.s, z14.s\n\t"                \
  "fmul    z27.s, z27.s, z15.s\n\t"

/* One dequantized Q4_K element column in z4-z7: fma(q, d_s, -m_s). */
#define FS_SME2_Q4_K_COLUMN(HALF)                  \
  "luti4   {z4.s-z7.s}, zt0, z16[" HALF "]\n\t"    \
  "fmad    z4.s, p0/m, z20.s, z24.s\n\t"           \
  "fmad    z5.s, p0/m, z21.s, z25.s\n\t"           \
  "fmad    z6.s, p0/m, z22.s, z26.s\n\t"           \
  "fmad    z7.s, p0/m, z23.s, z27.s\n\t"

#define FS_SME2_Q4_K_STEP(A, HALF)                 \
  FS_SME2_Q4_K_COLUMN(HALF)                        \
  FS_SME2_MOPA_X4("fmopa", "s", A)

void fs_sme2_gemm_q4_k(size_t steps, const void* a, const void* b, float* out, size_t out_stride,
                       size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   "ldr     zt0, [%[table]]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t" FS_SME2_Q4_K_SUPER_SCALES
                   "mov     x12, #8\n\t"
                   "3:\n\t" FS_SME2_Q4_K_SUB_SCALES
                   "mov     x13, #8\n\t"
                   "4:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b}, p0/z, [x9]\n\t"
                   FS_SME2_Q4_K_STEP("z0", "0")
                   FS_SME2_Q4_K_STEP("z1", "1")
                   "ld1b    {z16.b}, p0/z, [x9, #1, mul vl]\n\t"
                   FS_SME2_Q4_K_STEP("z2", "0")
                   FS_SME2_Q4_K_STEP("z3", "1")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #2\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    4b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume), [table] "r"(kUnsignedNibbleValues)
                   : FS_SME2_CLOBBERS);
}

/* One 2-way F16 -> F32 FMOPA step: decodes 64 cols x 2 K-elements from nibble vector ZN. */
#define FS_SME2_Q4_0_F16_STEP(A, ZN)               \
  "luti4   {z4.h-z5.h}, zt0, " ZN "[0]\n\t"        \
  "luti4   {z6.h-z7.h}, zt0, " ZN "[1]\n\t"        \
  "fmul    z4.h, z4.h, z20.h\n\t"                  \
  "fmul    z5.h, z5.h, z21.h\n\t"                  \
  "fmul    z6.h, z6.h, z22.h\n\t"                  \
  "fmul    z7.h, z7.h, z23.h\n\t"                  \
  FS_SME2_MOPA_X4("fmopa", "h", A)

#define FS_SME2_Q4_K_F16_STEP(A, ZN)               \
  "luti4   {z4.h-z5.h}, zt0, " ZN "[0]\n\t"        \
  "luti4   {z6.h-z7.h}, zt0, " ZN "[1]\n\t"        \
  "fmad    z4.h, p0/m, z20.h, z24.h\n\t"           \
  "fmad    z5.h, p0/m, z21.h, z25.h\n\t"           \
  "fmad    z6.h, p0/m, z22.h, z26.h\n\t"           \
  "fmad    z7.h, p0/m, z23.h, z27.h\n\t"           \
  FS_SME2_MOPA_X4("fmopa", "h", A)

void fs_sme2_gemm_q4_0_f16(size_t steps, const void* a, const void* b, float* out,
                           size_t out_stride, size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   "ldr     zt0, [%[table]]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   "ld1h    {z16.h-z17.h}, pn8/z, [x9]\n\t"
                   "addvl   x9, x9, #2\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "mov     x13, #4\n\t"
                   "3:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q4_0_F16_STEP("z0", "z16")
                   FS_SME2_Q4_0_F16_STEP("z1", "z17")
                   FS_SME2_Q4_0_F16_STEP("z2", "z18")
                   FS_SME2_Q4_0_F16_STEP("z3", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #4\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume), [table] "r"(kSignedNibbleF16)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_q4_k_f16(size_t steps, const void* a, const void* b, float* out,
                           size_t out_stride, size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   "ldr     zt0, [%[table]]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   /* Scales live in [0..31] (x14); nibbles live in [32..159] (x9). */
                   "mov     x14, x9\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "mov     x12, #8\n\t"
                   "3:\n\t"
                   "ld1h    {z16.h-z19.h}, pn8/z, [x14]\n\t"
                   "addvl   x14, x14, #4\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "zip1    z24.h, z18.h, z18.h\n\t"
                   "zip2    z25.h, z18.h, z18.h\n\t"
                   "zip1    z26.h, z19.h, z19.h\n\t"
                   "zip2    z27.h, z19.h, z19.h\n\t"
                   "mov     x13, #4\n\t"
                   "4:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q4_K_F16_STEP("z0", "z16")
                   FS_SME2_Q4_K_F16_STEP("z1", "z17")
                   FS_SME2_Q4_K_F16_STEP("z2", "z18")
                   FS_SME2_Q4_K_F16_STEP("z3", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #4\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    4b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume), [table] "r"(kUnsignedNibbleF16)
                   : FS_SME2_CLOBBERS);
}

#define FS_SME2_Q6_K_F16_STEP(A, ZLO, ZHI)         \
  "sunpk   {z4.h-z7.h}, {" ZLO ".b-" ZHI ".b}\n\t" \
  "scvtf   z4.h, p0/m, z4.h\n\t"                   \
  "scvtf   z5.h, p0/m, z5.h\n\t"                   \
  "scvtf   z6.h, p0/m, z6.h\n\t"                   \
  "scvtf   z7.h, p0/m, z7.h\n\t"                   \
  "fmul    z4.h, z4.h, z20.h\n\t"                  \
  "fmul    z5.h, z5.h, z21.h\n\t"                  \
  "fmul    z6.h, z6.h, z22.h\n\t"                  \
  "fmul    z7.h, z7.h, z23.h\n\t"                  \
  FS_SME2_MOPA_X4("fmopa", "h", A)

void fs_sme2_gemm_q6_k_f16(size_t steps, const void* a, const void* b, float* out,
                           size_t out_stride, size_t rows, size_t cols, bool resume) {
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   /* Scales live in [0..31] (x14); signed 6-bit pairs live in [32..287] (x9). */
                   "mov     x14, x9\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "mov     x12, #16\n\t"
                   "3:\n\t"
                   "ld1h    {z16.h-z17.h}, pn8/z, [x14]\n\t"
                   "addvl   x14, x14, #2\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "mov     x13, #2\n\t"
                   "4:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q6_K_F16_STEP("z0", "z16", "z17")
                   FS_SME2_Q6_K_F16_STEP("z1", "z18", "z19")
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9, #4, mul vl]\n\t"
                   FS_SME2_Q6_K_F16_STEP("z2", "z16", "z17")
                   FS_SME2_Q6_K_F16_STEP("z3", "z18", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #8\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    4b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_q4_0_f16_compact(size_t steps, const void* a, const void* b_compact,
                                   void* b_scratch, float* out, size_t out_stride, size_t rows,
                                   size_t cols, bool resume) {
  if (steps == 0u || rows == 0u || cols == 0u) {
    return;
  }
  const void* b = b_scratch;
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   "mov     x9, %[b_src]\n\t"
                   "mov     x14, %[b]\n\t"
                   "mov     x10, %[steps]\n\t"
                   FS_SME2_UNPACK_Q4_0_BLOCKS("x9", "x14", "x10")
                   "ldr     zt0, [%[table]]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   "ld1h    {z16.h-z17.h}, pn8/z, [x9]\n\t"
                   "addvl   x9, x9, #2\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "mov     x13, #4\n\t"
                   "3:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q4_0_F16_STEP("z0", "z16")
                   FS_SME2_Q4_0_F16_STEP("z1", "z17")
                   FS_SME2_Q4_0_F16_STEP("z2", "z18")
                   FS_SME2_Q4_0_F16_STEP("z3", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #4\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume), [table] "r"(kSignedNibbleF16),
                     [b_src] "r"(b_compact)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_q4_k_f16_compact(size_t steps, const void* a, const void* b_compact,
                                   void* b_scratch, float* out, size_t out_stride, size_t rows,
                                   size_t cols, bool resume) {
  if (steps == 0u || rows == 0u || cols == 0u) {
    return;
  }
  const void* b = b_scratch;
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   "mov     x9, %[b_src]\n\t"
                   "mov     x14, %[b]\n\t"
                   "mov     x10, %[steps]\n\t"
                   FS_SME2_UNPACK_Q4_K_BLOCKS("x9", "x14", "x10")
                   "ldr     zt0, [%[table]]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   "mov     x14, x9\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "mov     x12, #8\n\t"
                   "3:\n\t"
                   "ld1h    {z16.h-z19.h}, pn8/z, [x14]\n\t"
                   "addvl   x14, x14, #4\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "zip1    z24.h, z18.h, z18.h\n\t"
                   "zip2    z25.h, z18.h, z18.h\n\t"
                   "zip1    z26.h, z19.h, z19.h\n\t"
                   "zip2    z27.h, z19.h, z19.h\n\t"
                   "mov     x13, #4\n\t"
                   "4:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q4_K_F16_STEP("z0", "z16")
                   FS_SME2_Q4_K_F16_STEP("z1", "z17")
                   FS_SME2_Q4_K_F16_STEP("z2", "z18")
                   FS_SME2_Q4_K_F16_STEP("z3", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #4\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    4b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume), [table] "r"(kUnsignedNibbleF16),
                     [b_src] "r"(b_compact)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_q6_k_f16_compact(size_t steps, const void* a, const void* b_compact,
                                   void* b_scratch, float* out, size_t out_stride, size_t rows,
                                   size_t cols, bool resume) {
  if (steps == 0u || rows == 0u || cols == 0u) {
    return;
  }
  const void* b = b_scratch;
  __asm__ volatile(FS_SME2_ASM FS_SME2_GEMM_ENTER
                   "mov     x9, %[b_src]\n\t"
                   "mov     x14, %[b]\n\t"
                   "mov     x10, %[steps]\n\t"
                   FS_SME2_UNPACK_Q6_K_BLOCKS("x9", "x14", "x10")
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   "mov     x14, x9\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "mov     x12, #16\n\t"
                   "3:\n\t"
                   "ld1h    {z16.h-z17.h}, pn8/z, [x14]\n\t"
                   "addvl   x14, x14, #2\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "mov     x13, #2\n\t"
                   "4:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q6_K_F16_STEP("z0", "z16", "z17")
                   FS_SME2_Q6_K_F16_STEP("z1", "z18", "z19")
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9, #4, mul vl]\n\t"
                   FS_SME2_Q6_K_F16_STEP("z2", "z16", "z17")
                   FS_SME2_Q6_K_F16_STEP("z3", "z18", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #8\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    4b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END("", FS_SME2_NO_UNIT)
                   : FS_SME2_GEMM_OPERANDS
                   : FS_SME2_GEMM_INPUTS, [resume] "r"(resume), [b_src] "r"(b_compact)
                   : FS_SME2_CLOBBERS);
}

#define FS_SME2_NEXT_PANEL_PREFETCH                  \
  "cmp     %[n_rem], x11, lsl #2\n\t"                \
  "b.ls    41f\n\t"                                  \
  "add     x14, %[b_src], %[b_stride]\n\t"           \
  "prfm    pldl2strm, [x14]\n\t"                     \
  "prfm    pldl2strm, [x14, #256]\n\t"               \
  "41:\n\t"

void fs_sme2_gemm_q4_0_f16_compact_panels(size_t steps, const void* a_base, const void* b_compact,
                                          size_t b_panel_stride, void* b_scratch, float* out_base,
                                          size_t out_stride, size_t rows_in, size_t n_dim,
                                          bool resume) {
  if (steps == 0u || rows_in == 0u || n_dim == 0u) {
    return;
  }
  const void* a         = a_base;
  float*      out       = out_base;
  size_t      rows      = rows_in;
  const auto* b_src     = static_cast<const uint8_t*>(b_compact);
  auto*       out_panel = reinterpret_cast<uint8_t*>(out_base);
  size_t      n_rem     = n_dim;
  const void* b         = b_scratch;
  __asm__ volatile(FS_SME2_ASM
                   "smstart\n\t"
                   "ptrue   p0.b\n\t"
                   "ptrue   pn8.b\n\t"
                   "cntw    x11\n\t"
                   "ldr     zt0, [%[table]]\n\t"
                   "40:\n\t"
                   "whilelo pn9.s, xzr, %[n_rem], vlx4\n\t"
                   "mov     x9, %[b_src]\n\t"
                   "mov     x14, %[b]\n\t"
                   "mov     x10, %[steps]\n\t"
                   FS_SME2_UNPACK_Q4_0_BLOCKS("x9", "x14", "x10")
                   FS_SME2_NEXT_PANEL_PREFETCH
                   "mov     %[a], %[a_base]\n\t"
                   "mov     %[out], %[out_panel]\n\t"
                   "mov     %[rows], %[rows_in]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   "ld1h    {z16.h-z17.h}, pn8/z, [x9]\n\t"
                   "addvl   x9, x9, #2\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "mov     x13, #4\n\t"
                   "3:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q4_0_F16_STEP("z0", "z16")
                   FS_SME2_Q4_0_F16_STEP("z1", "z17")
                   FS_SME2_Q4_0_F16_STEP("z2", "z18")
                   FS_SME2_Q4_0_F16_STEP("z3", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #4\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END_BODY("", FS_SME2_NO_UNIT)
                   "add     %[b_src], %[b_src], %[b_stride]\n\t"
                   "addvl   %[out_panel], %[out_panel], #4\n\t"
                   "subs    %[n_rem], %[n_rem], x11, lsl #2\n\t"
                   "b.gt    40b\n\t"
                   "smstop\n\t"
                   : [a] "+&r"(a), [out] "+&r"(out), [rows] "+&r"(rows), [b_src] "+&r"(b_src),
                     [out_panel] "+&r"(out_panel), [n_rem] "+&r"(n_rem)
                   : [a_base] "r"(a_base), [rows_in] "r"(rows_in), [steps] "r"(steps), [b] "r"(b),
                     [b_stride] "r"(b_panel_stride), [ostride] "r"(out_stride),
                     [resume] "r"(resume), [table] "r"(kSignedNibbleF16)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_q4_k_f16_compact_panels(size_t steps, const void* a_base, const void* b_compact,
                                          size_t b_panel_stride, void* b_scratch, float* out_base,
                                          size_t out_stride, size_t rows_in, size_t n_dim,
                                          bool resume) {
  if (steps == 0u || rows_in == 0u || n_dim == 0u) {
    return;
  }
  const void* a         = a_base;
  float*      out       = out_base;
  size_t      rows      = rows_in;
  const auto* b_src     = static_cast<const uint8_t*>(b_compact);
  auto*       out_panel = reinterpret_cast<uint8_t*>(out_base);
  size_t      n_rem     = n_dim;
  const void* b         = b_scratch;
  __asm__ volatile(FS_SME2_ASM
                   "smstart\n\t"
                   "ptrue   p0.b\n\t"
                   "ptrue   pn8.b\n\t"
                   "cntw    x11\n\t"
                   "ldr     zt0, [%[table]]\n\t"
                   "40:\n\t"
                   "whilelo pn9.s, xzr, %[n_rem], vlx4\n\t"
                   "mov     x9, %[b_src]\n\t"
                   "mov     x14, %[b]\n\t"
                   "mov     x10, %[steps]\n\t"
                   FS_SME2_UNPACK_Q4_K_BLOCKS("x9", "x14", "x10")
                   FS_SME2_NEXT_PANEL_PREFETCH
                   "mov     %[a], %[a_base]\n\t"
                   "mov     %[out], %[out_panel]\n\t"
                   "mov     %[rows], %[rows_in]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   "mov     x14, x9\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "mov     x12, #8\n\t"
                   "3:\n\t"
                   "ld1h    {z16.h-z19.h}, pn8/z, [x14]\n\t"
                   "addvl   x14, x14, #4\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "zip1    z24.h, z18.h, z18.h\n\t"
                   "zip2    z25.h, z18.h, z18.h\n\t"
                   "zip1    z26.h, z19.h, z19.h\n\t"
                   "zip2    z27.h, z19.h, z19.h\n\t"
                   "mov     x13, #4\n\t"
                   "4:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q4_K_F16_STEP("z0", "z16")
                   FS_SME2_Q4_K_F16_STEP("z1", "z17")
                   FS_SME2_Q4_K_F16_STEP("z2", "z18")
                   FS_SME2_Q4_K_F16_STEP("z3", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #4\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    4b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END_BODY("", FS_SME2_NO_UNIT)
                   "add     %[b_src], %[b_src], %[b_stride]\n\t"
                   "addvl   %[out_panel], %[out_panel], #4\n\t"
                   "subs    %[n_rem], %[n_rem], x11, lsl #2\n\t"
                   "b.gt    40b\n\t"
                   "smstop\n\t"
                   : [a] "+&r"(a), [out] "+&r"(out), [rows] "+&r"(rows), [b_src] "+&r"(b_src),
                     [out_panel] "+&r"(out_panel), [n_rem] "+&r"(n_rem)
                   : [a_base] "r"(a_base), [rows_in] "r"(rows_in), [steps] "r"(steps), [b] "r"(b),
                     [b_stride] "r"(b_panel_stride), [ostride] "r"(out_stride),
                     [resume] "r"(resume), [table] "r"(kUnsignedNibbleF16)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemm_q6_k_f16_compact_panels(size_t steps, const void* a_base, const void* b_compact,
                                          size_t b_panel_stride, void* b_scratch, float* out_base,
                                          size_t out_stride, size_t rows_in, size_t n_dim,
                                          bool resume) {
  if (steps == 0u || rows_in == 0u || n_dim == 0u) {
    return;
  }
  const void* a         = a_base;
  float*      out       = out_base;
  size_t      rows      = rows_in;
  const auto* b_src     = static_cast<const uint8_t*>(b_compact);
  auto*       out_panel = reinterpret_cast<uint8_t*>(out_base);
  size_t      n_rem     = n_dim;
  const void* b         = b_scratch;
  __asm__ volatile(FS_SME2_ASM
                   "smstart\n\t"
                   "ptrue   p0.b\n\t"
                   "ptrue   pn8.b\n\t"
                   "cntw    x11\n\t"
                   "40:\n\t"
                   "whilelo pn9.s, xzr, %[n_rem], vlx4\n\t"
                   "mov     x9, %[b_src]\n\t"
                   "mov     x14, %[b]\n\t"
                   "mov     x10, %[steps]\n\t"
                   FS_SME2_UNPACK_Q6_K_BLOCKS("x9", "x14", "x10")
                   FS_SME2_NEXT_PANEL_PREFETCH
                   "mov     %[a], %[a_base]\n\t"
                   "mov     %[out], %[out_panel]\n\t"
                   "mov     %[rows], %[rows_in]\n\t"
                   FS_SME2_PANEL_BEGIN
                   FS_SME2_PANEL_RESUME
                   "2:\n\t"
                   "mov     x14, x9\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "addvl   x9, x9, #16\n\t"
                   "mov     x12, #16\n\t"
                   "3:\n\t"
                   "ld1h    {z16.h-z17.h}, pn8/z, [x14]\n\t"
                   "addvl   x14, x14, #2\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "mov     x13, #2\n\t"
                   "4:\n\t"
                   "ld1w    {z0.s-z3.s}, pn8/z, [%[a]]\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9]\n\t"
                   FS_SME2_Q6_K_F16_STEP("z0", "z16", "z17")
                   FS_SME2_Q6_K_F16_STEP("z1", "z18", "z19")
                   "ld1b    {z16.b-z19.b}, pn8/z, [x9, #4, mul vl]\n\t"
                   FS_SME2_Q6_K_F16_STEP("z2", "z16", "z17")
                   FS_SME2_Q6_K_F16_STEP("z3", "z18", "z19")
                   "addvl   %[a], %[a], #4\n\t"
                   "addvl   x9, x9, #8\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    4b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x10, x10, #1\n\t"
                   "b.ne    2b\n\t"
                   FS_SME2_PANEL_END_BODY("", FS_SME2_NO_UNIT)
                   "add     %[b_src], %[b_src], %[b_stride]\n\t"
                   "addvl   %[out_panel], %[out_panel], #4\n\t"
                   "subs    %[n_rem], %[n_rem], x11, lsl #2\n\t"
                   "b.gt    40b\n\t"
                   "smstop\n\t"
                   : [a] "+&r"(a), [out] "+&r"(out), [rows] "+&r"(rows), [b_src] "+&r"(b_src),
                     [out_panel] "+&r"(out_panel), [n_rem] "+&r"(n_rem)
                   : [a_base] "r"(a_base), [rows_in] "r"(rows_in), [steps] "r"(steps), [b] "r"(b),
                     [b_stride] "r"(b_panel_stride), [ostride] "r"(out_stride),
                     [resume] "r"(resume)
                   : FS_SME2_CLOBBERS);
}

#define FS_SME2_GEMV_F16_ACC                       \
  "fmlalb  z28.s, z4.h, z0.h\n\t"                  \
  "fmlalt  z28.s, z4.h, z0.h\n\t"                  \
  "fmlalb  z29.s, z5.h, z0.h\n\t"                  \
  "fmlalt  z29.s, z5.h, z0.h\n\t"                  \
  "fmlalb  z30.s, z6.h, z0.h\n\t"                  \
  "fmlalt  z30.s, z6.h, z0.h\n\t"                  \
  "fmlalb  z31.s, z7.h, z0.h\n\t"                  \
  "fmlalt  z31.s, z7.h, z0.h\n\t"

#define FS_SME2_GEMV_Q4_0_F16_STEP(ZN, XOFF)       \
  "ld1rw   {z0.s}, p0/z, [%[x], #" XOFF "]\n\t"    \
  "luti4   {z4.h-z5.h}, zt0, " ZN "[0]\n\t"        \
  "luti4   {z6.h-z7.h}, zt0, " ZN "[1]\n\t"        \
  "fmul    z4.h, z4.h, z20.h\n\t"                  \
  "fmul    z5.h, z5.h, z21.h\n\t"                  \
  "fmul    z6.h, z6.h, z22.h\n\t"                  \
  "fmul    z7.h, z7.h, z23.h\n\t"                  \
  FS_SME2_GEMV_F16_ACC

#define FS_SME2_GEMV_Q4_K_F16_STEP(ZN, XOFF)       \
  "ld1rw   {z0.s}, p0/z, [%[x], #" XOFF "]\n\t"    \
  "luti4   {z4.h-z5.h}, zt0, " ZN "[0]\n\t"        \
  "luti4   {z6.h-z7.h}, zt0, " ZN "[1]\n\t"        \
  "fmad    z4.h, p0/m, z20.h, z24.h\n\t"           \
  "fmad    z5.h, p0/m, z21.h, z25.h\n\t"           \
  "fmad    z6.h, p0/m, z22.h, z26.h\n\t"           \
  "fmad    z7.h, p0/m, z23.h, z27.h\n\t"           \
  FS_SME2_GEMV_F16_ACC

void fs_sme2_gemv_q4_0_f16(size_t blocks, const uint16_t* x, const void* b, float* out,
                           size_t cols) {
  __asm__ volatile(FS_SME2_ASM
                   "smstart\n\t"
                   "ptrue   p0.b\n\t"
                   "ptrue   pn8.b\n\t"
                   "whilelo pn9.s, xzr, %[cols], vlx4\n\t"
                   "ldr     zt0, [%[table]]\n\t"
                   "mov     z28.s, #0\n\t"
                   "mov     z29.s, #0\n\t"
                   "mov     z30.s, #0\n\t"
                   "mov     z31.s, #0\n\t"
                   "1:\n\t"
                   "ld1h    {z16.h-z17.h}, pn8/z, [%[b]]\n\t"
                   "addvl   %[b], %[b], #2\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "mov     x13, #4\n\t"
                   "2:\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [%[b]]\n\t"
                   "addvl   %[b], %[b], #4\n\t"
                   FS_SME2_GEMV_Q4_0_F16_STEP("z16", "0")
                   FS_SME2_GEMV_Q4_0_F16_STEP("z17", "4")
                   FS_SME2_GEMV_Q4_0_F16_STEP("z18", "8")
                   FS_SME2_GEMV_Q4_0_F16_STEP("z19", "12")
                   "add     %[x], %[x], #16\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    2b\n\t"
                   "subs    %[blocks], %[blocks], #1\n\t"
                   "b.ne    1b\n\t"
                   "st1w    {z28.s-z31.s}, pn9, [%[out]]\n\t"
                   "smstop\n\t"
                   : [blocks] "+&r"(blocks), [x] "+&r"(x), [b] "+&r"(b)
                   : [out] "r"(out), [cols] "r"(cols), [table] "r"(kSignedNibbleF16)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemv_q4_k_f16(size_t blocks, const uint16_t* x, const void* b, float* out,
                           size_t cols) {
  __asm__ volatile(FS_SME2_ASM
                   "smstart\n\t"
                   "ptrue   p0.b\n\t"
                   "ptrue   pn8.b\n\t"
                   "whilelo pn9.s, xzr, %[cols], vlx4\n\t"
                   "ldr     zt0, [%[table]]\n\t"
                   "mov     z28.s, #0\n\t"
                   "mov     z29.s, #0\n\t"
                   "mov     z30.s, #0\n\t"
                   "mov     z31.s, #0\n\t"
                   "1:\n\t"
                   "mov     x14, %[b]\n\t"
                   "addvl   %[b], %[b], #16\n\t"
                   "addvl   %[b], %[b], #16\n\t"
                   "mov     x12, #8\n\t"
                   "2:\n\t"
                   "ld1h    {z16.h-z19.h}, pn8/z, [x14]\n\t"
                   "addvl   x14, x14, #4\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "zip1    z24.h, z18.h, z18.h\n\t"
                   "zip2    z25.h, z18.h, z18.h\n\t"
                   "zip1    z26.h, z19.h, z19.h\n\t"
                   "zip2    z27.h, z19.h, z19.h\n\t"
                   "mov     x13, #4\n\t"
                   "3:\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [%[b]]\n\t"
                   "addvl   %[b], %[b], #4\n\t"
                   FS_SME2_GEMV_Q4_K_F16_STEP("z16", "0")
                   FS_SME2_GEMV_Q4_K_F16_STEP("z17", "4")
                   FS_SME2_GEMV_Q4_K_F16_STEP("z18", "8")
                   FS_SME2_GEMV_Q4_K_F16_STEP("z19", "12")
                   "add     %[x], %[x], #16\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    2b\n\t"
                   "subs    %[blocks], %[blocks], #1\n\t"
                   "b.ne    1b\n\t"
                   "st1w    {z28.s-z31.s}, pn9, [%[out]]\n\t"
                   "smstop\n\t"
                   : [blocks] "+&r"(blocks), [x] "+&r"(x), [b] "+&r"(b)
                   : [out] "r"(out), [cols] "r"(cols), [table] "r"(kUnsignedNibbleF16)
                   : FS_SME2_CLOBBERS);
}

#define FS_SME2_GEMV_Q6_K_F16_STEP(ZLO, ZHI, XOFF) \
  "ld1rw   {z0.s}, p0/z, [%[x], #" XOFF "]\n\t"    \
  "sunpk   {z4.h-z7.h}, {" ZLO ".b-" ZHI ".b}\n\t" \
  "scvtf   z4.h, p0/m, z4.h\n\t"                   \
  "scvtf   z5.h, p0/m, z5.h\n\t"                   \
  "scvtf   z6.h, p0/m, z6.h\n\t"                   \
  "scvtf   z7.h, p0/m, z7.h\n\t"                   \
  "fmul    z4.h, z4.h, z20.h\n\t"                  \
  "fmul    z5.h, z5.h, z21.h\n\t"                  \
  "fmul    z6.h, z6.h, z22.h\n\t"                  \
  "fmul    z7.h, z7.h, z23.h\n\t"                  \
  FS_SME2_GEMV_F16_ACC

void fs_sme2_gemv_q6_k_f16(size_t blocks, const uint16_t* x, const void* b, float* out,
                           size_t cols) {
  __asm__ volatile(FS_SME2_ASM
                   "smstart\n\t"
                   "ptrue   p0.b\n\t"
                   "ptrue   pn8.b\n\t"
                   "whilelo pn9.s, xzr, %[cols], vlx4\n\t"
                   "mov     z28.s, #0\n\t"
                   "mov     z29.s, #0\n\t"
                   "mov     z30.s, #0\n\t"
                   "mov     z31.s, #0\n\t"
                   "1:\n\t"
                   "mov     x14, %[b]\n\t"
                   "addvl   %[b], %[b], #16\n\t"
                   "addvl   %[b], %[b], #16\n\t"
                   "mov     x12, #16\n\t"
                   "2:\n\t"
                   "ld1h    {z16.h-z17.h}, pn8/z, [x14]\n\t"
                   "addvl   x14, x14, #2\n\t"
                   "zip1    z20.h, z16.h, z16.h\n\t"
                   "zip2    z21.h, z16.h, z16.h\n\t"
                   "zip1    z22.h, z17.h, z17.h\n\t"
                   "zip2    z23.h, z17.h, z17.h\n\t"
                   "mov     x13, #2\n\t"
                   "3:\n\t"
                   "ld1b    {z16.b-z19.b}, pn8/z, [%[b]]\n\t"
                   FS_SME2_GEMV_Q6_K_F16_STEP("z16", "z17", "0")
                   FS_SME2_GEMV_Q6_K_F16_STEP("z18", "z19", "4")
                   "ld1b    {z16.b-z19.b}, pn8/z, [%[b], #4, mul vl]\n\t"
                   FS_SME2_GEMV_Q6_K_F16_STEP("z16", "z17", "8")
                   FS_SME2_GEMV_Q6_K_F16_STEP("z18", "z19", "12")
                   "addvl   %[b], %[b], #8\n\t"
                   "add     %[x], %[x], #16\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    2b\n\t"
                   "subs    %[blocks], %[blocks], #1\n\t"
                   "b.ne    1b\n\t"
                   "st1w    {z28.s-z31.s}, pn9, [%[out]]\n\t"
                   "smstop\n\t"
                   : [blocks] "+&r"(blocks), [x] "+&r"(x), [b] "+&r"(b)
                   : [out] "r"(out), [cols] "r"(cols)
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

#define FS_SME2_STORE_COLUMN(OFF) "st1w    {z4.s-z7.s}, pn8, [%[dst], #" OFF ", mul vl]\n\t"

void fs_sme2_expand_q4_0(size_t blocks, const void* packed, float* dst) {
  __asm__ volatile(FS_SME2_ASM
                   "smstart\n\t"
                   "ptrue   p0.b\n\t"
                   "ptrue   pn8.b\n\t"
                   "ldr     zt0, [%[table]]\n\t"
                   "mov     x9, %[packed]\n\t"
                   "1:\n\t" FS_SME2_BLOCK_SCALES
                   "mov     x13, #8\n\t"
                   "2:\n\t"
                   "ld1b    {z16.b}, p0/z, [x9]\n\t"
                   FS_SME2_Q4_COLUMN("0") FS_SME2_STORE_COLUMN("0")
                   FS_SME2_Q4_COLUMN("1") FS_SME2_STORE_COLUMN("4")
                   "ld1b    {z16.b}, p0/z, [x9, #1, mul vl]\n\t"
                   FS_SME2_Q4_COLUMN("0") FS_SME2_STORE_COLUMN("8")
                   FS_SME2_Q4_COLUMN("1") FS_SME2_STORE_COLUMN("12")
                   "addvl   x9, x9, #2\n\t"
                   "addvl   %[dst], %[dst], #16\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    2b\n\t"
                   "subs    %[blocks], %[blocks], #1\n\t"
                   "b.ne    1b\n\t"
                   "smstop\n\t"
                   : [blocks] "+&r"(blocks), [dst] "+&r"(dst)
                   : [packed] "r"(packed), [table] "r"(kNibbleValues)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_expand_q4_k(size_t blocks, const void* packed, float* dst) {
  __asm__ volatile(FS_SME2_ASM
                   "smstart\n\t"
                   "ptrue   p0.b\n\t"
                   "ptrue   pn8.b\n\t"
                   "ldr     zt0, [%[table]]\n\t"
                   "mov     x9, %[packed]\n\t"
                   "1:\n\t" FS_SME2_Q4_K_SUPER_SCALES
                   "mov     x12, #8\n\t"
                   "2:\n\t" FS_SME2_Q4_K_SUB_SCALES
                   "mov     x13, #8\n\t"
                   "3:\n\t"
                   "ld1b    {z16.b}, p0/z, [x9]\n\t"
                   FS_SME2_Q4_K_COLUMN("0") FS_SME2_STORE_COLUMN("0")
                   FS_SME2_Q4_K_COLUMN("1") FS_SME2_STORE_COLUMN("4")
                   "ld1b    {z16.b}, p0/z, [x9, #1, mul vl]\n\t"
                   FS_SME2_Q4_K_COLUMN("0") FS_SME2_STORE_COLUMN("8")
                   FS_SME2_Q4_K_COLUMN("1") FS_SME2_STORE_COLUMN("12")
                   "addvl   x9, x9, #2\n\t"
                   "addvl   %[dst], %[dst], #16\n\t"
                   "subs    x13, x13, #1\n\t"
                   "b.ne    3b\n\t"
                   "subs    x12, x12, #1\n\t"
                   "b.ne    2b\n\t"
                   "subs    %[blocks], %[blocks], #1\n\t"
                   "b.ne    1b\n\t"
                   "smstop\n\t"
                   : [blocks] "+&r"(blocks), [dst] "+&r"(dst)
                   : [packed] "r"(packed), [table] "r"(kUnsignedNibbleValues)
                   : FS_SME2_CLOBBERS);
}

/*
 * Single activation row: y[cols] += B[:, k] * x[k] on Z registers instead of one row of ZA.
 * z24-z27 collect one block without its scale, z28-z31 the scaled total.
 */
#define FS_SME2_GEMV_FMLA(LANE)                    \
  "fmla    z24.s, z4.s, z0.s[" LANE "]\n\t"        \
  "fmla    z25.s, z5.s, z0.s[" LANE "]\n\t"        \
  "fmla    z26.s, z6.s, z0.s[" LANE "]\n\t"        \
  "fmla    z27.s, z7.s, z0.s[" LANE "]\n\t"

#define FS_SME2_GEMV_Q8_STEP(LANE, O0, O1, O2, O3) \
  "ld1sb   {z4.s}, p0/z, [%[b], #" O0 ", mul vl]\n\t" \
  "ld1sb   {z5.s}, p0/z, [%[b], #" O1 ", mul vl]\n\t" \
  "ld1sb   {z6.s}, p0/z, [%[b], #" O2 ", mul vl]\n\t" \
  "ld1sb   {z7.s}, p0/z, [%[b], #" O3 ", mul vl]\n\t" \
  "scvtf   {z4.s-z7.s}, {z4.s-z7.s}\n\t"           \
  FS_SME2_GEMV_FMLA(LANE)

#define FS_SME2_GEMV_Q4_STEP(LANE, Q, HALF)        \
  "luti4   {z4.s-z7.s}, zt0, " Q "[" HALF "]\n\t"  \
  FS_SME2_GEMV_FMLA(LANE)

#define FS_SME2_GEMV(TABLE, STEPS)                 \
  "smstart\n\t"                                    \
  "ptrue   p0.b\n\t"                               \
  "ptrue   pn8.b\n\t"                              \
  "whilelo pn9.s, xzr, %[cols], vlx4\n\t"          \
  TABLE                                            \
  "mov     z28.s, #0\n\t"                          \
  "mov     z29.s, #0\n\t"                          \
  "mov     z30.s, #0\n\t"                          \
  "mov     z31.s, #0\n\t"                          \
  "1:\n\t"                                         \
  "mov     x9, %[b]\n\t"                           \
  FS_SME2_BLOCK_SCALES                             \
  "mov     %[b], x9\n\t"                           \
  "mov     z24.s, #0\n\t"                          \
  "mov     z25.s, #0\n\t"                          \
  "mov     z26.s, #0\n\t"                          \
  "mov     z27.s, #0\n\t"                          \
  "mov     x13, #8\n\t"                            \
  "2:\n\t"                                         \
  "ld1rqw  {z0.s}, p0/z, [%[x]]\n\t"               \
  "add     %[x], %[x], #16\n\t"                    \
  STEPS                                            \
  "subs    x13, x13, #1\n\t"                       \
  "b.ne    2b\n\t"                                 \
  "fmla    z28.s, p0/m, z24.s, z20.s\n\t"          \
  "fmla    z29.s, p0/m, z25.s, z21.s\n\t"          \
  "fmla    z30.s, p0/m, z26.s, z22.s\n\t"          \
  "fmla    z31.s, p0/m, z27.s, z23.s\n\t"          \
  "subs    %[blocks], %[blocks], #1\n\t"           \
  "b.ne    1b\n\t"                                 \
  "st1w    {z28.s-z31.s}, pn9, [%[out]]\n\t"       \
  "smstop\n\t"

void fs_sme2_gemv_q8_0(size_t blocks, const float* x, const void* b, float* out, size_t cols) {
  __asm__ volatile(FS_SME2_ASM
                   FS_SME2_GEMV("",
                                FS_SME2_GEMV_Q8_STEP("0", "0", "1", "2", "3")
                                FS_SME2_GEMV_Q8_STEP("1", "4", "5", "6", "7")
                                "addvl   %[b], %[b], #4\n\t"
                                FS_SME2_GEMV_Q8_STEP("2", "-8", "-7", "-6", "-5")
                                FS_SME2_GEMV_Q8_STEP("3", "-4", "-3", "-2", "-1"))
                   : [blocks] "+&r"(blocks), [x] "+&r"(x), [b] "+&r"(b)
                   : [out] "r"(out), [cols] "r"(cols)
                   : FS_SME2_CLOBBERS);
}

void fs_sme2_gemv_q4_0(size_t blocks, const float* x, const void* b, float* out, size_t cols) {
  __asm__ volatile(FS_SME2_ASM
                   FS_SME2_GEMV("ldr     zt0, [%[table]]\n\t",
                                "ld1b    {z16.b-z17.b}, pn8/z, [%[b]]\n\t"
                                "addvl   %[b], %[b], #2\n\t"
                                FS_SME2_GEMV_Q4_STEP("0", "z16", "0")
                                FS_SME2_GEMV_Q4_STEP("1", "z16", "1")
                                FS_SME2_GEMV_Q4_STEP("2", "z17", "0")
                                FS_SME2_GEMV_Q4_STEP("3", "z17", "1"))
                   : [blocks] "+&r"(blocks), [x] "+&r"(x), [b] "+&r"(b)
                   : [out] "r"(out), [cols] "r"(cols), [table] "r"(kNibbleValues)
                   : FS_SME2_CLOBBERS);
}

/* Four rows of tile T: acc += float(ZA) * scale. */
#define FS_SME2_DRAIN_SCALED(T, SCALE)             \
  "mova    {z0.s-z3.s}, za" T "h.s[w12, 0:3]\n\t"  \
  "ld1w    {z8.s-z11.s}, pn8/z, [x14]\n\t"         \
  "scvtf   {z0.s-z3.s}, {z0.s-z3.s}\n\t"           \
  "fmla    z8.s, p0/m, z0.s, " SCALE ".s\n\t"      \
  "fmla    z9.s, p0/m, z1.s, " SCALE ".s\n\t"      \
  "fmla    z10.s, p0/m, z2.s, " SCALE ".s\n\t"     \
  "fmla    z11.s, p0/m, z3.s, " SCALE ".s\n\t"     \
  "st1w    {z8.s-z11.s}, pn8, [x14]\n\t"           \
  "addvl   x14, x14, #4\n\t"

void fs_sme2_gemm_q8_0_i8(size_t steps, const void* a, const void* b, const float* units,
                          float* acc, float* out, size_t out_stride, size_t rows, size_t cols) {
  __asm__ volatile(
      FS_SME2_ASM FS_SME2_GEMM_ENTER
      "1:\n\t"
      "mov     x9, %[b]\n\t"
      "mov     x10, %[steps]\n\t"
      "cmp     %[rows], x11\n\t"
      "csel    x8, %[rows], x11, lo\n\t"
      /* Clear the FP32 accumulators: four rows of every tile per group. */
      "mov     x14, %[acc]\n\t"
      "mov     x12, #0\n\t"
      "mov     z0.s, #0\n\t"
      "2:\n\t"
      "st1w    {z0.s}, p0, [x14]\n\t"
      "addvl   x14, x14, #1\n\t"
      "add     x12, x12, #1\n\t"
      "cmp     x12, x11, lsl #2\n\t"
      "b.lo    2b\n\t"
      /* One block: eight 4-way outer-product steps, then fold ZA into the accumulators. */
      "3:\n\t" FS_SME2_BLOCK_SCALES
      "zero    {za}\n\t"
      "mov     x13, #2\n\t"
      "4:\n\t"
      "ld1b    {z0.b-z3.b}, pn8/z, [%[a]]\n\t"
      "ld1b    {z4.b-z7.b}, pn8/z, [x9]\n\t"
      "zip     {z4.b-z7.b}, {z4.b-z7.b}\n\t"
      FS_SME2_MOPA_X4("smopa", "b", "z0")
      "ld1b    {z4.b-z7.b}, pn8/z, [x9, #4, mul vl]\n\t"
      "zip     {z4.b-z7.b}, {z4.b-z7.b}\n\t"
      FS_SME2_MOPA_X4("smopa", "b", "z1")
      "ld1b    {z4.b-z7.b}, pn8/z, [x9, #8, mul vl]\n\t"
      "zip     {z4.b-z7.b}, {z4.b-z7.b}\n\t"
      FS_SME2_MOPA_X4("smopa", "b", "z2")
      "ld1b    {z4.b-z7.b}, pn8/z, [x9, #12, mul vl]\n\t"
      "zip     {z4.b-z7.b}, {z4.b-z7.b}\n\t"
      FS_SME2_MOPA_X4("smopa", "b", "z3")
      "addvl   %[a], %[a], #4\n\t"
      "addvl   x9, x9, #16\n\t"
      "subs    x13, x13, #1\n\t"
      "b.ne    4b\n\t"
      "mov     x14, %[acc]\n\t"
      "mov     x12, #0\n\t"
      "5:\n\t"
      FS_SME2_DRAIN_SCALED("0", "z20")
      FS_SME2_DRAIN_SCALED("1", "z21")
      FS_SME2_DRAIN_SCALED("2", "z22")
      FS_SME2_DRAIN_SCALED("3", "z23")
      "add     x12, x12, #4\n\t"
      "cmp     x12, x8\n\t"
      "b.lo    5b\n\t"
      "subs    x10, x10, #1\n\t"
      "b.ne    3b\n\t"
      /* Output rows: the accumulator groups use the register layout of FS_SME2_ZA_ROWS. */
      "mov     x14, %[acc]\n\t"
      "7:\n\t"
      "ld1w    {z0.s-z3.s}, pn8/z, [x14]\n\t"
      "ld1w    {z4.s-z7.s}, pn8/z, [x14, #4, mul vl]\n\t"
      "ld1w    {z8.s-z11.s}, pn8/z, [x14, #8, mul vl]\n\t"
      "ld1w    {z12.s-z15.s}, pn8/z, [x14, #12, mul vl]\n\t"
      "addvl   x14, x14, #16\n\t"
      FS_SME2_STORE_ROW(FS_SME2_UNIT_ROW, "0", "4", "8", "12")
      FS_SME2_STORE_ROW(FS_SME2_UNIT_ROW, "1", "5", "9", "13")
      FS_SME2_STORE_ROW(FS_SME2_UNIT_ROW, "2", "6", "10", "14")
      FS_SME2_STORE_ROW(FS_SME2_UNIT_ROW, "3", "7", "11", "15")
      "b       7b\n\t"
      "8:\n\t"
      "subs    %[rows], %[rows], x11\n\t"
      "b.hi    1b\n\t"
      "smstop\n\t"
      : FS_SME2_GEMM_OPERANDS, [units] "+&r"(units)
      : FS_SME2_GEMM_INPUTS, [acc] "r"(acc)
      : FS_SME2_CLOBBERS);
}

#else /* !FS_SME2_KERNELS_COMPILED */

/* Unreachable: fs_sme2_probe().usable is false in this configuration. */
bool fs_sme2_thread_ready(void) { return false; }

size_t fs_sme2_svl_bytes(void) { return 0u; }

void fs_sme2_pack_words_x1(const void*, size_t, size_t, size_t, void*) {}

bool fs_sme2_pack_int8_x1(const float*, size_t, size_t, size_t, void*) { return false; }

void fs_sme2_pack_words_x4(const void*, size_t, size_t, size_t, void*) {}

void fs_sme2_pack_f32_x4(const void*, size_t, size_t, size_t, void*) {}

void fs_sme2_pack_bytes(const void*, size_t, size_t, size_t, void*) {}

void fs_sme2_pack_q4_0(const void*, size_t, size_t, size_t, void*) {}

void fs_sme2_pack_q4_k(const void*, size_t, size_t, size_t, void*) {}

void fs_sme2_pack_f32_to_f16_x1(const float*, size_t, size_t, size_t, void*) {}

void fs_sme2_pack_f32_to_f16_x1_panels(const float*, size_t, size_t, size_t, void*, size_t) {}

void fs_sme2_pack_q4_0_f16(const void*, size_t, size_t, size_t, void*) {}

void fs_sme2_unpack_q4_0_f16_panel(size_t, const void*, void*) {}

void fs_sme2_pack_q4_k_f16(const void*, size_t, size_t, size_t, void*) {}

void fs_sme2_unpack_q4_k_f16_panel(size_t, const void*, void*) {}

void fs_sme2_pack_q6_k_f16(const void*, size_t, size_t, size_t, void*) {}

void fs_sme2_unpack_q6_k_f16_panel(size_t, const void*, void*) {}

void fs_sme2_gemm_f32(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {}

void fs_sme2_transpose_q8_0(const void*, size_t, size_t, size_t, float*, size_t) {}

void fs_sme2_expand_q4_0(size_t, const void*, float*) {}

void fs_sme2_expand_q4_k(size_t, const void*, float*) {}

void fs_sme2_gemv_q8_0(size_t, const float*, const void*, float*, size_t) {}

void fs_sme2_gemv_q4_0(size_t, const float*, const void*, float*, size_t) {}

void fs_sme2_gemv_q4_0_f16(size_t, const uint16_t*, const void*, float*, size_t) {}

void fs_sme2_gemv_q4_k_f16(size_t, const uint16_t*, const void*, float*, size_t) {}

void fs_sme2_gemv_q6_k_f16(size_t, const uint16_t*, const void*, float*, size_t) {}

void fs_sme2_gemm_f16f16(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {}

void fs_sme2_gemm_f16(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {}

void fs_sme2_gemm_q8_0(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {}

void fs_sme2_gemm_q4_0(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {}

void fs_sme2_gemm_q4_k(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {}

void fs_sme2_gemm_q4_0_f16(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {
}

void fs_sme2_gemm_q4_k_f16(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {
}

void fs_sme2_gemm_q6_k_f16(size_t, const void*, const void*, float*, size_t, size_t, size_t, bool) {
}

void fs_sme2_gemm_q4_0_f16_compact(size_t, const void*, const void*, void*, float*, size_t, size_t,
                                   size_t, bool) {}

void fs_sme2_gemm_q4_k_f16_compact(size_t, const void*, const void*, void*, float*, size_t, size_t,
                                   size_t, bool) {}

void fs_sme2_gemm_q6_k_f16_compact(size_t, const void*, const void*, void*, float*, size_t, size_t,
                                   size_t, bool) {}

void fs_sme2_gemm_q4_0_f16_compact_panels(size_t, const void*, const void*, size_t, void*, float*,
                                          size_t, size_t, size_t, bool) {}

void fs_sme2_gemm_q4_k_f16_compact_panels(size_t, const void*, const void*, size_t, void*, float*,
                                          size_t, size_t, size_t, bool) {}

void fs_sme2_gemm_q6_k_f16_compact_panels(size_t, const void*, const void*, size_t, void*, float*,
                                          size_t, size_t, size_t, bool) {}

void fs_sme2_gemm_q8_0_i8(size_t, const void*, const void*, const float*, float*, float*, size_t,
                          size_t, size_t) {}

void fs_sme2_gemm_i8(size_t, const void*, const void*, const float*, float*, size_t, size_t,
                     size_t) {}

void fs_sme2_gemm_i8_i32(size_t, const void*, const void*, int32_t*, size_t, size_t, size_t) {}

#endif /* FS_SME2_KERNELS_COMPILED */
