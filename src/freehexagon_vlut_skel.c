/* SPDX-License-Identifier: Apache-2.0 */
/*
 * freehexagon_vlut_skel.c - Phase 2 Clean-Room Hexagon v73 HVX 128B skeleton.
 *
 * Copyright 2026 FreeHexagon contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * One translation unit, two targets:
 *
 *   1. Freestanding Hexagon v73 HVX 128B shared object:
 *        clang --target=hexagon -mcpu=hexagonv73 -mhvx -mhvx-length=128b \
 *              -ffreestanding -O2 -fPIC -nostdlib -shared -fuse-ld=lld \
 *              -Wl,-soname,libfreehexagon_vlut_skel.so
 *      No libc is used: memset/memcpy are tiny local helpers (also exported
 *      on Hexagon to satisfy compiler-generated calls), so the resulting
 *      .so has zero DT_NEEDED entries and no undefined libc symbols.  The
 *      only external references are the weak QuRT HVX symbols below, which
 *      resolve at load time inside the DSP protection domain if present.
 *
 *   2. Host-testable C11 object (when __hexagon__ is not defined): the same
 *      invoke entry points run the scalar kernel in-process so the host
 *      runner's --transport mock mode can verify the wire protocol, the
 *      packed-nibble layout and dual-HTP row sharding offline, bit-for-bit.
 *
 * The HVX kernel implements the split-half 256-element block layout from
 * freehexagon_dsp_abi.h: one unaligned 128B load (vmemu) per block, vand /
 * vlsrw+vand nibble extraction, two vlut32 (V6_vlutvvb_128B) lookups against
 * a replicated even-byte LUT, and two vrmpy (V6_vrmpybv_acc_128B) signed
 * int8*int8->int32 reduce-accumulates.  Summing the 32 int32 accumulator
 * lanes (mod 2^32, exactly like the scalar kernel) yields results identical
 * to the scalar oracle bit-for-bit.  All buffer accesses tolerate arbitrary
 * FastRPC alignment: vector loads go through a 1-byte-aligned vector type
 * (vmemu) and scalar int32 outputs go through byte-wise store helpers, so a
 * buffer mapped at 4B/64B alignment can never raise an alignment fault.
 */

#include "freehexagon_dsp_abi.h"

#include <stddef.h>
#include <stdint.h>

/* ------------------------------------------------------------------------- */
/* Tiny local memory helpers (zero libc dependency)                          */
/* ------------------------------------------------------------------------- */

static void fh_memset(void *dst, int value, uint32_t n) {
  uint8_t *d = (uint8_t *)dst;
  uint32_t i;
  for (i = 0u; i < n; i++) {
    d[i] = (uint8_t)value;
  }
}

static void fh_memcpy(void *dst, const void *src, uint32_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  uint32_t i;
  for (i = 0u; i < n; i++) {
    d[i] = s[i];
  }
}

#if defined(__hexagon__)
/*
 * Satisfy compiler-generated memory calls in the freestanding .so so it has
 * zero undefined libc symbols.  Build with -fno-builtin so these simple
 * loops are never idiom-recognised back into calls to themselves.
 */
__attribute__((visibility("hidden"))) void *memset(void *dst, int value, size_t n) {
  fh_memset(dst, value, (uint32_t)n);
  return dst;
}

__attribute__((visibility("hidden"))) void *memcpy(void *dst, const void *src, size_t n) {
  fh_memcpy(dst, src, (uint32_t)n);
  return dst;
}

__attribute__((visibility("hidden"))) void *memmove(void *dst, const void *src, size_t n) {
  uint8_t *d = (uint8_t *)dst;
  const uint8_t *s = (const uint8_t *)src;
  size_t i;
  if (d == s) {
    return dst;
  }
  if (d < s) {
    for (i = 0u; i < n; i++) {
      d[i] = s[i];
    }
  } else {
    for (i = n; i > 0u; i--) {
      d[i - 1u] = s[i - 1u];
    }
  }
  return dst;
}
#endif /* __hexagon__ */

/* Byte-wise int32 load/store: safe for any FastRPC buffer alignment. */
static void fh_store_i32(uint8_t *dst, int32_t v) {
  uint32_t u = (uint32_t)v;
  dst[0] = (uint8_t)(u & 0xFFu);
  dst[1] = (uint8_t)((u >> 8) & 0xFFu);
  dst[2] = (uint8_t)((u >> 16) & 0xFFu);
  dst[3] = (uint8_t)((u >> 24) & 0xFFu);
}

static int32_t fh_load_i32(const uint8_t *src) {
  uint32_t u = (uint32_t)src[0] | ((uint32_t)src[1] << 8) |
               ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
  return (int32_t)u;
}

/* ------------------------------------------------------------------------- */
/* Cycle counter                                                             */
/* ------------------------------------------------------------------------- */

static uint64_t fh_read_pcycle(void) {
#if defined(__hexagon__)
  uint64_t c;
  __asm__ volatile("%0 = c31:30" : "=r"(c));
  return c;
#else
  /* Host (mock) emulation: monotonic fake counter so receipts carry a
   * non-zero, well-ordered bracket.  Real timing on the host is measured
   * with clock_gettime() by the runner; correctness never depends on this. */
  static volatile uint64_t fh_fake_pcycle;
  return __sync_add_and_fetch((uint64_t *)&fh_fake_pcycle, 1000003ull);
#endif
}

/* ------------------------------------------------------------------------- */
/* Weak QuRT HVX symbols (Hexagon only; resolved by the DSP runtime if       */
/* present, NULL otherwise so the skeleton can fall back safely)             */
/* ------------------------------------------------------------------------- */

#if defined(__hexagon__)
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern int qurt_hvx_get_units(void) __attribute__((weak));
extern int qurt_hmx_lock(void) __attribute__((weak));
extern int qurt_hmx_unlock(void) __attribute__((weak));
extern int qurt_hmx_try_lock(void) __attribute__((weak));
extern int HAP_query_total_VTCM(uint32_t *page_size, uint32_t *page_count)
    __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
#endif

static uint32_t fh_sym_flags(void) {
#if defined(__hexagon__)
  uint32_t f = 0u;
  if (qurt_hvx_lock != NULL) {
    f |= FH_SYM_F_QURT_HVX_LOCK;
  }
  if (qurt_hvx_unlock != NULL) {
    f |= FH_SYM_F_QURT_HVX_UNLOCK;
  }
  if (qurt_hvx_get_units != NULL) {
    f |= FH_SYM_F_QURT_HVX_GET_UNITS;
  }
  if (qurt_hmx_lock != NULL) {
    f |= FH_SYM_F_QURT_HMX_LOCK;
  }
  if (qurt_hmx_unlock != NULL) {
    f |= FH_SYM_F_QURT_HMX_UNLOCK;
  }
  if (qurt_hmx_try_lock != NULL) {
    f |= FH_SYM_F_QURT_HMX_TRY_LOCK;
  }
  if (HAP_query_total_VTCM != NULL) {
    f |= FH_SYM_F_HAP_QUERY_TOTAL_VTCM;
  }
  if (compute_resource_attr_init != NULL) {
    f |= FH_SYM_F_COMPUTE_RES_ATTR_INIT;
  }
  return f;
#else
  return 0u;
#endif
}

static uint32_t fh_hvx_units_raw(void) {
#if defined(__hexagon__)
  if (qurt_hvx_get_units != NULL) {
    return (uint32_t)qurt_hvx_get_units();
  }
#endif
  return 0u;
}

/* ------------------------------------------------------------------------- */
/* Scalar GEMV kernel (reference semantics; also the host mock path)         */
/*                                                                           */
/* out[b*rows + r] = sum_c codebook[idx(r,c)] * (int32)act[b*cols + c]       */
/* accumulated modulo 2^32 so it matches HVX vrmpy wrap behaviour exactly.   */
/* ------------------------------------------------------------------------- */

static void fh_vlut_gemv_scalar(const fh_dsp_vlut_desc_t *desc,
                                const uint8_t *packed, const int8_t *act,
                                uint8_t *out_bytes) {
  const uint32_t packed_row_bytes = desc->cols / 2u;
  const uint32_t nblocks = desc->cols / FH_DSP_COLS_PER_BLOCK;
  uint32_t b;
  uint32_t r;
  uint32_t blk;
  uint32_t j;

  for (b = 0u; b < desc->batch; b++) {
    const int8_t *act_row = act + (size_t)b * desc->cols;
    for (r = 0u; r < desc->rows; r++) {
      const uint8_t *packed_row = packed + (size_t)r * packed_row_bytes;
      uint32_t acc = 0u;
      for (blk = 0u; blk < nblocks; blk++) {
        const uint8_t *pb = packed_row + blk * FH_DSP_PACKED_BYTES_PER_BLOCK;
        const int8_t *a_lo = act_row + blk * FH_DSP_COLS_PER_BLOCK;
        const int8_t *a_hi = a_lo + 128u;
        for (j = 0u; j < 128u; j++) {
          uint8_t byte = pb[j];
          int32_t w_lo = (int32_t)desc->codebook[byte & 0x0Fu];
          int32_t w_hi = (int32_t)desc->codebook[(byte >> 4) & 0x0Fu];
          acc += (uint32_t)(w_lo * (int32_t)a_lo[j]);
          acc += (uint32_t)(w_hi * (int32_t)a_hi[j]);
        }
      }
      fh_store_i32(out_bytes + ((size_t)b * desc->rows + r) * 4u,
                   (int32_t)acc);
    }
  }
}

/* ------------------------------------------------------------------------- */
/* HVX 128B GEMV kernel (Hexagon v73 with HVX enabled at compile time)       */
/* ------------------------------------------------------------------------- */

#if defined(__hexagon__) && defined(__HVX__)
#define FH_HAVE_HVX_KERNEL 1

/* Aligned 128B vector (vmem) and 1-byte-aligned 128B vector (vmemu).  Using
 * the aligned(1) type for all FastRPC buffer loads makes clang emit vmemu,
 * which never faults on alignment while keeping full 128B throughput on
 * aligned pages. */
typedef int HVX_Vector __attribute__((__vector_size__(128), __aligned__(128)));
typedef int HVX_Vector_U __attribute__((__vector_size__(128), __aligned__(1)));

static HVX_Vector fh_hvx_loadu(const uint8_t *p) {
  return (HVX_Vector)(*(const HVX_Vector_U *)p);
}

static void fh_vlut_gemv_hvx(const fh_dsp_vlut_desc_t *desc,
                             const uint8_t *packed, const int8_t *act,
                             uint8_t *out_bytes) {
  const uint32_t packed_row_bytes = desc->cols / 2u;
  const uint32_t nblocks = desc->cols / FH_DSP_COLS_PER_BLOCK;
  /* vlut32 with Rt=0 selects lut_bytes[2*idx] for idx in 0..15, so replicate
   * the 16-entry codebook into both bytes of every halfword (see ABI header). */
  uint8_t lut_bytes[128] __attribute__((__aligned__(128)));
  int32_t lanes[32] __attribute__((__aligned__(128)));
  HVX_Vector vlut;
  HVX_Vector vmask;
  uint32_t h;
  uint32_t b;
  uint32_t r;
  uint32_t blk;
  uint32_t i;

  for (h = 0u; h < 64u; h++) {
    lut_bytes[2u * h] = (uint8_t)desc->codebook[h & 15u];
    lut_bytes[2u * h + 1u] = (uint8_t)desc->codebook[h & 15u];
  }
  vlut = *(HVX_Vector *)lut_bytes;
  vmask = __builtin_HEXAGON_V6_lvsplatw_128B(0x0F0F0F0F);

  for (b = 0u; b < desc->batch; b++) {
    const int8_t *act_row = act + (size_t)b * desc->cols;
    for (r = 0u; r < desc->rows; r++) {
      const uint8_t *packed_row = packed + (size_t)r * packed_row_bytes;
      HVX_Vector vacc = __builtin_HEXAGON_V6_lvsplatw_128B(0);
      uint32_t acc = 0u;
      for (blk = 0u; blk < nblocks; blk++) {
        HVX_Vector vpack =
            fh_hvx_loadu(packed_row + blk * FH_DSP_PACKED_BYTES_PER_BLOCK);
        HVX_Vector vlo = __builtin_HEXAGON_V6_vand_128B(vpack, vmask);
        HVX_Vector vhi = __builtin_HEXAGON_V6_vand_128B(
            __builtin_HEXAGON_V6_vlsrw_128B(vpack, 4), vmask);
        HVX_Vector vw_lo = __builtin_HEXAGON_V6_vlutvvb_128B(vlo, vlut, 0);
        HVX_Vector vw_hi = __builtin_HEXAGON_V6_vlutvvb_128B(vhi, vlut, 0);
        HVX_Vector va_lo =
            fh_hvx_loadu((const uint8_t *)(act_row + blk * FH_DSP_COLS_PER_BLOCK));
        HVX_Vector va_hi = fh_hvx_loadu(
            (const uint8_t *)(act_row + blk * FH_DSP_COLS_PER_BLOCK + 128u));
        vacc = __builtin_HEXAGON_V6_vrmpybv_acc_128B(vacc, vw_lo, va_lo);
        vacc = __builtin_HEXAGON_V6_vrmpybv_acc_128B(vacc, vw_hi, va_hi);
      }
      *(HVX_Vector *)lanes = vacc;
      for (i = 0u; i < 32u; i++) {
        acc += (uint32_t)lanes[i];
      }
      fh_store_i32(out_bytes + ((size_t)b * desc->rows + r) * 4u,
                   (int32_t)acc);
    }
  }
}
#else
#define FH_HAVE_HVX_KERNEL 0
#endif

/* 64-bit / 32-bit division without a compiler runtime helper (the
 * freestanding .so must not depend on __hexagon_udivdi3).  Denominator is
 * always a validated non-zero iteration count. */
static uint64_t fh_div_u64_u32(uint64_t num, uint32_t den) {
  uint64_t q = 0u;
  uint64_t r = 0u;
  int i;
  if (den == 0u) {
    return 0u;
  }
  for (i = 63; i >= 0; i--) {
    r = (r << 1) | ((num >> i) & 1u);
    if (r >= (uint64_t)den) {
      r -= (uint64_t)den;
      q |= (uint64_t)1u << i;
    }
  }
  return q;
}

/* XOR/additive checksum over the output int32 array (order-sensitive). */
static uint32_t fh_checksum_outputs(const uint8_t *out_bytes, uint32_t count) {
  uint32_t cs = 0u;
  uint32_t i;
  for (i = 0u; i < count; i++) {
    uint32_t v = (uint32_t)fh_load_i32(out_bytes + (size_t)i * 4u);
    cs ^= v;
    cs += v * 2654435761u;
  }
  return cs;
}

/* ------------------------------------------------------------------------- */
/* Method handlers                                                           */
/* ------------------------------------------------------------------------- */

static int fh_handle_ping(dsp_remote_arg_t *pra) {
  fh_dsp_ping_in_t in;
  fh_dsp_ping_out_t out;

  if (pra[0].buf == NULL || pra[1].buf == NULL) {
    return FH_AEE_EBADPARM;
  }
  if (pra[0].len < (uint32_t)sizeof(in) || pra[1].len < (uint32_t)sizeof(out)) {
    return FH_AEE_EBADPARM;
  }
  /* Copy in/out through locals so unaligned FastRPC buffers are safe. */
  fh_memcpy(&in, pra[0].buf, (uint32_t)sizeof(in));
  if (in.magic != FH_DSP_MAGIC) {
    return FH_AEE_EBADPARM;
  }

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.pcycle_before = fh_read_pcycle();
  out.magic = FH_DSP_MAGIC;
  out.abi_version = FH_DSP_ABI_VERSION;
#if defined(__hexagon__)
  out.is_hexagon = 1u;
#else
  out.is_hexagon = 0u;
#endif
  out.sym_flags = fh_sym_flags();
  out.hvx_lock_rc = 0; /* no probe requested: no error */

  if (in.probe_hvx_lock != 0u) {
    out.hvx_units_raw = fh_hvx_units_raw();
#if defined(__hexagon__)
    if (qurt_hvx_lock != NULL) {
      int rc = qurt_hvx_lock(FH_QURT_HVX_MODE_128B);
      out.hvx_lock_rc = (int32_t)rc;
      if (rc == 0 && qurt_hvx_unlock != NULL) {
        (void)qurt_hvx_unlock();
      }
    } else {
      out.hvx_lock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
    }
#else
    out.hvx_lock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
#endif
  }

  out.pcycle_after = fh_read_pcycle();
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_AEE_SUCCESS;
}

static void fh_fill_error_receipt(dsp_remote_arg_t *pra, int32_t status) {
  fh_dsp_vlut_receipt_t receipt;
  if (pra[4].buf == NULL || pra[4].len < (uint32_t)sizeof(receipt)) {
    return;
  }
  fh_memset(&receipt, 0, (uint32_t)sizeof(receipt));
  receipt.magic = FH_DSP_MAGIC;
  receipt.status = status;
  receipt.hvx_lock_rc = 0;
  receipt.hvx_units_raw = fh_hvx_units_raw();
  fh_memcpy(pra[4].buf, &receipt, (uint32_t)sizeof(receipt));
}

static int fh_handle_vlut4_gemv(dsp_remote_arg_t *pra) {
  fh_dsp_vlut_desc_t desc;
  fh_dsp_vlut_receipt_t receipt;
  uint64_t need_packed;
  uint64_t need_act;
  uint64_t need_out;
  uint32_t run_hvx = 0u;
  uint32_t locked = 0u;
  int32_t hvx_lock_rc = 0;
  uint32_t it;
  uint64_t total_out;

  if (pra[0].buf == NULL || pra[1].buf == NULL || pra[2].buf == NULL ||
      pra[3].buf == NULL || pra[4].buf == NULL) {
    fh_fill_error_receipt(pra, FH_AEE_EBADPARM);
    return FH_AEE_EBADPARM;
  }
  if (pra[0].len < (uint32_t)sizeof(desc) ||
      pra[4].len < (uint32_t)sizeof(receipt)) {
    fh_fill_error_receipt(pra, FH_AEE_EBADPARM);
    return FH_AEE_EBADPARM;
  }
  fh_memcpy(&desc, pra[0].buf, (uint32_t)sizeof(desc));

  /* Validate everything before touching payload memory. */
  if (desc.magic != FH_DSP_MAGIC || desc.batch == 0u || desc.rows == 0u ||
      desc.cols == 0u || desc.iters == 0u ||
      (desc.cols % FH_DSP_COLS_PER_BLOCK) != 0u) {
    fh_fill_error_receipt(pra, FH_AEE_EBADPARM);
    return FH_AEE_EBADPARM;
  }
  need_packed = FH_DSP_PACKED_BYTES(desc.rows, desc.cols);
  need_act = FH_DSP_ACT_BYTES(desc.batch, desc.cols);
  need_out = FH_DSP_OUT_BYTES(desc.batch, desc.rows);
  total_out = (uint64_t)desc.batch * (uint64_t)desc.rows;
  if (need_packed > (uint64_t)pra[1].len || need_act > (uint64_t)pra[2].len ||
      need_out > (uint64_t)pra[3].len || total_out > 0xFFFFFFFFull) {
    fh_fill_error_receipt(pra, FH_AEE_EBADPARM);
    return FH_AEE_EBADPARM;
  }

  fh_memset(&receipt, 0, (uint32_t)sizeof(receipt));
  receipt.magic = FH_DSP_MAGIC;
  receipt.hvx_units_raw = fh_hvx_units_raw();

  /*
   * HVX gating.  If HVX is requested and the kernel was compiled in:
   *   - qurt_hvx_lock resolved: run HVX only if the lock succeeds; on
   *     failure record hvx_lock_rc and fall back to scalar (never crash).
   *   - qurt_hvx_lock absent: proceed with HVX unlocked (the protection
   *     domain is expected to have HVX enabled) and record the sentinel.
   * On the host there is no HVX, so the scalar kernel always runs.
   */
  if (desc.use_hvx != 0u) {
#if defined(__hexagon__)
    if (qurt_hvx_lock != NULL) {
      int rc = qurt_hvx_lock(FH_QURT_HVX_MODE_128B);
      hvx_lock_rc = (int32_t)rc;
      if (rc == 0 && FH_HAVE_HVX_KERNEL) {
        run_hvx = 1u;
        locked = 1u;
      }
    } else {
      hvx_lock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
      if (FH_HAVE_HVX_KERNEL) {
        run_hvx = 1u;
      }
    }
#else
    hvx_lock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
#endif
  }

  receipt.pcycle_start = fh_read_pcycle();
  for (it = 0u; it < desc.iters; it++) {
#if FH_HAVE_HVX_KERNEL
    if (run_hvx != 0u) {
      fh_vlut_gemv_hvx(&desc, (const uint8_t *)pra[1].buf,
                       (const int8_t *)pra[2].buf, (uint8_t *)pra[3].buf);
    } else {
      fh_vlut_gemv_scalar(&desc, (const uint8_t *)pra[1].buf,
                          (const int8_t *)pra[2].buf, (uint8_t *)pra[3].buf);
    }
#else
    (void)run_hvx;
    fh_vlut_gemv_scalar(&desc, (const uint8_t *)pra[1].buf,
                        (const int8_t *)pra[2].buf, (uint8_t *)pra[3].buf);
#endif
  }
  receipt.pcycle_end = fh_read_pcycle();

#if defined(__hexagon__)
  if (locked != 0u && qurt_hvx_unlock != NULL) {
    (void)qurt_hvx_unlock();
  }
#else
  (void)locked;
#endif

  receipt.status = FH_AEE_SUCCESS;
  receipt.hvx_lock_rc = hvx_lock_rc;
  receipt.used_hvx = run_hvx;
  receipt.checksum = fh_checksum_outputs((const uint8_t *)pra[3].buf,
                                         (uint32_t)total_out);
  receipt.pcycle_per_iter =
      fh_div_u64_u32(receipt.pcycle_end - receipt.pcycle_start, desc.iters);
  fh_memcpy(pra[4].buf, &receipt, (uint32_t)sizeof(receipt));
  return FH_AEE_SUCCESS;
}

static int fh_handle_hmx_probe(dsp_remote_arg_t *pra) {
  fh_dsp_hmx_probe_in_t in;
  fh_dsp_hmx_probe_out_t out;

  if (pra[0].buf == NULL || pra[1].buf == NULL) {
    return FH_AEE_EBADPARM;
  }
  if (pra[0].len < (uint32_t)sizeof(in) || pra[1].len < (uint32_t)sizeof(out)) {
    return FH_AEE_EBADPARM;
  }
  fh_memcpy(&in, pra[0].buf, (uint32_t)sizeof(in));
  if (in.magic != FH_DSP_MAGIC) {
    return FH_AEE_EBADPARM;
  }

  fh_memset(&out, 0, (uint32_t)sizeof(out));
  out.pcycle_before = fh_read_pcycle();
  out.magic = FH_DSP_MAGIC;
  out.abi_version = FH_DSP_ABI_VERSION;
#if defined(__hexagon__)
  out.is_hexagon = 1u;
#else
  out.is_hexagon = 0u;
#endif
  out.sym_flags = fh_sym_flags();
  out.hvx_units_raw = fh_hvx_units_raw();
  out.hmx_lock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
  out.hmx_unlock_rc = FH_HVX_LOCK_RC_NO_SYMBOL;
  out.vtcm_query_rc = FH_HVX_LOCK_RC_NO_SYMBOL;

#if defined(__hexagon__)
  if (HAP_query_total_VTCM != NULL) {
    uint32_t pg_sz = 0u;
    uint32_t pg_cnt = 0u;
    int vrc = HAP_query_total_VTCM(&pg_sz, &pg_cnt);
    out.vtcm_query_rc = (int32_t)vrc;
    if (vrc == 0) {
      out.vtcm_page_size = pg_sz;
      out.vtcm_page_count = pg_cnt;
      out.vtcm_total_bytes = (uint64_t)pg_sz * (uint64_t)pg_cnt;
    }
  }
  /*
   * Raw qurt_hmx_try_lock / qurt_hmx_lock (trap0(#0x1d)) MUST NOT be invoked
   * without powering on HMX via HAP_power_set + compute_resource_acquire:
   * on unpowered HMX (and with qurt_hmx_try_lock expecting an HMX type arg in
   * r0), trap0(#0x1d) triggers a fatal CDSP/SoC reset. Report symbol presence
   * via out.sym_flags and leave hmx_lock_rc at the sentinel unless CRM HMX
   * power-on is added in a future phase.
   */
  (void)in.try_hmx_lock;
#else
  (void)in.try_hmx_lock;
#endif

  out.pcycle_after = fh_read_pcycle();
  fh_memcpy(pra[1].buf, &out, (uint32_t)sizeof(out));
  return FH_AEE_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* Exported entry points (default visibility)                                */
/* ------------------------------------------------------------------------- */

__attribute__((visibility("default"))) int freehexagon_vlut_skel_invoke(
    uint32_t _sc, dsp_remote_arg_t *_pra) {
  uint32_t method;
  uint32_t nin;
  uint32_t nout;

  if (_pra == NULL) {
    return FH_AEE_EBADPARM;
  }
  method = FH_REMOTE_SCALARS_METHOD(_sc);
  nin = FH_REMOTE_SCALARS_INBUFS(_sc);
  nout = FH_REMOTE_SCALARS_OUTBUFS(_sc);

  switch (method) {
    case FH_DSP_METHOD_PING:
      /* Enforce declared buffer counts when the caller supplied them. */
      if ((nin + nout) != 0u && (nin < 1u || nout < 1u)) {
        return FH_AEE_EBADPARM;
      }
      return fh_handle_ping(_pra);
    case FH_DSP_METHOD_VLUT4_GEMV:
      if ((nin + nout) != 0u && (nin < 3u || nout < 2u)) {
        return FH_AEE_EBADPARM;
      }
      return fh_handle_vlut4_gemv(_pra);
    case FH_DSP_METHOD_HMX_PROBE:
      if ((nin + nout) != 0u && (nin < 1u || nout < 1u)) {
        return FH_AEE_EBADPARM;
      }
      return fh_handle_hmx_probe(_pra);
    default:
      return FH_AEE_EUNSUPPORTED;
  }
}

__attribute__((visibility("default"))) int
freehexagon_vlut_skel_handle_invoke(uint64_t _h, uint32_t _sc,
                                    dsp_remote_arg_t *_pra) {
  /*
   * Multi-domain _modver=1.0 handle lifecycle protocol:
   *   open:  _h == 0, _sc == 0x00020001 (method=0, 2 inbufs, 1 outhandle)
   *          -> write non-zero 64-bit handle to _pra[2]
   *   close: _h == 0, _sc == 0x01000010 (method=1, 1 inhandle) -> return 0
   */
  if (_h == 0ull && _sc == 0x00020001u) {
    uint64_t h = 1ull;
    if (_pra == NULL) {
      return FH_AEE_EBADPARM;
    }
    fh_memcpy(&_pra[2], &h, (uint32_t)sizeof(h));
    return FH_AEE_SUCCESS;
  }
  if (_h == 0ull && _sc == 0x01000010u) {
    return FH_AEE_SUCCESS;
  }
  return freehexagon_vlut_skel_invoke(_sc, _pra);
}

__attribute__((visibility("default"))) int skel_invoke(uint32_t _sc,
                                                       dsp_remote_arg_t *_pra) {
  return freehexagon_vlut_skel_invoke(_sc, _pra);
}
