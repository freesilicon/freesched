/* SPDX-License-Identifier: Apache-2.0 */
/*
 * freehexagon_dsp_abi.h - Phase 2 Clean-Room Hexagon v73 HVX 128B DSP ABI.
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
 * This header is shared verbatim by:
 *   - the 32-bit Hexagon v73 DSP skeleton (compiled with __hexagon__), and
 *   - the 64-bit aarch64 Linux host runner.
 *
 * Every payload struct below has a fixed size and identical layout on both
 * sides: payload structs contain no pointers and no size_t, only fixed-width
 * integer fields.  Sizes and key offsets are pinned with _Static_assert so a
 * layout drift on either target is a compile error, not a silent wire bug.
 *
 * Packed weight & activation memory layout (normative)
 * -----------------------------------------------------
 * Columns are processed in 256-element blocks.  Each block is 128 packed
 * bytes of 4-bit codebook indices.  Within block blk (elements
 * blk*256 .. blk*256+255), for j = 0..127:
 *
 *   packed_row[blk*128 + j] low  nibble (& 0x0F) = index of element blk*256 + j
 *   packed_row[blk*128 + j] high nibble (>> 4)   = index of element blk*256 + 128 + j
 *
 * This split-half layout maps perfectly onto HVX 128B: one 128B load brings
 * in 256 nibbles; vand with 0x0F0F0F0F yields indices for elements 0..127 in
 * lane order, vlsrw by 4 + vand yields elements 128..255 in lane order, two
 * vlut32 instructions expand both halves to int8 weights, and the matching
 * activation halves are already contiguous, so two vrmpy instructions
 * accumulate all 256 int8*int8 -> int32 MACs with zero shuffles.
 *
 * vlut32 (V6_vlutvvb_128B) bit semantics with Rt = 0: for a 4-bit index idx
 * in 0..15 the even byte of halfword idx of the LUT vector is selected, i.e.
 * vlut_bytes[2*idx].  Build the 128-byte LUT vector as
 *   lut_bytes[2*h] = lut_bytes[2*h+1] = (uint8_t)codebook[h & 15], h = 0..63
 * and V6_vlutvvb_128B(vidx, vlut, 0) yields exact signed codebook[idx] bytes.
 * V6_vrmpybv_acc_128B is signed int8 * signed int8 -> int32 4-way
 * reduce-accumulate, so summing its 32 int32 lanes gives the exact scalar
 * dot product, bit-for-bit.
 */

#ifndef FREEHEXAGON_DSP_ABI_H
#define FREEHEXAGON_DSP_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* Magic and version                                                         */
/* ------------------------------------------------------------------------- */

#define FH_DSP_MAGIC 0x46485633u /* "FHV3" */
#define FH_DSP_ABI_VERSION 1u

/* ------------------------------------------------------------------------- */
/* Method IDs (encoded in FastRPC scalars, see FH_REMOTE_SCALARS_* below)    */
/* ------------------------------------------------------------------------- */

#define FH_DSP_METHOD_PING 0u
#define FH_DSP_METHOD_VLUT4_GEMV 1u
#define FH_DSP_METHOD_HMX_PROBE 2u

/* ------------------------------------------------------------------------- */
/* FastRPC scalars packing, matching the public Qualcomm FastRPC remote.h    */
/*                                                                           */
/*   bits 29..31  nAttr                                                      */
/*   bits 24..28  nMethod (5 bits)                                           */
/*   bits 16..23  nIn    (number of input buffers)                           */
/*   bits  8..15  nOut   (number of output buffers)                          */
/*   bits  4..7   noIn   (number of input handles)                           */
/*   bits  0..3   noOut  (number of output handles)                          */
/* ------------------------------------------------------------------------- */

#define FH_REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut)    \
  ((uint32_t)(((uint32_t)(nAttr) << 29) | ((uint32_t)(nMethod) << 24) |    \
              ((uint32_t)(nIn) << 16) | ((uint32_t)(nOut) << 8) |           \
              ((uint32_t)(noIn) << 4) | ((uint32_t)(noOut) << 0)))

#define FH_REMOTE_SCALARS_MAKE(nMethod, nIn, nOut) \
  FH_REMOTE_SCALARS_MAKEX(0u, nMethod, nIn, nOut, 0u, 0u)

#define FH_REMOTE_SCALARS_METHOD(sc) (((sc) >> 24) & 0x1Fu)
#define FH_REMOTE_SCALARS_INBUFS(sc) (((sc) >> 16) & 0xFFu)
#define FH_REMOTE_SCALARS_OUTBUFS(sc) (((sc) >> 8) & 0xFFu)
#define FH_REMOTE_SCALARS_INHANDLES(sc) (((sc) >> 4) & 0xFu)
#define FH_REMOTE_SCALARS_OUTHANDLES(sc) (((sc) >> 0) & 0xFu)
#define FH_REMOTE_SCALARS_ATTR(sc) (((sc) >> 29) & 0x7u)

/* All pcycle_* fields sample the 19.2 MHz hardware timer via the
 * c31:30 register pair (QTimer ticks); ticks / 19.2 = microseconds.
 * On host builds the fields are emulated monotonic counters. */

/* Return codes: 0 is AEE_SUCCESS; negative values are skeleton errors. */
#define FH_AEE_SUCCESS 0
#define FH_AEE_EFAILED (-1)
#define FH_AEE_EBADPARM (-2)
#define FH_AEE_EUNSUPPORTED (-3)

/* fh_dsp_ping_out_t.sym_flags / fh_dsp_hmx_probe_out_t.sym_flags bits. */
#define FH_SYM_F_QURT_HVX_LOCK (1u << 0)
#define FH_SYM_F_QURT_HVX_UNLOCK (1u << 1)
#define FH_SYM_F_QURT_HVX_GET_UNITS (1u << 2)
#define FH_SYM_F_QURT_HMX_LOCK (1u << 3)
#define FH_SYM_F_QURT_HMX_UNLOCK (1u << 4)
#define FH_SYM_F_QURT_HMX_TRY_LOCK (1u << 5)
#define FH_SYM_F_HAP_QUERY_TOTAL_VTCM (1u << 6)
#define FH_SYM_F_COMPUTE_RES_ATTR_INIT (1u << 7)

/* Sentinel hvx_lock_rc when qurt_hvx_lock is not resolved at runtime. */
#define FH_HVX_LOCK_RC_NO_SYMBOL (-1)

/* QURT_HVX_MODE_128B as passed to qurt_hvx_lock(). */
#define FH_QURT_HVX_MODE_128B 1

/* Geometry of the packed layout. */
#define FH_DSP_COLS_PER_BLOCK 256u
#define FH_DSP_PACKED_BYTES_PER_BLOCK 128u

/* ------------------------------------------------------------------------- */
/* Method 0: PING                                                            */
/*   pra[0] = fh_dsp_ping_in_t  (in)                                         */
/*   pra[1] = fh_dsp_ping_out_t (out)                                        */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;          /* FH_DSP_MAGIC */
  uint32_t probe_hvx_lock; /* nonzero: probe qurt_hvx_lock(128B)+unlock */
  uint32_t reserved[2];
} fh_dsp_ping_in_t;

typedef struct {
  uint32_t magic;       /* FH_DSP_MAGIC */
  uint32_t abi_version; /* FH_DSP_ABI_VERSION */
  uint32_t is_hexagon;  /* 1 when running on Hexagon, else 0 */
  uint32_t hvx_units_raw; /* raw qurt_hvx_get_units() result, 0 if absent */
  int32_t hvx_lock_rc;    /* probe result; FH_HVX_LOCK_RC_NO_SYMBOL if absent */
  uint32_t sym_flags;     /* FH_SYM_F_* bits for resolved weak symbols */
  uint64_t pcycle_before; /* c31:30 QTimer ticks on entry; ticks/19.2 = us */
  uint64_t pcycle_after;  /* c31:30 sampled before return */
  uint32_t reserved[2];
} fh_dsp_ping_out_t;

/* ------------------------------------------------------------------------- */
/* Method 1: VLUT4 GEMV                                                      */
/*   pra[0] = fh_dsp_vlut_desc_t    (in)                                     */
/*   pra[1] = packed weights        (in)  rows * (cols/2) bytes              */
/*   pra[2] = int8 activations      (in)  batch * cols bytes                 */
/*   pra[3] = int32 outputs         (out) batch * rows int32 values          */
/*   pra[4] = fh_dsp_vlut_receipt_t (out)                                    */
/*                                                                           */
/* Output[b * rows + r] = sum_c codebook[idx(r, c)] * act[b * cols + c]      */
/* where idx(r, c) is the 4-bit packed index defined by the split-half       */
/* block layout described at the top of this header.                         */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;  /* FH_DSP_MAGIC */
  uint32_t batch;  /* number of activation rows, e.g. 1 or 16 */
  uint32_t rows;   /* weight/output rows, e.g. 1024 (or a shard, e.g. 512) */
  uint32_t cols;   /* reduction dimension; multiple of 256, e.g. 1024 */
  uint32_t iters;  /* kernel repetitions inside the pcycle bracket, 1..1000 */
  uint32_t use_hvx; /* 1 = HVX 128B vlut32+vrmpy kernel, 0 = scalar kernel */
  int8_t codebook[16]; /* 16-entry int8 codebook */
  uint32_t reserved[6];
} fh_dsp_vlut_desc_t;

typedef struct {
  uint32_t magic;      /* FH_DSP_MAGIC */
  int32_t status;      /* 0 on success, negative FH_AEE_* on failure */
  int32_t hvx_lock_rc; /* qurt_hvx_lock() result or NO_SYMBOL sentinel */
  uint32_t used_hvx;   /* 1 when the HVX kernel actually ran, else 0 */
  uint32_t hvx_units_raw; /* raw qurt_hvx_get_units() result, 0 if absent */
  uint32_t checksum;      /* XOR/additive checksum over all output int32s */
  uint64_t pcycle_start;  /* c31:30 before the iters loop */
  uint64_t pcycle_end;    /* c31:30 after the iters loop */
  uint64_t pcycle_per_iter; /* (pcycle_end - pcycle_start) / iters */
} fh_dsp_vlut_receipt_t;

/* ------------------------------------------------------------------------- */
/* Method 2: HMX / VTCM PROBE                                                */
/*   pra[0] = fh_dsp_hmx_probe_in_t  (in)                                    */
/*   pra[1] = fh_dsp_hmx_probe_out_t (out)                                   */
/* ------------------------------------------------------------------------- */

typedef struct {
  uint32_t magic;        /* FH_DSP_MAGIC */
  uint32_t try_hmx_lock; /* nonzero: attempt qurt_hmx_try_lock / lock+unlock */
  uint32_t reserved[2];
} fh_dsp_hmx_probe_in_t;

typedef struct {
  uint32_t magic;          /* FH_DSP_MAGIC */
  uint32_t abi_version;    /* FH_DSP_ABI_VERSION */
  uint32_t is_hexagon;     /* 1 on Hexagon, else 0 */
  uint32_t sym_flags;      /* FH_SYM_F_* bits */
  uint32_t hvx_units_raw;  /* raw qurt_hvx_get_units() */
  int32_t hmx_lock_rc;     /* lock return code or FH_HVX_LOCK_RC_NO_SYMBOL */
  int32_t hmx_unlock_rc;   /* unlock return code or FH_HVX_LOCK_RC_NO_SYMBOL */
  int32_t vtcm_query_rc;   /* HAP_query_total_VTCM() rc or NO_SYMBOL */
  uint32_t vtcm_page_size; /* bytes per VTCM page */
  uint32_t vtcm_page_count;/* number of VTCM pages */
  uint64_t vtcm_total_bytes; /* (uint64_t)vtcm_page_size * vtcm_page_count */
  uint64_t pcycle_before;  /* c31:30 sampled on entry */
  uint64_t pcycle_after;   /* c31:30 sampled before return */
} fh_dsp_hmx_probe_out_t;

/* ------------------------------------------------------------------------- */
/* Remote argument descriptor (FastRPC remote_arg buffer form).              */
/*                                                                           */
/* On 32-bit Hexagon this is exactly 8 bytes (32-bit pointer + length),      */
/* matching the DSP-side FastRPC ABI.  On 64-bit hosts the pointer is 8      */
/* bytes and an explicit pad keeps len at a fixed offset; the host form is   */
/* only used in-process (mock transport) or translated field-by-field into   */
/* the libcdsprpc / kernel argument arrays, never sent over the wire as-is.  */
/* ------------------------------------------------------------------------- */

typedef struct {
  void *buf;
  uint32_t len;
#if !defined(__hexagon__)
  uint32_t reserved_pad; /* keeps the 64-bit host struct 8-byte aligned */
#endif
} fh_remote_arg_t;

/* DSP-side name for the same descriptor. */
typedef fh_remote_arg_t dsp_remote_arg_t;

#if defined(__cplusplus)
#define FH_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define FH_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* ------------------------------------------------------------------------- */
/* Fixed layout guarantees (identical on 32-bit Hexagon and 64-bit aarch64)  */
/* ------------------------------------------------------------------------- */

FH_STATIC_ASSERT(sizeof(fh_dsp_ping_in_t) == 16u, "fh_dsp_ping_in_t must be 16 B");
FH_STATIC_ASSERT(sizeof(fh_dsp_ping_out_t) == 48u, "fh_dsp_ping_out_t must be 48 B");
FH_STATIC_ASSERT(sizeof(fh_dsp_vlut_desc_t) == 64u, "fh_dsp_vlut_desc_t must be 64 B");
FH_STATIC_ASSERT(sizeof(fh_dsp_vlut_receipt_t) == 48u,
               "fh_dsp_vlut_receipt_t must be 48 B");
FH_STATIC_ASSERT(sizeof(fh_dsp_hmx_probe_in_t) == 16u,
               "fh_dsp_hmx_probe_in_t must be 16 B");
FH_STATIC_ASSERT(sizeof(fh_dsp_hmx_probe_out_t) == 64u,
               "fh_dsp_hmx_probe_out_t must be 64 B");

FH_STATIC_ASSERT(offsetof(fh_dsp_ping_in_t, magic) == 0u, "ping_in.magic @0");
FH_STATIC_ASSERT(offsetof(fh_dsp_ping_in_t, probe_hvx_lock) == 4u,
               "ping_in.probe_hvx_lock @4");

FH_STATIC_ASSERT(offsetof(fh_dsp_ping_out_t, magic) == 0u, "ping_out.magic @0");
FH_STATIC_ASSERT(offsetof(fh_dsp_ping_out_t, abi_version) == 4u,
               "ping_out.abi_version @4");
FH_STATIC_ASSERT(offsetof(fh_dsp_ping_out_t, is_hexagon) == 8u,
               "ping_out.is_hexagon @8");
FH_STATIC_ASSERT(offsetof(fh_dsp_ping_out_t, hvx_units_raw) == 12u,
               "ping_out.hvx_units_raw @12");
FH_STATIC_ASSERT(offsetof(fh_dsp_ping_out_t, hvx_lock_rc) == 16u,
               "ping_out.hvx_lock_rc @16");
FH_STATIC_ASSERT(offsetof(fh_dsp_ping_out_t, sym_flags) == 20u,
               "ping_out.sym_flags @20");
FH_STATIC_ASSERT(offsetof(fh_dsp_ping_out_t, pcycle_before) == 24u,
               "ping_out.pcycle_before @24");
FH_STATIC_ASSERT(offsetof(fh_dsp_ping_out_t, pcycle_after) == 32u,
               "ping_out.pcycle_after @32");

FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_desc_t, magic) == 0u, "desc.magic @0");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_desc_t, batch) == 4u, "desc.batch @4");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_desc_t, rows) == 8u, "desc.rows @8");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_desc_t, cols) == 12u, "desc.cols @12");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_desc_t, iters) == 16u, "desc.iters @16");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_desc_t, use_hvx) == 20u, "desc.use_hvx @20");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_desc_t, codebook) == 24u,
               "desc.codebook @24");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_desc_t, reserved) == 40u,
               "desc.reserved @40");

FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, magic) == 0u, "receipt.magic @0");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, status) == 4u,
               "receipt.status @4");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, hvx_lock_rc) == 8u,
               "receipt.hvx_lock_rc @8");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, used_hvx) == 12u,
               "receipt.used_hvx @12");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, hvx_units_raw) == 16u,
               "receipt.hvx_units_raw @16");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, checksum) == 20u,
               "receipt.checksum @20");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, pcycle_start) == 24u,
               "receipt.pcycle_start @24");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, pcycle_end) == 32u,
               "receipt.pcycle_end @32");
FH_STATIC_ASSERT(offsetof(fh_dsp_vlut_receipt_t, pcycle_per_iter) == 40u,
               "receipt.pcycle_per_iter @40");

#if defined(__hexagon__)
FH_STATIC_ASSERT(sizeof(dsp_remote_arg_t) == 8u,
               "dsp_remote_arg_t must be 8 B on 32-bit Hexagon");
FH_STATIC_ASSERT(sizeof(void *) == 4u, "Hexagon skeleton expects 32-bit pointers");
#endif

/* ------------------------------------------------------------------------- */
/* Shared buffer-size helpers (64-bit math to catch overflow early)          */
/* ------------------------------------------------------------------------- */

/* Packed weight bytes for one row: cols/2 (cols is a multiple of 256).
 * Written as a shift so freestanding 32-bit code needs no 64-bit divide
 * runtime helper. */
#define FH_DSP_PACKED_ROW_BYTES(cols) ((uint64_t)(cols) >> 1)
/* Total packed weight bytes. */
#define FH_DSP_PACKED_BYTES(rows, cols) \
  ((uint64_t)(rows) * FH_DSP_PACKED_ROW_BYTES(cols))
/* Total activation bytes. */
#define FH_DSP_ACT_BYTES(batch, cols) ((uint64_t)(batch) * (uint64_t)(cols))
/* Total output bytes. */
#define FH_DSP_OUT_BYTES(batch, rows) \
  ((uint64_t)(batch) * (uint64_t)(rows) * 4u)

/*
 * Decode one 4-bit index from a packed row (scalar reference form of the
 * normative split-half layout).  col is in [0, cols).
 */
#if defined(__GNUC__) || defined(__clang__)
#define FH_DSP_MAYBE_UNUSED __attribute__((unused))
#else
#define FH_DSP_MAYBE_UNUSED
#endif
static inline FH_DSP_MAYBE_UNUSED uint32_t fh_dsp_packed_index(const uint8_t *packed_row,
                                           uint32_t col) {
  uint32_t blk = col / FH_DSP_COLS_PER_BLOCK;
  uint32_t within = col % FH_DSP_COLS_PER_BLOCK;
  if (within < 128u) {
    return (uint32_t)(packed_row[blk * FH_DSP_PACKED_BYTES_PER_BLOCK + within] &
                      0x0Fu);
  }
  return (uint32_t)(packed_row[blk * FH_DSP_PACKED_BYTES_PER_BLOCK +
                                (within - 128u)] >>
                    4) &
         0x0Fu;
}

#ifdef __cplusplus
}
#endif

#undef FH_STATIC_ASSERT
#undef FH_DSP_MAYBE_UNUSED

#endif /* FREEHEXAGON_DSP_ABI_H */
