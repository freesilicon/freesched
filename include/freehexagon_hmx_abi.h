/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * freehexagon_hmx_abi.h - Phase 4C Clean-Room Hexagon v73 HMX Systolic
 * Matrix Engine ABI (Single-HTP cdsp0 + Dual-HTP cdsp0+cdsp1).
 *
 * Shared verbatim by:
 *   - libfreehexagon_hmx_skel.so (32-bit Hexagon v73 freestanding skeleton)
 *   - freehexagon_hmx_bench      (64-bit host C11 runner + reference oracle)
 */

#ifndef FREEHEXAGON_HMX_ABI_H
#define FREEHEXAGON_HMX_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define FH_HMX_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define FH_HMX_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define FH_HMX_MAGIC 0x46484D58u /* "FHMX" */
#define FH_HMX_ABI_VERSION 1u

#define FH_HMX_OK 0
#define FH_HMX_EFAILED (-1)
#define FH_HMX_EBADPARM (-2)
#define FH_HMX_EUNSUPPORTED (-3)
#define FH_HMX_EBADSTATE (-4)

/* FastRPC scalar packing */
#define FH_HMX_SCALARS_MAKE(method, nIn, nOut) \
  ((uint32_t)(((uint32_t)(method) << 24) | ((uint32_t)(nIn) << 16) | \
              ((uint32_t)(nOut) << 8)))
#define FH_HMX_SCALARS_METHOD(sc) (((sc) >> 24) & 0x1Fu)

/* Methods */
#define FH_HMX_METHOD_PING 0u
#define FH_HMX_METHOD_INIT 1u
#define FH_HMX_METHOD_TILE_TEST 2u
#define FH_HMX_METHOD_GEMM_BENCH 3u
#define FH_HMX_METHOD_SHUTDOWN 4u

/* Dtypes */
#define FH_HMX_DTYPE_FP16 0u
#define FH_HMX_DTYPE_INT8 1u

/* Execution flags */
#define FH_HMX_F_USE_HW (1u << 0)   /* execute HMX ISA path when compiled in */
#define FH_HMX_F_TURBO  (1u << 1)   /* lock DCVS v3 TURBO_PLUS */

/* FP16 post-op cvt_ctrl values */
#define FH_HMX_CVT_RELU   0x00000000u
#define FH_HMX_CVT_NOP    0x00000002u
#define FH_HMX_CVT_NOP_B7 0x00000082u

/* Resolved weak-symbol capability bits */
#define FH_HMX_SYM_HAP_POWER      (1u << 0)
#define FH_HMX_SYM_CRM_INIT       (1u << 1)
#define FH_HMX_SYM_CRM_VTCM       (1u << 2)
#define FH_HMX_SYM_CRM_HMX_PARAM  (1u << 3)
#define FH_HMX_SYM_CRM_ACQUIRE    (1u << 4)
#define FH_HMX_SYM_CRM_GET_VTCM   (1u << 5)
#define FH_HMX_SYM_CRM_HMX_LOCK   (1u << 6)
#define FH_HMX_SYM_CRM_HMX_UNLOCK (1u << 7)
#define FH_HMX_SYM_CRM_RELEASE    (1u << 8)
#define FH_HMX_SYM_HVX_LOCK       (1u << 9)

typedef struct {
  uint32_t magic;
  uint32_t reserved[3];
} fh_hmx_ping_in_t;

typedef struct {
  uint32_t magic;
  uint32_t abi_version;
  uint32_t is_hexagon;
  uint32_t live_isa_compiled;
  uint32_t sym_mask;
  uint32_t reserved;
  uint64_t utimer_before;
  uint64_t utimer_after;
} fh_hmx_ping_out_t;

typedef struct {
  uint32_t magic;
  uint32_t flags;       /* FH_HMX_F_TURBO */
  uint32_t vtcm_req_mb; /* e.g. 8 */
  uint32_t timeout_us;  /* e.g. 2000000 */
} fh_hmx_init_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t turbo_rc;
  int32_t hmx_pwr_rc;
  uint32_t ctx_id;
  uint32_t vtcm_bytes;
  uint32_t vtcm_addr_low;
  uint32_t eff_mhz_x1000;
  uint32_t sym_mask;
  uint32_t live_isa_compiled;
  uint64_t utimer_delta;
  uint64_t pcycle_delta;
} fh_hmx_init_out_t;

/* Method 2: Stage-1 single-tile HMX falsification
 * pra[0] = fh_hmx_tile_in_t
 * pra[1] = tile A bytes (M * K * elem_bytes)
 * pra[2] = tile B bytes (K * N * elem_bytes)
 * pra[3] = tile C out bytes (M * N * out_elem_bytes)
 * pra[4] = fh_hmx_tile_out_t
 */
typedef struct {
  uint32_t magic;
  uint32_t dtype; /* FH_HMX_DTYPE_FP16 or INT8 */
  uint32_t tile_m;
  uint32_t tile_n;
  uint32_t tile_k;
  uint32_t flags; /* FH_HMX_F_USE_HW */
  uint32_t iters;
  uint32_t cvt_ctrl; /* FH_HMX_CVT_* */
} fh_hmx_tile_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t hmx_lock_rc;
  int32_t hmx_unlock_rc;
  uint32_t used_hmx;
  uint32_t used_vtcm;
  uint64_t utimer_start;
  uint64_t utimer_end;
  uint64_t pcycle_start;
  uint64_t pcycle_end;
} fh_hmx_tile_out_t;

/* Method 3: Stage-2 systolic GEMM benchmark ([M, K] x [K, N], row-major B^T or B)
 * pra[0] = fh_hmx_gemm_in_t
 * pra[1] = A bytes (M * K * elem_bytes)
 * pra[2] = B bytes (N * K * elem_bytes, row-major [N, K])
 * pra[3] = C out bytes (M * N * out_elem_bytes)
 * pra[4] = fh_hmx_gemm_out_t
 */
typedef struct {
  uint32_t magic;
  uint32_t dtype;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t flags; /* FH_HMX_F_USE_HW */
  uint32_t iters;
  uint32_t cvt_ctrl; /* FH_HMX_CVT_* */
} fh_hmx_gemm_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t hmx_lock_rc;
  int32_t hmx_unlock_rc;
  uint32_t used_hmx;
  uint32_t used_vtcm;
  uint64_t utimer_start;
  uint64_t utimer_end;
  uint64_t pcycle_start;
  uint64_t pcycle_end;
  uint64_t utimer_per_iter;
  uint64_t pcycle_per_iter;
} fh_hmx_gemm_out_t;

typedef struct {
  uint32_t magic;
  uint32_t reserved[3];
} fh_hmx_shutdown_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t release_rc;
  int32_t pwr_off_rc;
} fh_hmx_shutdown_out_t;

typedef struct {
  void *buf;
  uint32_t len;
#if !defined(__hexagon__)
  uint32_t reserved_pad;
#endif
} fh_hmx_remote_arg_t;

int freehexagon_hmx_skel_invoke(uint32_t sc, fh_hmx_remote_arg_t *pra);
int freehexagon_hmx_skel_handle_invoke(uint64_t h, uint32_t sc,
                                       fh_hmx_remote_arg_t *pra);
int skel_invoke(uint32_t sc, fh_hmx_remote_arg_t *pra);

FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_ping_in_t) == 16u, "ping_in 16B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_ping_out_t) == 40u, "ping_out 40B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_init_in_t) == 16u, "init_in 16B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_init_out_t) == 56u, "init_out 56B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_tile_in_t) == 32u, "tile_in 32B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_tile_out_t) == 56u, "tile_out 56B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_gemm_in_t) == 32u, "gemm_in 32B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_gemm_out_t) == 72u, "gemm_out 72B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_shutdown_in_t) == 16u, "shut_in 16B");
FH_HMX_STATIC_ASSERT(sizeof(fh_hmx_shutdown_out_t) == 16u, "shut_out 16B");

#undef FH_HMX_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* FREEHEXAGON_HMX_ABI_H */
