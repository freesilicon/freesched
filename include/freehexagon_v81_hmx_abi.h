/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * freehexagon_v81_hmx_abi.h - Shared Clean-Room Hexagon v81 HMX Bring-Up & Stage C
 * Adreno 840 <-> v81 AHardwareBuffer Zero-Copy VLA ABI.
 *
 * Shared verbatim by:
 *   - libfreehexagon_v81_hmx_skel.so (3-PHDR upstream LLVM 23.1.6 Hexagon v81)
 *   - sm8850_v81_hmx_probe           (Hexagon v81 HMX bring-up probe)
 *   - Adreno 840 <-> v81 VLA (zero-copy AHardwareBuffer runner)
 */

#ifndef FH_V81_HMX_ABI_H
#define FH_V81_HMX_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define FH_V81_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define FH_V81_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define FH_V81_MAGIC 0x46483831u /* "FH81" */
#define FH_V81_ABI_VERSION 1u

#define FH_V81_OK 0
#define FH_V81_EFAILED (-1)
#define FH_V81_EBADPARM (-2)
#define FH_V81_EUNSUPPORTED (-3)
#define FH_V81_EBADSTATE (-4)

/* FastRPC scalar packing: method[28:24] | nIn[23:16] | nOut[15:8] */
#define FH_V81_SCALARS_MAKE(method, nIn, nOut) \
  ((uint32_t)(((uint32_t)(method) << 24) | ((uint32_t)(nIn) << 16) | \
              ((uint32_t)(nOut) << 8)))
#define FH_V81_SCALARS_METHOD(sc) (((sc) >> 24) & 0x1Fu)

/* Methods */
#define FH_V81_METHOD_PING             0u /* --step hvx (nIn=1, nOut=1) */
#define FH_V81_METHOD_HMX_POWER        1u /* --step hmx-power (nIn=1, nOut=1) */
#define FH_V81_METHOD_HMX_CRM          2u /* --step hmx-crm (nIn=1, nOut=1) */
#define FH_V81_METHOD_HMX_NOP          3u /* --step hmx-nop (nIn=3, nOut=2) or clracc (nIn=1, nOut=1) */
#define FH_V81_METHOD_HMX_GEMM         4u /* --step hmx-gemm (nIn=3, nOut=2) */
#define FH_V81_METHOD_LOAD_W           5u /* VLA cache W in VTCM (nIn=2, nOut=1) */
#define FH_V81_METHOD_RUN_PROJ_CROUTON 6u /* VLA zero-copy proj (nIn=2, nOut=2) */
#define FH_V81_METHOD_SHUTDOWN         7u /* Clean teardown (nIn=1, nOut=1) */

/* Ping flags */
#define FH_V81_PING_F_TURBO (1u << 0)
#define FH_V81_PING_F_HVX   (1u << 1)

/* HMX power mode selection flags */
#define FH_V81_PWR_F_TRY_V2_MAX     (1u << 0) /* HAP_power_set_HMX_v2 MAX 0xFFFF */
#define FH_V81_PWR_F_TRY_V2_TURL2   (1u << 1) /* HAP_power_set_HMX_v2 TUR_L2 0x02B0 */
#define FH_V81_PWR_F_TRY_V2_DEFAULT (1u << 2) /* HAP_power_set_HMX_v2 pick_default=1 */
#define FH_V81_PWR_F_TRY_V1         (1u << 3) /* HAP_power_set_HMX type=13 on same ctx */
#define FH_V81_PWR_F_ALL_FALLBACK   (0x0Fu)

/* HMX execution flags */
#define FH_V81_HMX_F_USE_HW      (1u << 0)
#define FH_V81_HMX_F_CLRACC_ONLY (1u << 1) /* Method 3: only execute syncht; mxclracc.hf; syncht */

/* VLA LOAD_W flags */
#define FH_V81_W_F_IS_PACKED     (1u << 0) /* W is already WeightsF16_TCM */

/* VLA RUN_PROJ_CROUTON flags */
#define FH_V81_PROJ_F_USE_HW      (1u << 0)
#define FH_V81_PROJ_F_A_IS_CROUTON (1u << 1)
#define FH_V81_PROJ_F_C_IS_CROUTON (1u << 2)
#define FH_V81_PROJ_F_CACHE_CLEAN  (1u << 3) /* qurt_mem_cache_clean A in / C out */

/* FP16 post-op cvt_ctrl values */
#define FH_V81_CVT_RELU   0x00000000u
#define FH_V81_CVT_NOP    0x00000002u
#define FH_V81_CVT_NOP_B7 0x00000082u

/* Resolved weak-symbol capability bits (ZERO qurt_hmx_*!) */
#define FH_V81_SYM_HAP_POWER       (1u << 0)
#define FH_V81_SYM_CRM_INIT        (1u << 1)
#define FH_V81_SYM_CRM_VTCM        (1u << 2)
#define FH_V81_SYM_CRM_HMX_PARAM   (1u << 3)
#define FH_V81_SYM_CRM_ACQUIRE     (1u << 4)
#define FH_V81_SYM_CRM_GET_VTCM    (1u << 5)
#define FH_V81_SYM_CRM_HMX_LOCK    (1u << 6)
#define FH_V81_SYM_CRM_HMX_UNLOCK  (1u << 7)
#define FH_V81_SYM_CRM_RELEASE     (1u << 8)
#define FH_V81_SYM_HVX_LOCK        (1u << 9)
#define FH_V81_SYM_HVX_GET_UNITS   (1u << 10)
#define FH_V81_SYM_HAP_QUERY_VTCM  (1u << 11)
#define FH_V81_SYM_CACHE_CLEAN     (1u << 12)
#define FH_V81_SYM_CRM_SERIALIZE   (1u << 13)

/* Expected 128B HVX sanity vector sum: sum_{i=0..31}(0x300 + 4*i) */
#define FH_V81_HVX_EXPECTED_SUM 26560u

/* Method 0: PING / HVX 128B sanity */
typedef struct {
  uint32_t magic;
  uint32_t flags;
  uint32_t reserved[2];
} fh_v81_ping_in_t;

typedef struct {
  uint32_t magic;
  uint32_t abi_version;
  uint32_t is_hexagon;
  uint32_t compiled_arch;
  uint32_t live_isa_compiled;
  uint32_t sym_mask;
  uint32_t hvx_units_raw;
  int32_t vtcm_query_rc;
  uint32_t vtcm_page_size;
  uint32_t vtcm_page_count;
  uint32_t vtcm_total_bytes;
  int32_t apptype_rc;
  int32_t turbo_rc;
  int32_t hvx_pwr_rc;
  int32_t hvx_lock_rc;
  uint32_t hvx_checksum;
  uint32_t eff_mhz_x1000;
  uint32_t reserved;
  uint64_t utimer_before;
  uint64_t utimer_after;
  uint64_t upcycle_before;
  uint64_t upcycle_after;
} fh_v81_ping_out_t;

/* Method 1: Isolated HMX Power & Clock (HAP_power_set_HMX_v2 on shared ctx) */
typedef struct {
  uint32_t magic;
  uint32_t flags; /* FH_V81_PWR_F_* */
  uint32_t reserved[2];
} fh_v81_power_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t apptype_rc;
  int32_t turbo_rc;
  int32_t hvx_pwr_rc;
  int32_t hmx_v2_max_rc;
  int32_t hmx_v2_turl2_rc;
  int32_t hmx_v2_def_rc;
  int32_t hmx_v1_rc;
  uint32_t hmx_mode_used; /* 1=v2_max, 2=v2_turl2, 3=v2_def, 4=v1, 0=none */
  uint32_t eff_mhz_x1000;
  uint32_t sym_mask;
} fh_v81_power_out_t;

/* Method 2: Isolated CRM VTCM + HMX Acquire & Lock/Unlock(ctx_id) */
typedef struct {
  uint32_t magic;
  uint32_t vtcm_req_mb; /* e.g. 8 */
  uint32_t timeout_us;  /* e.g. 2000000 */
  uint32_t test_lock;   /* 1 = run compute_resource_hmx_lock + unlock(ctx_id) */
} fh_v81_crm_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t vtcm_param_rc;
  int32_t hmx_param_rc;
  uint32_t ctx_id;
  uint32_t vtcm_bytes;
  uint32_t vtcm_addr_low;
  int32_t lock_rc;
  int32_t unlock_rc;
  uint32_t reserved;
} fh_v81_crm_out_t;

/* Method 3 (HMX_NOP) & Method 4 (HMX_GEMM) */
typedef struct {
  uint32_t magic;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t flags;    /* FH_V81_HMX_F_* */
  uint32_t iters;
  uint32_t cvt_ctrl; /* FH_V81_CVT_* */
  uint32_t reserved;
} fh_v81_gemm_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t hmx_lock_rc;
  int32_t hmx_unlock_rc;
  uint32_t used_hmx;
  uint32_t used_vtcm;
  uint64_t utimer_start;
  uint64_t utimer_end;
  uint64_t upcycle_start;
  uint64_t upcycle_end;
  uint64_t utimer_per_iter;
  uint64_t upcycle_per_iter;
} fh_v81_gemm_out_t;

/* Method 5: VLA LOAD_W (persistent VTCM cache at vtcm_ptr + 0)
 * pra[0] = fh_v81_load_w_in_t
 * pra[1] = W_buf (N * K * 2 B)
 * pra[2] = fh_v81_load_w_out_t
 */
typedef struct {
  uint32_t magic;
  uint32_t n;
  uint32_t k;
  uint32_t flags; /* FH_V81_W_F_* */
} fh_v81_load_w_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t w_vtcm_bytes;
  uint32_t n_tiles;
  uint32_t k_tiles;
  uint32_t reserved;
} fh_v81_load_w_out_t;

/* Method 6: VLA RUN_PROJ_CROUTON (zero-copy AHB DMA-BUF in/out)
 * pra[0] = fh_v81_proj_in_t
 * pra[1] = A_buf (M * K * 2 B; F16Crouton_TCM if FH_V81_PROJ_F_A_IS_CROUTON)
 * pra[2] = C_buf (M * N * 2 B; F16Crouton_TCM if FH_V81_PROJ_F_C_IS_CROUTON)
 * pra[3] = fh_v81_proj_out_t
 */
typedef struct {
  uint32_t magic;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t flags;    /* FH_V81_PROJ_F_* */
  uint32_t cvt_ctrl; /* FH_V81_CVT_NOP or FH_V81_CVT_RELU */
  uint32_t reserved[2];
} fh_v81_proj_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t hmx_lock_rc;
  int32_t hmx_unlock_rc;
  uint32_t used_hmx;
  uint32_t used_vtcm;
  uint64_t utimer_total;
  uint64_t utimer_hmx;
  uint64_t upcycle_hmx;
} fh_v81_proj_out_t;

/* Method 7: SHUTDOWN */
typedef struct {
  uint32_t magic;
  uint32_t reserved[3];
} fh_v81_shutdown_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t release_rc;
  int32_t pwr_off_rc;
} fh_v81_shutdown_out_t;

/* FastRPC remote_arg ABI (8B on 32-bit Hexagon, 16B on 64-bit ARM64) */
typedef struct {
  void *buf;
  uint32_t len;
#if !defined(__hexagon__)
  uint32_t reserved_pad;
#endif
} fh_v81_remote_arg_t;

int fh_v81_hmx_skel_invoke(uint32_t sc, fh_v81_remote_arg_t *pra);
int fh_v81_hmx_skel_handle_invoke(uint64_t h, uint32_t sc,
                                  fh_v81_remote_arg_t *pra);
int skel_invoke(uint32_t sc, fh_v81_remote_arg_t *pra);

FH_V81_STATIC_ASSERT(sizeof(fh_v81_ping_in_t) == 16u, "ping_in 16B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_ping_out_t) == 104u, "ping_out 104B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_power_in_t) == 16u, "power_in 16B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_power_out_t) == 48u, "power_out 48B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_crm_in_t) == 16u, "crm_in 16B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_crm_out_t) == 40u, "crm_out 40B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_gemm_in_t) == 32u, "gemm_in 32B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_gemm_out_t) == 72u, "gemm_out 72B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_load_w_in_t) == 16u, "load_w_in 16B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_load_w_out_t) == 24u, "load_w_out 24B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_proj_in_t) == 32u, "proj_in 32B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_proj_out_t) == 48u, "proj_out 48B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_shutdown_in_t) == 16u, "shut_in 16B");
FH_V81_STATIC_ASSERT(sizeof(fh_v81_shutdown_out_t) == 16u, "shut_out 16B");

#undef FH_V81_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* FH_V81_HMX_ABI_H */
