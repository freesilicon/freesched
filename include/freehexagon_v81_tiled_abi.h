/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * freehexagon_v81_tiled_abi.h - Shared Clean-Room Hexagon v81 Shader-Direct Tiled
 * AHardwareBuffer <-> HMX Zero-Copy VLA ABI (v2).
 *
 * Shared verbatim by:
 *   - libfreehexagon_v81_hmx_tiled_skel.so (3-PHDR upstream LLVM 23.1.6 v81)
 *   - Adreno 840 <-> v81 HMX tiled zero-copy VLA benchmark runner
 *
 * Key upgrades over v1:
 *   1. Persistent DSP-side arena mapping (MAP_ARENA=8 / UNMAP_ARENA=9 via
 *      HAP_mmap2 / HAP_mmap / HAP_mmap_get) AND explicit DSP VA support
 *      (remote_mem_map) via RUN_PROJ_VA=10 (nIn=1, nOut=1, 64B RPC, ZERO 4 MiB
 *      per-frame FastRPC pra[1]/pra[2] buffer marshaling!).
 *   2. Fallback RUN_PROJ_PRA=6 (nIn=2, nOut=2) using the same 128B HVX vmem
 *      + l2fetch streaming path and identical 6-phase UTIMER telemetry.
 *   3. 128B HVX aligned/unaligned 4x-unrolled vmem + l2fetch DDR<->VTCM
 *      streaming copy (replaces scalar u64 loop) + automatic M-strip tiling
 *      when W + A + C exceeds VTCM.
 *   4. Per-phase 19.2 MHz UTIMER sub-timers: inv, a_load, hmx_gemm, c_store,
 *      flush, dsp_total, plus pure HMX ticks and Q6 upcycles.
 */

#ifndef FH_V81_TILED_ABI_H
#define FH_V81_TILED_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define FH_V81_TILED_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define FH_V81_TILED_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define FH_V81_TILED_MAGIC 0x46485432u /* "FHT2" */
#define FH_V81_TILED_ABI_VERSION 2u

#define FH_V81_TILED_OK 0
#define FH_V81_TILED_EFAILED (-1)
#define FH_V81_TILED_EBADPARM (-2)
#define FH_V81_TILED_EUNSUPPORTED (-3)
#define FH_V81_TILED_EBADSTATE (-4)

/* FastRPC URI for libfreehexagon_v81_hmx_tiled_skel.so */
#define FH_V81_TILED_URI_UNSIGNED \
  "file" ":///libfreehexagon_v81_hmx_tiled_skel.so?fh_v81_tiled_skel_handle_invoke&_modver=1.0&_dom=cdsp&_unsignedpd=1"

/* FastRPC scalar packing: method[28:24] | nIn[23:16] | nOut[15:8] */
#define FH_V81_TILED_SCALARS_MAKE(method, nIn, nOut) \
  ((uint32_t)(((uint32_t)(method) << 24) | ((uint32_t)(nIn) << 16) | \
              ((uint32_t)(nOut) << 8)))
#define FH_V81_TILED_SCALARS_METHOD(sc) (((sc) >> 24) & 0x1Fu)

/* Methods */
#define FH_V81_TILED_METHOD_PING        0u  /* (nIn=1, nOut=1) HVX sanity + sym_mask */
#define FH_V81_TILED_METHOD_HMX_POWER   1u  /* (nIn=1, nOut=1) HAP_power_set_HMX_v2 */
#define FH_V81_TILED_METHOD_HMX_CRM     2u  /* (nIn=1, nOut=1) CRM VTCM+HMX acquire */
#define FH_V81_TILED_METHOD_HMX_NOP     3u  /* (nIn=1, nOut=1) or (nIn=3, nOut=2) */
#define FH_V81_TILED_METHOD_HMX_GEMM    4u  /* (nIn=3, nOut=2) VTCM-resident GEMM */
#define FH_V81_TILED_METHOD_LOAD_W      5u  /* (nIn=2, nOut=1) cache W + bs256 in VTCM */
#define FH_V81_TILED_METHOD_RUN_PROJ_PRA 6u /* (nIn=2, nOut=2) fallback pra[1]/pra[2] */
#define FH_V81_TILED_METHOD_SHUTDOWN    7u  /* (nIn=1, nOut=1) unmap + release + off */
#define FH_V81_TILED_METHOD_MAP_ARENA   8u  /* (nIn=1, nOut=1) persistent HAP_mmap2 */
#define FH_V81_TILED_METHOD_UNMAP_ARENA 9u  /* (nIn=1, nOut=1) unmap persistent arena */
#define FH_V81_TILED_METHOD_RUN_PROJ_VA 10u /* (nIn=1, nOut=1) zero-marshal DSP VA */

/* Ping flags */
#define FH_V81_TILED_PING_F_TURBO (1u << 0)
#define FH_V81_TILED_PING_F_HVX   (1u << 1)

/* HMX power mode selection flags */
#define FH_V81_TILED_PWR_F_TRY_V2_MAX     (1u << 0)
#define FH_V81_TILED_PWR_F_TRY_V2_TURL2   (1u << 1)
#define FH_V81_TILED_PWR_F_TRY_V2_DEFAULT (1u << 2)
#define FH_V81_TILED_PWR_F_TRY_V1         (1u << 3)
#define FH_V81_TILED_PWR_F_ALL_FALLBACK   (0x0Fu)

/* HMX execution flags (Methods 3 & 4) */
#define FH_V81_TILED_HMX_F_USE_HW      (1u << 0)
#define FH_V81_TILED_HMX_F_CLRACC_ONLY (1u << 1)

/* LOAD_W flags (Method 5) */
#define FH_V81_TILED_W_F_IS_PACKED (1u << 0) /* W is already WeightsF16_TCM */

/* HAP_mmap2 / HAP_mmap prot flags (from HAP_mem.h) */
#define FH_V81_HAP_PROT_READ              0x01u
#define FH_V81_HAP_PROT_WRITE             0x02u
#define FH_V81_HAP_MEM_CACHE_WRITEBACK    0x10u
#define FH_V81_HAP_MEM_CACHE_NON_SHARED   0x20u
#define FH_V81_HAP_MEM_CACHE_WRITETHROUGH 0x40u

/* RUN_PROJ_VA (Method 10) and RUN_PROJ_PRA (Method 6) flags */
#define FH_V81_TILED_PROJ_F_USE_HW           (1u << 0) /* Live v81 HMX ISA */
#define FH_V81_TILED_PROJ_F_A_IS_CROUTON     (1u << 1) /* A already F16Crouton_TCM */
#define FH_V81_TILED_PROJ_F_C_IS_CROUTON     (1u << 2) /* C written as F16Crouton_TCM */
#define FH_V81_TILED_PROJ_F_CACHE_INV_A      (1u << 3) /* Invalidate A before load */
#define FH_V81_TILED_PROJ_F_CACHE_FLUSH_C    (1u << 4) /* Flush+inv C after store */
#define FH_V81_TILED_PROJ_F_USE_HVX_COPY     (1u << 5) /* 128B HVX vmem streaming copy */
#define FH_V81_TILED_PROJ_F_USE_L2FETCH      (1u << 6) /* l2fetch A before load */
#define FH_V81_TILED_PROJ_F_INLINE_DCCLEAN   (1u << 7) /* dccleaninva vs qurt_mem_cache_clean */
#define FH_V81_TILED_PROJ_F_CACHE_BOTH \
  (FH_V81_TILED_PROJ_F_CACHE_INV_A | FH_V81_TILED_PROJ_F_CACHE_FLUSH_C)
#define FH_V81_TILED_PROJ_F_FAST_DEFAULT \
  (FH_V81_TILED_PROJ_F_USE_HW | FH_V81_TILED_PROJ_F_A_IS_CROUTON | \
   FH_V81_TILED_PROJ_F_C_IS_CROUTON | FH_V81_TILED_PROJ_F_CACHE_BOTH | \
   FH_V81_TILED_PROJ_F_USE_HVX_COPY | FH_V81_TILED_PROJ_F_USE_L2FETCH)

/* FP16 post-op cvt_ctrl values */
#define FH_V81_TILED_CVT_RELU   0x00000000u
#define FH_V81_TILED_CVT_NOP    0x00000002u
#define FH_V81_TILED_CVT_NOP_B7 0x00000082u

/* Resolved weak-symbol capability bits (ZERO qurt_hmx_*!) */
#define FH_V81_TILED_SYM_HAP_POWER       (1u << 0)
#define FH_V81_TILED_SYM_CRM_INIT        (1u << 1)
#define FH_V81_TILED_SYM_CRM_VTCM        (1u << 2)
#define FH_V81_TILED_SYM_CRM_HMX_PARAM   (1u << 3)
#define FH_V81_TILED_SYM_CRM_ACQUIRE     (1u << 4)
#define FH_V81_TILED_SYM_CRM_GET_VTCM    (1u << 5)
#define FH_V81_TILED_SYM_CRM_HMX_LOCK    (1u << 6)
#define FH_V81_TILED_SYM_CRM_HMX_UNLOCK  (1u << 7)
#define FH_V81_TILED_SYM_CRM_RELEASE     (1u << 8)
#define FH_V81_TILED_SYM_HVX_LOCK        (1u << 9)
#define FH_V81_TILED_SYM_HVX_GET_UNITS   (1u << 10)
#define FH_V81_TILED_SYM_HAP_QUERY_VTCM  (1u << 11)
#define FH_V81_TILED_SYM_CACHE_CLEAN     (1u << 12)
#define FH_V81_TILED_SYM_CRM_SERIALIZE   (1u << 13)
#define FH_V81_TILED_SYM_HAP_MMAP2       (1u << 14)
#define FH_V81_TILED_SYM_HAP_MMAP        (1u << 15)
#define FH_V81_TILED_SYM_HAP_MMAP_GET    (1u << 16)

/* Expected 128B HVX sanity vector sum: sum_{i=0..31}(0x300 + 4*i) */
#define FH_V81_TILED_HVX_EXPECTED_SUM 26560u

/* Convert 19.2 MHz Hexagon UTIMER ticks to microseconds */
#define fh_v81_tiled_utimer_to_us(ticks) ((double)(ticks) / 19.2)

/* Method 0: PING / HVX 128B sanity */
typedef struct {
  uint32_t magic;
  uint32_t flags;
  uint32_t reserved[2];
} fh_v81_tiled_ping_in_t;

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
} fh_v81_tiled_ping_out_t;

/* Method 1: Isolated HMX Power & Clock */
typedef struct {
  uint32_t magic;
  uint32_t flags;
  uint32_t reserved[2];
} fh_v81_tiled_power_in_t;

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
  uint32_t hmx_mode_used;
  uint32_t eff_mhz_x1000;
  uint32_t sym_mask;
} fh_v81_tiled_power_out_t;

/* Method 2: Isolated CRM VTCM + HMX Acquire */
typedef struct {
  uint32_t magic;
  uint32_t vtcm_req_mb;
  uint32_t timeout_us;
  uint32_t test_lock;
} fh_v81_tiled_crm_in_t;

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
} fh_v81_tiled_crm_out_t;

/* Method 3 (HMX_NOP) & Method 4 (HMX_GEMM) */
typedef struct {
  uint32_t magic;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t flags;
  uint32_t iters;
  uint32_t cvt_ctrl;
  uint32_t reserved;
} fh_v81_tiled_gemm_in_t;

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
} fh_v81_tiled_gemm_out_t;

/* Method 5: LOAD_W (persistent VTCM cache at vtcm_ptr + 0, bs256 at +w_bytes) */
typedef struct {
  uint32_t magic;
  uint32_t n;
  uint32_t k;
  uint32_t flags;
} fh_v81_tiled_load_w_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t w_vtcm_bytes;
  uint32_t n_tiles;
  uint32_t k_tiles;
  uint32_t used_hvx_copy;
} fh_v81_tiled_load_w_out_t;

/* Method 8: MAP_ARENA (nIn=1, nOut=1)
 * Maps host fastrpc_mmap'd DMA-BUF fd ONCE into DSP PD via HAP_mmap2
 * (fallback HAP_mmap, fallback HAP_mmap_get).
 */
typedef struct {
  uint32_t magic;
  uint32_t fd;
  uint64_t size;
  uint32_t prot;  /* 0 => FH_V81_HAP_PROT_READ | FH_V81_HAP_PROT_WRITE */
  uint32_t flags; /* 0 => default */
  uint64_t offset;
} fh_v81_tiled_map_arena_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  uint64_t arena_dsp_va;
  uint64_t arena_size;
  uint32_t map_method_used; /* 1=HAP_mmap2, 2=HAP_mmap, 3=HAP_mmap_get, 4=host */
  int32_t map_rc;
} fh_v81_tiled_map_arena_out_t;

/* Method 9: UNMAP_ARENA (nIn=1, nOut=1) */
typedef struct {
  uint32_t magic;
  uint32_t reserved[3];
} fh_v81_tiled_unmap_arena_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t unmap_rc;
  uint32_t reserved;
} fh_v81_tiled_unmap_arena_out_t;

/* Method 10: RUN_PROJ_VA (nIn=1, nOut=1 — ZERO 4 MiB pra marshaling!)
 * pra[0] = fh_v81_tiled_proj_va_in_t (64 B)
 * pra[1] = fh_v81_tiled_proj_out_t   (120 B)
 *
 * Addressing:
 *   - If a_dsp_va != 0 && c_dsp_va != 0: uses explicit DSP VAs directly
 *     (compatible with host remote_mem_map OR MAP_ARENA's arena_dsp_va + off).
 *   - Else: uses persistent MAP_ARENA base + a_offset / c_offset (bounds-checked).
 */
typedef struct {
  uint32_t magic;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t flags;    /* FH_V81_TILED_PROJ_F_* */
  uint32_t cvt_ctrl; /* FH_V81_TILED_CVT_NOP or RELU */
  uint32_t reserved0;
  uint32_t reserved1;
  uint64_t a_offset;
  uint64_t c_offset;
  uint64_t a_dsp_va;
  uint64_t c_dsp_va;
} fh_v81_tiled_proj_va_in_t;

/* Method 6: RUN_PROJ_PRA (nIn=2, nOut=2 — fallback pra[1]=A, pra[2]=C)
 * pra[0] = fh_v81_tiled_proj_pra_in_t (32 B)
 * pra[1] = A_buf
 * pra[2] = C_buf
 * pra[3] = fh_v81_tiled_proj_out_t    (120 B)
 */
typedef struct {
  uint32_t magic;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t flags;    /* FH_V81_TILED_PROJ_F_* */
  uint32_t cvt_ctrl; /* FH_V81_TILED_CVT_NOP or RELU */
  uint32_t reserved[2];
} fh_v81_tiled_proj_pra_in_t;

/* Shared output for BOTH RUN_PROJ_VA (Method 10) and RUN_PROJ_PRA (Method 6) */
typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t hmx_lock_rc;
  int32_t hmx_unlock_rc;
  int32_t hvx_lock_rc;
  int32_t inv_rc;
  int32_t flush_rc;
  uint32_t used_hmx;
  uint32_t used_vtcm;
  uint32_t used_hvx_copy;
  uint32_t used_l2fetch;
  uint32_t used_va_mode; /* 0=PRA, 1=explicit_va, 2=arena_offset */
  uint32_t m_strips;
  uint32_t reserved;
  /* 6 mandatory per-phase 19.2 MHz UTIMER sub-timers */
  uint64_t utimer_inv;       /* Phase 1: A DCache invalidate */
  uint64_t utimer_a_load;    /* Phase 2: A DDR -> VTCM */
  uint64_t utimer_hmx_gemm;  /* Phase 3: HMX lock + GEMM + unlock */
  uint64_t utimer_c_store;   /* Phase 4: C VTCM -> DDR */
  uint64_t utimer_flush;     /* Phase 5: C DCache flush+inv */
  uint64_t utimer_dsp_total; /* Total DSP handler time */
  uint64_t utimer_hmx_pure;  /* Pure HMX kernel ticks inside lock */
  uint64_t upcycle_hmx;      /* Pure HMX Q6 cycles */
} fh_v81_tiled_proj_out_t;

/* Method 7: SHUTDOWN */
typedef struct {
  uint32_t magic;
  uint32_t reserved[3];
} fh_v81_tiled_shutdown_in_t;

typedef struct {
  uint32_t magic;
  int32_t status;
  int32_t release_rc;
  int32_t pwr_off_rc;
  int32_t unmap_rc;
  uint32_t reserved;
} fh_v81_tiled_shutdown_out_t;

/* ABI layout assertions */
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_ping_in_t) == 16u, "ping_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_ping_out_t) == 104u, "ping_out");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_power_in_t) == 16u, "power_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_power_out_t) == 48u, "power_out");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_crm_in_t) == 16u, "crm_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_crm_out_t) == 40u, "crm_out");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_gemm_in_t) == 32u, "gemm_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_gemm_out_t) == 72u, "gemm_out");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_load_w_in_t) == 16u, "load_w_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_load_w_out_t) == 24u, "load_w_out");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_map_arena_in_t) == 32u, "map_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_map_arena_out_t) == 32u, "map_out");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_unmap_arena_in_t) == 16u, "unmap_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_unmap_arena_out_t) == 16u, "unmap_out");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_proj_va_in_t) == 64u, "proj_va_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_proj_pra_in_t) == 32u, "proj_pra_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_proj_out_t) == 120u, "proj_out");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_shutdown_in_t) == 16u, "shutdown_in");
FH_V81_TILED_STATIC_ASSERT(sizeof(fh_v81_tiled_shutdown_out_t) == 24u, "shutdown_out");

/* Host-side direct invocation prototypes for offline unit testing */
typedef struct {
  void *buf;
  size_t len;
} fh_v81_tiled_remote_arg_t;

int fh_v81_tiled_skel_invoke(uint32_t sc, fh_v81_tiled_remote_arg_t *pra);
int fh_v81_tiled_skel_handle_invoke(uint64_t h, uint32_t sc,
                                    fh_v81_tiled_remote_arg_t *pra);
int skel_invoke(uint32_t sc, fh_v81_tiled_remote_arg_t *pra);

#if !defined(__hexagon__)
/* Host-only mock hook for testing MAP_ARENA / RUN_PROJ_VA under ASan+UBSan */
void fh_v81_tiled_host_set_mock_arena(void *base, size_t size);
#endif

#ifdef __cplusplus
}
#endif

#endif /* FH_V81_TILED_ABI_H */
