/* SPDX-License-Identifier: Apache-2.0 */
/*
 * freehexagon_vla_abi.h - IQ-9075 (QCS9075) Vision-to-Projection VLA
 * Kill-Test ABI, shared verbatim by libfreehexagon_vla_skel.so (32-bit
 * Hexagon v73 freestanding skeleton) and iq9075_vla_abc_killtest (64-bit
 * host C11 runner). Reuses the live-silicon-verified Phase 4C HMX ABI
 * conventions: FH scalars packing, F16Crouton_TCM swizzles, CRM lifecycle
 * status reporting, and 128B-aligned heap pra buffers (never rpcmem ptrs
 * in inline pra scalar slots; large buffers travel via remote_mem_map
 * DSP VAs carried inside fh_vla_run_in_t).
 */
#ifndef FREEHEXAGON_VLA_ABI_H
#define FREEHEXAGON_VLA_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define FH_VLA_ASSERT(c, m) static_assert((c), m)
#else
#define FH_VLA_ASSERT(c, m) _Static_assert((c), m)
#endif

#define FH_VLA_MAGIC 0x46564C41u /* "FVLA" */
#define FH_VLA_ABI_VERSION 1u

#define FH_VLA_OK 0
#define FH_VLA_EFAILED (-1)
#define FH_VLA_EBADPARM (-2)
#define FH_VLA_EUNSUPPORTED (-3)
#define FH_VLA_EBADSTATE (-4)

#define FH_VLA_SCALARS_MAKE(method, nIn, nOut) \
  ((uint32_t)(((uint32_t)(method) << 24) | ((uint32_t)(nIn) << 16) | \
              ((uint32_t)(nOut) << 8)))
#define FH_VLA_SCALARS_METHOD(sc) (((sc) >> 24) & 0x1Fu)

#define FH_VLA_METHOD_PING 0u
#define FH_VLA_METHOD_INIT 1u
#define FH_VLA_METHOD_LOAD_WEIGHTS 2u /* pra: in, W_proj[N*K] f16, out */
#define FH_VLA_METHOD_RUN_PROJ 3u     /* pra: run_in, run_out (A/C via VA) */
#define FH_VLA_METHOD_RUN_FULL 4u     /* pra: run_in, run_out (frame via VA) */
#define FH_VLA_METHOD_SHUTDOWN 5u

#define FH_VLA_F_USE_HW (1u << 0)
#define FH_VLA_F_TURBO (1u << 1)

#define FH_VLA_CVT_RELU 0x00000000u
#define FH_VLA_CVT_NOP 0x00000002u
#define FH_VLA_CVT_NOP_B7 0x00000082u

/* Fixed pipeline geometry (K = N = 1024, frame 512x512 RGBA16F). */
#define FH_VLA_FRAME_W 512u
#define FH_VLA_FRAME_H 512u
#define FH_VLA_FRAME_C 4u
#define FH_VLA_FRAME_BYTES (512u * 512u * 4u * 2u) /* 2 MiB */
#define FH_VLA_K 1024u
#define FH_VLA_N 1024u
#define FH_VLA_K_TILES 32u
#define FH_VLA_N_TILES 32u
#define FH_VLA_WPROJ_BYTES (1024u * 1024u * 2u)    /* 2 MiB */
#define FH_VLA_WSTEM_ELEMS (1024u * 16u)           /* W_stem[1024][16] */
#define FH_VLA_STEM_BYTES ((1024u * 16u + 1024u) * 2u) /* + b_stem[1024] */
#define FH_VLA_MAX_M 1024u
#define FH_VLA_TILE_BYTES 2048u

/* VTCM layout per HTP (checked against the 8 MiB budget at INIT/RUN):
 *   W_proj packed  2 MiB | bs256 2048 B | A_half <= 1 MiB | C_half <= 1 MiB
 *   = 4.002 MiB <= 8.0 MiB. All offsets 2048B aligned. */
#define FH_VLA_VTCM_OFF_W 0u
#define FH_VLA_VTCM_OFF_BS (32u * 32u * 2048u)                 /* 2 MiB */
#define FH_VLA_VTCM_OFF_A (FH_VLA_VTCM_OFF_BS + 2048u)
#define FH_VLA_VTCM_OFF_C (FH_VLA_VTCM_OFF_A + 16u * 32u * 2048u)
#define FH_VLA_VTCM_NEED (FH_VLA_VTCM_OFF_C + 16u * 32u * 2048u)

#define FH_VLA_SYM_HAP_POWER (1u << 0)
#define FH_VLA_SYM_CRM_INIT (1u << 1)
#define FH_VLA_SYM_CRM_VTCM (1u << 2)
#define FH_VLA_SYM_CRM_HMX_PARAM (1u << 3)
#define FH_VLA_SYM_CRM_ACQUIRE (1u << 4)
#define FH_VLA_SYM_CRM_GET_VTCM (1u << 5)
#define FH_VLA_SYM_CRM_HMX_LOCK (1u << 6)
#define FH_VLA_SYM_CRM_HMX_UNLOCK (1u << 7)
#define FH_VLA_SYM_CRM_RELEASE (1u << 8)
#define FH_VLA_SYM_HVX_LOCK (1u << 9)

typedef struct { uint32_t magic; uint32_t reserved[3]; } fh_vla_ping_in_t;
typedef struct {
  uint32_t magic, abi_version, is_hexagon, live_isa_compiled, sym_mask, reserved;
  uint64_t utimer_before, utimer_after;
} fh_vla_ping_out_t;

typedef struct {
  uint32_t magic, flags, vtcm_req_mb, timeout_us;
} fh_vla_init_in_t;
typedef struct {
  uint32_t magic;
  int32_t status, turbo_rc, hmx_pwr_rc;
  uint32_t ctx_id, vtcm_bytes, vtcm_addr_low, eff_mhz_x1000, sym_mask;
  uint32_t live_isa_compiled;
  uint64_t utimer_delta, pcycle_delta;
} fh_vla_init_out_t;

typedef struct { uint32_t magic, flags, n, k; } fh_vla_load_in_t;
typedef struct {
  uint32_t magic;
  int32_t status;
  uint32_t used_vtcm, reserved;
  uint64_t utimer_delta, pcycle_delta;
} fh_vla_load_out_t;

/* RUN_PROJ: A_crouton half at dsp_va_a -> C_crouton half at dsp_va_c.
 * RUN_FULL: frame at dsp_va_frame, stem blob (W_stem|b_stem) at
 * dsp_va_stem -> C_crouton half at dsp_va_c. VAs are DSP VAs from
 * remote_mem_map(domain, fd, 0, 0, size, &va) on live silicon, and host
 * pointers in mock mode (identical struct layout on host and Hexagon). */
typedef struct {
  uint32_t magic, m, n, k, mt_start, mt_count, flags, reserved;
  uint64_t dsp_va_a, dsp_va_c, dsp_va_frame, dsp_va_stem;
} fh_vla_run_in_t;
typedef struct {
  uint32_t magic;
  int32_t status, hmx_lock_rc, hmx_unlock_rc;
  uint32_t used_hmx, used_vtcm;
  uint64_t utimer_start, utimer_end, pcycle_start, pcycle_end;
} fh_vla_run_out_t;

typedef struct { uint32_t magic; uint32_t reserved[3]; } fh_vla_shutdown_in_t;
typedef struct {
  uint32_t magic;
  int32_t status, release_rc, pwr_off_rc;
} fh_vla_shutdown_out_t;

typedef struct {
  void *buf;
  uint32_t len;
#if !defined(__hexagon__)
  uint32_t reserved_pad;
#endif
} fh_vla_remote_arg_t;

int freehexagon_vla_skel_invoke(uint32_t sc, fh_vla_remote_arg_t *pra);
int freehexagon_vla_skel_handle_invoke(uint64_t h, uint32_t sc,
                                       fh_vla_remote_arg_t *pra);
int skel_invoke(uint32_t sc, fh_vla_remote_arg_t *pra);

FH_VLA_ASSERT(sizeof(fh_vla_ping_in_t) == 16u, "ping_in 16B");
FH_VLA_ASSERT(sizeof(fh_vla_ping_out_t) == 40u, "ping_out 40B");
FH_VLA_ASSERT(sizeof(fh_vla_init_in_t) == 16u, "init_in 16B");
FH_VLA_ASSERT(sizeof(fh_vla_init_out_t) == 56u, "init_out 56B");
FH_VLA_ASSERT(sizeof(fh_vla_load_in_t) == 16u, "load_in 16B");
FH_VLA_ASSERT(sizeof(fh_vla_load_out_t) == 32u, "load_out 32B");
FH_VLA_ASSERT(sizeof(fh_vla_run_in_t) == 64u, "run_in 64B");
FH_VLA_ASSERT(sizeof(fh_vla_run_out_t) == 56u, "run_out 56B");
FH_VLA_ASSERT(sizeof(fh_vla_shutdown_in_t) == 16u, "shut_in 16B");
FH_VLA_ASSERT(sizeof(fh_vla_shutdown_out_t) == 16u, "shut_out 16B");
FH_VLA_ASSERT(FH_VLA_VTCM_NEED == 4196352u, "VTCM need 4.002 MiB");
FH_VLA_ASSERT(FH_VLA_VTCM_NEED <= 8u * 1024u * 1024u, "VTCM budget");

#undef FH_VLA_ASSERT

#ifdef __cplusplus
}
#endif
#endif /* FREEHEXAGON_VLA_ABI_H */
