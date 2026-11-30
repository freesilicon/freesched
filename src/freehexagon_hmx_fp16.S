/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright 2026 FreeSilicon Contributors
 *
 * freehexagon_hmx_fp16.S - Hexagon v73 HMX FP16 Systolic Matrix Microkernels
 *
 * Exports:
 *   1. hmx_v73_fp16_gemm_32x32(vtcm_a, vtcm_w, vtcm_c, vtcm_bs, k_tiles, cvt_ctrl)
 *   2. hmx_v73_fp16_gemm_tiled(vtcm_a, vtcm_w, vtcm_c, vtcm_bs, mnk_pack, cvt_ctrl)
 *
 * Preconditions (enforced by caller):
 *   - Caller holds compute_resource_hmx_lock(ctx_id) on a powered HMX context.
 *   - vtcm_a, vtcm_w, vtcm_c are 2048-byte aligned inside VTCM.
 *   - vtcm_bs is 256-byte aligned inside VTCM (64 x uint32_t scale/bias block).
 *   - k_tiles >= 1, m_tiles >= 1, n_tiles >= 1.
 */

    .text

    .p2align 4
    .globl hmx_v73_fp16_gemm_32x32
    .type hmx_v73_fp16_gemm_32x32,@function
/*
 * r0 = vtcm_a   (k_tiles * 2048 B, 2048B-aligned)
 * r1 = vtcm_w   (k_tiles * 2048 B, 2048B-aligned)
 * r2 = vtcm_c   (2048 B, 2048B-aligned)
 * r3 = vtcm_bs  (256 B, 256B-aligned)
 * r4 = k_tiles  (>= 1)
 * r5 = cvt_ctrl (0x02 linear NOP, 0x82 NOP+bit7, 0x00 ReLU)
 */
hmx_v73_fp16_gemm_32x32:
    { allocframe(#0) }
    { syncht }

    /* MX_INIT_FP16 (standalone packet, pb=3) */
    .word 0xa6e0c013

    { r6 = r0 ; r8 = r1 }
    { r10 = r2 ; r7 = #0x77c }
    { r9 = #0x7ff ; r11 = #0x700 }
    { r12 = #2048 ; r31 = r5 }
    { loop0(.Lsingle_k, r4) }

    .p2align 4
.Lsingle_k:
    /* Paired VLIW MAC packet: { MX_ACT_FP16(r6,r7) ; MX_MAC_FP16(r8,r9) } */
    .word 0x920647e4
    .word 0x9208e9ef
    { r6 = add(r6, r12) ; r8 = add(r8, r12) } :endloop0

    /* MX_LOAD_256B(r3) */
    .word 0x9203c3fe
    /* MX_CVT_FP16(r31) */
    .word 0xa6ffda10
    /* MX_STORE_FP16(r10, r11) */
    .word 0xa6eacb18

    { syncht }
    { dealloc_return }
    .size hmx_v73_fp16_gemm_32x32, .-hmx_v73_fp16_gemm_32x32


    .p2align 4
    .globl hmx_v73_fp16_gemm_tiled
    .type hmx_v73_fp16_gemm_tiled,@function
/*
 * Multi-output-tile HMX FP16 GEMM (single MX_INIT_FP16 at entry, zero C call
 * overhead inside the M x N x K tile loops):
 *   r0 = vtcm_a    (m_tiles * k_tiles * 2048 B, 2048B-aligned)
 *   r1 = vtcm_w    (n_tiles * k_tiles * 2048 B, 2048B-aligned)
 *   r2 = vtcm_c    (m_tiles * n_tiles * 2048 B, 2048B-aligned)
 *   r3 = vtcm_bs   (256 B, 256B-aligned)
 *   r4 = mnk_pack  ((m_tiles << 20) | (n_tiles << 10) | k_tiles)
 *   r5 = cvt_ctrl
 *
 * Callee-saved registers preserved via allocframe(#32): r16..r23.
 */
hmx_v73_fp16_gemm_tiled:
    { allocframe(#32) }
    { memd(r29+#0) = r17:16 ; memd(r29+#8) = r19:18 }
    { memd(r29+#16) = r21:20 ; memd(r29+#24) = r23:22 }
    { syncht }

    /* MX_INIT_FP16 once per invocation */
    .word 0xa6e0c013

    /* Unpack m_tiles (r16), n_tiles (r17), k_tiles (r18), k_stride (r19) */
    { r16 = lsr(r4, #20) ; r17 = extractu(r4, #10, #10) }
    { r18 = extractu(r4, #10, #0) ; r12 = #2048 }
    { r19 = asl(r18, #11) ; r20 = r0 }          /* r19 = k_tiles * 2048, r20 = a_row_ptr */
    { r21 = r1 ; r10 = r2 }                     /* r21 = vtcm_w base, r10 = c_tile_ptr */
    { r7 = #0x77c ; r9 = #0x7ff }
    { r11 = #0x700 ; r31 = r5 }                 /* r31 = cvt_ctrl (saved by allocframe) */

.Lm_loop:
    { r22 = r21 ; r23 = r17 }                   /* r22 = w_tile_ptr = vtcm_w, r23 = n_rem */

.Ln_loop:
    { r6 = r20 ; r8 = r22 }                     /* r6 = a_row_ptr, r8 = w_tile_ptr */
    { loop0(.Ltiled_k, r18) }

    .p2align 4
.Ltiled_k:
    .word 0x920647e4
    .word 0x9208e9ef
    { r6 = add(r6, r12) ; r8 = add(r8, r12) } :endloop0

    .word 0x9203c3fe
    .word 0xa6ffda10
    .word 0xa6eacb18

    { r22 = add(r22, r19) ; r10 = add(r10, r12) ; r23 = add(r23, #-1) }
    { p0 = cmp.gtu(r23, #0) ; if (p0.new) jump:t .Ln_loop }

    { r20 = add(r20, r19) ; r16 = add(r16, #-1) }
    { p0 = cmp.gtu(r16, #0) ; if (p0.new) jump:t .Lm_loop }

    { syncht }
    { r17:16 = memd(r29+#0) ; r19:18 = memd(r29+#8) }
    { r21:20 = memd(r29+#16) ; r23:22 = memd(r29+#24) }
    { dealloc_return }
    .size hmx_v73_fp16_gemm_tiled, .-hmx_v73_fp16_gemm_tiled
