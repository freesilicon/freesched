/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * hmx_v81_fp16.S - Hexagon v73/v81 HMX FP16 Systolic Matrix Microkernels
 *
 * Verified bit-identical across v68/v73/v75/v79/v81/v85 against upstream
 * LLVM HexagonDepInstrInfo.td:20720-20825 and ggml-hexagon hmx-utils.h.
 *
 * Exports:
 *   1. hmx_v81_clracc_only(void)
 *   2. hmx_v73_fp16_gemm_32x32(vtcm_a, vtcm_w, vtcm_c, vtcm_bs, k_tiles, cvt_ctrl)
 *   3. hmx_v73_fp16_gemm_tiled(vtcm_a, vtcm_w, vtcm_c, vtcm_bs, mnk_pack, cvt_ctrl)
 */

    .text

    .p2align 4
    .globl hmx_v81_clracc_only
    .type hmx_v81_clracc_only,@function
/* Pure zero-memory HMX instruction smoke test (isolates HMX power/lock from VTCM/MAC) */
hmx_v81_clracc_only:
    { allocframe(#0) }
    { syncht }
    /* mxclracc.hf (M8_mxclracc_hf) */
    .word 0xa6e0c013
    { syncht }
    { dealloc_return }
    .size hmx_v81_clracc_only, .-hmx_v81_clracc_only


    .p2align 4
    .globl hmx_v73_fp16_gemm_32x32
    .type hmx_v73_fp16_gemm_32x32,@function
hmx_v73_fp16_gemm_32x32:
    { allocframe(#0) }
    { syncht }

    /* mxclracc.hf */
    .word 0xa6e0c013

    { r6 = r0 ; r8 = r1 }
    { r10 = r2 ; r7 = #0x77c }
    { r9 = #0x7ff ; r11 = #0x700 }
    { r12 = #2048 ; r31 = r5 }
    { loop0(.Lsingle_k, r4) }

    .p2align 4
.Lsingle_k:
    /* { activation.hf = mxmem(r6,r7) ; weight.hf = mxmem(r8,r9) } */
    .word 0x920647e4
    .word 0x9208e9ef
    { r6 = add(r6, r12) ; r8 = add(r8, r12) } :endloop0

    /* bias = mxmem2(r3) */
    .word 0x9203c3fe
    /* cvt.hf = acc(r31) */
    .word 0xa6ffda10
    /* mxmem(r10, r11) = cvt */
    .word 0xa6eacb18

    { syncht }
    { dealloc_return }
    .size hmx_v73_fp16_gemm_32x32, .-hmx_v73_fp16_gemm_32x32


    .p2align 4
    .globl hmx_v73_fp16_gemm_tiled
    .type hmx_v73_fp16_gemm_tiled,@function
hmx_v73_fp16_gemm_tiled:
    { allocframe(#32) }
    { memd(r29+#0) = r17:16 ; memd(r29+#8) = r19:18 }
    { memd(r29+#16) = r21:20 ; memd(r29+#24) = r23:22 }
    { syncht }

    /* mxclracc.hf */
    .word 0xa6e0c013

    /* Unpack m_tiles (r16), n_tiles (r17), k_tiles (r18), k_stride (r19) */
    { r16 = lsr(r4, #20) ; r17 = extractu(r4, #10, #10) }
    { r18 = extractu(r4, #10, #0) ; r12 = #2048 }
    { r19 = asl(r18, #11) ; r20 = r0 }
    { r21 = r1 ; r10 = r2 }
    { r7 = #0x77c ; r9 = #0x7ff }
    { r11 = #0x700 ; r31 = r5 }

.Lm_loop:
    { r22 = r21 ; r23 = r17 }

.Ln_loop:
    { r6 = r20 ; r8 = r22 }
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
