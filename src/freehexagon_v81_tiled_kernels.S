/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright 2026 FreeSilicon Contributors */
/*
 * hmx_v81_tiled_kernels.S - Hexagon v81 HMX FP16 + 128B HVX Streaming Kernels
 *
 * Exports:
 *   1. hmx_v81_clracc_only(void)
 *   2. hmx_v73_fp16_gemm_32x32(vtcm_a, vtcm_w, vtcm_c, vtcm_bs, k_tiles, cvt_ctrl)
 *   3. hmx_v73_fp16_gemm_tiled(vtcm_a, vtcm_w, vtcm_c, vtcm_bs, mnk_pack, cvt_ctrl)
 *   4. fh_hvx_stream_copy_128b(dst, src, n_bytes, do_l2fetch) -> uint32_t bytes_copied
 *   5. fh_dccleaninva_range(addr, n_bytes)
 */

    .text

    .p2align 4
    .globl hmx_v81_clracc_only
    .type hmx_v81_clracc_only,@function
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


    .p2align 4
    .globl fh_hvx_stream_copy_128b
    .type fh_hvx_stream_copy_128b,@function
/*
 * uint32_t fh_hvx_stream_copy_128b(void *dst, const void *src,
 *                                  uint32_t n_bytes, uint32_t do_l2fetch)
 *
 * Requires HVX 128B context locked by caller (qurt_hvx_lock(1)).
 * Copies (n_bytes & ~127) bytes using 4x-unrolled dual-issue HVX vmem
 * (128 B/cycle peak when 128B aligned) with optional 2D l2fetch prefetch.
 * Returns number of bytes copied (multiple of 128).
 */
fh_hvx_stream_copy_128b:
    { allocframe(#0) }
    { r8 = and(r2, #-128) }
    { p0 = cmp.eq(r8, #0) ; if (p0.new) jump:nt .Lhvx_done }

    /* Optional 2D l2fetch on src (16 KiB rows, height up to 255 = 4 MiB) */
    { p0 = cmp.eq(r3, #0) ; if (p0.new) jump:nt .Lhvx_skip_l2f }
    { r7 = #16384 }
    { p0 = cmp.gtu(r8, r7) ; if (p0.new) jump:t .Lhvx_l2f_multi }
    { r5 = r8 ; r4 = asl(r8, #16) }
    { r4 = or(r4, #1) }
    { l2fetch(r1, r5:4) }
    { jump .Lhvx_skip_l2f }

.Lhvx_l2f_multi:
    { r6 = add(r8, #16383) }
    { r6 = lsr(r6, #14) ; r9 = #255 }
    { r6 = min(r6, r9) ; r5 = r7 }
    { r4 = asl(r7, #16) }
    { r4 = or(r4, r6) }
    { l2fetch(r1, r5:4) }

.Lhvx_skip_l2f:
    /* Check 128B alignment of both dst (r0) and src (r1) */
    { r4 = or(r0, r1) }
    { r4 = and(r4, #127) }
    { p0 = cmp.eq(r4, #0) ; if (!p0.new) jump:nt .Lhvx_unaligned }

    /* Aligned fast path: 512 B/iter pipelined dual-issue vmem */
    { r6 = lsr(r8, #9) }
    { p0 = cmp.eq(r6, #0) ; if (p0.new) jump:nt .Lhvx_a128_tail }

    /* Prologue: prime 4 HVX vectors (512 B) */
    { v0 = vmem(r1++#1) }
    { v1 = vmem(r1++#1) }
    { v2 = vmem(r1++#1) }
    { v3 = vmem(r1++#1) }
    { r7 = add(r6, #-1) }
    { p0 = cmp.eq(r7, #0) ; if (p0.new) jump:nt .Lhvx_a512_epilogue }
    { loop0(.Lhvx_a512_pipe, r7) }

    .p2align 4
.Lhvx_a512_pipe:
    { vmem(r0++#1) = v0 ; v0 = vmem(r1++#1) }
    { vmem(r0++#1) = v1 ; v1 = vmem(r1++#1) }
    { vmem(r0++#1) = v2 ; v2 = vmem(r1++#1) }
    { vmem(r0++#1) = v3 ; v3 = vmem(r1++#1) } :endloop0

.Lhvx_a512_epilogue:
    { vmem(r0++#1) = v0 }
    { vmem(r0++#1) = v1 }
    { vmem(r0++#1) = v2 }
    { vmem(r0++#1) = v3 }

.Lhvx_a128_tail:
    { r6 = extractu(r8, #2, #7) }
    { p0 = cmp.eq(r6, #0) ; if (p0.new) jump:t .Lhvx_done }
    { loop0(.Lhvx_a128_loop, r6) }

    .p2align 4
.Lhvx_a128_loop:
    { v0 = vmem(r1++#1) }
    { vmem(r0++#1) = v0 } :endloop0
    { jump .Lhvx_done }

.Lhvx_unaligned:
    { r6 = lsr(r8, #7) }
    { loop0(.Lhvx_u128_loop, r6) }

    .p2align 4
.Lhvx_u128_loop:
    { v0 = vmemu(r1+#0) ; r1 = add(r1, #128) }
    { vmemu(r0+#0) = v0 ; r0 = add(r0, #128) } :endloop0

.Lhvx_done:
    { r0 = r8 }
    { dealloc_return }
    .size fh_hvx_stream_copy_128b, .-fh_hvx_stream_copy_128b


    .p2align 4
    .globl fh_dccleaninva_range
    .type fh_dccleaninva_range,@function
/*
 * void fh_dccleaninva_range(void *addr, uint32_t n_bytes)
 * User-mode 64B-line cache clean+invalidate + syncht (optional fast path).
 */
fh_dccleaninva_range:
    { allocframe(#0) }
    { p0 = cmp.eq(r1, #0) ; if (p0.new) jump:nt .Ldcc_done }
    { r2 = and(r0, #-64) ; r3 = add(r0, r1) }
    { r3 = add(r3, #63) }
    { r3 = and(r3, #-64) }
    { r4 = sub(r3, r2) }
    { r4 = lsr(r4, #6) }
    { p0 = cmp.eq(r4, #0) ; if (p0.new) jump:nt .Ldcc_done }
    { loop0(.Ldcc_loop, r4) }

    .p2align 4
.Ldcc_loop:
    { dccleaninva(r2) ; r2 = add(r2, #64) } :endloop0
    { syncht }

.Ldcc_done:
    { dealloc_return }
    .size fh_dccleaninva_range, .-fh_dccleaninva_range
