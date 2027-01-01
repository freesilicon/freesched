// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0

package com.freesilicon.freesched

import java.nio.ByteBuffer

/**
 * Raw JNI declarations for libfreesched.so. Prefer [FreeSchedSession].
 */
object FreeSchedNative {
    init {
        System.loadLibrary("freesched")
    }

    external fun nativeAbiVersion(): Int

    external fun nativeOpenSlice(
        fd: Int,
        offset: Long,
        length: Long,
        takeOwnership: Boolean,
        slotCount: Int,
        ioThreads: Int,
        byteBudget: Long,
        ioOp: Int,
        fadviseDontneed: Boolean,
    ): Long

    external fun nativeClose(handle: Long)

    /** Returns bytes read (>= 0) or a negative fs_status_t. */
    external fun nativeRead(handle: Long, relOffset: Long, dst: ByteBuffer, len: Int): Int

    external fun nativeAcquireExpert(handle: Long, expertId: Int, outMeta: LongArray): Long

    external fun nativeReleaseExpert(handle: Long, leaseHandle: Long): Int

    external fun nativeCancelPending(handle: Long): Int

    external fun nativeCheckpoint(handle: Long, tokensReplayed: Long): LongArray?

    external fun nativeResume(handle: Long, checkpoint: LongArray): Int

    /* Play-Store-ready multi-vendor AHardwareBuffer + NNAPI + sync_file pipeline. */
    external fun nativeAhbNnapiDiscoverDevices(): Array<String>?

    external fun nativeAhbNnapiCreateEx(
        seqLen: Int,
        dIn: Int,
        dMid: Int,
        dOut: Int,
        slotCount: Int,
        w1: FloatArray,
        b1: FloatArray?,
        w2: FloatArray,
        b2: FloatArray?,
        allowSerialFallback: Boolean,
        preferredVendor: Int,
        preferredBackend: Int,
        opLowering: Int,
        qnnHtpLibPath: String?,
    ): Long

    external fun nativeAhbNnapiCreate(
        seqLen: Int,
        dIn: Int,
        dMid: Int,
        dOut: Int,
        slotCount: Int,
        w1: FloatArray,
        b1: FloatArray?,
        w2: FloatArray,
        b2: FloatArray?,
        allowSerialFallback: Boolean,
    ): Long

    external fun nativeAhbNnapiDestroy(handle: Long): Int
    external fun nativeAhbNnapiEnterHotLoop(handle: Long): Int
    external fun nativeAhbNnapiExitHotLoop(handle: Long): Int
    external fun nativeAhbNnapiAcquireSlot(handle: Long): Int

    external fun nativeAhbNnapiSubmitGpuStage(
        handle: Long,
        slotIndex: Int,
        g2nSyncFd: Int,
        outTokenMeta: LongArray,
    ): Int

    external fun nativeAhbNnapiHandoffGpuToNpu(
        handle: Long,
        slotIndex: Int,
        generation: Long,
        tokenId: Long,
        outN2gSyncFd: IntArray?,
    ): Int

    external fun nativeAhbNnapiCancelSlot(
        handle: Long,
        slotIndex: Int,
        generation: Long,
        tokenId: Long,
    ): Int

    external fun nativeAhbNnapiCompleteSlot(
        handle: Long,
        slotIndex: Int,
        generation: Long,
        tokenId: Long,
        timeoutMs: Int,
        completionStatus: Int,
    ): Int

    external fun nativeAhbNnapiGetStats(handle: Long): LongArray?

    /* Live FreePVR Vulkan + FreeTPU runtime adapter (16 KiB AAR). */
    external fun nativeAdapterCreate(
        profileId: Int,
        mockMode: Boolean,
        allowVulkanOnlyDegrade: Boolean,
        requireDmabufExt: Boolean,
        vkLoaderPath: String?,
        vkPreferredDriver: String?,
        freetpuLibPath: String?,
        outStatus: IntArray?,
    ): Long

    external fun nativeAdapterDestroy(handle: Long): Int
    external fun nativeAdapterGetDriverName(handle: Long): String?
    external fun nativeAdapterGetMetrics(handle: Long): LongArray?

    external fun nativeAdapterExecuteGemmF32(
        handle: Long,
        m: Int,
        k: Int,
        n: Int,
        a: FloatArray,
        b: FloatArray,
        outC: FloatArray,
        forceGpu: Boolean,
        outAssignedDev: IntArray?,
        outDegraded: IntArray?,
    ): Int
}
