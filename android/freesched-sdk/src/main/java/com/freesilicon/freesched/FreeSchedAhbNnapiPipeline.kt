// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0

package com.freesilicon.freesched

/** Execution mode selected by [FreeSchedAhbNnapiPipeline]. */
enum class AhbNnapiMode(val nativeValue: Int) {
    ASYNC_SYNC_FD(0),
    SERIAL_FALLBACK(1),
    ;

    companion object {
        fun fromNative(v: Int): AhbNnapiMode =
            if (v == ASYNC_SYNC_FD.nativeValue) ASYNC_SYNC_FD else SERIAL_FALLBACK
    }
}

/** Multi-vendor NPU accelerator family discovered via public Android NNAPI. */
enum class AhbNpuVendor(val nativeValue: Int) {
    NONE(0),
    GOOGLE_EDGETPU(1),
    QUALCOMM_HTP(2),
    MEDIATEK_APU(3),
    GENERIC_NNAPI(4),
    ;

    companion object {
        fun fromNative(v: Int): AhbNpuVendor =
            values().firstOrNull { it.nativeValue == v } ?: NONE
    }
}

/** Backend dispatch path selected for the GPU<->NPU pipeline. */
enum class AhbNpuBackend(val nativeValue: Int) {
    AUTO(0),
    NNAPI_SYNC_FD(1),
    QNN_HTP_DLOPEN(2),
    SERIAL_FALLBACK(3),
    ;

    companion object {
        fun fromNative(v: Int): AhbNpuBackend =
            values().firstOrNull { it.nativeValue == v } ?: SERIAL_FALLBACK
    }
}

/** Op-lowering strategy for 2-op FFN/linear blocks on NNAPI accelerators. */
enum class NnapiOpLowering(val nativeValue: Int) {
    AUTO(0),
    CONV1X1(1),
    FULLY_CONNECTED(2),
    ;

    companion object {
        fun fromNative(v: Int): NnapiOpLowering =
            values().firstOrNull { it.nativeValue == v } ?: CONV1X1
    }
}

/** One NNAPI device reported by [FreeSchedAhbNnapiPipeline.discoverDevices]. */
data class AhbNpuDeviceInfo(
    val name: String,
    val nnapiDeviceType: Int,
    val vendor: AhbNpuVendor,
    val preferredLowering: NnapiOpLowering,
    val priorityRank: Int,
    val supportsSyncFd: Boolean,
)

/** Configuration for a pre-pinned DEVICE_ONLY AHardwareBuffer + multi-vendor NNAPI ring. */
data class AhbNnapiConfig(
    val seqLen: Int,
    val dIn: Int,
    val dMid: Int,
    val dOut: Int,
    val slotCount: Int = 2,
    val allowSerialFallback: Boolean = true,
    val preferredVendor: AhbNpuVendor = AhbNpuVendor.NONE,
    val preferredBackend: AhbNpuBackend = AhbNpuBackend.AUTO,
    val opLowering: NnapiOpLowering = NnapiOpLowering.AUTO,
    val qnnHtpLibPath: String? = null,
)

/** Monotonic generation token tracking one in-flight GPU<->NPU slot. */
data class AhbNnapiToken(
    val slotIndex: Int,
    val generation: Long,
    val tokenId: Long,
)

/** Telemetry snapshot from [FreeSchedAhbNnapiPipeline.stats]. */
data class AhbNnapiStats(
    val activeMode: AhbNnapiMode,
    val npuAcceleratorFound: Boolean,
    val syncFdAsyncSupported: Boolean,
    val slotCount: Int,
    val upfrontAhbAllocs: Long,
    val hotLoopAhbAllocs: Long,
    val hotLoopAhbLocks: Long,
    val hotLoopDmabufSyncIoctls: Long,
    val completedFrames: Long,
    val overlappedDispatches: Long,
    val g2nUnsignaledHandovers: Long,
    val n2gUnsignaledHandovers: Long,
    val serialFallbackDispatches: Long,
    val canceledPendingDrains: Long,
    val syncFdsImported: Long,
    val syncFdsClosed: Long,
    val activeVendor: AhbNpuVendor = AhbNpuVendor.NONE,
    val activeBackend: AhbNpuBackend = AhbNpuBackend.SERIAL_FALLBACK,
    val activeLowering: NnapiOpLowering = NnapiOpLowering.CONV1X1,
    val discoveredDeviceCount: Int = 0,
)

/**
 * Zero-permission unrooted stock-Android multi-vendor GPU<->NPU async pipeline
 * facade over `AHardwareBuffer` (`USAGE_GPU_DATA_BUFFER = 0x1000000`,
 * `DEVICE_ONLY`), `1x1 CONV_2D` / `FULLY_CONNECTED` NNAPI lowering (Google
 * Tensor EdgeTPU, Qualcomm Snapdragon Hexagon HTP/DSP, MediaTek APU), and
 * `sync_file` fences.
 *
 * Call [exitHotLoop] and drain all in-flight slots via [completeSlot] before
 * [close]; closing while hot-loop or in-flight work remains fails closed.
 */
class FreeSchedAhbNnapiPipeline private constructor(
    private var handle: Long,
) : AutoCloseable {

    @Volatile
    private var closed = false

    fun enterHotLoop(): Int {
        checkOpen()
        return FreeSchedNative.nativeAhbNnapiEnterHotLoop(handle)
    }

    fun exitHotLoop(): Int {
        checkOpen()
        return FreeSchedNative.nativeAhbNnapiExitHotLoop(handle)
    }

    /** Returns an IDLE slot index (>= 0) or negative fs_status_t (FS_ERR_BUSY). */
    fun acquireSlot(): Int {
        checkOpen()
        return FreeSchedNative.nativeAhbNnapiAcquireSlot(handle)
    }

    /**
     * Submits the Vulkan GPU producer stage on [slotIndex]. Ownership of
     * [g2nSyncFd] (>= 0) transfers natively on success; pass -1 in serial mode.
     */
    fun submitGpuStage(slotIndex: Int, g2nSyncFd: Int = -1): AhbNnapiToken {
        checkOpen()
        val meta = LongArray(3)
        val rc = FreeSchedNative.nativeAhbNnapiSubmitGpuStage(handle, slotIndex, g2nSyncFd, meta)
        check(rc == 0) { "FreeSchedAhbNnapiPipeline submitGpuStage failed: fs_status=$rc" }
        return AhbNnapiToken(meta[0].toInt(), meta[1], meta[2])
    }

    /**
     * Hands off a GPU_INFLIGHT token to NNAPI `startComputeWithDependencies`.
     * Returns the pipeline-owned `n2g` sync_file fd (>= 0 in async mode, -1 in serial mode).
     */
    fun handoffGpuToNpu(token: AhbNnapiToken): Int {
        checkOpen()
        val outFd = IntArray(1) { -1 }
        val rc = FreeSchedNative.nativeAhbNnapiHandoffGpuToNpu(
            handle, token.slotIndex, token.generation, token.tokenId, outFd,
        )
        check(rc == 0) { "FreeSchedAhbNnapiPipeline handoffGpuToNpu failed: fs_status=$rc" }
        return outFd[0]
    }

    /** Quarantines an in-flight slot in CANCELED_DRAINING until [completeSlot] drains its fence. */
    fun cancelSlot(token: AhbNnapiToken): Int {
        checkOpen()
        return FreeSchedNative.nativeAhbNnapiCancelSlot(
            handle, token.slotIndex, token.generation, token.tokenId,
        )
    }

    /** Waits for hardware fence/event drain and retires the slot back to IDLE. */
    fun completeSlot(token: AhbNnapiToken, timeoutMs: Int = 5000, completionStatus: Int = 0): Int {
        checkOpen()
        return FreeSchedNative.nativeAhbNnapiCompleteSlot(
            handle, token.slotIndex, token.generation, token.tokenId, timeoutMs, completionStatus,
        )
    }

    fun stats(): AhbNnapiStats {
        checkOpen()
        val raw = FreeSchedNative.nativeAhbNnapiGetStats(handle)
            ?: error("FreeSchedAhbNnapiPipeline stats query failed")
        return AhbNnapiStats(
            activeMode = AhbNnapiMode.fromNative(raw[0].toInt()),
            npuAcceleratorFound = raw[1] != 0L,
            syncFdAsyncSupported = raw[2] != 0L,
            slotCount = raw[3].toInt(),
            upfrontAhbAllocs = raw[4],
            hotLoopAhbAllocs = raw[5],
            hotLoopAhbLocks = raw[6],
            hotLoopDmabufSyncIoctls = raw[7],
            completedFrames = raw[8],
            overlappedDispatches = raw[9],
            g2nUnsignaledHandovers = raw[10],
            n2gUnsignaledHandovers = raw[11],
            serialFallbackDispatches = raw[12],
            canceledPendingDrains = raw[13],
            syncFdsImported = raw[14],
            syncFdsClosed = raw[15],
            activeVendor = if (raw.size > 16) AhbNpuVendor.fromNative(raw[16].toInt()) else AhbNpuVendor.NONE,
            activeBackend = if (raw.size > 17) AhbNpuBackend.fromNative(raw[17].toInt()) else AhbNpuBackend.SERIAL_FALLBACK,
            activeLowering = if (raw.size > 18) NnapiOpLowering.fromNative(raw[18].toInt()) else NnapiOpLowering.CONV1X1,
            discoveredDeviceCount = if (raw.size > 19) raw[19].toInt() else 0,
        )
    }

    override fun close() {
        if (closed) return
        val h = handle
        if (h == 0L) {
            closed = true
            return
        }
        val rc = FreeSchedNative.nativeAhbNnapiDestroy(h)
        check(rc == 0) {
            "FreeSchedAhbNnapiPipeline close rejected (drain in-flight slots and exit hot loop first): fs_status=$rc"
        }
        closed = true
        handle = 0L
    }

    private fun checkOpen() = check(!closed && handle != 0L) { "FreeSchedAhbNnapiPipeline is closed" }

    companion object {
        fun discoverDevices(): List<AhbNpuDeviceInfo> {
            val raw = FreeSchedNative.nativeAhbNnapiDiscoverDevices() ?: return emptyList()
            return raw.mapNotNull { entry ->
                val parts = entry.split('|')
                if (parts.size < 6) return@mapNotNull null
                AhbNpuDeviceInfo(
                    name = parts[0],
                    nnapiDeviceType = parts[1].toIntOrNull() ?: 0,
                    vendor = AhbNpuVendor.fromNative(parts[2].toIntOrNull() ?: 0),
                    preferredLowering = NnapiOpLowering.fromNative(parts[3].toIntOrNull() ?: 1),
                    priorityRank = parts[4].toIntOrNull() ?: 0,
                    supportsSyncFd = (parts[5].toIntOrNull() ?: 0) != 0,
                )
            }
        }

        fun create(
            config: AhbNnapiConfig,
            w1: FloatArray,
            b1: FloatArray? = null,
            w2: FloatArray,
            b2: FloatArray? = null,
        ): FreeSchedAhbNnapiPipeline {
            val h = FreeSchedNative.nativeAhbNnapiCreateEx(
                config.seqLen, config.dIn, config.dMid, config.dOut,
                config.slotCount, w1, b1, w2, b2, config.allowSerialFallback,
                config.preferredVendor.nativeValue, config.preferredBackend.nativeValue,
                config.opLowering.nativeValue, config.qnnHtpLibPath,
            )
            check(h != 0L) { "FreeSchedAhbNnapiPipeline create failed" }
            return FreeSchedAhbNnapiPipeline(h)
        }
    }
}
