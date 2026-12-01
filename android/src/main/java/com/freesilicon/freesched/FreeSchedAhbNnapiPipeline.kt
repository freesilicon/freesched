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

/** Configuration for a pre-pinned DEVICE_ONLY AHardwareBuffer + 1x1 CONV_2D NNAPI ring. */
data class AhbNnapiConfig(
    val seqLen: Int,
    val dIn: Int,
    val dMid: Int,
    val dOut: Int,
    val slotCount: Int = 2,
    val allowSerialFallback: Boolean = true,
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
)

/**
 * Zero-permission unrooted stock-Android GPU<->NPU async pipeline facade over
 * `AHardwareBuffer` (`USAGE_GPU_DATA_BUFFER = 0x1000000`, `DEVICE_ONLY`),
 * 1x1 `CONV_2D` NNAPI lowering, and `sync_file` fences.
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
        fun create(
            config: AhbNnapiConfig,
            w1: FloatArray,
            b1: FloatArray? = null,
            w2: FloatArray,
            b2: FloatArray? = null,
        ): FreeSchedAhbNnapiPipeline {
            val h = FreeSchedNative.nativeAhbNnapiCreate(
                config.seqLen, config.dIn, config.dMid, config.dOut,
                config.slotCount, w1, b1, w2, b2, config.allowSerialFallback,
            )
            check(h != 0L) { "FreeSchedAhbNnapiPipeline create failed" }
            return FreeSchedAhbNnapiPipeline(h)
        }
    }
}
