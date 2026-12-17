// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched

/**
 * High-level Kotlin wrapper over the FreeSched 16 KiB live FreePVR Vulkan + FreeTPU adapter.
 *
 * Enforces fail-closed hardware initialization: when [mockMode] is false and Vulkan hardware
 * is unavailable, [open] throws instead of silently degrading to host CPU execution. On
 * unrooted Android where `/dev/edgetpu-soc` is inaccessible (`EACCES`), setting
 * [allowVulkanOnlyDegrade] = true allows explicit FreePVR Vulkan-only execution while marking
 * TPU offline in topology.
 */
class FreeSchedRuntimeAdapter private constructor(
    private var handle: Long,
) : AutoCloseable {

    @Volatile
    private var closed = false

    enum class Profile(val nativeId: Int) {
        AUTO(0),
        HOST_MOCK(1),
        PIXEL10_LAGUNA(2),
        PIXEL11_MALIBU(3),
        QCOM_IQ9075(4),
    }

    data class Metrics(
        val vkDeviceActive: Boolean,
        val vkIsFreePvr: Boolean,
        val vkHasExtMemoryDmabuf: Boolean,
        val vkHasExtSemaphoreFd: Boolean,
        val vkGpuDispatches: Long,
        val vkGpuTimestampDeltas: Long,
        val vkGpuHwUs: Long,
        val vkGpuWallUs: Long,
        val vkStagingCopies: Long,
        val vkMockFallbacks: Long,
        val tpuAvailable: Boolean,
        val tpuHwActive: Boolean,
        val tpuCalls: Long,
        val tpuDmabufW8A16Calls: Long,
        val tpuMockFallbacks: Long,
        val tpuCpuFallbackRejections: Long,
        val telGpuOps: Long,
        val telTpuOps: Long,
        val telZeroCopyHandoffs: Long,
        val telFallbackCopies: Long,
        val telDmaSyncCalls: Long,
        val telTotalWallUs: Long,
    )

    data class GemmResult(
        val status: Int,
        val assignedDevice: Int,
        val degraded: Boolean,
    )

    fun driverName(): String {
        checkOpen()
        return FreeSchedNative.nativeAdapterGetDriverName(handle) ?: ""
    }

    fun metrics(): Metrics {
        checkOpen()
        val raw = FreeSchedNative.nativeAdapterGetMetrics(handle)
            ?: error("nativeAdapterGetMetrics returned null")
        check(raw.size >= 22) { "Unexpected native metric array length=${raw.size}" }
        return Metrics(
            vkDeviceActive = raw[0] != 0L,
            vkIsFreePvr = raw[1] != 0L,
            vkHasExtMemoryDmabuf = raw[2] != 0L,
            vkHasExtSemaphoreFd = raw[3] != 0L,
            vkGpuDispatches = raw[4],
            vkGpuTimestampDeltas = raw[5],
            vkGpuHwUs = raw[6],
            vkGpuWallUs = raw[7],
            vkStagingCopies = raw[8],
            vkMockFallbacks = raw[9],
            tpuAvailable = raw[10] != 0L,
            tpuHwActive = raw[11] != 0L,
            tpuCalls = raw[12],
            tpuDmabufW8A16Calls = raw[13],
            tpuMockFallbacks = raw[14],
            tpuCpuFallbackRejections = raw[15],
            telGpuOps = raw[16],
            telTpuOps = raw[17],
            telZeroCopyHandoffs = raw[18],
            telFallbackCopies = raw[19],
            telDmaSyncCalls = raw[20],
            telTotalWallUs = raw[21],
        )
    }

    fun executeGemmF32(
        m: Int,
        k: Int,
        n: Int,
        a: FloatArray,
        b: FloatArray,
        outC: FloatArray,
        forceGpu: Boolean = true,
    ): GemmResult {
        checkOpen()
        val assignedDev = IntArray(1)
        val degraded = IntArray(1)
        val status = FreeSchedNative.nativeAdapterExecuteGemmF32(
            handle = handle,
            m = m,
            k = k,
            n = n,
            a = a,
            b = b,
            outC = outC,
            forceGpu = forceGpu,
            outAssignedDev = assignedDev,
            outDegraded = degraded,
        )
        check(status == 0) { "nativeAdapterExecuteGemmF32 failed with fs_status=$status" }
        return GemmResult(
            status = status,
            assignedDevice = assignedDev[0],
            degraded = degraded[0] != 0,
        )
    }

    override fun close() {
        if (closed) return
        closed = true
        val h = handle
        handle = 0L
        if (h != 0L) {
            FreeSchedNative.nativeAdapterDestroy(h)
        }
    }

    private fun checkOpen() {
        check(!closed && handle != 0L) { "FreeSchedRuntimeAdapter is closed" }
    }

    companion object {
        @JvmStatic
        fun open(
            profile: Profile = Profile.AUTO,
            mockMode: Boolean = false,
            allowVulkanOnlyDegrade: Boolean = true,
            requireDmabufExt: Boolean = true,
            vkLoaderPath: String? = null,
            vkPreferredDriver: String? = null,
            freetpuLibPath: String? = null,
        ): FreeSchedRuntimeAdapter {
            val outStatus = IntArray(1)
            val handle = FreeSchedNative.nativeAdapterCreate(
                profileId = profile.nativeId,
                mockMode = mockMode,
                allowVulkanOnlyDegrade = allowVulkanOnlyDegrade,
                requireDmabufExt = requireDmabufExt,
                vkLoaderPath = vkLoaderPath,
                vkPreferredDriver = vkPreferredDriver,
                freetpuLibPath = freetpuLibPath,
                outStatus = outStatus,
            )
            check(handle != 0L && outStatus[0] == 0) {
                "FreeSchedRuntimeAdapter.open failed (fs_status=${outStatus[0]})"
            }
            return FreeSchedRuntimeAdapter(handle)
        }
    }
}
