// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.llamacpp

import com.freesilicon.freesched.runtime.BackendId
import com.freesilicon.freesched.runtime.BridgeMetrics
import com.freesilicon.freesched.runtime.DriverIdentity
import com.freesilicon.freesched.runtime.FailureCode
import com.freesilicon.freesched.runtime.InferenceEngine
import com.freesilicon.freesched.runtime.InferenceParams
import com.freesilicon.freesched.runtime.InferenceResult
import com.freesilicon.freesched.runtime.LoaderMode
import java.security.MessageDigest
import java.util.Locale

data class Sme2TelemetrySnapshot(
    val symbolsResolved: Boolean = false,
    val sme2Available: Boolean = false,
    val sme2Active: Boolean = false,
    val prefillDispatches: Long = 0L,
    val decodeDispatches: Long = 0L,
    val directFallbacks: Long = 0L,
    val packedTensors: Long = 0L,
    val packedBytes: Long = 0L,
    val evictedBytes: Long = 0L,
)

data class BridgeTelemetrySnapshot(
    val configured: Boolean,
    val loaded: Boolean,
    val identityVerified: Boolean,
    val identityMismatch: Boolean,
    val isFreePvr: Boolean,
    val hasExtMemoryDmabuf: Boolean,
    val hasExtSemaphoreFd: Boolean,
    val vendorId: String?,
    val deviceId: String?,
    val vulkanApiVersion: String?,
    val driverVersion: String?,
    val driverId: Int,
    val errorCode: FailureCode,
    val cmdDispatchCount: Long,
    val queueSubmitCount: Long,
    val mockFallbacks: Long,
    val driverName: String,
    val driverInfo: String,
    val deviceName: String,
    val errorDetail: String,
)

object LlamaCppNative {
    const val BRIDGE_MODE_UNCONFIGURED = 0
    const val BRIDGE_MODE_STOCK = 1
    const val BRIDGE_MODE_FREEPVR = 2
    const val BRIDGE_MODE_EXPLICIT_PATH = 3

    const val EXPECT_ANY = 0
    const val EXPECT_STOCK = 1
    const val EXPECT_FREEPVR = 2

    init {
        try {
            System.loadLibrary("freesched")
        } catch (_: UnsatisfiedLinkError) {
            // Optional when runtime-llamacpp is used standalone without libfreesched.so.
        }
        System.loadLibrary("freesched_vk_bridge")
        System.loadLibrary("ggml-freesched")
        System.loadLibrary("freesched_llamacpp")
    }

    external fun nativeConfigureBridge(
        mode: Int,
        explicitPath: String?,
        expectedIdentity: Int,
    ): Int

    external fun nativeGetBridgeTelemetry(): Array<String>?
    external fun nativeResetBridgeCounters()

    external fun nativeInitBackends(
        nativeLibDir: String,
        enableVulkan: Boolean,
        disableVulkanF16: Boolean = false,
    ): Int

    external fun nativeGetCpuVariant(): String
    external fun nativeProbeSme2(): Boolean
    external fun nativeGetSme2Telemetry(): LongArray?
    external fun nativeGetPeakRssMib(): Double
    external fun nativeRequestCancel()
    external fun nativeClearCancel()
    external fun nativeIsCancelRequested(): Boolean

    external fun nativeGetDeviceSummary(): String

    external fun nativeLoadModelFromFd(
        fd: Int,
        nGpuLayers: Int,
        nCtx: Int,
        nThreads: Int,
        useMmap: Boolean,
        outMeta: DoubleArray,
    ): Long

    external fun nativeUnloadModel(handle: Long)

    external fun nativeGenerateGreedy(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        seed: Int,
        flashAttnEnabled: Boolean,
        outStats: DoubleArray,
        outTokenIds: IntArray,
        callback: TokenCallback?,
    ): String?

    external fun nativeGetLastError(): String
}

fun interface TokenCallback {
    fun onToken(piece: String)
}

class LlamaCppRuntime(
    private val nativeLibDir: String,
) : InferenceEngine {
    @Volatile
    var lastSme2Telemetry: Sme2TelemetrySnapshot = Sme2TelemetrySnapshot()
        private set

    @Volatile
    var lastPeakRssMib: Double = 0.0
        private set

    override fun runtimeName(): String = "llama.cpp"
    override fun runtimeCommit(): String = PINNED_LLAMACPP_COMMIT

    fun readSme2Telemetry(): Sme2TelemetrySnapshot {
        val raw = LlamaCppNative.nativeGetSme2Telemetry() ?: return Sme2TelemetrySnapshot()
        if (raw.size < 9) return Sme2TelemetrySnapshot()
        return Sme2TelemetrySnapshot(
            symbolsResolved = raw[0] != 0L,
            sme2Available = raw[1] != 0L,
            sme2Active = raw[2] != 0L,
            prefillDispatches = raw[3],
            decodeDispatches = raw[4],
            directFallbacks = raw[5],
            packedTensors = raw[6],
            packedBytes = raw[7],
            evictedBytes = raw[8],
        )
    }

    fun configureBridge(
        mode: Int,
        explicitPath: String?,
        expectedIdentity: Int,
    ): BridgeTelemetrySnapshot {
        LlamaCppNative.nativeConfigureBridge(mode, explicitPath, expectedIdentity)
        return readBridgeTelemetry()
    }

    fun readBridgeTelemetry(): BridgeTelemetrySnapshot {
        val raw = LlamaCppNative.nativeGetBridgeTelemetry()
            ?: return BridgeTelemetrySnapshot(
                configured = false,
                loaded = false,
                identityVerified = false,
                identityMismatch = false,
                isFreePvr = false,
                hasExtMemoryDmabuf = false,
                hasExtSemaphoreFd = false,
                vendorId = null,
                deviceId = null,
                vulkanApiVersion = null,
                driverVersion = null,
                driverId = 0,
                errorCode = FailureCode.RUNTIME_ERROR,
                cmdDispatchCount = 0L,
                queueSubmitCount = 0L,
                mockFallbacks = 0L,
                driverName = "",
                driverInfo = "",
                deviceName = "",
                errorDetail = "nativeGetBridgeTelemetry returned null",
            )
        val errCode = mapBridgeError(raw[12].toIntOrNull() ?: 6)
        val vendorRaw = raw[7].toLongOrNull() ?: 0L
        val deviceRaw = raw[8].toLongOrNull() ?: 0L
        val apiRaw = raw[9].toLongOrNull() ?: 0L
        val drvVerRaw = raw[10].toLongOrNull() ?: 0L
        return BridgeTelemetrySnapshot(
            configured = raw[0] == "1",
            loaded = raw[1] == "1",
            identityVerified = raw[2] == "1",
            identityMismatch = raw[3] == "1",
            isFreePvr = raw[4] == "1",
            hasExtMemoryDmabuf = raw[5] == "1",
            hasExtSemaphoreFd = raw[6] == "1",
            vendorId = if (vendorRaw != 0L) "0x%04x".format(vendorRaw) else null,
            deviceId = if (deviceRaw != 0L) "0x%04x".format(deviceRaw) else null,
            vulkanApiVersion = if (apiRaw != 0L) {
                val maj = (apiRaw ushr 22) and 0x7FL
                val min = (apiRaw ushr 12) and 0x3FFL
                val pat = apiRaw and 0xFFFL
                "$maj.$min.$pat"
            } else {
                null
            },
            driverVersion = if (drvVerRaw != 0L) "0x%x".format(drvVerRaw) else null,
            driverId = raw[11].toIntOrNull() ?: 0,
            errorCode = errCode,
            cmdDispatchCount = raw[13].toLongOrNull() ?: 0L,
            queueSubmitCount = raw[14].toLongOrNull() ?: 0L,
            mockFallbacks = raw[15].toLongOrNull() ?: 0L,
            driverName = raw[16],
            driverInfo = raw[17],
            deviceName = raw[18],
            errorDetail = raw[19],
        )
    }

    override fun runGreedy(
        modelFd: Int,
        backend: BackendId,
        explicitDriverPath: String?,
        params: InferenceParams,
        onToken: ((String) -> Unit)?,
    ): InferenceResult {
        val loaderMode = when (backend) {
            BackendId.CPU -> LoaderMode.NONE
            BackendId.STOCK_VULKAN -> LoaderMode.SYSTEM_VULKAN
            BackendId.FREEPVR -> LoaderMode.EXPLICIT_ICD_BRIDGE
            BackendId.AUTO -> LoaderMode.NONE
        }
        val gpuLayersReq = if (backend == BackendId.CPU || backend == BackendId.AUTO) 0 else params.gpuLayers
        val enableVulkan = backend == BackendId.STOCK_VULKAN || backend == BackendId.FREEPVR

        LlamaCppNative.nativeClearCancel()

        if (enableVulkan) {
            val mode = if (backend == BackendId.FREEPVR) {
                LlamaCppNative.BRIDGE_MODE_FREEPVR
            } else {
                LlamaCppNative.BRIDGE_MODE_STOCK
            }
            val expected = if (backend == BackendId.FREEPVR) {
                LlamaCppNative.EXPECT_FREEPVR
            } else {
                LlamaCppNative.EXPECT_STOCK
            }
            val cfgRc = LlamaCppNative.nativeConfigureBridge(mode, explicitDriverPath, expected)
            if (cfgRc != 0) {
                val snap = readBridgeTelemetry()
                return failResult(
                    backend = backend,
                    loaderMode = loaderMode,
                    gpuLayersReq = gpuLayersReq,
                    code = snap.errorCode,
                    reason = snap.errorDetail.ifBlank { "bridge configure failed rc=$cfgRc" },
                    snap = snap,
                )
            }
        }

        val initRc = LlamaCppNative.nativeInitBackends(
            nativeLibDir = nativeLibDir,
            enableVulkan = enableVulkan,
            disableVulkanF16 = enableVulkan && params.disableVulkanF16,
        )
        if (initRc != 0) {
            val snap = readBridgeTelemetry()
            val code = if (snap.errorCode != FailureCode.NONE) snap.errorCode else FailureCode.RUNTIME_ERROR
            return failResult(
                backend = backend,
                loaderMode = loaderMode,
                gpuLayersReq = gpuLayersReq,
                code = code,
                reason = LlamaCppNative.nativeGetLastError().ifBlank { snap.errorDetail },
                snap = snap,
            )
        }

        if (enableVulkan) {
            val snap = readBridgeTelemetry()
            if (!snap.identityVerified || snap.identityMismatch) {
                return failResult(
                    backend = backend,
                    loaderMode = loaderMode,
                    gpuLayersReq = gpuLayersReq,
                    code = if (snap.identityMismatch) FailureCode.DRIVER_IDENTITY_MISMATCH else FailureCode.RUNTIME_ERROR,
                    reason = snap.errorDetail.ifBlank { "Vulkan driver identity not verified" },
                    snap = snap,
                )
            }
        }

        val loadMeta = DoubleArray(4)
        val handle = LlamaCppNative.nativeLoadModelFromFd(
            fd = modelFd,
            nGpuLayers = gpuLayersReq,
            nCtx = params.contextLength,
            nThreads = params.threads,
            useMmap = params.useMmap,
            outMeta = loadMeta,
        )
        if (handle == 0L) {
            val snap = readBridgeTelemetry()
            return failResult(
                backend = backend,
                loaderMode = loaderMode,
                gpuLayersReq = gpuLayersReq,
                code = FailureCode.RUNTIME_ERROR,
                reason = LlamaCppNative.nativeGetLastError().ifBlank { "nativeLoadModelFromFd failed" },
                snap = snap,
            )
        }

        val modelLoadMs = loadMeta[0]
        val offloadedLayers = loadMeta[1].toInt()
        val mmapUsed = loadMeta[2] != 0.0

        try {
            if (enableVulkan) {
                LlamaCppNative.nativeResetBridgeCounters()
            }
            val stats = DoubleArray(8)
            val tokenBuf = IntArray(params.maxTokens.coerceAtLeast(1))
            val cb = onToken?.let { fn -> TokenCallback { fn(it) } }
            val text = LlamaCppNative.nativeGenerateGreedy(
                handle = handle,
                prompt = params.prompt,
                maxTokens = params.maxTokens,
                seed = params.seed,
                flashAttnEnabled = params.flashAttnEnabled,
                outStats = stats,
                outTokenIds = tokenBuf,
                callback = cb,
            )
            val snap = readBridgeTelemetry()
            val sme2Snap = if (!enableVulkan) readSme2Telemetry() else Sme2TelemetrySnapshot()
            val peakRss = LlamaCppNative.nativeGetPeakRssMib()
            lastSme2Telemetry = sme2Snap
            lastPeakRssMib = peakRss
            if (text == null) {
                return failResult(
                    backend = backend,
                    loaderMode = loaderMode,
                    gpuLayersReq = gpuLayersReq,
                    code = FailureCode.RUNTIME_ERROR,
                    reason = LlamaCppNative.nativeGetLastError().ifBlank { "generation failed" },
                    snap = snap,
                )
            }
            val genCount = stats[1].toInt().coerceIn(0, tokenBuf.size)
            val tokenIds = tokenBuf.copyOf(genCount).toList()
            val outSha = sha256Utf8(text)
            val okDispatches = !enableVulkan || snap.cmdDispatchCount > 0L || LlamaCppNative.nativeIsCancelRequested()
            val okIdentity = !enableVulkan || (
                snap.identityVerified &&
                    !snap.identityMismatch &&
                    (backend != BackendId.FREEPVR || snap.isFreePvr) &&
                    (backend != BackendId.STOCK_VULKAN || !snap.isFreePvr)
                )
            val okMock = snap.mockFallbacks == 0L
            val finalCode = when {
                !okMock -> FailureCode.MOCK_FALLBACK_DETECTED
                !okIdentity -> FailureCode.DRIVER_IDENTITY_MISMATCH
                !okDispatches -> FailureCode.ZERO_GPU_DISPATCHES
                else -> FailureCode.NONE
            }
            val cpuSme2Used = !enableVulkan && sme2Snap.sme2Active &&
                (sme2Snap.prefillDispatches > 0L || sme2Snap.decodeDispatches > 0L)
            val packedMib = sme2Snap.packedBytes / (1024L * 1024L)
            val evictedMib = sme2Snap.evictedBytes / (1024L * 1024L)
            val cpuDriverName = if (cpuSme2Used) "FreeSched CPU_SME2" else "CPU"
            val cpuDriverInfo = if (cpuSme2Used) {
                "ARMv9.2 SME2 512-bit (1T prefill + ${params.threads}T decode; " +
                    "packed=${sme2Snap.packedTensors}/${packedMib}MiB; evicted=${evictedMib}MiB; " +
                    "peak_rss=${"%.1f".format(Locale.US, peakRss)}MiB)"
            } else {
                "ggml-cpu (${LlamaCppNative.nativeGetCpuVariant()}; peak_rss=${"%.1f".format(Locale.US, peakRss)}MiB)"
            }
            val cpuDeviceName = if (cpuSme2Used) "ARMv9.2 CPU + FreeSched SME2" else "ARM64 CPU"
            return InferenceResult(
                ok = finalCode == FailureCode.NONE,
                actualBackend = backend,
                failureCode = finalCode,
                failureReason = if (finalCode == FailureCode.NONE) null else finalCode.wireId,
                outputText = text,
                tokenIds = tokenIds,
                outputSha256 = outSha,
                promptTokens = stats[0].toInt(),
                generatedTokens = genCount,
                gpuLayersRequested = gpuLayersReq,
                gpuLayersOffloaded = offloadedLayers,
                mmapUsed = mmapUsed,
                modelLoadMs = modelLoadMs,
                ttftMs = stats[2],
                prefillTps = stats[3],
                decodeTps = stats[4],
                totalWallMs = stats[5],
                driver = DriverIdentity(
                    loaderMode = loaderMode,
                    driverName = if (enableVulkan) snap.driverName else cpuDriverName,
                    driverInfo = if (enableVulkan) snap.driverInfo else cpuDriverInfo,
                    deviceName = if (enableVulkan) snap.deviceName else cpuDeviceName,
                    vendorId = if (enableVulkan) snap.vendorId else null,
                    deviceId = if (enableVulkan) snap.deviceId else null,
                    vulkanApiVersion = if (enableVulkan) snap.vulkanApiVersion else null,
                    driverVersion = if (enableVulkan) snap.driverVersion else null,
                    vkIsFreePvr = enableVulkan && snap.isFreePvr,
                    vkHasExtMemoryDmabuf = enableVulkan && snap.hasExtMemoryDmabuf,
                    vkHasExtSemaphoreFd = enableVulkan && snap.hasExtSemaphoreFd,
                    identityVerified = if (enableVulkan) snap.identityVerified else true,
                ),
                bridgeMetrics = BridgeMetrics(
                    vkGpuDispatches = if (enableVulkan) snap.cmdDispatchCount else 0L,
                    vkQueueSubmits = if (enableVulkan) snap.queueSubmitCount else 0L,
                    vkMockFallbacks = snap.mockFallbacks,
                    errorCode = if (enableVulkan) snap.errorCode else FailureCode.NONE,
                    errorDetail = if (enableVulkan) snap.errorDetail else "",
                ),
            )
        } finally {
            LlamaCppNative.nativeUnloadModel(handle)
        }
    }

    override fun close() {
        // Worker process isolation (android:process) reclaims all driver state on exit.
    }

    private fun failResult(
        backend: BackendId,
        loaderMode: LoaderMode,
        gpuLayersReq: Int,
        code: FailureCode,
        reason: String,
        snap: BridgeTelemetrySnapshot,
    ): InferenceResult = InferenceResult(
        ok = false,
        actualBackend = backend,
        failureCode = code,
        failureReason = reason,
        outputText = "",
        tokenIds = emptyList(),
        outputSha256 = null,
        promptTokens = 0,
        generatedTokens = 0,
        gpuLayersRequested = gpuLayersReq,
        gpuLayersOffloaded = 0,
        mmapUsed = false,
        modelLoadMs = null,
        ttftMs = null,
        prefillTps = null,
        decodeTps = null,
        totalWallMs = null,
        driver = DriverIdentity(
            loaderMode = loaderMode,
            driverName = snap.driverName,
            driverInfo = snap.driverInfo,
            deviceName = snap.deviceName,
            vendorId = snap.vendorId,
            deviceId = snap.deviceId,
            vulkanApiVersion = snap.vulkanApiVersion,
            driverVersion = snap.driverVersion,
            vkIsFreePvr = snap.isFreePvr,
            vkHasExtMemoryDmabuf = snap.hasExtMemoryDmabuf,
            vkHasExtSemaphoreFd = snap.hasExtSemaphoreFd,
            identityVerified = snap.identityVerified,
        ),
        bridgeMetrics = BridgeMetrics(
            vkGpuDispatches = snap.cmdDispatchCount,
            vkQueueSubmits = snap.queueSubmitCount,
            vkMockFallbacks = snap.mockFallbacks,
            errorCode = snap.errorCode,
            errorDetail = snap.errorDetail,
        ),
    )

    companion object {
        const val PINNED_LLAMACPP_COMMIT = "7c3a2127f64eb579177cd73ac1a3d83f01a1d545"

        fun mapBridgeError(code: Int): FailureCode = when (code) {
            0 -> FailureCode.NONE
            2 -> FailureCode.MISSING_DRIVER
            3 -> FailureCode.DLOPEN_FAILED
            4 -> FailureCode.MISSING_ICD_ENTRYPOINT
            5 -> FailureCode.DRIVER_IDENTITY_MISMATCH
            else -> FailureCode.RUNTIME_ERROR
        }

        private fun sha256Utf8(text: String): String {
            val digest = MessageDigest.getInstance("SHA-256").digest(text.toByteArray(Charsets.UTF_8))
            return digest.joinToString("") { "%02x".format(it) }
        }
    }
}
