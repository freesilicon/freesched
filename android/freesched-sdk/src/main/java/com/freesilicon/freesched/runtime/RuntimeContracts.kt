// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.runtime

enum class BackendId(val wireId: String) {
    AUTO("auto"),
    CPU("cpu"),
    STOCK_VULKAN("stock_vulkan"),
    FREEPVR("freepvr"),
}

enum class LoaderMode(val wireId: String) {
    NONE("none"),
    SYSTEM_VULKAN("system_vulkan"),
    EXPLICIT_ICD_BRIDGE("explicit_icd_bridge"),
}

enum class FailureCode(val wireId: String) {
    NONE("none"),
    MISSING_DRIVER("missing_driver"),
    DLOPEN_FAILED("dlopen_failed"),
    MISSING_ICD_ENTRYPOINT("missing_icd_entrypoint"),
    DRIVER_IDENTITY_MISMATCH("driver_identity_mismatch"),
    MOCK_FALLBACK_DETECTED("mock_fallback_detected"),
    ZERO_GPU_DISPATCHES("zero_gpu_dispatches"),
    OOM_GUARD_REFUSED("oom_guard_refused"),
    MODEL_HASH_MISMATCH("model_hash_mismatch"),
    UNSEEKABLE_FD("unseekable_fd"),
    WORKER_CRASHED("worker_crashed"),
    RUNTIME_ERROR("runtime_error"),
}

data class DriverIdentity(
    val loaderMode: LoaderMode,
    val driverName: String,
    val driverInfo: String,
    val deviceName: String,
    val vendorId: String?,
    val deviceId: String?,
    val vulkanApiVersion: String?,
    val driverVersion: String?,
    val vkIsFreePvr: Boolean,
    val vkHasExtMemoryDmabuf: Boolean,
    val vkHasExtSemaphoreFd: Boolean,
    val identityVerified: Boolean,
)

data class BridgeMetrics(
    val vkGpuDispatches: Long,
    val vkQueueSubmits: Long,
    val vkMockFallbacks: Long,
    val errorCode: FailureCode,
    val errorDetail: String,
)

data class RuntimeCapabilities(
    val ramTotalMib: Long,
    val ramAvailableMib: Long,
    val ramGbClass: Int,
    val devicePageSizeBytes: Int,
    val cpuFeatures: List<String>,
    val hasFreePvrArtifact: Boolean,
    val hasStockVulkanLoader: Boolean,
)

data class ModelDescriptor(
    val id: String,
    val displayName: String,
    val quantization: String,
    val sizeBytes: Long,
    val sha256: String,
    val isReferenceModel: Boolean,
    val hashVerified: Boolean,
    val sourceKind: String = "saf_picker",
)

data class InferenceParams(
    val prompt: String,
    val promptId: String,
    val maxTokens: Int = 32,
    val contextLength: Int = 512,
    val threads: Int = 4,
    val seed: Int = 42,
    val temperature: Double = 0.0,
    val topK: Int = 1,
    val topP: Double = 1.0,
    val gpuLayers: Int = 0,
    val useMmap: Boolean = true,
    val flashAttnEnabled: Boolean = false,
    val disableVulkanF16: Boolean = false,
)

data class InferenceResult(
    val ok: Boolean,
    val actualBackend: BackendId,
    val failureCode: FailureCode,
    val failureReason: String?,
    val outputText: String,
    val tokenIds: List<Int>,
    val outputSha256: String?,
    val promptTokens: Int,
    val generatedTokens: Int,
    val gpuLayersRequested: Int,
    val gpuLayersOffloaded: Int,
    val mmapUsed: Boolean,
    val modelLoadMs: Double?,
    val ttftMs: Double?,
    val prefillTps: Double?,
    val decodeTps: Double?,
    val totalWallMs: Double?,
    val driver: DriverIdentity,
    val bridgeMetrics: BridgeMetrics,
)

interface InferenceEngine : AutoCloseable {
    fun runtimeName(): String
    fun runtimeCommit(): String
    fun runGreedy(
        modelFd: Int,
        backend: BackendId,
        explicitDriverPath: String?,
        params: InferenceParams,
        onToken: ((String) -> Unit)? = null,
    ): InferenceResult
}
