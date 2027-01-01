// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench.ui

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.ParcelFileDescriptor
import android.os.PowerManager
import android.provider.OpenableColumns
import android.system.Os
import android.system.OsConstants
import androidx.compose.runtime.Immutable
import com.freesilicon.freesched.FreeSchedRuntimeAdapter
import com.freesilicon.freesched.freepvr.FreePvrIcdProvider
import com.freesilicon.freesched.llamacpp.LlamaCppNative
import com.freesilicon.freesched.llamacpp.LlamaCppRuntime
import com.freesilicon.freesched.policy.ReferenceModelManifest
import com.freesilicon.freesched.policy.SchedulingPolicy
import com.freesilicon.freesched.receipt.AppInfo
import com.freesilicon.freesched.receipt.BenchReceiptV1
import com.freesilicon.freesched.receipt.DeviceInfo
import com.freesilicon.freesched.receipt.DriverInfo
import com.freesilicon.freesched.receipt.FallbackEvent
import com.freesilicon.freesched.receipt.LegInfo
import com.freesilicon.freesched.receipt.ModelInfo
import com.freesilicon.freesched.receipt.ParityInfo
import com.freesilicon.freesched.receipt.PolicyInfo
import com.freesilicon.freesched.receipt.TelemetryInfo
import com.freesilicon.freesched.receipt.TimingInfo
import com.freesilicon.freesched.receipt.TpuInfo
import com.freesilicon.freesched.receipt.Validity
import com.freesilicon.freesched.receipt.WorkloadInfo
import com.freesilicon.freesched.runtime.BackendId
import com.freesilicon.freesched.workbench.worker.CpuWorkerService
import com.freesilicon.freesched.workbench.worker.FreePvrWorkerService
import com.freesilicon.freesched.workbench.worker.IsolatedWorkerClient
import com.freesilicon.freesched.workbench.worker.StockVkWorkerService
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID
import kotlin.math.ceil

enum class WorkbenchTab(val label: String) {
    WORKBENCH("Workbench"),
    COMPARE("Compare"),
    HARDWARE("Hardware"),
}

enum class CompareProfile(
    val wireId: String,
    val label: String,
    val maxTokens: Int,
    val reps: Int,
    val warmupReps: Int,
) {
    QUICK("quick", "Quick", 32, 1, 0),
    PROOF("proof", "Proof", 64, 5, 1),
}

@Immutable
data class ImportedModelState(
    val uri: Uri?,
    val displayName: String,
    val sizeBytes: Long,
    val sha256: String? = null,
    val hashing: Boolean = false,
    val hashVerified: Boolean = false,
    val manifestId: String? = null,
    val quantization: String = "GGUF",
    val oomAllowed: Boolean = true,
    val oomReason: String = "eligible",
)

@Immutable
data class ChatTurn(
    val id: String = UUID.randomUUID().toString(),
    val role: String,
    val text: String,
    val backendLabel: String? = null,
    val ttftMs: Double? = null,
    val decodeTps: Double? = null,
    val driverLine: String? = null,
)

@Immutable
data class CompareLegView(
    val legId: String,
    val title: String,
    val status: String,
    val driverName: String,
    val driverInfo: String,
    val isFreePvr: Boolean,
    val identityVerified: Boolean,
    val decodeTps: Double?,
    val prefillTps: Double?,
    val ttftMs: Double?,
    val peakRssMib: Double? = null,
    val sme2Active: Boolean = false,
    val sme2PackedMib: Long = 0L,
    val sme2EvictedMib: Long = 0L,
    val dispatches: Long,
    val submits: Long,
    val mockFallbacks: Long,
    val parityStatus: String,
    val parityPrefix: Int?,
    val parityTotal: Int?,
    val thermalBefore: Double?,
    val thermalAfter: Double?,
    val batteryTempBefore: Double?,
    val batteryTempAfter: Double?,
    val failureReason: String?,
)

@Immutable
data class HardwareSnapshot(
    val deviceModel: String = Build.MODEL,
    val socName: String = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        Build.SOC_MODEL.takeIf { it.isNotBlank() && it != "unknown" } ?: "ARM64"
    } else {
        "ARM64"
    },
    val androidRelease: String = Build.VERSION.RELEASE,
    val sdkInt: Int = Build.VERSION.SDK_INT,
    val buildType: String = Build.TYPE,
    val ramGbClass: Int = 16,
    val ramTotalMib: Long = 0L,
    val ramAvailMib: Long = 0L,
    val devicePageSizeBytes: Int = 4096,
    val artifact16kAligned: Boolean = true,
    val freePvrPackaged: Boolean = false,
    val freePvrBytes: Long = 0L,
    val freePvrTag: String = FreePvrIcdProvider.RELEASE_TAG,
    val adapterOk: Boolean = false,
    val adapterError: String? = null,
    val driverName: String = "Probing...",
    val vkDeviceActive: Boolean = false,
    val vkIsFreePvr: Boolean = false,
    val vkHasDmabuf: Boolean = false,
    val vkHasSemaphoreFd: Boolean = false,
    val vkMockFallbacks: Long = 0L,
    val tpuDirectStatus: String = "eacces_unrooted",
    val tpuSouthboundStatus: String = "disabled_default",
    val thermalHeadroom: Double? = null,
    val thermalStatus: String = "NONE",
    val batteryTempC: Double? = null,
    val batteryPct: Int? = null,
    val cpuSme2Available: Boolean = false,
    val cpuFeatures: List<String> = emptyList(),
)

@Immutable
data class WorkbenchUiState(
    val selectedBackend: BackendId = BackendId.AUTO,
    val importedModel: ImportedModelState? = null,
    val turns: List<ChatTurn> = emptyList(),
    val streamingReply: String = "",
    val isGenerating: Boolean = false,
    val isGateRunning: Boolean = false,
    val lastBackendUsed: String = "Auto (CPU)",
    val lastDriverVerified: String = "Verified: CPU (ARM64 default)",
    val lastFallbackCount: Long = 0L,
    val lastTtftMs: Double? = null,
    val lastDecodeTps: Double? = null,
    val statusNotice: String? = null,
    val compareProfile: CompareProfile = CompareProfile.QUICK,
    val includeFp32Check: Boolean = false,
    val isComparing: Boolean = false,
    val compareProgress: String = "",
    val compareLegs: List<CompareLegView> = emptyList(),
    val compareFp32Summary: String? = null,
    val receiptJson: String? = null,
    val receiptValidStatus: String? = null,
    val hardware: HardwareSnapshot = HardwareSnapshot(),
) {
    val isBusy: Boolean get() = isGenerating || isComparing || isGateRunning
}

object FencedCodeExtractor {
    private val FENCE_RE = Regex("```(?:[a-zA-Z0-9_+-]+)?\\n([\\s\\S]*?)```")

    fun extractBlocks(text: String): List<String> =
        FENCE_RE.findAll(text)
            .map { it.groupValues[1].trimEnd() }
            .filter { it.isNotBlank() }
            .toList()
}

class WorkbenchController(private val context: Context) {
    private val workerClient = IsolatedWorkerClient(context)
    @Volatile
    private var compareCancelled = false

    fun cancelActiveRun() {
        compareCancelled = true
        workerClient.cancelActiveRun()
    }

    fun probeHardware(): HardwareSnapshot {
        val pageSize = Os.sysconf(OsConstants._SC_PAGESIZE).toInt()
        val memInfo = ActivityManager.MemoryInfo()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        am.getMemoryInfo(memInfo)
        val totalMib = memInfo.totalMem / (1024L * 1024L)
        val availMib = memInfo.availMem / (1024L * 1024L)
        val ramGb = SchedulingPolicy.classifyRamGb(totalMib)

        val (fpvrPackaged, fpvrBytes) = FreePvrIcdProvider.verifyPackaged(context)
        val fpvrLoadId = FreePvrIcdProvider.resolveLoadIdentifier(context)

        var adapterOk = false
        var adapterErr: String? = null
        var driverName = if (fpvrPackaged) "FreePVR (${FreePvrIcdProvider.RELEASE_TAG})" else "CPU"
        var vkActive = false
        var vkIsFreePvr = false
        var vkDmabuf = false
        var vkSemFd = false
        var vkMocks = 0L
        var tpuDirect = "eacces_unrooted"

        try {
            FreeSchedRuntimeAdapter.open(
                profile = FreeSchedRuntimeAdapter.Profile.AUTO,
                mockMode = false,
                allowVulkanOnlyDegrade = true,
                requireDmabufExt = false,
                vkLoaderPath = fpvrLoadId,
            ).use { adapter ->
                val m = adapter.metrics()
                adapterOk = true
                driverName = adapter.driverName().ifBlank { driverName }
                vkActive = m.vkDeviceActive
                vkIsFreePvr = m.vkIsFreePvr
                vkDmabuf = m.vkHasExtMemoryDmabuf
                vkSemFd = m.vkHasExtSemaphoreFd
                vkMocks = m.vkMockFallbacks
                tpuDirect = if (m.tpuHwActive) "available" else "eacces_unrooted"
            }
        } catch (t: Throwable) {
            adapterErr = t.message ?: t.javaClass.simpleName
        }

        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val headroom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val h = pm.getThermalHeadroom(0)
            if (h.isFinite() && h >= 0f) h.toDouble() else null
        } else {
            null
        }
        val thermalStatus = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            when (pm.currentThermalStatus) {
                PowerManager.THERMAL_STATUS_NONE -> "NONE"
                PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
                PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
                PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
                PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
                PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY"
                PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN"
                else -> "UNKNOWN"
            }
        } else {
            "UNKNOWN"
        }

        val bat = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempC = bat?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?.takeIf { it != Int.MIN_VALUE }
            ?.let { it / 10.0 }
        val level = bat?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)?.takeIf { it >= 0 }
        val scale = bat?.getIntExtra(BatteryManager.EXTRA_SCALE, -1)?.takeIf { it > 0 }
        val pct = if (level != null && scale != null) (level * 100) / scale else null

        val cpuFeatures = readCpuFeatures()
        val cpuSme2 = try {
            LlamaCppNative.nativeProbeSme2()
        } catch (_: Throwable) {
            cpuFeatures.contains("sme2")
        }

        return HardwareSnapshot(
            ramGbClass = ramGb,
            ramTotalMib = totalMib,
            ramAvailMib = availMib,
            devicePageSizeBytes = pageSize,
            artifact16kAligned = true,
            freePvrPackaged = fpvrPackaged,
            freePvrBytes = fpvrBytes,
            adapterOk = adapterOk,
            adapterError = adapterErr,
            driverName = driverName,
            vkDeviceActive = vkActive,
            vkIsFreePvr = vkIsFreePvr,
            vkHasDmabuf = vkDmabuf,
            vkHasSemaphoreFd = vkSemFd,
            vkMockFallbacks = vkMocks,
            tpuDirectStatus = tpuDirect,
            tpuSouthboundStatus = "disabled_default",
            thermalHeadroom = headroom,
            thermalStatus = thermalStatus,
            batteryTempC = tempC,
            batteryPct = pct,
            cpuSme2Available = cpuSme2,
            cpuFeatures = cpuFeatures,
        )
    }

    fun inspectSafModel(uri: Uri): ImportedModelState {
        var name = "model.gguf"
        var size = 0L
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                val nIdx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                val sIdx = c.getColumnIndex(OpenableColumns.SIZE)
                if (nIdx >= 0 && !c.isNull(nIdx)) name = c.getString(nIdx)
                if (sIdx >= 0 && !c.isNull(sIdx)) size = c.getLong(sIdx)
            }
        }
        if (size <= 0L) {
            context.contentResolver.openFileDescriptor(uri, "r")?.use { pfd ->
                size = pfd.statSize.coerceAtLeast(0L)
            }
        }
        val guessId = when {
            name.contains("PocketCoder", ignoreCase = true) -> ReferenceModelManifest.POCKETCODER_13B_V53_ID
            name.contains("granite-4.2-8b", ignoreCase = true) -> ReferenceModelManifest.GRANITE_4_2_8B_ID
            name.contains("LFM3-1.7B", ignoreCase = true) -> ReferenceModelManifest.LFM3_1_7B_ID
            name.contains("Qwen3-4B", ignoreCase = true) -> ReferenceModelManifest.QWEN3_4B_ID
            else -> "custom"
        }
        val elig = checkOperationEligibility(
            modelId = guessId,
            modelSizeBytes = size.coerceAtLeast(1L),
            contextLength = IMPORT_BASE_CONTEXT_LENGTH,
        )
        return ImportedModelState(
            uri = uri,
            displayName = name,
            sizeBytes = size,
            hashing = true,
            manifestId = guessId.takeIf { it != "custom" },
            oomAllowed = elig.allowed,
            oomReason = elig.reason,
        )
    }

    fun hashAndVerifyModel(initial: ImportedModelState): ImportedModelState {
        val uri = initial.uri ?: return initial.copy(hashing = false)
        val sha = context.contentResolver.openFileDescriptor(uri, "r")?.use { pfd ->
            val md = MessageDigest.getInstance("SHA-256")
            FileInputStream(pfd.fileDescriptor).buffered(1 shl 20).use { ins ->
                val buf = ByteArray(1 shl 20)
                while (true) {
                    val n = ins.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            md.digest().joinToString("") { "%02x".format(it) }
        } ?: return initial.copy(hashing = false)

        val matched = ReferenceModelManifest.findBySha256(sha)
        val elig = checkOperationEligibility(
            modelId = matched?.id ?: initial.manifestId ?: "custom",
            modelSizeBytes = initial.sizeBytes.coerceAtLeast(1L),
            contextLength = IMPORT_BASE_CONTEXT_LENGTH,
        )
        return initial.copy(
            displayName = matched?.displayName ?: initial.displayName,
            sha256 = sha,
            hashing = false,
            hashVerified = matched != null,
            manifestId = matched?.id ?: initial.manifestId,
            quantization = matched?.quantization ?: "GGUF",
            oomAllowed = elig.allowed,
            oomReason = elig.reason,
        )
    }

    private fun checkOperationEligibility(
        modelId: String,
        modelSizeBytes: Long,
        contextLength: Int,
    ) = run {
        val memInfo = ActivityManager.MemoryInfo()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        am.getMemoryInfo(memInfo)
        val totalMib = memInfo.totalMem / (1024L * 1024L)
        val availMib = memInfo.availMem / (1024L * 1024L)
        SchedulingPolicy.checkModelEligibility(
            modelId = modelId,
            modelSizeBytes = modelSizeBytes.coerceAtLeast(1L),
            contextLength = contextLength,
            ramTotalMib = totalMib,
            ramAvailableMib = availMib,
        )
    }

    fun runChatTurn(
        model: ImportedModelState,
        requestedBackend: BackendId,
        conversationPrompt: String,
        onToken: (String) -> Unit,
    ): JSONObject {
        val uri = model.uri ?: error("No model imported")
        val effectiveBackend = if (requestedBackend == BackendId.AUTO) {
            SchedulingPolicy.selectAutoBackend(Build.MODEL, model.manifestId ?: "custom").selectedBackend
        } else {
            requestedBackend
        }
        val memInfo = ActivityManager.MemoryInfo()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        am.getMemoryInfo(memInfo)
        val totalMib = memInfo.totalMem / (1024L * 1024L)
        val availMib = memInfo.availMem / (1024L * 1024L)
        val ramClass = SchedulingPolicy.classifyRamGb(totalMib)
        val ctxLen = chatContextLength(ramClass)
        val maxTok = chatMaxTokens(ramClass)
        val elig = SchedulingPolicy.checkModelEligibility(
            modelId = model.manifestId ?: "custom",
            modelSizeBytes = model.sizeBytes.coerceAtLeast(1L),
            contextLength = ctxLen,
            ramTotalMib = totalMib,
            ramAvailableMib = availMib,
        )
        if (!elig.allowed) {
            return JSONObject().apply {
                put("ok", false)
                put("actual_backend", effectiveBackend.wireId)
                put("failure_code", "oom_guard_refused")
                put("failure_reason", "oom_guard_refused:${elig.reason}")
                put("output_text", "")
            }
        }
        val serviceClass = serviceClassFor(effectiveBackend)
        val req = JSONObject().apply {
            put("backend", effectiveBackend.wireId)
            put("prompt", conversationPrompt)
            put("prompt_id", "workbench_chat_turn")
            put("max_tokens", maxTok)
            put("context_length", ctxLen)
            put("threads", 4)
            put("seed", 42)
            put("temperature", 0.0)
            put("top_k", 1)
            put("top_p", 1.0)
            put("gpu_layers", if (effectiveBackend == BackendId.CPU) 0 else 999)
            put("use_mmap", true)
            put("flash_attn_enabled", effectiveBackend != BackendId.STOCK_VULKAN)
            put("disable_vulkan_f16", false)
        }
        val pfd = context.contentResolver.openFileDescriptor(uri, "r")
            ?: error("Unable to open model descriptor")
        return pfd.use {
            JSONObject(workerClient.runInference(serviceClass, it, req.toString(), onToken))
        }
    }

    data class CompareRunResult(
        val legs: List<CompareLegView>,
        val fp32Summary: String?,
        val receiptJson: String,
        val validityStatus: String,
    )

    private data class LegAggregate(
        val runs: List<JSONObject>,
        val before: HardwareSnapshot,
        val after: HardwareSnapshot,
        val ttftSamples: List<Double>,
        val ttftMedian: Double?,
        val ttftP95: Double?,
        val prefillMedian: Double?,
        val decodeMedian: Double?,
        val modelLoadMedian: Double?,
        val totalWallMs: Double?,
    ) {
        val representative: JSONObject get() = runs.last()
        val allOk: Boolean get() = runs.isNotEmpty() && runs.all { it.optBoolean("ok", false) }
    }

    fun runCompare(
        model: ImportedModelState,
        profile: CompareProfile,
        includeFp32: Boolean,
        hw: HardwareSnapshot,
        onProgress: (String) -> Unit,
    ): CompareRunResult {
        compareCancelled = false
        val elig = checkOperationEligibility(
            modelId = model.manifestId ?: "custom",
            modelSizeBytes = model.sizeBytes.coerceAtLeast(1L),
            contextLength = COMPARE_CONTEXT_LENGTH,
        )
        if (!elig.allowed) {
            error("Pre-load OOM guard refused compare: ${elig.reason}")
        }
        val uri = model.uri ?: error("No model imported")
        val pfd = context.contentResolver.openFileDescriptor(uri, "r")
            ?: error("Unable to open model descriptor")

        return pfd.use { sourcePfd ->
            val baseReq = JSONObject().apply {
                put("prompt", COMPARE_PROMPT)
                put("prompt_id", COMPARE_PROMPT_ID)
                put("max_tokens", profile.maxTokens)
                put("context_length", COMPARE_CONTEXT_LENGTH)
                put("threads", 4)
                put("seed", 42)
                put("temperature", 0.0)
                put("top_k", 1)
                put("top_p", 1.0)
                put("use_mmap", true)
            }

            fun runOne(
                backend: BackendId,
                flashAttn: Boolean,
                disableF16: Boolean,
            ): JSONObject {
                val req = JSONObject(baseReq.toString()).apply {
                    put("backend", backend.wireId)
                    put("gpu_layers", if (backend == BackendId.CPU) 0 else 999)
                    put("flash_attn_enabled", flashAttn)
                    put("disable_vulkan_f16", disableF16)
                }
                val dup = ParcelFileDescriptor.dup(sourcePfd.fileDescriptor)
                Os.lseek(dup.fileDescriptor, 0L, OsConstants.SEEK_SET)
                return try {
                    dup.use {
                        JSONObject(workerClient.runInference(serviceClassFor(backend), it, req.toString()))
                    }
                } catch (t: Throwable) {
                    JSONObject().apply {
                        put("ok", false)
                        put("actual_backend", backend.wireId)
                        put("failure_code", "worker_crashed")
                        put("failure_reason", "worker_crashed:${t.javaClass.simpleName}")
                        put("output_text", "")
                        put("driver", JSONObject().apply {
                            put("loader_mode", if (backend == BackendId.CPU) "none" else if (backend == BackendId.FREEPVR) "explicit_icd_bridge" else "system_vulkan")
                            put("driver_name", "")
                            put("driver_info", "")
                            put("device_name", "")
                            put("vk_is_freepvr", false)
                            put("identity_verified", false)
                        })
                    }
                }
            }

            fun runReps(
                backend: BackendId,
                flashAttn: Boolean,
                disableF16: Boolean,
                reps: Int,
                warmupReps: Int,
                label: String,
            ): LegAggregate {
                val runs = mutableListOf<JSONObject>()
                var warmupFailed = false
                for (w in 1..warmupReps.coerceAtLeast(0)) {
                    if (compareCancelled) {
                        runs += JSONObject().apply {
                            put("ok", false)
                            put("actual_backend", backend.wireId)
                            put("failure_code", "cancelled")
                            put("failure_reason", "cancelled_by_user")
                            put("output_text", "")
                        }
                        warmupFailed = true
                        break
                    }
                    onProgress("Warming up $label ($w/$warmupReps)...")
                    val wr = runOne(backend, flashAttn, disableF16)
                    if (!wr.optBoolean("ok", false)) {
                        runs += wr
                        warmupFailed = true
                        break
                    }
                }
                val before = probeHardware()
                if (!warmupFailed) {
                    for (rep in 1..reps.coerceAtLeast(1)) {
                        if (compareCancelled) {
                            runs += JSONObject().apply {
                                put("ok", false)
                                put("actual_backend", backend.wireId)
                                put("failure_code", "cancelled")
                                put("failure_reason", "cancelled_by_user")
                                put("output_text", "")
                            }
                            break
                        }
                        val suffix = if (reps > 1) " (rep $rep/$reps)" else ""
                        onProgress("Running $label$suffix...")
                        val r = runOne(backend, flashAttn, disableF16)
                        runs += r
                        if (!r.optBoolean("ok", false)) {
                            break
                        }
                    }
                }
                val after = probeHardware()
                val ttftSamples = runs.mapNotNull { it.optDoubleOrNull("ttft_ms") }
                val prefillSamples = runs.mapNotNull { it.optDoubleOrNull("prefill_tps") }
                val decodeSamples = runs.mapNotNull { it.optDoubleOrNull("decode_tps") }
                val loadSamples = runs.mapNotNull { it.optDoubleOrNull("model_load_ms") }
                val wallSamples = runs.mapNotNull { it.optDoubleOrNull("total_wall_ms") }
                return LegAggregate(
                    runs = runs,
                    before = before,
                    after = after,
                    ttftSamples = ttftSamples,
                    ttftMedian = medianOf(ttftSamples),
                    ttftP95 = p95Of(ttftSamples),
                    prefillMedian = medianOf(prefillSamples),
                    decodeMedian = medianOf(decodeSamples),
                    modelLoadMedian = medianOf(loadSamples),
                    totalWallMs = wallSamples.takeIf { it.isNotEmpty() }?.sum(),
                )
            }

            val cpuAgg = runReps(BackendId.CPU, true, false, profile.reps, profile.warmupReps, "CPU reference (${profile.label})")
            val fpvrAgg = runReps(BackendId.FREEPVR, true, false, profile.reps, profile.warmupReps, "FreePVR (${FreePvrIcdProvider.RELEASE_TAG})")

            var fp32Summary: String? = null
            if (includeFp32 && !compareCancelled) {
                onProgress("Running FreePVR FP32 verification (GGML_VK_DISABLE_F16=1)...")
                val fp32Raw = runOne(BackendId.FREEPVR, true, true)
                val p32VsCpu = computeParity("cpu", cpuAgg.representative, fp32Raw, allowFp16Tolerance = true)
                val p16Vs32 = computeParity("freepvr_fp32", fp32Raw, fpvrAgg.representative, allowFp16Tolerance = false)
                val tps32 = fp32Raw.optDouble("decode_tps", 0.0)
                fp32Summary = "FP16 vs FP32: ${p16Vs32.status} (${p16Vs32.matchingPrefixTokens ?: 0}/${p16Vs32.totalComparedTokens ?: 0}) · " +
                    "FP32 vs CPU: ${p32VsCpu.status} (${p32VsCpu.matchingPrefixTokens ?: 0}/${p32VsCpu.totalComparedTokens ?: 0}) · " +
                    "${"%.2f".format(Locale.US, tps32)} t/s"
            }

            val stockAgg = runReps(BackendId.STOCK_VULKAN, false, false, profile.reps, profile.warmupReps, "Stock Vulkan (FA off)")

            val cpuRaw = cpuAgg.representative
            val cpuTokens = jsonIntList(cpuRaw.optJSONArray("token_ids"))
            val cpuParity = ParityInfo(null, "reference", cpuRaw.optStringOrNull("output_sha256"), cpuTokens.size, cpuTokens.size)
            val fpvrParity = computeParity("cpu", cpuRaw, fpvrAgg.representative, allowFp16Tolerance = true)
            val stockParity = computeParity("cpu", cpuRaw, stockAgg.representative, allowFp16Tolerance = true)

            val cpuTitle = if (cpuRaw.optBoolean("sme2_active", false)) {
                "CPU · FreeSched SME2"
            } else {
                "CPU · ARM64 NEON"
            }
            val legsView = listOf(
                toLegView("cpu", cpuTitle, cpuAgg, cpuParity),
                toLegView("freepvr", "FreePVR · ${FreePvrIcdProvider.RELEASE_TAG.removePrefix("freepvr-android-")}", fpvrAgg, fpvrParity),
                toLegView("stock_vulkan", "Stock Vulkan · System", stockAgg, stockParity),
            )

            val receiptLegs = listOf(
                toReceiptLeg("cpu", ":worker_cpu", cpuAgg, cpuParity),
                toReceiptLeg("freepvr", ":worker_freepvr", fpvrAgg, fpvrParity),
                toReceiptLeg("stock_vulkan", ":worker_stock", stockAgg, stockParity),
            )

            val reasons = mutableListOf<String>()
            if (!model.hashVerified) reasons += "unverified_custom_model"
            if (!cpuAgg.allOk) reasons += "cpu_leg_failed"
            if (!fpvrAgg.allOk) reasons += "freepvr_leg_failed"
            if (fpvrParity.status !in setOf("char_exact", "token_exact", "within_tolerance")) {
                reasons += "freepvr_parity_mismatch"
            }
            if (!stockAgg.allOk) reasons += "stock_vulkan_leg_failed"

            val autoDecision = SchedulingPolicy.selectAutoBackend(Build.MODEL, model.manifestId ?: "custom")
            val receipt = BenchReceiptV1(
                receiptId = UUID.randomUUID().toString(),
                generatedAtUtc = nowUtcIso(),
                validity = Validity(
                    status = if (reasons.isEmpty()) "valid" else "invalid",
                    reasons = reasons,
                    isDiagnosticOnly = reasons.isNotEmpty(),
                ),
                app = AppInfo(
                    version = "0.1.0",
                    buildType = "release",
                    sdkVersion = "0.1.0",
                    runtimeCommit = LlamaCppRuntime.PINNED_LLAMACPP_COMMIT,
                    freepvrReleaseTag = FreePvrIcdProvider.RELEASE_TAG,
                    freepvrSoSha256 = FreePvrIcdProvider.SO_SHA256,
                ),
                device = DeviceInfo(
                    model = Build.MODEL,
                    soc = hw.socName,
                    androidRelease = Build.VERSION.RELEASE,
                    sdkInt = Build.VERSION.SDK_INT,
                    buildType = Build.TYPE,
                    buildFingerprintClass = BenchReceiptV1.redactFingerprintClass(
                        Build.BRAND,
                        Build.DEVICE,
                        Build.VERSION.RELEASE,
                        Build.TYPE,
                        Build.TAGS,
                    ),
                    ramGbClass = hw.ramGbClass,
                    ramTotalMib = hw.ramTotalMib.coerceAtLeast(1L),
                    devicePageSizeBytes = hw.devicePageSizeBytes,
                    artifact16kAligned = true,
                    cpuFeatures = hw.cpuFeatures,
                ),
                model = ModelInfo(
                    id = model.manifestId ?: "custom",
                    displayName = model.displayName,
                    quantization = model.quantization,
                    sizeBytes = model.sizeBytes.coerceAtLeast(1L),
                    sha256 = model.sha256 ?: "0".repeat(64),
                    isReferenceModel = model.manifestId != null,
                    hashVerified = model.hashVerified,
                    sourceKind = "saf_picker",
                ),
                workload = WorkloadInfo(
                    profile = profile.wireId,
                    promptId = COMPARE_PROMPT_ID,
                    promptTokens = cpuRaw.optInt("prompt_tokens", 0),
                    maxTokens = profile.maxTokens,
                    contextLength = COMPARE_CONTEXT_LENGTH,
                    threads = 4,
                    seed = 42,
                    temperature = 0.0,
                    topK = 1,
                    topP = 1.0,
                    reps = profile.reps,
                    warmupReps = profile.warmupReps,
                ),
                policy = PolicyInfo(
                    requestedMode = "compare_all",
                    autoSelectedBackend = autoDecision.selectedBackend.wireId,
                    autoReason = autoDecision.reason,
                    promotionTableVersion = autoDecision.promotionTableVersion,
                ),
                tpu = TpuInfo(
                    directTransportStatus = hw.tpuDirectStatus,
                    southboundStatus = hw.tpuSouthboundStatus,
                ),
                legs = receiptLegs,
            )

            val validationErrors = BenchReceiptV1.validate(receipt)
            val finalReceipt = if (receipt.validity.status == "valid" && validationErrors.isNotEmpty()) {
                receipt.copy(
                    validity = Validity(
                        status = "invalid",
                        reasons = receipt.validity.reasons + validationErrors.map { "schema_validation_failed:$it" },
                        isDiagnosticOnly = true,
                    ),
                )
            } else {
                receipt
            }

            CompareRunResult(
                legs = legsView,
                fp32Summary = fp32Summary,
                receiptJson = finalReceipt.toJson(2),
                validityStatus = finalReceipt.validity.status,
            )
        }
    }

    private fun serviceClassFor(backend: BackendId): Class<*> = when (backend) {
        BackendId.CPU, BackendId.AUTO -> CpuWorkerService::class.java
        BackendId.FREEPVR -> FreePvrWorkerService::class.java
        BackendId.STOCK_VULKAN -> StockVkWorkerService::class.java
    }

    private fun computeParity(
        refLeg: String,
        refRaw: JSONObject,
        candRaw: JSONObject,
        allowFp16Tolerance: Boolean,
    ): ParityInfo {
        if (!candRaw.optBoolean("ok", false)) {
            return ParityInfo(refLeg, "not_evaluated", null, null, null)
        }
        val refText = refRaw.optString("output_text", "")
        val refTokens = jsonIntList(refRaw.optJSONArray("token_ids"))
        val candText = candRaw.optString("output_text", "")
        val candTokens = jsonIntList(candRaw.optJSONArray("token_ids"))
        val compared = minOf(refTokens.size, candTokens.size)
        var prefix = 0
        while (prefix < compared && refTokens[prefix] == candTokens[prefix]) {
            prefix++
        }
        val uniqueRatio = if (candTokens.isEmpty()) 0.0 else candTokens.toSet().size.toDouble() / candTokens.size.toDouble()
        val zeroTokCount = candTokens.count { it == 0 }
        val coherentFp16 = allowFp16Tolerance && compared >= 16 && prefix >= 12 && uniqueRatio >= 0.25 && zeroTokCount <= 2
        val status = when {
            candText == refText && candTokens == refTokens && compared > 0 -> "char_exact"
            candTokens == refTokens && compared > 0 -> "token_exact"
            coherentFp16 -> "within_tolerance"
            else -> "mismatch"
        }
        return ParityInfo(refLeg, status, candRaw.optStringOrNull("output_sha256"), prefix, compared)
    }

    private fun toLegView(
        legId: String,
        title: String,
        agg: LegAggregate,
        parity: ParityInfo,
    ): CompareLegView {
        val raw = agg.representative
        val drv = raw.optJSONObject("driver") ?: JSONObject()
        return CompareLegView(
            legId = legId,
            title = title,
            status = if (agg.allOk) "ok" else "failed",
            driverName = drv.optString("driver_name", ""),
            driverInfo = drv.optString("driver_info", ""),
            isFreePvr = drv.optBoolean("vk_is_freepvr", false),
            identityVerified = drv.optBoolean("identity_verified", false),
            decodeTps = agg.decodeMedian,
            prefillTps = agg.prefillMedian,
            ttftMs = agg.ttftMedian,
            peakRssMib = raw.optDoubleOrNull("peak_rss_mib")?.takeIf { it > 0.0 },
            sme2Active = raw.optBoolean("sme2_active", false),
            sme2PackedMib = raw.optLong("sme2_packed_mib", 0L),
            sme2EvictedMib = raw.optLong("sme2_evicted_mib", 0L),
            dispatches = drv.optLong("vk_gpu_dispatches", 0L),
            submits = drv.optLong("vk_queue_submits", 0L),
            mockFallbacks = drv.optLong("vk_mock_fallbacks", 0L),
            parityStatus = parity.status,
            parityPrefix = parity.matchingPrefixTokens,
            parityTotal = parity.totalComparedTokens,
            thermalBefore = agg.before.thermalHeadroom,
            thermalAfter = agg.after.thermalHeadroom,
            batteryTempBefore = agg.before.batteryTempC,
            batteryTempAfter = agg.after.batteryTempC,
            failureReason = raw.optStringOrNull("failure_reason"),
        )
    }

    private fun toReceiptLeg(
        legId: String,
        isolatedProcess: String,
        agg: LegAggregate,
        parity: ParityInfo,
    ): LegInfo {
        val raw = agg.representative
        val drv = raw.optJSONObject("driver") ?: JSONObject()
        val ok = agg.allOk
        return LegInfo(
            legId = legId,
            actualBackend = raw.optString("actual_backend", legId),
            status = if (ok) "ok" else "failed",
            failureReason = raw.optStringOrNull("failure_reason"),
            isolatedProcess = isolatedProcess,
            gpuLayersRequested = raw.optInt("gpu_layers_requested", 0),
            gpuLayersOffloaded = raw.optInt("gpu_layers_offloaded", 0),
            driver = DriverInfo(
                loaderMode = drv.optString("loader_mode", "none"),
                driverName = drv.optString("driver_name", ""),
                driverInfo = drv.optString("driver_info", ""),
                deviceName = drv.optString("device_name", ""),
                vendorId = drv.optStringOrNull("vendor_id"),
                deviceId = drv.optStringOrNull("device_id"),
                vulkanApiVersion = drv.optStringOrNull("vulkan_api_version"),
                driverVersion = drv.optStringOrNull("driver_version"),
                vkIsFreePvr = drv.optBoolean("vk_is_freepvr", false),
                vkHasExtMemoryDmabuf = drv.optBoolean("vk_has_ext_memory_dmabuf", false),
                vkHasExtSemaphoreFd = drv.optBoolean("vk_has_ext_semaphore_fd", false),
                vkGpuDispatches = drv.optLong("vk_gpu_dispatches", 0L),
                vkQueueSubmits = drv.optLong("vk_queue_submits", 0L),
                vkMockFallbacks = drv.optLong("vk_mock_fallbacks", 0L),
                identityVerified = drv.optBoolean("identity_verified", false),
            ),
            timing = TimingInfo(
                modelLoadMs = agg.modelLoadMedian,
                ttftMsSamples = agg.ttftSamples,
                ttftMsMedian = agg.ttftMedian,
                ttftMsP95 = agg.ttftP95,
                prefillTpsMedian = agg.prefillMedian,
                decodeTpsMedian = agg.decodeMedian,
                tokensGenerated = raw.optInt("generated_tokens", 0),
                totalWallMs = agg.totalWallMs,
            ),
            parity = parity,
            telemetry = TelemetryInfo(
                thermalHeadroomBefore = agg.before.thermalHeadroom,
                thermalHeadroomAfter = agg.after.thermalHeadroom,
                thermalStatusBefore = agg.before.thermalStatus,
                thermalStatusAfter = agg.after.thermalStatus,
                batteryTempCBefore = agg.before.batteryTempC,
                batteryTempCAfter = agg.after.batteryTempC,
                batteryLevelPctBefore = agg.before.batteryPct,
                batteryLevelPctAfter = agg.after.batteryPct,
                energyJPerTok = null,
                energyMeasurementSource = "unvalidated_battery_manager_only",
                energyUnvalidatedReason = "battery_manager_insufficient_for_d12_energy",
            ),
            fallbackEvents = if (!ok && raw.optString("failure_code", "none") != "none") {
                listOf(FallbackEvent(raw.optString("failure_code"), raw.optString("failure_reason", "")))
            } else {
                emptyList()
            },
        )
    }

    private fun medianOf(values: List<Double>): Double? {
        if (values.isEmpty()) return null
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) {
            sorted[mid]
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        }
    }

    private fun p95Of(values: List<Double>): Double? {
        if (values.isEmpty()) return null
        val sorted = values.sorted()
        val rank = ceil(0.95 * sorted.size).toInt().coerceIn(1, sorted.size)
        return sorted[rank - 1]
    }

    private fun readCpuFeatures(): List<String> = try {
        val text = File("/proc/cpuinfo").readText()
        val line = text.lineSequence().firstOrNull { it.startsWith("Features") }
        val flags = line?.substringAfter(':')?.trim()?.split(Regex("\\s+")) ?: emptyList()
        flags.filter { it in setOf("asimd", "asimddp", "i8mm", "fp16", "asimdhp", "sve", "sve2", "sme", "sme2", "bf16") }.sorted()
    } catch (_: Exception) {
        emptyList()
    }

    private fun jsonIntList(arr: org.json.JSONArray?): List<Int> =
        if (arr == null) emptyList() else List(arr.length()) { arr.getInt(it) }

    private fun JSONObject.optStringOrNull(key: String): String? =
        if (!has(key) || isNull(key)) null else optString(key).takeIf { it.isNotEmpty() }

    private fun JSONObject.optDoubleOrNull(key: String): Double? =
        if (!has(key) || isNull(key)) null else optDouble(key).takeIf { it.isFinite() }

    private fun nowUtcIso(): String {
        val fmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
        fmt.timeZone = TimeZone.getTimeZone("UTC")
        return fmt.format(Date())
    }

    companion object {
        const val COMPARE_PROMPT_ID = "python_is_prime_v1"
        const val COMPARE_PROMPT = "Write a Python function is_prime(n) that checks whether an integer n is prime."
        const val IMPORT_BASE_CONTEXT_LENGTH = 512
        const val COMPARE_CONTEXT_LENGTH = 512

        fun chatContextLength(ramGbClass: Int): Int = if (ramGbClass <= 8) 512 else 1024

        fun chatMaxTokens(ramGbClass: Int): Int = if (ramGbClass <= 8) 128 else 192
    }
}
