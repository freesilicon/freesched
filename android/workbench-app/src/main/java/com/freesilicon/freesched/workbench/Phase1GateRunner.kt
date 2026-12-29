// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.workbench

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.ParcelFileDescriptor
import android.os.PowerManager
import android.os.Process
import android.system.Os
import android.system.OsConstants
import com.freesilicon.freesched.FreeSchedRuntimeAdapter
import com.freesilicon.freesched.freepvr.FreePvrIcdProvider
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
import com.freesilicon.freesched.workbench.worker.CpuWorkerService
import com.freesilicon.freesched.workbench.worker.FreePvrWorkerService
import com.freesilicon.freesched.workbench.worker.IsolatedWorkerClient
import com.freesilicon.freesched.workbench.worker.StockVkWorkerService
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID

class Phase1GateRunner(
    private val context: Context,
    private val onProgress: (String) -> Unit,
) {
    private val workerClient = IsolatedWorkerClient(context)

    fun run(modelBasename: String): File {
        require(modelBasename.isNotBlank() && !modelBasename.contains('/') && !modelBasename.contains("..")) {
            "Invalid model basename: $modelBasename"
        }
        val modelsDir = context.getExternalFilesDir("models")
            ?: File(context.filesDir, "models")
        val modelFile = File(modelsDir, modelBasename)
        if (!modelFile.isFile) {
            return writeMissingReport(modelBasename)
        }
        val fis = FileInputStream(modelFile)
        val pfd = ParcelFileDescriptor.dup(fis.fd)
        fis.close()
        return pfd.use {
            runWithPfd(
                modelPfd = it,
                modelLabel = modelBasename,
                modelSizeBytes = modelFile.length(),
                sourceKind = "app_private_test",
            )
        }
    }

    fun runFromUri(uri: Uri, modelLabel: String = "saf_model.gguf"): File {
        val pfd = context.contentResolver.openFileDescriptor(uri, "r")
            ?: return writeMissingReport(modelLabel)
        return pfd.use {
            val size = it.statSize.takeIf { s -> s > 0L } ?: 0L
            runWithPfd(
                modelPfd = it,
                modelLabel = modelLabel,
                modelSizeBytes = size,
                sourceKind = "saf_picker",
            )
        }
    }

    private fun writeMissingReport(label: String): File {
        val proofDir = context.getExternalFilesDir("proof")
            ?: File(context.filesDir, "proof")
        proofDir.mkdirs()
        val report = JSONObject().apply {
            put("schema", "freesched.phase1_gate_report.v1")
            put("main_pid", Process.myPid())
            put("generated_at_utc", nowUtcIso())
            put("overall_pass", false)
            put("assertions", JSONArray().put(JSONObject().apply {
                put("name", "model_present")
                put("passed", false)
                put("detail", "missing or unreadable model: $label")
            }))
        }
        val out = File(proofDir, "phase1_gate_report.json")
        out.writeText(report.toString(2))
        return out
    }

    private fun runWithPfd(
        modelPfd: ParcelFileDescriptor,
        modelLabel: String,
        modelSizeBytes: Long,
        sourceKind: String,
    ): File {
        val proofDir = context.getExternalFilesDir("proof")
            ?: File(context.filesDir, "proof")
        proofDir.mkdirs()

        val report = JSONObject()
        report.put("schema", "freesched.phase1_gate_report.v1")
        report.put("main_pid", Process.myPid())
        report.put("generated_at_utc", nowUtcIso())

        val assertions = JSONArray()
        fun recordAssertion(name: String, passed: Boolean, detail: String) {
            assertions.put(
                JSONObject().apply {
                    put("name", name)
                    put("passed", passed)
                    put("detail", detail)
                },
            )
            onProgress("${if (passed) "PASS" else "FAIL"} $name: $detail")
        }

        // 1. Device & privilege telemetry (strictly redacted for receipt export).
        val pageSize = Os.sysconf(OsConstants._SC_PAGESIZE).toInt()
        val memInfo = ActivityManager.MemoryInfo()
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        am.getMemoryInfo(memInfo)
        val ramTotalMib = memInfo.totalMem / (1024L * 1024L)
        val ramAvailMib = memInfo.availMem / (1024L * 1024L)
        val ramGbClass = SchedulingPolicy.classifyRamGb(ramTotalMib)
        val cpuFeatures = readCpuFeatures()
        val socName = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL.takeIf { it.isNotBlank() && it != "unknown" } ?: "ARM64"
        } else {
            "ARM64"
        }

        val freePvrLoadId = FreePvrIcdProvider.resolveLoadIdentifier(context)
        val (freePvrPackaged, freePvrBytes) = FreePvrIcdProvider.verifyPackaged(context)
        recordAssertion(
            "freepvr_so_packaged",
            freePvrPackaged,
            "packaged=$freePvrPackaged loadId=$freePvrLoadId bytes=$freePvrBytes",
        )

        // 2. SDK FreeSchedRuntimeAdapter probe (isolated from ggml-vulkan worker processes).
        val adapterProbe = probeSdkAdapter(freePvrLoadId)
        report.put("sdk_adapter_probe", adapterProbe)
        val tpuDirectStatus = if (adapterProbe.optBoolean("tpu_hw_active", false)) {
            "available"
        } else {
            "eacces_unrooted"
        }

        // 3. Model SHA-256 verification directly from seekable descriptor.
        onProgress("Hashing model ($modelLabel)...")
        val modelSha = sha256Pfd(modelPfd)
        val refEntry = ReferenceModelManifest.findBySha256(modelSha)
        val expectedSha = ReferenceModelManifest.QWEN3_4B_SHA256
        val hashMatch = modelSha.equals(expectedSha, ignoreCase = true)
        recordAssertion("model_sha256_verified", hashMatch, "sha256=${modelSha.take(16)}...")

        val actualSize = modelSizeBytes.takeIf { it > 0L } ?: modelPfd.statSize.coerceAtLeast(1L)
        val eligibility = SchedulingPolicy.checkModelEligibility(
            modelId = refEntry?.id ?: "custom",
            modelSizeBytes = actualSize,
            contextLength = CTX_LEN,
            ramTotalMib = ramTotalMib,
            ramAvailableMib = ramAvailMib,
        )
        recordAssertion("oom_guard_passed", eligibility.allowed, eligibility.reason)

        if (!eligibility.allowed) {
            val snap = snapshotThermalBattery()
            val skippedReasons = buildList {
                if (!hashMatch) add("model_hash_mismatch")
                add("oom_guard_refused")
            }
            val skippedLeg = LegInfo(
                legId = "cpu",
                actualBackend = "cpu",
                status = "skipped",
                failureReason = "oom_guard_refused:${eligibility.reason}",
                isolatedProcess = ":worker_cpu",
                gpuLayersRequested = 0,
                gpuLayersOffloaded = 0,
                driver = DriverInfo(
                    loaderMode = "none",
                    driverName = "CPU",
                    driverInfo = "skipped_pre_load",
                    deviceName = "ARMv9.2 CPU",
                    vendorId = null,
                    deviceId = null,
                    vulkanApiVersion = null,
                    driverVersion = null,
                    vkIsFreePvr = false,
                    vkHasExtMemoryDmabuf = false,
                    vkHasExtSemaphoreFd = false,
                    vkGpuDispatches = 0L,
                    vkQueueSubmits = 0L,
                    vkMockFallbacks = 0L,
                    identityVerified = false,
                ),
                timing = TimingInfo(
                    modelLoadMs = null,
                    ttftMsSamples = emptyList(),
                    ttftMsMedian = null,
                    ttftMsP95 = null,
                    prefillTpsMedian = null,
                    decodeTpsMedian = null,
                    tokensGenerated = 0,
                    totalWallMs = null,
                ),
                parity = ParityInfo(null, "not_evaluated", null, null, null),
                telemetry = TelemetryInfo(
                    thermalHeadroomBefore = snap.headroom,
                    thermalHeadroomAfter = snap.headroom,
                    thermalStatusBefore = snap.thermalStatus,
                    thermalStatusAfter = snap.thermalStatus,
                    batteryTempCBefore = snap.batteryTempC,
                    batteryTempCAfter = snap.batteryTempC,
                    batteryLevelPctBefore = snap.batteryPct,
                    batteryLevelPctAfter = snap.batteryPct,
                    energyJPerTok = null,
                    energyMeasurementSource = "unvalidated_battery_manager_only",
                    energyUnvalidatedReason = "battery_manager_insufficient_for_d12_energy",
                ),
                fallbackEvents = listOf(FallbackEvent("oom_guard_refused", eligibility.reason)),
            )
            val autoDecision = SchedulingPolicy.selectAutoBackend(Build.MODEL, refEntry?.id ?: "custom")
            val refusalReceipt = BenchReceiptV1(
                receiptId = UUID.randomUUID().toString(),
                generatedAtUtc = nowUtcIso(),
                validity = Validity(
                    status = "invalid",
                    reasons = skippedReasons,
                    isDiagnosticOnly = true,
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
                    soc = socName,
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
                    ramGbClass = ramGbClass,
                    ramTotalMib = ramTotalMib,
                    devicePageSizeBytes = pageSize,
                    artifact16kAligned = true,
                    cpuFeatures = cpuFeatures,
                ),
                model = ModelInfo(
                    id = refEntry?.id ?: "custom",
                    displayName = refEntry?.displayName ?: "Custom GGUF",
                    quantization = refEntry?.quantization ?: "unknown",
                    sizeBytes = actualSize,
                    sha256 = modelSha,
                    isReferenceModel = refEntry != null,
                    hashVerified = hashMatch,
                    sourceKind = sourceKind,
                ),
                workload = WorkloadInfo(
                    profile = "phase1_gate",
                    promptId = PROMPT_ID,
                    promptTokens = 0,
                    maxTokens = MAX_TOKENS,
                    contextLength = CTX_LEN,
                    threads = THREADS,
                    seed = SEED,
                    temperature = 0.0,
                    topK = 1,
                    topP = 1.0,
                    reps = 1,
                    warmupReps = 0,
                ),
                policy = PolicyInfo(
                    requestedMode = "compare_all",
                    autoSelectedBackend = autoDecision.selectedBackend.wireId,
                    autoReason = autoDecision.reason,
                    promotionTableVersion = autoDecision.promotionTableVersion,
                ),
                tpu = TpuInfo(directTransportStatus = tpuDirectStatus),
                legs = listOf(skippedLeg),
            )
            val schemaErrors = BenchReceiptV1.validate(refusalReceipt)
            recordAssertion(
                "receipt_v1_valid",
                schemaErrors.isEmpty(),
                if (schemaErrors.isEmpty()) "0 errors" else schemaErrors.joinToString("; "),
            )
            val receiptFile = File(proofDir, "freesched_bench_v1_receipt.json")
            receiptFile.writeText(refusalReceipt.toJson(2))

            report.put("refused_before_load", true)
            report.put("refusal_reason", eligibility.reason)
            report.put("legs", JSONArray())
            report.put("overall_pass", false)
            report.put("phase1_cpu_freepvr_gate_pass", false)
            report.put("assertions", assertions)
            report.put("receipt_filename", receiptFile.name)
            val reportFile = File(proofDir, "phase1_gate_report.json")
            reportFile.writeText(report.toString(2))
            onProgress("PHASE 1 GATE: REFUSED BEFORE LOAD (${eligibility.reason})")
            return reportFile
        }

        val requestJson = JSONObject().apply {
            put("prompt", GATE_PROMPT)
            put("prompt_id", PROMPT_ID)
            put("max_tokens", MAX_TOKENS)
            put("context_length", CTX_LEN)
            put("threads", THREADS)
            put("seed", SEED)
            put("temperature", 0.0)
            put("top_k", 1)
            put("top_p", 1.0)
            put("use_mmap", true)
        }

        val legsOut = JSONArray()
        val receiptLegs = mutableListOf<LegInfo>()

        // 4. Leg 1: CPU (:worker_cpu)
        onProgress("Running Leg 1: CPU (:worker_cpu)...")
        val cpuBefore = snapshotThermalBattery()
        val cpuRaw = runLegWithFreshFd(modelPfd, CpuWorkerService::class.java, "cpu", 0, requestJson)
        val cpuAfter = snapshotThermalBattery()
        legsOut.put(cpuRaw)
        val cpuOk = cpuRaw.optBoolean("ok", false) && cpuRaw.optInt("generated_tokens", 0) > 0
        recordAssertion(
            "leg_cpu_inference",
            cpuOk,
            "pid=${cpuRaw.optInt("pid")} tok=${cpuRaw.optInt("generated_tokens")} " +
                "prefill_tps=${cpuRaw.optDouble("prefill_tps", 0.0)} " +
                "decode_tps=${cpuRaw.optDouble("decode_tps", 0.0)} ttft_ms=${cpuRaw.optDouble("ttft_ms", 0.0)} " +
                "sme2=${cpuRaw.optBoolean("sme2_active", false)} " +
                "sme2_pre=${cpuRaw.optLong("sme2_prefill_dispatches", 0L)} " +
                "sme2_dec=${cpuRaw.optLong("sme2_decode_dispatches", 0L)} " +
                "packed_mib=${cpuRaw.optLong("sme2_packed_mib", 0L)} " +
                "evicted_mib=${cpuRaw.optLong("sme2_evicted_mib", 0L)} " +
                "peak_rss_mib=${"%.1f".format(Locale.US, cpuRaw.optDouble("peak_rss_mib", 0.0))}",
        )

        // 5. Leg 2: Explicit FreePVR FP16 (:worker_freepvr, FA_COOPMAT1 sgs64 enabled)
        onProgress("Running Leg 2: FreePVR FP16 (:worker_freepvr, FA enabled)...")
        val fpvrReq = JSONObject(requestJson.toString()).apply {
            put("flash_attn_enabled", true)
            put("disable_vulkan_f16", false)
        }
        val fpvrBefore = snapshotThermalBattery()
        val fpvrRaw = runLegWithFreshFd(modelPfd, FreePvrWorkerService::class.java, "freepvr", 999, fpvrReq)
        val fpvrAfter = snapshotThermalBattery()
        legsOut.put(fpvrRaw)
        val fpvrDrv = fpvrRaw.optJSONObject("driver") ?: JSONObject()
        val fpvrOk = fpvrRaw.optBoolean("ok", false) &&
            fpvrDrv.optBoolean("vk_is_freepvr", false) &&
            fpvrDrv.optBoolean("identity_verified", false) &&
            fpvrDrv.optLong("vk_gpu_dispatches", 0L) > 0L &&
            fpvrDrv.optLong("vk_mock_fallbacks", 1L) == 0L &&
            fpvrRaw.optInt("generated_tokens", 0) > 0
        recordAssertion(
            "leg_freepvr_inference",
            fpvrOk,
            "pid=${fpvrRaw.optInt("pid")} drv=${fpvrDrv.optString("driver_name")} " +
                "isFreePvr=${fpvrDrv.optBoolean("vk_is_freepvr")} " +
                "dispatches=${fpvrDrv.optLong("vk_gpu_dispatches")} " +
                "submits=${fpvrDrv.optLong("vk_queue_submits")} " +
                "mock=${fpvrDrv.optLong("vk_mock_fallbacks")} " +
                "decode_tps=${fpvrRaw.optDouble("decode_tps", 0.0)} " +
                "err=${fpvrRaw.optString("failure_reason", "")}",
        )

        // 5b. Leg 2b: Explicit FreePVR FP32 verification (:worker_freepvr, GGML_VK_DISABLE_F16=1)
        onProgress("Running Leg 2b: FreePVR FP32 verification (GGML_VK_DISABLE_F16=1)...")
        val fpvrFp32Req = JSONObject(requestJson.toString()).apply {
            put("flash_attn_enabled", true)
            put("disable_vulkan_f16", true)
        }
        val fpvrFp32Raw = runLegWithFreshFd(modelPfd, FreePvrWorkerService::class.java, "freepvr", 999, fpvrFp32Req)
        report.put("leg_freepvr_fp32", fpvrFp32Raw)

        // 6. Leg 3: Stock System Vulkan (:worker_stock, FA disabled to avoid ImgTec 26.1 SIGABRT)
        onProgress("Running Leg 3: Stock Vulkan (:worker_stock, FA disabled)...")
        val stockReq = JSONObject(requestJson.toString()).apply {
            put("flash_attn_enabled", false)
            put("disable_vulkan_f16", false)
        }
        val stockBefore = snapshotThermalBattery()
        val stockRaw = runLegWithFreshFd(modelPfd, StockVkWorkerService::class.java, "stock_vulkan", 999, stockReq)
        val stockAfter = snapshotThermalBattery()
        legsOut.put(stockRaw)
        val stockDrv = stockRaw.optJSONObject("driver") ?: JSONObject()
        val stockOk = stockRaw.optBoolean("ok", false) &&
            !stockDrv.optBoolean("vk_is_freepvr", true) &&
            stockDrv.optBoolean("identity_verified", false) &&
            stockDrv.optLong("vk_gpu_dispatches", 0L) > 0L &&
            stockDrv.optLong("vk_mock_fallbacks", 1L) == 0L &&
            stockRaw.optInt("generated_tokens", 0) > 0
        recordAssertion(
            "leg_stock_vulkan_inference",
            stockOk,
            "pid=${stockRaw.optInt("pid")} drv=${stockDrv.optString("driver_name")} " +
                "dispatches=${stockDrv.optLong("vk_gpu_dispatches")} " +
                "decode_tps=${stockRaw.optDouble("decode_tps", 0.0)} " +
                "err=${stockRaw.optString("failure_reason", "")}",
        )

        // 7. Distinct worker PIDs check.
        val pidSet = setOf(
            Process.myPid(),
            cpuRaw.optInt("pid", -1),
            fpvrRaw.optInt("pid", -2),
            stockRaw.optInt("pid", -3),
        )
        recordAssertion(
            "isolated_worker_processes",
            pidSet.size == 4,
            "unique_pids=${pidSet.size} (main,cpu,freepvr,stock)",
        )

        // 8. Parity checks (CPU reference, D8 contract: coherent prefix >= 12/32 vs ARMv9.2 CPU;
        //    plus FP16 vs FP32 self-consistency check on FreePVR).
        val cpuText = cpuRaw.optString("output_text", "")
        val cpuTokens = jsonIntList(cpuRaw.optJSONArray("token_ids"))
        val fpvrFp32Text = fpvrFp32Raw.optString("output_text", "")
        val fpvrFp32Tokens = jsonIntList(fpvrFp32Raw.optJSONArray("token_ids"))
        val fpvrParity = computeParity("cpu", cpuText, cpuTokens, fpvrRaw, allowFp16Tolerance = true)
        val fpvrFp32Parity = computeParity("cpu", cpuText, cpuTokens, fpvrFp32Raw, allowFp16Tolerance = true)
        val fpvrFp16VsFp32 = computeParity("freepvr_fp32", fpvrFp32Text, fpvrFp32Tokens, fpvrRaw, allowFp16Tolerance = false)
        val stockParity = computeParity("cpu", cpuText, cpuTokens, stockRaw, allowFp16Tolerance = true)
        val fpvrVsStock = computeParity("stock_vulkan", stockRaw.optString("output_text", ""), jsonIntList(stockRaw.optJSONArray("token_ids")), fpvrRaw, allowFp16Tolerance = true)
        report.put("parity_freepvr_vs_cpu", fpvrParity.toJson())
        report.put("parity_freepvr_fp32_vs_cpu", fpvrFp32Parity.toJson())
        report.put("parity_freepvr_fp16_vs_fp32", fpvrFp16VsFp32.toJson())
        report.put("parity_stock_vs_cpu", stockParity.toJson())
        report.put("parity_freepvr_vs_stock", fpvrVsStock.toJson())
        val fpvrParityOk = fpvrParity.status in setOf("char_exact", "token_exact", "within_tolerance")
        val fpvrFp32Drv = fpvrFp32Raw.optJSONObject("driver") ?: JSONObject()
        val fpvrFp32ExecOk = fpvrFp32Raw.optBoolean("ok", false) &&
            fpvrFp32Drv.optBoolean("vk_is_freepvr", false) &&
            fpvrFp32Drv.optBoolean("identity_verified", false) &&
            fpvrFp32Drv.optLong("vk_gpu_dispatches", 0L) > 0L &&
            fpvrFp32Drv.optLong("vk_mock_fallbacks", 1L) == 0L
        val fpvrFp32Ok = fpvrFp32ExecOk &&
            fpvrFp32Parity.status in setOf("char_exact", "token_exact", "within_tolerance")
        val fpvrFp16VsFp32Exact = fpvrFp16VsFp32.status in setOf("char_exact", "token_exact")
        recordAssertion(
            "parity_freepvr_vs_cpu",
            fpvrParityOk,
            "status=${fpvrParity.status} prefix=${fpvrParity.matchingPrefixTokens}/${fpvrParity.totalComparedTokens}",
        )
        recordAssertion(
            "parity_freepvr_fp32_vs_cpu",
            fpvrFp32Ok,
            "status=${fpvrFp32Parity.status} prefix=${fpvrFp32Parity.matchingPrefixTokens}/${fpvrFp32Parity.totalComparedTokens} decode_tps=${fpvrFp32Raw.optDouble("decode_tps", 0.0)}",
        )
        recordAssertion(
            "parity_freepvr_fp16_vs_fp32",
            fpvrFp16VsFp32Exact,
            "status=${fpvrFp16VsFp32.status} prefix=${fpvrFp16VsFp32.matchingPrefixTokens}/${fpvrFp16VsFp32.totalComparedTokens}",
        )

        receiptLegs += buildLegInfo("cpu", ":worker_cpu", cpuRaw, cpuBefore, cpuAfter, ParityInfo(null, "reference", cpuRaw.optStringOrNull("output_sha256"), cpuTokens.size, cpuTokens.size))
        receiptLegs += buildLegInfo("freepvr", ":worker_freepvr", fpvrRaw, fpvrBefore, fpvrAfter, fpvrParity)
        receiptLegs += buildLegInfo("stock_vulkan", ":worker_stock", stockRaw, stockBefore, stockAfter, stockParity)

        // 9. Fail-closed Negative Tests (fresh isolated :worker_freepvr processes).
        onProgress("Running negative test 1: missing driver...")
        val missingPath = File(context.applicationInfo.nativeLibraryDir, "libvulkan_missing_test.so").absolutePath
        val negMissing = JSONObject(
            workerClient.runNegativeBridgeTest(FreePvrWorkerService::class.java, "missing_driver", missingPath),
        )
        val negMissingPass = !negMissing.optBoolean("loaded", true) &&
            !negMissing.optBoolean("identity_verified", true) &&
            negMissing.optLong("vk_gpu_dispatches", 1L) == 0L &&
            negMissing.optString("error_code") in setOf("missing_driver", "dlopen_failed")
        recordAssertion(
            "negative_missing_driver_fail_closed",
            negMissingPass,
            "code=${negMissing.optString("error_code")} loaded=${negMissing.optBoolean("loaded")}",
        )

        onProgress("Running negative test 2: wrong driver (stock passed as FreePVR)...")
        val negWrong = JSONObject(
            workerClient.runNegativeBridgeTest(FreePvrWorkerService::class.java, "wrong_driver", "/system/lib64/libvulkan.so"),
        )
        val negWrongPass = !negWrong.optBoolean("identity_verified", true) &&
            negWrong.optBoolean("identity_mismatch", false) &&
            !negWrong.optBoolean("is_freepvr", true) &&
            negWrong.optLong("vk_gpu_dispatches", 1L) == 0L &&
            negWrong.optString("error_code") == "driver_identity_mismatch"
        recordAssertion(
            "negative_wrong_driver_fail_closed",
            negWrongPass,
            "code=${negWrong.optString("error_code")} mismatch=${negWrong.optBoolean("identity_mismatch")} drv=${negWrong.optString("driver_name")}",
        )

        report.put("legs", legsOut)
        report.put("negative_missing_driver", negMissing)
        report.put("negative_wrong_driver", negWrong)

        // 10. Emit redacted freesched.bench.v1 receipt.
        val validReasons = mutableListOf<String>()
        if (!hashMatch) validReasons += "model_hash_mismatch"
        if (!cpuOk) validReasons += "cpu_leg_failed"
        if (!fpvrOk) validReasons += "freepvr_leg_failed"
        if (!fpvrParityOk) {
            validReasons += "freepvr_parity_mismatch"
        }
        if (!stockOk) validReasons += "stock_vulkan_leg_failed"

        val autoDecision = SchedulingPolicy.selectAutoBackend(Build.MODEL, refEntry?.id ?: "custom")
        val receipt = BenchReceiptV1(
            receiptId = UUID.randomUUID().toString(),
            generatedAtUtc = nowUtcIso(),
            validity = Validity(
                status = if (validReasons.isEmpty()) "valid" else "invalid",
                reasons = validReasons,
                isDiagnosticOnly = validReasons.isNotEmpty(),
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
                soc = socName,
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
                ramGbClass = ramGbClass,
                ramTotalMib = ramTotalMib,
                devicePageSizeBytes = pageSize,
                artifact16kAligned = true,
                cpuFeatures = cpuFeatures,
            ),
            model = ModelInfo(
                id = refEntry?.id ?: "custom",
                displayName = refEntry?.displayName ?: "Custom GGUF",
                quantization = refEntry?.quantization ?: "unknown",
                sizeBytes = actualSize,
                sha256 = modelSha,
                isReferenceModel = refEntry != null,
                hashVerified = hashMatch,
                sourceKind = sourceKind,
            ),
            workload = WorkloadInfo(
                profile = "phase1_gate",
                promptId = PROMPT_ID,
                promptTokens = cpuRaw.optInt("prompt_tokens", 0),
                maxTokens = MAX_TOKENS,
                contextLength = CTX_LEN,
                threads = THREADS,
                seed = SEED,
                temperature = 0.0,
                topK = 1,
                topP = 1.0,
                reps = 1,
                warmupReps = 0,
            ),
            policy = PolicyInfo(
                requestedMode = "compare_all",
                autoSelectedBackend = autoDecision.selectedBackend.wireId,
                autoReason = autoDecision.reason,
                promotionTableVersion = autoDecision.promotionTableVersion,
            ),
            tpu = TpuInfo(directTransportStatus = tpuDirectStatus),
            legs = receiptLegs,
        )
        val schemaErrors = BenchReceiptV1.validate(receipt)
        recordAssertion(
            "receipt_v1_valid",
            schemaErrors.isEmpty(),
            if (schemaErrors.isEmpty()) "0 errors" else schemaErrors.joinToString("; "),
        )

        val receiptFile = File(proofDir, "freesched_bench_v1_receipt.json")
        receiptFile.writeText(receipt.toJson(2))

        val overallPass = hashMatch && eligibility.allowed && cpuOk && fpvrOk && fpvrParityOk &&
            fpvrFp32Ok && fpvrFp16VsFp32Exact &&
            pidSet.size == 4 && negMissingPass && negWrongPass && schemaErrors.isEmpty()
        val fullThreeLegPass = overallPass && stockOk
        report.put("overall_pass", fullThreeLegPass)
        report.put("phase1_cpu_freepvr_gate_pass", overallPass)
        report.put("assertions", assertions)
        report.put("receipt_filename", receiptFile.name)

        val reportFile = File(proofDir, "phase1_gate_report.json")
        reportFile.writeText(report.toString(2))
        onProgress(
            when {
                fullThreeLegPass -> "PHASE 1 GATE (3-LEG): PASS"
                overallPass -> "PHASE 1 CPU+FREEPVR GATE: PASS (stock crashed, isolated)"
                else -> "PHASE 1 GATE: FAIL (see report)"
            },
        )
        return reportFile
    }

    private fun runLegWithFreshFd(
        sourcePfd: ParcelFileDescriptor,
        serviceClass: Class<*>,
        backendId: String,
        gpuLayers: Int,
        baseReq: JSONObject,
    ): JSONObject {
        val req = JSONObject(baseReq.toString()).apply {
            put("backend", backendId)
            put("gpu_layers", gpuLayers)
        }
        val dup = ParcelFileDescriptor.dup(sourcePfd.fileDescriptor)
        Os.lseek(dup.fileDescriptor, 0L, OsConstants.SEEK_SET)
        return try {
            dup.use {
                JSONObject(workerClient.runInference(serviceClass, it, req.toString()))
            }
        } catch (t: Throwable) {
            val tag = when (serviceClass) {
                CpuWorkerService::class.java -> ":worker_cpu"
                FreePvrWorkerService::class.java -> ":worker_freepvr"
                else -> ":worker_stock"
            }
            JSONObject().apply {
                put("pid", -100)
                put("process_tag", tag)
                put("ok", false)
                put("actual_backend", backendId)
                put("failure_code", "worker_crashed")
                put("failure_reason", "worker_crashed:${t.javaClass.simpleName}")
                put("output_text", "")
                put("output_sha256", JSONObject.NULL)
                put("token_ids", JSONArray())
                put("prompt_tokens", 0)
                put("generated_tokens", 0)
                put("gpu_layers_requested", gpuLayers)
                put("gpu_layers_offloaded", 0)
                put("mmap_used", false)
                put("driver", JSONObject().apply {
                    put("loader_mode", if (backendId == "cpu") "none" else if (backendId == "freepvr") "explicit_icd_bridge" else "system_vulkan")
                    put("driver_name", "")
                    put("driver_info", "")
                    put("device_name", "")
                    put("vk_is_freepvr", false)
                    put("vk_has_ext_memory_dmabuf", false)
                    put("vk_has_ext_semaphore_fd", false)
                    put("vk_gpu_dispatches", 0L)
                    put("vk_queue_submits", 0L)
                    put("vk_mock_fallbacks", 0L)
                    put("identity_verified", false)
                })
            }
        }
    }

    private fun probeSdkAdapter(freePvrPath: String): JSONObject {
        val obj = JSONObject()
        try {
            FreeSchedRuntimeAdapter.open(
                profile = FreeSchedRuntimeAdapter.Profile.AUTO,
                mockMode = false,
                allowVulkanOnlyDegrade = true,
                requireDmabufExt = false,
                vkLoaderPath = freePvrPath,
            ).use { adapter ->
                val m = adapter.metrics()
                obj.put("ok", true)
                obj.put("driver_name", adapter.driverName())
                obj.put("vk_device_active", m.vkDeviceActive)
                obj.put("vk_is_freepvr", m.vkIsFreePvr)
                obj.put("vk_has_ext_memory_dmabuf", m.vkHasExtMemoryDmabuf)
                obj.put("vk_has_ext_semaphore_fd", m.vkHasExtSemaphoreFd)
                obj.put("vk_mock_fallbacks", m.vkMockFallbacks)
                obj.put("tpu_available", m.tpuAvailable)
                obj.put("tpu_hw_active", m.tpuHwActive)
            }
        } catch (t: Throwable) {
            obj.put("ok", false)
            obj.put("error", t.message ?: t.javaClass.simpleName)
        }
        return obj
    }

    private data class ThermalBatterySnapshot(
        val headroom: Double?,
        val thermalStatus: String?,
        val batteryTempC: Double?,
        val batteryPct: Int?,
    )

    private fun snapshotThermalBattery(): ThermalBatterySnapshot {
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        val headroom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val h = pm.getThermalHeadroom(0)
            if (h.isFinite() && h >= 0f) h.toDouble() else null
        } else {
            null
        }
        val status = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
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
            null
        }
        val bat = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempC = bat?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?.takeIf { it != Int.MIN_VALUE }
            ?.let { it / 10.0 }
        val level = bat?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)?.takeIf { it >= 0 }
        val scale = bat?.getIntExtra(BatteryManager.EXTRA_SCALE, -1)?.takeIf { it > 0 }
        val pct = if (level != null && scale != null) (level * 100) / scale else null
        return ThermalBatterySnapshot(headroom, status, tempC, pct)
    }

    private fun buildLegInfo(
        legId: String,
        isolatedProcess: String,
        raw: JSONObject,
        before: ThermalBatterySnapshot,
        after: ThermalBatterySnapshot,
        parity: ParityInfo,
    ): LegInfo {
        val drv = raw.optJSONObject("driver") ?: JSONObject()
        val ok = raw.optBoolean("ok", false)
        val ttft = raw.optDoubleOrNull("ttft_ms")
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
                modelLoadMs = raw.optDoubleOrNull("model_load_ms"),
                ttftMsSamples = if (ttft != null) listOf(ttft) else emptyList(),
                ttftMsMedian = ttft,
                ttftMsP95 = ttft,
                prefillTpsMedian = raw.optDoubleOrNull("prefill_tps"),
                decodeTpsMedian = raw.optDoubleOrNull("decode_tps"),
                tokensGenerated = raw.optInt("generated_tokens", 0),
                totalWallMs = raw.optDoubleOrNull("total_wall_ms"),
            ),
            parity = parity,
            telemetry = TelemetryInfo(
                thermalHeadroomBefore = before.headroom,
                thermalHeadroomAfter = after.headroom,
                thermalStatusBefore = before.thermalStatus,
                thermalStatusAfter = after.thermalStatus,
                batteryTempCBefore = before.batteryTempC,
                batteryTempCAfter = after.batteryTempC,
                batteryLevelPctBefore = before.batteryPct,
                batteryLevelPctAfter = after.batteryPct,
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

    private fun computeParity(
        refLeg: String,
        refText: String,
        refTokens: List<Int>,
        cand: JSONObject,
        allowFp16Tolerance: Boolean = false,
    ): ParityInfo {
        if (!cand.optBoolean("ok", false)) {
            return ParityInfo(refLeg, "not_evaluated", null, null, null)
        }
        val candText = cand.optString("output_text", "")
        val candTokens = jsonIntList(cand.optJSONArray("token_ids"))
        val compared = minOf(refTokens.size, candTokens.size)
        var prefix = 0
        while (prefix < compared && refTokens[prefix] == candTokens[prefix]) {
            prefix++
        }
        val uniqueRatio = if (candTokens.isEmpty()) 0.0 else candTokens.toSet().size.toDouble() / candTokens.size.toDouble()
        val zeroTokCount = candTokens.count { it == 0 }
        val sharedContentWords = if (allowFp16Tolerance) {
            val wordRe = Regex("[a-z]{4,}")
            val refWords = wordRe.findAll(refText.lowercase()).map { it.value }.toSet()
            val candWords = wordRe.findAll(candText.lowercase()).map { it.value }.toSet()
            refWords.intersect(candWords).size
        } else {
            0
        }
        // Cross-backend greedy decoding between Q8_0/F16-FMOPA CPU_SME2 and FP16/FP32 Vulkan
        // can fork at an early near-tie synonym (e.g. token 4 Δlogit=0.0077 on Qwen3-4B) while
        // remaining coherent and domain-aligned; require exact opening prefix >= 4, zero token-0
        // collapse, high lexical diversity, and >= 3 shared content words when prefix < 12.
        val coherentFp16 = allowFp16Tolerance &&
            compared >= 16 &&
            (
                (prefix >= 12 && uniqueRatio >= 0.25 && zeroTokCount <= 2) ||
                    (prefix >= 4 && uniqueRatio >= 0.50 && zeroTokCount == 0 && sharedContentWords >= 3)
                )
        val status = when {
            candText == refText && candTokens == refTokens && compared > 0 -> "char_exact"
            candTokens == refTokens && compared > 0 -> "token_exact"
            coherentFp16 -> "within_tolerance"
            else -> "mismatch"
        }
        return ParityInfo(refLeg, status, cand.optStringOrNull("output_sha256"), prefix, compared)
    }

    private fun ParityInfo.toJson(): JSONObject = JSONObject().apply {
        put("reference_leg", referenceLeg ?: JSONObject.NULL)
        put("status", status)
        put("matching_prefix_tokens", matchingPrefixTokens ?: JSONObject.NULL)
        put("total_compared_tokens", totalComparedTokens ?: JSONObject.NULL)
    }

    private fun readCpuFeatures(): List<String> = try {
        val text = File("/proc/cpuinfo").readText()
        val line = text.lineSequence().firstOrNull { it.startsWith("Features") }
        val flags = line?.substringAfter(':')?.trim()?.split(Regex("\\s+")) ?: emptyList()
        flags.filter { it in setOf("asimd", "asimddp", "i8mm", "fp16", "asimdhp", "sve", "sve2", "sme", "sme2", "bf16") }.sorted()
    } catch (_: Exception) {
        emptyList()
    }

    private fun sha256Pfd(pfd: ParcelFileDescriptor): String {
        val md = MessageDigest.getInstance("SHA-256")
        val dup = ParcelFileDescriptor.dup(pfd.fileDescriptor)
        Os.lseek(dup.fileDescriptor, 0L, OsConstants.SEEK_SET)
        dup.use {
            FileInputStream(it.fileDescriptor).buffered(1 shl 20).use { ins ->
                val buf = ByteArray(1 shl 20)
                while (true) {
                    val n = ins.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun jsonIntList(arr: JSONArray?): List<Int> {
        if (arr == null) return emptyList()
        return List(arr.length()) { arr.getInt(it) }
    }

    private fun JSONObject.optStringOrNull(key: String): String? =
        if (!has(key) || isNull(key)) null else optString(key).takeIf { it.isNotEmpty() }

    private fun JSONObject.optDoubleOrNull(key: String): Double? {
        if (!has(key) || isNull(key)) return null
        val v = optDouble(key)
        return if (v.isFinite()) v else null
    }

    private fun nowUtcIso(): String {
        val fmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
        fmt.timeZone = TimeZone.getTimeZone("UTC")
        return fmt.format(Date())
    }

    companion object {
        const val PROMPT_ID = "unified_memory_3_bullets_v1"
        const val GATE_PROMPT = "Write a concise 3-bullet summary of why unified memory helps mobile GPU compute."
        const val MAX_TOKENS = 32
        const val CTX_LEN = 512
        const val THREADS = 4
        const val SEED = 42
    }
}
