// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched

import com.freesilicon.freesched.receipt.AppInfo
import com.freesilicon.freesched.receipt.BenchReceiptV1
import com.freesilicon.freesched.receipt.DeviceInfo
import com.freesilicon.freesched.receipt.DriverInfo
import com.freesilicon.freesched.receipt.LegInfo
import com.freesilicon.freesched.receipt.ModelInfo
import com.freesilicon.freesched.receipt.ParityInfo
import com.freesilicon.freesched.receipt.PolicyInfo
import com.freesilicon.freesched.receipt.TelemetryInfo
import com.freesilicon.freesched.receipt.TimingInfo
import com.freesilicon.freesched.receipt.TpuInfo
import com.freesilicon.freesched.receipt.Validity
import com.freesilicon.freesched.receipt.WorkloadInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchReceiptV1Test {
    private fun sampleReceipt(
        driverInfo: String = "Mesa 27.0.0-devel",
        vkMockFallbacks: Long = 0L,
        energyJPerTok: Double? = null,
        energySource: String = "unvalidated_battery_manager_only",
        vkGpuDispatches: Long = 512L,
        identityVerified: Boolean = true,
    ): BenchReceiptV1 = BenchReceiptV1(
        receiptId = "11111111-2222-4333-8444-555555555555",
        generatedAtUtc = "2026-12-28T18:00:00Z",
        validity = Validity(status = "valid", reasons = emptyList(), isDiagnosticOnly = false),
        app = AppInfo(
            version = "0.1.0-phase1",
            buildType = "release",
            sdkVersion = "0.1.0",
            runtimeCommit = "7c3a2127f64eb579177cd73ac1a3d83f01a1d545",
            freepvrReleaseTag = "freepvr-android-079c657e",
            freepvrSoSha256 = "dd8bbbd48c27e1cd8fbf32eef6f47782f6f71cfed2feb806dfefa1419fe35ad6",
        ),
        device = DeviceInfo(
            model = "Pixel 11 Pro XL",
            soc = "Tensor G6",
            androidRelease = "17",
            sdkInt = 37,
            buildType = "user",
            buildFingerprintClass = BenchReceiptV1.redactFingerprintClass(
                "google",
                "pixel-11-class",
                "17",
                "user",
                "release-keys",
            ),
            ramGbClass = 16,
            ramTotalMib = 15600L,
            devicePageSizeBytes = 16384,
            artifact16kAligned = true,
            cpuFeatures = listOf("asimd", "asimddp", "i8mm"),
        ),
        model = ModelInfo(
            id = "qwen3-4b-instruct-2507-q4km",
            displayName = "Qwen3-4B-Instruct-2507 Q4_K_M",
            quantization = "Q4_K_M",
            sizeBytes = 2_497_281_120L,
            sha256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
            isReferenceModel = true,
            hashVerified = true,
            sourceKind = "saf_picker",
        ),
        workload = WorkloadInfo(
            profile = "phase1_gate",
            promptId = "unified_memory_3_bullets_v1",
            promptTokens = 20,
            maxTokens = 32,
            contextLength = 512,
            threads = 4,
            seed = 42,
            temperature = 0.0,
            topK = 1,
            topP = 1.0,
            reps = 1,
            warmupReps = 0,
        ),
        policy = PolicyInfo(
            requestedMode = "compare_all",
            autoSelectedBackend = "cpu",
            autoReason = "cpu_default_measured_fastest_v0_1",
            promotionTableVersion = "0.1.0",
        ),
        tpu = TpuInfo(directTransportStatus = "eacces_unrooted"),
        legs = listOf(
            LegInfo(
                legId = "freepvr",
                actualBackend = "freepvr",
                status = "ok",
                failureReason = null,
                isolatedProcess = ":worker_freepvr",
                gpuLayersRequested = 999,
                gpuLayersOffloaded = 37,
                driver = DriverInfo(
                    loaderMode = "explicit_icd_bridge",
                    driverName = "FreePVR",
                    driverInfo = driverInfo,
                    deviceName = "PowerVR CXTP-48-1536",
                    vendorId = "0x1010",
                    deviceId = "0x71244812",
                    vulkanApiVersion = "1.4.368",
                    driverVersion = "0x6863063",
                    vkIsFreePvr = true,
                    vkHasExtMemoryDmabuf = true,
                    vkHasExtSemaphoreFd = true,
                    vkGpuDispatches = vkGpuDispatches,
                    vkQueueSubmits = 32L,
                    vkMockFallbacks = vkMockFallbacks,
                    identityVerified = identityVerified,
                ),
                timing = TimingInfo(
                    modelLoadMs = 2000.0,
                    ttftMsSamples = listOf(5000.0),
                    ttftMsMedian = 5000.0,
                    ttftMsP95 = 5000.0,
                    prefillTpsMedian = 4.0,
                    decodeTpsMedian = 2.8,
                    tokensGenerated = 32,
                    totalWallMs = 16000.0,
                ),
                parity = ParityInfo(
                    referenceLeg = "cpu",
                    status = "char_exact",
                    outputSha256 = "a".repeat(64),
                    matchingPrefixTokens = 32,
                    totalComparedTokens = 32,
                ),
                telemetry = TelemetryInfo(
                    thermalHeadroomBefore = 0.45,
                    thermalHeadroomAfter = 0.49,
                    thermalStatusBefore = "NONE",
                    thermalStatusAfter = "NONE",
                    batteryTempCBefore = 27.0,
                    batteryTempCAfter = 27.5,
                    batteryLevelPctBefore = 80,
                    batteryLevelPctAfter = 80,
                    energyJPerTok = energyJPerTok,
                    energyMeasurementSource = energySource,
                    energyUnvalidatedReason = "battery_manager_only",
                ),
                fallbackEvents = emptyList(),
            ),
        ),
    )

    @Test
    fun validReceiptSerializesAndPassesValidation() {
        val r = sampleReceipt()
        assertEquals(emptyList<String>(), BenchReceiptV1.validate(r))
        val json = r.toJson()
        assertTrue(json.contains("\"schema\": \"freesched.bench.v1\""))
        assertTrue(json.contains("\"energy_j_per_tok\": null"))
    }

    @Test
    fun rejectsPathsInReceipt() {
        val r = sampleReceipt(driverInfo = "/sdcard/Download/libvulkan.so")
        assertTrue(BenchReceiptV1.validate(r).any { it.contains("redaction violation") })
    }

    @Test
    fun rejectsMockFallbackAndUnvalidatedEnergyAndZeroDispatches() {
        val r1 = sampleReceipt(vkMockFallbacks = 1L)
        assertTrue(BenchReceiptV1.validate(r1).any { it.contains("vk_mock_fallbacks") })

        val r2 = sampleReceipt(energyJPerTok = 0.5)
        assertTrue(BenchReceiptV1.validate(r2).any { it.contains("energy_j_per_tok") })

        val r3 = sampleReceipt(vkGpuDispatches = 0L)
        assertTrue(BenchReceiptV1.validate(r3).any { it.contains("vk_gpu_dispatches") })

        val r4 = sampleReceipt(identityVerified = false)
        assertTrue(BenchReceiptV1.validate(r4).any { it.contains("identity_verified") })
    }

    @Test
    fun proofProfileRequiresWarmupAndFiveMeasuredReps() {
        val base = sampleReceipt()
        val validProofLeg = base.legs.first().copy(
            timing = base.legs.first().timing.copy(
                ttftMsSamples = listOf(5000.0, 5010.0, 4990.0, 5005.0, 4995.0),
            ),
        )
        val validProof = base.copy(
            workload = base.workload.copy(profile = "proof", reps = 5, warmupReps = 1),
            legs = listOf(validProofLeg),
        )
        assertEquals(emptyList<String>(), BenchReceiptV1.validate(validProof))

        val legacyProofLeg = base.legs.first().copy(
            timing = base.legs.first().timing.copy(
                ttftMsSamples = listOf(5000.0, 5010.0, 4990.0),
            ),
        )
        val legacyProof = base.copy(
            workload = base.workload.copy(profile = "proof", reps = 3, warmupReps = 0),
            legs = listOf(legacyProofLeg),
        )
        assertTrue(
            BenchReceiptV1.validate(legacyProof)
                .any { it.contains("warmup_reps >= 1 and reps >= 5") },
        )
    }

    @Test
    fun rejectsFrozenSchemaStructuralViolations() {
        val base = sampleReceipt()
        assertTrue(
            BenchReceiptV1.validate(base.copy(schemaVersion = "garbage"))
                .any { it.contains("schema_version") },
        )
        assertTrue(
            BenchReceiptV1.validate(base.copy(receiptId = "not-a-uuid"))
                .any { it.contains("receipt_id") },
        )
        assertTrue(
            BenchReceiptV1.validate(base.copy(generatedAtUtc = "2026-12-28"))
                .any { it.contains("generated_at_utc") },
        )
        assertTrue(
            BenchReceiptV1.validate(base.copy(workload = base.workload.copy(contextLength = -1)))
                .any { it.contains("workload.context_length") },
        )
        assertTrue(
            BenchReceiptV1.validate(base.copy(workload = base.workload.copy(topP = 1.5)))
                .any { it.contains("workload.top_p") },
        )
        assertTrue(
            BenchReceiptV1.validate(base.copy(device = base.device.copy(sdkInt = 28, devicePageSizeBytes = 1024)))
                .let { errs -> errs.any { it.contains("device.sdk_int") } && errs.any { it.contains("device.device_page_size_bytes") } },
        )
        assertTrue(
            BenchReceiptV1.validate(base.copy(model = base.model.copy(sha256 = "short", sizeBytes = 0)))
                .let { errs -> errs.any { it.contains("model.sha256") } && errs.any { it.contains("model.size_bytes") } },
        )
        val badLeg = base.legs.first().copy(
            telemetry = base.legs.first().telemetry.copy(batteryLevelPctAfter = 101),
        )
        assertTrue(
            BenchReceiptV1.validate(base.copy(legs = listOf(badLeg)))
                .any { it.contains("battery_level_pct_after") },
        )
    }
}
