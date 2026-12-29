// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.receipt

import java.util.Locale

data class Validity(
    val status: String,
    val reasons: List<String>,
    val isDiagnosticOnly: Boolean,
)

data class AppInfo(
    val name: String = "FreeSched Workbench",
    val version: String,
    val buildType: String,
    val sdkVersion: String,
    val runtimeName: String = "llama.cpp",
    val runtimeCommit: String,
    val freepvrReleaseTag: String?,
    val freepvrSoSha256: String?,
)

data class DeviceInfo(
    val model: String,
    val soc: String,
    val abi: String = "arm64-v8a",
    val androidRelease: String,
    val sdkInt: Int,
    val buildType: String,
    val buildFingerprintClass: String,
    val ramGbClass: Int,
    val ramTotalMib: Long,
    val devicePageSizeBytes: Int,
    val artifact16kAligned: Boolean,
    val privilegeState: String = "unrooted_app",
    val cpuFeatures: List<String>,
)

data class ModelInfo(
    val id: String,
    val displayName: String,
    val quantization: String,
    val sizeBytes: Long,
    val sha256: String,
    val isReferenceModel: Boolean,
    val hashVerified: Boolean,
    val sourceKind: String,
)

data class WorkloadInfo(
    val profile: String,
    val promptId: String,
    val promptTokens: Int,
    val maxTokens: Int,
    val contextLength: Int,
    val threads: Int,
    val seed: Int,
    val temperature: Double,
    val topK: Int,
    val topP: Double,
    val reps: Int,
    val warmupReps: Int,
)

data class PolicyInfo(
    val requestedMode: String,
    val autoSelectedBackend: String?,
    val autoReason: String?,
    val promotionTableVersion: String,
)

data class TpuInfo(
    val directTransportStatus: String,
    val southboundStatus: String = "disabled_default",
)

data class DriverInfo(
    val loaderMode: String,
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
    val vkGpuDispatches: Long,
    val vkQueueSubmits: Long,
    val vkMockFallbacks: Long,
    val identityVerified: Boolean,
)

data class TimingInfo(
    val modelLoadMs: Double?,
    val ttftMsSamples: List<Double>,
    val ttftMsMedian: Double?,
    val ttftMsP95: Double?,
    val prefillTpsMedian: Double?,
    val decodeTpsMedian: Double?,
    val tokensGenerated: Int,
    val totalWallMs: Double?,
)

data class ParityInfo(
    val referenceLeg: String?,
    val status: String,
    val outputSha256: String?,
    val matchingPrefixTokens: Int?,
    val totalComparedTokens: Int?,
)

data class TelemetryInfo(
    val thermalHeadroomBefore: Double?,
    val thermalHeadroomAfter: Double?,
    val thermalStatusBefore: String?,
    val thermalStatusAfter: String?,
    val batteryTempCBefore: Double?,
    val batteryTempCAfter: Double?,
    val batteryLevelPctBefore: Int?,
    val batteryLevelPctAfter: Int?,
    val energyJPerTok: Double?,
    val energyMeasurementSource: String,
    val energyUnvalidatedReason: String?,
)

data class FallbackEvent(
    val code: String,
    val detail: String,
)

data class LegInfo(
    val legId: String,
    val actualBackend: String,
    val status: String,
    val failureReason: String?,
    val isolatedProcess: String,
    val gpuLayersRequested: Int,
    val gpuLayersOffloaded: Int,
    val driver: DriverInfo,
    val timing: TimingInfo,
    val parity: ParityInfo,
    val telemetry: TelemetryInfo,
    val fallbackEvents: List<FallbackEvent>,
)

data class RedactionInfo(
    val piiExcluded: Boolean = true,
    val excludedFields: List<String> = DEFAULT_EXCLUDED_FIELDS,
) {
    companion object {
        val DEFAULT_EXCLUDED_FIELDS = listOf(
            "device_serial",
            "android_id",
            "imei",
            "user_paths",
            "conversation_text",
            "raw_prompt_text",
        )
    }
}

data class BenchReceiptV1(
    val schema: String = SCHEMA_ID,
    val schemaVersion: String = SCHEMA_VERSION,
    val receiptId: String,
    val generatedAtUtc: String,
    val validity: Validity,
    val app: AppInfo,
    val device: DeviceInfo,
    val model: ModelInfo,
    val workload: WorkloadInfo,
    val policy: PolicyInfo,
    val tpu: TpuInfo,
    val legs: List<LegInfo>,
    val redaction: RedactionInfo = RedactionInfo(),
) {
    fun toJson(indent: Int = 2): String {
        val w = JsonWriter(indent)
        w.obj {
            w.field("schema", schema)
            w.field("schema_version", schemaVersion)
            w.field("receipt_id", receiptId)
            w.field("generated_at_utc", generatedAtUtc)
            w.fieldObj("validity") {
                w.field("status", validity.status)
                w.fieldStrList("reasons", validity.reasons)
                w.field("is_diagnostic_only", validity.isDiagnosticOnly)
            }
            w.fieldObj("app") {
                w.field("name", app.name)
                w.field("version", app.version)
                w.field("build_type", app.buildType)
                w.field("sdk_version", app.sdkVersion)
                w.field("runtime_name", app.runtimeName)
                w.field("runtime_commit", app.runtimeCommit)
                w.fieldNullable("freepvr_release_tag", app.freepvrReleaseTag)
                w.fieldNullable("freepvr_so_sha256", app.freepvrSoSha256)
            }
            w.fieldObj("device") {
                w.field("model", device.model)
                w.field("soc", device.soc)
                w.field("abi", device.abi)
                w.field("android_release", device.androidRelease)
                w.field("sdk_int", device.sdkInt)
                w.field("build_type", device.buildType)
                w.field("build_fingerprint_class", device.buildFingerprintClass)
                w.field("ram_gb_class", device.ramGbClass)
                w.field("ram_total_mib", device.ramTotalMib)
                w.field("device_page_size_bytes", device.devicePageSizeBytes)
                w.field("artifact_16k_aligned", device.artifact16kAligned)
                w.field("privilege_state", device.privilegeState)
                w.fieldStrList("cpu_features", device.cpuFeatures)
            }
            w.fieldObj("model") {
                w.field("id", model.id)
                w.field("display_name", model.displayName)
                w.field("quantization", model.quantization)
                w.field("size_bytes", model.sizeBytes)
                w.field("sha256", model.sha256)
                w.field("is_reference_model", model.isReferenceModel)
                w.field("hash_verified", model.hashVerified)
                w.field("source_kind", model.sourceKind)
            }
            w.fieldObj("workload") {
                w.field("profile", workload.profile)
                w.field("prompt_id", workload.promptId)
                w.field("prompt_tokens", workload.promptTokens)
                w.field("max_tokens", workload.maxTokens)
                w.field("context_length", workload.contextLength)
                w.field("threads", workload.threads)
                w.field("seed", workload.seed)
                w.field("temperature", workload.temperature)
                w.field("top_k", workload.topK)
                w.field("top_p", workload.topP)
                w.field("reps", workload.reps)
                w.field("warmup_reps", workload.warmupReps)
            }
            w.fieldObj("policy") {
                w.field("requested_mode", policy.requestedMode)
                w.fieldNullable("auto_selected_backend", policy.autoSelectedBackend)
                w.fieldNullable("auto_reason", policy.autoReason)
                w.field("promotion_table_version", policy.promotionTableVersion)
            }
            w.fieldObj("tpu") {
                w.field("direct_transport_status", tpu.directTransportStatus)
                w.field("southbound_status", tpu.southboundStatus)
            }
            w.fieldArray("legs") {
                for (leg in legs) {
                    w.arrayObj {
                        w.field("leg_id", leg.legId)
                        w.field("actual_backend", leg.actualBackend)
                        w.field("status", leg.status)
                        w.fieldNullable("failure_reason", leg.failureReason)
                        w.field("isolated_process", leg.isolatedProcess)
                        w.field("gpu_layers_requested", leg.gpuLayersRequested)
                        w.field("gpu_layers_offloaded", leg.gpuLayersOffloaded)
                        w.fieldObj("driver") {
                            w.field("loader_mode", leg.driver.loaderMode)
                            w.field("driver_name", leg.driver.driverName)
                            w.field("driver_info", leg.driver.driverInfo)
                            w.field("device_name", leg.driver.deviceName)
                            w.fieldNullable("vendor_id", leg.driver.vendorId)
                            w.fieldNullable("device_id", leg.driver.deviceId)
                            w.fieldNullable("vulkan_api_version", leg.driver.vulkanApiVersion)
                            w.fieldNullable("driver_version", leg.driver.driverVersion)
                            w.field("vk_is_freepvr", leg.driver.vkIsFreePvr)
                            w.field("vk_has_ext_memory_dmabuf", leg.driver.vkHasExtMemoryDmabuf)
                            w.field("vk_has_ext_semaphore_fd", leg.driver.vkHasExtSemaphoreFd)
                            w.field("vk_gpu_dispatches", leg.driver.vkGpuDispatches)
                            w.field("vk_queue_submits", leg.driver.vkQueueSubmits)
                            w.field("vk_mock_fallbacks", leg.driver.vkMockFallbacks)
                            w.field("identity_verified", leg.driver.identityVerified)
                        }
                        w.fieldObj("timing") {
                            w.fieldNullableDouble("model_load_ms", leg.timing.modelLoadMs)
                            w.fieldDoubleList("ttft_ms_samples", leg.timing.ttftMsSamples)
                            w.fieldNullableDouble("ttft_ms_median", leg.timing.ttftMsMedian)
                            w.fieldNullableDouble("ttft_ms_p95", leg.timing.ttftMsP95)
                            w.fieldNullableDouble("prefill_tps_median", leg.timing.prefillTpsMedian)
                            w.fieldNullableDouble("decode_tps_median", leg.timing.decodeTpsMedian)
                            w.field("tokens_generated", leg.timing.tokensGenerated)
                            w.fieldNullableDouble("total_wall_ms", leg.timing.totalWallMs)
                        }
                        w.fieldObj("parity") {
                            w.fieldNullable("reference_leg", leg.parity.referenceLeg)
                            w.field("status", leg.parity.status)
                            w.fieldNullable("output_sha256", leg.parity.outputSha256)
                            w.fieldNullableInt("matching_prefix_tokens", leg.parity.matchingPrefixTokens)
                            w.fieldNullableInt("total_compared_tokens", leg.parity.totalComparedTokens)
                        }
                        w.fieldObj("telemetry") {
                            w.fieldNullableDouble("thermal_headroom_before", leg.telemetry.thermalHeadroomBefore)
                            w.fieldNullableDouble("thermal_headroom_after", leg.telemetry.thermalHeadroomAfter)
                            w.fieldNullable("thermal_status_before", leg.telemetry.thermalStatusBefore)
                            w.fieldNullable("thermal_status_after", leg.telemetry.thermalStatusAfter)
                            w.fieldNullableDouble("battery_temp_c_before", leg.telemetry.batteryTempCBefore)
                            w.fieldNullableDouble("battery_temp_c_after", leg.telemetry.batteryTempCAfter)
                            w.fieldNullableInt("battery_level_pct_before", leg.telemetry.batteryLevelPctBefore)
                            w.fieldNullableInt("battery_level_pct_after", leg.telemetry.batteryLevelPctAfter)
                            w.fieldNullableDouble("energy_j_per_tok", leg.telemetry.energyJPerTok)
                            w.field("energy_measurement_source", leg.telemetry.energyMeasurementSource)
                            w.fieldNullable("energy_unvalidated_reason", leg.telemetry.energyUnvalidatedReason)
                        }
                        w.fieldArray("fallback_events") {
                            for (ev in leg.fallbackEvents) {
                                w.arrayObj {
                                    w.field("code", ev.code)
                                    w.field("detail", ev.detail)
                                }
                            }
                        }
                    }
                }
            }
            w.fieldObj("redaction") {
                w.field("pii_excluded", redaction.piiExcluded)
                w.fieldStrList("excluded_fields", redaction.excludedFields)
            }
        }
        return w.toString()
    }

    companion object {
        const val SCHEMA_ID = "freesched.bench.v1"
        const val SCHEMA_VERSION = "1.0.0"

        private val FORBIDDEN_PATH_PATTERNS = listOf(
            Regex("/" + "Users/"),
            Regex("/" + "home/"),
            Regex("/sdcard/"),
            Regex("/storage/emulated/"),
            Regex("/" + "data/local/tmp/"),
            Regex("content://"),
        )

        /**
         * Converts a full Android Build.FINGERPRINT into a redacted device-class fingerprint
         * without retaining exact build increment/host tags.
         */
        fun redactFingerprintClass(
            brand: String,
            productOrModel: String,
            androidRelease: String,
            buildType: String,
            buildTags: String,
        ): String {
            val cleanBrand = brand.lowercase(Locale.ROOT).replace(Regex("[^a-z0-9_-]"), "-")
            val cleanModel = productOrModel.lowercase(Locale.ROOT).replace(Regex("[^a-z0-9_-]"), "-")
            val cleanRel = androidRelease.replace(Regex("[^0-9.]"), "")
            val cleanType = buildType.lowercase(Locale.ROOT).replace(Regex("[^a-z0-9_-]"), "")
            val cleanTags = buildTags.lowercase(Locale.ROOT).replace(Regex("[^a-z0-9_-]"), "")
            return "$cleanBrand/$cleanModel/$cleanRel/$cleanType/$cleanTags"
        }

        private val SEMVER_RE = Regex("^[0-9]+\\.[0-9]+\\.[0-9]+$")
        private val UUID_V4_RE = Regex("^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
        private val UTC_ISO_RE = Regex("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
        private val HEX_COMMIT_RE = Regex("^[0-9a-f]{7,40}$")
        private val SHA256_RE = Regex("^[0-9a-f]{64}$")

        private val VALIDITY_STATUSES = setOf("valid", "invalid", "partial")
        private val APP_BUILD_TYPES = setOf("release", "debug", "release_candidate")
        private val PRIVILEGE_STATES = setOf("unrooted_app", "other")
        private val MODEL_SOURCE_KINDS = setOf("saf_picker", "app_private_test")
        private val WORKLOAD_PROFILES = setOf("quick", "proof", "phase1_gate")
        private val POLICY_MODES = setOf("auto", "cpu", "stock_vulkan", "freepvr", "compare_all")
        private val BACKENDS = setOf("cpu", "stock_vulkan", "freepvr")
        private val LEG_IDS = setOf("cpu", "stock_vulkan", "freepvr", "auto")
        private val LEG_STATUSES = setOf("ok", "failed", "unsupported", "skipped")
        private val LOADER_MODES = setOf("none", "system_vulkan", "explicit_icd_bridge")
        private val PARITY_STATUSES = setOf(
            "reference",
            "char_exact",
            "token_exact",
            "within_tolerance",
            "mismatch",
            "not_evaluated",
        )
        private val ENERGY_SOURCES = setOf(
            "unvalidated_battery_manager_only",
            "validated_power_rail",
            "unavailable",
        )
        private val TPU_DIRECT_STATUSES = setOf("eacces_unrooted", "absent", "available")
        private val TPU_SOUTHBOUND_STATUSES = setOf(
            "disabled_default",
            "library_present_inactive",
            "initialized",
            "executing",
        )

        fun validate(receipt: BenchReceiptV1): List<String> {
            val errors = mutableListOf<String>()

            // Top-level structural constraints matching schemas/freesched.bench.v1.schema.json
            if (receipt.schema != SCHEMA_ID) errors += "schema must be $SCHEMA_ID"
            if (!SEMVER_RE.matches(receipt.schemaVersion)) {
                errors += "schema_version must match semver X.Y.Z"
            }
            if (!UUID_V4_RE.matches(receipt.receiptId)) {
                errors += "receipt_id must be a lowercase UUIDv4"
            }
            if (!UTC_ISO_RE.matches(receipt.generatedAtUtc)) {
                errors += "generated_at_utc must match YYYY-MM-DDTHH:MM:SSZ"
            }

            // validity
            if (receipt.validity.status !in VALIDITY_STATUSES) {
                errors += "validity.status invalid: ${receipt.validity.status}"
            }
            receipt.validity.reasons.forEachIndexed { i, r ->
                if (r.isEmpty()) errors += "validity.reasons[$i] must be non-empty"
            }

            // app
            if (receipt.app.name != "FreeSched Workbench") {
                errors += "app.name must be FreeSched Workbench"
            }
            if (receipt.app.version.isEmpty()) errors += "app.version must be non-empty"
            if (receipt.app.buildType !in APP_BUILD_TYPES) {
                errors += "app.build_type invalid: ${receipt.app.buildType}"
            }
            if (receipt.app.sdkVersion.isEmpty()) errors += "app.sdk_version must be non-empty"
            if (receipt.app.runtimeName != "llama.cpp") {
                errors += "app.runtime_name must be llama.cpp"
            }
            if (!HEX_COMMIT_RE.matches(receipt.app.runtimeCommit)) {
                errors += "app.runtime_commit must be 7-40 lowercase hex chars"
            }
            if (receipt.app.freepvrReleaseTag != null && receipt.app.freepvrReleaseTag.isEmpty()) {
                errors += "app.freepvr_release_tag must be null or non-empty"
            }
            if (receipt.app.freepvrSoSha256 != null && !SHA256_RE.matches(receipt.app.freepvrSoSha256)) {
                errors += "app.freepvr_so_sha256 must be 64 lowercase hex chars"
            }

            // device
            if (receipt.device.model.isEmpty()) errors += "device.model must be non-empty"
            if (receipt.device.soc.isEmpty()) errors += "device.soc must be non-empty"
            if (receipt.device.abi != "arm64-v8a") errors += "device.abi must be arm64-v8a"
            if (receipt.device.androidRelease.isEmpty()) {
                errors += "device.android_release must be non-empty"
            }
            if (receipt.device.sdkInt < 29) errors += "device.sdk_int must be >= 29"
            if (receipt.device.buildType.isEmpty()) errors += "device.build_type must be non-empty"
            if (receipt.device.buildFingerprintClass.isEmpty()) {
                errors += "device.build_fingerprint_class must be non-empty"
            }
            if (receipt.device.ramGbClass < 1) errors += "device.ram_gb_class must be >= 1"
            if (receipt.device.ramTotalMib < 1L) errors += "device.ram_total_mib must be >= 1"
            if (receipt.device.devicePageSizeBytes < 4096) {
                errors += "device.device_page_size_bytes must be >= 4096"
            }
            if (receipt.device.privilegeState !in PRIVILEGE_STATES) {
                errors += "device.privilege_state invalid: ${receipt.device.privilegeState}"
            }
            receipt.device.cpuFeatures.forEachIndexed { i, f ->
                if (f.isEmpty()) errors += "device.cpu_features[$i] must be non-empty"
            }

            // model
            if (receipt.model.id.isEmpty()) errors += "model.id must be non-empty"
            if (receipt.model.displayName.isEmpty()) errors += "model.display_name must be non-empty"
            if (receipt.model.quantization.isEmpty()) errors += "model.quantization must be non-empty"
            if (receipt.model.sizeBytes < 1L) errors += "model.size_bytes must be >= 1"
            if (!SHA256_RE.matches(receipt.model.sha256)) {
                errors += "model.sha256 must be 64 lowercase hex chars"
            }
            if (receipt.model.sourceKind !in MODEL_SOURCE_KINDS) {
                errors += "model.source_kind invalid: ${receipt.model.sourceKind}"
            }

            // workload
            if (receipt.workload.profile !in WORKLOAD_PROFILES) {
                errors += "workload.profile invalid: ${receipt.workload.profile}"
            }
            if (receipt.workload.promptId.isEmpty()) errors += "workload.prompt_id must be non-empty"
            if (receipt.workload.promptTokens < 0) errors += "workload.prompt_tokens must be >= 0"
            if (receipt.workload.maxTokens < 1) errors += "workload.max_tokens must be >= 1"
            if (receipt.workload.contextLength < 1) errors += "workload.context_length must be >= 1"
            if (receipt.workload.threads < 1) errors += "workload.threads must be >= 1"
            if (!receipt.workload.temperature.isFinite() || receipt.workload.temperature < 0.0) {
                errors += "workload.temperature must be finite and >= 0"
            }
            if (receipt.workload.topK < 0) errors += "workload.top_k must be >= 0"
            if (!receipt.workload.topP.isFinite() || receipt.workload.topP < 0.0 || receipt.workload.topP > 1.0) {
                errors += "workload.top_p must be finite in [0, 1]"
            }
            if (receipt.workload.reps < 1) errors += "workload.reps must be >= 1"
            if (receipt.workload.warmupReps < 0) errors += "workload.warmup_reps must be >= 0"

            // policy
            if (receipt.policy.requestedMode !in POLICY_MODES) {
                errors += "policy.requested_mode invalid: ${receipt.policy.requestedMode}"
            }
            if (receipt.policy.autoSelectedBackend != null && receipt.policy.autoSelectedBackend !in BACKENDS) {
                errors += "policy.auto_selected_backend invalid: ${receipt.policy.autoSelectedBackend}"
            }
            if (receipt.policy.promotionTableVersion.isEmpty()) {
                errors += "policy.promotion_table_version must be non-empty"
            }

            // tpu
            if (receipt.tpu.directTransportStatus !in TPU_DIRECT_STATUSES) {
                errors += "tpu.direct_transport_status invalid: ${receipt.tpu.directTransportStatus}"
            }
            if (receipt.tpu.southboundStatus !in TPU_SOUTHBOUND_STATUSES) {
                errors += "tpu.southbound_status invalid: ${receipt.tpu.southboundStatus}"
            }

            // redaction
            if (!receipt.redaction.piiExcluded) errors += "redaction.pii_excluded must be true"
            receipt.redaction.excludedFields.forEachIndexed { i, f ->
                if (f.isEmpty()) errors += "redaction.excluded_fields[$i] must be non-empty"
            }

            // legs
            if (receipt.legs.isEmpty()) errors += "legs must be non-empty"

            fun checkNonNegDouble(v: Double?, label: String) {
                if (v != null && (!v.isFinite() || v < 0.0)) {
                    errors += "$label must be finite and >= 0"
                }
            }

            receipt.legs.forEachIndexed { idx, leg ->
                if (leg.legId !in LEG_IDS) errors += "legs[$idx].leg_id invalid: ${leg.legId}"
                if (leg.actualBackend !in BACKENDS) {
                    errors += "legs[$idx].actual_backend invalid: ${leg.actualBackend}"
                }
                if (leg.status !in LEG_STATUSES) errors += "legs[$idx].status invalid: ${leg.status}"
                if (leg.isolatedProcess.isEmpty()) {
                    errors += "legs[$idx].isolated_process must be non-empty"
                }
                if (leg.gpuLayersRequested < 0) errors += "legs[$idx].gpu_layers_requested must be >= 0"
                if (leg.gpuLayersOffloaded < 0) errors += "legs[$idx].gpu_layers_offloaded must be >= 0"

                if (leg.driver.loaderMode !in LOADER_MODES) {
                    errors += "legs[$idx].driver.loader_mode invalid: ${leg.driver.loaderMode}"
                }
                if (leg.driver.vkGpuDispatches < 0L) errors += "legs[$idx].driver.vk_gpu_dispatches must be >= 0"
                if (leg.driver.vkQueueSubmits < 0L) errors += "legs[$idx].driver.vk_queue_submits must be >= 0"
                if (leg.driver.vkMockFallbacks < 0L) errors += "legs[$idx].driver.vk_mock_fallbacks must be >= 0"

                checkNonNegDouble(leg.timing.modelLoadMs, "legs[$idx].timing.model_load_ms")
                leg.timing.ttftMsSamples.forEachIndexed { sIdx, v ->
                    checkNonNegDouble(v, "legs[$idx].timing.ttft_ms_samples[$sIdx]")
                }
                checkNonNegDouble(leg.timing.ttftMsMedian, "legs[$idx].timing.ttft_ms_median")
                checkNonNegDouble(leg.timing.ttftMsP95, "legs[$idx].timing.ttft_ms_p95")
                checkNonNegDouble(leg.timing.prefillTpsMedian, "legs[$idx].timing.prefill_tps_median")
                checkNonNegDouble(leg.timing.decodeTpsMedian, "legs[$idx].timing.decode_tps_median")
                if (leg.timing.tokensGenerated < 0) errors += "legs[$idx].timing.tokens_generated must be >= 0"
                checkNonNegDouble(leg.timing.totalWallMs, "legs[$idx].timing.total_wall_ms")

                if (leg.parity.status !in PARITY_STATUSES) {
                    errors += "legs[$idx].parity.status invalid: ${leg.parity.status}"
                }
                if (leg.parity.outputSha256 != null && !SHA256_RE.matches(leg.parity.outputSha256)) {
                    errors += "legs[$idx].parity.output_sha256 must be 64 lowercase hex chars"
                }
                if (leg.parity.matchingPrefixTokens != null && leg.parity.matchingPrefixTokens < 0) {
                    errors += "legs[$idx].parity.matching_prefix_tokens must be >= 0"
                }
                if (leg.parity.totalComparedTokens != null && leg.parity.totalComparedTokens < 0) {
                    errors += "legs[$idx].parity.total_compared_tokens must be >= 0"
                }
                if (leg.parity.matchingPrefixTokens != null &&
                    leg.parity.totalComparedTokens != null &&
                    leg.parity.matchingPrefixTokens > leg.parity.totalComparedTokens
                ) {
                    errors += "legs[$idx].parity.matching_prefix_tokens must be <= total_compared_tokens"
                }

                checkNonNegDouble(leg.telemetry.thermalHeadroomBefore, "legs[$idx].telemetry.thermal_headroom_before")
                checkNonNegDouble(leg.telemetry.thermalHeadroomAfter, "legs[$idx].telemetry.thermal_headroom_after")
                if (leg.telemetry.batteryTempCBefore != null && !leg.telemetry.batteryTempCBefore.isFinite()) {
                    errors += "legs[$idx].telemetry.battery_temp_c_before must be finite"
                }
                if (leg.telemetry.batteryTempCAfter != null && !leg.telemetry.batteryTempCAfter.isFinite()) {
                    errors += "legs[$idx].telemetry.battery_temp_c_after must be finite"
                }
                if (leg.telemetry.batteryLevelPctBefore != null && leg.telemetry.batteryLevelPctBefore !in 0..100) {
                    errors += "legs[$idx].telemetry.battery_level_pct_before must be in 0..100"
                }
                if (leg.telemetry.batteryLevelPctAfter != null && leg.telemetry.batteryLevelPctAfter !in 0..100) {
                    errors += "legs[$idx].telemetry.battery_level_pct_after must be in 0..100"
                }
                checkNonNegDouble(leg.telemetry.energyJPerTok, "legs[$idx].telemetry.energy_j_per_tok")
                if (leg.telemetry.energyMeasurementSource !in ENERGY_SOURCES) {
                    errors += "legs[$idx].telemetry.energy_measurement_source invalid: ${leg.telemetry.energyMeasurementSource}"
                }

                leg.fallbackEvents.forEachIndexed { fIdx, ev ->
                    if (ev.code.isEmpty()) errors += "legs[$idx].fallback_events[$fIdx].code must be non-empty"
                }

                if (leg.telemetry.energyJPerTok != null &&
                    leg.telemetry.energyMeasurementSource != "validated_power_rail"
                ) {
                    errors += "legs[$idx].telemetry.energy_j_per_tok must be null unless validated_power_rail"
                }
                if (receipt.validity.status == "valid") {
                    if (!receipt.model.hashVerified) {
                        errors += "model.hash_verified must be true in valid receipt"
                    }
                    if (receipt.workload.profile == "proof" &&
                        (receipt.workload.warmupReps < 1 || receipt.workload.reps < 5)
                    ) {
                        errors += "workload.profile=proof valid receipt requires warmup_reps >= 1 and reps >= 5"
                    }
                    if (leg.timing.ttftMsSamples.size != receipt.workload.reps) {
                        errors += "legs[$idx].timing.ttft_ms_samples length must equal workload.reps in valid receipt"
                    }
                    if (leg.status != "ok") errors += "legs[$idx].status must be ok in valid receipt"
                    if (leg.driver.vkMockFallbacks > 0L) {
                        errors += "legs[$idx].driver.vk_mock_fallbacks must be 0 in valid receipt"
                    }
                    if (!leg.driver.identityVerified) {
                        errors += "legs[$idx].driver.identity_verified must be true in valid receipt"
                    }
                    if (leg.actualBackend in setOf("stock_vulkan", "freepvr") &&
                        leg.driver.vkGpuDispatches <= 0L
                    ) {
                        errors += "legs[$idx].driver.vk_gpu_dispatches must be > 0 on GPU leg"
                    }
                    if (leg.actualBackend == "freepvr" && !leg.driver.vkIsFreePvr) {
                        errors += "legs[$idx].driver.vk_is_freepvr must be true on freepvr leg"
                    }
                    if (leg.actualBackend == "stock_vulkan" && leg.driver.vkIsFreePvr) {
                        errors += "legs[$idx].driver.vk_is_freepvr must be false on stock_vulkan leg"
                    }
                }
            }

            if (errors.none { it.contains("must be finite") }) {
                val serialized = receipt.toJson(0)
                for (pat in FORBIDDEN_PATH_PATTERNS) {
                    if (pat.containsMatchIn(serialized)) {
                        errors += "redaction violation: matched ${pat.pattern}"
                    }
                }
            }

            return errors
        }
    }
}

private class JsonWriter(private val indent: Int) {
    private val sb = StringBuilder()
    private var depth = 0
    private val needCommaStack = ArrayDeque<Boolean>()

    fun obj(block: () -> Unit) {
        sb.append('{')
        depth++
        needCommaStack.addLast(false)
        block()
        val hadItems = needCommaStack.removeLast()
        depth--
        if (hadItems && indent > 0) {
            sb.append('\n')
            appendIndent()
        }
        sb.append('}')
    }

    fun fieldObj(name: String, block: () -> Unit) {
        key(name)
        obj(block)
    }

    fun fieldArray(name: String, block: () -> Unit) {
        key(name)
        sb.append('[')
        depth++
        needCommaStack.addLast(false)
        block()
        val hadItems = needCommaStack.removeLast()
        depth--
        if (hadItems && indent > 0) {
            sb.append('\n')
            appendIndent()
        }
        sb.append(']')
    }

    fun arrayObj(block: () -> Unit) {
        beforeElement()
        obj(block)
    }

    fun field(name: String, value: String) {
        key(name)
        appendString(value)
    }

    fun fieldNullable(name: String, value: String?) {
        key(name)
        if (value == null) sb.append("null") else appendString(value)
    }

    fun field(name: String, value: Int) {
        key(name)
        sb.append(value)
    }

    fun fieldNullableInt(name: String, value: Int?) {
        key(name)
        if (value == null) sb.append("null") else sb.append(value)
    }

    fun field(name: String, value: Long) {
        key(name)
        sb.append(value)
    }

    fun field(name: String, value: Double) {
        key(name)
        appendDouble(value)
    }

    fun fieldNullableDouble(name: String, value: Double?) {
        key(name)
        if (value == null) sb.append("null") else appendDouble(value)
    }

    fun field(name: String, value: Boolean) {
        key(name)
        sb.append(if (value) "true" else "false")
    }

    fun fieldStrList(name: String, values: List<String>) {
        key(name)
        sb.append('[')
        values.forEachIndexed { i, v ->
            if (i > 0) sb.append(if (indent > 0) ", " else ",")
            appendString(v)
        }
        sb.append(']')
    }

    fun fieldDoubleList(name: String, values: List<Double>) {
        key(name)
        sb.append('[')
        values.forEachIndexed { i, v ->
            if (i > 0) sb.append(if (indent > 0) ", " else ",")
            appendDouble(v)
        }
        sb.append(']')
    }

    private fun key(name: String) {
        beforeElement()
        appendString(name)
        sb.append(if (indent > 0) ": " else ":")
    }

    private fun beforeElement() {
        val had = needCommaStack.removeLast()
        if (had) sb.append(',')
        needCommaStack.addLast(true)
        if (indent > 0) {
            sb.append('\n')
            appendIndent()
        }
    }

    private fun appendIndent() {
        repeat(depth * indent) { sb.append(' ') }
    }

    private fun appendDouble(v: Double) {
        require(v.isFinite()) { "Non-finite double cannot be serialized to JSON: $v" }
        sb.append(String.format(Locale.US, "%.4f", v).trimEnd('0').trimEnd('.').let {
            if (it == "-0") "0" else it
        })
    }

    private fun appendString(s: String) {
        sb.append('"')
        for (ch in s) {
            when (ch) {
                '\\' -> sb.append("\\\\")
                '"' -> sb.append("\\\"")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> {
                    if (ch.code < 0x20) {
                        sb.append(String.format(Locale.US, "\\u%04x", ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
        }
        sb.append('"')
    }

    override fun toString(): String = sb.toString()
}
