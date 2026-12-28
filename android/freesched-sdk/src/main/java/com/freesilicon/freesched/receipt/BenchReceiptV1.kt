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

        fun validate(receipt: BenchReceiptV1): List<String> {
            val errors = mutableListOf<String>()
            if (receipt.schema != SCHEMA_ID) errors += "schema must be $SCHEMA_ID"
            if (!receipt.redaction.piiExcluded) errors += "redaction.pii_excluded must be true"
            if (receipt.legs.isEmpty()) errors += "legs must be non-empty"

            val serialized = receipt.toJson(0)
            for (pat in FORBIDDEN_PATH_PATTERNS) {
                if (pat.containsMatchIn(serialized)) {
                    errors += "redaction violation: matched ${pat.pattern}"
                }
            }

            receipt.legs.forEachIndexed { idx, leg ->
                if (leg.telemetry.energyJPerTok != null &&
                    leg.telemetry.energyMeasurementSource != "validated_power_rail"
                ) {
                    errors += "legs[$idx].telemetry.energy_j_per_tok must be null unless validated_power_rail"
                }
                if (receipt.validity.status == "valid") {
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
