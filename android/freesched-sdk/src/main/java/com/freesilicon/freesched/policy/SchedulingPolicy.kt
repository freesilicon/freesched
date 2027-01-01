// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.policy

import com.freesilicon.freesched.runtime.BackendId
import com.freesilicon.freesched.runtime.FailureCode

data class PromotionEntry(
    val deviceModel: String,
    val modelId: String,
    val promotedBackend: BackendId,
    val evidenceReceiptId: String,
    val parityVerified: Boolean,
    val memoryThermalSafe: Boolean,
)

data class AutoDecision(
    val selectedBackend: BackendId,
    val reason: String,
    val promotionTableVersion: String,
)

data class MemoryEligibility(
    val allowed: Boolean,
    val failureCode: FailureCode,
    val reason: String,
    val ramGbClass: Int,
    val requiredMib: Long,
    val availableMib: Long,
)

/**
 * Deterministic offline Auto policy (D4) and pre-load memory guard (D7).
 *
 * Promotion evidence lives exclusively in the versioned in-library table; nothing is
 * fetched over the network at runtime. In v0.1, Auto defaults to CPU on all measured
 * Pixel configurations and conservatively on unknown hardware.
 */
object SchedulingPolicy {
    const val PROMOTION_TABLE_VERSION = "0.1.1"
    const val CPU_DEFAULT_REASON = "cpu_default_measured_fastest_v0_1"
    const val CPU_UNKNOWN_DEVICE_REASON = "cpu_conservative_unknown_device"

    // Versioned empty promotion table for v0.1: no GPU backend has yet passed D12 full-workload
    // parity + performance + thermal/memory promotion criteria end-to-end on Pixel hardware.
    val PROMOTION_TABLE: List<PromotionEntry> = emptyList()

    fun selectAutoBackend(
        deviceModel: String,
        modelId: String,
        promotionTable: List<PromotionEntry> = PROMOTION_TABLE,
    ): AutoDecision {
        val promoted = promotionTable.firstOrNull { entry ->
            entry.deviceModel.equals(deviceModel, ignoreCase = true) &&
                entry.modelId == modelId &&
                entry.parityVerified &&
                entry.memoryThermalSafe
        }
        if (promoted != null) {
            return AutoDecision(
                selectedBackend = promoted.promotedBackend,
                reason = "promoted_evidence:${promoted.evidenceReceiptId}",
                promotionTableVersion = PROMOTION_TABLE_VERSION,
            )
        }
        val knownPixel = deviceModel.contains("Pixel", ignoreCase = true)
        return AutoDecision(
            selectedBackend = BackendId.CPU,
            reason = if (knownPixel) CPU_DEFAULT_REASON else CPU_UNKNOWN_DEVICE_REASON,
            promotionTableVersion = PROMOTION_TABLE_VERSION,
        )
    }

    fun classifyRamGb(ramTotalMib: Long): Int = when {
        ramTotalMib >= 14_336L -> 16
        ramTotalMib >= 10_240L -> 12
        ramTotalMib >= 6_656L -> 8
        else -> ((ramTotalMib + 512L) / 1024L).toInt().coerceAtLeast(1)
    }

    /**
     * Pre-load memory guard (D7): refuses unsafe loads before native allocation to avoid
     * LMK kills. PocketCoder-13B-A3B v5.3 is gated strictly to qualified 16 GB devices.
     */
    fun checkModelEligibility(
        modelId: String,
        modelSizeBytes: Long,
        contextLength: Int,
        ramTotalMib: Long,
        ramAvailableMib: Long,
    ): MemoryEligibility {
        val ramClass = classifyRamGb(ramTotalMib)
        if (modelSizeBytes <= 0L || contextLength <= 0 || ramAvailableMib < 0L) {
            return MemoryEligibility(
                allowed = false,
                failureCode = FailureCode.OOM_GUARD_REFUSED,
                reason = "invalid_memory_eligibility_input",
                ramGbClass = ramClass,
                requiredMib = Long.MAX_VALUE,
                availableMib = ramAvailableMib,
            )
        }
        val modelMib = (modelSizeBytes - 1L) / (1024L * 1024L) + 1L
        // Conservative runtime overhead: KV cache estimate + scratch + OS headroom.
        val kvEstimateMib = ((contextLength.toLong().coerceAtLeast(128L) * 256L) / 1024L) + 512L
        val safetyHeadroomMib = 1024L
        val requiredMib = try {
            Math.addExact(Math.addExact(modelMib, kvEstimateMib), safetyHeadroomMib)
        } catch (_: ArithmeticException) {
            Long.MAX_VALUE
        }

        if (modelId == ReferenceModelManifest.POCKETCODER_13B_V53_ID && ramClass < 16) {
            return MemoryEligibility(
                allowed = false,
                failureCode = FailureCode.OOM_GUARD_REFUSED,
                reason = "pocketcoder_13b_requires_qualified_16gb_device",
                ramGbClass = ramClass,
                requiredMib = requiredMib,
                availableMib = ramAvailableMib,
            )
        }
        val manifestMinRam = ReferenceModelManifest.findById(modelId)?.minRamGbClass ?: 8
        if (ramClass < manifestMinRam) {
            return MemoryEligibility(
                allowed = false,
                failureCode = FailureCode.OOM_GUARD_REFUSED,
                reason = "model_requires_${manifestMinRam}gb_device_got_${ramClass}gb",
                ramGbClass = ramClass,
                requiredMib = requiredMib,
                availableMib = ramAvailableMib,
            )
        }
        if (ramClass < 8) {
            return MemoryEligibility(
                allowed = false,
                failureCode = FailureCode.OOM_GUARD_REFUSED,
                reason = "device_ram_below_minimum_8gb",
                ramGbClass = ramClass,
                requiredMib = requiredMib,
                availableMib = ramAvailableMib,
            )
        }
        if (ramClass == 8 && contextLength > 512) {
            return MemoryEligibility(
                allowed = false,
                failureCode = FailureCode.OOM_GUARD_REFUSED,
                reason = "8gb_tier_limited_to_short_context_512",
                ramGbClass = ramClass,
                requiredMib = requiredMib,
                availableMib = ramAvailableMib,
            )
        }
        if (ramAvailableMib < requiredMib) {
            return MemoryEligibility(
                allowed = false,
                failureCode = FailureCode.OOM_GUARD_REFUSED,
                reason = "insufficient_available_ram_${ramAvailableMib}mib_need_${requiredMib}mib",
                ramGbClass = ramClass,
                requiredMib = requiredMib,
                availableMib = ramAvailableMib,
            )
        }
        return MemoryEligibility(
            allowed = true,
            failureCode = FailureCode.NONE,
            reason = "eligible",
            ramGbClass = ramClass,
            requiredMib = requiredMib,
            availableMib = ramAvailableMib,
        )
    }
}
