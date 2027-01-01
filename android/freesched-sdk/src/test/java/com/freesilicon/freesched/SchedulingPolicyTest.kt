// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched

import com.freesilicon.freesched.policy.ReferenceModelManifest
import com.freesilicon.freesched.policy.SchedulingPolicy
import com.freesilicon.freesched.runtime.BackendId
import com.freesilicon.freesched.runtime.FailureCode
import com.freesilicon.freesched.runtime.InferenceParams
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SchedulingPolicyTest {
    @Test
    fun autoDefaultsToCpuOnPixelAndUnknownDevices() {
        val pixel = SchedulingPolicy.selectAutoBackend("Pixel 11 Pro XL", ReferenceModelManifest.QWEN3_4B_ID)
        assertEquals(BackendId.CPU, pixel.selectedBackend)
        assertEquals(SchedulingPolicy.CPU_DEFAULT_REASON, pixel.reason)

        val unknown = SchedulingPolicy.selectAutoBackend("GenericPhone", ReferenceModelManifest.QWEN3_4B_ID)
        assertEquals(BackendId.CPU, unknown.selectedBackend)
        assertEquals(SchedulingPolicy.CPU_UNKNOWN_DEVICE_REASON, unknown.reason)
    }

    @Test
    fun pocketCoder13bIsGatedTo16GbDevices() {
        val on12gb = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.POCKETCODER_13B_V53_ID,
            modelSizeBytes = 7_500L * 1024L * 1024L,
            contextLength = 512,
            ramTotalMib = 11_800L,
            ramAvailableMib = 9_500L,
        )
        assertFalse(on12gb.allowed)
        assertEquals(FailureCode.OOM_GUARD_REFUSED, on12gb.failureCode)

        val on16gb = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.POCKETCODER_13B_V53_ID,
            modelSizeBytes = 7_500L * 1024L * 1024L,
            contextLength = 512,
            ramTotalMib = 15_600L,
            ramAvailableMib = 12_000L,
        )
        assertTrue(on16gb.allowed)
    }

    @Test
    fun oomGuardRejectsInsufficientAvailableRamAndLong8GbContext() {
        val lowRam = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.QWEN3_4B_ID,
            modelSizeBytes = ReferenceModelManifest.QWEN3_4B_SIZE_BYTES,
            contextLength = 512,
            ramTotalMib = 15_600L,
            ramAvailableMib = 2_000L,
        )
        assertFalse(lowRam.allowed)
        assertEquals(FailureCode.OOM_GUARD_REFUSED, lowRam.failureCode)

        val long8gb = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.QWEN3_4B_ID,
            modelSizeBytes = ReferenceModelManifest.QWEN3_4B_SIZE_BYTES,
            contextLength = 2048,
            ramTotalMib = 7_600L,
            ramAvailableMib = 6_000L,
        )
        assertFalse(long8gb.allowed)
        assertEquals(FailureCode.OOM_GUARD_REFUSED, long8gb.failureCode)

        val short8gb = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.QWEN3_4B_ID,
            modelSizeBytes = ReferenceModelManifest.QWEN3_4B_SIZE_BYTES,
            contextLength = 512,
            ramTotalMib = 7_600L,
            ramAvailableMib = 5_000L,
        )
        assertTrue(short8gb.allowed)
        assertEquals(FailureCode.NONE, short8gb.failureCode)
    }

    @Test
    fun referenceManifestIncludesAllFiveStaticEntriesAndEnforcesRamTiers() {
        assertEquals(5, ReferenceModelManifest.ENTRIES.size)
        assertEquals(1, ReferenceModelManifest.ENTRIES.count { it.isDefault })
        assertEquals(
            ReferenceModelManifest.QWEN3_4B_ID,
            ReferenceModelManifest.ENTRIES.first { it.isDefault }.id,
        )

        val lfm = ReferenceModelManifest.findBySha256(ReferenceModelManifest.LFM3_1_7B_SHA256)
        assertEquals(ReferenceModelManifest.LFM3_1_7B_ID, lfm?.id)
        assertEquals(8, lfm?.minRamGbClass)
        assertEquals(1_099_627_808L, lfm?.sizeBytes)

        val granite3b = ReferenceModelManifest.findBySha256(ReferenceModelManifest.GRANITE_4_2_3B_SHA256)
        assertEquals(ReferenceModelManifest.GRANITE_4_2_3B_ID, granite3b?.id)
        assertEquals(8, granite3b?.minRamGbClass)
        assertEquals(2_244_011_552L, granite3b?.sizeBytes)

        val granite = ReferenceModelManifest.findBySha256(ReferenceModelManifest.GRANITE_4_2_8B_SHA256)
        assertEquals(ReferenceModelManifest.GRANITE_4_2_8B_ID, granite?.id)
        assertEquals(12, granite?.minRamGbClass)
        assertEquals(5_347_917_952L, granite?.sizeBytes)

        val lfmOn8gb = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.LFM3_1_7B_ID,
            modelSizeBytes = ReferenceModelManifest.LFM3_1_7B_SIZE_BYTES,
            contextLength = 512,
            ramTotalMib = 7_600L,
            ramAvailableMib = 4_000L,
        )
        assertTrue(lfmOn8gb.allowed)

        val granite3bOn8gb = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.GRANITE_4_2_3B_ID,
            modelSizeBytes = ReferenceModelManifest.GRANITE_4_2_3B_SIZE_BYTES,
            contextLength = 512,
            ramTotalMib = 7_600L,
            ramAvailableMib = 5_000L,
        )
        assertTrue(granite3bOn8gb.allowed)

        val graniteOn8gb = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.GRANITE_4_2_8B_ID,
            modelSizeBytes = ReferenceModelManifest.GRANITE_4_2_8B_SIZE_BYTES,
            contextLength = 512,
            ramTotalMib = 7_600L,
            ramAvailableMib = 7_000L,
        )
        assertFalse(graniteOn8gb.allowed)
        assertEquals(FailureCode.OOM_GUARD_REFUSED, graniteOn8gb.failureCode)

        val graniteOn12gb = SchedulingPolicy.checkModelEligibility(
            modelId = ReferenceModelManifest.GRANITE_4_2_8B_ID,
            modelSizeBytes = ReferenceModelManifest.GRANITE_4_2_8B_SIZE_BYTES,
            contextLength = 512,
            ramTotalMib = 11_800L,
            ramAvailableMib = 8_000L,
        )
        assertTrue(graniteOn12gb.allowed)
    }

    @Test
    fun inferenceParamsDefaultsFlashAttnToFalseForStockCompatibility() {
        val params = InferenceParams(prompt = "hello", promptId = "test")
        assertFalse(params.flashAttnEnabled)
        assertFalse(params.disableVulkanF16)
    }
}
