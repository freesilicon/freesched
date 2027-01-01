// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.policy

data class ReferenceModelEntry(
    val id: String,
    val displayName: String,
    val exactFilename: String,
    val quantization: String,
    val sizeBytes: Long?,
    val sha256: String?,
    val downloadUrl: String,
    val minRamGbClass: Int,
    val isDefault: Boolean,
    val qualified: Boolean,
    val license: String,
)

/**
 * Static v0.1 acquisition manifest (D6, D7).
 *
 * Acquisition uses the Android system file picker only; these URLs open in the external
 * browser. No weights are bundled and no in-app downloader exists in v0.1.
 */
object ReferenceModelManifest {
    const val QWEN3_4B_ID = "qwen3-4b-instruct-2507-q4km"
    const val QWEN3_4B_FILENAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    const val QWEN3_4B_SIZE_BYTES = 2_497_281_120L
    const val QWEN3_4B_SHA256 =
        "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"

    const val LFM3_1_7B_ID = "lfm3-1-7b-q4km"
    const val LFM3_1_7B_FILENAME = "LFM3-1.7B-Q4_K_M.gguf"
    const val LFM3_1_7B_SIZE_BYTES = 1_099_627_808L
    const val LFM3_1_7B_SHA256 =
        "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"

    const val GRANITE_4_2_3B_ID = "granite-4-2-3b-q4km"
    const val GRANITE_4_2_3B_FILENAME = "granite-4.2-3b-Q4_K_M.gguf"
    const val GRANITE_4_2_3B_SIZE_BYTES = 2_244_011_552L
    const val GRANITE_4_2_3B_SHA256 =
        "e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5"

    const val GRANITE_4_2_8B_ID = "granite-4-2-8b-q4km"
    const val GRANITE_4_2_8B_FILENAME = "granite-4.2-8b-Q4_K_M.gguf"
    const val GRANITE_4_2_8B_SIZE_BYTES = 5_347_917_952L
    const val GRANITE_4_2_8B_SHA256 =
        "16a9369d0805f80b7377d25d87f937a90c05dc04ad79173a52001e42c9aab311"

    const val POCKETCODER_13B_V53_ID = "pocketcoder-13b-a3b-v5-3"

    val ENTRIES: List<ReferenceModelEntry> = listOf(
        ReferenceModelEntry(
            id = QWEN3_4B_ID,
            displayName = "Qwen3-4B-Instruct-2507 Q4_K_M",
            exactFilename = QWEN3_4B_FILENAME,
            quantization = "Q4_K_M",
            sizeBytes = QWEN3_4B_SIZE_BYTES,
            sha256 = QWEN3_4B_SHA256,
            downloadUrl = "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            minRamGbClass = 8,
            isDefault = true,
            qualified = true,
            license = "Apache-2.0",
        ),
        ReferenceModelEntry(
            id = LFM3_1_7B_ID,
            displayName = "Liquid AI LFM3-1.7B Q4_K_M",
            exactFilename = LFM3_1_7B_FILENAME,
            quantization = "Q4_K_M",
            sizeBytes = LFM3_1_7B_SIZE_BYTES,
            sha256 = LFM3_1_7B_SHA256,
            downloadUrl = "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q4_K_M.gguf",
            minRamGbClass = 8,
            isDefault = false,
            qualified = true,
            license = "LFM Open License v1.0",
        ),
        ReferenceModelEntry(
            id = GRANITE_4_2_3B_ID,
            displayName = "IBM Granite 4.2 3B Q4_K_M",
            exactFilename = GRANITE_4_2_3B_FILENAME,
            quantization = "Q4_K_M",
            sizeBytes = GRANITE_4_2_3B_SIZE_BYTES,
            sha256 = GRANITE_4_2_3B_SHA256,
            downloadUrl = "https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF/resolve/main/granite-4.2-3b-Q4_K_M.gguf",
            minRamGbClass = 8,
            isDefault = false,
            qualified = true,
            license = "Apache-2.0",
        ),
        ReferenceModelEntry(
            id = GRANITE_4_2_8B_ID,
            displayName = "IBM Granite 4.2 8B Q4_K_M",
            exactFilename = GRANITE_4_2_8B_FILENAME,
            quantization = "Q4_K_M",
            sizeBytes = GRANITE_4_2_8B_SIZE_BYTES,
            sha256 = GRANITE_4_2_8B_SHA256,
            downloadUrl = "https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF/resolve/main/granite-4.2-8b-Q4_K_M.gguf",
            minRamGbClass = 12,
            isDefault = false,
            qualified = true,
            license = "Apache-2.0",
        ),
        ReferenceModelEntry(
            id = POCKETCODER_13B_V53_ID,
            displayName = "PocketCoder-13B-A3B v5.3",
            exactFilename = "PocketCoder-13B-A3B-v5.3.gguf",
            quantization = "PIN_PENDING_RELEASE",
            sizeBytes = null,
            sha256 = null,
            downloadUrl = "https://huggingface.co/freesilicon",
            minRamGbClass = 16,
            isDefault = false,
            qualified = false,
            license = "Apache-2.0",
        ),
    )

    fun findById(id: String): ReferenceModelEntry? =
        ENTRIES.firstOrNull { it.id == id }

    fun findBySha256(sha256: String): ReferenceModelEntry? {
        val norm = sha256.lowercase()
        return ENTRIES.firstOrNull { it.sha256 != null && it.sha256.lowercase() == norm }
    }

    fun findByFilename(filename: String): ReferenceModelEntry? =
        ENTRIES.firstOrNull { it.exactFilename == filename }
}
