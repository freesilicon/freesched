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
 * Static two-model v0.1 acquisition manifest (D6, D7).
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

    fun findBySha256(sha256: String): ReferenceModelEntry? {
        val norm = sha256.lowercase()
        return ENTRIES.firstOrNull { it.sha256 != null && it.sha256.lowercase() == norm }
    }

    fun findByFilename(filename: String): ReferenceModelEntry? =
        ENTRIES.firstOrNull { it.exactFilename == filename }
}
