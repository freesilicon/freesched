// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
package com.freesilicon.freesched.freepvr

import android.content.Context
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipFile

object FreePvrIcdProvider {
    const val RELEASE_TAG = "freepvr-android-00b08ed3"
    const val SO_NAME = "libvulkan_powervr_mesa.so"
    const val SO_SHA256 = "47e299bbb182d2d36466957e0c2cd10b0677b73f54de37c1a2e610aeed504fe0"

    /**
     * Returns an extracted filesystem path when present, or the bare SONAME so Android's
     * linker mmaps the uncompressed 16 KiB-aligned entry straight out of base.apk when
     * extractNativeLibs="false".
     */
    fun resolveLoadIdentifier(context: Context): String {
        val extracted = File(context.applicationInfo.nativeLibraryDir, SO_NAME)
        return if (extracted.isFile && extracted.canRead()) extracted.absolutePath else SO_NAME
    }

    /** Returns true when libvulkan_powervr_mesa.so is packaged (extracted or ZIP_STORED in APK). */
    fun verifyPackaged(context: Context): Pair<Boolean, Long> {
        val extracted = File(context.applicationInfo.nativeLibraryDir, SO_NAME)
        if (extracted.isFile && extracted.canRead()) {
            return true to extracted.length()
        }
        return try {
            ZipFile(context.applicationInfo.sourceDir).use { zf ->
                val entry = zf.getEntry("lib/arm64-v8a/$SO_NAME")
                if (entry != null && entry.method == ZipEntry.STORED) {
                    true to entry.size
                } else {
                    false to (entry?.size ?: 0L)
                }
            }
        } catch (_: Exception) {
            false to 0L
        }
    }

    fun resolvePackagedLibrary(context: Context): File =
        File(context.applicationInfo.nativeLibraryDir, SO_NAME)
}
