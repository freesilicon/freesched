// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
import com.android.build.gradle.tasks.BundleAar
import java.io.FilterOutputStream
import java.io.OutputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.time.LocalDateTime
import java.util.zip.CRC32
import java.util.zip.ZipEntry
import java.util.zip.ZipFile
import java.util.zip.ZipOutputStream

plugins {
    id("com.android.application") version "8.7.3" apply false
    id("com.android.library") version "8.7.3" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.0.21" apply false
}

// Bundle Apache-2.0 LICENSE (and optional THIRD_PARTY_NOTICES.txt) and
// repackage all Android library AARs so embedded .so payloads are ZIP_STORED
// at 16 KiB-aligned offsets (required for 16 KiB Android page-size compliance).
val rootLicenseFile = rootProject.projectDir.parentFile.resolve("LICENSE")
val noticesFile = rootProject.projectDir.parentFile.resolve("THIRD_PARTY_NOTICES.txt")
subprojects {
    tasks.withType<BundleAar>().configureEach {
        inputs.file(rootLicenseFile)
        if (noticesFile.isFile) {
            inputs.file(noticesFile)
        }
        doLast {
            val aarFile = archiveFile.get().asFile
            require(rootLicenseFile.isFile) {
                "Missing repository root LICENSE: ${rootLicenseFile.absolutePath}"
            }
            val licenseBytes = rootLicenseFile.readBytes()
            val noticesBytes = if (noticesFile.isFile) noticesFile.readBytes() else null
            val tmpFile = Files.createTempFile(aarFile.parentFile.toPath(), aarFile.name, ".tmp").toFile()
            val pageAlign = 16384L
            try {
                class CountingStream(target: OutputStream) : FilterOutputStream(target) {
                    var count = 0L
                    override fun write(b: Int) {
                        out.write(b)
                        count += 1L
                    }
                    override fun write(b: ByteArray, off: Int, len: Int) {
                        out.write(b, off, len)
                        count += len.toLong()
                    }
                }
                ZipFile(aarFile).use { zf ->
                    CountingStream(tmpFile.outputStream().buffered()).use { counter ->
                        ZipOutputStream(counter).use { zos ->
                            val existingEntries = mutableSetOf<String>()
                            val entries = zf.entries()
                            while (entries.hasMoreElements()) {
                                val entry = entries.nextElement()
                                existingEntries.add(entry.name)
                                if (entry.name.endsWith(".so") && !entry.isDirectory) {
                                    val data = zf.getInputStream(entry).use { it.readBytes() }
                                    val crc = CRC32().apply { update(data) }
                                    val nameBytes = entry.name.toByteArray(Charsets.UTF_8)
                                    zos.flush()
                                    val baseOffset = counter.count + 30L + nameBytes.size
                                    val rem = (baseOffset % pageAlign).toInt()
                                    var pad = if (rem == 0) 0 else (pageAlign.toInt() - rem)
                                    if (pad in 1..3) {
                                        pad += pageAlign.toInt()
                                    }
                                    val extra = if (pad >= 4) {
                                        val payloadLen = pad - 4
                                        ByteArray(pad).apply {
                                            this[0] = 0x35.toByte()
                                            this[1] = 0xD9.toByte()
                                            this[2] = (payloadLen and 0xFF).toByte()
                                            this[3] = ((payloadLen ushr 8) and 0xFF).toByte()
                                        }
                                    } else {
                                        null
                                    }
                                    zos.putNextEntry(ZipEntry(entry.name).apply {
                                        method = ZipEntry.STORED
                                        size = data.size.toLong()
                                        compressedSize = data.size.toLong()
                                        this.crc = crc.value
                                        time = entry.time
                                        this.extra = extra
                                    })
                                    zos.write(data)
                                    zos.closeEntry()
                                } else {
                                    zos.putNextEntry(ZipEntry(entry.name).apply {
                                        time = entry.time
                                        comment = entry.comment
                                        extra = entry.extra
                                        if (entry.method == ZipEntry.STORED) {
                                            method = ZipEntry.STORED
                                            size = entry.size
                                            compressedSize = entry.compressedSize
                                            crc = entry.crc
                                        } else {
                                            method = ZipEntry.DEFLATED
                                        }
                                    })
                                    if (!entry.isDirectory) {
                                        zf.getInputStream(entry).use { it.copyTo(zos) }
                                    }
                                    zos.closeEntry()
                                }
                            }
                            val reproTime = LocalDateTime.of(1980, 2, 1, 0, 0)
                            val metaEntries = buildList {
                                if ("META-INF/LICENSE" !in existingEntries) {
                                    add("META-INF/LICENSE" to licenseBytes)
                                }
                                if (noticesBytes != null && "META-INF/THIRD_PARTY_NOTICES.txt" !in existingEntries) {
                                    add("META-INF/THIRD_PARTY_NOTICES.txt" to noticesBytes)
                                }
                            }
                            for ((metaName, payload) in metaEntries) {
                                zos.putNextEntry(ZipEntry(metaName).apply {
                                    method = ZipEntry.DEFLATED
                                    timeLocal = reproTime
                                })
                                zos.write(payload)
                                zos.closeEntry()
                            }
                        }
                    }
                }
                try {
                    Files.move(
                        tmpFile.toPath(),
                        aarFile.toPath(),
                        StandardCopyOption.REPLACE_EXISTING,
                        StandardCopyOption.ATOMIC_MOVE,
                    )
                } catch (_: AtomicMoveNotSupportedException) {
                    Files.move(
                        tmpFile.toPath(),
                        aarFile.toPath(),
                        StandardCopyOption.REPLACE_EXISTING,
                    )
                }
            } catch (t: Throwable) {
                tmpFile.delete()
                throw t
            }
        }
    }
}
