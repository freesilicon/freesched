import com.android.build.gradle.tasks.BundleAar
import java.io.FilterOutputStream
import java.io.OutputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.zip.CRC32
import java.util.zip.ZipEntry
import java.util.zip.ZipFile
import java.util.zip.ZipOutputStream

// FreeSched Android AAR (arm64-v8a only, 16 KiB pages, uncompressed .so).
// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
plugins {
    id("com.android.library") version "8.7.3"
    id("org.jetbrains.kotlin.android") version "2.0.21"
}

android {
    namespace = "com.freesilicon.freesched"
    compileSdk = 35

    defaultConfig {
        minSdk = 29
        // No targetSdk here (library): consumers set their own.
        ndk {
            abiFilters += "arm64-v8a"
        }
        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++17", "-fno-exceptions", "-fno-rtti")
                arguments += listOf(
                    "-DANDROID_STL=c++_static",
                    "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                )
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    // 16 KiB packaging: keep .so uncompressed for consumer APKs (useLegacyPackaging)
    // and repackage the AAR itself so .so entries are ZIP_STORED at 16 KiB offsets.
    packaging {
        jniLibs {
            useLegacyPackaging = false
            keepDebugSymbols += "**/*.so"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

tasks.withType<BundleAar>().configureEach {
    doLast {
        val aarFile = archiveFile.get().asFile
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
                        val entries = zf.entries()
                        while (entries.hasMoreElements()) {
                            val entry = entries.nextElement()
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
                                val outEntry = ZipEntry(entry.name).apply {
                                    method = ZipEntry.STORED
                                    size = data.size.toLong()
                                    compressedSize = data.size.toLong()
                                    this.crc = crc.value
                                    time = entry.time
                                    this.extra = extra
                                }
                                zos.putNextEntry(outEntry)
                                zos.write(data)
                                zos.closeEntry()
                            } else {
                                val outEntry = ZipEntry(entry.name).apply {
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
                                }
                                zos.putNextEntry(outEntry)
                                if (!entry.isDirectory) {
                                    zf.getInputStream(entry).use { it.copyTo(zos) }
                                }
                                zos.closeEntry()
                            }
                        }
                    }
                }
            }
            Files.move(tmpFile.toPath(), aarFile.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        } catch (t: Throwable) {
            tmpFile.delete()
            throw t
        }
    }
}
