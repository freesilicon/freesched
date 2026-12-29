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
    id("com.android.library") version "8.7.2"
    id("maven-publish")
    id("signing")
}

val freeschedVersion = (System.getenv("FREESCHED_VERSION") ?: "0.2.0").removePrefix("v")

android {
    namespace = "io.github.freesilicon.freesched"
    compileSdk = 35
    ndkVersion = "27.0.12077973"

    defaultConfig {
        minSdk = 31
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
        externalNativeBuild {
            cmake {
                arguments(
                    "-DANDROID_STL=c++_shared",
                    "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                    "-DFREESCHED_BUILD_TESTS=OFF",
                    "-DFREESCHED_BUILD_TOOLS=OFF",
                    "-DFS_GOV_EXPERIMENTAL=OFF",
                    "-DFS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE=OFF"
                )
                abiFilters("arm64-v8a")
                targets("freesched")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../CMakeLists.txt")
            version = "3.22.1"
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }

    buildFeatures {
        prefab = true
        prefabPublishing = true
    }

    prefab {
        create("freesched") {
            headers = "../include"
        }
    }

    publishing {
        singleVariant("release") {
            withSourcesJar()
            withJavadocJar()
        }
    }
}

// L-02/L-03: Bundle Apache-2.0 LICENSE + THIRD_PARTY_NOTICES.txt and repackage
// all embedded .so payloads as ZIP_STORED at 16 KiB-aligned payload offsets.
val rootLicenseFile = rootProject.projectDir.parentFile.resolve("LICENSE")
tasks.withType<BundleAar>().configureEach {
    inputs.file(rootLicenseFile)
    doLast {
        val aarFile = archiveFile.get().asFile
        val rootLicense = rootLicenseFile
        require(rootLicense.isFile) { "Missing repository root LICENSE: ${rootLicense.absolutePath}" }
        val noticesBytes = (
            "FreeSched Android Prefab AAR — Third-Party Notices\n" +
                "=================================================\n\n" +
                "1. freesched (libfreesched.so)\n" +
                "   License: Apache-2.0 (see META-INF/LICENSE)\n\n" +
                "2. Android NDK libc++_shared.so\n" +
                "   License: Apache-2.0 WITH LLVM-exception\n" +
                "   Source: Android NDK 27.0.12077973 (llvm-project libc++ / libc++abi)\n"
            ).toByteArray(Charsets.UTF_8)
        val licenseBytes = rootLicense.readBytes()
        val tmpFile = Files.createTempFile(aarFile.parentFile.toPath(), aarFile.name, ".tmp").toFile()
        val pageAlign = 16384L
        try {
            class CountingStream(target: OutputStream) : FilterOutputStream(target) {
                var count = 0L
                override fun write(b: Int) { out.write(b); count += 1L }
                override fun write(b: ByteArray, off: Int, len: Int) { out.write(b, off, len); count += len.toLong() }
            }
            ZipFile(aarFile).use { zf ->
                CountingStream(tmpFile.outputStream().buffered()).use { counter ->
                    ZipOutputStream(counter).use { zos ->
                        val entries = zf.entries()
                        while (entries.hasMoreElements()) {
                            val entry = entries.nextElement()
                            if (entry.name == "META-INF/LICENSE" || entry.name == "META-INF/THIRD_PARTY_NOTICES.txt") {
                                continue
                            }
                            if (entry.name.endsWith(".so") && !entry.isDirectory) {
                                val data = zf.getInputStream(entry).use { it.readBytes() }
                                val crc = CRC32().apply { update(data) }
                                val nameBytes = entry.name.toByteArray(Charsets.UTF_8)
                                zos.flush()
                                val baseOffset = counter.count + 30L + nameBytes.size
                                val rem = (baseOffset % pageAlign).toInt()
                                var pad = if (rem == 0) 0 else (pageAlign.toInt() - rem)
                                if (pad in 1..3) pad += pageAlign.toInt()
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
                        val reproTime = LocalDateTime.of(1980, 2, 1, 0, 0, 0)
                        for ((metaName, payload) in listOf(
                            "META-INF/LICENSE" to licenseBytes,
                            "META-INF/THIRD_PARTY_NOTICES.txt" to noticesBytes,
                        )) {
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
                Files.move(tmpFile.toPath(), aarFile.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tmpFile.toPath(), aarFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        } catch (t: Throwable) {
            tmpFile.delete()
            throw t
        }
    }
}

afterEvaluate {
    publishing {
        publications {
            create<MavenPublication>("release") {
                from(components["release"])
                groupId = "io.github.freesilicon"
                artifactId = "freesched-android"
                version = freeschedVersion

                pom {
                    name.set("freesched-android")
                    description.set("Clean-room ARM64 MTE-safe scheduling, CONTPTE DMA-BUF, and opt-in governor primitives")
                    url.set("https://github.com/freesilicon/freesched")
                    licenses {
                        license {
                            name.set("The Apache License, Version 2.0")
                            url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                        }
                    }
                    developers {
                        developer {
                            id.set("freesilicon")
                            name.set("FreeSilicon Contributors")
                            email.set("freesilicon@users.noreply.github.com")
                        }
                    }
                    scm {
                        connection.set("scm:git:https://github.com/freesilicon/freesched.git")
                        developerConnection.set("scm:git:ssh://github.com/freesilicon/freesched.git")
                        url.set("https://github.com/freesilicon/freesched")
                    }
                }
            }
        }

        repositories {
            maven {
                name = "LocalStaging"
                url = uri(layout.buildDirectory.dir("staging-repo"))
            }
        }
    }

    signing {
        val signingKey = System.getenv("GPG_PRIVATE_KEY")
        val signingPassword = System.getenv("GPG_PASSPHRASE")
        isRequired = !signingKey.isNullOrBlank()
        if (!signingKey.isNullOrBlank() && !signingPassword.isNullOrBlank()) {
            useInMemoryPgpKeys(signingKey, signingPassword)
            sign(publishing.publications["release"])
        }
    }
}
