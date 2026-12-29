// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
import java.security.MessageDigest

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

val stagedSo = rootProject.file("../runs/android-deps/freepvr/libvulkan_powervr_mesa.so")
val expectedSoSha256 = "47e299bbb182d2d36466957e0c2cd10b0677b73f54de37c1a2e610aeed504fe0"
val generatedJniDir = layout.buildDirectory.dir("generated/jniLibs")

val stageFreePvrIcd by tasks.registering {
    inputs.file(stagedSo)
    outputs.dir(generatedJniDir)
    doLast {
        if (!stagedSo.isFile) {
            throw GradleException(
                "Missing staged FreePVR ICD library at ${stagedSo.absolutePath}. " +
                    "Run scripts/fetch-android-runtime-deps.sh first.",
            )
        }
        val actual = MessageDigest.getInstance("SHA-256").let { md ->
            stagedSo.inputStream().use { ins ->
                val buf = ByteArray(65536)
                while (true) {
                    val n = ins.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            md.digest().joinToString("") { "%02x".format(it) }
        }
        if (actual != expectedSoSha256) {
            throw GradleException(
                "FreePVR ICD SHA-256 mismatch: expected $expectedSoSha256, got $actual",
            )
        }
        val dst = generatedJniDir.get().file("arm64-v8a/libvulkan_powervr_mesa.so").asFile
        dst.parentFile.mkdirs()
        stagedSo.copyTo(dst, overwrite = true)
    }
}

android {
    namespace = "com.freesilicon.freesched.freepvr"
    compileSdk = 35

    defaultConfig {
        minSdk = 29
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    sourceSets["main"].jniLibs.srcDir(generatedJniDir)

    packaging {
        jniLibs {
            useLegacyPackaging = false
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

tasks.named("preBuild") {
    dependsOn(stageFreePvrIcd)
}
