// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val sdkVersion = (System.getenv("FREESCHED_SDK_VERSION") ?: "0.1.1").removePrefix("v")

android {
    namespace = "com.freesilicon.freesched.sample"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.freesilicon.freesched.sample"
        minSdk = 29
        targetSdk = 35
        versionCode = 2
        versionName = "0.1.1"
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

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

dependencies {
    // Consumes the published binary AAR from freesched-sdk/build/maven-bundle,
    // verifying external integration surface with zero UI or runtime-llamacpp deps.
    implementation("org.freesilicon.freesched:freesched-sdk:$sdkVersion")
}
