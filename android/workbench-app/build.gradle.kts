// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.freesilicon.freesched.workbench"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.freesilicon.freesched.workbench"
        minSdk = 29
        targetSdk = 35
        versionCode = 2
        versionName = "0.1.0"
        ndk {
            abiFilters += "arm64-v8a"
        }
    }

    buildFeatures {
        aidl = true
        compose = true
    }

    signingConfigs {
        create("releaseLocal") {
            val envPath = System.getenv("FREESCHED_KEYSTORE_PATH")
            val envPass = System.getenv("FREESCHED_KEYSTORE_PASSWORD")
            val envAlias = System.getenv("FREESCHED_KEY_ALIAS")
            if (!envPath.isNullOrBlank() && !envPass.isNullOrBlank() && !envAlias.isNullOrBlank()) {
                storeFile = file(envPath)
                storePassword = envPass
                keyAlias = envAlias
                keyPassword = System.getenv("FREESCHED_KEY_PASSWORD") ?: envPass
            } else {
                val localKs = rootProject.file("../runs/android-deps/phase1-release.jks")
                if (localKs.isFile) {
                    storeFile = localKs
                    storePassword = "freesched-phase1-local"
                    keyAlias = "freesched-phase1"
                    keyPassword = "freesched-phase1-local"
                }
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            isDebuggable = false
            val sc = signingConfigs.getByName("releaseLocal")
            if (sc.storeFile != null && sc.storeFile!!.isFile) {
                signingConfig = sc
            } else {
                signingConfig = signingConfigs.getByName("debug")
            }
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
    implementation(project(":freesched-sdk"))
    implementation(project(":runtime-llamacpp"))
    implementation(project(":freepvr-icd"))

    val composeBom = platform("androidx.compose:compose-bom:2024.10.01")
    implementation(composeBom)
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
}
