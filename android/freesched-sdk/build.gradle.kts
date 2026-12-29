// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0

// FreeSched Android SDK AAR (arm64-v8a only, 16 KiB pages, uncompressed .so, zero UI).
plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
    id("maven-publish")
}

val sdkVersion = (System.getenv("FREESCHED_SDK_VERSION") ?: "0.1.0").removePrefix("v")

android {
    namespace = "com.freesilicon.freesched"
    compileSdk = 35

    defaultConfig {
        minSdk = 29
        consumerProguardFiles("consumer-rules.pro")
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

    // 16 KiB packaging: keep .so uncompressed; root android/build.gradle.kts
    // repackages BundleAar outputs to 16 KiB-aligned ZIP_STORED offsets.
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

    publishing {
        singleVariant("release") {
            withSourcesJar()
        }
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
}

afterEvaluate {
    publishing {
        publications {
            create<MavenPublication>("release") {
                from(components["release"])
                groupId = "org.freesilicon.freesched"
                artifactId = "freesched-sdk"
                version = sdkVersion

                pom {
                    name.set("freesched-sdk")
                    description.set("FreeSched Android SDK: scheduling policy, driver identity verification, telemetry, and freesched.bench.v1 receipt schema")
                    url.set("https://github.com/freesilicon/freesched")
                    licenses {
                        license {
                            name.set("The Apache License, Version 2.0")
                            url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                        }
                    }
                }
            }
        }
        repositories {
            maven {
                name = "LocalStaging"
                url = uri(layout.buildDirectory.dir("maven-bundle"))
            }
        }
    }
}
