// SPDX-License-Identifier: Apache-2.0
plugins {
    id("com.android.library") version "8.7.2"
    id("maven-publish")
    id("signing")
}

val freeschedVersion = (System.getenv("FREESCHED_VERSION") ?: "0.2.0").removePrefix("v")

android {
    namespace = "io.github.freesilicon.freesched"
    compileSdk = 35

    defaultConfig {
        minSdk = 31
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
        externalNativeBuild {
            cmake {
                arguments(
                    "-DANDROID_STL=c++_shared",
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
                name = "MavenCentral"
                val centralUrl = System.getenv("MAVEN_CENTRAL_URL")
                    ?: "https://s01.oss.sonatype.org/service/local/staging/deploy/maven2/"
                url = uri(centralUrl)
                credentials {
                    username = System.getenv("MAVEN_CENTRAL_USERNAME") ?: ""
                    password = System.getenv("MAVEN_CENTRAL_PASSWORD") ?: ""
                }
            }
        }
    }

    signing {
        val keyId = System.getenv("GPG_KEY_ID")
        val signingKey = System.getenv("GPG_PRIVATE_KEY")
        val signingPassword = System.getenv("GPG_PASSPHRASE")
        isRequired = !signingKey.isNullOrBlank()
        if (!signingKey.isNullOrBlank() && !signingPassword.isNullOrBlank()) {
            if (!keyId.isNullOrBlank()) {
                useInMemoryPgpKeys(keyId, signingKey, signingPassword)
            } else {
                useInMemoryPgpKeys(signingKey, signingPassword)
            }
            sign(publishing.publications["release"])
        }
    }
}
