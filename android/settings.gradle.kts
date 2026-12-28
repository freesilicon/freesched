// Copyright 2026 FreeSilicon Contributors
// SPDX-License-Identifier: Apache-2.0
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
        maven {
            name = "FreeSchedLocalStaging"
            url = uri(file("freesched-sdk/build/maven-bundle"))
        }
    }
}

rootProject.name = "freesched-android"

include(":freesched-sdk")
include(":runtime-llamacpp")
include(":freepvr-icd")
include(":workbench-app")
include(":sample-consumer")
