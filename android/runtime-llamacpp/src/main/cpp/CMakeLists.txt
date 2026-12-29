# FreeSched runtime-llamacpp native build (arm64-v8a, 16 KiB pages).
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(freesched_llamacpp LANGUAGES C CXX)

get_filename_component(FS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
set(FS_DEPS_ROOT "${FS_ROOT}/runs/android-deps" CACHE PATH "Root directory for pinned Android runtime dependencies")
set(FREESCHED_LLAMACPP_DIR "${FS_DEPS_ROOT}/llama.cpp" CACHE PATH "Path to pinned llama.cpp source tree")
set(FREESCHED_VULKAN_INCLUDE_DIR "${FS_DEPS_ROOT}/vulkan-include" CACHE PATH "Path to matching Vulkan-Headers + Vulkan-Hpp include root")
set(FREESCHED_SPIRV_HEADERS_DIR "${FS_DEPS_ROOT}/SPIRV-Headers" CACHE PATH "Path to pinned SPIRV-Headers root")

if (NOT EXISTS "${FREESCHED_LLAMACPP_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "Missing llama.cpp at ${FREESCHED_LLAMACPP_DIR}. Run scripts/fetch-android-runtime-deps.sh")
endif()
if (NOT EXISTS "${FREESCHED_VULKAN_INCLUDE_DIR}/vulkan/vulkan.hpp")
  message(FATAL_ERROR "Missing Vulkan headers at ${FREESCHED_VULKAN_INCLUDE_DIR}. Run scripts/fetch-android-runtime-deps.sh")
endif()
if (NOT EXISTS "${FREESCHED_SPIRV_HEADERS_DIR}/include/spirv/unified1/spirv.hpp")
  message(FATAL_ERROR "Missing SPIRV-Headers at ${FREESCHED_SPIRV_HEADERS_DIR}. Run scripts/fetch-android-runtime-deps.sh")
endif()

# Enforce 16 KiB ELF LOAD alignment on every shared library built here (including ggml/llama).
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384")

# Locate host glslc from the Android NDK shader-tools.
find_program(FS_GLSLC
  NAMES glslc
  PATHS
    "${ANDROID_NDK}/shader-tools/darwin-x86_64"
    "${ANDROID_NDK}/shader-tools/linux-x86_64"
    "${ANDROID_NDK}/shader-tools/darwin-arm64"
  NO_DEFAULT_PATH
)
if (NOT FS_GLSLC)
  find_program(FS_GLSLC NAMES glslc)
endif()
if (NOT FS_GLSLC)
  message(FATAL_ERROR "glslc not found in ANDROID_NDK=${ANDROID_NDK}/shader-tools")
endif()
message(STATUS "freesched-llamacpp: using glslc=${FS_GLSLC}")

find_library(LOG_LIB log REQUIRED)
find_library(ANDROID_LIB android REQUIRED)

# Build the explicit fail-closed Vulkan ICD bridge (zero DT_NEEDED on libvulkan.so).
add_library(freesched_vk_bridge SHARED
  vk_icd_bridge.c
)
target_include_directories(freesched_vk_bridge
  PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  PRIVATE "${FREESCHED_VULKAN_INCLUDE_DIR}"
)
target_compile_features(freesched_vk_bridge PRIVATE c_std_11)
target_compile_options(freesched_vk_bridge PRIVATE -Wall -Wextra -Werror)
target_link_options(freesched_vk_bridge PRIVATE
  -Wl,-z,max-page-size=16384
  -Wl,-z,common-page-size=16384
  -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/vk_icd_bridge.map
)
target_link_libraries(freesched_vk_bridge PRIVATE ${LOG_LIB} ${CMAKE_DL_LIBS})

# Pre-seed Vulkan & SPIRV-Headers targets before llama.cpp's ggml-vulkan runs find_package().
set(Vulkan_FOUND TRUE CACHE BOOL "" FORCE)
set(Vulkan_INCLUDE_DIR "${FREESCHED_VULKAN_INCLUDE_DIR}" CACHE PATH "" FORCE)
set(Vulkan_INCLUDE_DIRS "${FREESCHED_VULKAN_INCLUDE_DIR}" CACHE PATH "" FORCE)
set(Vulkan_GLSLC_EXECUTABLE "${FS_GLSLC}" CACHE FILEPATH "" FORCE)
set(Vulkan_LIBRARY "freesched_vk_bridge" CACHE STRING "" FORCE)
set(Vulkan_LIBRARIES "freesched_vk_bridge" CACHE STRING "" FORCE)

# Provide a FindVulkan shim via CMAKE_MODULE_PATH so llama.cpp's find_package(Vulkan COMPONENTS glslc)
# resolves strictly to our fail-closed bridge and pinned headers, never to the NDK libvulkan.so stub.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/cmake-shims")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cmake-shims/FindVulkan.cmake" [=[
set(Vulkan_FOUND TRUE)
set(Vulkan_glslc_FOUND TRUE)
set(Vulkan_GLSLC_EXECUTABLE "${FS_GLSLC}")
set(Vulkan_INCLUDE_DIR "${FREESCHED_VULKAN_INCLUDE_DIR}")
set(Vulkan_INCLUDE_DIRS "${FREESCHED_VULKAN_INCLUDE_DIR}")
set(Vulkan_LIBRARY "freesched_vk_bridge")
set(Vulkan_LIBRARIES "freesched_vk_bridge")
if (NOT TARGET Vulkan::Vulkan)
  add_library(Vulkan::Vulkan INTERFACE IMPORTED)
  set_target_properties(Vulkan::Vulkan PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${FREESCHED_VULKAN_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "freesched_vk_bridge"
  )
endif()
]=])
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_BINARY_DIR}/cmake-shims")

# Provide SPIRV-Headers config target cleanly.
if (NOT TARGET SPIRV-Headers::SPIRV-Headers)
  add_library(SPIRV-Headers::SPIRV-Headers INTERFACE IMPORTED)
  set_target_properties(SPIRV-Headers::SPIRV-Headers PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${FREESCHED_SPIRV_HEADERS_DIR}/include"
  )
endif()
set(SPIRV-Headers_FOUND TRUE CACHE BOOL "" FORCE)
set(SPIRV-Headers_DIR "${FREESCHED_SPIRV_HEADERS_DIR}/cmake" CACHE PATH "" FORCE)
set(GGML_VULKAN_SPIRV_INCLUDE_DIR "${FREESCHED_SPIRV_HEADERS_DIR}/include" CACHE PATH "" FORCE)

# Configure llama.cpp for isolated CPU + ggml-vulkan dynamic backend loading on arm64-v8a.
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
set(GGML_CPU ON CACHE BOOL "" FORCE)
set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_SYSTEM_ARCH "ARM" CACHE STRING "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)

add_subdirectory("${FREESCHED_LLAMACPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/build-llama")

# Dynamic GGML ACCEL plugin wrapping libfreesched.so's frozen 6-symbol fs_priv_sme2_*_v1 ABI.
add_library(ggml-freesched SHARED
  ggml_freesched_sme2.cpp
)
target_include_directories(ggml-freesched PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(ggml-freesched SYSTEM PRIVATE
  "${FREESCHED_LLAMACPP_DIR}/ggml/include"
  "${FREESCHED_LLAMACPP_DIR}/ggml/src"
)
target_compile_definitions(ggml-freesched PRIVATE GGML_BACKEND_SHARED GGML_BACKEND_BUILD GGML_BACKEND_DL)
target_compile_features(ggml-freesched PRIVATE cxx_std_17)
target_compile_options(ggml-freesched PRIVATE
  -Wall -Wextra -Werror -Wno-deprecated-declarations
)
target_link_options(ggml-freesched PRIVATE
  -Wl,-z,max-page-size=16384
  -Wl,-z,common-page-size=16384
)
target_link_libraries(ggml-freesched PRIVATE
  ggml
  ggml-base
  ${LOG_LIB}
  ${CMAKE_DL_LIBS}
)

add_library(freesched_llamacpp SHARED
  llamacpp_jni.cpp
)
target_include_directories(freesched_llamacpp PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${FREESCHED_LLAMACPP_DIR}/include"
  "${FREESCHED_LLAMACPP_DIR}/ggml/include"
)
target_compile_features(freesched_llamacpp PRIVATE cxx_std_17)
target_compile_options(freesched_llamacpp PRIVATE
  -Wall -Wextra -Werror -Wno-deprecated-declarations
)
target_link_options(freesched_llamacpp PRIVATE
  -Wl,-z,max-page-size=16384
  -Wl,-z,common-page-size=16384
)
target_link_libraries(freesched_llamacpp PRIVATE
  llama
  ggml
  ggml-base
  freesched_vk_bridge
  ggml-freesched
  ${LOG_LIB}
  ${ANDROID_LIB}
)
