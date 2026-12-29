# FreeSched Android AAR native build (arm64-v8a, 16 KiB pages).
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(freesched_android LANGUAGES C CXX)

get_filename_component(FS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)

add_library(freesched SHARED
  fs_jni.cpp
  ${FS_ROOT}/src/fs_topology.cpp
  ${FS_ROOT}/src/fs_dmabuf.cpp
  ${FS_ROOT}/src/fs_dmabuf_contpte.cpp
  ${FS_ROOT}/src/fs_mte.c
  ${FS_ROOT}/src/fs_governor.cpp
  ${FS_ROOT}/src/fs_router.cpp
  ${FS_ROOT}/src/fs_cell_router.cpp
  ${FS_ROOT}/src/fs_executor.cpp
  ${FS_ROOT}/src/fs_backend_freetpu.cpp
  ${FS_ROOT}/src/fs_backend_vulkan_dmabuf.cpp
  ${FS_ROOT}/src/fs_backend_sme2.cpp
  ${FS_ROOT}/src/fs_sme2_kernels.cpp
  ${FS_ROOT}/src/fs_vk_adreno_caps.c
  ${FS_ROOT}/src/fs_vk_adreno_spirv_embed.c
  ${FS_ROOT}/src/fs_vk_volcanic_spirv_embed.c
  ${FS_ROOT}/src/ggml_freesilicon.cpp
  ${FS_ROOT}/src/pc_gguf.cpp
  ${FS_ROOT}/src/pc_kv_ring.cpp
  ${FS_ROOT}/src/pc_soa_neon.cpp
  ${FS_ROOT}/src/pc_dmabuf_graph.cpp
  ${FS_ROOT}/src/fs_fspack.cpp
  ${FS_ROOT}/src/fs_moe_stream.cpp
  ${FS_ROOT}/src/fs_kv_slack_ring.cpp
  ${FS_ROOT}/src/fs_route_replay.cpp
  ${FS_ROOT}/src/fs_android_sdk.cpp
  ${FS_ROOT}/src/fs_android_ahb_nnapi.cpp
  ${FS_ROOT}/src/fs_thermal_calendar.cpp
  ${FS_ROOT}/src/fs_iova_pool.cpp
  ${FS_ROOT}/src/freehexagon_session.c
  ${FS_ROOT}/src/freehexagon_vlut.c
  ${FS_ROOT}/src/freehexagon_fastrpc.c
)

set(FREESCHED_FREETPU_DIR "" CACHE PATH "Optional libfreetpu root (freesilicon/freetpu) for direct EdgeTPU/FreeTile linkage")
set(_FREESCHED_TPU_DIR "${FREESCHED_FREETPU_DIR}")
if (NOT _FREESCHED_TPU_DIR AND DEFINED FREETPU_ROOT AND NOT "${FREETPU_ROOT}" STREQUAL "")
  set(_FREESCHED_TPU_DIR "${FREETPU_ROOT}")
elseif (NOT _FREESCHED_TPU_DIR AND DEFINED FREETPU_DIR AND NOT "${FREETPU_DIR}" STREQUAL "")
  set(_FREESCHED_TPU_DIR "${FREETPU_DIR}")
endif()

target_include_directories(freesched PRIVATE ${FS_ROOT}/include ${FS_ROOT}/src)
target_compile_features(freesched PRIVATE cxx_std_17 c_std_11)
target_compile_options(freesched PRIVATE
  -Wall -Wextra -Werror
  $<$<COMPILE_LANGUAGE:CXX>:-fvisibility-inlines-hidden;-fno-exceptions;-fno-rtti>
)

# 16 KiB ELF LOAD-segment alignment for Android 15+ 16 KiB-page devices,
# with an explicit version script exporting JNI, public C API, and the
# frozen 6-symbol internal SME2 bridge ABI for CPU_FREESCHED_SME2 extra_buffer_type.
target_link_options(freesched PRIVATE
  -Wl,-z,max-page-size=16384
  -Wl,-z,common-page-size=16384
  -Wl,--undefined=fs_priv_sme2_supports_v1
  -Wl,--undefined=fs_priv_sme2_mul_mat_v1
  -Wl,--undefined=fs_priv_sme2_packed_size_v1
  -Wl,--undefined=fs_priv_sme2_pack_weights_v1
  -Wl,--undefined=fs_priv_sme2_mul_mat_packed_v1
  -Wl,--undefined=fs_priv_sme2_gemv_packed_slice_v1
  -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/freesched.map
)

find_library(LOG_LIB log REQUIRED)

if (_FREESCHED_TPU_DIR)
  find_path(_FREESCHED_FREETPU_INCLUDE
    NAMES freetpu.h
    PATHS
      "${_FREESCHED_TPU_DIR}/include"
      "${_FREESCHED_TPU_DIR}/libfreetpu/include"
      "${_FREESCHED_TPU_DIR}"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
  find_library(_FREESCHED_FREETPU_LIB
    NAMES freetpu
    PATHS
      "${_FREESCHED_TPU_DIR}/lib"
      "${_FREESCHED_TPU_DIR}/build/android-arm64"
      "${_FREESCHED_TPU_DIR}/build/linux-arm64"
      "${_FREESCHED_TPU_DIR}/build/host"
      "${_FREESCHED_TPU_DIR}/build"
      "${_FREESCHED_TPU_DIR}"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
  if (_FREESCHED_FREETPU_INCLUDE AND _FREESCHED_FREETPU_LIB)
    message(STATUS "freesched-android: linking static libfreetpu (${_FREESCHED_FREETPU_LIB})")
    target_compile_definitions(freesched PRIVATE FREESCHED_HAVE_LIBFREETPU=1)
    target_include_directories(freesched PRIVATE "${_FREESCHED_FREETPU_INCLUDE}")
    target_link_libraries(freesched PRIVATE "${_FREESCHED_FREETPU_LIB}")
  else()
    message(FATAL_ERROR "FREESCHED_FREETPU_DIR='${_FREESCHED_TPU_DIR}' missing freetpu.h or libfreetpu")
  endif()
endif()
# No vendor libraries: liblog/libm/libdl are platform libraries only.
target_link_libraries(freesched PRIVATE ${LOG_LIB} m ${CMAKE_DL_LIBS})
