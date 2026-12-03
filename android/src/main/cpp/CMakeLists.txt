# FreeSched Android AAR native build (arm64-v8a, 16 KiB pages).
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(freesched_android LANGUAGES C CXX)

get_filename_component(FS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

add_library(freesched SHARED
  fs_jni.cpp
  ${FS_ROOT}/src/fs_topology.cpp
  ${FS_ROOT}/src/fs_dmabuf.cpp
  ${FS_ROOT}/src/fs_dmabuf_contpte.cpp
  ${FS_ROOT}/src/fs_mte.c
  ${FS_ROOT}/src/fs_governor.cpp
  ${FS_ROOT}/src/fs_router.cpp
  ${FS_ROOT}/src/fs_executor.cpp
  ${FS_ROOT}/src/fs_backend_openbuenos.cpp
  ${FS_ROOT}/src/fs_backend_vulkan_dmabuf.cpp
  ${FS_ROOT}/src/fs_vk_adreno_caps.c
  ${FS_ROOT}/src/fs_vk_adreno_spirv_embed.c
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
  ${FS_ROOT}/src/fs_iova_pool.cpp
  ${FS_ROOT}/src/freehexagon_session.c
  ${FS_ROOT}/src/freehexagon_vlut.c
  ${FS_ROOT}/src/freehexagon_fastrpc.c
)

target_include_directories(freesched PRIVATE ${FS_ROOT}/include ${FS_ROOT}/src)
target_compile_features(freesched PRIVATE cxx_std_17 c_std_11)
target_compile_options(freesched PRIVATE
  -Wall -Wextra -Werror -fvisibility=hidden
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions;-fno-rtti>
)

# 16 KiB ELF LOAD-segment alignment for Android 15+ 16 KiB-page devices.
target_link_options(freesched PRIVATE
  -Wl,-z,max-page-size=16384
  -Wl,-z,common-page-size=16384
)

find_library(LOG_LIB log REQUIRED)
# No vendor libraries: liblog/libm/libdl are platform libraries only.
target_link_libraries(freesched PRIVATE ${LOG_LIB} m ${CMAKE_DL_LIBS})
