# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(freesched VERSION 0.2.0 LANGUAGES C CXX)

# Resolves to nothing on Android: Bionic keeps pthreads in libc and has no libpthread.
find_package(Threads REQUIRED)

option(FREESCHED_BUILD_TESTS "Build freesched C11/C++17 tests and benchmark" ON)
option(FREESCHED_BUILD_TOOLS "Build freesched CLI tools" ON)
option(FS_GOV_EXPERIMENTAL "Enable experimental ADPF/ARR/LMKD/SVE2 governor modules" OFF)
option(FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE
       "Compile in opt-in unsafe prctl(PR_SET_TAGGED_ADDR_CTRL, 0) helper" OFF)
set(FREESCHED_FREETPU_DIR "" CACHE PATH "Optional libfreetpu root (freesilicon/freetpu) for direct EdgeTPU/FreeTile linkage")
set(_FREESCHED_TPU_DIR "${FREESCHED_FREETPU_DIR}")
if (NOT _FREESCHED_TPU_DIR AND DEFINED FREETPU_ROOT AND NOT "${FREETPU_ROOT}" STREQUAL "")
  set(_FREESCHED_TPU_DIR "${FREETPU_ROOT}")
elseif (NOT _FREESCHED_TPU_DIR AND DEFINED FREETPU_DIR AND NOT "${FREETPU_DIR}" STREQUAL "")
  set(_FREESCHED_TPU_DIR "${FREETPU_DIR}")
endif()

add_library(freesched STATIC
  src/fs_topology.cpp
  src/fs_dmabuf.cpp
  src/fs_router.cpp
  src/fs_cell_router.cpp
  src/fs_executor.cpp
  src/fs_backend_freetpu.cpp
  src/fs_backend_vulkan_dmabuf.cpp
  src/fs_backend_sme2.cpp
  src/fs_sme2_kernels.cpp
  src/fs_vk_adreno_caps.c
  src/fs_vk_adreno_spirv_embed.c
  src/fs_vk_volcanic_spirv_embed.c
  src/ggml_freesilicon.cpp
  src/pc_gguf.cpp
  src/pc_kv_ring.cpp
  src/pc_soa_neon.cpp
  src/pc_dmabuf_graph.cpp
  src/fs_fspack.cpp
  src/fs_moe_stream.cpp
  src/fs_kv_slack_ring.cpp
  src/fs_route_replay.cpp
  src/fs_android_sdk.cpp
  src/fs_android_ahb_nnapi.cpp
  src/fs_thermal_calendar.cpp
  src/fs_iova_pool.cpp
  src/fs_dmabuf_contpte.cpp
  src/fs_governor.cpp
  src/fs_mte.c
  src/freehexagon_session.c
  src/freehexagon_vlut.c
  src/freehexagon_fastrpc.c
)

add_library(freesched::freesched ALIAS freesched)

if (ANDROID)
  add_library(freesched_jni SHARED android/freesched-sdk/src/main/cpp/fs_jni.cpp)
  target_link_libraries(freesched_jni PRIVATE freesched log)
  target_compile_features(freesched_jni PRIVATE cxx_std_17)
  target_compile_options(freesched_jni PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  target_link_options(freesched_jni PRIVATE
    -Wl,-z,max-page-size=16384
    -Wl,-z,common-page-size=16384
    -Wl,--undefined=fs_priv_sme2_supports_v1
    -Wl,--undefined=fs_priv_sme2_mul_mat_v1
    -Wl,--undefined=fs_priv_sme2_packed_size_v1
    -Wl,--undefined=fs_priv_sme2_pack_weights_v1
    -Wl,--undefined=fs_priv_sme2_mul_mat_packed_v1
    -Wl,--undefined=fs_priv_sme2_gemv_packed_slice_v1
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/android/freesched-sdk/src/main/cpp/freesched.map)
  set_target_properties(freesched_jni PROPERTIES OUTPUT_NAME freesched)
endif()

target_compile_features(freesched PRIVATE cxx_std_17 c_std_11)
set_source_files_properties(src/freehexagon_session.c src/freehexagon_vlut.c
  src/freehexagon_fastrpc.c src/fs_vk_adreno_spirv_embed.c
  src/fs_vk_volcanic_spirv_embed.c
  src/fs_mte.c src/fs_dmabuf_contpte.cpp src/fs_governor.cpp
  PROPERTIES COMPILE_OPTIONS "-Wpedantic")
target_compile_definitions(freesched
  PUBLIC
    FS_GOV_EXPERIMENTAL=$<IF:$<BOOL:${FS_GOV_EXPERIMENTAL}>,1,0>
    FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE=$<IF:$<BOOL:${FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE}>,1,0>
)
target_compile_options(freesched PRIVATE
  -Wall -Wextra -Werror
  $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions;-fno-rtti>
)

target_include_directories(freesched
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if (UNIX AND NOT APPLE)
  if (ANDROID)
    find_library(ANDROID_LIB android REQUIRED)
    target_link_libraries(freesched PUBLIC m ${CMAKE_DL_LIBS} ${ANDROID_LIB})
  else()
    target_link_libraries(freesched PUBLIC m pthread ${CMAKE_DL_LIBS})
  endif()
elseif (APPLE)
  target_link_libraries(freesched PUBLIC m)
endif()

if (_FREESCHED_TPU_DIR)
  find_path(_FREESCHED_FREETPU_INCLUDE
    NAMES freetpu.h
    PATHS
      "${_FREESCHED_TPU_DIR}/include"
      "${_FREESCHED_TPU_DIR}/libfreetpu/include"
      "${_FREESCHED_TPU_DIR}"
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
  if (APPLE)
    set(_FREESCHED_FREETPU_LIB_PATHS
      "${_FREESCHED_TPU_DIR}/lib"
      "${_FREESCHED_TPU_DIR}/build/host"
      "${_FREESCHED_TPU_DIR}/build"
      "${_FREESCHED_TPU_DIR}")
  else()
    set(_FREESCHED_FREETPU_LIB_PATHS
      "${_FREESCHED_TPU_DIR}/lib"
      "${_FREESCHED_TPU_DIR}/build/android-arm64"
      "${_FREESCHED_TPU_DIR}/build/linux-arm64"
      "${_FREESCHED_TPU_DIR}/build/host"
      "${_FREESCHED_TPU_DIR}/build"
      "${_FREESCHED_TPU_DIR}")
  endif()
  find_library(_FREESCHED_FREETPU_LIB
    NAMES freetpu
    PATHS ${_FREESCHED_FREETPU_LIB_PATHS}
    NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
  if (_FREESCHED_FREETPU_INCLUDE AND _FREESCHED_FREETPU_LIB)
    message(STATUS "freesched: linking static libfreetpu (${_FREESCHED_FREETPU_LIB})")
    target_compile_definitions(freesched PRIVATE FREESCHED_HAVE_LIBFREETPU=1)
    target_include_directories(freesched PRIVATE "${_FREESCHED_FREETPU_INCLUDE}")
    target_link_libraries(freesched PUBLIC "${_FREESCHED_FREETPU_LIB}")
  else()
    message(FATAL_ERROR "FREESCHED_FREETPU_DIR='${_FREESCHED_TPU_DIR}' missing freetpu.h or libfreetpu")
  endif()
endif()

if (FREESCHED_BUILD_TOOLS)
add_executable(freesched_dmabuf_smoke tools/freesched_dmabuf_smoke.cpp)
target_link_libraries(freesched_dmabuf_smoke PRIVATE freesched)
target_compile_features(freesched_dmabuf_smoke PRIVATE cxx_std_17)
target_compile_options(freesched_dmabuf_smoke PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)

add_executable(volcanic_tpu_dmabuf_bench tools/volcanic_tpu_dmabuf_bench.cpp)
target_link_libraries(volcanic_tpu_dmabuf_bench PRIVATE freesched)
target_compile_features(volcanic_tpu_dmabuf_bench PRIVATE cxx_std_17)
target_compile_options(volcanic_tpu_dmabuf_bench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
if (_FREESCHED_FREETPU_INCLUDE AND _FREESCHED_FREETPU_LIB)
  target_compile_definitions(volcanic_tpu_dmabuf_bench PRIVATE FREESCHED_HAVE_LIBFREETPU=1)
  target_include_directories(volcanic_tpu_dmabuf_bench PRIVATE "${_FREESCHED_FREETPU_INCLUDE}")
endif()

add_executable(volcanic_tpu_token_loop_bench tools/volcanic_tpu_token_loop_bench.cpp)
target_link_libraries(volcanic_tpu_token_loop_bench PRIVATE freesched)
target_include_directories(volcanic_tpu_token_loop_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_compile_features(volcanic_tpu_token_loop_bench PRIVATE cxx_std_17)
target_compile_options(volcanic_tpu_token_loop_bench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
if (_FREESCHED_FREETPU_INCLUDE AND _FREESCHED_FREETPU_LIB)
  target_compile_definitions(volcanic_tpu_token_loop_bench PRIVATE FREESCHED_HAVE_LIBFREETPU=1)
  target_include_directories(volcanic_tpu_token_loop_bench PRIVATE "${_FREESCHED_FREETPU_INCLUDE}")
endif()
if (ANDROID)
  target_link_options(volcanic_tpu_token_loop_bench PRIVATE -static-libstdc++ -Wl,-z,max-page-size=16384)
endif()

add_executable(fs_live_adapter_bench tools/fs_live_adapter_bench.cpp)
target_link_libraries(fs_live_adapter_bench PRIVATE freesched)
target_include_directories(fs_live_adapter_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(fs_live_adapter_bench PRIVATE cxx_std_17)
target_compile_options(fs_live_adapter_bench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
if (_FREESCHED_FREETPU_INCLUDE AND _FREESCHED_FREETPU_LIB)
  target_compile_definitions(fs_live_adapter_bench PRIVATE FREESCHED_HAVE_LIBFREETPU=1)
  target_include_directories(fs_live_adapter_bench PRIVATE "${_FREESCHED_FREETPU_INCLUDE}")
endif()
if (ANDROID)
  target_link_options(fs_live_adapter_bench PRIVATE -static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
endif()

add_executable(adreno663_vk_dmabuf_probe
  tools/adreno663_vk_dmabuf_probe.c
  src/fs_vk_adreno_caps.c
)
target_include_directories(adreno663_vk_dmabuf_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(adreno663_vk_dmabuf_probe PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_compile_options(adreno663_vk_dmabuf_probe PRIVATE -Wall -Wextra -Werror)
if (UNIX AND NOT APPLE)
  target_link_libraries(adreno663_vk_dmabuf_probe PRIVATE m ${CMAKE_DL_LIBS})
elseif (APPLE)
  target_link_libraries(adreno663_vk_dmabuf_probe PRIVATE m)
endif()

add_executable(adreno663_spirv_bench tools/adreno663_spirv_bench.c)
target_link_libraries(adreno663_spirv_bench PRIVATE freesched)
set_target_properties(adreno663_spirv_bench PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_compile_options(adreno663_spirv_bench PRIVATE -Wall -Wextra -Werror -pedantic)

add_executable(pocketcoder-run tools/pocketcoder_run.cpp)
target_link_libraries(pocketcoder-run PRIVATE freesched)
target_compile_features(pocketcoder-run PRIVATE cxx_std_17)
target_compile_options(pocketcoder-run PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)

add_executable(freesched_moe_bench tools/freesched_moe_bench.cpp)
target_link_libraries(freesched_moe_bench PRIVATE freesched)
target_compile_features(freesched_moe_bench PRIVATE cxx_std_17)
target_compile_options(freesched_moe_bench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)

add_executable(fs_route_replay tools/fs_route_replay.cpp)
target_link_libraries(fs_route_replay PRIVATE freesched)
target_compile_features(fs_route_replay PRIVATE cxx_std_17)
target_compile_options(fs_route_replay PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
if (ANDROID)
  target_link_options(fs_route_replay PRIVATE -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
endif()

add_executable(fsbench tools/fsbench.cpp)
target_link_libraries(fsbench PRIVATE freesched)
target_compile_features(fsbench PRIVATE cxx_std_17)
target_compile_options(fsbench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
if (ANDROID)
  target_link_options(fsbench PRIVATE -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
endif()

add_executable(ggml_zerocopy_example tools/ggml_zerocopy_example.cpp)
target_link_libraries(ggml_zerocopy_example PRIVATE freesched)
target_compile_features(ggml_zerocopy_example PRIVATE cxx_std_17)
target_compile_options(ggml_zerocopy_example PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)

add_executable(fs_coherency_sweep tools/fs_coherency_sweep.cpp)
target_link_libraries(fs_coherency_sweep PRIVATE freesched)
target_compile_features(fs_coherency_sweep PRIVATE cxx_std_17)
target_compile_options(fs_coherency_sweep PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
if (ANDROID)
  target_link_options(fs_coherency_sweep PRIVATE -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
endif()

# Standalone live-silicon test tool: links only the FreeHexagon C11
# translation units so it also cross-compiles on its own for aarch64.
add_executable(freehexagon_vlut_live
  tools/freehexagon_vlut_live.c
  src/freehexagon_session.c
  src/freehexagon_vlut.c
  src/freehexagon_fastrpc.c
)
target_include_directories(freehexagon_vlut_live PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(freehexagon_vlut_live PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_compile_options(freehexagon_vlut_live PRIVATE -Wall -Wextra -Werror -pedantic)
if (UNIX AND NOT APPLE)
  target_link_libraries(freehexagon_vlut_live PRIVATE m Threads::Threads)
elseif (APPLE)
  target_link_libraries(freehexagon_vlut_live PRIVATE m)
endif()

add_executable(fs_probe tools/fs_probe.cpp)
target_link_libraries(fs_probe PRIVATE freesched::freesched)
target_compile_features(fs_probe PRIVATE cxx_std_17)
target_compile_options(fs_probe PRIVATE -Wall -Wextra -Werror -Wpedantic -fno-exceptions -fno-rtti)

add_executable(fs_cell_bench tools/fs_cell_bench.cpp)
target_link_libraries(fs_cell_bench PRIVATE freesched)
target_compile_features(fs_cell_bench PRIVATE cxx_std_17)
target_compile_options(fs_cell_bench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
if (ANDROID)
  target_link_options(fs_cell_bench PRIVATE -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
endif()
endif()

if (FREESCHED_BUILD_TESTS)
  enable_testing()
  if (FREESCHED_BUILD_TOOLS)
  add_test(NAME freesched_dmabuf_smoke COMMAND freesched_dmabuf_smoke --profile laguna --mock --json)
  add_test(NAME volcanic_tpu_dmabuf_bench_mock COMMAND volcanic_tpu_dmabuf_bench --mock --m-pre 4 --k 512 --n 512 --json)
  # Token-loop bench tests rely on the exit code (0 only when the top-level
  # result passes). Never use PASS_REGULAR_EXPRESSION here: it makes CTest
  # ignore the exit code, and an unanchored "pass":true also matches nested arm
  # objects. Content checks go through ctest_run_expect.cmake (exit 0 AND match).
  set(_FS_RUN_EXPECT ${CMAKE_CURRENT_SOURCE_DIR}/tests/ctest_run_expect.cmake)
  # CTest prefixes CMAKE_CROSSCOMPILING_EMULATOR (only when CMAKE_CROSSCOMPILING)
  # to tests whose COMMAND names an executable target. Wrapped tests (cmake -P
  # ctest_run_expect.cmake, python3 token_loop_json_check.py) launch
  # $<TARGET_FILE:...> themselves, so the emulator and its arguments are passed
  # through explicitly: '|'-joined as -DEMULATOR= for the CMake wrapper, and one
  # --emulator-arg=<arg> per list element for the Python checker.
  set(_FS_EMU "")
  if (CMAKE_CROSSCOMPILING AND CMAKE_CROSSCOMPILING_EMULATOR)
    set(_FS_EMU ${CMAKE_CROSSCOMPILING_EMULATOR})
  endif()
  string(JOIN "|" _FS_EMU_PIPE ${_FS_EMU})
  set(_FS_EMU_PY "")
  foreach(_fs_emu_arg IN LISTS _FS_EMU)
    list(APPEND _FS_EMU_PY "--emulator-arg=${_fs_emu_arg}")
  endforeach()
  add_test(NAME volcanic_tpu_token_loop_bench_mock
    COMMAND ${CMAKE_COMMAND}
            "-DCMD=$<TARGET_FILE:volcanic_tpu_token_loop_bench>|--mock|--layers|12|--tokens|64|--d|512|--json"
            "-DEXPECT_REGEX=^[{]\"pass\":true,\"mode\":\"mock\""
            "-DEMULATOR=${_FS_EMU_PIPE}"
            -P ${_FS_RUN_EXPECT})
  add_test(NAME volcanic_tpu_token_loop_bench_mock_riif_d1024
    COMMAND volcanic_tpu_token_loop_bench --mock --layers 4 --tokens 8 --d 1024 --arms sync_file,r_iif --require-iif --json)
  add_test(NAME volcanic_tpu_token_loop_iif_probe_absent
    COMMAND ${CMAKE_COMMAND}
            "-DCMD=$<TARGET_FILE:volcanic_tpu_token_loop_bench>|--iif-probe-only|--iif-dev|/nonexistent-freesched-iif-node"
            "-DEXPECT_REGEX=\"usable\":false.*\"bridge_dma_ok\":false.*\"abi\":\"google-iif-uapi\",\"ioctl_create\":\"0xc0086900\",\"ioctl_submit_signaler\":\"0x6981\",\"ioctl_signal\":\"0xc0086982\""
            "-DEMULATOR=${_FS_EMU_PIPE}"
            -P ${_FS_RUN_EXPECT})
  add_test(NAME volcanic_tpu_token_loop_bench_mock_nnapi_quant8
    COMMAND ${CMAKE_COMMAND}
            "-DCMD=$<TARGET_FILE:volcanic_tpu_token_loop_bench>|--mock|--tpu-backend|nnapi|--layers|12|--tokens|32|--d|512|--json"
            "-DEXPECT_REGEX=^[{]\"pass\":true,\"mode\":\"mock\",\"executor\":\"mock_cpu_nnapi_quant8\".*\"tpu_numerics\":\"quant8_asymm_conv1x1\""
            "-DEMULATOR=${_FS_EMU_PIPE}"
            -P ${_FS_RUN_EXPECT})
  # d2048 smoke: exit code only (the bench exits 1 unless the top-level result passes).
  add_test(NAME volcanic_tpu_token_loop_bench_mock_nnapi_quant8_d2048
    COMMAND volcanic_tpu_token_loop_bench --mock --tpu-backend nnapi --layers 8 --tokens 4 --d 2048
            --arms host_staged,sync_file_poll,r_iif --require-iif --json)
  # Negative: both arms pass ("pass":true in nested arm objects) but --require-iif
  # rejects the run without r_iif, so the top-level result and exit code fail.
  add_test(NAME volcanic_tpu_token_loop_bench_mock_nnapi_quant8_d2048_require_iif_rejects
    COMMAND volcanic_tpu_token_loop_bench --mock --tpu-backend nnapi --layers 8 --tokens 4 --d 2048
            --arms host_staged,sync_file_poll --require-iif --json)
  set_tests_properties(volcanic_tpu_token_loop_bench_mock_nnapi_quant8_d2048_require_iif_rejects
    PROPERTIES WILL_FAIL TRUE)
  add_test(NAME volcanic_tpu_token_loop_bench_rejects_bad_backend
    COMMAND volcanic_tpu_token_loop_bench --mock --tpu-backend bogus --json)
  set_tests_properties(volcanic_tpu_token_loop_bench_rejects_bad_backend PROPERTIES WILL_FAIL TRUE)
  add_test(NAME volcanic_tpu_token_loop_bench_rejects_bad_dims
    COMMAND volcanic_tpu_token_loop_bench --mock --d 500 --json)
  set_tests_properties(volcanic_tpu_token_loop_bench_rejects_bad_dims PROPERTIES WILL_FAIL TRUE)
  add_test(NAME volcanic_tpu_token_loop_bench_require_iif_needs_riif
    COMMAND volcanic_tpu_token_loop_bench --mock --layers 2 --tokens 2 --d 512 --arms sync_file_poll --require-iif --json)
  set_tests_properties(volcanic_tpu_token_loop_bench_require_iif_needs_riif PROPERTIES WILL_FAIL TRUE)
  # Strict numeric CLI parsing: each malformed value must be rejected (exit 2, see the
  # badargs Python check for the exact code). The first value carries U+2212 MINUS SIGN.
  foreach(_fs_bad IN ITEMS "odpm_unicode_minus|--odpm-unit-j|1e−6" "odpm_zero|--odpm-unit-j|0"
                           "odpm_nan|--odpm-unit-j|nan" "layers_trailing|--layers|12x")
    string(REPLACE "|" ";" _fs_bad_l "${_fs_bad}")
    list(GET _fs_bad_l 0 _fs_bad_name)
    list(GET _fs_bad_l 1 _fs_bad_opt)
    list(GET _fs_bad_l 2 _fs_bad_val)
    add_test(NAME volcanic_tpu_token_loop_bench_rejects_${_fs_bad_name}
      COMMAND volcanic_tpu_token_loop_bench --mock --layers 2 --tokens 2 ${_fs_bad_opt} ${_fs_bad_val} --json)
    set_tests_properties(volcanic_tpu_token_loop_bench_rejects_${_fs_bad_name} PROPERTIES WILL_FAIL TRUE)
  endforeach()
  add_executable(test_token_loop_riif tests/test_token_loop_riif.cpp)
  target_include_directories(test_token_loop_riif PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools
                             ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(test_token_loop_riif PRIVATE cxx_std_17)
  target_compile_options(test_token_loop_riif PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_token_loop_riif COMMAND test_token_loop_riif)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if (Python3_FOUND)
    # Strict JSON (inf/nan rejected): non-finite diagnostics become null, and the
    # mock bench output parses with a true top-level pass.
    add_test(NAME test_token_loop_riif_nonfinite_json
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/token_loop_json_check.py ${_FS_EMU_PY} nonfinite
              $<TARGET_FILE:test_token_loop_riif>)
    add_test(NAME test_token_loop_riif_hostile_iif_dev_json
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/token_loop_json_check.py ${_FS_EMU_PY} escape
              $<TARGET_FILE:test_token_loop_riif>)
    add_test(NAME volcanic_tpu_token_loop_iif_probe_hostile_dev_json
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/token_loop_json_check.py ${_FS_EMU_PY} probe
              $<TARGET_FILE:volcanic_tpu_token_loop_bench>)
    add_test(NAME volcanic_tpu_token_loop_bench_failure_recovery
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/token_loop_json_check.py ${_FS_EMU_PY} recover
              $<TARGET_FILE:volcanic_tpu_token_loop_bench>)
    add_test(NAME volcanic_tpu_token_loop_bench_mock_never_opens_iif
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/token_loop_json_check.py ${_FS_EMU_PY} mockiif
              $<TARGET_FILE:volcanic_tpu_token_loop_bench>)
    add_test(NAME volcanic_tpu_token_loop_bench_strict_args_exit2
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/token_loop_json_check.py ${_FS_EMU_PY} badargs
              $<TARGET_FILE:volcanic_tpu_token_loop_bench>)
    add_test(NAME token_loop_proof_scripts_unit
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/token_loop_json_check.py scripts
              ${CMAKE_CURRENT_SOURCE_DIR}/proof/tensor-g6-gpu-edgetpu-riif-token-loop)
    add_test(NAME token_loop_proof_receipt_reconciled
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/scripts/token_loop_receipt.py check
              ${CMAKE_CURRENT_SOURCE_DIR}/proof/tensor-g6-gpu-edgetpu-riif-token-loop)
    add_test(NAME volcanic_tpu_token_loop_bench_mock_json_valid
      COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/token_loop_json_check.py ${_FS_EMU_PY} bench
              $<TARGET_FILE:volcanic_tpu_token_loop_bench> --mock --tpu-backend nnapi --layers 4 --tokens 4 --d 512
              --require-iif --json)
  endif()
  add_test(NAME freesched_dmabuf_smoke_iq9075 COMMAND freesched_dmabuf_smoke --profile iq9075 --mock --json)
  add_test(NAME adreno663_vk_dmabuf_probe_mock COMMAND adreno663_vk_dmabuf_probe --mock --json)
  add_test(NAME pocketcoder_run_bench_synthetic COMMAND pocketcoder-run --bench-synthetic --iters 20)
  add_test(NAME freesched_moe_bench_smoke COMMAND freesched_moe_bench --experts 80 --expert-kib 256 --steps 60)
  add_test(NAME ggml_zerocopy_example COMMAND ggml_zerocopy_example --self-test)
  add_test(NAME fs_probe_smoke COMMAND fs_probe)
  endif()

  add_executable(test_adreno663_probe tests/test_adreno663_probe.c src/fs_vk_adreno_caps.c)
  target_include_directories(test_adreno663_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(test_adreno663_probe PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_adreno663_probe PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(test_adreno663_probe PRIVATE m ${CMAKE_DL_LIBS})
  elseif (APPLE)
    target_link_libraries(test_adreno663_probe PRIVATE m)
  endif()
  add_test(NAME test_adreno663_probe COMMAND test_adreno663_probe)

  add_executable(test_adreno663_spirv tests/test_adreno663_spirv.c)
  target_link_libraries(test_adreno663_spirv PRIVATE freesched)
  set_target_properties(test_adreno663_spirv PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_adreno663_spirv PRIVATE -Wall -Wextra -Werror -pedantic)
  add_test(NAME test_adreno663_spirv COMMAND test_adreno663_spirv)
  add_test(NAME adreno663_spirv_bench_mock
    COMMAND adreno663_spirv_bench --mock --warmup 1 --iters 2 --batch-dispatches 4 --json)

  add_executable(test_adreno663_iq9075 tests/test_adreno663_iq9075.cpp)
  target_link_libraries(test_adreno663_iq9075 PRIVATE freesched)
  target_compile_features(test_adreno663_iq9075 PRIVATE cxx_std_17)
  target_compile_options(test_adreno663_iq9075 PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_adreno663_iq9075 COMMAND test_adreno663_iq9075)

  add_executable(test_c11_abi tests/test_c11_abi.c)
  target_link_libraries(test_c11_abi PRIVATE freesched)
  set_target_properties(test_c11_abi PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_c11_abi PRIVATE -Wall -Wextra -Werror)
  add_test(NAME test_c11_abi COMMAND test_c11_abi)

  add_executable(test_freehexagon tests/test_freehexagon.c)
  target_link_libraries(test_freehexagon PRIVATE freesched)
  set_target_properties(test_freehexagon PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_freehexagon PRIVATE -Wall -Wextra -Werror -pedantic)
  add_test(NAME test_freehexagon COMMAND test_freehexagon)

  add_executable(test_freehexagon_fastrpc tests/test_freehexagon_fastrpc.c)
  target_link_libraries(test_freehexagon_fastrpc PRIVATE freesched)
  set_target_properties(test_freehexagon_fastrpc PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_freehexagon_fastrpc PRIVATE -Wall -Wextra -Werror -pedantic)
  add_test(NAME test_freehexagon_fastrpc COMMAND test_freehexagon_fastrpc)
  add_test(NAME freehexagon_vlut_live_mock_dual
    COMMAND freehexagon_vlut_live --mock dual --json)

  # Standalone DSP skeleton host test + dual-HTP bench: link the skeleton TU
  # directly (never via libfreesched) so the host library stays collision-free.
  add_executable(test_freehexagon_dsp_skel tests/test_freehexagon_dsp_skel.c src/freehexagon_vlut_skel.c)
  target_include_directories(test_freehexagon_dsp_skel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(test_freehexagon_dsp_skel PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_freehexagon_dsp_skel PRIVATE -Wall -Wextra -Werror -pedantic)
  if (UNIX AND NOT APPLE)
    target_link_libraries(test_freehexagon_dsp_skel PRIVATE m Threads::Threads)
  elseif (APPLE)
    target_link_libraries(test_freehexagon_dsp_skel PRIVATE m)
  endif()
  add_test(NAME test_freehexagon_dsp_skel COMMAND test_freehexagon_dsp_skel)

  add_executable(freehexagon_dsp_bench tools/freehexagon_dsp_bench.c src/freehexagon_vlut_skel.c)
  target_include_directories(freehexagon_dsp_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(freehexagon_dsp_bench PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(freehexagon_dsp_bench PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(freehexagon_dsp_bench PRIVATE m Threads::Threads ${CMAKE_DL_LIBS})
  elseif (APPLE)
    target_link_libraries(freehexagon_dsp_bench PRIVATE m)
  endif()
  add_test(NAME freehexagon_dsp_bench_mock
    COMMAND freehexagon_dsp_bench --transport mock --probe-gdsp --iters 2 --json)

  add_executable(test_freehexagon_llm tests/test_freehexagon_llm.c src/freehexagon_llm_skel.c)
  target_include_directories(test_freehexagon_llm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(test_freehexagon_llm PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_freehexagon_llm PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(test_freehexagon_llm PRIVATE m Threads::Threads)
  elseif (APPLE)
    target_link_libraries(test_freehexagon_llm PRIVATE m)
  endif()
  add_test(NAME test_freehexagon_llm COMMAND test_freehexagon_llm)

  add_executable(freehexagon_llm_runner tools/freehexagon_llm_runner.c src/freehexagon_llm_skel.c)
  target_include_directories(freehexagon_llm_runner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(freehexagon_llm_runner PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(freehexagon_llm_runner PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(freehexagon_llm_runner PRIVATE m Threads::Threads ${CMAKE_DL_LIBS})
  elseif (APPLE)
    target_link_libraries(freehexagon_llm_runner PRIVATE m Threads::Threads)
  endif()
  add_test(NAME freehexagon_llm_runner_selftest
    COMMAND freehexagon_llm_runner --self-test --json)

  add_executable(test_freehexagon_hmx tests/test_freehexagon_hmx.c src/freehexagon_hmx_skel.c)
  target_include_directories(test_freehexagon_hmx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(test_freehexagon_hmx PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_freehexagon_hmx PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(test_freehexagon_hmx PRIVATE m Threads::Threads)
  elseif (APPLE)
    target_link_libraries(test_freehexagon_hmx PRIVATE m)
  endif()
  add_test(NAME test_freehexagon_hmx COMMAND test_freehexagon_hmx)

  add_executable(freehexagon_hmx_bench tools/freehexagon_hmx_bench.c src/freehexagon_hmx_skel.c)
  target_include_directories(freehexagon_hmx_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(freehexagon_hmx_bench PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(freehexagon_hmx_bench PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(freehexagon_hmx_bench PRIVATE m Threads::Threads ${CMAKE_DL_LIBS})
  elseif (APPLE)
    target_link_libraries(freehexagon_hmx_bench PRIVATE m Threads::Threads)
  endif()
  add_test(NAME freehexagon_hmx_bench_selftest
    COMMAND freehexagon_hmx_bench --self-test)

  add_executable(test_freehexagon_vla_abc tests/test_freehexagon_vla_abc.c src/freehexagon_vla_skel.c)
  target_include_directories(test_freehexagon_vla_abc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(test_freehexagon_vla_abc PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_freehexagon_vla_abc PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(test_freehexagon_vla_abc PRIVATE m Threads::Threads)
  elseif (APPLE)
    target_link_libraries(test_freehexagon_vla_abc PRIVATE m)
  endif()
  add_test(NAME test_freehexagon_vla_abc COMMAND test_freehexagon_vla_abc)

  add_executable(iq9075_vla_abc_killtest tools/iq9075_vla_abc_killtest.c src/freehexagon_vla_skel.c)
  target_include_directories(iq9075_vla_abc_killtest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(iq9075_vla_abc_killtest PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(iq9075_vla_abc_killtest PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(iq9075_vla_abc_killtest PRIVATE m Threads::Threads ${CMAKE_DL_LIBS})
  elseif (APPLE)
    target_link_libraries(iq9075_vla_abc_killtest PRIVATE m Threads::Threads)
  endif()
  add_test(NAME iq9075_vla_abc_killtest_mock
    COMMAND iq9075_vla_abc_killtest --mock --shapes 256 --warmup 0 --iters 1 --json)

  add_executable(test_freehexagon_v81_hmx tests/test_freehexagon_v81_hmx.c src/freehexagon_v81_hmx_skel.c)
  target_include_directories(test_freehexagon_v81_hmx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(test_freehexagon_v81_hmx PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_freehexagon_v81_hmx PRIVATE -Wall -Wextra -Werror)
  target_link_libraries(test_freehexagon_v81_hmx PRIVATE m)
  add_test(NAME test_freehexagon_v81_hmx COMMAND test_freehexagon_v81_hmx)

  add_executable(sm8850_v81_vla_ahb tools/sm8850_v81_vla_ahb.c src/freehexagon_v81_hmx_skel.c)
  target_include_directories(sm8850_v81_vla_ahb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(sm8850_v81_vla_ahb PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(sm8850_v81_vla_ahb PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(sm8850_v81_vla_ahb PRIVATE m ${CMAKE_DL_LIBS})
  elseif (APPLE)
    target_link_libraries(sm8850_v81_vla_ahb PRIVATE m)
  endif()
  add_test(NAME sm8850_v81_vla_ahb_mock
    COMMAND sm8850_v81_vla_ahb --mock --shapes 256 --warmup 0 --iters 1 --json)

  add_executable(test_freehexagon_v81_tiled tests/test_freehexagon_v81_tiled.c src/freehexagon_v81_tiled_skel.c)
  target_include_directories(test_freehexagon_v81_tiled PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(test_freehexagon_v81_tiled PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_freehexagon_v81_tiled PRIVATE -Wall -Wextra -Werror)
  target_link_libraries(test_freehexagon_v81_tiled PRIVATE m)
  add_test(NAME test_freehexagon_v81_tiled COMMAND test_freehexagon_v81_tiled)

  add_executable(sm8850_v81_tiled_vla_abc tools/sm8850_v81_tiled_vla_abc.c src/freehexagon_v81_tiled_skel.c)
  target_include_directories(sm8850_v81_tiled_vla_abc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(sm8850_v81_tiled_vla_abc PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(sm8850_v81_tiled_vla_abc PRIVATE -Wall -Wextra -Werror)
  if (UNIX AND NOT APPLE)
    target_link_libraries(sm8850_v81_tiled_vla_abc PRIVATE m ${CMAKE_DL_LIBS})
  elseif (APPLE)
    target_link_libraries(sm8850_v81_tiled_vla_abc PRIVATE m)
  endif()
  add_test(NAME sm8850_v81_tiled_vla_abc_mock
    COMMAND sm8850_v81_tiled_vla_abc --mock --shapes 256 --warmup 0 --iters 1 --json)

  add_executable(test_freesched tests/test_freesched.cpp)
  target_link_libraries(test_freesched PRIVATE freesched)
  target_compile_features(test_freesched PRIVATE cxx_std_17)
  target_compile_options(test_freesched PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_freesched COMMAND test_freesched)

  add_executable(test_pocketcoder tests/test_pocketcoder.cpp)
  target_link_libraries(test_pocketcoder PRIVATE freesched)
  target_compile_features(test_pocketcoder PRIVATE cxx_std_17)
  target_compile_options(test_pocketcoder PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_pocketcoder COMMAND test_pocketcoder)

  add_executable(test_moe_stream tests/test_moe_stream.cpp)
  target_link_libraries(test_moe_stream PRIVATE freesched)
  target_compile_features(test_moe_stream PRIVATE cxx_std_17)
  target_compile_options(test_moe_stream PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_moe_stream COMMAND test_moe_stream)

  add_executable(test_slot_retirement tests/test_slot_retirement.cpp)
  target_link_libraries(test_slot_retirement PRIVATE freesched)
  target_compile_features(test_slot_retirement PRIVATE cxx_std_17)
  target_compile_options(test_slot_retirement PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_slot_retirement COMMAND test_slot_retirement)

  add_executable(test_route_replay tests/test_route_replay.cpp)
  target_link_libraries(test_route_replay PRIVATE freesched)
  target_compile_features(test_route_replay PRIVATE cxx_std_17)
  target_compile_options(test_route_replay PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_route_replay COMMAND test_route_replay)

  add_executable(test_android_sdk tests/test_android_sdk.cpp)
  target_link_libraries(test_android_sdk PRIVATE freesched)
  target_compile_features(test_android_sdk PRIVATE cxx_std_17)
  target_compile_options(test_android_sdk PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_android_sdk COMMAND test_android_sdk)

  add_executable(test_adversarial tests/test_adversarial.cpp)
  target_link_libraries(test_adversarial PRIVATE freesched)
  target_compile_features(test_adversarial PRIVATE cxx_std_17)
  target_compile_options(test_adversarial PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_adversarial COMMAND test_adversarial)

  add_executable(test_thermal_calendar tests/test_thermal_calendar.cpp)
  target_link_libraries(test_thermal_calendar PRIVATE freesched)
  target_compile_features(test_thermal_calendar PRIVATE cxx_std_17)
  target_compile_options(test_thermal_calendar PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_thermal_calendar COMMAND test_thermal_calendar)

  add_executable(test_calendar_schedule tests/test_calendar_schedule.cpp)
  target_link_libraries(test_calendar_schedule PRIVATE freesched)
  target_include_directories(test_calendar_schedule PRIVATE src)
  target_compile_features(test_calendar_schedule PRIVATE cxx_std_17)
  target_compile_options(test_calendar_schedule PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_calendar_schedule COMMAND test_calendar_schedule)

  add_executable(fuzz_thermal_calendar tests/fuzz_thermal_calendar.cpp)
  target_link_libraries(fuzz_thermal_calendar PRIVATE freesched)
  target_compile_features(fuzz_thermal_calendar PRIVATE cxx_std_17)
  target_compile_options(fuzz_thermal_calendar PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME fuzz_thermal_calendar COMMAND fuzz_thermal_calendar)

  add_executable(test_iova_pinning_coherency tests/test_iova_pinning_coherency.cpp)
  target_link_libraries(test_iova_pinning_coherency PRIVATE freesched)
  target_compile_features(test_iova_pinning_coherency PRIVATE cxx_std_17)
  target_compile_options(test_iova_pinning_coherency PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_iova_pinning_coherency COMMAND test_iova_pinning_coherency)

  add_executable(test_dmabuf_fence_faults tests/test_dmabuf_fence_faults.cpp)
  target_link_libraries(test_dmabuf_fence_faults PRIVATE freesched)
  target_compile_features(test_dmabuf_fence_faults PRIVATE cxx_std_17)
  target_compile_options(test_dmabuf_fence_faults PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_dmabuf_fence_faults COMMAND test_dmabuf_fence_faults)

  add_executable(test_backend_sme2 tests/test_backend_sme2.cpp)
  target_link_libraries(test_backend_sme2 PRIVATE freesched)
  target_include_directories(test_backend_sme2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_features(test_backend_sme2 PRIVATE cxx_std_17)
  target_compile_options(test_backend_sme2 PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_backend_sme2 COMMAND test_backend_sme2)

  add_executable(test_android_ahb_nnapi tests/test_android_ahb_nnapi.cpp)
  target_link_libraries(test_android_ahb_nnapi PRIVATE freesched)
  target_compile_features(test_android_ahb_nnapi PRIVATE cxx_std_17)
  target_compile_options(test_android_ahb_nnapi PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_android_ahb_nnapi COMMAND test_android_ahb_nnapi)

  if (FREESCHED_BUILD_TOOLS)
    add_test(NAME fs_coherency_sweep_mock
      COMMAND fs_coherency_sweep --mock --profile laguna --min-kib 4 --max-kib 1024 --warmup 1 --iters 2 --json)
  endif()

  add_executable(test_ggml_zerocopy_hardening tests/test_ggml_zerocopy_hardening.cpp)
  target_link_libraries(test_ggml_zerocopy_hardening PRIVATE freesched)
  target_compile_features(test_ggml_zerocopy_hardening PRIVATE cxx_std_17)
  target_compile_options(test_ggml_zerocopy_hardening PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_ggml_zerocopy_hardening COMMAND test_ggml_zerocopy_hardening)

  add_executable(test_cell_router tests/test_cell_router.cpp)
  target_link_libraries(test_cell_router PRIVATE freesched)
  target_compile_features(test_cell_router PRIVATE cxx_std_17)
  target_compile_options(test_cell_router PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_cell_router COMMAND test_cell_router)

  add_executable(test_live_adapter tests/test_live_adapter.cpp)
  target_link_libraries(test_live_adapter PRIVATE freesched)
  target_compile_features(test_live_adapter PRIVATE cxx_std_17)
  target_compile_options(test_live_adapter PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_test(NAME test_live_adapter COMMAND test_live_adapter)

  if (FREESCHED_BUILD_TOOLS)
    add_test(NAME fs_cell_bench_smoke
      COMMAND fs_cell_bench --sessions 8 --turns 3 --time-scale 0.01 --json)
    add_test(NAME fs_live_adapter_bench_vulkan_smoke
      COMMAND fs_live_adapter_bench --mode vulkan-only --mock --smoke --requests 4 --warmup 1 --m 16 --k 64 --n 64 --negative-control --json)
    add_test(NAME fs_live_adapter_bench_coexec_smoke
      COMMAND fs_live_adapter_bench --mode coexec --mock --smoke --requests 4 --warmup 1 --m 16 --k 64 --n 64 --negative-control --json)
  endif()

  if (FREESCHED_BUILD_TOOLS)
    add_executable(test_fsbench tests/test_fsbench.cpp)
    target_compile_features(test_fsbench PRIVATE cxx_std_17)
    target_compile_options(test_fsbench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
    add_dependencies(test_fsbench fsbench fs_route_replay)
    add_test(NAME test_fsbench COMMAND test_fsbench)
    set_tests_properties(test_fsbench PROPERTIES ENVIRONMENT "FSBENCH_BIN=$<TARGET_FILE:fsbench>")
  endif()

  set_tests_properties(test_c11_abi test_freesched test_adreno663_iq9075 test_pocketcoder test_moe_stream test_slot_retirement test_route_replay
    test_android_sdk test_android_ahb_nnapi test_adversarial test_thermal_calendar test_calendar_schedule fuzz_thermal_calendar test_iova_pinning_coherency test_dmabuf_fence_faults test_ggml_zerocopy_hardening test_live_adapter
    PROPERTIES ENVIRONMENT "FREESCHED_MOCK=1")

  add_executable(bench_heterogeneous tests/bench_heterogeneous.cpp)
  target_link_libraries(bench_heterogeneous PRIVATE freesched)
  target_compile_features(bench_heterogeneous PRIVATE cxx_std_17)
  target_compile_options(bench_heterogeneous PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)

  if (FREESCHED_BUILD_TOOLS)
    find_package(Python3 COMPONENTS Interpreter)
    if (Python3_FOUND)
      add_test(
        NAME test_twin
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p "test_*.py" -v
      )
      set_tests_properties(test_twin PROPERTIES ENVIRONMENT "FS_BUILD_DIR=$<TARGET_FILE_DIR:fsbench>")
    endif()
  endif()

  add_executable(test_freesched_patch tests/test_freesched_patch.cpp)
  target_link_libraries(test_freesched_patch PRIVATE freesched::freesched)
  target_compile_features(test_freesched_patch PRIVATE cxx_std_17)
  target_compile_options(test_freesched_patch PRIVATE -Wall -Wextra -Werror -Wpedantic -fno-exceptions -fno-rtti)
  add_test(NAME test_freesched_patch COMMAND test_freesched_patch)

  add_executable(test_stb_headers tests/test_stb_headers.c)
  target_include_directories(test_stb_headers PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/single_include)
  if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_definitions(test_stb_headers PRIVATE _POSIX_C_SOURCE=200809L)
  endif()
  set_target_properties(test_stb_headers PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_stb_headers PRIVATE -Wall -Wextra -Werror -Wpedantic)
  add_test(NAME test_stb_headers COMMAND test_stb_headers)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS freesched EXPORT freeschedTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES include/freesched.h include/ggml_freesilicon.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY include/freesched DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY single_include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/freesched/single_include)

configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/freeschedConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/freeschedConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/freesched
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/freeschedConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(EXPORT freeschedTargets
  FILE freeschedTargets.cmake
  NAMESPACE freesched::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/freesched
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/freeschedConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/freeschedConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/freesched
)
