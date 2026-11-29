cmake_minimum_required(VERSION 3.18)
project(freesched VERSION 0.1.0 LANGUAGES C CXX)

option(FREESCHED_BUILD_TESTS "Build freesched C11/C++17 tests and benchmark" ON)
set(FREESCHED_OPENBUENOS_DIR "" CACHE PATH "Optional libopenbuenos root for direct EdgeTPU/FreeTile linkage")
if (NOT FREESCHED_OPENBUENOS_DIR AND DEFINED OPENBUENOS_DIR AND NOT "${OPENBUENOS_DIR}" STREQUAL "")
  set(FREESCHED_OPENBUENOS_DIR "${OPENBUENOS_DIR}")
endif()

add_library(freesched STATIC
  src/fs_topology.cpp
  src/fs_dmabuf.cpp
  src/fs_router.cpp
  src/fs_executor.cpp
  src/fs_backend_openbuenos.cpp
  src/fs_backend_vulkan_dmabuf.cpp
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
  src/fs_profile_loader.cpp
)

add_library(freesched::freesched ALIAS freesched)

if (ANDROID)
  add_library(freesched_jni SHARED android/src/main/cpp/fs_jni.cpp)
  target_link_libraries(freesched_jni PRIVATE freesched log)
  target_compile_features(freesched_jni PRIVATE cxx_std_17)
  target_compile_options(freesched_jni PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  target_link_options(freesched_jni PRIVATE -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384)
  set_target_properties(freesched_jni PROPERTIES OUTPUT_NAME freesched)
endif()

target_compile_features(freesched PRIVATE cxx_std_17)
target_compile_options(freesched PRIVATE
  -Wall -Wextra -Werror -fno-exceptions -fno-rtti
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
    target_link_libraries(freesched PUBLIC m ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(freesched PUBLIC m pthread ${CMAKE_DL_LIBS})
  endif()
elseif (APPLE)
  target_link_libraries(freesched PUBLIC m)
endif()

if (FREESCHED_OPENBUENOS_DIR)
  find_path(_FREESCHED_OB_INCLUDE openbuenos.h
    PATHS "${FREESCHED_OPENBUENOS_DIR}/include"
    NO_DEFAULT_PATH)
  find_library(_FREESCHED_OB_LIB openbuenos
    PATHS
      "${FREESCHED_OPENBUENOS_DIR}/build/linux-arm64"
      "${FREESCHED_OPENBUENOS_DIR}/build/host"
      "${FREESCHED_OPENBUENOS_DIR}/build"
      "${FREESCHED_OPENBUENOS_DIR}"
    NO_DEFAULT_PATH)
  if (_FREESCHED_OB_INCLUDE AND _FREESCHED_OB_LIB)
    message(STATUS "freesched: linking static libopenbuenos (${_FREESCHED_OB_LIB})")
    target_compile_definitions(freesched PRIVATE FREESCHED_HAVE_LIBOPENBUENOS=1)
    target_include_directories(freesched PRIVATE "${_FREESCHED_OB_INCLUDE}")
    target_link_libraries(freesched PUBLIC "${_FREESCHED_OB_LIB}")
  else()
    message(FATAL_ERROR "FREESCHED_OPENBUENOS_DIR='${FREESCHED_OPENBUENOS_DIR}' missing openbuenos.h or libopenbuenos")
  endif()
endif()

add_executable(freesched_dmabuf_smoke tools/freesched_dmabuf_smoke.cpp)
target_link_libraries(freesched_dmabuf_smoke PRIVATE freesched)
target_compile_features(freesched_dmabuf_smoke PRIVATE cxx_std_17)
target_compile_options(freesched_dmabuf_smoke PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)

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

if (FREESCHED_BUILD_TESTS)
  enable_testing()
  add_test(NAME freesched_dmabuf_smoke COMMAND freesched_dmabuf_smoke --profile laguna --mock --json)
  add_test(NAME pocketcoder_run_bench_synthetic COMMAND pocketcoder-run --bench-synthetic --iters 20)
  add_test(NAME freesched_moe_bench_smoke COMMAND freesched_moe_bench --experts 80 --expert-kib 256 --steps 60)

  add_executable(test_c11_abi tests/test_c11_abi.c)
  target_link_libraries(test_c11_abi PRIVATE freesched)
  set_target_properties(test_c11_abi PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
  )
  target_compile_options(test_c11_abi PRIVATE -Wall -Wextra -Werror)
  add_test(NAME test_c11_abi COMMAND test_c11_abi)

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

  add_executable(test_fsbench tests/test_fsbench.cpp)
  target_compile_features(test_fsbench PRIVATE cxx_std_17)
  target_compile_options(test_fsbench PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)
  add_dependencies(test_fsbench fsbench fs_route_replay)
  add_test(NAME test_fsbench COMMAND test_fsbench)
  set_tests_properties(test_fsbench PROPERTIES ENVIRONMENT "FSBENCH_BIN=$<TARGET_FILE:fsbench>")

  set_tests_properties(test_c11_abi test_freesched test_pocketcoder test_moe_stream test_slot_retirement test_route_replay test_android_sdk test_adversarial
    PROPERTIES ENVIRONMENT "FREESCHED_MOCK=1")

  add_executable(bench_heterogeneous tests/bench_heterogeneous.cpp)
  target_link_libraries(bench_heterogeneous PRIVATE freesched)
  target_compile_features(bench_heterogeneous PRIVATE cxx_std_17)
  target_compile_options(bench_heterogeneous PRIVATE -Wall -Wextra -Werror -fno-exceptions -fno-rtti)

  find_package(Python3 COMPONENTS Interpreter)
  if (Python3_FOUND)
    add_test(
      NAME test_twin
      COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p "test_*.py" -v
    )
    set_tests_properties(test_twin PROPERTIES ENVIRONMENT "FS_BUILD_DIR=$<TARGET_FILE_DIR:fsbench>")
  endif()
endif()
