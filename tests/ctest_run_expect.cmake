# ctest_run_expect.cmake - run a test command and require BOTH exit code 0 AND a
# stdout match.
#
# PASS_REGULAR_EXPRESSION makes CTest ignore the process exit code, so a regex
# that also matches a nested object (e.g. an arm's "pass":true) can mask a
# failed top-level result. This wrapper keeps the exit-code check.
#
#   cmake -DCMD=<exe>|<arg>|... -DEXPECT_REGEX=<regex> [-DEMULATOR=<emu>|<arg>|...]
#         -P ctest_run_expect.cmake
#
# EMULATOR carries CMAKE_CROSSCOMPILING_EMULATOR ('|'-joined list: command plus
# arguments); when non-empty it is prepended to CMD, exactly as CTest does for
# tests whose command names an executable target.
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
if(NOT DEFINED CMD)
  message(FATAL_ERROR "ctest_run_expect: CMD is required")
endif()
string(REPLACE "|" ";" _cmd "${CMD}")
if(DEFINED EMULATOR AND NOT EMULATOR STREQUAL "")
  string(REPLACE "|" ";" _emu "${EMULATOR}")
  list(PREPEND _cmd ${_emu})
endif()
execute_process(COMMAND ${_cmd} RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
message("${_out}")
if(NOT _rc STREQUAL "0")
  message(FATAL_ERROR "ctest_run_expect: exit code ${_rc} (expected 0)\n${_err}")
endif()
if(DEFINED EXPECT_REGEX AND NOT _out MATCHES "${EXPECT_REGEX}")
  message(FATAL_ERROR "ctest_run_expect: stdout does not match: ${EXPECT_REGEX}")
endif()
