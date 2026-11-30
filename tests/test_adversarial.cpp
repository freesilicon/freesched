/*
 * Adversarial hardening tests for the #19 Android SDK surface.
 * Every case asserts fail-closed behavior: invalid slices, overflowing
 * offsets, out-of-bounds configs, and malformed checkpoints never crash
 * or read outside their declared bounds. No device or USB access required.
 *
 * Copyright 2026 FreeSilicon Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fs_android_sdk.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <unistd.h>

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      return false;                                                        \
    }                                                                      \
  } while (0)

namespace {

bool test_slice_and_config_hardening() {
  /* Negative / overflowing offsets and zero lengths are rejected. */
  fs_android_slice_t slice;
  std::memset(&slice, 0, sizeof(slice));
  slice.fd = -1;
  fs_android_session_t* s = nullptr;
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_INVALID_ARG);
  const int devnull = open("/dev/null", O_RDONLY);
  CHECK(devnull >= 0);
  slice.fd = devnull;
  slice.length = 0;
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_INVALID_ARG);
  slice.offset = ~0ull;
  slice.length = 4096u;
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_OVERFLOW);
  slice.offset = 0;
  slice.length = ~0ull;
  CHECK(fs_android_session_open(&slice, nullptr, &s) == FS_ERR_OVERFLOW);
  close(devnull);

  /* Oversized / undersized budgets, slot counts, and thread counts are rejected. */
  const int fd = open("/dev/null", O_RDONLY);
  CHECK(fd >= 0);
  slice.fd = fd;
  slice.offset = 0;
  slice.length = 4096u;
  slice.take_ownership = 0;

  fs_android_config_t cfg = fs_android_config_default();
  cfg.byte_budget = 1ull << 40;
  CHECK(fs_android_session_open(&slice, &cfg, &s) == FS_ERR_INVALID_ARG);

  cfg = fs_android_config_default();
  cfg.byte_budget = 1024u;
  CHECK(fs_android_session_open(&slice, &cfg, &s) == FS_ERR_INVALID_ARG);

  cfg = fs_android_config_default();
  cfg.slot_count = 65u;
  CHECK(fs_android_session_open(&slice, &cfg, &s) == FS_ERR_INVALID_ARG);

  cfg = fs_android_config_default();
  cfg.io_threads = 17u;
  CHECK(fs_android_session_open(&slice, &cfg, &s) == FS_ERR_INVALID_ARG);

  close(fd);
  return true;
}

bool test_checkpoint_boundary() {
  /* NULL session / checkpoint guards: rejected, no crash. */
  fs_android_checkpoint_t ckpt;
  std::memset(&ckpt, 0, sizeof(ckpt));
  ckpt.struct_size = static_cast<uint32_t>(sizeof(ckpt));
  ckpt.abi_major = FS_ANDROID_SDK_ABI_MAJOR;
  ckpt.resident_count = FS_ANDROID_CHECKPOINT_MAX_RESIDENT + 1u;
  CHECK(fs_android_session_resume(nullptr, &ckpt) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_resume(nullptr, nullptr) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_checkpoint(nullptr, 0u, &ckpt) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_advise_dontneed(nullptr, 0u, 4096u) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_evict_expert(nullptr, 0u) == FS_ERR_INVALID_ARG);
  CHECK(fs_android_session_is_resident(nullptr, 0u) == 0);
  return true;
}

} /* namespace */

int main() {
  int failures = 0;
  if (!test_slice_and_config_hardening()) {
    std::fprintf(stderr, "FAIL case slice_and_config_hardening\n");
    ++failures;
  } else {
    std::printf("[PASS] slice_and_config_hardening\n");
  }
  if (!test_checkpoint_boundary()) {
    std::fprintf(stderr, "FAIL case checkpoint_boundary\n");
    ++failures;
  } else {
    std::printf("[PASS] checkpoint_boundary\n");
  }
  if (failures) {
    std::fprintf(stderr, "FAIL: %d adversarial case(s)\n", failures);
    return 1;
  }
  std::printf("[PASS] test_adversarial: fail-closed on Android SDK boundary vectors.\n");
  return 0;
}
