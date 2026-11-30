# FreeSched Android AAR — Proof Notes (#19)

Copyright 2026 FreeSilicon Contributors. SPDX-License-Identifier: Apache-2.0.

Built on #18 (generation-safe expert slot reservations & retirement).
Host and CI lanes only: no USB/phone access was used or required.

## Host-verified (this lane)

| Check | Command | Result |
|---|---|---|
| Strict headers C11/C++17 (incl. `fs_android_sdk.h`) | `make verify-headers` | PASS, 0 warnings (`-Wall -Wextra -Werror`) |
| Async-ring source audit (`fs_android_sdk` + `android/`) | `./scripts/audit-no-async-ring.sh` | PASS, 0 forbidden references |
| Full make lane | `make clean && make verify` | PASS (all C/C++/Python tests, bench, audit) |
| CMake + CTest lane | `cmake -S . -B build-cmake && cmake --build build-cmake && ctest --test-dir build-cmake --output-on-failure` | PASS |
| Android SDK tests | `FREESCHED_MOCK=1 ./build/test_android_sdk` | PASS (7 cases) |
| Android SDK boundary hardening | `FREESCHED_MOCK=1 ./build/test_adversarial` | PASS (2 cases) |
| C11 ABI incl. #19 surface | `FREESCHED_MOCK=1 ./build/test_c11_abi` | PASS |
| ASan + UBSan (no-recover) | `clang++ -fsanitize=address,undefined -fno-sanitize-recover=all ... tests/test_android_sdk.cpp tests/test_adversarial.cpp` | PASS |
| Clean-room audit (tracked tree incl. new files) | `./scripts/clean-room-audit.sh` | PASS, 0 errors |

`test_android_sdk` & `test_adversarial` coverage:

- Owned `(fd, offset, length)` slices: pack embedded at an 8 KiB
  non-zero offset, slice-relative reads, end-of-slice clamp counting,
  out-of-range rejection, dup-mode caller-fd survival after close, and
  overflow/negative-fd/zero-length rejection.
- Bounded worker pool: over-budget read rejected with no I/O, exact-
  budget read succeeds, out-of-range config bounds rejected, eviction
  advice succeeds (real `POSIX_FADV_DONTNEED` on Linux, reported
  unsupported no-op on macOS).
- Lifecycle on #18 tokens: acquire/release exact-single retirement
  (stale lease copy rejected), reserve -> read -> complete happy path,
  cancel-pending then late completion rejected with no publication,
  slot recycle re-reads real bytes.
- Checkpoint-resume: residents checkpointed, session closed (process
  death), fresh session resumes and re-warms the same residents with
  byte-exact cache hits; bad-ABI and NULL checkpoints rejected.

## CI-verified (GitHub Actions, `ubuntu-latest`)

The `android-16k-aar` job in `.github/workflows/ci.yml` uses the
runner-preinstalled Android NDK (`ANDROID_NDK_HOME`) to build
`libfreesched.so` for `arm64-v8a` via `android/src/main/cpp/CMakeLists.txt`
with `-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384`, then
runs `scripts/verify-android-16k-aar.sh` on the bare `.so` and on a
minimal stored (uncompressed) AAR: every ELF `LOAD` alignment must be
>= 16384, `.so` entries must be stored uncompressed, and `zipalign -P 16`
must pass when present. The Gradle AAR build (`android/build.gradle.kts`)
additionally sets `ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON` and legacy
packaging off.

## Out of scope for this lane

- Physical Android install/APK embedding proof and on-device runs.
- External `fsbench` reproductions on real hardware/storage classes.
- Signed OTA runtime profile loading (intentionally excluded from #19).
