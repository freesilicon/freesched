# FreeSched Android AAR — Proof Notes (#19)

Copyright 2026 FreeSilicon Contributors. SPDX-License-Identifier: Apache-2.0.

Stacked on #18 (generation-safe expert slot reservations & retirement).
Host lane only: no USB/phone access was used or required.

## Host-verified (this lane)

| Check | Command | Result |
|---|---|---|
| Strict headers C11/C++17 (incl. new SDK/profile headers) | `make verify-headers` | PASS, 0 warnings (`-Wall -Wextra -Werror`) |
| Async-ring source audit (SDK/profile/android tree) | `./scripts/audit-no-async-ring.sh` | PASS, 0 forbidden references |
| Full make lane | `make clean && make verify` | PASS (all C/C++/Python tests, bench, audit) |
| New SDK/profile tests | `FREESCHED_MOCK=1 ./build/test_android_sdk` | PASS (8 cases, ~0.5 s) |
| C11 ABI incl. #19 surface | `FREESCHED_MOCK=1 ./build/test_c11_abi` | PASS |
| ASan + UBSan (no-recover) | `clang++ -fsanitize=address,undefined … tests/test_android_sdk.cpp src/*.cpp` | PASS |
| TSan | `clang++ -fsanitize=thread … tests/test_android_sdk.cpp src/*.cpp` | PASS |
| Clean-room audit (tracked tree incl. new files) | `./scripts/clean-room-audit.sh` | PASS, 0 errors |

`test_android_sdk` coverage:

- Owned `(fd, offset, length)` slices: pack embedded at an 8 KiB
  non-zero offset, slice-relative reads, end-of-slice clamp counting,
  out-of-range rejection, dup-mode caller-fd survival after close.
- Bounded worker pool: over-budget read rejected with no I/O, exact-
  budget read succeeds, eviction advice succeeds (real on Linux,
  reported unsupported no-op on macOS).
- Lifecycle on #18 tokens: acquire/release exact-single retirement
  (stale lease copy rejected), reserve→read→complete happy path,
  cancel-pending then late completion rejected with no publication,
  slot recycle re-reads real bytes.
- Checkpoint-resume: residents checkpointed, session closed (process
  death), fresh session resumes and re-warms the same residents with
  byte-exact cache hits; bad-ABI checkpoint rejected.
- Signed profile loader: RFC 8032 empty-message vector verifies;
  valid synthetic signed profile accepted with tunables applied;
  missing, tampered, bad-signature, wrong-key, wrong-key-id,
  bad-version, corrupt/truncated, and missing-accelerator envelopes
  all rejected by strict verify and all yield CPU/default from
  `fs_profile_load_or_default` (library load never fails).
  Out-of-range data-only fields cannot be serialized.

Ed25519/SHA-512 are clean-room, self-contained implementations with
zero external crypto dependencies (no vendor `DT_NEEDED`). Signing
helpers are test-only, use synthetic keys, and ship no embedded keys;
there is no production profile-generation tooling for vendor secrets.

## CI-verified (GitHub Actions, `ubuntu-latest`)

The `android-16k-aar` job in `.github/workflows/ci.yml` uses the
runner-preinstalled Android NDK (`ANDROID_NDK_HOME`) to build
`libfreesched.so` for `arm64-v8a` via `android/src/main/cpp/CMakeLists.txt`
with `-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384`, then
runs `scripts/verify-android-16k-aar.sh` on the bare `.so` and on a
minimal stored (uncompressed) AAR: every ELF `LOAD` alignment must be
≥ 16384, `.so` entries must be stored uncompressed, and `zipalign -P 16`
must pass when present. If a runner image lacks an NDK the job warns
and skips the ELF build instead of breaking CI. The Gradle AAR build
(`android/build.gradle.kts`) additionally sets
`ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON` and legacy-packaging off.

Not run in the host lane (no local NDK/CMake on the authoring host):
the NDK cross-build and Gradle AAR assembly above are CI-only here.

## Out of scope for this lane

- Physical Android install/APK embedding proof and on-device runs.
- External `fsbench` reproductions on real hardware/storage classes.
- Production signing keys or vendor profile generation (synthetic
  test keys only, by design).
