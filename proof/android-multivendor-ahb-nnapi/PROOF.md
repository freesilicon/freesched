# Proof: Multi-Vendor Stock-Android GPU <-> NPU Async Pipeline (`16 KiB arm64-v8a AAR`)

## Scope

This proof packet covers the multi-vendor stock-Android public-NDK GPU <-> NPU
async pipeline additions in `freesilicon/freesched` wired into the slim 16 KiB
`arm64-v8a` Android AAR:

- Public C11/C++17 header: `include/fs_android_ahb_nnapi.h` (`include/freesched.h` ABI untouched)
- Multi-vendor discovery, op-lowering selector, and runtime `dlopen` NDK backend: `src/fs_android_ahb_nnapi.cpp`
- Slim 16 KiB `arm64-v8a` AAR JNI & Kotlin facade: `android/src/main/cpp/fs_jni.cpp`, `android/src/main/java/com/freesilicon/freesched/FreeSchedNative.kt`, `android/src/main/java/com/freesilicon/freesched/FreeSchedAhbNnapiPipeline.kt` (`android/src/main/AndroidManifest.xml` untouched, zero extra permissions)
- Host & multi-vendor verification suite: `tests/test_android_ahb_nnapi.cpp`
- Documentation: `docs/ANDROID_PLAYBOOK.md` (Tier 1 multi-vendor section)

## Supported Mobile NPU Vendors & Honesty Labels

| Vendor / Backend | Public NDK Discovery / Entrypoint | Op Lowering | Verification Status |
| --- | --- | --- | --- |
| **Google Tensor EdgeTPU** | NNAPI `google-edgetpu` (`AHardwareBuffer 0x1000000` + `startComputeWithDependencies` `sync_file`) | `1x1 CONV_2D` (auto-enforced for large FFN blocks) | Host/CI-verified + prior stock-Android AHB/NNAPI architecture |
| **Qualcomm Snapdragon Hexagon (`SM8850`)** | NNAPI `qti-htp` / `qti-dsp` / `qti-default` + optional caller-supplied public QNN HTP runtime `dlopen` hook (zero vendor binaries bundled) | `1x1 CONV_2D` vs `FULLY_CONNECTED` selector (auto-fallback to `1x1 CONV_2D` on FC compile rejection) | Host/CI-verified + real Android NDK `arm64-v8a` 16 KiB `.so` verified (live `SM8850` probe pending/in-flight unless appended below) |
| **MediaTek APU** | NNAPI `mtk-neuron` / `mtk-mdla` (`AHardwareBuffer 0x1000000` + `startComputeWithDependencies` `sync_file`) | `1x1 CONV_2D` (auto-fallback from `FULLY_CONNECTED` on rejection) | **host/CI-verified, pending live MediaTek hardware proof** (zero fabricated MediaTek benchmarks) |
| **Graceful Serial Fallback** | Built-in `SERIAL_FALLBACK` when no NPU accelerator or async fence API is present | `1x1 CONV_2D` / `FULLY_CONNECTED` | Host/CI-verified |

## Host, Sanitizer, Android NDK 16 KiB ELF & Audit Results

| Check | Command | Result |
| --- | --- | --- |
| Strict C11/C++17 header check (`-pedantic -Wall -Wextra -Werror`) | `make verify-headers` | PASS (`include/fs_android_ahb_nnapi.h` + all public headers clean) |
| Full Make verify suite | `make clean && make verify` | PASS (`test_c11_abi`, `test_android_sdk`, `test_android_ahb_nnapi` 7/7, `test_iova_pinning_coherency`, twin bench, `clean-room-audit.sh` 0 errors) |
| CMake + CTest verification | `cmake -S . -B build-cmake && cmake --build build-cmake -j && ctest --test-dir build-cmake -R '^(test_android_ahb_nnapi\|test_c11_abi\|test_android_sdk\|test_iova_pinning_coherency)$' --output-on-failure` | PASS (`4/4` targeted tests passed; full CTest runs in CI) |
| Clang ASan + UBSan | `clang++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fsanitize=address,undefined -fno-sanitize-recover=all -Iinclude -Isrc src/fs_android_ahb_nnapi.cpp tests/test_android_ahb_nnapi.cpp` | PASS (`7/7` tests including multi-vendor Google/Qualcomm/MediaTek priority, QNN HTP `dlopen` hook, `1x1 CONV_2D` vs `FULLY_CONNECTED` parity `cos=1.00000000` / `max_err=0.00e+00`, 64-job concurrent race, `0` fd leaks, `0` sanitizer errors) |
| Local Android NDK `arm64-v8a` 16 KiB `.so` build | `cmake -S android/src/main/cpp -B build-android-aar-local ... -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29` + `./scripts/verify-android-16k-aar.sh` + `llvm-readelf -d` | PASS (`libfreesched.so = 3,785,584 bytes`, `PT_LOAD align=[0x4000 0x4000 0x4000]`, `DT_NEEDED=[liblog.so, libm.so, libdl.so, libc.so]`) |
| Android Playbook host smoke | `./scripts/verify-android-playbook-smoke.sh` | PASS (`33/33` links valid, all smoke commands & audits green) |
| Async-ring & clean-room audits | `./scripts/audit-no-async-ring.sh && ./scripts/clean-room-audit.sh` | PASS (`0` forbidden async-ring refs, `0` clean-room errors across 207 files) |
