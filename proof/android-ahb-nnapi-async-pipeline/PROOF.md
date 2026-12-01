# Proof: Stock-Android GPU <-> NPU Async Pipeline (`AHardwareBuffer` + `1x1 CONV_2D` NNAPI + `sync_file`)

## Scope

This proof packet covers the Play-Store-ready, zero-permission `untrusted_app`
stock-Android GPU <-> NPU async pipeline added to `freesilicon/freesched` and
wired into the 16 KiB `arm64-v8a` Android AAR:

- Public C11/C++17 header: `include/fs_android_ahb_nnapi.h` (`include/freesched.h` ABI untouched)
- Core & runtime `dlopen` NDK implementation: `src/fs_android_ahb_nnapi.cpp`
- Slim 16 KiB `arm64-v8a` AAR JNI & Kotlin facade: `android/src/main/cpp/fs_jni.cpp`, `android/src/main/cpp/CMakeLists.txt`, `android/src/main/java/com/freesilicon/freesched/FreeSchedNative.kt`, `android/src/main/java/com/freesilicon/freesched/FreeSchedAhbNnapiPipeline.kt` (`android/src/main/AndroidManifest.xml` unchanged, zero extra permissions)
- Host verification suite: `tests/test_android_ahb_nnapi.cpp`
- Documentation: `docs/ANDROID_PLAYBOOK.md` (Tier 1 GPU <-> NPU async pipeline subsection)

## Verified Invariants

1. **Bit-Identical `1x1 CONV_2D` NNAPI Lowering**
   - `fs_nnapi_ffn_plan_conv1x1()` lowers 2-op FFN/linear blocks (`[S, D_in] -> [S, D_mid] (ReLU) -> [S, D_out]`) into NHWC `[1, H, W, C]` (automatically factoring `S = H * W` when `S > max_spatial_dim` and failing closed on unfactorizable dimensions or byte-size overflow).
   - `fs_nnapi_ffn_pack_conv1x1_weights()` packs OHWI weights and biases into a 16-byte-aligned contiguous blob with `memfd_create` backing for `ANeuralNetworksModel_setOperandValueFromMemory`.
   - Verified against dense FFN GEMM reference: `cosine_sim = 1.00000000`, `max_abs_err = 0.00e+00`.
2. **Pre-Pinned `DEVICE_ONLY` `AHardwareBuffer` (`0x1000000`) 2-Slot Ring & Zero Hot-Loop Overhead**
   - All ring slot `(in_ahb, out_ahb)` pairs are allocated upfront with `AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER` (`0x1000000`).
   - CPU-accessible usage flags are rejected fail-closed when `require_device_only == 1`.
   - Guarded `AHardwareBuffer_lock`, `DMA_BUF_IOCTL_SYNC`, and pipeline teardown fail closed during hot-loop mode, enforcing `hot_loop_ahb_allocs == 0`, `hot_loop_ahb_locks == 0`, and `hot_loop_dmabuf_sync_ioctls == 0`.
3. **Double-Buffered Async `sync_file` Handover & Fence-Drain Safety (`Pinning != Synchronization`)**
   - Wraps `ANeuralNetworksExecution_startComputeWithDependencies` and external `SYNC_FD` `VkSemaphore` handoffs, tracking `g2n` and `n2g` unsignaled handovers (`16/16` frames, `15` overlapped dispatches in host mock verification) and degrading gracefully to `SERIAL_FALLBACK` when no NPU accelerator or async fence API is present.
   - `fs_ahb_nnapi_cancel_slot()` quarantines in-flight slots in `FS_AHB_SLOT_CANCELED_DRAINING` until late hardware fences signal (`FS_ERR_TIMEOUT` never retires a slot prematurely).
   - Strict `sync_file` fd ownership verified across normal overlap, handoff error injection, cancellation, and 64-job multi-threaded race tests (`sync_fds_closed == sync_fds_imported`, `0` fd leaks, `0` double-closes).
4. **Slim 16 KiB `arm64-v8a` AAR & Zero Extra Permissions**
   - `libandroid.so` and `libneuralnetworks.so` are loaded dynamically via `dlopen` / `dlsym` (using existing `libdl`), adding zero extra `DT_NEEDED` entries and zero Android manifest permissions.
   - `PT_LOAD 0x4000` alignment and uncompressed AAR packaging are verified by `scripts/verify-android-16k-aar.sh` in GitHub Actions `android-16k-aar`.

## Host, Sanitizer & Audit Verification Results

| Check | Command | Result |
| --- | --- | --- |
| Strict C11/C++17 header check (`-pedantic -Wall -Wextra -Werror`) | `make verify-headers` | PASS (`include/fs_android_ahb_nnapi.h` + all public headers clean) |
| Full Make verify suite | `make clean && make verify` | PASS (`test_c11_abi`, `test_android_sdk`, `test_android_ahb_nnapi` 6/6, `test_iova_pinning_coherency`, twin bench, `clean-room-audit.sh` 0 errors) |
| CMake + CTest verification | `cmake -S . -B build-cmake && cmake --build build-cmake -j && ctest --test-dir build-cmake -R '^(test_android_ahb_nnapi\|test_c11_abi\|test_android_sdk\|test_iova_pinning_coherency)$' --output-on-failure` | PASS (`4/4` targeted tests passed; full CTest runs in CI) |
| Clang ASan + UBSan | `clang++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fsanitize=address,undefined -fno-sanitize-recover=all -Iinclude -Isrc src/fs_android_ahb_nnapi.cpp tests/test_android_ahb_nnapi.cpp` | PASS (`6/6` tests, `cos=1.00000000`, `max_err=0.00e+00`, `64` concurrent jobs, `0` fd/memory leaks, `0` sanitizer errors) |
| Android Playbook host smoke | `./scripts/verify-android-playbook-smoke.sh` | PASS (all links valid, all smoke commands & audits green) |
| Async-ring & clean-room audits | `./scripts/audit-no-async-ring.sh && ./scripts/clean-room-audit.sh` | PASS (`0` forbidden async-ring refs, `0` clean-room errors) |

## On-Device Hardware Status

No live on-device Android hardware measurements were executed in this host/CI PR.
Real `arm64-v8a` 16 KiB ELF/AAR cross-compilation and `PT_LOAD 0x4000` alignment
verification execute in GitHub Actions (`Android arm64-v8a 16 KiB AAR Verification`).
