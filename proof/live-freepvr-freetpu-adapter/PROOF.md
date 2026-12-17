# Live FreePVR Vulkan & FreeTPU Android 16 KiB Adapter Proof (`D13`)

- **License:** `Apache-2.0`
- **Target Silicon:** Unrooted Pixel 10 (Tensor G5 `laguna`, Android 17, Linux `6.12.81`, PowerVR `D-Series DXT-48-1536` via `freesilicon/mesa` release `freepvr-android-9a1a6ba6`, `/dev/dma_heap/system` `0444`, `/dev/dri/renderD128` `0666`, `/dev/pvr_sync` `0666`, `/dev/edgetpu-soc` `0660` yielding `EACCES` for shell uid `2000`)
- **FreeTPU Linkage Artifact Verified:** `freesilicon/freetpu` release `v0.2.2` (`libfreetpu-v0.2.2-android-arm64-v8a.tar.gz`, SHA-256 `8325f05e8629457a5477d4210cf7bdca17b47a51e794abc606a00630a72ff835`)
- **FreePVR Vulkan ICD Artifact Verified:** `freesilicon/mesa` release `freepvr-android-9a1a6ba6` (`freepvr-volcanic-termux-aarch64-9a1a6ba6.tar.gz`, SHA-256 `37ea05a4e6179e60a82f6952a0f6b839ea0328c51596ee539b890f85786cd8d3`)

## 1. 16 KiB Android AAR & Native Build Verification

- Built `android/src/main/cpp` -> `libfreesched.so` with NDK r27 (`android-29`, `arm64-v8a`, `Release`, `-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384`, version script `android/src/main/cpp/freesched.map`).
- Verified `PT_LOAD` alignment `[0x4000 0x4000 0x4000]` on both `libfreesched.so` and `freesched.aar` via `scripts/verify-android-16k-aar.sh` (`zipalign -P 16` + uncompressed `ZIP_STORED` native library).
- Verified `NEEDED` dynamic dependencies on the clean-room AAR `libfreesched.so` are strictly Android platform libraries (`liblog.so`, `libm.so`, `libdl.so`, `libc.so`), while exporting both `Java_com_freesilicon_freesched_FreeSchedNative_nativeAdapter*` JNI methods and `fs_*` C symbols.
- Verified Gradle `assembleRelease` Kotlin + NDK AAR build (`FreeSchedNative.kt`, `FreeSchedRuntimeAdapter.kt`).
- Verified hybrid Android `arm64-v8a` cross-build with `-DFREESCHED_FREETPU_DIR=...` statically linking `libfreetpu.a` (`freetpu_is_available`, `freetpu_gemm_matmul_f32_w8a16_dmabuf`) into both `freesched_jni` (`libfreesched.so`) and `fs_live_adapter_bench`.

## 2. Live FreePVR Vulkan Silicon Results (Matched-Arm ABBA, `M=64, K=512, N=512`)

Thermal state stayed steady across the full hardware run (`Thermal Status: 0`, SoC sensor `24.676 C` -> `24.680 C`, battery `23.1 C` -> `23.1 C`).

### A. Live FreePVR Vulkan-Only AAR (`fs_live_adapter_bench_aar` dynamically linked to AAR `libfreesched.so`, 40 measured requests + 5 warmup)

- **Driver:** `PowerVR D-Series DXT-48-1536 (FreePVR — FreeSilicon.org)` (`is_freepvr=1`, `dmabuf_ext=1`)
- **Direct FreePVR Vulkan:** `p50 = 3206.211 us`, `p95 = 3405.775 us`, `IQR = 132.324 us`, `max_abs_err = 1.33514e-05`, `cos_sim = 1.00000000`
- **FreeSched AAR Adapter:** `p50 = 3231.718 us`, `p95 = 3379.721 us`, `IQR = 151.054 us`, `max_abs_err = 1.33514e-05`, `cos_sim = 1.00000000`
- **Median Adapter Overhead:** **`+0.796%`** (target `< 5.0%`)
- **Hardware Observability & Zero-Fallback:** `gpu_dispatches = 47`, `gpu_timestamp_deltas = 47`, `gpu_hw_us = 144252`, `staging_copies = 0`, `vk_mock_fallbacks = 0`, `fallback_copies = 0`
- **Graceful Degradation & Negative Controls:** `strict_tpu_probe_status = FS_ERR_NO_BACKEND`, `degraded_q8_ok = 1`, `degraded_i8_ok = 1`, `negative_control_ok = 1`

### B. Strict Co-Execution Fail-Closed Gate (`--mode coexec` without degradation flag)

- Invoking `fs_live_adapter_bench` (linked with `libfreetpu.a v0.2.2`) in `--mode coexec` on unrooted Android without `--allow-vulkan-only-degrade` exited non-zero (`rc = 1`):
  `strict probe status=FS_ERR_NO_BACKEND` (zero silent CPU/mock fallback).

### C. Degraded 3-Stage Co-Execution (`--mode coexec --allow-vulkan-only-degrade`, 30 measured requests + 5 warmup)

- **Direct FreePVR Vulkan:** `p50 = 3167.109 us`, `p95 = 3310.436 us`, `IQR = 231.985 us`
- **FreeSched Adapter:** `p50 = 3233.724 us`, `p95 = 3538.396 us`, `IQR = 279.819 us`
- **Median Adapter Overhead:** **`+2.103%`** (target `< 5.0%`)
- **3-Stage Pipeline (`Stage0 GPU -> Stage1 Q8_0 degraded GPU -> Stage2 GPU`):** `coexec_ok = 1`, `coexec_zero_copy_handoffs = 4`, `gpu_dispatches = 40`, `gpu_timestamp_deltas = 40`, `gpu_hw_us = 117299`, `fs_max_abs_err = 1.33514e-05`, `fs_cos_sim = 1.00000000`, `staging_copies = 0`, `vk_mock_fallbacks = 0`, `fallback_copies = 0`.

## 3. Dual-Engine Silicon Gate (`WAITING_FOR_HUMAN`)

Live single-phone simultaneous `FS_DEV_TPU + FS_DEV_GPU_VK` (`W8A16 / Q8_0` over `/dev/edgetpu-soc` + FreePVR Volcanic) requires `/dev/edgetpu-soc` (`0660 system:system`) access, which is denied (`EACCES` -> fail-closed `FS_ERR_NO_BACKEND`) to unrooted ADB shell (`uid 2000`). Live dual-engine co-execution on Tensor G5 hardware is proposed as one signed `-rc` / privileged verification run at `WAITING_FOR_HUMAN`.
