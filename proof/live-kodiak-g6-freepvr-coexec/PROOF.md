# Live Tensor G6 (`malibu`) Dual-Engine FreePVR + FreeTPU Co-Execution Proof

- **License:** `Apache-2.0`
- **Target Silicon:** Pixel 11 Pro XL (`kodiak`, Tensor G6 `malibu` / `santafe_a0`, PowerVR `C-Series CXTP-48-1536 MC1`)
- **FreeTPU Runtime (`origin/main` @ `0d6a48d2`):** `libfreetpu.a` (`arm64-v8a`, `/dev/edgetpu-soc` `malibu`, `W8A16` DMA-BUF IOVA + DIVE interpreter)
- **FreePVR Vulkan ICD (`feat/pvr-volcanic-dxt-48-1536` @ `a4bb112d`):** `libvulkan_powervr_mesa.so` (`VK_EXT_external_memory_dma_buf`, Vulkan compute)

## 1. Benchmark & Topology Updates (`freesched`)

- `tools/fs_live_adapter_bench.cpp`:
  - Added `--profile <auto|laguna|malibu|host_mock>` (default `auto` via `/proc/device-tree/compatible`), `--decode-ops`, `--decode-k`, `--decode-n`, `--odpm-root`, and `--odpm-unit-j`.
  - Fixed 3-stage coexec descriptor `cm = 1u` so `malibu` (`santafe_a0`) `W8A16` DMA-BUF decode GEMV dispatches cleanly across `FS_DEV_GPU_VK -> FS_DEV_TPU -> FS_DEV_GPU_VK`.
  - Added live simultaneous dual-engine vs. single-engine comparison (`gpu_only`, `gpu_dec_only`, `tpu_only`, `coexec_simultaneous` over concurrent GPU prefill + TPU decode threads) with wall-clock overlap accounting and IIO ODPM rail energy sampling (`VSYS_ALL`, `S2S_VDD_GPU`, `S7M_VDD_TPU`).
  - Filtered `/sys/class/thermal/thermal_zone*/temp` to millidegree readings (`1000..199999`) and added `GPU`, `TPU`, and `soc_therm` sensors.
- `tests/test_live_adapter.cpp`:
  - Accepted both static `libfreetpu`-linked mock (`calls <= 1 && mock_fallbacks == 0`) and unlinked mock fallback (`calls == 0 && mock_fallbacks == 1`).

## 2. Host, Sanitizer & Android 16 KiB AAR Verification

- **Host with `FREESCHED_FREETPU_DIR` (`libfreetpu.a`):** `FREESCHED_MOCK=1 ctest --output-on-failure` -> `73/73` PASS.
- **Host without `FREESCHED_FREETPU_DIR`:** `FREESCHED_MOCK=1 ctest --output-on-failure` -> `73/73` PASS.
- **Make verify + ASan/UBSan + strict headers + audits:** `make verify`, `make sanitize`, `make verify-headers`, `./scripts/audit-no-async-ring.sh`, and `./scripts/clean-room-audit.sh` -> ALL PASS.
- **Android 16 KiB ARM64 NDK r27 & Gradle AAR:**
  - `gradle -p android assembleRelease --no-daemon` -> `BUILD SUCCESSFUL` (`freesched-android-release.aar`).
  - `scripts/verify-android-16k-aar.sh` on FreeTPU-linked `libfreesched.so` and `zipalign -P 16`-aligned `ZIP_STORED` AAR -> `PT_LOAD align=[0x4000 0x4000 0x4000]`, `zipalign -P 16` PASS.

## 3. Live Silicon Results on `kodiak` (`M=64, K=512, N=512`, `decode=8 x (1x512x512)`)

### A. Single-Engine `vulkan-only` (`--requests 40 --warmup 5 --negative-control`)
- **Driver:** `PowerVR C-Series CXTP-48-1536 MC1 (FreePVR — FreeSilicon.org)` (`is_freepvr=1`, `dmabuf_ext=1`)
- **Direct FreePVR Vulkan:** `p50 = 2022.878 us`, `p95 = 2104.637 us`, `IQR = 65.962 us`
- **FreeSched Adapter:** `p50 = 2016.289 us`, `p95 = 2089.710 us`, `IQR = 44.887 us`
- **Median Adapter Overhead:** **`-0.326%`** (`< 5.0%` limit)
- **Correctness & Zero-Copy:** `fs_max_abs_err = 1.33514e-05`, `fs_cos_sim = 1.00000000`, `gpu_dispatches = 47`, `gpu_hw_us = 90355`, `staging_copies = 0`, `vk_mock_fallbacks = 0`, `fallback_copies = 0`, `negative_control_ok = 1`, `pass = 1`.

### B. Live Simultaneous `coexec` (`--mode coexec --requests 40 --warmup 5 --decode-ops 8 --negative-control`)
- **Both Hardware Engines Live:** `is_freepvr = 1`, `dmabuf_ext = 1`, `tpu_registered = 1`, `strict_tpu_probe_status = FS_OK`, `tpu_hw_active = 1`, `tpu_calls = 722`, `tpu_dmabuf_w8a16_calls = 720`, `tpu_hw_us = 27236`, `gpu_dispatches = 859`, `gpu_hw_us = 651536`.
- **Direct vs. Adapter Parity & Overhead:** Direct `p50 = 1593.651 us`, Adapter `p50 = 1624.604 us`, **median adapter overhead = `+1.942%`** (`< 5.0%` limit), `coexec_zero_copy_handoffs = 10`, `staging_copies = 0`, `vk_mock_fallbacks = 0`, `fallback_copies = 0`, `fs_max_abs_err = 1.33514e-05`, `fs_cos_sim = 1.00000000`.
- **Simultaneous Overlap & Arm Comparison (40 measured requests, ODPM IIO rails):**
  - `coexec_overlap_requests = 39/40`, `coexec_overlap_us_mean = 1524.985 us`
  - **GPU-only (`prefill + 8 decode`):** `p50 = 6666.250 us`, `p95 = 7360.521 us`, `VSYS_ALL = 0.014517 J/req`, accel (`GPU+TPU`) `= 0.001287 J/req`
  - **GPU-decode-only (`8 decode`):** `p50 = 4973.842 us`, `p95 = 5719.942 us`, `VSYS_ALL = 0.010321 J/req`, accel `= 0.000583 J/req`
  - **TPU-only (`8 decode`):** `p50 = 1523.068 us`, `p95 = 1674.727 us` (`-70.721%` p95 vs. GPU decode), `VSYS_ALL = 0.004057 J/req`, accel `= 0.000211 J/req` (`-63.799%` vs. GPU decode)
  - **Simultaneous Co-Execution (`GPU prefill || TPU decode`):** `p50 = 2058.976 us`, `p95 = 4180.822 us` (**`-43.199%` p95 vs. GPU-only**), `VSYS_ALL = 0.007133 J/req` (**`-50.866%` vs. GPU-only**), accel `= 0.000584 J/req` (**`-54.584%` vs. GPU-only**)

### C. 30 Sustained Consecutive Thermal Co-Execution Runs (`30 x 40` measured requests)
- **Pass Rate:** `30/30` PASS (`tpu_hw_active = 1`, `staging_copies = 0`, `vk_mock_fallbacks = 0`, `negative_control_ok = 1`, `fs_max_abs_err = 1.33514e-05`, `fs_cos_sim = 1.00000000`).
- **Concurrent Overlap:** `40/40` requests overlapped on `30/30` runs (median mean-overlap `1374.530 us`, range `1147.282..1579.624 us`).
- **Median Adapter Overhead:** **`+2.002%`** (range `0.243%..3.105%`, all 30/30 `< 5.0%`).
- **Simultaneous Co-Execution vs. GPU-Only (30-run medians):**
  - **p95 Latency Delta:** **`-62.422%`** (`3076.511 us` vs. `7440.255 us`; range `-73.770%..-41.175%`)
  - **`VSYS_ALL` Energy Delta:** **`-51.048%`** (`0.007533 J/req` vs. `0.014611 J/req`; range `-62.843%..-25.093%`)
  - **Accelerator (`GPU+TPU`) Energy Delta:** **`-75.064%`** (`0.000612 J/req` vs. `0.002561 J/req`; range `-88.394%..-1.257%`)
  - **TPU Decode vs. GPU Decode (30-run medians):** p95 **`-72.425%`**, accelerator energy **`-83.073%`**
- **Thermals & Kernel Faults:**
  - `soc_therm`: `29.35 C..31.11 C` (median `30.78 C`); `TPU`: `29.00 C..31.00 C` (median `30.00 C`); max thermal `32.00 C..34.00 C` post-run.
  - Kernel `dmesg` delta across all live runs: `0` IOMMU / `edgetpu` / `vs-drm` / `BIF` / GPU faults.
