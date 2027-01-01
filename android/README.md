<!-- SPDX-License-Identifier: Apache-2.0 -->
# FreeSched Android SDK & `FreeSched Workbench` (`v0.1.1`)

Multi-module Android (`arm64-v8a`, 16 KiB ELF + `zipalign -P 16`) build for the versioned `FreeSched` SDK `.aar` and the `FreeSched Workbench` reference APK.

## Module Architecture

| Module | Artifact | Role |
| --- | --- | --- |
| `:freesched-sdk` | `freesched-sdk-0.1.1.aar` | Zero-UI Android SDK: `FreeSchedRuntimeAdapter`, deterministic offline `Auto` policy, pre-load OOM guard, 5-model static `ReferenceModelManifest` (`Qwen3-4B-Instruct-2507 Q4_K_M` default, `Liquid AI LFM3-1.7B Q4_K_M`, `IBM Granite 4.2 3B Q4_K_M`, `IBM Granite 4.2 8B Q4_K_M`, `PocketCoder-13B-A3B v5.3`), redacted `freesched.bench.v1` receipt schema/validator, and `libfreesched.so` (exporting the frozen 6-symbol `fs_priv_sme2_*_v1` ABI). |
| `:runtime-llamacpp` | `freesched-runtime-llamacpp-0.1.1.aar` | Thin JNI adapter over pinned `llama.cpp` (`7c3a2127`) with `GGML_CPU_ALL_VARIANTS=ON`, the zero-split `CPU_FREESCHED_SME2` `ggml::cpu::extra_buffer_type` compiled into every CPU ISA variant at index 0 (`0002`), persistent per-context CPU threadpool (`0003-cpu-persistent-default-threadpool.patch`), and the fail-closed `libfreesched_vk_bridge.so` Vulkan ICD bridge (`0` direct `libvulkan.so` `DT_NEEDED`). |
| `:freepvr-icd` | `freesched-freepvr-icd-0.1.1.aar` | Optional bundled 16 KiB `libvulkan_powervr_mesa.so` (`freepvr-android-c06aa88b`, SHA-256 `dfcc907b13b284f1ad1afb627185ba0958a67128a1b12d1caa36e5baad65bab3` verified at build time). Never forced onto `:freesched-sdk` consumers. |
| `:workbench-app` | `freesched-workbench-v0.1.1-arm64-v8a.apk` | 3-screen Jetpack Compose reference app (`Workbench`, `Compare`, `Hardware`) running each backend leg in an isolated restartable `android:process` worker (`:worker_cpu`, `:worker_freepvr`, `:worker_stock`). |
| `:sample-consumer` | Debug APK | Minimal external-consumer verification app built strictly against the published Maven `:freesched-sdk` `.aar`. |

## Quickstart (Build, Verify & Package)

Prerequisites: Android SDK (API 35), NDK r27+, Gradle 8.x, Python 3, `ANDROID_HOME` set.

```bash
# 1. Fetch and SHA-256 verify pinned llama.cpp, Vulkan/SPIRV headers, and FreePVR ICD
./scripts/fetch-android-runtime-deps.sh

# 2. Build, test, verify 16 KiB ELF/zipalign + 6 SME2 ABI exports, and stage RC artifacts
./scripts/package-android-release.sh
```

Staged artifacts are written to gitignored `runs/release-v0.1.1/` with `SHA256SUMS.txt` and `release-manifest.json`.

### 1-Command External SDK Consumer Check

```bash
gradle -p android --no-daemon :freesched-sdk:publish :freesched-sdk:testDebugUnitTest :sample-consumer:assembleDebug
```

## Backends & Hardware Behavior

- **`Auto` / `FreeSched CPU_SME2` (Default):**
  - On ARMv9.2 SME2 devices (e.g. Pixel 11 / Tensor G6), `:runtime-llamacpp` registers `CPU_FREESCHED_SME2` at index 0 of `ggml_backend_cpu_get_extra_buffer_types()` against `libfreesched.so`'s frozen `fs_priv_sme2_*_v1` ABI (`0002-cpu-freesched-sme2-extra-buft.patch`): zero graph splits (`splits=1`), load-time weight packing (excluding embeddings and output heads while preserving all `blk.*.attn_output.weight` layers), single-thread 2-way `F16 -> F32 FMOPA` prefill (`M >= 2`), `#89` zero-bloat 4-K `USDOT`/`SDOT` layouts with static `M=1` multi-thread decode directly on `ggml-cpu`'s threadpool (`ggml_threadpool_chunk_{set,add}`), `#90` persistent per-context default threadpool (`0003-cpu-persistent-default-threadpool.patch`) + tuned decode dispatch, and immutable-mmap-gated `madvise(MADV_DONTNEED)` eviction of clean read-only file-backed pages (preserving `no-mmap` safely).
  - On non-SME2 devices (e.g. Pixel 10 / Tensor G5), `ggml_backend_cpu_freesched_sme2_buffer_type()` returns `nullptr` and falls back cleanly to `llama.cpp`'s multi-variant ARM64 NEON (`CPU_REPACK`, `android_armv9.0_1`) backend with zero overhead.
- **`FreePVR` (Manual Experimental Override):** Explicit fail-closed `vk_icdGetInstanceProcAddr` bridge to bundled `libvulkan_powervr_mesa.so` (`freepvr-android-c06aa88b`, SHA-256 `dfcc907b13b284f1ad1afb627185ba0958a67128a1b12d1caa36e5baad65bab3`) with `FA_COOPMAT1 sgs64` (`0001-vk-imagination-fa-coopmat1-sgs64.patch`), verified `VkPhysicalDeviceDriverProperties` (`vkIsFreePvr=true`), nonzero GPU dispatches, and `0` mock fallbacks.
- **`Stock Vulkan` (Manual Experimental Override):** System `/system/lib64/libvulkan.so` in isolated `:worker_stock` with Flash Attention disabled for compatibility.
- **Privilege & Benchmark Disclosure:** All APK execution runs strictly inside the unprivileged **Android app sandbox (unrooted, `no root / no su`, `SELinux Enforcing`)** via Android SAF (`OpenDocument`) descriptors (`energy_verified=false`). Native CLI confirmation sweeps run unrooted over USB-tethered ADB (`uid=2000`, `SELinux Enforcing`, `sched_pixel`, `energy_verified=false`). Exact greedy stock parity (bit-identical) holds on `Qwen3-4B` (single-turn + 10-turn), `PocketCoder-13B-A3B`, and `Granite-4.2-8B`; `Granite-4.2-3B` (char 127; single-turn decode `-0.85%` vs stock) and `LFM3-1.7B` (char 91) exhibit normal FP16 accumulation drift matching `v0.1.0` (bit-exact vs `#89`). Headline speedups on `PocketCoder-13B-A3B` (`23.7×` decode) reflect stock `llama.cpp` memory thrashing (`12.4 GB` vs `7.9 GB`), and 10-turn chat (`5.6×` decode, `-96.4%` p95 ITL vs `#89` / `-87.1%` vs stock) reflects stock tearing down and rebuilding its CPU threadpool per turn. Unprivileged app-sandbox execution is reported distinctly from device bootloader/root state.

## `v0.1.1` Scope Boundaries

- **Included:** Memory-only multi-turn coding chat (`Workbench`, copy response + 1-tap copy fenced code blocks), SAF GGUF import + background SHA-256 verification + pre-load OOM guard, sequential 3-way `Compare` (`Quick` & `Proof`) with peak RAM (`VmHWM`) and redacted `freesched.bench.v1` JSON export, read-only `Hardware` telemetry inspector (65/35 dual-pane HUD on `>= 600.dp` foldables).
- **Explicitly Excluded:** Persistent chat database/history, markdown/syntax renderer, in-app GGUF downloader, localhost HTTP server, Play Store packaging, EdgeTPU execution in APK, accounts, telemetry upload, or cloud sync.
