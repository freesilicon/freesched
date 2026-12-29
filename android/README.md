<!-- SPDX-License-Identifier: Apache-2.0 -->
# FreeSched Android SDK & `FreeSched Workbench` (`v0.1.0`)

Multi-module Android (`arm64-v8a`, 16 KiB ELF + `zipalign -P 16`) build for the versioned `FreeSched` SDK `.aar` and the `FreeSched Workbench` reference APK.

## Module Architecture

| Module | Artifact | Role |
| --- | --- | --- |
| `:freesched-sdk` | `freesched-sdk-0.1.0.aar` | Zero-UI Android SDK: `FreeSchedRuntimeAdapter`, deterministic offline `Auto` policy, pre-load OOM guard, `ReferenceModelManifest`, redacted `freesched.bench.v1` receipt schema/validator, and `libfreesched.so` (exporting the frozen 6-symbol `fs_priv_sme2_*_v1` ABI). |
| `:runtime-llamacpp` | `freesched-runtime-llamacpp-0.1.0.aar` | Thin JNI adapter over pinned `llama.cpp` (`7c3a2127`) with `GGML_CPU_ALL_VARIANTS=ON`, the `libggml-freesched.so` `FreeSched CPU_SME2` `GGML_BACKEND_DL` plugin, and the fail-closed `libfreesched_vk_bridge.so` Vulkan ICD bridge (`0` direct `libvulkan.so` `DT_NEEDED`). |
| `:freepvr-icd` | `freesched-freepvr-icd-0.1.0.aar` | Optional bundled 16 KiB `libvulkan_powervr_mesa.so` (`freepvr-android-a04d6eb9`, SHA-256 verified at build time). Never forced onto `:freesched-sdk` consumers. |
| `:workbench-app` | `freesched-workbench-v0.1.0-arm64-v8a.apk` | 3-screen Jetpack Compose reference app (`Workbench`, `Compare`, `Hardware`) running each backend leg in an isolated restartable `android:process` worker (`:worker_cpu`, `:worker_freepvr`, `:worker_stock`). |
| `:sample-consumer` | Debug APK | Minimal external-consumer verification app built strictly against the published Maven `:freesched-sdk` `.aar`. |

## Quickstart (Build, Verify & Package)

Prerequisites: Android SDK (API 35), NDK r27+, Gradle 8.x, Python 3, `ANDROID_HOME` set.

```bash
# 1. Fetch and SHA-256 verify pinned llama.cpp, Vulkan/SPIRV headers, and FreePVR ICD
./scripts/fetch-android-runtime-deps.sh

# 2. Build, test, verify 16 KiB ELF/zipalign + 6 SME2 ABI exports, and stage RC artifacts
./scripts/package-android-release.sh
```

Staged artifacts are written to gitignored `runs/release-v0.1.0/` with `SHA256SUMS.txt` and `release-manifest.json`.

### 1-Command External SDK Consumer Check

```bash
gradle -p android --no-daemon :freesched-sdk:publish :freesched-sdk:testDebugUnitTest :sample-consumer:assembleDebug
```

## Backends & Hardware Behavior

- **`Auto` / `FreeSched CPU_SME2` (Default):**
  - On ARMv9.2 SME2 devices (e.g. Pixel 11 / Tensor G6), `:runtime-llamacpp` loads `libggml-freesched.so` against `libfreesched.so`'s frozen `fs_priv_sme2_*_v1` ABI: single-thread 2-way `F16 -> F32 FMOPA` prefill (`-tb 1`), multi-thread stateless NEON `SMLAL` decode (`-t 4`), persistent weight packing, and safe `madvise(MADV_DONTNEED)` eviction of clean read-only file-backed pages (preserving `no-mmap` safely).
  - On non-SME2 devices (e.g. Pixel 10 / Tensor G5), `libggml-freesched.so` registers `0` devices and falls back cleanly to `llama.cpp`'s multi-variant ARM64 NEON backend (`android_armv9.0_1`) with zero overhead.
- **`FreePVR` (Manual Experimental Override):** Explicit fail-closed `vk_icdGetInstanceProcAddr` bridge to bundled `libvulkan_powervr_mesa.so` (`freepvr-android-a04d6eb9`) with `FA_COOPMAT1 sgs64`, verified `VkPhysicalDeviceDriverProperties` (`vkIsFreePvr=true`), nonzero GPU dispatches, and `0` mock fallbacks.
- **`Stock Vulkan` (Manual Experimental Override):** System `/system/lib64/libvulkan.so` in isolated `:worker_stock` with Flash Attention disabled for compatibility.
- **Privilege Model:** All execution runs strictly inside the unprivileged **Android app sandbox (no root / no `su`, `SELinux Enforcing`)** via Android SAF (`OpenDocument`) descriptors. Unprivileged app-sandbox execution is reported distinctly from device bootloader/root state.

## `v0.1.0` Scope Boundaries

- **Included:** Memory-only multi-turn coding chat (`Workbench`, copy response + 1-tap copy fenced code blocks), SAF GGUF import + background SHA-256 verification + pre-load OOM guard, sequential 3-way `Compare` (`Quick` & `Proof`) with peak RAM (`VmHWM`) and redacted `freesched.bench.v1` JSON export, read-only `Hardware` telemetry inspector (65/35 dual-pane HUD on `>= 600.dp` foldables).
- **Explicitly Excluded:** Persistent chat database/history, markdown/syntax renderer, in-app GGUF downloader, localhost HTTP server, Play Store packaging, EdgeTPU execution in APK, accounts, telemetry upload, or cloud sync.
