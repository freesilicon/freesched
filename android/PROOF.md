# FreeSched Android AAR & Workbench — Proof Notes

Copyright 2026 FreeSilicon Contributors. SPDX-License-Identifier: Apache-2.0.

## Multi-Module Layout (`android/`)

- `:freesched-sdk` — zero-UI versioned AAR (`org.freesilicon.freesched:freesched-sdk:0.1.0`, **869 KB** stripped), policy/OOM guard, 4-model static `ReferenceModelManifest` (`Qwen3-4B-Instruct-2507 Q4_K_M` default, `Liquid AI LFM3-1.7B Q4_K_M`, `IBM Granite 4.2 8B Q4_K_M`, `PocketCoder-13B-A3B v5.3`), `freesched.bench.v1` schema serializer/redactor/validator, and JNI adapter (`libfreesched.so`, exporting the frozen 6-symbol `fs_priv_sme2_*_v1` ABI with `#84` `USDOT`/`SDOT` packed GEMV decode and `#86` `HWCAP2_SME_F16F32` bit-27 detection).
- `:freepvr-icd` — optional pinned `freesilicon/mesa` Android ICD module (`freepvr-android-fd3e5be7`, `libvulkan_powervr_mesa.so`, **9.1 MB** stripped, SHA-256 verified at stage time).
- `:runtime-llamacpp` — pinned `llama.cpp` (`7c3a2127f64eb579177cd73ac1a3d83f01a1d545`) with `GGML_CPU_ALL_VARIANTS=ON` (7 ARM64 ISA variants), the zero-split `CPU_FREESCHED_SME2` `ggml::cpu::extra_buffer_type` registered at index 0 ahead of `CPU_REPACK` (`android/runtime-llamacpp/patches/0002-cpu-freesched-sme2-extra-buft.patch`, load-time packing + 1T F16-FMOPA prefill + multi-thread `USDOT`/`SDOT` decode via `ggml_threadpool_chunk_{set,add}` + immutable-mmap-gated `MADV_DONTNEED` eviction), and `ggml-vulkan` carrying the Imagination `FA_COOPMAT1 sgs64` patch (`android/runtime-llamacpp/patches/0001-vk-imagination-fa-coopmat1-sgs64.patch`), linked strictly to `libfreesched_vk_bridge.so` (zero `DT_NEEDED` on `libvulkan.so`, **22 MB** stripped).
- `:workbench-app` — `FreeSched Workbench` (`v0.1.0`, **50 MB** stripped release APK, `extractNativeLibs=false`), 3-screen Tactile Precision Jetpack Compose UI (`Workbench`, `Compare`, `Hardware`, `600.dp` compact sheet vs 65/35 foldable split rail, Two-Tier Hardware HUD) using isolated restartable worker processes (`:worker_cpu`, `:worker_freepvr`, `:worker_stock`) bound with `BIND_IMPORTANT` via AIDL.
- `:sample-consumer` — external-consumer sample built strictly against `org.freesilicon.freesched:freesched-sdk:0.1.0` from the local Maven bundle.

## Host-Verified Checks (`v0.1.0` Release Candidate)

| Check | Command | Result |
|---|---|---|
| Release packaging & ABI audit | `./scripts/package-android-release.sh` | PASS (`freesched-workbench-v0.1.0-arm64-v8a.apk` 50 MB, `freesched-sdk-0.1.0.aar` 869 KB, `freesched-runtime-llamacpp-0.1.0.aar` 22 MB, `freesched-freepvr-icd-0.1.0.aar` 9.1 MB; all 17 `.so` `PT_LOAD 0x4000`, `zipalign -P 16` OK, 0 direct `libvulkan.so` `DT_NEEDED`, all 6 `fs_priv_sme2_*_v1` symbols exported, `CPU_FREESCHED_SME2` linked in `libggml-cpu-android_armv9.2_2.so`, FreePVR unstripped + stripped SHA-256 verified, `SHA256SUMS.txt` + `release-manifest.json` staged in gitignored `runs/release-v0.1.0/`) |
| Async-ring source audit | `./scripts/audit-no-async-ring.sh` | PASS, 0 forbidden references |
| Clean-room audit | `./scripts/clean-room-audit.sh` | PASS, 353+ files, 0 errors |
| Android playbook smoke | `./scripts/verify-android-playbook-smoke.sh` | PASS, 34/34 links, host-mock green |
| `freesched.bench.v1` schema & redaction tests | `python3 tests/test_freesched_bench_schema.py` | PASS, 8/8 OK |
| JVM unit tests (`:freesched-sdk`) | `gradle -p android :freesched-sdk:testDebugUnitTest --no-daemon` | PASS |
| Tactile Precision UI audit | `verify_app_design.py --design android/workbench-app/DESIGN.md --compose-dir android/workbench-app/src/main/java` | PASS (`ok: true`, `0` errors, `0` Compose warnings) |
| External consumer build | `:sample-consumer:assembleDebug` vs `freesched-sdk:0.1.0` Maven bundle | PASS |

## Unprivileged App Sandbox Device Proof (`v0.1.0` RC: `CPU_FREESCHED_SME2` `extra_buffer_type` + `#84` `USDOT`/`SDOT` + `#86` + FreePVR `fd3e5be7`)

Executed inside the normally installed stripped 50 MB release APK running in an **unprivileged Android app sandbox** (`no root / no su`, normal Android app UID, `SELinux Enforcing`, `NO Termux`, `NO adb-only shell execution`) with `Qwen3-4B-Instruct-2507 Q4_K_M` (`2,497,281,120` bytes, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`), `extractNativeLibs=false`, verified across two generations of Tensor lab hardware (Android 17 `user` builds; app-process privilege only — distinct from locked-bootloader retail attestation):

1. **Pixel 11 Pro XL (Tensor G6, `PowerVR C-Series CXTP-48-1536`, ARMv9.2 SME2 512-bit, 16 GB RAM, Android 17 `user`, `1080×2404` compact)**
2. **Pixel 10 Pro Fold (Tensor G5, `PowerVR D-Series DXT-48-1536`, non-SME2 ARMv9.0 NEON fallback, 16 GB RAM, Android 17 `user`, `2076×2152` unfolded `>= 600.dp` 65/35 split rail)**

### Live SDK Adapter & Hardware Inspector Proof (`libfreesched.so` + `CPU_FREESCHED_SME2` `extra_buffer_type`)

On both devices inside the unprivileged app sandbox (frozen `freesched.bench.v1` wire values `privilege_state="unrooted_app"` and `direct_transport_status="eacces_unrooted"` describe app-process privilege, not device bootloader lock state):

| Field | Pixel 11 Pro XL (Tensor G6) | Pixel 10 Pro Fold (Tensor G5) |
|---|---|---|
| `adapter_probe` | `ok` | `ok` |
| `cpu_sme2` | `active (512-bit)` (`252` packed tensors across 36 layers, `2,401 MiB` packed, `2,069 MiB` evicted, `splits=1`, `output.weight` excluded) | `off (NEON)` (clean `nullptr` fallback, `0` packed) |
| `driverName()` | `FreePVR (PowerVR C-Series CXTP-48-1536 MC1 (FreePVR — FreeSilicon.org))` | `FreePVR (PowerVR D-Series DXT-48-1536 (FreePVR — FreeSilicon.org))` |
| `vkDeviceActive` / `vkIsFreePvr` | `true` / `true` | `true` / `true` |
| `vkHasExtMemoryDmabuf` / `vkHasExtSemaphoreFd` | `true` / `true` | `true` / `true` |
| `vkMockFallbacks` | `0` | `0` |
| `device_page_size` / `artifact_16k_aligned` | `4096 B` / `true` | `4096 B` / `true` |
| `tpu_direct` / `tpu_southbound` | `eacces_unrooted` / `disabled_default` | `eacces_unrooted` / `disabled_default` |
| Auto-selected CPU ISA variant (`GGML_CPU_ALL_VARIANTS`) | `libggml-cpu-android_armv9.2_2.so` (`CPU_FREESCHED_SME2` `extra_buffer_type` index 0) | `libggml-cpu-android_armv9.0_1.so` (`CPU_REPACK` NEON) |

### Matched 4-Leg Matrix (`Qwen3-4B-Instruct-2507 Q4_K_M`, `python_is_prime_v1`, 32 greedy tokens, seed 42, `temp=0`, `top_k=1`)

All 6 verified CPU & FreePVR legs across both Tensor G6 and Tensor G5 produced the exact same 32-token output (`sha256: a787de0ab148...`, **`32/32 char_exact`**).

#### Device 1: Pixel 11 Pro XL (Tensor G6, `CXTP-48-1536`, SME2 Active, `splits=1`) — 13/13 Assertions PASS

| Leg | Process | FA | Mode | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak `VmHWM` (MiB) | Dispatches / Submits | Parity vs CPU | Output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `FreeSched CPU_SME2` | `:worker_cpu` | ON | Load-time pack + 1T F16-FMOPA prefill + 4T `USDOT`/`SDOT` decode (`extra_buffer_type`) | 1,706 | 808.5 | 21.05 | **7.24** *(vs 3.74 `CPU_REPACK`)* | **3,213.5** *(2,069 MiB evicted; -1,727 MiB vs `CPU_REPACK`)* | 249 prefill / 7,815 decode (`0` fallbacks) | `reference` (32/32) | Coherent (`" A prime number is a natural number..."`, `a787de0ab148...`) |
| FreePVR (`fd3e5be7`) | `:worker_freepvr` | ON (`sgs64`) | FP16 | 728 | 4,395.8 | **9.05** *(2.13× Stock)* | **3.51** *(2.37× Stock)* | 2,527.8 | 1988 / 326 (`mock=0`) | **`char_exact` (32/32)** | Bit-identical to `FreeSched CPU_SME2` (`a787de0ab148...`) |
| FreePVR (`fd3e5be7`) | `:worker_freepvr` | ON (`sgs64`) | FP32 (`DISABLE_F16`) | 721 | 4,419.9 | 8.87 | 3.51 | 2,527.6 | 1988 / 326 (`mock=0`) | **`char_exact` 32/32 vs CPU & FP16** | Bit-identical (`a787de0ab148...`) |
| Stock ImgTec (`26.1@6967606`) | `:worker_stock` | OFF (ON `SIGABRT`s) | FP16 | 884 | 4,013.6 | 4.24 | 1.48 | 2,822.3 | 2345 / 361 (`mock=0`) | `mismatch` (0/32) | Corrupt multilingual gibberish |

#### Device 2: Pixel 10 Pro Fold (Tensor G5, `DXT-48-1536`, Clean NEON Fallback) — 13/13 Assertions PASS

| Leg | Process | FA | Mode | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak `VmHWM` (MiB) | Dispatches / Submits | Parity vs CPU | Output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU (`armv9.0_1`) | `:worker_cpu` | ON | `CPU_REPACK` NEON fallback (`sme2=false`) | 1,811 | 386.9 | 44.02 | 9.00 | 4,973.6 | 0 / 0 | `reference` (32/32) | Coherent (`" A prime number is a natural number..."`, `a787de0ab148...`) |
| FreePVR (`fd3e5be7`) | `:worker_freepvr` | ON (`sgs64`) | FP16 | 647 | 6,016.9 | **6.95** *(2.77× Stock)* | 2.50 | 2,563.1 | 1988 / 326 (`mock=0`) | **`char_exact` (32/32)** | Bit-identical to CPU & Tensor G6 (`a787de0ab148...`) |
| FreePVR (`fd3e5be7`) | `:worker_freepvr` | ON (`sgs64`) | FP32 (`DISABLE_F16`) | 633 | 5,980.7 | 7.15 | 2.49 | 2,563.0 | 1988 / 326 (`mock=0`) | **`char_exact` 32/32 vs CPU & FP16** | Bit-identical (`a787de0ab148...`) |
| Stock ImgTec (`26.1@6967606`) | `:worker_stock` | OFF (ON `SIGABRT`s) | FP16 | 802 | 6,769.4 | 2.51 | 3.43 | 2,858.2 | 2345 / 361 (`mock=0`) | `mismatch` (0/32) | Corrupt gibberish |

### Fail-Closed, Fault-Diff & Redaction Verification (Both Devices)

- **Process isolation:** `unique_pids=4` (`main`, `:worker_cpu`, `:worker_freepvr`, `:worker_stock`).
- **Missing driver negative test:** `loaded=false`, `identity_verified=false`, `vk_gpu_dispatches=0`, `error_code=missing_driver` (PASS on both devices).
- **Wrong driver negative test (`/system/lib64/libvulkan.so` passed as FreePVR):** `loaded=true`, `identity_verified=false`, `identity_mismatch=true`, `vk_is_freepvr=false`, `vk_gpu_dispatches=0`, `error_code=driver_identity_mismatch` (PASS on both devices).
- **Fault checks:** `0` new faults and `dropbox: clean` on both devices.
- **Redacted `freesched.bench.v1` receipts:** both devices emitted `validity.status="valid"` (`reasons=[]`, `is_diagnostic_only=false`) receipts validated with `jsonschema` against `schemas/freesched.bench.v1.schema.json` (0 errors), with `privilege_state="unrooted_app"` / `tpu.direct_transport_status="eacces_unrooted"` (app-process privilege, not bootloader lock state), `energy_j_per_tok=null`, `energy_measurement_source="unvalidated_battery_manager_only"`, and zero serials, Android IDs, paths, or prompt/output text.
- **Interactive UI proof:** visually inspected live screenshots on Pixel 11 Pro XL (`Workbench` showing `Auto (SME2)` / `FreeSched SME2` and `Hardware` showing `cpu_sme2: active (512-bit)` + `FreePVR` + `adapter_probe: ok`) and unfolded Pixel 10 Pro Fold (`2076×2152` 65/35 dual-pane Live hardware rail showing `cpu_sme2: off (NEON)` + `FreePVR`).

## Known Follow-Ups (Post-`v0.1.0` RC)

- **D12 energy instrumentation:** `energy_j_per_tok` remains `null` (`unvalidated_battery_manager_only`) until validated ODPM/power-rail instrumentation is qualified.
- **PocketCoder-13B-A3B v5.3 pin:** manifest entry stays `Release pin pending · 16 GB+ RAM` until final release artifact SHA-256 is frozen.
- **Signed GitHub Release & release keystore:** GitHub Release publication and public tagging remain owner-gated (`WAITING_FOR_HUMAN`).
