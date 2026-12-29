# FreeSched Android AAR & Workbench — Proof Notes

Copyright 2026 FreeSilicon Contributors. SPDX-License-Identifier: Apache-2.0.

## Multi-Module Layout (`android/`)

- `:freesched-sdk` — zero-UI versioned AAR (`org.freesilicon.freesched:freesched-sdk:0.1.0`, **833 KB** stripped), policy/OOM guard, `freesched.bench.v1` schema serializer/redactor/validator, and JNI adapter (`libfreesched.so`).
- `:freepvr-icd` — optional pinned `freesilicon/mesa` Android ICD module (`freepvr-android-00b08ed3`, `libvulkan_powervr_mesa.so`, **9.0 MB** stripped, SHA-256 verified at stage time).
- `:runtime-llamacpp` — pinned `llama.cpp` (`7c3a2127f64eb579177cd73ac1a3d83f01a1d545`) with `GGML_CPU_ALL_VARIANTS=ON` (7 ARM64 ISA variants) + `ggml-vulkan` carrying the Imagination `FA_COOPMAT1 sgs64` patch (`android/runtime-llamacpp/patches/0001-vk-imagination-fa-coopmat1-sgs64.patch`), linked strictly to `libfreesched_vk_bridge.so` (zero `DT_NEEDED` on `libvulkan.so`, **22 MB** stripped).
- `:workbench-app` — `FreeSched Workbench` (`v0.1.0`, **49 MB** stripped release APK, `extractNativeLibs=false`), 3-screen Tactile Precision Jetpack Compose UI (`Workbench`, `Compare`, `Hardware`, `600.dp` compact sheet vs 65/35 foldable split rail, Two-Tier Hardware HUD) using isolated restartable worker processes (`:worker_cpu`, `:worker_freepvr`, `:worker_stock`) via AIDL.
- `:sample-consumer` — external-consumer sample built strictly against `org.freesilicon.freesched:freesched-sdk:0.1.0` from the local Maven bundle.

## Host-Verified Checks

| Check | Command | Result |
|---|---|---|
| Strict headers C11/C++17 & C++ tests | `make verify` | PASS, 0 warnings (`-Wall -Wextra -Werror`) |
| Async-ring source audit | `./scripts/audit-no-async-ring.sh` | PASS, 0 forbidden references |
| Clean-room audit | `./scripts/clean-room-audit.sh` | PASS, 344 files, 0 errors |
| Android playbook smoke | `./scripts/verify-android-playbook-smoke.sh` | PASS, 34/34 links, host-mock green |
| `freesched.bench.v1` schema & redaction tests | `python3 -m unittest -v tests/test_freesched_bench_schema.py` | PASS, 8/8 OK |
| JVM unit tests (`:freesched-sdk`) | `gradle -p android :freesched-sdk:testDebugUnitTest --no-daemon` | PASS |
| Tactile Precision UI audit | `verify_app_design.py --design android/workbench-app/DESIGN.md --compose-dir android/workbench-app/src/main/java` | PASS (`ok: true`, `0` errors, `0` Compose warnings) |
| 16 KiB ELF + `zipalign -P 16` | `scripts/verify-android-16k-aar.sh` on all 3 AARs + APK | PASS (`freesched-sdk` 853,445 B, `freepvr-icd` 9,461,526 B, `runtime-llamacpp` 23,326,199 B, `workbench-app` 51,844,248 B; all 17 `.so` `PT_LOAD 0x4000`, `zipalign -P 16` OK) |
| `DT_NEEDED` audit (`workbench-app-release.apk`) | `llvm-readelf -d` | PASS (0 direct `libvulkan.so` deps across all 17 `.so` files) |
| External consumer build | `:sample-consumer:assembleDebug` vs `freesched-sdk:0.1.0` Maven bundle | PASS |

## Unprivileged App Sandbox Device Proof (`v0.1.0`, FreePVR `00b08ed3` + `FA_COOPMAT1 sgs64` + `GGML_CPU_ALL_VARIANTS`)

Executed inside the normally installed stripped 49 MB release APK running in an **unprivileged Android app sandbox** (`no root / no su`, normal Android app UID, `SELinux Enforcing`, `NO Termux`, `NO adb-only shell execution`) with `Qwen3-4B-Instruct-2507 Q4_K_M` (`2,497,281,120` bytes, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`), `extractNativeLibs=false`, verified across two generations of Tensor lab hardware (Android 17 `user` builds; app-process privilege only — distinct from locked-bootloader retail attestation):

1. **Pixel 11 Pro XL (Tensor G6, `PowerVR C-Series CXTP-48-1536`, 16 GB RAM, Android 17 `user`, `1080×2404` compact)**
2. **Pixel 10 Pro Fold (Tensor G5, `PowerVR D-Series DXT-48-1536`, 16 GB RAM, Android 17 `user`, `2076×2152` unfolded `>= 600.dp` 65/35 split rail, imported via Android SAF picker `source_kind=saf_picker`)**

### Live SDK Adapter & Hardware Inspector Proof (`libfreesched.so`)

On both devices inside the unprivileged app sandbox (using Android `ro.soc.model` topology detection and `VkPhysicalDeviceDriverProperties` FreePVR identification; frozen `freesched.bench.v1` wire values `privilege_state="unrooted_app"` and `direct_transport_status="eacces_unrooted"` describe app-process privilege, not device bootloader lock state):

| Field | Pixel 11 Pro XL (Tensor G6) | Pixel 10 Pro Fold (Tensor G5) |
|---|---|---|
| `adapter_probe` | `ok` | `ok` |
| `driverName()` | `FreePVR (PowerVR C-Series CXTP-48-1536 MC1 (FreePVR — FreeSilicon.org))` | `FreePVR (PowerVR D-Series DXT-48-1536 (FreePVR — FreeSilicon.org))` |
| `vkDeviceActive` / `vkIsFreePvr` | `true` / `true` | `true` / `true` |
| `vkHasExtMemoryDmabuf` / `vkHasExtSemaphoreFd` | `true` / `true` | `true` / `true` |
| `vkMockFallbacks` | `0` | `0` |
| `device_page_size` / `artifact_16k_aligned` | `4096 B` / `true` | `4096 B` / `true` |
| `tpu_direct` / `tpu_southbound` | `eacces_unrooted` / `disabled_default` | `eacces_unrooted` / `disabled_default` |
| Auto-selected CPU ISA variant (`GGML_CPU_ALL_VARIANTS`) | `libggml-cpu-android_armv9.2_2.so` | `libggml-cpu-android_armv9.0_1.so` |

### Matched 4-Leg Matrix (`Qwen3-4B-Instruct-2507 Q4_K_M`, 32 greedy tokens, seed 42, `temp=0`, `top_k=1`)

#### Device 1: Pixel 11 Pro XL (Tensor G6, `CXTP-48-1536`) — 13/13 Assertions PASS

| Leg | Process | FA | Mode | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Dispatches / Submits | Parity vs CPU | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU (`armv9.2_2`) | `:worker_cpu` | ON | — | 1996.6 | 403.8 | 43.25 | 6.68 | 0 / 0 | `reference` (32/32) | Coherent (`"- Unified memory eliminates the need..."`) |
| FreePVR (`00b08ed3`) | `:worker_freepvr` | ON (`sgs64`) | FP16 | 771.9 | 4456.7 | 7.33 | 2.87 | 1988 / 326 (`mock=0`) | `within_tolerance` (18/32) | Coherent (`"- Unified memory eliminates the need..."`) |
| FreePVR (`00b08ed3`) | `:worker_freepvr` | ON (`sgs64`) | FP32 (`DISABLE_F16`) | 787.5 | 4411.2 | 7.38 | 2.89 | 1988 / 326 (`mock=0`) | `within_tolerance` (18/32); **`char_exact` 32/32 vs FP16** | Bit-identical to FreePVR FP16 (`d8e8f0fd...`) |
| Stock ImgTec (`26.1@6967606`) | `:worker_stock` | OFF (ON `SIGABRT`s) | FP16 | 1060.6 | 4581.4 | 3.72 | 2.91 | 2345 / 361 (`mock=0`) | `mismatch` (0/32) | Corrupt multilingual gibberish (`"!\n\n (tempts..."`) |

#### Device 2: Pixel 10 Pro Fold (Tensor G5, `DXT-48-1536`, SAF Picker) — 13/13 Assertions PASS

| Leg | Process | FA | Mode | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Dispatches / Submits | Parity vs CPU | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU (`armv9.0_1`) | `:worker_cpu` | ON | — | 2334.5 | 459.5 | 37.05 | 7.27 | 0 / 0 | `reference` (32/32) | Coherent (`"- Unified memory eliminates the need..."`) |
| FreePVR (`00b08ed3`) | `:worker_freepvr` | ON (`sgs64`) | FP16 | 831.7 | 6365.0 | 4.53 | 2.31 | 1988 / 326 (`mock=0`) | `within_tolerance` (18/32) | Coherent (`"- Unified memory eliminates the need..."`) |
| FreePVR (`00b08ed3`) | `:worker_freepvr` | ON (`sgs64`) | FP32 (`DISABLE_F16`) | 789.4 | 6381.0 | 4.53 | 2.32 | 1988 / 326 (`mock=0`) | `within_tolerance` (18/32); **`char_exact` 32/32 vs FP16** | Bit-identical to FreePVR FP16 |
| Stock ImgTec (`26.1@6967606`) | `:worker_stock` | OFF (ON `SIGABRT`s) | FP16 | 1051.7 | 7903.1 | 2.16 | 3.18 | 2345 / 361 (`mock=0`) | `mismatch` (0/32) | Corrupt gibberish (`"!\n\n           Microsoft!!!..."`) |

### Fail-Closed & Redaction Verification (Both Devices)

- **Process isolation:** `unique_pids=4` (`main`, `:worker_cpu`, `:worker_freepvr`, `:worker_stock`).
- **Missing driver negative test:** `loaded=false`, `identity_verified=false`, `vk_gpu_dispatches=0`, `error_code=missing_driver` (PASS on both devices).
- **Wrong driver negative test (`/system/lib64/libvulkan.so` passed as FreePVR):** `loaded=true`, `identity_verified=false`, `identity_mismatch=true`, `vk_is_freepvr=false`, `vk_gpu_dispatches=0`, `error_code=driver_identity_mismatch` (PASS on both devices).
- **Redacted `freesched.bench.v1` receipts:** both devices emitted `validity.status="valid"` (`reasons=[]`, `is_diagnostic_only=false`) receipts passing `tests/test_freesched_bench_schema.py` (`validate_bench_receipt`: 0 errors), with `privilege_state="unrooted_app"` / `tpu.direct_transport_status="eacces_unrooted"` (app-process privilege, not bootloader lock state), `energy_j_per_tok=null`, `energy_measurement_source="unvalidated_battery_manager_only"`, and zero serials, Android IDs, paths, or prompt/output text.
- **Interactive UI proof:** verified live SAF import + background SHA-256 verification, live streaming coding response on FreePVR (`Copy response` + 1-tap `Copy code`), live sequential 3-way `Compare` bars + receipt export, `Hardware` inspector (`adapter_probe=ok`), compact `ModalBottomSheet` HUD (`1080×2404`), and expanded 65/35 dual-pane Hardware HUD split rail (`2076×2152` unfolded Pixel 10 Pro Fold).

## Known Follow-Ups (Post-Phase 2 / Pre-Release)

- **D12 energy instrumentation:** `energy_j_per_tok` remains `null` (`unvalidated_battery_manager_only`) until validated ODPM/power-rail instrumentation is qualified.
- **PocketCoder-13B-A3B v5.3 pin:** manifest entry stays `Release pin pending · 16 GB+ RAM` until final release artifact SHA-256 is frozen.
- **Signed GitHub Release & release keystore:** GitHub Release publication and public tagging remain owner-gated (`WAITING_FOR_HUMAN`).
