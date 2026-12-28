# FreeSched Android AAR & Workbench — Proof Notes

Copyright 2026 FreeSilicon Contributors. SPDX-License-Identifier: Apache-2.0.

## Multi-Module Layout (`android/`)

- `:freesched-sdk` — zero-UI versioned AAR (`org.freesilicon.freesched:freesched-sdk:0.1.0`), policy/OOM guard, `freesched.bench.v1` schema serializer/redactor/validator, and JNI adapter (`libfreesched.so`).
- `:freepvr-icd` — optional pinned `freesilicon/mesa` Android ICD module (`freepvr-android-079c657e`, `libvulkan_powervr_mesa.so`, SHA-256 verified at stage time).
- `:runtime-llamacpp` — pinned `llama.cpp` (`7c3a2127f64eb579177cd73ac1a3d83f01a1d545`) CPU + `ggml-vulkan` linked strictly to `libfreesched_vk_bridge.so` (zero `DT_NEEDED` on `libvulkan.so`).
- `:workbench-app` — `FreeSched Workbench` APK (`extractNativeLibs=false`) using isolated restartable worker processes (`:worker_cpu`, `:worker_freepvr`, `:worker_stock`) via AIDL.
- `:sample-consumer` — external-consumer sample built strictly against `org.freesilicon.freesched:freesched-sdk:0.1.0` from the local Maven bundle.

## Host-Verified Checks

| Check | Command | Result |
|---|---|---|
| Strict headers C11/C++17 | `make verify-headers` | PASS, 0 warnings (`-Wall -Wextra -Werror`) |
| Async-ring source audit | `./scripts/audit-no-async-ring.sh` | PASS, 0 forbidden references |
| Clean-room audit | `./scripts/clean-room-audit.sh` | PASS, 310 files, 0 errors |
| `freesched.bench.v1` schema & redaction tests | `python3 -m unittest -v tests/test_freesched_bench_schema.py` | PASS, 8/8 OK |
| JVM unit tests (`:freesched-sdk`) | `gradle -p android :freesched-sdk:testDebugUnitTest --no-daemon` | PASS |
| 16 KiB ELF + uncompressed packaging | `scripts/verify-android-16k-aar.sh` | PASS (`freesched-sdk-release.aar`, `freepvr-icd-release.aar`, `runtime-llamacpp-release.aar`, `workbench-app-release.apk`; all 10 `.so` files `PT_LOAD 0x4000`) |
| `DT_NEEDED` audit (`workbench-app-release.apk`) | `llvm-readelf -d` | PASS (0 direct `libvulkan.so` deps; `libggml-vulkan.so` -> `libfreesched_vk_bridge.so` only) |
| External consumer build | `:sample-consumer` vs `freesched-sdk:0.1.0` Maven bundle | PASS |
| Incremental APK rebuild (`LLAMA_FLASH_ATTN_TYPE_DISABLED` + fail-closed parity gate) | `gradle -p android :workbench-app:assembleRelease --no-daemon` + `verify-android-16k-aar.sh` | PASS (273,935,869 bytes unstripped; all 10 `.so` `PT_LOAD 0x4000`; `zipalign` not on host PATH in rerun) |

## Unrooted Retail Device Proof (Pixel 11 Pro XL, Tensor G6, Android 17 `user`/`Enforcing`)

Executed inside a normally installed signed release-like APK (`NO Termux`, `NO root`, `NO adb-only shell execution`) importing `Qwen3-4B-Instruct-2507 Q4_K_M` (`2,497,281,120` bytes, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`) through the Android SAF picker (`ACTION_OPEN_DOCUMENT`), `extractNativeLibs=false`.

- Device page size reported at runtime: `4096` bytes; shipped artifact alignment: `16384` bytes (`PT_LOAD 0x4000`).
- Driver identity & packaging: `freepvr_so_packaged=true` (`libvulkan_powervr_mesa.so`, `10,626,648` bytes), `driverName="FreePVR"`, `driverInfo="https://freesilicon.org | Mesa 27.0.0-devel (git-079c657e41)"`, `vendor_id=0x1010`, `device_id=0x70244810`, `api=1.4.368`, `vk_is_freepvr=true`, `vk_has_ext_memory_dmabuf=true`, `vk_has_ext_semaphore_fd=true`, `vk_mock_fallbacks=0`.
- Model hash & OOM guard: `model_sha256_verified=true`, `oom_guard_passed=true` (`16 GB` RAM class, `15654 MiB` total).
- Process isolation (`android:process`): `unique_pids=4` (`main`, `:worker_cpu`, `:worker_freepvr`, `:worker_stock`).
- Fail-closed negative tests (isolated `:worker_freepvr` restarts):
  - Missing driver -> `loaded=false`, `identity_verified=false`, `vk_gpu_dispatches=0`, `error_code=missing_driver` (PASS).
  - Wrong driver (`/system/lib64/libvulkan.so` passed as FreePVR) -> `loaded=true`, `identity_verified=false`, `identity_mismatch=true`, `vk_is_freepvr=false`, `driver_name="PowerVR C-Series Vulkan Driver"`, `vk_gpu_dispatches=0`, `error_code=driver_identity_mismatch` (PASS).

### Comparison A: `llama.cpp` Default Flash Attention (`AUTO` -> `ENABLED`)

| Leg | Process | Result | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | GPU Layers | Dispatches / Submits | Parity vs CPU | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU (`ggml-cpu`) | `:worker_cpu` | PASS | 2057.7 | 409.6 | 41.58 | 8.50 | 0 | 0 / 0 | reference | Coherent (`"- Unified memory eliminates the need..."`) |
| FreePVR (`079c657e`) | `:worker_freepvr` | Execution OK / Parity FAIL | 769.0 | 4433.8 | 7.65 | 2.67 | 36 | 1988 / 326 | `0/32` mismatch | Degenerate (`" rug!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"`, tokens `[28642, 0, 0, ...]`) |
| Stock ImgTec (`26.1@6967606`) | `:worker_stock` | CRASH (`SIGABRT`) | — | — | — | — | — | 0 / 0 | not evaluated | `worker_crashed:DeadObjectException` inside `ggml_vk_flash_attn` -> `vk::Device::createComputePipeline: ErrorUnknown`; main UI process survived unharmed |

### Comparison B: `LLAMA_FLASH_ATTN_TYPE_DISABLED` (Pinned in `llamacpp_jni.cpp`)

| Leg | Process | Result | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | GPU Layers | Dispatches / Submits | Parity vs CPU | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| CPU (`ggml-cpu`) | `:worker_cpu` | PASS | 2047.7 | 463.7 | 36.72 | 9.43 | 0 | 0 / 0 | reference | Coherent (`"- Unified memory eliminates the need for separate, dedicated VRAM and system RAM, reducing complexity and power consumption..."`) |
| FreePVR (`079c657e`) | `:worker_freepvr` | Execution OK / Prefix `18/32` | 781.4 | 4931.1 | 6.23 | 2.92 | 36 | 2348 / 361 | `18/32` mismatch | Coherent (`"- Unified memory eliminates the need for separate, dedicated VRAM and system RAM, reducing memory bandwidth bottlenecks..."`) |
| Stock ImgTec (`26.1@6967606`) | `:worker_stock` | Execution OK / Corrupt | 1082.8 | 4561.4 | 3.74 | 2.80 | 36 | 2345 / 361 | `0/32` mismatch | Corrupt (`"!\n\n (tempts! salarié phé..."`, token `0` flood) |

- Postflight device fault diff (Comparison B): `CLEAN` (0 new crashes, 0 ANRs, 0 tombstones; 0 faults from `:worker_cpu` or `:worker_freepvr`).
- Offline receipt validation: both runs emitted redacted `freesched.bench.v1` JSON passing `tests/test_freesched_bench_schema.py` (`validate_bench_receipt`: PASS, `energy_j_per_tok=null`, `energy_measurement_source="unvalidated_battery_manager_only"`, `tpu.direct_transport_status="eacces_unrooted"`, `tpu.southbound_status="disabled_default"`).
- Strict parity gate behavior: `Phase1GateRunner` keeps `phase1_cpu_freepvr_gate_pass=false` and `validity.status="invalid"` (`reasons=["freepvr_parity_mismatch"]`) when FreePVR is not `char_exact`/`token_exact` vs CPU; relaxing to FP16 prefix tolerance or disabling FP16 shaders (`GGML_VK_DISABLE_F16`) is a pending Phase 1 review decision.

## Known Follow-Ups (Non-Blocking for ICD Bridge Proof)

- **`ggml_vk_flash_attn` bug on PowerVR (`freesilicon/mesa#532`):** Flash Attention ON produces token-0 degeneration on FreePVR `079c657e` and `SIGABRT` on Stock ImgTec `26.1@6967606`. Investigate `GGML_VK_DISABLE_F16` / FP32 KV / newer `freesilicon/mesa` checkpoint (`>079c657e`) for full `32/32` parity.
- **SDK adapter probe:** `FreeSchedRuntimeAdapter.open()` (`libfreesched.so`) returned `fs_status=-13` (`FS_ERR_NO_BACKEND`) on Pixel 11 Pro XL (separate from the `ggml-vulkan` / `libfreesched_vk_bridge.so` path).
- **Artifact size:** `workbench-app-release.apk` is ~274 MB because `keepDebugSymbols += "**/*.so"` retains `.debug_*` in `libggml-vulkan.so` (~185 MB) and `libllama.so` (~56 MB); stripping debug sections reduces runtime libs to ~15 MB.
- **CPU variants:** Phase 1 pins `GGML_CPU_ARM_ARCH="armv8.6-a+dotprod+fp16+i8mm"`; evaluate `GGML_CPU_ALL_VARIANTS=ON` for `v0.1`.
- **Host `zipalign`:** Add Android `build-tools` to `PATH` when invoking `scripts/verify-android-16k-aar.sh` locally so `zipalign -P 16` runs on every rebuild.
- **Out of scope here:** Full Compose UI (`v0.1` Workbench/Compare/Hardware screens), signed GitHub Release publication, and `FreeTPU SouthBound` (off by default).
