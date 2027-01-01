# FreeSched Android AAR & Workbench — Proof Notes

Copyright 2026 FreeSilicon Contributors. SPDX-License-Identifier: Apache-2.0.

## Multi-Module Layout (`android/` & `android-aar/`)

- `:freesched-sdk` — zero-UI versioned AAR (`org.freesilicon.freesched:freesched-sdk:0.1.1`, **879 KB** / `900,239` B stripped), policy/OOM guard, 5-model static `ReferenceModelManifest` (`Qwen3-4B-Instruct-2507 Q4_K_M` default, `Liquid AI LFM3-1.7B Q4_K_M`, `IBM Granite 4.2 3B Q4_K_M`, `IBM Granite 4.2 8B Q4_K_M`, `PocketCoder-13B-A3B v5.3`), `freesched.bench.v1` schema serializer/redactor/validator, and JNI adapter (`libfreesched.so`, exporting the frozen 6-symbol `fs_priv_sme2_*_v1` ABI with `#89` zero-bloat 4-K `USDOT`/`SDOT` layouts + static `M=1` dispatch and `#86` `HWCAP2_SME_F16F32` bit-27 detection).
- `:freepvr-icd` — optional pinned `freesilicon/mesa` Android ICD module (`freepvr-android-c06aa88b`, `libvulkan_powervr_mesa.so`, **9.2 MB** / `9,663,525` B stripped AAR, raw SHA-256 `dfcc907b13b284f1ad1afb627185ba0958a67128a1b12d1caa36e5baad65bab3` verified at stage time).
- `:runtime-llamacpp` — pinned `llama.cpp` (`7c3a2127f64eb579177cd73ac1a3d83f01a1d545`) with `GGML_CPU_ALL_VARIANTS=ON` (7 ARM64 ISA variants), carrying all 3 runtime patches (`0001-vk-imagination-fa-coopmat1-sgs64.patch` for Imagination `FA_COOPMAT1 sgs64`, `0002-cpu-freesched-sme2-extra-buft.patch` registering zero-split `CPU_FREESCHED_SME2` at index 0 ahead of `CPU_REPACK` with load-time packing + 1T F16-FMOPA prefill + multi-thread `USDOT`/`SDOT` decode + immutable-mmap-gated `MADV_DONTNEED` eviction, and `0003-cpu-persistent-default-threadpool.patch` maintaining a persistent per-context CPU threadpool across turns), linked strictly to `libfreesched_vk_bridge.so` (zero `DT_NEEDED` on `libvulkan.so`, **22 MB** / `23,503,832` B stripped AAR).
- `:workbench-app` — `FreeSched Workbench` (`v0.1.1`, `versionCode=3`, **50 MB** / `52,308,408` B stripped release APK, `extractNativeLibs=false`), 3-screen Tactile Precision Jetpack Compose UI (`Workbench`, `Compare`, `Hardware`, `600.dp` compact sheet vs 65/35 foldable split rail, Two-Tier Hardware HUD) using isolated restartable worker processes (`:worker_cpu`, `:worker_freepvr`, `:worker_stock`) bound with `BIND_IMPORTANT` via AIDL.
- `:sample-consumer` — external-consumer sample (`versionCode=2`) built strictly against `org.freesilicon.freesched:freesched-sdk:0.1.1` from the local Maven bundle.
- `android-aar` — standalone Prefab AAR (`freesched-android-release.aar`, **2.4 MB** / `2,500,577` B) exposing `prefab/modules/freesched/libs/android.arm64-v8a/libfreesched.a` (`8,790,262` B) and public C11 headers.

## Host-Verified Checks (`v0.1.1` Release)

| Check | Command | Result |
|---|---|---|
| Release packaging & ABI audit | `./scripts/package-android-release.sh` | PASS (`freesched-workbench-v0.1.1-arm64-v8a.apk` `52,308,408` B, `freesched-sdk-0.1.1.aar` `900,239` B, `freesched-runtime-llamacpp-0.1.1.aar` `23,503,832` B, `freesched-freepvr-icd-0.1.1.aar` `9,663,525` B; all 17 `.so` `PT_LOAD 0x4000`, `zipalign -P 16` OK, 0 direct `libvulkan.so` `DT_NEEDED`, all 6 `fs_priv_sme2_*_v1` symbols exported, `CPU_FREESCHED_SME2` linked + `0003` persistent threadpool guard PASS in `libggml-cpu-android_armv9.2_2.so`, FreePVR `c06aa88b` unstripped + stripped SHA-256 verified, `SHA256SUMS.txt` + `release-manifest.json` staged in gitignored `runs/release-v0.1.1/`) |
| ARM64 SME2 disassembly audit | `python3 scripts/audit_arm64_sme2.py <unstripped libfreesched.so> --strict --require-decode-kernels --max-decode-spills 0` | PASS (`passed=true`, `strict_passed=true`, `46` symbols, `0` violations; decode kernels `gemv_q4k_panel_usdot`, `gemv_q40_panel_usdot`, `gemv_q6k_panel_sdot` all `0` spills and `0` `vzip`; `libggml-cpu-android_armv9.2_2.so` `1,180 sdot` / `434 smmla`, `armv8.6_1` `1,003 sdot` / `260 smmla`) |
| Prefab AAR build | `FREESCHED_VERSION=0.1.1 gradle -p android-aar assembleRelease --no-daemon` | PASS (`freesched-android-release.aar` `2,500,577` B, contains `libfreesched.a` `8,790,262` B) |
| Host C11/C++17 & ASan/UBSan suites | `make verify` & `make sanitize` | PASS |
| CMake + Ninja + CTest | `cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DFS_GOV_EXPERIMENTAL=OFF && cmake --build build-cmake -j && FREESCHED_MOCK=1 ctest --test-dir build-cmake --output-on-failure` | PASS |
| TLA+ / `everystate` conformance | `./scripts/verify-tla.sh --conform` | PASS (`everystate 0.4.14`, 7/7 suite checks + 2 positive traces + 3 negative controls) |
| Async-ring source audit | `./scripts/audit-no-async-ring.sh` | PASS, 0 forbidden references |
| Clean-room audit | `./scripts/clean-room-audit.sh` | PASS, 0 errors |
| Android playbook smoke | `./scripts/verify-android-playbook-smoke.sh` | PASS |
| Python schema & `fs_cycle` tests | `python3 -m unittest tests/test_freesched_bench_schema.py tests/test_fs_cycle.py -v` | PASS |
| JVM unit tests (`:freesched-sdk`) | `gradle -p android :freesched-sdk:testDebugUnitTest --no-daemon` | PASS (`9/9`: `BenchReceiptV1Test` 4/4, `SchedulingPolicyTest` 5/5) |
| Tactile Precision UI audit | `verify_app_design.py --design android/workbench-app/DESIGN.md --compose-dir android/workbench-app/src/main/java` | PASS (`ok: true`, `0` errors, `0` Compose warnings) |
| External consumer build | `:sample-consumer:assembleDebug` vs `freesched-sdk:0.1.1` Maven bundle | PASS |

## `v0.1.1` Cooled Matched ABBA Benchmarks (`#89` + `#90`, Pixel 11 Pro XL, Tensor G6)

Executed **unrooted** over USB-tethered ADB (`uid=2000`, `SELinux Enforcing`, `sched_pixel`, `energy_verified=false`) against `llama.cpp` (`7c3a2127`) comparing `#90` (`b`: `#89` 4-K USDOT/SDOT + `#90` persistent default threadpool + tuned decode dispatch), `#89` (`a89`: zero-bloat 4-K USDOT/SDOT without `#90`), and Stock `llama.cpp` (`r`: `CPU_REPACK` NEON):

### 10-Turn Multi-Turn `Qwen3-4B-Instruct-2507 Q4_K_M` (`mt10`, 8/8 clean slots each, bit-exact `88843167...`)

| Metric (Median) | Stock (`r`) | `#89` (`a89`) | `v0.1.1` (`#90`, `b`) | Delta vs Stock | Delta vs `#89` |
|---|---|---|---|---|---|
| Decode throughput (`tok/s`) | `2.005` | `2.029` | **`11.257`** (`b_vs_r`) / **`9.792`** (`b_vs_a89`) | **`+461.4%` (`5.61x`)** | **`+382.7%` (`4.83x`)** |
| Total wall time (`ms`) | `175,242` (`175.2s`) | `172,916` (`172.9s`) | **`41,407`** (`41.4s`) / **`46,189`** (`46.2s`) | **`-76.4%`** | **`-73.3%`** |
| Inter-token latency p50 (`ms`) | `319.7` | `328.5` | **`88.0`** / **`90.1`** | **`-72.5%`** | **`-72.6%`** |
| Inter-token latency p95 (`ms`) | `770.7` | `2,801.4` | **`99.2`** / **`100.6`** | **`-87.1%`** | **`-96.4%`** |
| Follow-up multi-turn TTFT p50 (`ms`) | `1,517.9` | `1,189.2` | **`1,069.3`** / **`1,074.8`** | **`-29.6%`** | **`-9.6%`** |
| Follow-up multi-turn TTFT p95 (`ms`) | `2,001.6` | `3,218.4` | **`1,314.5`** / **`1,334.0`** | **`-34.3%`** | **`-58.6%`** |
| Peak `VmHWM` (`MiB`) | `5,119.5` | `3,093.8` | **`3,093.8`** / **`3,093.6`** | **`-39.6%`** | `-0.01%` |

### 5-Model Single-Turn Cooled ABBA Matrix (`v0.1.1` `#90` vs Stock `r`, 44/44 clean slots, `0` faults)

| Model | `pp256` (`tok/s` Stock -> `#90`) | `pp512` (`tok/s` Stock -> `#90`) | Decode (`tok/s` Stock -> `#90`) | Peak `VmHWM` (`MiB` Stock -> `#90`) | Parity vs Stock (`#90` vs `#89`) |
|---|---|---|---|---|---|
| `Qwen3-4B-Instruct-2507 Q4_K_M` (`tg64`) | `62.5 -> 103.8` (`+66.2%`) | `55.7 -> 93.7` (`+68.0%`) | `13.8 -> 13.9` (`+0.8%`) | `4,930.8 -> 2,905.0` (`-41.1%`) | Exact (`exact`) |
| `IBM Granite 4.2 3B Q4_K_M` (`tg64`) | `72.7 -> 110.6` (`+52.3%`) | `63.1 -> 103.5` (`+64.1%`) | `16.8 -> 16.7` (`-0.85%`) | `4,182.9 -> 2,420.8` (`-42.1%`) | `div@127` (`exact` vs `#89`) |
| `IBM Granite 4.2 8B Q4_K_M` (`tg32`) | `27.0 -> 45.9` (`+70.2%`) | `21.2 -> 45.2` (`+113.3%`) | `3.59 -> 6.83` (`+90.3%`) | `10,021.5 -> 5,503.2` (`-45.1%`) | Exact (`exact`) |
| `Liquid AI LFM3-1.7B Q4_K_M` (`tg64`) | `161.9 -> 243.3` (`+50.2%`) | `142.2 -> 243.4` (`+71.1%`) | `31.6 -> 32.2` (`+1.8%`) | `2,208.5 -> 1,417.6` (`-35.8%`) | `div@91` (`exact` vs `#89`) |
| `PocketCoder-13B-A3B v5.3` (`tg32`) | `21.6 -> 36.8` (`+70.6%`) | `12.1 -> 36.2` (`+198.6%`) | `0.43 -> 10.23` (`23.7x`, `+2,270%`) | `12,369.3 -> 7,947.3` (`-35.8%`) | Exact (`exact`) |

- **Model-by-model parity & baseline-bottleneck disclosure:**
  - **Exact greedy stock parity (bit-identical):** `Qwen3-4B` (single-turn `4883203c` + 10-turn `88843167`), `PocketCoder-13B-A3B` (`138263aa`), and `Granite-4.2-8B` (`f8836a5f`).
  - **Normal FP16 accumulation drift matching `v0.1.0`:** `Granite-4.2-3B` diverges at char 127 vs stock (single-turn decode `-0.85%` vs stock; bit-exact vs `#89`, `d60f8f35`) and `LFM3-1.7B` diverges at char 91 vs stock (bit-exact vs `#89`, `249ba93f`).
  - **Stock baseline bottlenecks behind headline speedups:** `PocketCoder-13B-A3B` (`23.7x` decode, `0.43 -> 10.23 tok/s`) reflects stock `llama.cpp` memory thrashing (`12,369 MiB` / `12.37 GB` vs our `7,947 MiB` / `7.95 GB`; 1 of 4 `#90` slots also showed OS page-in variance at `0.12 tok/s`). The 10-turn `Qwen3-4B` chat speedup (`5.61x` decode, `-87.1%` p95 ITL vs stock / `-96.4%` vs `#89`) reflects stock `llama.cpp` tearing down and rebuilding its CPU threadpool per turn.

- **Non-`mmap` & Kernel Safety:** `safety_non_mmap_qwen3_4b` (`packed_tensors=252`, `packed_mb=2070.89`, `madvise_mb=0.00`, `direct_fallbacks=0`, `0` new faults) and `test_backend_sme2` (`20,806` checks PASS, `512-bit` SVL).

## Unprivileged App Sandbox Device Proof (`v0.1.1`: Pixel 11 Pro XL, Tensor G6 + FreePVR `c06aa88b`)

Executed inside the normally installed stripped `52,308,408` B release APK (`sha256: 3a8c303e9f58cf3bac0ee9c36aad7f860d0687fa0a8b20e37c9e6c09b04a49a1`, `extractNativeLibs=false`) running in an **unprivileged Android app sandbox** (`no root / no su`, normal app UID, `SELinux Enforcing`, `energy_verified=false`) with `Qwen3-4B-Instruct-2507 Q4_K_M` (`2,497,281,120` bytes, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`):

### Automated 4-Leg + Fail-Closed Gate (`Phase1GateRunner` — 13/13 Assertions PASS)

| Leg | Process | FA | Mode | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak `VmHWM` (MiB) | Dispatches / Submits | Parity vs CPU | Output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `FreeSched CPU_SME2` | `:worker_cpu` | ON | `#89` 4-K USDOT/SDOT + `#90` persistent threadpool (`libggml-cpu-android_armv9.2_2.so`, `splits=1`) | 1,436.7 | 463.8 | 36.72 | **15.23** *(vs `v0.1.0` 7.24)* | **2,880.5** *(vs `v0.1.0` 3,213.5; `2,070 MiB` packed, `2,069 MiB` evicted)* | 249 prefill / 7,815 decode (`0` fallbacks) | `reference` (32/32) | Coherent (`" A prime number is a natural number..."`, `a787de0ab148...`) |
| FreePVR (`c06aa88b`) | `:worker_freepvr` | ON (`sgs64`) | FP16 | 711.8 | 4,272.1 | **9.27** *(2.20x Stock)* | **3.510** *(3.97x Stock)* | 2,528.9 | 1988 / 326 (`mock=0`) | **`char_exact` (32/32)** | Bit-identical (`a787de0ab148...`) |
| FreePVR (`c06aa88b`) | `:worker_freepvr` | ON (`sgs64`) | FP32 (`DISABLE_F16`) | 678.3 | 4,248.7 | 9.26 | 3.508 | 2,528.3 | 1988 / 326 (`mock=0`) | **`char_exact` 32/32 vs CPU & FP16** | Bit-identical (`a787de0ab148...`) |
| Stock ImgTec (`26.1@6967606`) | `:worker_stock` | OFF (ON `SIGABRT`s) | FP16 | 853.7 | 4,032.0 | 4.22 | 0.885 | 2,823.6 | 2345 / 361 (`mock=0`) | `mismatch` (0/32) | Corrupt multilingual gibberish (`a88fa7e0...`) |

- **Process isolation & negative tests:** `unique_pids=4` (`main`, `:worker_cpu`, `:worker_freepvr`, `:worker_stock`); `missing_driver` (`loaded=false`, `error_code=missing_driver`) and `wrong_driver` (`loaded=true`, `identity_mismatch=true`, `error_code=driver_identity_mismatch`, `vk_gpu_dispatches=0`) both PASS.
- **Receipt, `/proc/<pid>/maps`, and fault checks:** `freesched.bench.v1` validated with `0` schema errors (`validity.status="valid"`, `energy_j_per_tok=null`, `energy_measurement_source="unvalidated_battery_manager_only"`, `privilege_state="unrooted_app"`, `tpu.direct_transport_status="eacces_unrooted"`). Non-root `check-maps` on `:worker_cpu` returned `verdict="unavailable"`, `evidence_tier="none"` (`/proc/<pid>/maps` denied in unprivileged sandbox). Fault diff reported `total_new_faults=0` and `dropbox: clean` (`anr/native_crash/tombstone/crash_delta=0`; `logcat` ring rollover reported `GAP_DETECTED`).
- **Interactive UI Proof (Dark & Light Themes):** SAF import (`sha256:3605803b · verified`), 5-model catalog (`Qwen3-4B`, `LFM3-1.7B`, `Granite 4.2 3B`, `Granite 4.2 8B`, `PocketCoder-13B-A3B`), multi-turn coding chat (`FreeSched CPU_SME2`: Turn 1 `13.64 t/s · 305 ms TTFT`, Turn 2 `12.42 t/s · 3,442 ms TTFT`), Quick 3-way Compare (`CPU 15.07 t/s · 471 ms`, `FreePVR c06aa88b 3.51 t/s · 4,336 ms`, `Stock Vulkan 1.86 t/s · 3,987 ms`, receipt `valid`, `0 leaks`), and Hardware Inspector (`FreePVR c06aa88b`, `EdgeTPU path EACCES`, `Thermal headroom 0.47 NONE`, `Artifact align 16 KiB OK / Device 4 KiB`, `cpu_sme2: active (512-bit)`).

## Prior `v0.1.0` Baseline: Pixel 10 Pro Fold (Tensor G5, Non-SME2 NEON Fallback)

Preserved from the `v0.1.0` release verification (`FreePVR fd3e5be7`, `2076×2152` unfolded `>= 600.dp` 65/35 split rail, `libggml-cpu-android_armv9.0_1.so` `CPU_REPACK` NEON fallback, `sme2=false`, `13/13` assertions PASS):

| Leg | Process | FA | Mode | Load (ms) | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak `VmHWM` (MiB) | Dispatches / Submits | Parity vs CPU | Output |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPU (`armv9.0_1`) | `:worker_cpu` | ON | `CPU_REPACK` NEON fallback (`sme2=false`) | 1,811 | 386.9 | 44.02 | 9.00 | 4,973.6 | 0 / 0 | `reference` (32/32) | Coherent (`" A prime number is a natural number..."`, `a787de0ab148...`) |
| FreePVR (`fd3e5be7`) | `:worker_freepvr` | ON (`sgs64`) | FP16 | 647 | 6,016.9 | **6.95** *(2.77x Stock)* | 2.50 | 2,563.1 | 1988 / 326 (`mock=0`) | **`char_exact` (32/32)** | Bit-identical to CPU & Tensor G6 (`a787de0ab148...`) |
| FreePVR (`fd3e5be7`) | `:worker_freepvr` | ON (`sgs64`) | FP32 (`DISABLE_F16`) | 633 | 5,980.7 | 7.15 | 2.49 | 2,563.0 | 1988 / 326 (`mock=0`) | **`char_exact` 32/32 vs CPU & FP16** | Bit-identical (`a787de0ab148...`) |
| Stock ImgTec (`26.1@6967606`) | `:worker_stock` | OFF (ON `SIGABRT`s) | FP16 | 802 | 6,769.4 | 2.51 | 3.43 | 2,858.2 | 2345 / 361 (`mock=0`) | `mismatch` (0/32) | Corrupt gibberish |

## Known Follow-Ups (Post-`v0.1.1`)

- **D12 energy instrumentation:** `energy_j_per_tok` remains `null` (`unvalidated_battery_manager_only`, `energy_verified=false`) until validated ODPM/power-rail instrumentation is qualified.
- **PocketCoder-13B-A3B v5.3 pin:** manifest entry stays `Release pin pending · 16 GB+ RAM` until final release artifact SHA-256 is frozen.
- **Signed GitHub Release & release keystore:** GitHub Release publication and public tagging remain owner-gated (`WAITING_FOR_HUMAN`).
