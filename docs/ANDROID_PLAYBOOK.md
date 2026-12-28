# Stock Android Playbook

60-second setup and operations for `freesilicon/freesched` on stock Android: **Tier 1** unrooted (locked bootloader) 16 KiB `arm64-v8a` Android AAR/SDK, `.fspack` flash-streamed MoE, public thermal pacing, and finite-dispatch Vulkan (plus unprivileged Android 16 `SM8850` proof), and **Tier 2** rooted direct EdgeTPU + zero-copy DMA-BUF. No Linux dual-boot in either tier.

Every command, flag, and target below matches this repo today: [Makefile](../Makefile), [android/build.gradle.kts](../android/build.gradle.kts), [android/PROOF.md](../android/PROOF.md), [include/fs_android_sdk.h](../include/fs_android_sdk.h), [include/fs_android_ahb_nnapi.h](../include/fs_android_ahb_nnapi.h), [include/fs_thermal_calendar.h](../include/fs_thermal_calendar.h), [docs/THERMAL_DISPATCH_CALENDAR.md](THERMAL_DISPATCH_CALENDAR.md), [tools/fsbench.cpp](../tools/fsbench.cpp), [tools/fs_route_replay.cpp](../tools/fs_route_replay.cpp), [tools/freesched_moe_bench.cpp](../tools/freesched_moe_bench.cpp), [scripts/fsbench-android.sh](../scripts/fsbench-android.sh), [scripts/verify-android-16k-aar.sh](../scripts/verify-android-16k-aar.sh), [scripts/audit-no-async-ring.sh](../scripts/audit-no-async-ring.sh), [include/fs_moe_stream.h](../include/fs_moe_stream.h), and [include/fs_route_replay.h](../include/fs_route_replay.h). Host-check the whole playbook anytime with [scripts/verify-android-playbook-smoke.sh](../scripts/verify-android-playbook-smoke.sh). See [README.md](../README.md) and [CONTRIBUTING.md](../CONTRIBUTING.md) for layering and clean-room rules.

**Honesty labels.** `host-mock` = runs on a macOS/Linux laptop with `FREESCHED_MOCK=1`, no phone. `on-device` = measured on real hardware with its lane and cache-state/SELinux provenance attached. Committed released-chip hardware measurements live under [`proof/`](../proof/); CLI smoke runs below are `host-mock` until you execute them on your own device.

## 0. Host first (60 seconds, host-mock)

```bash
make verify
./build/freesched_dmabuf_smoke --profile laguna --json
./build/freesched_dmabuf_smoke --profile malibu --mock --json
./build/freesched_moe_bench --experts 80 --expert-kib 256 --steps 120
./build/fsbench --synthetic --experts 32 --expert-kib 16 --top-k 4 --slots 12 \
  --io-threads 4 --io-op pread --tokens 24 --verify-restart \
  --out-json /tmp/fsbench.json --out-md /tmp/fsbench.md
./scripts/verify-android-playbook-smoke.sh
```

`make verify` = strict C11/C++17 header checks + `./scripts/audit-no-async-ring.sh` + full test suite (including `test_android_sdk`, `test_adversarial`, `test_thermal_calendar`, `fuzz_thermal_calendar`, and `test_slot_retirement`) + `bench_heterogeneous` + twin suite + [scripts/clean-room-audit.sh](../scripts/clean-room-audit.sh). Profiles: `laguna` = `FS_PROFILE_PIXEL10_LAGUNA` (Pixel 10), `malibu` = `FS_PROFILE_PIXEL11_MALIBU` (Pixel 11), `iq9075` = `FS_PROFILE_QCOM_IQ9075`, `host_mock` = `FS_PROFILE_HOST_MOCK`.

## 1. Build the ARM64 Android binaries & 16 KiB AAR

Requires an Android NDK (API 29+; override with `ANDROID_API=<level>`):

```bash
# CLI benchmark & replay binaries (Bionic dynamic PIE, 16 KiB ELF alignment)
NDK=<path-to-ndk> make android-arm64
# or: ANDROID_NDK_HOME=<path-to-ndk> make android-arm64
ls build/android-arm64/   # fsbench  fs_route_replay  libfreesched_wedge.a

# 16 KiB-aligned arm64-v8a Android AAR native library (CI-verified in android-16k-aar)
cmake -S android/freesched-sdk/src/main/cpp -B build-android-aar \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release
cmake --build build-android-aar -j
./scripts/verify-android-16k-aar.sh build-android-aar/libfreesched.so

# Or build the standalone SDK AAR via Gradle (multi-module root under android/)
gradle -p android :freesched-sdk:testDebugUnitTest :freesched-sdk:assembleRelease --no-daemon
./scripts/verify-android-16k-aar.sh android/freesched-sdk/build/outputs/aar/freesched-sdk-release.aar
```

Facts from the shipped build targets:

- **`android/freesched-sdk/` AAR & Kotlin/JNI SDK (`#19` / `#26`)**: [android/build.gradle.kts](../android/build.gradle.kts), [android/freesched-sdk/build.gradle.kts](../android/freesched-sdk/build.gradle.kts), and [android/freesched-sdk/src/main/cpp/CMakeLists.txt](../android/freesched-sdk/src/main/cpp/CMakeLists.txt) build `arm64-v8a` `libfreesched.so` with `-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384`, `ANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON`, and uncompressed `.so` packaging (`useLegacyPackaging = false`). Verified in GitHub Actions (`android-16k-aar`) with [scripts/verify-android-16k-aar.sh](../scripts/verify-android-16k-aar.sh) and [scripts/audit-no-async-ring.sh](../scripts/audit-no-async-ring.sh). No custom Ed25519 or OTA profile loader is bundled.
- **`make android-arm64` CLI wedge**: compiles `fs_topology`, `fs_fspack`, `fs_moe_stream`, `fs_route_replay`, `fs_android_sdk`, and `fs_thermal_calendar` as `aarch64-linux-android<API>-clang++ -fPIE`, links `-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384 -pie -static-libstdc++`, and emits `fsbench` and `fs_route_replay`. There is no static-musl target; the shipped CLI artifact is a Bionic dynamic PIE (see release checklist in section 5).

## 2. Tier 1 — Unrooted, locked stock Android (zero root, zero unlock)

**Target:** retail Pixel 10 / 10 Pro / 10 Pro Fold / Pixel 11, Snapdragon 8 Elite Gen 5 (`SM8850`), or any generic ARM64 Android phone, via an unrooted Android app (AAR/JNI) or Termux. No root, no bootloader unlock.

### 2.1 `.fspack` flash-streamed MoE & Android AAR SDK (fd-native, bounded `pread`/`preadv`)

- **Format & slot retirement (`#18`)**: per-layer fixed-stride `.fspack` (`fs_fspack_pack_layer`, 16-byte sub-tensor alignment, 4 KiB page stride) with a generation-safe exclusive-lease LFU slot cache (16/24/32 slots, default 24). Raw quantized bytes are preserved; nothing is requantized.
- **I/O**: both the route-replay wedge (`fs_route_replay`) and the Android SDK (`include/fs_android_sdk.h`, `src/fs_android_sdk.cpp`) use a bounded 64-bit `pread`/`preadv` pthread pool (1..16 threads, default 4) with configurable byte budget and optional `POSIX_FADV_DONTNEED` advisory eviction, and **never probe `io_uring`** — enforced statically by [scripts/audit-no-async-ring.sh](../scripts/audit-no-async-ring.sh) and dynamically via `io_uring_probed: false` and `drain_violations: 0` in every result card. For the lower-level streamer API (`fs_moe_stream_config_t`), select `FS_IO_PREAD_BUFFERED` on Android; the `FS_IO_URING_*` modes are Linux-host modes that fall back to `pread`.
- **Storage**: **zero shared-storage path assumptions.** Keep packs in app-private storage (`getNoBackupFilesDir()` or `getFilesDir()`), or open a user-picked document through `ContentResolver` / Storage Access Framework and pass the seekable `(fd, offset, length)` slice to `fs_android_session_open()` / `fs_fspack_open_fd(fd, base_offset, byte_length, take_ownership)`. On failure the caller keeps the fd; with `take_ownership != 0`, closing the session closes the fd. Tag runs honestly: `--storage-class app_private|saf_fd|host_path`.
- **Kotlin/JNI facade (`#26`)**: Android apps can depend directly on the `:freesched-sdk` Gradle library ([FreeSchedSession.kt](../android/freesched-sdk/src/main/java/com/freesilicon/freesched/FreeSchedSession.kt) over [fs_jni.cpp](../android/freesched-sdk/src/main/cpp/fs_jni.cpp)), using `FreeSchedSession.openPrivateFile(...)`, `FreeSchedSession.openContentUri(...)`, explicit `close()`, `cancel()`, and `checkpoint()` / `resume()` — no filesystem pathname is ever opened natively.

Run the CLI benchmark (Termux lane shown; same binary, same flags):

```bash
# Host: stage + print exact Termux instructions (never mixes lanes)
./scripts/fsbench-android.sh --lane termux_app --duration-sec 60

# Inside Termux, with fsbench copied into app-private storage:
./fsbench --synthetic --experts 128 --expert-kib 256 --top-k 8 --slots 24 \
  --io-threads 4 --io-op pread --lane termux_app --storage-class app_private \
  --cache-state first_pass_unknown_residency --duration-sec 60 \
  --out-json "$PREFIX/tmp/fsbench.json" --out-md "$PREFIX/tmp/fsbench.md"

# Real pack + trace, path form or fd form (SAF / embedded offset):
./build/fs_route_replay --generate-fixture /tmp/fx --experts 64 --expert-kib 64 --tokens 64 --top-k 8 --slots 24
./build/fs_route_replay --fspack /tmp/fx/layer0.fspack --trace /tmp/fx/route_trace.txt \
  --slots 24 --io-threads 4 --io-op preadv --lane host_cli --storage-class host_path --out-json /tmp/replay.json
./build/fsbench --fd <num> --offset <u64> --length <u64> --trace <path> --storage-class saf_fd --json
```

Lanes are never mixed: `adb_shell` is the UID 2000 control lane (`/data/local/tmp/freesched-proof`), `termux_app` is the Zygote app-seccomp lane, `host_cli` is your laptop. `--cache-state` is `first_pass_unknown_residency|warm_repeat|fadvise_dontneed`. `--verify-restart` proves controlled SIGKILL checkpoint/resume parity only — cards tag `controlled_restart_not_lmkd: true` and `termux_not_embedding_apk_proof: true`; no kill immunity is claimed. Survival tooling that does ship: `--checkpoint <path> --checkpoint-every <N> --resume` (temp file + fsync + atomic rename + directory fsync).

### 2.2 Vulkan compute (finite dispatch only) & unprivileged Android 16 `SM8850` proof

`freesched` carries the scheduler seam, clean-room SPIR-V compute shaders, and `dlopen(libvulkan)` integration (`src/fs_backend_vulkan_dmabuf.cpp`) with zero SDK or vendor build dependencies: it checks `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`, and `VK_KHR_external_semaphore_fd`, enforces `fs_dmabuf_reconcile()` before allocation, fails closed on tiled buffers when linear sharing is required, and falls back to exact host reference execution with `allow_mock_fallback == 1`. Clean-room finite-dispatch compute kernels for PowerVR Volcanic live in `freesilicon/freepvr` and bind through the `fs_backend_ops_t` vtable. **Hard rule: finite dispatches only — no persistent kernels, no cross-workgroup spinlocks** (they can hang a stock GPU watchdog). On a locked phone the Vulkan loader and driver are the stock system ones; there is nothing to install and no GPU device node to open. Routing default: prefill/vision (`M >= 32`) to `FS_DEV_GPU_VK`, attention/RoPE/RMSNorm to CPU NEON/SME2.

**Verified unprivileged Android 16 `SM8850` proof (strict `uid=2000`, `SELinux Enforcing=1`, zero root):**

- **Hexagon `v81` FP16 HMX (`23.19 TFLOPS`)**: freestanding upstream-LLVM DSP skeleton (`nmse=0`, `0` mismatches, zero QNN/QAIRT) — see [`proof/sm8850-v81-hmx/PROOF.md`](../proof/sm8850-v81-hmx/PROOF.md).
- **Adreno 840 Vulkan 1.2 -> Hexagon `v81` HMX `AHardwareBuffer` zero-copy VLA (`1,170 FPS` at `M=256` / `625 FPS` at `M=1024`)**: coalesced shader-direct `32x32` `F16Crouton_TCM` tiles over `AHardwareBuffer` + 128B HVX `vmem`/`l2fetch` + persistent `MAP_ARENA` (`3.88x` vs Adreno 840 GPU-only, `112x` DSP data-movement reduction, `0 B` host copy, `0` mismatches) — see [`proof/sm8850-v81-tiled-vla/PROOF.md`](../proof/sm8850-v81-tiled-vla/PROOF.md).

### 2.3 Multi-Vendor Stock-Android GPU <-> NPU Async Pipeline (`AHardwareBuffer` + `1x1 CONV_2D` / `FULLY_CONNECTED` NNAPI + `sync_file`)

For zero-permission `untrusted_app` stock unrooted Android workloads that combine Vulkan GPU compute with a stock NNAPI accelerator without opening device nodes, use [include/fs_android_ahb_nnapi.h](../include/fs_android_ahb_nnapi.h) and its Kotlin AAR facade ([FreeSchedAhbNnapiPipeline.kt](../android/freesched-sdk/src/main/java/com/freesilicon/freesched/FreeSchedAhbNnapiPipeline.kt)):

- **Vendor-agnostic NPU discovery & multi-vendor selection**: `fs_ahb_nnapi_discover_devices()` and `FreeSchedAhbNnapiPipeline.discoverDevices()` enumerate stock NNAPI devices at runtime and rank accelerators across all three major mobile NPU families, degrading cleanly to `SERIAL_FALLBACK` when no NPU accelerator is present:
  - **Google Tensor EdgeTPU (`google-edgetpu`)**: pre-pinned `AHardwareBuffer (0x1000000)` + `1x1 CONV_2D` + `startComputeWithDependencies` `sync_file`.
  - **Qualcomm Snapdragon Hexagon (`SM8850` / `qti-htp`, `qti-dsp`, `qti-default`, plus an optional caller-supplied public QNN HTP runtime `dlopen` hook — zero vendor libraries bundled)**: same pre-pinned `AHardwareBuffer (0x1000000)` + Adreno Vulkan `SYNC_FD` `VkSemaphore` <-> NNAPI/HTP async handover and `1x1 CONV_2D` vs `FULLY_CONNECTED` op-lowering selector.
  - **MediaTek APU (`mtk-neuron`, `mtk-mdla`)**: same public-NDK `AHardwareBuffer (0x1000000)` + `1x1 CONV_2D` + `startComputeWithDependencies` `sync_file` discovery, op-lowering, and graceful fallback (**host/CI-verified, pending live MediaTek hardware proof**).
- **Pre-pinned `DEVICE_ONLY` `AHardwareBuffer` 2-slot ring (`0x1000000`)**: allocates every ring slot upfront with `AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER` (`0x1000000`) before hot-loop entry, rejecting CPU-accessible usage flags, hot-loop allocations, hot-loop `AHardwareBuffer_lock` calls, and hot-loop `DMA_BUF_IOCTL_SYNC` ioctls (`hot_loop_ahb_allocs == 0`, `hot_loop_ahb_locks == 0`, `hot_loop_dmabuf_sync_ioctls == 0`).
- **Bit-identical `1x1 CONV_2D` vs `FULLY_CONNECTED` NNAPI lowering**: `fs_nnapi_ffn_plan_conv1x1()` + `fs_nnapi_ffn_pack_conv1x1_weights()` lower 2-op FFN/linear blocks (`[S, D_in] -> [S, D_mid] (ReLU) -> [S, D_out]`) into NHWC `[1, H, W, C]` activations and 16-byte-aligned OHWI weights backed by `memfd_create` + `ANeuralNetworksModel_setOperandValueFromMemory` (auto-falling back from `FULLY_CONNECTED` to `1x1 CONV_2D` if a vendor compiler rejects FC).
- **Double-buffered async `sync_file` handover & fence-drain safety**: wraps `ANeuralNetworksExecution_startComputeWithDependencies` and external `SYNC_FD` `VkSemaphore` handoffs (`g2n` and `n2g` unsignaled handover telemetry), loads `libandroid.so` and `libneuralnetworks.so` via `dlopen` (zero extra `DT_NEEDED` entries, zero extra manifest permissions), and quarantines canceled slots in `CANCELED_DRAINING` until late hardware fences signal (`Pinning != Synchronization`).

### 2.4 Thermal-aware pacing (`AThermal_getThermalHeadroom()` dispatch calendar)

Use the shipped **Public Android Thermal Dispatch Calendar** (`#22` / `#29`, [include/fs_thermal_calendar.h](../include/fs_thermal_calendar.h), [docs/THERMAL_DISPATCH_CALENDAR.md](THERMAL_DISPATCH_CALENDAR.md)) directly in NDK/JNI apps:

- **Public signals only (zero root, zero sysfs thermal zones, zero kernel clock writes)**: rate-limited polling via Android NDK `AThermal_getThermalHeadroom()` / Java `PowerManager.getThermalHeadroom()` with automatic `getThermalStatus()` fallback when headroom returns `NaN`/invalid.
- **Anti-flapping hysteresis & bounded queue depth**: enter/exit thresholds, dwell-time gates, safe backoff at `headroom >= 1.0f`, bounded uncommitted GPU/I/O submission depth, and phase-aware CPU thread budgets (`PREFILL`, `DECODE_COMPUTE_BOUND`, `DECODE_BANDWIDTH_BOUND`).
- **Termux CLI note**: `fsbench` / `fs_route_replay` CLIs have no framework thermal API in Termux, so prefer short `--duration-sec` runs and watch for throttling as rising `token_stall` p95/p99 in the JSON card. Never compare a cool first run against a throttled repeat without the cache-state and lane tags.

## 3. Tier 2 — Rooted / unlocked stock Android (Magisk / KernelSU, no dual-boot)

Still stock Android userspace (Termux/root shell) — root only opens the two device nodes Tier 1 cannot touch. Hardware binding stays one-way through `fs_backend_ops_t`; `freesched` itself ships zero vendor libraries and zero driver binaries.

### 3.1 Direct EdgeTPU (`/dev/edgetpu-soc`)

The clean-room backend is `freesilicon/freetpu` (`libfreetpu` + FreeTile), bound in `src/fs_backend_freetpu.cpp`: it probes `/dev/edgetpu-soc` (default `device_path`), maps DMA-BUFs with `EDGETPU_MAP_DMABUF` (36-bit IOVA), registers immutable weight regions with upfront quantized prepacking (zero runtime repack loop; weight-cache hits/evictions are counted, never silently repacked), enforces `fs_dmabuf_reconcile()` upfront, fails closed on tiled layouts, and falls back to exact host reference with `allow_mock_fallback == 1`. Link it statically on the host build with `FREETPU_ROOT=<path> make verify` (expects `libfreetpu.a` under that tree, defines `FREESCHED_HAVE_LIBFREETPU=1`), or let it resolve dynamically via `dlopen`/`dlsym` (`libfreetpu.so`). DSpark speculative decoding reuses the same cache discipline: `fs_moe_plan_dspark_union` (hit-first exact union, miss tiles of at most 8 experts), then `fs_moe_streamer_begin_speculative` / `commit_speculative` / `rollback_speculative` so rejected drafts never pollute committed LFU counts and accepted tokens reuse prepacked weights with no repack.

### 3.2 Zero-copy EdgeTPU <-> Vulkan hybrid (`/dev/dma_heap/system`)

One 3-engine schedule on unified memory: Vulkan GPU prefill/vision, EdgeTPU token decode, CPU NEON/SME2 attention and glue. Buffers are allocated from `/dev/dma_heap/system` (default `dma_heap_path`), shared with Vulkan via the external-memory-fd extensions above and with the TPU via `EDGETPU_MAP_DMABUF`. `fs_buffer_handoff()` enforces a single owner, bumps `generation` on every transfer (`FS_ERR_OWNERSHIP` on races), issues `DMA_BUF_IOCTL_SYNC` on Linux, and keeps `fallback_copies == 0`. Probe the shape host-side first: `./build/freesched_dmabuf_smoke --profile laguna --json` (add `--heap <path>` to override the heap, `--mock` to force mock). Disabling any engine degrades to the survivors at full numerical parity.

### 3.3 Device-node permissions & SELinux (Tier 1 vs Tier 2)

| Node / surface | Tier 1 (unrooted) | Tier 2 (rooted) |
| --- | --- | --- |
| `/dev/edgetpu-soc` | Not accessible; never opened | Root shell or a root-granted app only |
| `/dev/dma_heap/system` | Not accessible; regular app memory only | Root shell or a root-granted app only |
| Vulkan (`libvulkan`) | Stock loader/driver via normal app APIs | Same; root changes nothing |
| Model storage | App-private dir or SAF/`ContentResolver` fd | Same, plus root-readable paths if you insist |

Rules that save an afternoon:

- `chmod` alone never suffices under enforcing SELinux: the calling domain needs an `allow` rule for the node's type. Ship that policy with your Magisk/KernelSU module (its bundled sepolicy rules), scope it to your own domain/binary, and verify with `ls -lZ` on the node plus `dmesg`/audit denial logs after a failed open. Exact labels are device- and build-specific; read them off your device, do not copy policy from another build.
- Prefer running the Tier 2 binaries from a root shell (Termux under `su`, or `adb root` shells on userdebug builds) over weakening policy for a general app domain. Keep SELinux enforcing; a permissive flip hides the exact denials you need to scope.
- If a node is missing entirely, that SoC/build does not expose it — `freesched` topology probing already treats a missing `/dev/edgetpu-soc` or `/dev/dma_heap/system` as "engine offline" and degrades instead of crashing.

### 3.4 Troubleshooting

- `Permission denied` opening a node: check `id`, `ls -lZ <node>`, then audit denials. Fix the domain policy (3.3); do not world-open the node.
- Suspiciously slow streaming: you are probably reading through scoped-storage FUSE. Move the pack to app-private storage or use the SAF fd form (`--storage-class saf_fd`) and compare `miss_stall` percentiles at the same `--cache-state`.
- Process dies mid-run (`lmkd`): long background work in Termux needs a wakelock or foreground session, and an embedding app needs a foreground service. Checkpoint often (`--checkpoint-every`) and `--resume`; remember controlled-restart parity is not an `lmkd` proof.
- Lane mismatch errors: `fsbench` and `fs_route_replay` refuse to run an `adb_shell` request inside Termux (and vice versa). Re-run in the lane the card should claim; never relabel after the fact.
- `io_uring` unavailable/seccomp kills: expected — the wedge and Android AAR SDK never probe it (`./scripts/audit-no-async-ring.sh`). If your own code links the streamer API, pin `FS_IO_PREAD_BUFFERED` on Android.

## 4. Which tier do I need?

Start at Tier 1: it covers the 16 KiB `arm64-v8a` Android AAR/SDK, `.fspack` MoE streaming, public `AThermal_getThermalHeadroom()` thermal pacing, and Vulkan (plus unprivileged `uid=2000` Snapdragon `SM8850` `AHardwareBuffer` <-> Hexagon `v81` HMX execution) on a locked retail phone. Move to Tier 2 only when you need direct rooted `/dev/edgetpu-soc` or `/dev/dma_heap/system` access, and accept the unlocked-bootloader/root trade-offs (verified-boot state, OTA and banking-app friction are yours to manage).

## 5. Prebuilt ARM64 & AAR release checklist

For each candidate binary (`fsbench`, `fs_route_replay`) from `make android-arm64` and `libfreesched.so` / `.aar` from `android/`:

- [ ] 16 KiB ELF alignment & AAR packaging: `readelf -l build/android-arm64/fsbench` — every `LOAD` segment shows `Align 0x4000` (matches `-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384`); verify `.so` / `.aar` artifacts with `./scripts/verify-android-16k-aar.sh <artifact>`.
- [ ] Zero vendor libraries: `readelf -d build/android-arm64/fsbench` (and `libfreesched.so`) — `DT_NEEDED` lists only Bionic/NDK platform libraries (`libc`, `libm`, `libdl`, `liblog`); zero vendor runtime entries. Hardware backends load via `dlopen` or static clean-room archives, never `DT_NEEDED`.
- [ ] Right shape: `file build/android-arm64/fsbench` reports an ARM64 (AArch64) PIE executable; record `sha256sum` of each artifact next to the release.
- [ ] Host gates green at the same commit: `./scripts/verify-android-playbook-smoke.sh`, `./scripts/audit-no-async-ring.sh` (0 refs), `make clean && make verify && make clean`, `./scripts/clean-room-audit.sh` (0 violations).
- [ ] On-device smoke (your hardware, your numbers): `./scripts/fsbench-android.sh --lane adb_shell --duration-sec 60` and the Termux command from 2.1; archive the JSON+Markdown cards with lane, storage-class, and cache-state intact.
- [ ] No scratch in the tree: `make clean` last; nothing under `build/` is committed.

## 6. Clean-room guardrails

Public repo, public rules: no private or internal references, no device serials (`fsbench` reads only public build properties — fingerprint, model, release), no vendor driver binaries, and no throughput number without its lane/cache-state/host-mock-vs-hardware label. When in doubt, run `./scripts/clean-room-audit.sh` and `make verify` before sharing anything.
