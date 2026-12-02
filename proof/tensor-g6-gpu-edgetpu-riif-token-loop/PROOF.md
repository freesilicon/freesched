# Proof: Live Tensor G6 GPU <-> EdgeTPU Multi-Layer Token Decode Loop (`host_staged` vs `sync_file_poll` vs `r_iif`)

## Scope

Live on-silicon run of `tools/volcanic_tpu_token_loop_bench.cpp` on a
**Pixel 11 Pro XL** (**Tensor G6**, Android 17): every transformer block runs
a Vulkan GEMV + residual/RMSNorm on the **PowerVR C-Series CXTP-48-1536 MC1**
GPU and a `TENSOR_QUANT8_ASYMM` 1x1 `CONV_2D` FFN on the **Google EdgeTPU**
(NNAPI accelerator `google-edgetpu`), sharing zero-copy `AHardwareBuffer`
BLOB tensors. Three GPU <-> EdgeTPU handoff arms are compared:

- `host_staged`: CPU waits on each stage and copies the uint8 tensor through host memory (2L host copies/token).
- `sync_file_poll`: zero-copy; every hop exports a `sync_file` that a waiter thread `poll()`s before starting the next stage.
- `r_iif`: zero-copy; one in-kernel fence chain per token (Vulkan `SYNC_FD` -> `ANeuralNetworksEvent_createFromSyncFenceFd` -> `startComputeWithDependencies` -> `ANeuralNetworksEvent_getSyncFenceFd` -> `vkImportSemaphoreFdKHR`), gated by an AP-signaled `/dev/iif` fence bridged to a `sync_file`; zero userspace `poll()` between layers.

Files in this packet:

- `receipt.json`: machine-readable receipt (device, binary hash, results table, live fixes, health gate).
- `bench-L12-T64-d{512,1024,2048}.json`: raw `--json` output of the full sweep.
- `smoke-L4-T8-d512.json`: raw `--json` output of the initial smoke run after the fixes.

## Method

- Binary: `volcanic_tpu_token_loop_bench`, `arm64-v8a`, NDK r27, `android-35`, Release, SHA-256 `021d53b9bc5854f1adbb1f7fb568faf19782ffc80ab10c80d6b206bb4a0341ba`.
- Command (per `d`): `unset LD_LIBRARY_PATH; volcanic_tpu_token_loop_bench --live --layers 12 --tokens 64 --warmup 4 --d <d> --min-cos 0.995 --require-iif --json`.
- Run as root: ODPM `energy_value` rails and `/dev/iif` are both `EACCES` for uid `shell` (the bench then runs `r_iif` without the IIF gate and reports `iif=none(EACCES)`). `LD_LIBRARY_PATH` stays unset so the APEX NNAPI and Vulkan linker namespaces resolve normally. No flash writes; only `/data/local/tmp` was used and cleaned.
- Energy: ODPM `energy_value` deltas over the measured tokens (32 rails, 1 unit = 1 uJ); GPU, EdgeTPU and VSYS rails reported per token.
- Context switches: `/proc/self/status` `voluntary_ctxt_switches` deltas of the decode thread per token.
- Parity: cosine vs. an FP64 reference of the same quantized model, gate `cos >= 0.995` for the QUANT8 EdgeTPU stage.

## Results (L = 12 blocks, T = 64 measured tokens, 4 warmup tokens)

| d | arm | tok/s | ms/tok p50 | ms/tok p99 | vol. ctx-sw/tok | userspace polls/tok | host copies/tok | cos | GPU J/tok | EdgeTPU J/tok | VSYS J/tok |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | `host_staged` | 47.4 | 20.46 | 24.80 | 25.09 | 0 | 24 | 0.999396 | 1.374 m | 1.054 m | 87.0 m |
| 512 | `sync_file_poll` | 55.0 | 17.90 | 21.13 | 48.95 | 24 | 0 | 0.999396 | 1.255 m | 0.987 m | 76.7 m |
| 512 | `r_iif` | 85.5 | 11.50 | 14.07 | 25.19 | 0 | 0 | 0.999396 | 1.052 m | 0.724 m | 51.8 m |
| 1024 | `host_staged` | 33.6 | 29.43 | 37.03 | 25.06 | 0 | 24 | 0.999312 | 3.242 m | 1.499 m | 129.2 m |
| 1024 | `sync_file_poll` | 42.6 | 23.05 | 27.79 | 48.77 | 24 | 0 | 0.999312 | 3.107 m | 1.320 m | 108.2 m |
| 1024 | `r_iif` | 59.2 | 16.62 | 18.19 | 31.14 | 0 | 0 | 0.999312 | 2.775 m | 1.092 m | 80.7 m |
| 2048 | `host_staged` | 10.7 | 94.45 | 101.09 | 26.48 | 0 | 24 | 0.999264 | 18.639 m | 4.768 m | 421.0 m |
| 2048 | `sync_file_poll` | 12.0 | 82.49 | 93.40 | 46.17 | 24 | 0 | 0.999264 | 18.338 m | 4.425 m | 386.2 m |
| 2048 | `r_iif` | 13.3 | 74.40 | 83.07 | 47.19 | 0 | 0 | 0.999264 | 17.953 m | 4.081 m | 352.7 m |

`m` = millijoules. All 9 arm/size cells PASS the parity gate; `hot_loop_map_count == 0` and
`hot_loop_unmap_count == 0` for every run; `r_iif` used 1 kernel IIF fence and 13 imported
`sync_file`s per token (1 bridged IIF gate + 12 EdgeTPU -> GPU fences) with 0 userspace fence polls.

Observations:

- `r_iif` is the fastest arm at every size: 1.80x / 1.76x / 1.24x the `host_staged` throughput
  at d = 512 / 1024 / 2048, and 1.55x / 1.39x / 1.11x `sync_file_poll`. The gain shrinks as the
  GPU GEMV dominates per-layer time at d = 2048.
- `r_iif` lowers VSYS energy per token by 40% / 38% / 16% vs. `host_staged`.
- `sync_file_poll` doubles voluntary context switches per token (one waiter wakeup per hop).
- `r_iif` still shows ~25-47 voluntary context switches per token although the bench never
  polls: `ANeuralNetworksExecution_startComputeWithDependencies` blocks inside the NNAPI runtime
  for 7.5-10.0 ms per token (`nnapi_start_block_us_per_tok` in the raw JSON). Removing that
  runtime-side blocking is the remaining headroom for this arm.

## Live-Silicon Fixes Made During This Run

1. **Zero-copy tensors must never be CPU-accessed.** With all three arms in one process,
   `sync_file_poll` (cos 0.16-0.48) and `r_iif` (cos 0.57-0.88) failed parity whenever
   `host_staged` ran first; each zero-copy arm alone passed (cos 0.99985). A CPU
   `AHardwareBuffer_lock` + read of a shared tensor before the zero-copy arm reproduced the
   corruption; a lock-only (no access) invalidate cleared it. Fix: `host_staged` copies through
   its own CPU-visible AHB bridge tensors and command buffers, so the GPU <-> EdgeTPU tensors
   stay device-only (`nnapi.host_staged_mem = "isolated_ahb_blob"` in the JSON).
2. **IIF fence fds are not `sync_file`s.** The `FS_IIF_CREATE_FENCE` fd is
   `anon_inode:iif_file`: pollable, but `SYNC_IOC_FILE_INFO` returns `ENOTTY` and Vulkan
   `SYNC_FD` import rejects it, so `r_iif` failed at layer 0 with the kernel backend.
   `FS_IIF_FENCE_BRIDGE_DMA` returns a new `sync_file` fd (one pending `dma_fence` on the IIF
   timeline) that signals with the IIF fence. Fix: `IifFences::bridge_sync_file()` (validated with
   `SYNC_IOC_FILE_INFO`), `r_iif` imports the bridged fd, and the probe reports
   `fence_is_sync_file=false`, `bridge_sync_file_ok=true`, `bridge_signaled=true`.
3. **The NNAPI runtime must stay resident.** Every live NNAPI run hit `SIGSEGV` at process exit
   in a runtime worker thread (`pthread_cond_clockwait` returning into unmapped code) after
   `dlclose(libneuralnetworks.so)`. Fix: the library handle is never `dlclose()`d. 0 fatal signals
   across the sweep afterwards.

## Health Gate

- Kernel log scan during the sweep: no GPU or EdgeTPU fault, MMU, HWR or lockup lines; crash buffer: 0 fatal signals.
- `/data/local/tmp/volcanic_tpu_*` removed (0 remaining); no bench process left running.
- HAL service state identical before and after (EdgeTPU app/logging services, NNAPI EdgeTPU HAL, GPU, graphics allocator running); `android.hardware.neuralnetworks.IDevice/google-edgetpu` found; `sys.boot_completed=1`.

## Host & Audit Verification

| Check | Result |
| --- | --- |
| `ctest --output-on-failure` (host) | PASS, 50/50 |
| `tests/test_token_loop_riif.cpp` cross-compiled for `arm64-v8a`, run on device | PASS (new `sync_file` bridge checks included) |
| `./scripts/clean-room-audit.sh` | PASS, 0 errors |
