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
- `smoke-L4-T8-d512.json`: raw `--json` output of the smoke run of the same binary.
- `neg-swfallback-require-iif-L4-T8-d512.json`: negative check; a live `--iif-sw-fallback` run must fail `--require-iif`.
- `w8a16-cpu-tpu-L12-T16-d512.json`: live W8A16 path (`--tpu-backend cpu`), showing that `sync_file_poll` polls both hops
  and that every arm counts its 2L host copies per token.

All files were regenerated on the head that carries the Generation 1 and Generation 2 autoreview
repairs (see "Review Repairs" below) and match that source tree.

## Method

- Binary: `volcanic_tpu_token_loop_bench`, `arm64-v8a`, NDK r27, `android-35`, Release, SHA-256 `6404c5f79154c3400e46a9a304896426f6111ac8c21c95612df46f383d705537`.
- Command (per `d`): `unset LD_LIBRARY_PATH; volcanic_tpu_token_loop_bench --live --layers 12 --tokens 64 --warmup 4 --d <d> --min-cos 0.995 --require-iif --json`.
- Run as root: ODPM `energy_value` rails and `/dev/iif` are both `EACCES` for uid `shell` (the bench then runs `r_iif` without the IIF gate and reports `iif=none(EACCES)`). `LD_LIBRARY_PATH` stays unset so the APEX NNAPI and Vulkan linker namespaces resolve normally. No flash writes; only `/data/local/tmp` was used and cleaned.
- Energy: ODPM `energy_value` deltas over the measured tokens (32 rails, 1 unit = 1 uJ); GPU, EdgeTPU and VSYS rails reported per token.
- Context switches: `/proc/self/status` `voluntary_ctxt_switches` deltas of the decode thread per token.
- Parity: cosine vs. an FP64 reference of the same quantized model, gate `cos >= 0.995` for the QUANT8 EdgeTPU stage.

## Results (L = 12 blocks, T = 64 measured tokens, 4 warmup tokens)

| d | arm | tok/s | ms/tok p50 | ms/tok p99 | vol. ctx-sw/tok | userspace polls/tok | host copies/tok | cos | GPU J/tok | EdgeTPU J/tok | VSYS J/tok |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | `host_staged` | 45.8 | 21.17 | 27.79 | 25.06 | 0 | 24 | 0.999396 | 1.256 m | 0.983 m | 85.0 m |
| 512 | `sync_file_poll` | 54.2 | 18.07 | 23.45 | 49.02 | 24 | 0 | 0.999396 | 1.246 m | 0.934 m | 76.1 m |
| 512 | `r_iif` | 84.3 | 11.65 | 13.26 | 22.66 | 0 | 0 | 0.999396 | 1.020 m | 0.734 m | 52.3 m |
| 1024 | `host_staged` | 32.5 | 31.02 | 34.71 | 25.11 | 0 | 24 | 0.999312 | 3.227 m | 1.428 m | 130.4 m |
| 1024 | `sync_file_poll` | 42.3 | 23.36 | 28.45 | 48.97 | 24 | 0 | 0.999312 | 3.114 m | 1.284 m | 105.2 m |
| 1024 | `r_iif` | 57.1 | 17.25 | 18.83 | 27.11 | 0 | 0 | 0.999312 | 2.740 m | 1.048 m | 82.6 m |
| 2048 | `host_staged` | 10.9 | 91.57 | 101.47 | 26.38 | 0 | 24 | 0.999264 | 18.449 m | 4.605 m | 418.3 m |
| 2048 | `sync_file_poll` | 11.9 | 83.57 | 93.88 | 46.00 | 24 | 0 | 0.999264 | 18.116 m | 4.252 m | 384.3 m |
| 2048 | `r_iif` | 13.2 | 74.85 | 88.54 | 44.61 | 0 | 0 | 0.999264 | 17.914 m | 3.927 m | 354.0 m |

`m` = millijoules. All 9 arm/size cells PASS the parity gate; `hot_loop_map_count == 0` and
`hot_loop_unmap_count == 0` for every run; `r_iif` used 1 kernel IIF fence and 13 imported
`sync_file`s per token (1 bridged IIF gate + 12 EdgeTPU -> GPU fences) with 0 userspace fence polls.
Both fenced arms checked the NNAPI execution status of all 12 EdgeTPU hops per token
(`nnapi_event_checks_per_tok = 12`). Every GPU <-> EdgeTPU tensor goes through an explicit
queue-family release/acquire with `VK_QUEUE_FAMILY_FOREIGN_EXT` (96 buffer barriers recorded at L = 12).

Observations:

- `r_iif` is the fastest arm at every size: 1.84x / 1.76x / 1.22x the `host_staged` throughput
  at d = 512 / 1024 / 2048, and 1.55x / 1.35x / 1.11x `sync_file_poll`. The gain shrinks as the
  GPU GEMV dominates per-layer time at d = 2048.
- `r_iif` lowers VSYS energy per token by 38% / 37% / 15% vs. `host_staged`.
- `sync_file_poll` doubles voluntary context switches per token (one waiter wakeup per hop).
- `r_iif` still shows ~23-45 voluntary context switches per token although the bench never
  polls: `ANeuralNetworksExecution_startComputeWithDependencies` blocks inside the NNAPI runtime
  for 6.9-9.7 ms per token (`nnapi_start_block_us_per_tok` in the raw JSON). Removing that
  runtime-side blocking is the remaining headroom for this arm.
- The numbers are within run-to-run noise of the runs before the Generation 1 and Generation 2
  review repairs: the ownership barriers, the `ALL_COMMANDS` semaphore wait stage and the NNAPI
  status checks cost no measurable throughput.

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

## Review Repairs (Generation 1 autoreview)

1. **Descriptor pool budget.** Each layer allocates up to 6 sets (GEMV, RMSNorm, QUANT8 quant and
   dequant, isolated `host_staged` quant and dequant). The pool now reserves 6 sets and 24
   storage-buffer descriptors per layer.
2. **Queue-family ownership transfers.** Every command buffer acquires the shared tensors it touches
   (`VK_QUEUE_FAMILY_FOREIGN_EXT` -> compute queue family) before its first access and releases them
   back after its last one. `VK_EXT_queue_family_foreign` is enabled when the device supports it
   (PowerVR does); Generation 2 removed the `VK_QUEUE_FAMILY_EXTERNAL` fallback (item 9). JSON:
   `vk_shared_tensor_ownership = {queue_family: foreign_ext, release_acquire_barriers_recorded: 96}`.
3. **`--require-iif` needs measured IIF use.** The gate now needs `r_iif` to have run with
   `iif_fences > 0` and, live, the kernel `/dev/iif` backend. The negative run
   (`--iif-sw-fallback`, software backend, 0 IIF fences) exits 1 with `requirement_met = false`.
4. **`host_staged` fails closed.** If the isolated staging tensors cannot be allocated or imported,
   the arm is reported as `host_staged_isolated_staging_unavailable`; it never falls back to CPU
   access of the zero-copy tensors.
5. **NNAPI execution status.** `ANeuralNetworksEvent_wait` is checked for every fenced EdgeTPU hop:
   after the `poll()` in `sync_file_poll` and at the token boundary in `r_iif`, before
   `ANeuralNetworksEvent_free`. A failed execution fails the run.
6. **W8A16 `sync_file_poll` polls both hops.** The TPU -> GPU fence is exported with
   `DMA_BUF_IOCTL_EXPORT_SYNC_FILE` on the pinned slot fd and `poll()`ed before the next GPU submit.
   A failed export fails the hop. Live W8A16 run: 24 polls and 24 `sync_file` exports per token
   (2L), 0 GPU-side imports.

## Review Repairs (Generation 2 autoreview)

7. **Builds without libopenbuenos.** `LiveExecutor::run_tpu` marks its counter parameter
   `(void)c`. Compile matrix under `-Wall -Wextra -Werror`: `arm64-v8a` CMake build with and
   without `libopenbuenos` (Vulkan headers on), `-fsyntax-only` for non-Android Linux with and
   without `FREESCHED_HAVE_LIBOPENBUENOS`, and the macOS host build. All pass. The parent head also
   compiled without libopenbuenos (the fenced CPU path still used `c`), so the attribute is defensive.
8. **Fence wait covers the ownership acquire.** Every `vkQueueSubmit` wait semaphore uses
   `VK_PIPELINE_STAGE_ALL_COMMANDS_BIT`. Each recorded command buffer starts with a foreign ->
   compute queue-family acquire of the EdgeTPU-written tensors, and legacy ownership acquires run
   outside the defined pipeline stages, so a `COMPUTE_SHADER` wait could let the acquire run before
   the EdgeTPU fence signals.
9. **Foreign queue-family ownership is required for GPU <-> EdgeTPU sharing.**
   `VK_QUEUE_FAMILY_EXTERNAL` is limited to the same physical device and driver, so it cannot
   represent the EdgeTPU. Without `VK_EXT_queue_family_foreign` the `openbuenos` / `nnapi` backends
   now fail with `VK_EXT_queue_family_foreign unsupported ... GPU<->EdgeTPU zero-copy accelerator path
   unavailable`. `--tpu-backend cpu` stays available: its CPU-emulated TPU only touches the DMA-BUFs
   from the host (`DMA_BUF_IOCTL_SYNC` + HOST-stage barriers), so tensors stay owned by the compute
   queue family, no transfer is recorded, and the JSON reports `queue_family = none_host_only`.
   PowerVR exposes the extension, so this run reports `foreign_ext`.
10. **CPU backend counts its host copies.** With `--live --tpu-backend cpu`, the fenced arms copy
    each layer's input into `stage_in_` and its result back from `stage_out_`. Both copies now count
    in `inter_ip_host_copies`. Live W8A16 run (L = 12, T = 16, d = 512): 24 host copies/token (2L)
    for `host_staged`, `sync_file_poll` and `r_iif` (previously reported as 0 for the fenced arms);
    `sync_file_poll` 24 polls + 24 `sync_file` exports/token; cos 0.999999876 for every arm.

## Health Gate

- Kernel log and logcat scan during the sweep: no GPU, Vulkan or EdgeTPU error, fault, MMU, HWR or lockup lines; crash buffer: empty (0 fatal signals).
- `/data/local/tmp/volcanic_tpu_*` removed (0 remaining); no bench process left running.
- HAL service state identical before and after (EdgeTPU app/logging services, NNAPI EdgeTPU HAL, GPU, graphics allocator running); `android.hardware.neuralnetworks.IDevice/google-edgetpu` found; `sys.boot_completed=1`.

## Host & Audit Verification

| Check | Result |
| --- | --- |
| `ctest --output-on-failure` (host) | PASS, 51/51 (new: `--require-iif` without `r_iif` must fail) |
| ASan + UBSan `ctest` | All 9 token-loop tests (`test_token_loop_riif`, mock W8A16 + QUANT8 with `--require-iif`) clean; 49/51 overall. The 2 failures (`test_c11_abi`, `test_freesched`) are a pre-existing UBSan enum load in `src/fs_topology.cpp:557`, which this PR does not touch |
| `-Wall -Wextra -Werror` compile matrix | PASS: `arm64-v8a` with / without `libopenbuenos`, non-Android Linux syntax check with / without, macOS host |
| `tests/test_token_loop_riif.cpp` cross-compiled for `arm64-v8a`, run on device | PASS (includes the new `--require-iif` gate checks) |
| `./scripts/clean-room-audit.sh` | PASS, 0 errors |
