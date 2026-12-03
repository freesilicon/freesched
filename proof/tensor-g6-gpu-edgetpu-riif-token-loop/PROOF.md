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
- `r_iif`: zero-copy; one in-kernel fence chain per token (Vulkan `SYNC_FD` -> `ANeuralNetworksEvent_createFromSyncFenceFd` -> `startComputeWithDependencies` -> `ANeuralNetworksEvent_getSyncFenceFd` -> `vkImportSemaphoreFdKHR`), gated by an AP-signaled `/dev/iif` fence bridged to a `sync_file`; zero userspace `poll()` between layers. The gate is used only when the probe reports `bridge_dma_ok` (`FS_IIF_FENCE_BRIDGE_DMA` returned a `sync_file` that signaled); otherwise the arm runs the same chain ungated and records 0 IIF fences.

Files in this packet:

- `receipt.json`: machine-readable receipt (device, binary hash, results table, live fixes, health gate).
- `bench-L12-T64-d{512,1024,2048}.json`: raw `--json` output of the full sweep.
- `smoke-L4-T8-d512.json`: raw `--json` output of the smoke run of the same binary.
- `neg-swfallback-require-iif-L4-T8-d512.json`: negative check; a live `--iif-sw-fallback` run must fail `--require-iif`.
- `w8a16-cpu-tpu-L12-T16-d512.json`: live W8A16 path (`--tpu-backend cpu`), showing that `sync_file_poll` polls both hops,
  that every arm counts its 2L host copies per token, and that its inline polls count 0 cross-thread wakeups.
- `nobridge-ungated-L4-T8-d512.json`: raw kernel `/dev/iif` with a bridge request the driver does not implement
  (`--iif-ioctl-bridge 0x8004697f`): `bridge_dma_ok = false`, the NNAPI `r_iif` arm runs ungated and passes.
- `neg-nobridge-require-iif-L4-T8-d512.json`: the same run with `--require-iif` must fail (0 IIF fences).

All files were regenerated in one session (exclusive adb lock) from a single binary built from the head that
carries the Generation 1, 2 and 3 autoreview repairs (see "Review Repairs" below), and match that source tree.

## Method

- Binary: `volcanic_tpu_token_loop_bench`, `arm64-v8a`, NDK r27, `android-35`, Release, SHA-256 `1cd0a06c33a9b26b76f69102b123f453e96f26c0b0b597d404c3e766dd7e1dcc`.
- Command (per `d`): `unset LD_LIBRARY_PATH; volcanic_tpu_token_loop_bench --live --layers 12 --tokens 64 --warmup 4 --d <d> --min-cos 0.995 --require-iif --json`.
- Run as root: ODPM `energy_value` rails and `/dev/iif` are both `EACCES` for uid `shell` (the bench then runs `r_iif` without the IIF gate and reports `iif=none(EACCES)`). `LD_LIBRARY_PATH` stays unset so the APEX NNAPI and Vulkan linker namespaces resolve normally. No flash writes; only `/data/local/tmp` was used and cleaned.
- Energy: ODPM `energy_value` deltas over the measured tokens (32 rails, 1 unit = 1 uJ); GPU, EdgeTPU and VSYS rails reported per token.
- Context switches: `/proc/self/status` `voluntary_ctxt_switches` deltas of the decode thread per token.
- Parity: cosine vs. `reference_token()`, an FP64 forward pass of the same weights with **unquantized float
  activations**. The reference is computed before the QUANT8 parameters are derived from it and skips both activation
  quantization steps (`A[l]` quantize, `Y[l]` requantize). The `cos >= 0.995` gate (measured 0.999264-0.999396) is
  therefore an end-to-end agreement check against the float-activation baseline that *includes* the intended INT8
  activation quantization error; it does not by itself validate the QUANT8 implementation bit-for-bit. The cross-arm
  check does that part: `arms_max_abs_diff = 0` at every size, i.e. `host_staged`, `sync_file_poll` and `r_iif`
  produce identical quantized outputs.

## Results (L = 12 blocks, T = 64 measured tokens, 4 warmup tokens)

| d | arm | tok/s | ms/tok p50 | ms/tok p99 | vol. ctx-sw/tok | userspace polls/tok | cross-thread wakeups/tok | host copies/tok | cos | GPU J/tok | EdgeTPU J/tok | VSYS J/tok |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | `host_staged` | 44.8 | 21.50 | 28.51 | 25.09 | 0 | 0 | 24 | 0.999396 | 1.368 m | 1.044 m | 90.3 m |
| 512 | `sync_file_poll` | 54.1 | 18.26 | 21.17 | 48.91 | 24 | 24 | 0 | 0.999396 | 1.240 m | 0.878 m | 76.9 m |
| 512 | `r_iif` | 84.7 | 11.68 | 15.12 | 25.19 | 0 | 0 | 0 | 0.999396 | 1.106 m | 0.740 m | 57.6 m |
| 1024 | `host_staged` | 32.6 | 30.52 | 37.12 | 25.06 | 0 | 0 | 24 | 0.999312 | 3.223 m | 1.487 m | 130.2 m |
| 1024 | `sync_file_poll` | 41.8 | 23.62 | 27.10 | 49.20 | 24 | 24 | 0 | 0.999312 | 3.085 m | 1.273 m | 105.8 m |
| 1024 | `r_iif` | 55.8 | 17.50 | 20.47 | 26.94 | 0 | 0 | 0 | 0.999312 | 2.877 m | 1.065 m | 84.9 m |
| 2048 | `host_staged` | 10.8 | 92.77 | 103.44 | 26.56 | 0 | 0 | 24 | 0.999264 | 18.441 m | 4.501 m | 416.5 m |
| 2048 | `sync_file_poll` | 12.2 | 80.99 | 92.77 | 46.89 | 24 | 24 | 0 | 0.999264 | 17.868 m | 4.127 m | 376.5 m |
| 2048 | `r_iif` | 13.3 | 74.65 | 81.77 | 43.77 | 0 | 0 | 0 | 0.999264 | 17.898 m | 3.865 m | 353.4 m |

`m` = millijoules. All 9 arm/size cells PASS the parity gate; `hot_loop_map_count == 0` and
`hot_loop_unmap_count == 0` for every run; `r_iif` used 1 kernel IIF fence and 13 imported
`sync_file`s per token (1 bridged IIF gate + 12 EdgeTPU -> GPU fences) with 0 userspace fence polls.
Both fenced arms checked the NNAPI execution status of all 12 EdgeTPU hops per token
(`nnapi_event_checks_per_tok = 12`). Every GPU <-> EdgeTPU tensor goes through an explicit
queue-family release/acquire with `VK_QUEUE_FAMILY_FOREIGN_EXT` (96 buffer barriers recorded at L = 12).

Observations:

- `r_iif` is the fastest arm at every size: 1.89x / 1.71x / 1.24x the `host_staged` throughput
  at d = 512 / 1024 / 2048, and 1.57x / 1.33x / 1.10x `sync_file_poll`. The gain shrinks as the
  GPU GEMV dominates per-layer time at d = 2048.
- `r_iif` lowers VSYS energy per token by 36% / 35% / 15% vs. `host_staged`.
- `sync_file_poll` doubles voluntary context switches per token: its waiter thread polls every hop and wakes the
  decode thread (24 cross-thread wakeups/token).
- `r_iif` still shows ~25-44 voluntary context switches per token although the bench never
  polls: `ANeuralNetworksExecution_startComputeWithDependencies` blocks inside the NNAPI runtime
  for 5.9-9.8 ms per token (`nnapi_start_block_us_per_tok` in the raw JSON). Removing that
  runtime-side blocking is the remaining headroom for this arm.
- The numbers are within run-to-run noise of the Generation 2 run (`7a840c0`): with a working bridge
  the Generation 3 repairs leave the NNAPI hot path unchanged (`gpu_gate = true`, `bridge_dma_ok = true`,
  1 IIF fence and 13 imported `sync_file`s per token).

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

## Review Repairs (Generation 3 autoreview)

11. **The NNAPI IIF gate needs a working bridge.** `IifProbe::bridge_dma_ok` is true only when
    `FS_IIF_FENCE_BRIDGE_DMA` returned a `sync_file` *and* that fd signaled on `poll()`; it is recorded
    separately from raw `/dev/iif` usability (`usable`). Raw kernel IIF stays available for the CPU-proxy
    handoffs (`iif_cpu_proxy_available`). The NNAPI arm enables its Vulkan gate only when
    `iif_nnapi_gate_enabled(kernel, bridge_dma_ok)`; otherwise it runs the ungated sync-fence chain
    (`signal_path = ungated_nnapi_sync_fence_chain_bridge_unavailable`, 0 IIF fences), so `--require-iif`
    still rejects it. Live check with `--iif-ioctl-bridge 0x8004697f` (a request the driver does not
    implement, `ENOTTY`): probe `usable = true`, `bridge_dma_ok = false`; the run passes without
    `--require-iif` (exit 0) and fails with it (exit 1). Unit test `test_iif_raw_without_bridge` covers the
    decision table and, as root on the device, the live probe.
12. **Cross-thread wakeup accounting.** `userspace_wakeups` counts only wakeups delivered by another thread
    (the NNAPI `sync_file_poll` waiter). Inline `poll()`/waits on the submitting thread, i.e. the CPU-proxy
    IIF handoff, the mock fence round trip and every `--tpu-backend cpu` poll, count only in
    `userspace_fence_polls`. Regenerated W8A16 receipt: 0 wakeups/token for every arm (`sync_file_poll`
    24 polls, `r_iif` 36 polls); the NNAPI `sync_file_poll` arm still reports 24 wakeups/token.
13. **Parity description.** See "Method": the cosine gate is measured against the unquantized FP64
    float-activation baseline and includes the INT8 activation quantization error; `arms_max_abs_diff`
    checks cross-arm agreement of the quantized outputs.
14. **CTest checks the overall result.** The token-loop tests no longer use `PASS_REGULAR_EXPRESSION`,
    which makes CTest ignore the exit code (the old unanchored `"pass":true` also matched nested arms).
    The bench exits non-zero unless its top-level `pass` is true. The d2048 smoke relies on that exit
    code; content checks use `tests/ctest_run_expect.cmake` (exit 0 *and* match). New negative test
    `..._d2048_require_iif_rejects` (both arms pass, `--require-iif` fails the run) must fail. Checked in
    a scratch CTest project: the old regex test *passed* that failing run; the exit-code test and
    `ctest_run_expect` both fail it.
15. **Android temp directory.** Unit-test fixtures use `fs_temp_dir()`: `$TMPDIR`, then
    `/data/local/tmp` when writable, then `/tmp`. `test_token_loop_riif` passes from an unprivileged
    `adb shell` (uid 2000) with and without `TMPDIR`.
16. **Valid JSON for non-finite diagnostics.** Every floating JSON field goes through
    `json_finite_or_null()`: `inf`/`nan` (e.g. `max_abs_err` after a NaN, `arms_max_abs_diff`) become
    `null` and `pass` stays false. Covered by `test_json_finite_or_null` and a strict `python3` JSON CTest
    (`parse_constant` rejects `Infinity`/`NaN`) on the diagnostics document and the mock bench output.

## Health Gate

- Kernel log and logcat scan during the sweep: no GPU, Vulkan or EdgeTPU error, fault, MMU, HWR or lockup lines; crash buffer: empty (0 fatal signals).
- `/data/local/tmp/volcanic_tpu_*` and `/data/local/tmp/test_token_loop_riif` removed (0 remaining); no bench or test process left running.
- The whole device session (push, sweep, negatives, W8A16, unit tests, log capture, cleanup) ran under one exclusive adb lock.
- HAL service state identical before and after (EdgeTPU app/logging services, NNAPI EdgeTPU HAL, GPU, graphics allocator running); `android.hardware.neuralnetworks.IDevice/google-edgetpu` found; `sys.boot_completed=1`.

## Host & Audit Verification

| Check | Result |
| --- | --- |
| `ctest --output-on-failure` (host) | PASS, 54/54 (new: d2048 `--require-iif` negative, strict non-finite JSON check, mock bench JSON validity) |
| ASan + UBSan `ctest` | All 12 token-loop tests clean; 52/54 overall. The 2 failures (`test_c11_abi`, `test_freesched`) are a pre-existing UBSan enum load in `src/fs_topology.cpp:557`, which this PR does not touch |
| Negative CTest (scratch project) | Old `PASS_REGULAR_EXPRESSION "\"pass\":true"` passed a top-level `pass:false` run; exit-code and `ctest_run_expect` checks fail it |
| `-Wall -Wextra -Werror` compile matrix | PASS: `arm64-v8a` with / without `libopenbuenos`, non-Android Linux syntax check with / without (bench) plus the unit test, macOS host |
| `tests/test_token_loop_riif.cpp` cross-compiled for `arm64-v8a`, run on device | PASS as uid 2000 (`adb shell`, with and without `TMPDIR`) and as root (live raw-IIF-without-bridge probe: `usable = 1`, `bridge_dma_ok = 0`, errno 25) |
| `./scripts/clean-room-audit.sh` | PASS, 0 errors |
