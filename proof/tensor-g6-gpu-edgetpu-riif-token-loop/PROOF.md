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
- `w8a16-cpu-tpu-L12-T16-d512.json`: live W8A16 path (`--tpu-backend cpu`). Only the GPU -> CPU hop has an asynchronous
  producer fence: both fenced arms report `fence_handoffs_per_tok = 12` and `synchronous_cpu_hops_per_tok = 12`, every arm
  counts its 2L host copies per token, and its inline polls count 0 cross-thread wakeups.
- `iif-probe-only.json`: `--iif-probe-only` as root (`/dev/iif` usable, `bridge_dma_ok = true`).
- `iif-probe-only-hostile-dev.json`: `--iif-probe-only --iif-dev '/data/local/tmp/iif"\test'` as uid shell; strict JSON whose
  `dev` decodes to exactly the argument.
- `nobridge-ungated-L4-T8-d512.json`: raw kernel `/dev/iif` with a bridge request the driver does not implement
  (`--iif-ioctl-bridge 0x8004697f`): `bridge_dma_ok = false`, the NNAPI `r_iif` arm runs ungated and passes.
- `neg-nobridge-require-iif-L4-T8-d512.json`: the same run with `--require-iif` must fail (0 IIF fences).
- `edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json`: `--nnapi-mem dmabuf` on `google-edgetpu` (Generation 5): both fenced
  arms are skipped before dispatch (`nnapi_fenced_dmabuf_unavailable_on_edgetpu`, `exec_start_calls = 0`), the pool
  DMA-BUFs never reach NNAPI, `host_staged` passes and the shared EdgeTPU HAL keeps running (same pids).
- `smoke-shell-uid-L4-T8-d512.json`: the same binary as uid `shell`; real `sync_file`s answer `SYNC_IOC_FILE_INFO`, so
  the status-checked `sync_file_poll` arm passes (`/dev/iif` is `EACCES`, so `r_iif` runs ungated).
- `unit-test-device.txt`: on-device `test_token_loop_riif` transcripts (uid shell with / without `TMPDIR`, root),
  including the live errored `/dev/iif` bridge check.

All bench receipts were regenerated in one session (exclusive adb lock) from a single binary built from the head that
carries the Generation 1-5 autoreview repairs (see "Review Repairs" below), and match that source tree. A second
exclusive-lock session, after a unit-test-only source change (the bench binary hash is unchanged), produced
`unit-test-device.txt` and `smoke-shell-uid-L4-T8-d512.json`.

## Method

- Binary: `volcanic_tpu_token_loop_bench`, `arm64-v8a`, NDK r27, `android-35`, Release, `libopenbuenos` linked statically (freetpu `760147d5`, built for `android-arm64` in a scratch tree), SHA-256 `3982f148d96f79dcc080b5f8ff4edce7205145d29664e3c87ca546bbfde48fc5`. Unit test SHA-256 `d046021253178bc5d808f939a1bfcdf3aa6fb41954a1d53d0e9f16b0da2c2115`.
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
| 512 | `host_staged` | 41.8 | 23.77 | 28.72 | 25.02 | 0 | 0 | 24 | 0.999396 | 1.441 m | 1.110 m | 95.4 m |
| 512 | `sync_file_poll` | 54.0 | 18.33 | 21.28 | 49.25 | 24 | 24 | 0 | 0.999396 | 1.259 m | 0.940 m | 76.3 m |
| 512 | `r_iif` | 76.2 | 12.89 | 15.20 | 21.66 | 0 | 0 | 0 | 0.999396 | 1.078 m | 0.756 m | 57.6 m |
| 1024 | `host_staged` | 30.3 | 32.81 | 36.85 | 25.17 | 0 | 0 | 24 | 0.999312 | 3.327 m | 1.602 m | 139.6 m |
| 1024 | `sync_file_poll` | 41.4 | 23.61 | 28.51 | 48.48 | 24 | 24 | 0 | 0.999312 | 3.022 m | 1.264 m | 104.5 m |
| 1024 | `r_iif` | 53.2 | 18.52 | 20.51 | 26.61 | 0 | 0 | 0 | 0.999312 | 2.918 m | 1.049 m | 87.1 m |
| 2048 | `host_staged` | 10.5 | 96.46 | 106.48 | 26.52 | 0 | 0 | 24 | 0.999264 | 18.500 m | 4.630 m | 421.6 m |
| 2048 | `sync_file_poll` | 11.8 | 83.49 | 101.50 | 45.78 | 24 | 24 | 0 | 0.999264 | 18.079 m | 4.321 m | 385.5 m |
| 2048 | `r_iif` | 13.4 | 74.18 | 82.50 | 43.05 | 0 | 0 | 0 | 0.999264 | 17.686 m | 3.839 m | 350.2 m |

Synchronization timing (us/token; the same interval definitions in every arm, see "Timing Fields" below):

| d | arm | `host_wait_us_per_tok` | `dispatch_submit_us_per_tok` | of which `nnapi_start_block_us_per_tok` | `nnapi_dep_event_create_us_per_tok` (outside both) | `pipelined_chain_us_per_tok` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | `host_staged` | 8405 | 726 | 0 | 0.0 | null |
| 512 | `sync_file_poll` | 8047 | 9920 | 8859 | 0.0 | null |
| 512 | `r_iif` | 2083 | 10418 | 7012 | 17.4 | 12493 |
| 1024 | `host_staged` | 13263 | 677 | 0 | 0.0 | null |
| 1024 | `sync_file_poll` | 13221 | 10336 | 9234 | 0.0 | null |
| 1024 | `r_iif` | 6646 | 11418 | 7665 | 20.0 | 18043 |
| 2048 | `host_staged` | 64807 | 1237 | 0 | 0.0 | null |
| 2048 | `sync_file_poll` | 70230 | 13965 | 12910 | 0.0 | null |
| 2048 | `r_iif` | 60813 | 13193 | 9251 | 21.1 | 73926 |

`m` = millijoules. All 9 arm/size cells PASS the parity gate; `hot_loop_map_count == 0` and
`hot_loop_unmap_count == 0` for every run on the `fs_iova_pool` buffers (scope: see "IOVA Observation Scope"); `r_iif` used 1 kernel IIF fence and 13 imported
`sync_file`s per token (1 bridged IIF gate + 12 EdgeTPU -> GPU fences) with 0 userspace fence polls.
Both fenced arms checked the NNAPI execution status of all 12 EdgeTPU hops per token
(`nnapi_event_checks_per_tok = 12`). Every GPU <-> EdgeTPU tensor goes through an explicit
queue-family release/acquire with `VK_QUEUE_FAMILY_FOREIGN_EXT` (96 buffer barriers recorded at L = 12).

Observations:

- `r_iif` is the fastest arm at every size: 1.82x / 1.76x / 1.27x the `host_staged` throughput
  at d = 512 / 1024 / 2048, and 1.41x / 1.28x / 1.13x `sync_file_poll`. The gain shrinks as the
  GPU GEMV dominates per-layer time at d = 2048.
- `r_iif` lowers VSYS energy per token by 40% / 38% / 17% vs. `host_staged`.
- `sync_file_poll` doubles voluntary context switches per token: its waiter thread polls every hop and wakes the
  decode thread (24 cross-thread wakeups/token). Every one of those 24 polls now also verifies
  `SYNC_IOC_FILE_INFO.status == 1` before the consumer touches the buffer (Generation 5).
- `r_iif` blocks the decode thread far less in host waits at d = 512 / 1024 (2.1 / 6.6 ms vs. 8.0 / 13.2 ms for
  `sync_file_poll`); at d = 2048 the GPU dominates and both arms wait ~61-70 ms. Its dispatch time is about the same as
  `sync_file_poll` (9.9-14.0 ms/token), and most of it is `ANeuralNetworksExecution_startComputeWithDependencies`
  blocking inside the NNAPI runtime (7.0-9.3 ms/token). With the Generation 5 timer placement that figure is the
  submission call alone: the 12 dependency events per token (`ANeuralNetworksEvent_createFromSyncFenceFd`) cost
  17-21 us/token in total and are reported separately. That runtime-side blocking also explains why `r_iif` still
  shows ~22-43 voluntary context switches per token although the bench never polls between layers; removing it is
  the remaining headroom for this arm.
- The numbers are within run-to-run noise of the Generation 4 run (`b49b564`): the Generation 5 repairs add a
  `SYNC_IOC_FILE_INFO` ioctl per polled hop, move 17-21 us/token of dependency-event creation out of the `r_iif`
  submission fields, and gate a memory mode the AHB sweep does not use (`gpu_gate = true`, `bridge_dma_ok = true`,
  1 IIF fence and 13 imported `sync_file`s per token).

## IOVA Observation Scope

The live NNAPI path shares the QUANT8 GPU <-> EdgeTPU tensors as `AHardwareBuffer` BLOBs
(`nnapi.shared_mem = "ahb_blob_gpu_data_buffer"`), so the JSON reports
`iova_pool.iova_observation_scope = "vulkan_pool_only_nnapi_ahb_external"`:

- `hot_loop_map_count == 0` / `hot_loop_unmap_count == 0` prove zero hot-loop maps/unmaps on the `fs_iova_pool`
  (Vulkan-imported) buffers only.
- The four QUANT8 `AHardwareBuffer`s are allocated and registered once with
  `ANeuralNetworksMemory_createFromAHardwareBuffer` before hot-loop entry
  (`nnapi_ahb_memories_registered_before_hot_loop = 4`); `ahb_hot_loop_allocs = 0` counts the
  `AHardwareBuffer_allocate` calls made while the arms ran. Driver-internal gralloc/NNAPI mappings of those buffers
  are outside userspace pool observation and are not covered by the map counters.
- Pool submissions/drains are recorded only on slots a device actually touches: the GPU's FP32 `mid(l)` (GEMV) and
  `out(l)` (dequant of `Y`) writes. No EdgeTPU submission is attributed to an FP32 slot (Generation 3 recorded the
  EdgeTPU against the FP32 `out` slot, which NNAPI never writes). At L = 12 every run reports
  `total_submissions == completed_drains == 3536`.
- In `dmabuf_fd` mode (`iova_observation_scope = "full_pool_dmabuf"`) the QUANT8 tensors are pool slots and the
  EdgeTPU submissions/drains are recorded on the actual `qmid` / `qout` slots. The `host_staged` bridge tensors are
  isolated `AHardwareBuffer`s in every mode (`nnapi.host_staged_mem = "isolated_ahb_blob"`) and are never pool slots.

## Timing Fields

`sync_us_per_tok` is gone: it measured different intervals in different arms. Every arm now reports:

- `host_wait_us_per_tok`: decode-thread time blocked in host-side waits only. These are `poll()` of a `sync_file`
  (inline or handed to the waiter thread), `vkWaitForFences`, `vkQueueWaitIdle` (the IIF-gate drain),
  `ANeuralNetworksEvent_wait` and the `/dev/iif` wait ioctl. Submission calls are excluded.
- `dispatch_submit_us_per_tok`: time inside `vkQueueSubmit` and `ANeuralNetworksExecution_startComputeWithDependencies`
  only (`nnapi_start_block_us_per_tok` is the NNAPI part). The NNAPI timer starts after the dependency event exists,
  so both fenced arms time the identical submission call.
- `nnapi_dep_event_create_us_per_tok`: `ANeuralNetworksEvent_createFromSyncFenceFd` (the `r_iif` GPU -> EdgeTPU
  dependency), outside both fields above; 0 for arms without a dependency fd.
- `pipelined_chain_us_per_tok`: `r_iif` NNAPI chain only, from the first chain `vkQueueSubmit` through the
  token-boundary `VkFence` (it spans the two fields above); `null` for arms without a pipelined chain.

The synchronous `host_staged` NNAPI compute is counted in `tpu_hw_us_per_tok`, not in either field.

## Fenced DMA-BUF Execution on the Tensor G6 EdgeTPU (refused before dispatch)

History (Generation 4 session, pre-final candidate binary `ba61746a...`, not a receipt): a `--nnapi-mem dmabuf` run
(L = 12, T = 16, d = 512) selected `shared_mem = dmabuf_fd`. `host_staged` passed (cos 0.999452). The first fenced
EdgeTPU hop then crashed the vendor NNAPI HAL (`android.hardware.neuralnetworks@service-darwinn-aidl`, `SIGSEGV`,
null read inside the vendor HAL library), `startComputeWithDependencies` returned `OP_FAILED` (rc = 5), and `init`
restarted the HAL. Retiring the crashed hop's pool slots afterwards cannot undo a crash of a system-wide service.

Generation 5 therefore refuses the combination **EdgeTPU device x `dmabuf_fd` memory x fenced execution before any
dispatch**. Both `--nnapi-mem dmabuf` and the automatic AHB -> `dmabuf_fd` fallback reach the same guard. The pool
DMA-BUFs are then imported for the GPU only: no `ANeuralNetworksMemory_createFromFd` and no zero-copy executions are
bound. `sync_file_poll` and `r_iif` are skipped with `nnapi_fenced_dmabuf_unavailable_on_edgetpu`, and
`NnEdgeTpu::start()` refuses before creating an event or calling `startComputeWithDependencies`.
`--allow-edgetpu-dmabuf-fenced-probe` (debug only) restores the old dispatch. It was not run.

Receipt `edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json` (L = 4, T = 8, d = 512):

- `nnapi.shared_mem = dmabuf_fd` and `fenced_dmabuf_policy = blocked_edgetpu_before_dispatch`.
- `exec_start_calls = 0`.
- `host_staged` passed (cos 0.999846113).
- Both fenced arms were skipped.
- The NNAPI EdgeTPU HAL pids were 9820 9829 before and after.
- The crash buffer was empty.

Completed QUANT8 slot drains in `dmabuf_fd` mode remain unverified on silicon.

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
   (2L), 0 GPU-side imports. *(Superseded for `--tpu-backend cpu` by Generation 4, item 18: the CPU output hop has no
   producer fence and is no longer exported or polled.)*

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
    `sync_file_poll` 24 polls + 24 `sync_file` exports/token; cos 0.999999876 for every arm. *(Generation 4: 12 polls +
    12 exports, see item 18.)*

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
    24 polls, `r_iif` 36 polls; 12 and 24 after Generation 4 item 18); the NNAPI `sync_file_poll` arm still reports
    24 wakeups/token.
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

## Review Repairs (Generation 4 autoreview)

17. **The IOVA proof tracks the actual NNAPI handoff buffers.** The EdgeTPU is no longer recorded against the FP32
    `out` slot. Each stage submits the pool slots it actually touches: the GPU's FP32 `mid(l)` / `out(l)` writes and,
    in `dmabuf_fd` mode, the EdgeTPU's QUANT8 `qmid` / `qout` slots (also in the `r_iif` chain, up to 8 INFLIGHT slots).
    In AHB mode the JSON scopes the result explicitly (`iova_observation_scope`, `ahb_hot_loop_allocs`,
    `nnapi_ahb_memories_registered_before_hot_loop`); see "IOVA Observation Scope". A failed NNAPI hop retires its
    QUANT8 slots once drained, so the next arm reports its own result instead of `pool submit(chain) rejected`.
18. **The CPU W8A16 output hop is synchronous.** With `--tpu-backend cpu` the CPU writes `Y[l]` inside its
    `DMA_BUF_IOCTL_SYNC` bracket before the handoff, so no producer fence exists. `sync_file_poll` no longer exports and
    polls the DMA-BUF reservation fence (which could only be an already-signaled stub), and `r_iif` no longer creates
    a CPU-proxy IIF for that hop. Both count it in `synchronous_cpu_hops_per_tok` instead of `fence_handoffs_per_tok`.
    Live W8A16 receipt: `fence_handoffs_per_tok = 12` (GPU -> CPU, Vulkan `SYNC_FD`) and
    `synchronous_cpu_hops_per_tok = 12` for both fenced arms (previously 24 fenced handoffs). `sync_file_poll`: 12
    polls + 12 exports/token. `r_iif`: 12 kernel IIF fences + 24 inline polls/token. cos 0.999999876 for every arm.
    The libopenbuenos branch, which is not exercised on Tensor G6, is unchanged.
19. **Consistent synchronization timing.** `sync_us_per_tok` is replaced by `host_wait_us_per_tok` and
    `dispatch_submit_us_per_tok`, which use identical interval definitions in every arm and in the mock executor. The
    `r_iif` whole-chain duration moves to its own field, `pipelined_chain_us_per_tok`. See "Timing Fields".
20. **Every JSON string is escaped.** `--iif-dev` (and the probe reason) go through `fs_tokloop::json_escape()` in the
    new `iif_probe_json()`. So does every other JSON string value the bench prints (including the user-supplied
    `tpu_backend_requested`); there are no raw `"%s"` string fields left in the JSON emitters. Coverage:
    - `test_json_escape`, which checks the escaped form of `"/tmp/iif\"\\test"` plus control characters;
    - a strict `python3` JSON CTest of that probe document;
    - a bench CTest running `--iif-probe-only --iif-dev '/tmp/iif"\test'` and checking that `dev` round-trips;
    - the on-device `iif-probe-only-hostile-dev.json` receipt.

## Review Repairs (Generation 5 autoreview)

21. **[P2] Fenced DMA-BUF execution is disabled on the affected EdgeTPU driver.** See "Fenced DMA-BUF Execution on
    the Tensor G6 EdgeTPU". `nnapi_fenced_dmabuf_block_reason()` matches the device name `edgetpu` without regard to
    case. Both the `LiveExecutor` arm gate and `NnEdgeTpu::start()` enforce it, and `start()` checks it before any
    NNAPI call. The JSON reports `nnapi.fenced_dmabuf_policy`, `allow_edgetpu_dmabuf_fenced_probe`,
    `fenced_dmabuf_refusals` and `exec_start_calls`.

    `test_nnapi_edgetpu_dmabuf_fenced_guard` drives the shared `start()` path through a host-only `NnEdgeTpu` test
    seam with counting mock entry points:
    - `google-edgetpu` + `dmabuf` is refused with and without a dependency fd;
    - neither `exec_start_deps_` nor `event_from_fd_` is ever called;
    - AHB memory and the debug probe each dispatch exactly once.
22. **[P3] Sync-file status is checked before producer output is consumed.** `poll_sync_fd()` and `FdWaiter` both
    call `fs_tokloop::sync_fd_wait_handoff()`. It requires `poll(POLLIN)` without `POLLERR`/`POLLNVAL`, then
    `SYNC_IOC_FILE_INFO` with `status == 1`. `status < 0` is a fence error and `0` means unsignaled; both fail the hop.
    `struct sync_file_info` is 56 bytes on every ABI, so `_IOWR('>', 4, ...) = 0xc0383e04`; static_asserts check
    both the size and the encoding. `ENOTTY`/`EINVAL` (not a `sync_file`) fails every live handoff. It is accepted only
    in an explicit `SYNC_FD_MOCK_NON_SYNC_FILE` mode for pipe/eventfd stand-ins. On uid `shell` (SELinux `EACCES`)
    the check fails closed.

    Unit coverage: `test_sync_handoff_verdict` covers `-EIO`, `-ECANCELED`, 0, `POLLERR`/`POLLNVAL`, timeout and
    `ENOTTY`/`EINVAL` in kernel vs. mock mode, plus a real pipe.

    Live (root) coverage: `test_iif_errored_bridge_rejected` signals an AP IIF fence with `-EIO`. Its
    `FS_IIF_FENCE_BRIDGE_DMA` `sync_file` is readable (`poll` rc = 1, `revents = POLLIN`), but
    `SYNC_IOC_FILE_INFO.status = -5`, so the handoff is rejected (`fence_error_status`). The cleanly signaled bridge
    reports `status = 1` and is accepted. This shows that a readable `sync_file` alone would have passed a failed
    producer fence on this kernel.
23. **[P3] The NNAPI submission timer starts after dependency setup.** The `startComputeWithDependencies` timer now
    starts after `ANeuralNetworksEvent_createFromSyncFenceFd`. `nnapi_start_block_us_per_tok` and
    `dispatch_submit_us_per_tok` therefore time the same call in `sync_file_poll` and `r_iif`. Dependency-event
    creation moves to `nnapi_dep_event_create_us_per_tok` (live `r_iif`: 17.4 / 20.0 / 21.1 us per token).

    Mock check: a mock `event_from_fd` that sleeps 30 ms reports `dep_event_create_us` of about 30000 and
    `block_us` of about 0.2.
24. **[P3] Wrapped CTest cases use the configured emulator.** When `CMAKE_CROSSCOMPILING` and
    `CMAKE_CROSSCOMPILING_EMULATOR` are set, the emulator list is passed through to both wrappers:
    - '|'-joined as `-DEMULATOR=` to `tests/ctest_run_expect.cmake`, which prepends it to `CMD`;
    - one `--emulator-arg=<arg>` per element to `tests/token_loop_json_check.py`, which prepends it to every target
      it launches.

    Scratch configurations used `CMAKE_SYSTEM_NAME=Darwin`:
    - `"/usr/bin/env;--"`: 14/14 token-loop tests pass.
    - A logging emulator (`/bin/sh;log-emu.sh;--fs-marker`, which checks its marker argument) recorded 14 launches:
      3 CMake-wrapped, 4 Python-wrapped and 7 direct.
    - A rejecting emulator fails all 10 positive token-loop tests.

## Health Gate

- Kernel log (981 lines) and logcat over the session: no GPU, Vulkan, EdgeTPU or IIF error, fault, MMU, HWR or lockup
  lines. The only keyword hits are unrelated `servicemanager` VINTF and `hal_camera`/`hal_health` SELinux lines. The
  crash buffer was empty in both sessions (0 fatal signals).
- The NNAPI EdgeTPU HAL (`android.hardware.neuralnetworks@service-darwinn-aidl`) kept pids 9820 9829:
  - before the sweep;
  - before and after the `--nnapi-mem dmabuf` guard run;
  - at the end of both sessions.
- `/data/local/tmp/fs59g5` (bench + unit test) was removed at the end of each session, and `ls` reports it absent.
  Other `/data/local/tmp` entries that predate the session were left untouched. No bench or test process was left
  running.
- Each device session ran under one exclusive adb lock (`fcntl` `flock(LOCK_EX)` on `/tmp/kodiak-pixel11-adb.lock`).
  Session 1 covered the push, sweep, smoke, W8A16, negatives, DMA-BUF guard, probes, logs and cleanup. Session 2 ran
  the unit tests and the uid-shell smoke.

## Host & Audit Verification

| Check | Result |
| --- | --- |
| `ctest --output-on-failure` (host) | PASS, 56/56 |
| Cross-compiling emulator (scratch, `CMAKE_SYSTEM_NAME=Darwin`) | `CMAKE_CROSSCOMPILING_EMULATOR="/usr/bin/env;--"`: token-loop 14/14 PASS. Logging emulator: 14/14 launches through it. Rejecting emulator: all 10 positive token-loop tests fail |
| ASan + UBSan `ctest` (`halt_on_error=1`) | All 14 token-loop tests clean; 54/56 overall. The 2 failures (`test_c11_abi`, `test_freesched`) are a pre-existing UBSan enum load in `src/fs_topology.cpp:557`, which this PR does not touch |
| Negative CTest (scratch project, Generation 3) | Old `PASS_REGULAR_EXPRESSION "\"pass\":true"` passed a top-level `pass:false` run; exit-code and `ctest_run_expect` checks fail it |
| `-Wall -Wextra -Werror` compile matrix | PASS (6 configurations): `arm64-v8a` CMake builds with and without `libopenbuenos`; non-Android Linux `-fsyntax-only` (NDK clang, `__ANDROID__` undefined, Vulkan headers on) for the bench with and without `FREESCHED_HAVE_LIBOPENBUENOS` and for the unit test; macOS host |
| `tests/test_token_loop_riif.cpp` cross-compiled for `arm64-v8a`, run on device | PASS as uid 2000 (`adb shell`, with and without `TMPDIR`) and as root (live errored IIF bridge: `status = -5`, rejected; clean bridge: `status = 1`, accepted; raw IIF without bridge: `usable = 1`, errno 25) |
| `./scripts/clean-room-audit.sh` | PASS, 0 errors |
