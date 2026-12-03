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

## How This Packet Is Produced (no hand-copied numbers)

1. `scripts/token_loop_capture.py` holds one exclusive adb lock (`fcntl` `flock(LOCK_EX)`) for the whole session,
   pushes one bench binary and one unit-test binary, re-hashes the device binary before **every** run and writes each
   run's raw stdout plus `session.json` (argv, uid, exit code, expected exit code, device binary SHA-256, stdout
   SHA-256, HAL pids, kernel-log / crash-buffer deltas, `/dev/iif` open watch, cleanup).
2. `scripts/token_loop_receipt.py host-verify` records the host checks in `host-verification.json`.
3. `scripts/token_loop_receipt.py write` generates every measured key of `receipt.json` and every
   `GENERATED` block of this file from those files only.
4. `scripts/token_loop_receipt.py check` (CTest `token_loop_proof_receipt_reconciled`) fails on any stale value, any
   raw-file hash mismatch, more than one bench binary, an unexpected exit code, or a measured number in hand-written
   prose (here or in the `receipt.json` narrative keys).

Files: `receipt.json`, `session.json`, `host-verification.json`, `unit-test-device.txt` and the raw `--json` outputs
listed under "Supplementary Runs" plus `bench-L12-T64-d{512,1024,2048}.json`.

## Method

<!-- GENERATED:binary -->
- Bench binary SHA-256 `fb2ec747986855006a00f04ee534a288c1ccbc3e00290d703e185d179f44f31f` (host build tree, after streaming to device, before every one of the 15 runs and at the end of the session: 1 distinct value). Unit test SHA-256 `772f75d4ea167fd93304d8fa1301cfa240a04de56763c7ddaba3ba72762872eb`.
- Device: Pixel 11 Pro XL (`kodiak`, Tensor G6), Android 17, security patch 2026-06-05. Session 2026-12-03T21:05:24Z -> 2026-12-03T21:06:27Z under `fcntl.flock LOCK_EX` on `/tmp/kodiak-pixel11-adb.lock`.
<!-- /GENERATED:binary -->
<!-- GENERATED:repro -->
- Command (per `d`): `unset LD_LIBRARY_PATH; volcanic_tpu_token_loop_bench --live --tpu-backend nnapi --layers 12 --tokens 64 --warmup 4 --d <d> --min-cos 0.995 --require-iif --json`.
- Build/backend: `--tpu-backend nnapi` was explicitly requested (not an automatic fallback).
<!-- /GENERATED:repro -->
- Run as root: ODPM `energy_value` rails and `/dev/iif` are both `EACCES` for uid `shell` (the bench then runs `r_iif` without the IIF gate and reports `iif=none(EACCES)`). `LD_LIBRARY_PATH` stays unset so the APEX NNAPI and Vulkan linker namespaces resolve normally. No flash writes; only a session directory under `/data/local/tmp` was used and removed.
- Energy: ODPM `energy_value` deltas over the measured tokens (1 unit = 1 uJ, the default `--odpm-unit-j`); GPU, EdgeTPU and VSYS rails reported per token.
- Context switches: `/proc/self/status` `voluntary_ctxt_switches` deltas of the decode thread per token.
- Parity: cosine vs. `reference_token()`, an FP64 forward pass of the same weights with **unquantized float
  activations**. The reference is computed before the QUANT8 parameters are derived from it and skips both activation
  quantization steps (`A[l]` quantize, `Y[l]` requantize). The `cos >= 0.995` gate is therefore an end-to-end
  agreement check against the float-activation baseline that *includes* the intended INT8 activation quantization
  error; it does not by itself validate the QUANT8 implementation bit-for-bit. The cross-arm check does that part:
  `arms_max_abs_diff` (see "Sweep Facts") compares the quantized outputs of `host_staged`, `sync_file_poll` and
  `r_iif`.

## Results (L = 12 blocks, T = 64 measured tokens, 4 warmup tokens)

Values are the exact raw JSON numbers (energy in J/token).

<!-- GENERATED:results -->
| d | arm | tok/s | ms/tok p50 | ms/tok p99 | vol. ctx-sw/tok | userspace polls/tok | cross-thread wakeups/tok | host copies/tok | IIF fences/tok | imported sync_files/tok | NNAPI event checks/tok | cos | GPU J/tok | EdgeTPU J/tok | VSYS J/tok |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | `host_staged` | 35.836515 | 27.105234 | 31.398323 | 25.0 | 0.0 | 0.0 | 24.0 | 0.0 | 0.0 | 0.0 | 0.999396411 | 0.00159664062 | 0.0012251875 | 0.0985305156 |
| 512 | `sync_file_poll` | 54.141145 | 18.205156 | 23.856911 | 49.25 | 24.0 | 24.0 | 0.0 | 0.0 | 0.0 | 12.0 | 0.999396411 | 0.00124029687 | 0.000952828125 | 0.0677761094 |
| 512 | `r_iif` | 58.611783 | 16.8269 | 21.870313 | 20.0156 | 0.0 | 0.0 | 0.0 | 1.0 | 13.0 | 12.0 | 0.999396411 | 0.00121465625 | 0.000871796875 | 0.0663350469 |
| 1024 | `host_staged` | 28.359828 | 34.827942 | 38.235884 | 25.6719 | 0.0 | 0.0 | 24.0 | 0.0 | 0.0 | 0.0 | 0.999312121 | 0.00338285938 | 0.00164679687 | 0.130207 |
| 1024 | `sync_file_poll` | 41.268134 | 23.807188 | 29.062812 | 49.0625 | 24.0 | 24.0 | 0.0 | 0.0 | 0.0 | 12.0 | 0.999312121 | 0.003043875 | 0.00130325 | 0.0966846406 |
| 1024 | `r_iif` | 45.935961 | 21.514245 | 23.655927 | 22.8281 | 0.0 | 0.0 | 0.0 | 1.0 | 13.0 | 12.0 | 0.999312121 | 0.00297748438 | 0.0011860625 | 0.0898268281 |
| 2048 | `host_staged` | 10.414986 | 96.65454 | 104.009962 | 26.5 | 0.0 | 0.0 | 24.0 | 0.0 | 0.0 | 0.0 | 0.999263834 | 0.0184791719 | 0.0047201875 | 0.383364578 |
| 2048 | `sync_file_poll` | 11.814602 | 83.913394 | 92.746483 | 46.2188 | 24.0 | 24.0 | 0.0 | 0.0 | 0.0 | 12.0 | 0.999263834 | 0.0181521094 | 0.00424801562 | 0.347397156 |
| 2048 | `r_iif` | 12.998065 | 76.292228 | 87.532202 | 43.3906 | 0.0 | 0.0 | 0.0 | 1.0 | 13.0 | 12.0 | 0.999263834 | 0.0174823594 | 0.00392710937 | 0.320816062 |
<!-- /GENERATED:results -->

Synchronization timing (us/token; the same interval definitions in every arm, see "Timing Fields" below):

<!-- GENERATED:timing -->
| d | arm | `host_wait_us_per_tok` | `dispatch_submit_us_per_tok` | `nnapi_start_block_us_per_tok` | `nnapi_dep_event_create_us_per_tok` | `pipelined_chain_us_per_tok` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 512 | `host_staged` | 11520.845 | 737.408 | 0.0 | 0.0 | null |
| 512 | `sync_file_poll` | 8063.968 | 9825.837 | 8754.838 | 0.0 | null |
| 512 | `r_iif` | 2988.76 | 13536.048 | 6486.848 | 15.782 | 16521.916 |
| 1024 | `host_staged` | 16057.188 | 692.925 | 0.0 | 0.0 | null |
| 1024 | `sync_file_poll` | 13390.64 | 10225.906 | 9141.518 | 0.0 | null |
| 1024 | `r_iif` | 6312.484 | 14836.437 | 6962.591 | 17.963 | 21152.228 |
| 2048 | `host_staged` | 66765.711 | 1197.421 | 0.0 | 0.0 | null |
| 2048 | `sync_file_poll` | 69841.717 | 14114.78 | 12993.893 | 0.0 | null |
| 2048 | `r_iif` | 59397.255 | 16703.819 | 9297.476 | 21.045 | 76084.635 |
<!-- /GENERATED:timing -->

### Sweep Facts

<!-- GENERATED:sweep_facts -->
- d = 512: top-level `pass` = true, `arms_max_abs_diff` = 0, `hot_loop_map_count` = 0, `hot_loop_unmap_count` = 0, `total_submissions` = `completed_drains` = 3536 / 3536, IIF `kernel` (`gpu_gate` = true, `bridge_dma_ok` = true, `requirement_met` = true), ownership barriers recorded = 96 (`foreign_ext`), `executor_state.failure_recoveries` = 0.
- d = 1024: top-level `pass` = true, `arms_max_abs_diff` = 0, `hot_loop_map_count` = 0, `hot_loop_unmap_count` = 0, `total_submissions` = `completed_drains` = 3536 / 3536, IIF `kernel` (`gpu_gate` = true, `bridge_dma_ok` = true, `requirement_met` = true), ownership barriers recorded = 96 (`foreign_ext`), `executor_state.failure_recoveries` = 0.
- d = 2048: top-level `pass` = true, `arms_max_abs_diff` = 0, `hot_loop_map_count` = 0, `hot_loop_unmap_count` = 0, `total_submissions` = `completed_drains` = 3536 / 3536, IIF `kernel` (`gpu_gate` = true, `bridge_dma_ok` = true, `requirement_met` = true), ownership barriers recorded = 96 (`foreign_ext`), `executor_state.failure_recoveries` = 0.
<!-- /GENERATED:sweep_facts -->

### Derived Comparisons (computed from the table above)

<!-- GENERATED:observations -->
- d = 512: `r_iif` / `host_staged` throughput = 1.64x, `r_iif` / `sync_file_poll` = 1.08x; `r_iif` VSYS J/tok vs. `host_staged` = -32.7%; host wait `r_iif` 3.0 ms vs. `sync_file_poll` 8.1 ms per token.
- d = 1024: `r_iif` / `host_staged` throughput = 1.62x, `r_iif` / `sync_file_poll` = 1.11x; `r_iif` VSYS J/tok vs. `host_staged` = -31.0%; host wait `r_iif` 6.3 ms vs. `sync_file_poll` 13.4 ms per token.
- d = 2048: `r_iif` / `host_staged` throughput = 1.25x, `r_iif` / `sync_file_poll` = 1.10x; `r_iif` VSYS J/tok vs. `host_staged` = -16.3%; host wait `r_iif` 59.4 ms vs. `sync_file_poll` 69.8 ms per token.
<!-- /GENERATED:observations -->

`r_iif` keeps its decode thread out of userspace fence polls between layers, while `sync_file_poll` pays one waiter
`poll()` plus one cross-thread wakeup per hop (each one also verifies `SYNC_IOC_FILE_INFO.status == 1` before the
consumer touches the buffer). Most of the remaining `r_iif` dispatch time is
`ANeuralNetworksExecution_startComputeWithDependencies` blocking inside the NNAPI runtime
(`nnapi_start_block_us_per_tok`); that runtime-side blocking also explains why `r_iif` still shows voluntary context
switches although the bench never polls between layers, and it is the remaining headroom for this arm.

## IOVA Observation Scope

The live NNAPI path shares the QUANT8 GPU <-> EdgeTPU tensors as `AHardwareBuffer` BLOBs
(`nnapi.shared_mem = "ahb_blob_gpu_data_buffer"`), so the JSON reports
`iova_pool.iova_observation_scope = "vulkan_pool_only_nnapi_ahb_external"`:

- `hot_loop_map_count == 0` / `hot_loop_unmap_count == 0` prove zero hot-loop maps/unmaps on the `fs_iova_pool`
  (Vulkan-imported) buffers only.
- The four QUANT8 `AHardwareBuffer`s are allocated and registered once with
  `ANeuralNetworksMemory_createFromAHardwareBuffer` before hot-loop entry
  (`nnapi_ahb_memories_registered_before_hot_loop`); `ahb_hot_loop_allocs` counts the
  `AHardwareBuffer_allocate` calls made while the arms ran. Driver-internal gralloc/NNAPI mappings of those buffers
  are outside userspace pool observation and are not covered by the map counters.
- Pool submissions/drains are recorded only on slots a device actually touches: the GPU's FP32 `mid(l)` (GEMV) and
  `out(l)` (dequant of `Y`) writes. No EdgeTPU submission is attributed to an FP32 slot (Generation 3 recorded the
  EdgeTPU against the FP32 `out` slot, which NNAPI never writes). Every sweep run reports
  `total_submissions == completed_drains` (values: "Sweep Facts").
- In `dmabuf_fd` mode (`iova_observation_scope = "full_pool_dmabuf"`) the QUANT8 tensors are pool slots and the
  EdgeTPU submissions/drains are recorded on the actual `qmid` / `qout` slots. The `host_staged` bridge tensors are
  isolated `AHardwareBuffer`s in every mode (`nnapi.host_staged_mem = "isolated_ahb_blob"`) and are never pool slots.
- On the `libopenbuenos` backend (`iova_observation_scope = "vulkan_pool_only_openbuenos_weights_external"`), every
  layer's packed weight cache is pre-warmed via `ob_gemm_matmul_f32_w8a16_dmabuf` before
  `fs_iova_pool_enter_hot_loop()` (`ob_prewarmed_layers = L`), while internal `libopenbuenos` weight buffers stay
  outside `fs_iova_pool` observation.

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

Hardware EdgeTPU execution time is `tpu_hw_us_per_tok` only when the backend measured it (libopenbuenos).
Fenced NNAPI and synchronous NNAPI leave that field null. The synchronous `ANeuralNetworksExecution_compute` host
call is `nnapi_sync_call_us_per_tok`, and that field is null on fenced arms.

## W8A16 Path (`--tpu-backend cpu`, L = 12, T = 16, d = 512)

Only the GPU -> CPU hop has an asynchronous producer fence: both fenced arms report `fence_handoffs_per_tok = L` and
`synchronous_cpu_hops_per_tok = L`, and every arm counts its 2L host copies per token. `sync_file_poll` waits on each
real sync_file (`g2t != -1`) on the `FdWaiter` thread: L cross-thread wakeups per token on both the CPU backend and
the synchronous `libopenbuenos` W8A16 backend (which reports `synchronous_tpu_hops_per_tok = L` and
`fence_handoffs_per_tok = L`). `r_iif` keeps inline waits and skips `poll` when the exported Vulkan SYNC_FD is already
signaled (`g2t == -1`). Raw file `w8a16-cpu-tpu-L12-T16-d512.json`:

<!-- GENERATED:w8a16 -->
| arm | tok/s | fence handoffs/tok | synchronous CPU hops/tok | polls/tok | wakeups/tok | SYNC_FD exports/tok | IIF fences/tok | host copies/tok | cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `host_staged` | 21.572819 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 24.0 | 0.999999876 |
| `sync_file_poll` | 24.473524 | 12.0 | 12.0 | 12.0 | 12.0 | 12.0 | 0.0 | 24.0 | 0.999999876 |
| `r_iif` | 24.810452 | 12.0 | 12.0 | 24.0 | 0.0 | 12.0 | 12.0 | 24.0 | 0.999999876 |
<!-- /GENERATED:w8a16 -->

## Supplementary Runs

Every row is generated from the raw file and `session.json`; the expectation for each file is in
`receipt.json` (`supplementary_runs[].expected`).

<!-- GENERATED:supplementary -->
| file | uid | exit (expected) | top-level pass | arms (ran / pass / skip) | key observation |
| --- | --- | --- | --- | --- | --- |
| `smoke-L4-T8-d512.json` | root | 0 (0) | true | `host_staged` ran/pass, `sync_file_poll` ran/pass, `r_iif` ran/pass | iif `kernel` / `ap_signaled_gate_imported_into_gpu_queue`, requirement_met true, dev_open_calls 2, exec_start_calls 80, recoveries 0, tainted false |
| `w8a16-cpu-tpu-L12-T16-d512.json` | root | 0 (0) | true | `host_staged` ran/pass, `sync_file_poll` ran/pass, `r_iif` ran/pass | iif `kernel` / `cpu_proxy`, requirement_met true, dev_open_calls 2, exec_start_calls 0, recoveries 0, tainted false |
| `neg-swfallback-require-iif-L4-T8-d512.json` | root | 1 (1) | false | `host_staged` skip: not_selected, `sync_file_poll` skip: not_selected, `r_iif` ran/pass | iif `sw_emulated` / `sw_emulated`, requirement_met false, dev_open_calls 1, exec_start_calls 40, recoveries 0, tainted false |
| `nobridge-ungated-L4-T8-d512.json` | root | 0 (0) | true | `host_staged` ran/pass, `sync_file_poll` ran/pass, `r_iif` ran/pass | iif `kernel` / `ungated_nnapi_sync_fence_chain_bridge_unavailable`, requirement_met false, dev_open_calls 2, exec_start_calls 80, recoveries 0, tainted false |
| `neg-nobridge-require-iif-L4-T8-d512.json` | root | 1 (1) | false | `host_staged` ran/pass, `sync_file_poll` ran/pass, `r_iif` ran/pass | iif `kernel` / `ungated_nnapi_sync_fence_chain_bridge_unavailable`, requirement_met false, dev_open_calls 2, exec_start_calls 80, recoveries 0, tainted false |
| `edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json` | root | 0 (0) | true | `host_staged` ran/pass, `sync_file_poll` skip: nnapi_fenced_dmabuf_unavailable_on_edgetpu, `r_iif` skip: nnapi_fenced_dmabuf_unavailable_on_edgetpu | iif `kernel` / `ap_signaled_gate_imported_into_gpu_queue`, requirement_met false, dev_open_calls 2, exec_start_calls 0, recoveries 0, tainted false |
| `iif-probe-only.json` | root | 0 (0) | - | - | dev "/dev/iif", usable true, bridge_dma_ok true, reason "ok"; inotify /dev/iif open events 1 |
| `iif-probe-only-hostile-dev.json` | shell | 0 (0) | - | - | dev "/tmp/iif\"\\test", usable false, bridge_dma_ok false, reason "ENOENT" |
| `smoke-shell-uid-L4-T8-d512.json` | shell | 0 (0) | true | `host_staged` ran/pass, `sync_file_poll` ran/pass, `r_iif` ran/pass | iif `none` / `none`, requirement_met false, dev_open_calls 1, exec_start_calls 80, recoveries 0, tainted false |
| `mock-root-L4-T8-d512.json` | root | 0 (0) | true | `host_staged` ran/pass, `sync_file_poll` ran/pass, `r_iif` ran/pass | iif `sw_emulated` / `sw_emulated`, requirement_met true, dev_open_calls 0, exec_start_calls 0, recoveries 0, tainted false; inotify /dev/iif open events 0 |
| `mock-root-fault-recovery-L4-T8-d512.json` | root | 1 (1) | false | `host_staged` skip: not_selected, `sync_file_poll` skip: error, `r_iif` ran/pass | iif `sw_emulated` / `sw_emulated`, requirement_met true, dev_open_calls 0, exec_start_calls 0, recoveries 1, tainted false; inotify /dev/iif open events 0 |
| `mock-root-fault-tainted-L4-T8-d512.json` | root | 1 (1) | false | `host_staged` skip: not_selected, `sync_file_poll` skip: error, `r_iif` skip: executor_tainted | iif `sw_emulated` / `sw_emulated`, requirement_met false, dev_open_calls 0, exec_start_calls 0, recoveries 1, tainted true; inotify /dev/iif open events 0 |
<!-- /GENERATED:supplementary -->

## Open Issue: Intermittent `r_iif` Parity Failure (not fixed by this PR)

The receipt session above passed every run. An earlier full capture session on this branch (Generation 6; the
Generation 7 changes do not touch the live NNAPI path) had one unexpected exit: in its d = 1024 sweep run the `r_iif`
arm completed every token without an error (no failed hop, nothing to recover) but failed the parity gate, while
`host_staged` and `sync_file_poll` in the same process passed with their usual cosine. That raw output and its session
manifest are kept, hash-verified, under `observed-failures/` and summarized here (generated):

<!-- GENERATED:observed_failures -->
- `observed-failures/session3-r_iif-d1024/bench-L12-T64-d1024.json` (session 2026-12-03T03:31:36Z, archived bench SHA-256 `47393eab7f61a72e08dfd0c9fcc7e64694931d3655136525764b60f54b6608ca`, exit 1, expected 0; unexpected exits in that session: `bench-L12-T64-d1024.json`): `host_staged` pass = true, cos = 0.999312121, cos_min_tok = 0.999042695, max_abs_err = 0.165879; `sync_file_poll` pass = true, cos = 0.999312121, cos_min_tok = 0.999042695, max_abs_err = 0.165879; `r_iif` pass = false, cos = 0.923857635, cos_min_tok = 0.6395106, max_abs_err = 3.60791; `executor_state` = {"tainted": false, "taint_reason": "", "failure_recoveries": 0, "submissions_retired_after_drain": 0, "ledger_inflight_at_exit": 0, "pool_inflight_slots_at_exit": 0}.
<!-- /GENERATED:observed_failures -->

A follow-up loop of the same binary (d = 1024 and d = 512 sweep runs, back to back, outside this packet) did not
reproduce it. The Generation 6 changes do not touch the `r_iif` chain's synchronization (the ledger only records the
same pool submissions; recovery runs only after a failed arm), so this looks like a rare pre-existing data race in the
NNAPI fence chain or its cache maintenance, e.g. a consumer reading a tensor before the producer's writes are visible.
It needs its own root-cause investigation; the parity gate does catch it (the run exits non-zero).

## Failure Recovery Between Arms (Generation 6)

All arms share one executor and its buffers. Every `fs_iova_pool` submission is recorded in an executor ledger until
its fence retires. When an arm fails, `Executor::recover_after_failure()`:

1. proves every engine idle: `vkDeviceWaitIdle` must return `VK_SUCCESS` (live), any active `libopenbuenos` context
   must drain all in-flight handles (`ob_graph_wait_all == OB_OK`), every started NNAPI hop must have
   been waited (`ANeuralNetworksEvent_wait`) and released, and no IIF fence may still be open (an unsignaled imported
   gate is intentionally leaked, which also fails here);
2. only then retires the ledger's leftover submissions, and requires every pool slot to be IDLE again (no INFLIGHT or
   CANCELED_DRAINING slot).

If either step fails the executor is **tainted**: `run_arm()` skips every later arm (`skip_reason =
executor_tainted`) before `run_token()` uploads its embedding into `SLOT_X` or touches any other buffer. A successful
arm that would leave a submission in flight is failed and recovered the same way. The JSON reports `executor_state`
and, per failed arm, `recovery = drained_retired | tainted`.

The mock test seam `--fault-inject-gpu-fence ARM:CALL:LAYER` fails a stage with its GPU slot left INFLIGHT, the shape
of the live bug where a rejected GPU fence short-circuited the slot retire and the next arm hit
`pool submit(chain) rejected`; `--fault-inject-quiesce-fail` makes the drain unable to prove the device idle. Both are
rejected with `--live` (exit 2). On the device, as root:

<!-- GENERATED:recovery -->
- `mock-root-fault-recovery-L4-T8-d512.json` (exit 1): `sync_file_poll` not run (error), recovery = `drained_retired`; `r_iif` ran, pass = true; `executor_state` = {"tainted": false, "taint_reason": "", "failure_recoveries": 1, "submissions_retired_after_drain": 1, "ledger_inflight_at_exit": 0, "pool_inflight_slots_at_exit": 0}.
- `mock-root-fault-tainted-L4-T8-d512.json` (exit 1): `sync_file_poll` not run (error), recovery = `tainted`; `r_iif` not run (executor_tainted); `executor_state` = {"tainted": true, "taint_reason": "engines not proven idle: injected quiesce failure (device idle cannot be proven)", "failure_recoveries": 1, "submissions_retired_after_drain": 0, "ledger_inflight_at_exit": 1, "pool_inflight_slots_at_exit": 1}.
<!-- /GENERATED:recovery -->

## `--mock` Never Touches the Kernel IIF Driver (Generation 6)

`iif_probe()` runs only for `--live` and `--iif-probe-only`; `--mock` reports a probe that was not run
(`probe.probed = false`, `reason = not_probed_mock`) and uses only the software fence backend. Every `open(2)` of the
IIF node is counted (`iif.dev_open_calls`). Independently, the capture script ran an `inotifyd` open watch on
`/dev/iif` around the root `--mock` runs and around the `--iif-probe-only` positive control:

<!-- GENERATED:mock_iif -->
- `iif-probe-only.json`: 1 open event(s) (expected nonzero)
- `mock-root-L4-T8-d512.json`: 0 open event(s) (expected zero)
- `mock-root-fault-recovery-L4-T8-d512.json`: 0 open event(s) (expected zero)
- `mock-root-fault-tainted-L4-T8-d512.json`: 0 open event(s) (expected zero)
- `mock-root-L4-T8-d512.json`: `iif.backend` = "sw_emulated", `dev_open_calls` = 0, `probe.probed` = false, `probe.reason` = "not_probed_mock"; live sweep runs report `dev_open_calls` = 2 (probe + kept device fd).
<!-- /GENERATED:mock_iif -->

## Strict Numeric Options (Generation 6)

Every numeric option is parsed by `fs_tokloop::parse_strict_*`: the whole argument must parse (no leading whitespace,
no trailing bytes, so a U+2212 minus in `--odpm-unit-j` no longer truncates to `1`), `ERANGE`, NaN and Inf are
rejected, unsigned values reject a sign, counts are decimal, `--odpm-unit-j` must be finite and > 0 and `--min-cos`
finite in (0, 1]. Any malformed value exits 2 before anything is measured. The bench no longer calls
`atoi`/`atof`/`atol`.

## On-Device Unit Test (`unit-test-device.txt`)

<!-- GENERATED:unit -->
- uid shell (adb shell), TMPDIR unset: exit 0, all checks passed = true
- uid shell, TMPDIR=<session dir>: exit 0, all checks passed = true
- uid 0 (su): exit 0, all checks passed = true
<!-- /GENERATED:unit -->

## Fenced DMA-BUF Execution on the Tensor G6 EdgeTPU (refused before dispatch)

History (Generation 4 session, pre-final candidate binary, not a receipt): a `--nnapi-mem dmabuf` run selected
`shared_mem = dmabuf_fd`. `host_staged` passed. The first fenced EdgeTPU hop then crashed the vendor NNAPI HAL
(`android.hardware.neuralnetworks@service-darwinn-aidl`, `SIGSEGV`, null read inside the vendor HAL library),
`startComputeWithDependencies` returned `OP_FAILED`, and `init` restarted the HAL. Retiring the crashed hop's pool
slots afterwards cannot undo a crash of a system-wide service.

Generation 5 therefore refuses the combination **EdgeTPU device x `dmabuf_fd` memory x fenced execution before any
dispatch**. Both `--nnapi-mem dmabuf` and the automatic AHB -> `dmabuf_fd` fallback reach the same guard. The pool
DMA-BUFs are then imported for the GPU only: no `ANeuralNetworksMemory_createFromFd` and no zero-copy executions are
bound. `sync_file_poll` and `r_iif` are skipped with `nnapi_fenced_dmabuf_unavailable_on_edgetpu`, and
`NnEdgeTpu::start()` refuses before creating an event or calling `startComputeWithDependencies`.
`--allow-edgetpu-dmabuf-fenced-probe` (debug only) restores the old dispatch. It was not run. The current receipt is
`edgetpu-dmabuf-fenced-blocked-L4-T8-d512.json` ("Supplementary Runs"; HAL pids under "Health Gate").

Completed QUANT8 slot drains in `dmabuf_fd` mode remain unverified on silicon.

## Live-Silicon Fixes Made During This Run

1. **Zero-copy tensors must never be CPU-accessed.** With all three arms in one process,
   `sync_file_poll` and `r_iif` failed the parity gate by a wide margin whenever
   `host_staged` ran first; each zero-copy arm alone passed. A CPU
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
   `vk_shared_tensor_ownership` (queue family and recorded barriers per size: "Sweep Facts").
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
    `sync_file_poll` 24 polls + 24 `sync_file` exports/token. *(Generation 4: 12 polls + 12 exports, see item 18;
    current values: "W8A16 Path".)*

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
12. **Cross-thread wakeup accounting.** `userspace_wakeups` counts only wakeups delivered by another thread.
    Inline `poll()`/waits on the submitting thread (the CPU-proxy IIF handoff and the mock fence round trip) count
    only in `userspace_fence_polls`. Generation 3 left W8A16 `sync_file_poll` on inline `poll` (0 wakeups). Generation 8
    routes that arm's real sync_files through `FdWaiter` (see item 38); the NNAPI `sync_file_poll` arm still reports
    2L wakeups/token.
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
    `adb shell` (uid `shell`) with and without `TMPDIR`.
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
    polls + 12 exports/token. `r_iif`: 12 kernel IIF fences + 24 inline polls/token (current values: "W8A16 Path").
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
    creation moves to `nnapi_dep_event_create_us_per_tok` (live values: "Synchronization timing").

    Mock check: a mock `event_from_fd` that sleeps 30 ms reports `dep_event_create_us` of about 30 ms and
    a `block_us` far below it.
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

## Review Repairs (Generation 6 autoreview)

25. **[P2] Drain failed GPU work before running the next arm.** See "Failure Recovery Between Arms". Every
    early-return path of `host_staged`, `sync_file_poll` and `r_iif` (NNAPI and W8A16/CPU) leaves its unretired
    submissions in the ledger, so recovery covers them without per-path cleanup; `quiesce()` also fails closed on any
    NNAPI hop that was never released or IIF fence that is still open. CTest `volcanic_tpu_token_loop_bench_failure_recovery`.
26. **[P3] Keep mock runs out of the kernel IIF driver.** See "`--mock` Never Touches the Kernel IIF Driver". Unit test
    `test_iif_probe_not_run`; CTest `volcanic_tpu_token_loop_bench_mock_never_opens_iif`.
27. **[P3] Validate the ODPM energy conversion factor.** See "Strict Numeric Options". Unit test
    `test_strict_cli_parsing`; CTest `volcanic_tpu_token_loop_bench_strict_args_exit2` (exact exit code 2) and the
    `..._rejects_odpm_unicode_minus` / `_odpm_zero` / `_odpm_nan` / `_layers_trailing` cases.
28. **[P3] Reconcile the receipt with its raw results.** See "How This Packet Is Produced". The supplementary W8A16
    summary that disagreed with its raw file was hand-copied from a different run; every receipt and PROOF.md value is
    now generated from the checked-in raw files and verified in CTest.

## Review Repairs (Generation 7 autoreview)

29. **[P2] Drain `libopenbuenos` before reusing shared tensor slots.** `LiveExecutor::quiesce()` calls
    `ob_graph_wait_all(ob_, 0u)` whenever an `ob_` context is active; any non-`OB_OK` return fails the drain and taints
    the executor before `recover_after_failure()` can retire in-flight pool slots.
30. **[P2] Require a newly created directory before recursive device cleanup.** `scripts/token_loop_capture.py`
    normalizes `--device-dir` with `posixpath.normpath`, requires a single safe child under `/data/local/tmp`, creates
    it with exclusive `mkdir --` (without `-p`), and enables `rm -rf --` cleanup only after `mkdir` exits 0.
31. **[P3] Fail health capture when device logs cannot be read.** `Device.text()` checks command exit codes by default;
    pre- and post-session `dmesg` and `logcat -b crash -d` snapshot failures abort capture, and `session.json` records
    both exit codes (verified by `token_loop_receipt.py check`).
32. **[P3] Fail capture when an on-device unit test exits unsuccessfully.** `session.json` records each on-device unit
    test's exit code and pass banner, `overall_ok` and the process exit code require every unit test to pass, and
    `token_loop_receipt.py check` reconciles them with `unit-test-device.txt`.
33. **[P3] Require raw output for each recorded unexpected exit.** `scripts/token_loop_receipt.py` requires every
    archived `observed-failures/` manifest entry with an unexpected exit (or failed pass state) to have its raw file on
    disk matching `stdout_sha256` in both `write` and `check`, while successful runs remain manifest-only. Unit-tested
    in CTest `token_loop_proof_scripts_unit`.

## Review Repairs (Generation 8 autoreview)

34. **[P2] Faults fail the proof health gate.** `new_kernel_faults`, `new_crash_entries` and `hal_pids_unchanged`
    (zero HAL restarts, including the DMA-BUF guard window) are part of capture `overall_ok` and of
    `token_loop_receipt.py check`. SELinux denials stay classified, but a subsystem or generic kernel fault line
    fails the session.
35. **[P3] Mock fence waits do not ioctl.** `SYNC_FD_MOCK_NON_SYNC_FILE` is poll readiness only. Real kernel
    sync_files always run `SYNC_IOC_FILE_INFO` and require `status == 1`. The mode is explicit, so Android shell
    `EACCES` on a mock pipe is not treated as a failed handoff. `test_token_loop_riif` covers both.
36. **[P3] Negative proofs are checked structurally.** `write` and `check` parse each negative run. A `--require-iif`
    rejection must be an arm that itself passed with `requirement_met = false`. The `--nnapi-mem dmabuf` guard must
    pass `host_staged` and skip both fenced arms with `nnapi_fenced_dmabuf_unavailable_on_edgetpu`.
37. **[P3] Validate, then replace.** `write` checks hashes, exit codes, unit tests, the health gate and those
    negative-run reasons before it opens `receipt.json` or `PROOF.md`, and it publishes both through a temp file
    and `os.replace`.
38. **[P3] W8A16 `sync_file_poll` uses `FdWaiter`.** `g2t != -1` and a libopenbuenos `t2g != -1` are waited on the
    waiter thread (L wakeups/tok on `--tpu-backend cpu`, 2L on libopenbuenos). The W8A16 `r_iif` arm skips
    `poll_sync_fd_timed` when `vkGetSemaphoreFdKHR` reports an already-signaled fence (`g2t == -1`).
39. **[P2] An imported IIF gate is released before any idle wait.** If signaling that gate fails, recovery does not
    call `vkQueueWaitIdle` or `vkDeviceWaitIdle`. It uses a bounded `vkWaitForFences`, taints the executor, and
    leaves in-flight slots unretired. Shutdown skips the unbounded wait in that state.
40. **[P3] A failed SYNC_FD export replaces the binary semaphore.** After `vkQueueSubmit` signals it and
    `vkGetSemaphoreFdKHR` fails, the semaphore is destroyed and recreated once `vkDeviceWaitIdle` succeeds. A failed
    drain or recreate taints the executor so a later arm cannot signal it again.
41. **[P3] NNAPI host time is not hardware time.** `tpu_hw_us_per_tok` is null unless hardware EdgeTPU execution was
    measured. Synchronous `ANeuralNetworksExecution_compute` is `nnapi_sync_call_us_per_tok` and is null on fenced arms.
42. **[P3] Host-verify finds the NDK clang for this machine.** `darwin-arm64`, `darwin-x86_64` and `linux-x86_64`
    (and any other prebuilt directory that contains `clang++`) are probed. `--ndk-cxx` overrides the probe.

## Review Repairs (Generation 9 autoreview)

43. **[P2] Staged capture preserves previous outputs until the session passes.** `scripts/token_loop_capture.py`
    writes every run output, unit transcript and `session.json` into a fresh sibling staging directory (or
    `--staging-dir` outside `--out`), and publishes into `--out` via backup + `os.replace` (with `session.json`
    last) only after `overall_ok` is true. Failed captures leave pre-existing `--out` untouched and retain the
    staging directory for investigation.
44. **[P3] Timestamped crash-buffer cursor survives ring-buffer rollover.** Capture reads the device wall-clock
    timestamp before the session and queries `logcat -b crash -T <start_ts> -d` before and after (stripping
    `--------- beginning of ...` headers), so new crash entries are detected even if the ring buffer rolls over.
    `token_loop_receipt.py check` requires `cursor_mode = "logcat_T"`, a valid timestamp and exit code 0.
45. **[P3] HAL PID snapshots require valid non-empty numeric PIDs.** Capture records `pidof` exit codes alongside all
    four snapshots, and both `token_loop_capture.py` and `token_loop_receipt.py check` require exit code 0 and a
    non-empty list of positive integer PIDs for every snapshot (empty strings never pass as unchanged).
46. **[P3] Host-verify validates both arm64 CMake configurations.** `verify_arm64_matrix` requires distinct build
    directories, parses each `CMakeCache.txt` (repo root, Android `arm64-v8a`, NDK, opposite `libopenbuenos`
    settings), runs `cmake --build` on both targets, checks ELF64 AArch64 headers and requires distinct bench hashes.
47. **[P2] NNAPI and Vulkan fence timeout recovery stays bounded.** Timeout verdicts from `vkWaitForFences`
    (`VK_TIMEOUT`), `wait_on_waiter` and `poll_sync_fd_timed` taint the executor immediately, skip unbounded
    `ANeuralNetworksEvent_wait`, `vkQueueWaitIdle` and `vkDeviceWaitIdle`, and keep unproven slots and NNAPI
    objects quarantined. Covered by `--fault-inject-fence-timeout` in CTest and `test_nnapi_timeout_recovery_bounded`.
48. **[P2] NNAPI completion polling is counted once in `host_wait_us`.** In live NNAPI `sync_file_poll`, the
    `check_done` / `wait_done` timer now starts after `wait_on_waiter()` returns so the TPU completion poll is not
    double-counted.

## Review Repairs (Generation 10 autoreview)

49. **[P2] Privileged capture runs only from a root-controlled directory.** `scripts/token_loop_capture.py` pushes
    into an exclusive shell staging directory, copies the binaries into an exclusive root-owned private directory
    under `/data/local/freesched-root-capture/<run-id>` (no `-p`), immediately removes the shell push-staging
    directory, verifies SHA-256 as root before execution, and runs every `su` bench, unit test and `inotifyd` watch
    exclusively from that root directory. Unprivileged `shell` runs execute from a root-owned read-execute directory
    copied from the verified root binaries.
50. **[P2] Staged captures run full receipt validation before publish.** Before replacing `--out`, capture invokes
    `token_loop_receipt.validate_staged_capture()` on the staging directory (hashes, health gate, unit tests, IIF
    open watches, positive and negative structured outcomes) and publishes only when validation returns zero errors.
51. **[P3] Archived failures without valid JSON are preserved.** The `observed-failures/` loader verifies the raw
    file's SHA-256 first and handles empty or partial non-JSON stdout gracefully (`json_parsed = false`, exit code,
    byte count and parse error) instead of failing `write` or `check`.
52. **[P3] Host-verify proves ASan and UBSan instrumentation.** `verify_asan_ubsan_build_dir()` requires
    `--asan-build` to be distinct from `--host-build`, checks `CMakeCache.txt` for both `address` and `undefined`
    sanitizer flags, and inspects the compiled test binaries for both ASan and UBSan runtime symbols before recording
    an ASan + UBSan pass.
53. **[P2] Synchronous `libopenbuenos` TPU completion is not counted as a fenced handoff.** Because
    `ob_gemm_matmul_f32_w8a16_dmabuf()` waits synchronously before returning, the `libopenbuenos` W8A16 path no
    longer exports or polls a DMA-BUF fence (or creates a no-op proxy IIF) after it; both fenced arms report
    `synchronous_tpu_hops_per_tok = L` and `fence_handoffs_per_tok = L` (GPU -> TPU only).
54. **[P2] `libopenbuenos` weight caches are pre-warmed before hot-loop entry.** `init_ob()` runs one
    `ob_gemm_matmul_f32_w8a16_dmabuf()` pass across all L layers before `fs_iova_pool_enter_hot_loop()` (even when
    `--warmup` is zero), records `ob_prewarmed_layers`, and reports
    `iova_observation_scope = "vulkan_pool_only_openbuenos_weights_external"`.

## Review Repairs (Generation 12 autoreview)

55. **[P2] Keep privileged file operations out of shell-writable directories.** `scripts/token_loop_capture.py`
    creates an exclusive root-owned session directory under `/data/local/freesched-root-capture/<run-id>` (traversal-only
    for `shell`) with a private root execution subdirectory, a root-owned read-execute `shell-exec` subdirectory and a
    `shell`-owned `shell-tmp` subdirectory. Binaries are streamed from the host over stdin (`base64 -d`) directly into
    the root directory and verified by SHA-256; `su` never reads, writes, `chmod`s or `chown`s inside
    `/data/local/tmp`.
56. **[P2] Require the GPU-NNAPI EdgeTPU path in the proof sweep.** The live smoke and L=12 proof sweep explicitly
    pin `--tpu-backend nnapi`, and `validate_capture()` / `validate_staged_capture()` enforce
    `tpu_backend = "nnapi"`, `tpu_backend_requested = "nnapi"`, an EdgeTPU NNAPI device at feature level >= 30,
    zero-copy AHB memory, kernel `r_iif` IIF bridge gating and zero unfenced hops.
57. **[P3] Verify sanitizer flags on compilation before recording a pass.** `verify_asan_ubsan_build_dir()` inspects
    only CMake CXX compilation flags (plus `flags.make` / `compile_commands.json` when present), rejects linker-only
    or negated flags, and requires actual compiler-inserted `__asan_report_` and `__ubsan_handle_` call symbols in
    the compiled test binaries rather than linked runtime library names.
58. **[P2] Prevent NNAPI fallback from bypassing the `r_iif` fence timeout.** `NnEdgeTpu::init()` queries
    `ANeuralNetworksDevice_getFeatureLevel` and requires an accelerator device at feature level >= 30
    (`ANEURALNETWORKS_FEATURE_LEVEL_4`) before enabling fenced execution, recording `nnapi.device_feature_level` in
    JSON and refusing fenced dispatch before any NNAPI call when the feature level is below 30 or unavailable.

## Health Gate

<!-- GENERATED:health -->
- NNAPI EdgeTPU HAL pids: before `9820 9829`, before the DMA-BUF guard run `9820 9829`, after it `9820 9829`, at the end `9820 9829`. DMA-BUF guard run: `shared_mem` = "dmabuf_fd", `fenced_dmabuf_policy` = "blocked_edgetpu_before_dispatch", `exec_start_calls` = 0.
- Kernel log (1072 new lines, every line classified): GPU / EdgeTPU / IIF / DMA-BUF fault or error lines: 0; generic kernel fault lines: 0; other subsystem lines (e.g. EdgeTPU power up/down): 356; SELinux denials: `u:r:gxp_logging:s0 -> u:object_r:traced_producer_socket:s0` x2, `u:r:hal_camera_default:s0 -> u:object_r:traced_producer_socket:s0` x6, `u:r:hal_health_default:s0 -> u:object_r:fwk_stats_service:s0` x2, `u:r:hal_neuralnetworks_darwinn:s0 -> u:object_r:traced_producer_socket:s0` x2, `u:r:mediacodec_google:s0 -> u:object_r:traced_producer_socket:s0` x2, `u:r:shell:s0 -> u:object_r:iif_device:s0` x3, `u:r:shell:s0 -> u:object_r:shell_data_file:s0` x1, `u:r:shell:s0 -> u:object_r:sysfs_iio_devices:s0` x6, `u:r:shell:s0 -> u:r:shell:s0` x3. Crash buffer (since `12-03 16:05:26.600`): 0 new entries.
- Leftover bench/test processes: "". Session directory `/data/local/freesched-root-capture/fs59g12-20261203210524` removed (`ls: /data/local/freesched-root-capture/fs59g12-20261203210524: No such file or directory`); the 15 pre-existing `/data/local/tmp` entries are unchanged: true.
<!-- /GENERATED:health -->

## Host & Audit Verification (`host-verification.json`)

<!-- GENERATED:host -->
| Check | Result |
| --- | --- |
| `ctest` (host, Release; all tests except this reconciliation test, which checks the file it would be recorded in) | PASS, 67/67 |
| ASan + UBSan `ctest -R token_loop` (`halt_on_error=1`) | PASS, 22/22 |
| `./scripts/clean-room-audit.sh` | PASS, 0 errors |
| `arm64-v8a` CMake build with `libopenbuenos` (NDK `27.3.13750724`, `-Wall -Wextra -Werror`) | PASS: bench `fb2ec747986855006a00f04ee534a288c1ccbc3e00290d703e185d179f44f31f`, unit test `772f75d4ea167fd93304d8fa1301cfa240a04de56763c7ddaba3ba72762872eb` |
| `arm64-v8a` CMake build without `libopenbuenos` (NDK `27.3.13750724`, `-Wall -Wextra -Werror`) | PASS: bench `7b5e71f9e7980aafdd05ed3588b0ce00ec2684917e40e02f3b8abc30b57f86ec`, unit test `bde36a51c08c2102fe917f1cc1d258d67ad67bf22a162a432cbe7b22d8208275` |
| Non-Android Linux `-fsyntax-only` (bench; NDK clang, `__ANDROID__` undefined) | PASS |
| Non-Android Linux `-fsyntax-only` (bench + `FREESCHED_HAVE_LIBOPENBUENOS`; NDK clang, `__ANDROID__` undefined) | PASS |
| Non-Android Linux `-fsyntax-only` (unit test; NDK clang, `__ANDROID__` undefined) | PASS |
<!-- /GENERATED:host -->
