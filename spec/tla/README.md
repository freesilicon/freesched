# DMA-BUF, `sync_file`, and Fence Ownership TLA+ Specification

Bounded formal verification pilot (`D10` + `D11`) covering DMA-BUF descriptor/FD ownership, `sync_file` fence handoff, partial import/export failure, cancellation vs. physical completion, backend fallback, and teardown across:

- `src/fs_dmabuf.cpp` (core buffer pool, reconciliation, handoff, fence lifecycle)
- `src/fs_backend_vulkan_dmabuf.cpp` (Vulkan DMA-BUF + `VK_KHR_external_semaphore_fd` consumer)
- `src/fs_backend_freetpu.cpp` (`BUENOS_A0` / EdgeTPU `EDGETPU_MAP_DMABUF` consumer)
- `src/fs_iova_pool.cpp` (cancellation quarantine `CANCELED_DRAINING` vs. physical fence drain)

## Model Configurations

| Config | Bounds | Purpose |
|---|---|---|
| `spec/tla/DmabufFenceOwnership.cfg` | `Buffers={b1,b2}`, `Consumers={vk,tpu}`, `Fences={f1,f2}`, `SyncFds={1,2,3}`, `MaxGen=3`, `MaxSeq=2`, `SYMMETRY` | Exhaustive safety check (2 competing consumers, 2 buffers, 2 fences, 3 FD slots, up to `gen=3`) |
| `spec/tla/DmabufFenceOwnershipMultiHandoff.cfg` | `Buffers={b1}`, `Consumers={vk,tpu}`, `Fences={f1,f2}`, `SyncFds={1,2,3}`, `MaxGen=4`, `MaxSeq=3`, no symmetry | Multi-handoff rollback safety check (`gen=4` covers unmapped handoff rollback when `prev_fence.sync_file_fd` is live) |
| `spec/tla/DmabufFenceOwnershipLiveness.cfg` | `Buffers={b1}`, `Consumers={vk,tpu}`, `Fences={f1,f2}`, `SyncFds={1,2,3}`, `MaxGen=3`, `MaxSeq=2`, no symmetry | Full temporal liveness check (`LiveHwOpsDrain`, `LiveEventualCleanup`) under explicit backend-progress fairness |

## Action-to-C++ Function Mapping

| TLA+ Action | C++ Function (`file:func`) | Notes |
|---|---|---|
| `AllocBuffer` | `src/fs_dmabuf.cpp:fs_buffer_alloc`, `src/fs_dmabuf.cpp:fs_buffer_alloc_reconciled`, `src/fs_dmabuf.cpp:fs_buffer_import_dmabuf` | Opens backing `dmabuf_fd`, initializes `generation = 1`, `owner_dev`, `last_fence` |
| `AllocFromPool` | `src/fs_dmabuf.cpp:fs_buffer_alloc` (pool-hit path) | Pops pooled backing, resets `last_fence` & `sync_file_fd = -1`, sets `generation = 1` |
| `BackendImportOk` | `src/fs_dmabuf.cpp:fs_dmabuf_ensure_mapped` -> `src/fs_backend_vulkan_dmabuf.cpp:fs_vulkan_dmabuf_import`, `src/fs_backend_freetpu.cpp:fs_freetpu_import_dmabuf` | Imports DMA-BUF into Vulkan (`fs_vk_dup_fd_cloexec` + `vkAllocateMemory`) or FreeTPU (`dmabuf_map` / `FS_EDGETPU_MAP_DMABUF`) |
| `BackendImportFail` | `src/fs_backend_vulkan_dmabuf.cpp:fs_vulkan_dmabuf_import`, `src/fs_backend_freetpu.cpp:fs_freetpu_import_dmabuf` | Environment partial failure (tiled layout conflict, offline backend, or `vkAllocateMemory` / ioctl error closing `dup_fd`) |
| `BackendFallbackSwitch` | `src/fs_backend_vulkan_dmabuf.cpp:fs_vulkan_dmabuf_init`, `src/fs_backend_freetpu.cpp:fs_freetpu_init`, `src/fs_executor.cpp:fs_context_set_device_enabled` | Environment transition `hw -> mock_fallback` (`allow_mock_fallback == 1`) or `hw -> offline` |
| `SubmitOp` | `src/fs_backend_vulkan_dmabuf.cpp:fs_vulkan_dmabuf_execute`, `src/fs_backend_freetpu.cpp:fs_freetpu_execute`, `src/fs_iova_pool.cpp:fs_iova_pool_submit`, `src/fs_dmabuf.cpp:fs_buffer_acquire_access` | Launches device work on `buf`, acquires exclusive access lock, creates unsignaled in-flight fence |
| `CancelFence` | `src/fs_iova_pool.cpp:fs_iova_pool_cancel` | Marks software cancellation (`CANCELED_DRAINING`) without retiring physical hardware work |
| `PhysicalCompleteOk` | `src/fs_dmabuf.cpp:fs_fence_signal`, `src/fs_dmabuf.cpp:fs_buffer_export_sync_file`, `src/fs_dmabuf.cpp:fs_buffer_release_access`, `src/fs_iova_pool.cpp:fs_iova_pool_signal_fence` | Physical device completion; exports `sync_file_fd` in `hw` mode or `-1` in mock fallback, releases access lock |
| `PhysicalCompleteError` | `src/fs_dmabuf.cpp:fs_fence_signal`, `src/fs_backend_vulkan_dmabuf.cpp:fs_vulkan_dmabuf_execute` (`FS_FENCE_ERROR`) | Hardware/wait failure sets `FS_FENCE_ERROR` and releases access lock |
| `CloseFence` | `src/fs_dmabuf.cpp:fs_fence_close` | Closes caller's `sync_file_fd` independently of `rec->last_fence.sync_file_fd` |
| `HandoffStart` | `src/fs_dmabuf.cpp:fs_buffer_handoff` (phase 1 under `ctx->mu`) | Validates owner/access/fence sequence, dups `io_fence->sync_file_fd`, preserves `prev_fence.sync_file_fd` across unlocked map window |
| `HandoffMapCommit` | `src/fs_dmabuf.cpp:fs_buffer_handoff` (phase 2a) + `fs_dmabuf_ensure_mapped` | Target backend import succeeds; commits ownership/generation and closes `prev_fence.sync_file_fd` once |
| `HandoffMapRollback` | `src/fs_dmabuf.cpp:fs_buffer_handoff` (phase 2b rollback) | Target backend import fails; closes new dup'd fd and restores `prev_owner`, `prev_gen`, and still-open `prev_fence.sync_file_fd` |
| `ReleaseBuffer` | `src/fs_dmabuf.cpp:fs_buffer_release` + `fs_release_backend_mappings_locked` | Releases backend imports, closes `last_fence.sync_file_fd`, pools or frees backing `dmabuf_fd` |
| `RequestTeardown` | `src/fs_executor.cpp:fs_context_destroy` -> `src/fs_dmabuf.cpp:fs_dmabuf_destroy_all`, `src/fs_backend_vulkan_dmabuf.cpp:fs_vulkan_dmabuf_shutdown`, `src/fs_backend_freetpu.cpp:fs_freetpu_shutdown` | Evicts pooled buffers and drives remaining live buffers to release |

## Invariant & Liveness-to-Test Mapping

| TLA+ Property | Executable C++ Assertion / Test |
|---|---|
| `InvSingleOwnerAndAccess` | `tests/test_dmabuf_fence_faults.cpp:test_fence_duplication_stale_and_error_guards` (rejects wrong-owner handoff, active-access handoff, stale generation pin with `FS_ERR_OWNERSHIP`) |
| `InvNoPrematureReuse` | `tests/test_dmabuf_fence_faults.cpp:test_delayed_completion_and_cancel_quarantine`, `test_pool_reuse_resets_fence_and_closes_fd` (rejects reuse/unpin/release/destroy while `CANCELED_DRAINING`; asserts `pool_reuse` clears `sync_file_fd` and resets `last_fence`) |
| `InvFdConservation` | `tests/test_dmabuf_fence_faults.cpp:test_failed_import_rollback_sync_fd_safety`, `test_partial_import_and_tiled_conflicts`, `test_pool_reuse_resets_fence_and_closes_fd` (asserts `count_open_fds() == base_fds`, `fd_is_open(prev_buf_fd)` after rollback, dup'd FD distinct from caller FD, and single close on commit/pool/teardown) |
| `InvDependencyOrdering` | `tests/test_dmabuf_fence_faults.cpp:test_fence_duplication_stale_and_error_guards` (rejects `FS_FENCE_ERROR` and stale `seq <= last_fence.seq` with `FS_ERR_FENCE`) |
| `LiveHwOpsDrain` & `LiveEventualCleanup` | `tests/test_dmabuf_fence_faults.cpp:test_competing_consumers_concurrent_teardown`, `test_backend_fallback_and_strict_fail_closed` (drains 100% of canceled/active submissions across competing `FS_DEV_GPU_VK` & `FS_DEV_TPU` threads and verifies exact FD & refcount zeroing at `fs_context_destroy`) |

## Broken-Mutation Controls (`spec/tla/suite.json`)

`spec/tla/suite.json` runs the 3 positive model checks (`expect: "ok"`) alongside 4 deliberate broken-mutation modules under `spec/tla/mutants/` (`expect: "safety"`) via `everystate test`:

| Mutant | Injected Defect | Violated Invariant |
|---|---|---|
| `spec/tla/mutants/MutantPrematureFree.tla` | Allows `ReleaseBuffer` on a canceled buffer while `fenceHwActive` is still true | `InvNoPrematureReuse` |
| `spec/tla/mutants/MutantPrematureFdClose.tla` | Closes `prev_fence.sync_file_fd` eagerly in `HandoffStart` before `ensure_mapped` | `InvFdConservation` |
| `spec/tla/mutants/MutantDoubleComplete.tla` | Allows duplicate `PhysicalCompleteOk` on a signaled fence, leaking `sync_file` FDs | `InvFdConservation` |
| `spec/tla/mutants/MutantStaleHandoff.tla` | Skips monotonic `fenceSeq > last_fence.seq` guard during unmapped handoff | `InvDependencyOrdering` |

## Running Locally

Default native `everystate` (`v0.4.14`, zero JVM; auto-fetches and verifies both tarball and extracted binary SHA-256 into `~/.cache/freesched/`, and requires exact version `everystate 0.4.14`; set `EVERYSTATE_BIN` for a user-trusted exact-version override):

```sh
./scripts/verify-tla.sh
```

Run the full model check + broken-mutation suite + debug-only C++ trace conformance (`everystate conform` positive traces and negative corrupted-trace rejection):

```sh
./scripts/verify-tla.sh --conform
# or: make tla-conform
```

Direct `everystate test` on the suite manifest:

```sh
"$(./scripts/verify-tla.sh --print-bin)" test spec/tla/suite.json
```

Legacy Java TLC fallback (requires Java 21; verifies the 3 positive `.cfg` specs):

```sh
./scripts/verify-tla.sh --engine tlc
```
