# DMA-BUF, `sync_file`, and Fence Ownership Verification Proof (`D9` + `D10` + `D11`)

## Summary

- **Spec & Mapping**: `spec/tla/DmabufFenceOwnership.tla`, `spec/tla/DmabufFenceOwnership.cfg`, `spec/tla/DmabufFenceOwnershipMultiHandoff.cfg`, `spec/tla/DmabufFenceOwnershipLiveness.cfg`, `spec/tla/README.md`
- **Fault-Injection Suite (`D9`)**: `tests/test_dmabuf_fence_faults.cpp` (7 suites, ASan+UBSan and TSan clean)
- **CI / Runner Integration**: `scripts/verify-tla.sh` (pinned `tla2tools.jar` v1.8.0 SHA-256 `b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7`, Java 21), `Makefile` (`tla-check`, `tsan`), `CMakeLists.txt`, `.github/workflows/ci.yml` (`tla-model-check`)

## Latent Lifecycle Bugs Fixed

1. **`src/fs_dmabuf.cpp:fs_buffer_handoff` (Rollback Dangling / Double-Closed `sync_file_fd` & Un-dup'd Export FD)**
   - Previously closed `prev_fence.sync_file_fd` before calling `fs_dmabuf_ensure_mapped()`, so a failed backend import rolled back `rec->last_fence = prev_fence` with a closed descriptor, leaked/aliased FDs on `dup()` failure, and shared Linux `exported_sync_fd` without `dup()`.
   - Now validates and `dup(F_DUPFD_CLOEXEC)`s the incoming/exported fence FD before mutating state, keeps `prev_fence.sync_file_fd` open across `fs_dmabuf_ensure_mapped()`, closes `prev_fence.sync_file_fd` once on commit (or concurrent supersede), and closes the newly dup'd FD cleanly on rollback while restoring the still-open `prev_fence.sync_file_fd`.
2. **`src/fs_dmabuf.cpp:fs_buffer_release` & `fs_buffer_alloc` (Pooled Fence FD Leak / Stale `last_fence`)**
   - Returning a buffer to the pool or popping a pooled buffer now closes `last_fence.sync_file_fd` (when distinct from `dmabuf_fd`) and resets `last_fence` and `pub.sync_file_fd = -1`.
3. **`src/fs_backend_vulkan_dmabuf.cpp:fs_vulkan_dmabuf_execute` (Errored Wait Fence Guard)**
   - Rejects `wait_fence->state == FS_FENCE_ERROR` with `FS_ERR_FENCE` prior to Vulkan `sync_file_fd` import.

## Bounded TLC Model-Checking Results (Clean Tree)

Executed via `./scripts/verify-tla.sh` (`tla2tools.jar` v1.8.0, Java 21.0.2, 18 workers):

| Config | Properties Checked | States Generated | Distinct States | Max Depth | Runtime | Result |
|---|---|---|---|---|---|---|
| `spec/tla/DmabufFenceOwnership.cfg` (`safety_2buf_symmetry`) | `InvTypeOK`, `InvSingleOwnerAndAccess`, `InvNoPrematureReuse`, `InvFdConservation`, `InvDependencyOrdering` | 657,642 | 91,881 | 22 | 3s | PASS (0 errors) |
| `spec/tla/DmabufFenceOwnershipMultiHandoff.cfg` (`safety_1buf_multihandoff`) | `InvTypeOK`, `InvSingleOwnerAndAccess`, `InvNoPrematureReuse`, `InvFdConservation`, `InvDependencyOrdering` | 753,141 | 144,418 | 26 | 2s | PASS (0 errors) |
| `spec/tla/DmabufFenceOwnershipLiveness.cfg` (`liveness_1buf_fair`) | All 5 safety invariants + `LiveHwOpsDrain`, `LiveEventualCleanup` | 73,781 | 14,544 | 18 | 4s | PASS (0 errors) |

Total `./scripts/verify-tla.sh` wall-clock duration: **12s** (including SHA-256 verification and JVM startup; well under the 5-minute CI ceiling).

## Mutation Verification (`D11`)

Each mutation was temporarily seeded into both the production C++ source and the corresponding TLA+ transition, verified to fail in both `./build/test_dmabuf_fence_faults` and `./scripts/verify-tla.sh`, and then reverted cleanly (`git checkout -- src/ spec/`).

### Mutation 1: Prematurely Close `prev_fence.sync_file_fd` Before `fs_dmabuf_ensure_mapped`
- **C++ Seed (`src/fs_dmabuf.cpp:fs_buffer_handoff`)**: Close `prev_fence.sync_file_fd` before `fs_dmabuf_ensure_mapped`.
- **TLA+ Seed (`spec/tla/DmabufFenceOwnership.tla:HandoffStart` / `HandoffMapCommit`)**: Close `oldFd` eagerly inside `HandoffStart` (`~alreadyMapped`) rather than waiting for `HandoffMapCommit`.
- **C++ Outcome (`CPP_EXIT=1`)**:
  ```text
  FAIL tests/test_dmabuf_fence_faults.cpp:243: fd_is_open(prev_buf_fd)
  FAIL tests/test_dmabuf_fence_faults.cpp:244: fds_after_fail == fds_before_fail
  FAIL tests/test_dmabuf_fence_faults.cpp:260: fd_is_open(buf->sync_file_fd)
  FAILED 3 checks
  ```
- **TLC Outcome (`TLC_EXIT=12`)**:
  ```text
  === TLC: safety_1buf_multihandoff (spec/tla/DmabufFenceOwnershipMultiHandoff.cfg) ===
  Error: Invariant InvFdConservation is violated.
  State 9: <HandoffStart(b1,"cpu",vk,"none") ...>
  /\ fdOpen = <<TRUE, FALSE, FALSE>>
  /\ handoffPhase = (b1 :> "awaiting_map")
  /\ handoffPrevFd = (b1 :> 2)
  9464 states generated, 3088 distinct states found, 1806 states left on queue.
  The depth of the complete state graph search is 10.
  Finished in 00s
  ```

### Mutation 2: Alias Caller `sync_file_fd` Without `dup()` in Handoff
- **C++ Seed (`src/fs_dmabuf.cpp:fs_buffer_handoff`)**: Assign `next_last_fd = io_fence->sync_file_fd` directly instead of `fs_dup_fd_cloexec(io_fence->sync_file_fd)`.
- **TLA+ Seed (`spec/tla/DmabufFenceOwnership.tla:HandoffStart`)**: Set `dupFd == srcFd` directly instead of allocating a fresh descriptor slot.
- **C++ Outcome (`CPP_EXIT=1`)**:
  ```text
  FAIL tests/test_dmabuf_fence_faults.cpp:217: buf->sync_file_fd != p1[0]
  FAIL tests/test_dmabuf_fence_faults.cpp:224: fd_is_open(prev_buf_fd)
  FAIL tests/test_dmabuf_fence_faults.cpp:260: fd_is_open(buf->sync_file_fd)
  FAILED 3 checks
  ```
- **TLC Outcome (`TLC_EXIT=12`)**:
  ```text
  === TLC: safety_2buf_symmetry (spec/tla/DmabufFenceOwnership.cfg) ===
  Error: Invariant InvFdConservation is violated.
  State 8: <HandoffStart(b2,"cpu",vk,f1) ...>
  /\ fenceSyncFd = (f1 :> 1 @@ f2 :> 0)
  /\ fdOpen = <<TRUE, FALSE, FALSE>>
  /\ bufLastSyncFd = (b1 :> 0 @@ b2 :> 1)
  9773 states generated, 2565 distinct states found, 1291 states left on queue.
  The depth of the complete state graph search is 9.
  Finished in 01s
  ```

### Mutation 3: Premature Slot / Buffer Retirement on Software Cancel Before Hardware Drain
- **C++ Seed (`src/fs_iova_pool.cpp:fs_iova_pool_cancel`)**: Transition canceled submission slot directly to `FS_IOVA_SLOT_IDLE` instead of `FS_IOVA_SLOT_CANCELED_DRAINING`.
- **TLA+ Seed (`spec/tla/DmabufFenceOwnership.tla:CancelFence` / `ReleaseBuffer`)**: Clear `bufAccess` inside `CancelFence` and drop `~BufHasHwActive(b)` from `ReleaseBuffer`.
- **C++ Outcome (`CPP_EXIT=1`)**:
  ```text
  FAIL tests/test_dmabuf_fence_faults.cpp:526: fs_iova_pool_slot_state(pool, 0u) == FS_IOVA_SLOT_CANCELED_DRAINING
  ... (21 failed assertions across delayed-completion quarantine and concurrent competing-consumer teardown)
  FAILED 21 checks
  ```
- **TLC Outcome (`TLC_EXIT=12`)**:
  ```text
  === TLC: safety_2buf_symmetry (spec/tla/DmabufFenceOwnership.cfg) ===
  Error: Invariant InvNoPrematureReuse is violated.
  State 8: <ReleaseBuffer(b1,FALSE) ...>
  /\ bufState = (b1 :> "free" @@ b2 :> "live")
  /\ fenceCanceled = (f1 :> TRUE @@ f2 :> FALSE)
  /\ fenceHwActive = (f1 :> TRUE @@ f2 :> FALSE)
  10884 states generated, 2168 distinct states found, 1192 states left on queue.
  The depth of the complete state graph search is 9.
  Finished in 01s
  ```

## Clean-Tree Verification Commands

Re-run on the unmutated final tree (`git status` clean of mutations/trace artifacts):

- `./scripts/verify-tla.sh` — PASS
- `make clean && make verify` — PASS
- `make sanitize` (ASan + UBSan, including `test_dmabuf_fence_faults`) — PASS
- `make tsan` (ThreadSanitizer on `test_dmabuf_fence_faults`) — PASS
- `cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build-cmake -j8 && FREESCHED_MOCK=1 ctest --test-dir build-cmake --output-on-failure` — PASS
- `./scripts/clean-room-audit.sh` — PASS
