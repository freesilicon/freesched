# Proof: Upfront IOVA Pinning, Fence-Drain Safety Guards & Coherency Policy

## Scope

This proof packet covers the clean-room Linux DMA-BUF / `sync_file` IOVA pinning,
fence-drain safety, and cacheability/coherency policy implementation in
`freesilicon/freesched` targeting unified-memory heterogeneous accelerators
(including released Pixel 10 / `laguna` PowerVR Vulkan GPU + EdgeTPU):

- Public C11/C++17 header: `include/fs_iova_pool.h` (`include/freesched.h` ABI untouched)
- Core implementation: `src/fs_iova_pool.cpp`, `src/fs_dmabuf.cpp`, `src/fs_executor.cpp`, `src/fs_internal.h`
- Deterministic unit & multi-threaded race suite: `tests/test_iova_pinning_coherency.cpp`
- Clean-room `4 KiB–64 MiB` sweep harness: `tools/fs_coherency_sweep.cpp` (`--mock` and `--live`)

## Verified Invariants

1. **Upfront IOVA Pinning & Zero Hot-Loop Dynamic Maps/Unmaps**
   - `fs_iova_pool_create` allocates and pins every slot buffer across `pin_dev_mask` before hot-loop entry.
   - Inside hot-loop mode (`fs_iova_pool_enter_hot_loop` / `fs_context_set_hot_loop_mode`), any dynamic `import_dmabuf`, unpinned device handoff, unpin, or pool destruction fails closed with `FS_ERR_BUSY`, keeping `hot_loop_map_count == 0` and `hot_loop_unmap_count == 0`.
2. **Pinning != Synchronization (Fence-Drain & Quarantine Guards)**
   - Every submission mints a monotonic `(generation, token_id, fence_seq)` and transitions the slot to `FS_IOVA_SLOT_INFLIGHT`.
   - `fs_iova_pool_cancel` transitions an in-flight slot to `FS_IOVA_SLOT_CANCELED_DRAINING` — it does **not** release or reuse the slot until the late hardware fence signals via `fs_iova_pool_signal_fence`.
   - Premature reuse, premature unpin, premature pool destroy, external `fs_buffer_release` on pool-owned buffers, stale-generation completions, duplicate completions, and double-unpins all fail closed (`FS_ERR_BUSY` / `FS_ERR_OWNERSHIP`).
   - Out-of-order late fence completions and 96-job multi-threaded submit/cancel/retry/late-signal races pass cleanly under Clang ASan + UBSan.
3. **Cacheability Hard-Ban & Per-Buffer / Per-Importer Coherency Policy**
   - `FS_CACHE_UNCACHED` is hard-banned by default (`FS_ERR_UNSUPPORTED`) unless the caller explicitly passes `FS_ALLOC_ALLOW_UNCACHED_OPT_IN`.
   - `FS_COHERENCY_POLICY_DEVICE_ONLY`: `0` `DMA_BUF_IOCTL_SYNC` calls on GPU <-> TPU handoffs; CPU touches and manual CPU syncs fail closed with `FS_ERR_UNSUPPORTED`.
   - `FS_COHERENCY_POLICY_COHERENT`: `0` manual `DMA_BUF_IOCTL_SYNC` calls (hardware I/O coherent; fence ordering only).
   - `FS_COHERENCY_POLICY_CACHED_SYNC`: explicit balanced `DMA_BUF_IOCTL_SYNC` `START`/`END` brackets **only** around CPU touches (`fs_buffer_cpu_sync_begin`/`end` and CPU handoffs); `0` syncs on pure GPU <-> TPU handoffs.
   - Per-importer overrides (`fs_buffer_set_importer_coherency` / `fs_buffer_get_importer_coherency`) allow mixed-coherency importers on the same DMA-BUF.

## Host, Sanitizer & Sweep Verification Results

### 1. Build, Unit Tests, CTest & Header / Clean-Room Audits

| Check | Command | Result |
| --- | --- | --- |
| Strict C11/C++17 header check (`-pedantic -Wall -Wextra -Werror`) | `make verify-headers` | PASS (`fs_iova_pool.h` + all public headers clean) |
| Full Make verify suite | `make clean && make verify` | PASS (`test_c11_abi`, `test_freesched` 14/14, `test_iova_pinning_coherency` 6/6, `fs_coherency_sweep` mock, twin bench, `clean-room-audit.sh` 0 errors) |
| Full CMake + CTest suite | `cmake -S . -B build-cmake && cmake --build build-cmake -j && ctest --test-dir build-cmake --output-on-failure` | PASS (`40/40` tests passed, including `test_iova_pinning_coherency` and `fs_coherency_sweep_mock`) |
| Clang ASan + UBSan (unit & 96-job race suite) | `clang++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fsanitize=address,undefined -fno-sanitize-recover=all ... tests/test_iova_pinning_coherency.cpp` | PASS (6/6 test groups, 0 sanitizer errors) |
| Clang ASan + UBSan (`4 KiB–64 MiB` sweep) | `clang++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fsanitize=address,undefined -fno-sanitize-recover=all ... tools/fs_coherency_sweep.cpp` (`--mock --profile laguna --min-kib 4 --max-kib 65536 --warmup 1 --iters 2 --json`) | PASS (`hot_loop_map_count=0`, `hot_loop_unmap_count=0`, `upfront_pin_count=240`, `upfront_unpin_count=240`, 0 checksum mismatches, 0 sanitizer errors) |
| Clean-room & async-ring audits | `./scripts/clean-room-audit.sh && ./scripts/audit-no-async-ring.sh` | PASS (`0` errors / `0` violations) |

### 2. `4 KiB–64 MiB` Coherency & Pinning Sweep (`--mock`, `--profile laguna`)

Command:

```bash
./build/fs_coherency_sweep --mock --profile laguna --min-kib 4 --max-kib 65536 --warmup 1 --iters 4
```

Observed summary across all 15 power-of-two sizes (`4 KiB` to `64 MiB`, 45 policy-size points total):

| Policy | Size Range | Checksum Mismatches | `DMA_BUF_IOCTL_SYNC` Calls / Size Point | `hot_loop_maps` | `hot_loop_unmaps` | Result |
| --- | --- | --- | --- | --- | --- | --- |
| `DEVICE_ONLY` | `4 KiB–64 MiB` (15 sizes) | `0` | `0` (GPU <-> TPU fence-only) | `0` | `0` | PASS |
| `COHERENT` | `4 KiB–64 MiB` (15 sizes) | `0` | `0` (hardware coherent; fence-only) | `0` | `0` | PASS |
| `CACHED_SYNC` | `4 KiB–64 MiB` (15 sizes) | `0` | `10` (`2` per iter × `1` warmup + `4` measured CPU brackets; `0` on GPU <-> TPU) | `0` | `0` | PASS |

Aggregate pool counters across the full 45-point sweep:
- `upfront_pins = 240`
- `upfront_unpins = 240`
- `hot_loop_maps = 0`
- `hot_loop_unmaps = 0`
- `result = PASS`

## Live Hardware Status (`laguna` / Pixel 10)

Live on-device `--live` DMA-BUF heap measurements on released Pixel 10 (`laguna`)
were **not run** in this host/CI PR. The `fs_coherency_sweep` binary is cross-compilable
for Android `arm64-v8a` (16 KiB ELF page alignment configured in `CMakeLists.txt`)
and ready for on-device execution once scheduled on a Pixel 10 (`laguna`) test device:

```bash
./fs_coherency_sweep --live --profile laguna --heap /dev/dma_heap/system \
  --min-kib 4 --max-kib 65536 --warmup 2 --iters 16 --json
```
