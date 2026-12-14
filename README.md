# `freesched`

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-3ECF8E?style=flat-square)](LICENSE)
[![ABI: C11 / C++17 Zero Vendor .so](https://img.shields.io/badge/ABI-C11%20%2F%20Zero%20Vendor%20.so-38BDF8?style=flat-square)](include/freesched.h)
[![Silicon: Tensor G5/G6 & Qualcomm Snapdragon](https://img.shields.io/badge/silicon-Tensor%20%7C%20Snapdragon-F0B44C?style=flat-square)](#verified-multi-vendor-silicon-results)

**Clean-room C11 cross-vendor zero-copy runtime and `ggml` scheduler** for [`freesilicon`](https://github.com/freesilicon).

`freesched` coordinates heterogeneous unified-memory execution across **GPU + NPU/TPU + CPU** with **zero host copies** (`DMA-BUF` / `AHardwareBuffer` + `sync_file` fences) and **zero proprietary vendor runtime dependencies** (no QNN/QAIRT, no vendor EdgeTPU `.so`), targeting both **Qualcomm Snapdragon** (`IQ-9075`, `Arduino VENTUNO Q / IQ-8275`, `Snapdragon 8 Elite Gen 5 / SM8850`) and **Google Tensor** (`Pixel 10 / laguna`, `Pixel 11 / malibu`).

---

## Verified Multi-Vendor Silicon Results

All benchmarks below are reproducible clean-room measurements committed in [`proof/`](proof/) and mirrored as schema-validated receipts in [`twin/receipts/`](twin/receipts/):

| Target Silicon | Workload & Execution Path | Verified Hardware Result | Proof / Receipt |
| --- | --- | --- | --- |
| **Snapdragon 8 Elite Gen 5 (`SM8850`, Android 16, `uid=2000` Enforcing)** | **Adreno 840 Vulkan 1.2 -> Hexagon `v81` HMX** shader-direct `32x32` `F16Crouton_TCM` `AHardwareBuffer` VLA + 128B HVX `vmem`/`l2fetch` + `MAP_ARENA` | **`1,170 FPS` (`738 µs` p50, `M=256`)** / **`625 FPS` (`1.60 ms` p50, `M=1024`)** — **`3.88x`** faster than Adreno 840 GPU-only (`161 FPS`), **`3.41x`** faster than CPU-staged, **`112x`** DSP data-movement cut (`17.88 ms -> 159.5 µs`), **`0 B`** copy, **`0`** mismatches | [`proof/sm8850-v81-tiled-vla/PROOF.md`](proof/sm8850-v81-tiled-vla/PROOF.md) |
| **Snapdragon 8 Elite Gen 5 (`SM8850`, `uid=2000` Enforcing)** | Clean-room **Hexagon `v81` FP16 HMX** systolic GEMM (`HAP_power_set_HMX_v2`, `1.824 GHz`, `8 MiB` VTCM, freestanding LLVM ELF — same 6 FP16 opcodes as `v73`) | **`23.19 TFLOPS`** FP16 (`nmse=0`, **`0`** mismatches, **`1.94x`** Dual-HTP `IQ-9075`, hardware ReLU verified) | [`proof/sm8850-v81-hmx/PROOF.md`](proof/sm8850-v81-hmx/PROOF.md) |
| **Qualcomm `IQ-9075` (`QCS9075`, Linux)** | **Adreno 663 + Dual Hexagon `v73` HTP** 3-arm zero-copy `DMA-BUF` `SYNC_FD` VLA + Dual-HTP FP16 HMX (zero QNN/QAIRT) | **`163.0 FPS` (`M=256`)** / **`71.5 FPS` (`M=1024`)** (**`2.68x–8.85x`** vs single-chip), **`11.95 TFLOPS`** Dual-HTP (`2.000x` scaling), **`0 B`** copy, **`0`** mismatches | [`proof/multi-soc-twin-vla-abc/PROOF.md`](proof/multi-soc-twin-vla-abc/PROOF.md) |
| **Arduino VENTUNO Q (`QCS8275`, non-root Ubuntu Linux 6.8)** | Clean-room **Hexagon `v73` HMX** + open-source **Mesa Turnip `Adreno 623`** 3-way zero-copy `DMA-BUF` (zero recompile) | **`0.68 TFLOPS`** HMX FP16, `36.15 µs` HVX `M=1`, 3-way Turnip <-> CDSP zero-copy (`bit_exact=true`, `0` mismatches) | [`twin/receipts/iq8275-ventuno-q-calibrated.json`](twin/receipts/iq8275-ventuno-q-calibrated.json) |
| **Google Pixel 10 (`laguna`) & Pixel 11 (`malibu`)** | Heterogeneous **PowerVR Volcanic (`DXT`/`CXTP`) + EdgeTPU (`BUENOS_A0`/`malibu`) + ARMv9 NEON/`SME2`** zero-copy `DMA-BUF` + directional thermal/power model | **`20 µs`** GPU <-> EdgeTPU `DMA-BUF` handoff, `0` fallback copies, multi-profile thermal/power overlays | [`twin/receipts/tensor-g5-swiglu-b1.json`](twin/receipts/tensor-g5-swiglu-b1.json) |

---

## Architecture & One-Way Dependencies

```text
+-----------------------------------------------------------------------------+
|                    llama.cpp / ggml / robotics VLA / apps                   |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
|  freesilicon/freesched  (Clean-Room C11 Cross-Vendor Zero-Copy Runtime)     |
|  - include/freesched.h         (Frozen pure C11 / C++17 ABI)                |
|  - include/ggml_freesilicon.h  (Thin ggml backend adapter seam)             |
|  - include/freehexagon*.h      (Clean-room v73/v81 HVX + HMX + FastRPC ABI) |
|  - Zero-copy DMA-BUF / AHardwareBuffer ownership + sync_file state machine  |
|  - Cost-model router + pluggable fs_backend_ops_t vtable                    |
|  - twin/freesilicon-twin       (Offline functional & ABI smoke validator)   |
+-------------------+---------------------------+-----------------------------+
                    | (runtime plugin vtable)   | (clean-room freestanding)
                    v                           v
+-----------------------------------+  +--------------------------------------+
|  Google Tensor Backends           |  |  Qualcomm Snapdragon Backends        |
|  - freesilicon/freetpu (EdgeTPU)  |  |  - FreeHexagon v73/v81 (HVX + HMX)   |
|  - freesilicon/freepvr + mesa     |  |  - Adreno 623/663/840 Vulkan/Turnip  |
|  - ARMv9 NEON / SME2              |  |  - AHardwareBuffer / DMA-BUF SYNC_FD |
+-----------------------------------+  +--------------------------------------+
```

Dependencies stay strictly one-way: `freesched` carries **zero proprietary vendor libraries**, **zero vendored `llama.cpp` source**, and binds backends through the clean-room C11 `fs_backend_ops_t` vtable and freestanding LLVM DSP skeletons.

---

## Supported Hardware Profiles

| Profile / Target | SoC | NPU / TPU | Vulkan GPU | CPU Extensions | Unified RAM |
| --- | --- | --- | --- | --- | --- |
| `sm8850-v81` | Snapdragon 8 Elite Gen 5 (`SM8850`) | Hexagon `v81` (`8x128B` HVX, `23.19 TFLOPS` FP16 HMX, `8 MiB` VTCM) | Adreno 840 (`32x32` tiled `AHardwareBuffer`) | Oryon ARMv9 | 12–16 GiB LPDDR5X |
| `FS_PROFILE_QCOM_IQ9075` | Qualcomm `IQ-9075` (`QCS9075`) | Dual Hexagon `v73` HTP (`11.95 TFLOPS` FP16 HMX, `16 MiB` VTCM) | Adreno 663 Vulkan | Kryo Gen 6 NEON | 36 GiB LPDDR5 ECC |
| `iq8275-ventuno-q` | Arduino VENTUNO Q (`QCS8275`) | Hexagon `v73` (`8 MiB` VTCM) | Adreno 623 (Mesa Turnip) | Kryo ARMv8 | Unified LPDDR5 |
| `FS_PROFILE_PIXEL10_LAGUNA` | Tensor G5 (`laguna` / Pixel 10) | `BUENOS_A0` (12 TOPS INT8, 1.8 W, 16 VII credits) | PowerVR `DXT-48-1536` (Mesa Volcanic) | ARMv9 NEON | 16 GiB LPDDR5X |
| `FS_PROFILE_PIXEL11_MALIBU` | Tensor G6 (`malibu` / Pixel 11) | `malibu` TPU (24 TOPS INT8, 1.6 W, 16 credits) | PowerVR `CXTP-48-1536` (`3.2 TFLOPS` FP16) | ARMv9 NEON + `SME2` | 16 GiB LPDDR5X |
| `FS_PROFILE_HOST_MOCK` | `host_mock` | Built-in mock accelerator (exact reference parity) | Built-in mock Vulkan GPU | Host reference CPU | Portable macOS/Linux |

---

## Routing Policy & Zero-Copy Invariants

- **Vision & Prefill (`M >= threshold`, default `32`)**: Routes `FS_OP_PREFILL_GEMM` / `FS_OP_VISION_CONV` to `FS_DEV_GPU_VK` (`Adreno` or `PowerVR Volcanic`). On Snapdragon VLA pipelines, the GPU vision stem writes directly into `F16Crouton_TCM` `32x32` tiles inside a shared `AHardwareBuffer`/`DMA-BUF` arena consumed zero-copy by Hexagon HMX.
- **Low-Watt Decode & Systolic Projections (`M < threshold` / HMX)**: Routes `FS_OP_DECODE_GEMV` / `FS_OP_SWIGLU` (`Q8_0`, `Q4_0`, `FP16`, `FP32`) to `FS_DEV_TPU` or alternating dual-HTP lanes (`FS_DEV_HTP0` / `FS_DEV_HTP1`) with zero QNN/QAIRT dependencies.
- **Attention & Control**: Routes `FS_OP_ATTN_SOFTMAX`, `FS_OP_ROPE`, `FS_OP_RMS_NORM` to `FS_DEV_CPU_SME2` (or `FS_DEV_CPU_NEON`).
- **Upfront Zero-Copy `DMA-BUF` Reconciliation**: `fs_dmabuf_reconcile()` intersects alignment, tiling layout (`linear`/`tiled`/`F16Crouton_TCM`), and coherency attributes across participating engines *before* allocation; `fs_buffer_handoff()` enforces single-owner generation invariants (`FS_ERR_OWNERSHIP`), `DMA_BUF_IOCTL_SYNC` / `SYNC_FD`, and `fallback_copies == 0`.
- **Graceful Degradation**: Disabling GPU, NPU/TPU, or both degrades cleanly to remaining online accelerators with 100% numerical parity.

---

## Multi-Replica Cell Router (`fs_cell_router`) & TTFT Benchmark (`fs_cell_bench`)

`freesched` also provides a clean-room C11/C++17 multi-replica cell router ([`include/freesched/fs_cell_router.h`](include/freesched/fs_cell_router.h), [`src/fs_cell_router.cpp`](src/fs_cell_router.cpp)) and a multi-process HTTP/1.1 benchmark harness ([`tools/fs_cell_bench.cpp`](tools/fs_cell_bench.cpp)) targeting 3–4 node edge mini-cells (e.g., Pixel 10 over USB-C/HTTP) and **Target Architecture (Gated)** Cloud TPU (`v5e`/`v6e`) slices (pending steady-state Cloud TPU hardware benchmark gates):

- **Prefix-Block Affinity + TTL + Fenced Epoch IDs**: Deterministic chained 64-bit block hashing (`fs_cell_hash_tokens`) with a bounded LRU warm-replica affinity table, monotonic `affinity_ttl_ms` expiration, and fenced `epoch_id` invalidation (`fs_cell_router_advance_node_epoch`) for host-NIC/DRAM Spot slice preemption failover.
- **KV-Pressure-Aware Spillover**: Soft (`0.75`) and hard (`0.90`) KV occupancy watermarks plus optional `max_inflight_per_node` spill hot traffic to cooler replicas (`0` OOM rejections).
- **Prefill / Decode Role Pinning (`FS_CELL_POLICY_DISAGGREGATED`)**: Pins `FS_CELL_ROLE_PREFILL` and `FS_CELL_ROLE_DECODE` replicas to eliminate mixed `pp512` + `tg128` 1.5 GiB DMA-BUF weight-cache thrashing and decouple prefill TTFT from decode queueing, with graceful degraded fallback (`allow_role_fallback`). On Cloud TPU target architectures, **ICI is intra-slice** (`SparseCore` is compute/gather for paged-KV indexing, never a transport), and Spot preemption KV failover evacuates over **host NICs/DRAM** to a standby slice with fenced epoch IDs.
- **5-Class Miss Attribution (`client_prefix_mutation`)**: Separates `cold`, `server_routing`, `server_eviction_or_spill`, `server_alignment`, and `client_prefix_mutation` (mid-chat tool-schema/compaction drift), reporting exact `divergence_block_idx` and `client_invalidated_blocks`.

```bash
# Run local 4-process HTTP/1.1 comparison (round_robin vs prefix_affinity vs disaggregated)
./build/fs_cell_bench --profile tensor_g5 --repeats 3 --time-scale 0.04
./build/fs_cell_bench --profile cloud_tpu_v5e --repeats 3 --time-scale 0.25

# Plug in live external HTTP / USB-C backend endpoints with zero code changes
./build/fs_cell_bench --endpoints http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103,http://127.0.0.1:8104 --time-scale 1.0
```

See [`proof/cell-prefix-affinity-router/PROOF.md`](proof/cell-prefix-affinity-router/PROOF.md) for full calibrated multi-process results (`70.32%–73.80%` cache hit rate vs `12.83%–20.59%` round-robin, `62.6%–69.9%` miss-rate reduction, `1.41x–1.58x` effective tok/s/node, `1.47x–1.86x` lower p95 TTFT under `prefix_affinity`, and `0` DMA-BUF thrash events under disaggregation).

---

### Public KV scheduling simulations

`fs_cell_bench` can replay the same trace against these **memory traffic models, not hardware measurements**. One replica owns one memory pool. A single replica runs round-robin and prefix affinity only; a pair adds 1 prefill + 1 decode, and four replicas default to 2 + 2.

| `--profile` | Replica unit | Replicas | GB per replica | Memory GB/s | One-way handoff GB/s |
| --- | --- | ---: | ---: | ---: | ---: |
| `spark_1` | [DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), unified | 1 | 128 | 273 | — |
| `spark_2` | DGX Spark, direct ConnectX-7 pair | 2 | 128 | 273 | 25 |
| `mac_studio_m5_512gb` | [Mac Studio M5 Ultra](https://www.apple.com/mac-studio/specs/), unified | 1 | 512 | 1,200 | — |
| `gb300_superchip` | [Blackwell Ultra GPU](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/), HBM3e | 2 | 288 | 8,000 | 900 |
| `gb300_nvl72_4gpu` | Four-GPU subset of [GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/), HBM3e | 4 | 288 | 8,000 | 900 |

The simulator treats GB as decimal. It converts Spark's 200 Gb/s to 25 GB/s and assumes equal directions for 1.8 TB/s bidirectional NVLink. It charges a full prompt transfer on each cross-replica decode, even after a prefill hit. Neither Grace CPU memory nor other GPUs' HBM expands a replica's capacity.

The common synthetic workload reserves 32 GB for weights and 4 GB for scratch per replica. KV uses 128 KiB/token; `--kv-cap-blocks` can lower the remaining whole-block budget. Prompt and generation round up separately for admission. The model amortizes one weight read over 512 uncached prefill tokens or one decode token and reads each hit block once. It omits compute, protocol overhead and fabric contention. Compare hit rates, pinned routes and handoff bytes, not absolute throughput or TTFT.

```bash
./build/fs_cell_bench --profile spark_2 --sessions 1 --turns 3 --concurrency 1 --time-scale 0.001 --json
# Run all profile assertions, including capacity and invalid topology cases
FS_BUILD_DIR=build FS_REQUIRE_BINARIES=1 python3 -m unittest discover -s tests -p test_cell_profiles.py
```

---

## 60-Second Laptop Build & Test

Works out of the box on macOS and Linux using `FREESCHED_MOCK=1`:

```bash
# Make (zero external dependencies beyond clang/make)
make verify

# Run the Linux / ARM64 / host zero-copy DMA-BUF smoke tool directly
./build/freesched_dmabuf_smoke --profile laguna --json
```

Or with CMake + Ninja:

```bash
cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
FREESCHED_MOCK=1 ctest --test-dir build-cmake --output-on-failure
FREESCHED_MOCK=1 ./build-cmake/bench_heterogeneous
```

`make verify` runs:
1. Strict `-std=c11 -Wall -Wextra -Werror` and `-std=c++17 -Wall -Wextra -Werror` checks on `include/freesched.h` and `include/ggml_freesilicon.h`.
2. Pure C11 ABI suite (`test_c11_abi`).
3. Full C++17 unit & integration suite (`test_freesched`) covering topology, `DMA-BUF` ownership/race detection, heterogeneous prefill/attention/decode routing, bit-exact FP32/FP16/Q8_0/Q4_0 parity, graceful degradation, custom backend vtables, and the `ggml_freesilicon` adapter.
4. Heterogeneous laptop benchmark (`bench_heterogeneous`) and offline functional/ABI smoke checks (`twin/freesilicon-twin`).
5. Clean-room boundary audit (`./scripts/clean-room-audit.sh`).

---

## Offline Functional & ABI Smoke Validator (`twin/`)

`freesched` includes a zero-dependency offline validator ([`twin/freesilicon-twin`](twin/freesilicon-twin)) and sanitized released-chip receipts ([`twin/receipts/`](twin/receipts/)) so contributors can validate `DMA-BUF` routing, ABI invariants, SRAM/VTCM layout bounds, and mock numerical parity on any laptop without hardware attached:

```bash
# Run offline functional & ABI smoke verification
./twin/freesilicon-twin self-test

# Evaluate heterogeneous schedules against native compiled bench_heterogeneous
make bench
./twin/freesilicon-twin sched --target laguna --native --pretty
./twin/freesilicon-twin sched --target malibu --native --pretty
```

See [`docs/FREEHEXAGON.md`](docs/FREEHEXAGON.md), [`docs/FREEHEXAGON_HMX.md`](docs/FREEHEXAGON_HMX.md), [`twin/README.md`](twin/README.md), and [`CONTRIBUTING.md`](CONTRIBUTING.md) for clean-room rules and contributor issues.

---

## Stock Android Playbook

Running on a phone? [docs/ANDROID_PLAYBOOK.md](docs/ANDROID_PLAYBOOK.md) is the 60-second setup and operations guide: **Tier 1** unrooted, locked stock Android (16 KiB `arm64-v8a` Android AAR/JNI SDK, `.fspack` flash-streamed MoE, `AThermal_getThermalHeadroom()` thermal pacing, finite-dispatch Vulkan, and unprivileged `uid=2000` Android 16 `SM8850` proof) and **Tier 2** rooted direct EdgeTPU + zero-copy DMA-BUF, plus the prebuilt ARM64/AAR release checklist. Verify every documented host command offline with `./scripts/verify-android-playbook-smoke.sh`.

---

## ARM64 MTE Safety, `CONTPTE` DMA-BUF, Experimental Governors & Prefab AAR

See [`SUPPORTED.md`](SUPPORTED.md) for the platform support matrix and safety contracts.

- **`fs_mte`** ([`include/freesched/fs_mte.h`](include/freesched/fs_mte.h), [`src/fs_mte.c`](src/fs_mte.c), [`single_include/fs_mte.h`](single_include/fs_mte.h))
  - Read-only runtime detection via `PR_GET_TAGGED_ADDR_CTRL` (`56`) and `getauxval(AT_HWCAP2)` (`HWCAP2_MTE` bit 18 / `HWCAP2_MTE3` bit 29).
  - Pure bit-arithmetic tag-clean pointer helpers (`fs_mte_untag_ptr`, `fs_mte_ptr_tag`, `fs_mte_ptr_tbi_byte`, `fs_mte_is_granule_aligned`, `fs_mte_granule_align_up`, `fs_mte_ptr_equal_untagged`, `fs_mte_hash_ptr_untagged`) with zero TCF mutation (`FS_MTE_OPT_IN_UNSAFE_THREAD_DISABLE` defaults to `0`).
- **`fs_dmabuf_contpte`** ([`include/freesched/fs_dmabuf.h`](include/freesched/fs_dmabuf.h), [`src/fs_dmabuf_contpte.cpp`](src/fs_dmabuf_contpte.cpp), [`single_include/fs_contpte_heap.h`](single_include/fs_contpte_heap.h))
  - Runtime `/dev/dma_heap/system` + SELinux (`EACCES` / `ENOENT` / `ioctl` / `mmap`) probing via `fs_dmabuf_probe_contpte`, default-ON `system-uncached` rejection (`FS_DMABUF_ERR_UNCACHED_BLOCKED`), `64 KiB` (`CONTPTE`) / `2 MiB` alignment helpers, reusable pre-pinned arena, and silent aligned host fallback via `fs_dmabuf_contpte_alloc_or_fallback`.
- **`fs_governor`** ([`include/freesched/fs_governor.h`](include/freesched/fs_governor.h), [`src/fs_governor.cpp`](src/fs_governor.cpp))
  - Strictly gated behind BOTH compile-time `-DFS_GOV_EXPERIMENTAL=1` AND runtime `cfg.experimental_opt_in = true` (`ADPF` headroom curve + `83.33 ms` coalescing, `1 Hz` ARR idle scheduler hints, `LMKD <= 7.5 GiB` pinned admission + `O_DIRECT` guard, and `SVE2-PMULL` / `NEON-AES-CTR` cluster dispatcher).
- **`fs_probe`** ([`tools/fs_probe.cpp`](tools/fs_probe.cpp)): Emits structured JSON diagnostics (`os`, `arch`, `mte`, `dmabuf_contpte`, `selinux_probe`, `governor_experimental`).
- **Android Prefab AAR (`io.github.freesilicon:freesched-android`)**: Enable `buildFeatures { prefab = true }`, depend on `implementation("io.github.freesilicon:freesched-android:0.2.0")`, and consume `freesched::freesched` in CMake via `find_package(freesched REQUIRED CONFIG)`.
- **Single-Header `stb` Libraries**: Drop `single_include/fs_mte.h` (`#define FS_MTE_IMPLEMENTATION`) or `single_include/fs_contpte_heap.h` (`#define FS_CONTPTE_HEAP_IMPLEMENTATION`) directly into C11 or C++17 projects (on Linux/glibc in strict `-std=c11` mode, pass `-D_POSIX_C_SOURCE=200809L` or include before any libc header so `O_CLOEXEC` is exposed).

## License

Apache License 2.0 — see [LICENSE](LICENSE).
