<!--
Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
-->

# Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81`) Shader-Direct Tiled `AHardwareBuffer` <-> HMX Zero-Copy VLA Proof

Clean-room summary of released-chip hardware measurements on Snapdragon 8 Elite
Gen 5 (`SM8850`, Android 16, strict unprivileged `uid=2000`, `SELinux Enforcing=1`),
eliminating the v1 `17.88 ms` scalar DDR<->VTCM staging bottleneck around the
Hexagon `v81` HMX projection.

---

## 1. Architectural Optimizations Verified Live

1. **Persistent DSP Arena Mapping + 64-Byte Zero-Marshaling RPC (`MAP_ARENA` + `RUN_PROJ_VA`)**:
   Maps the single `16 MiB` `AHardwareBuffer` ONCE into the CDSP PD via
   `fastrpc_mmap` + `HAP_mmap2` (`map_method_used=1`), then dispatches every
   projection via a 64-byte `RUN_PROJ_VA` (`nIn=1, nOut=1`) RPC carrying only
   arena offsets — eliminating `4 MiB` per-frame FastRPC buffer marshaling.
2. **128-Byte HVX Dual-Issue `vmem` + 2D `l2fetch` DDR<->VTCM Streaming**:
   Replaces the v1 scalar `uint64_t` copy loop with 4x-unrolled 128-byte HVX
   vector streaming and `l2fetch` prefetching (`src/freehexagon_v81_tiled_kernels.S`,
   `src/freehexagon_v81_tiled_skel.c`), cutting total on-DSP data movement
   (`t_inv + t_a_load + t_c_store + t_flush`) from **`17.88 ms` to `159.5 us`**
   at `M=1024` (**`112x` reduction**; `46.1 GB/s` DDR->VTCM read, `59.4 GB/s`
   VTCM->DDR write).
3. **Coalesced 4-Row/Workgroup Adreno 840 Vulkan 1.2 Vision Stem**:
   `shaders/adreno840/vla_stem_crouton_tiled.comp` processes 4 rows per 64-lane
   workgroup with vectorized `f16vec4` RGBA loads, 4x stem weight reuse, and
   `packHalf2x16` 32-bit coalesced stores directly in `F16Crouton_TCM` layout
   (`128 B` consecutive cache lines per 32 lanes). The identical 4-row/WG
   vectorized stem (`vla_stem_rowmajor_tiled.comp`) is used for both `Arm B`
   and `Arm C2` so the GPU-only control runs at full speed with zero artificial
   slowdown.

---

## 2. Live `SM8850` Interleaved 3-Arm VLA Scoreboard (`150` Frames/Arm)

Mirrored clean-room receipt: `twin/receipts/sm8850-v81-tiled-vla-abc-calibrated.json`
and `python/freesilicon_twin/data/receipts/sm8850-v81-tiled-vla-abc-calibrated.json`.
Reproducible tool: `tools/sm8850_v81_tiled_vla_abc.c` +
`src/freehexagon_v81_tiled_skel.c` + `src/freehexagon_v81_tiled_kernels.S`.
Run parameters: `warmup=20`, `iters=150`, rotated arm order `(f + k) % 3`
every frame, `Adreno (TM) 840` (`subgroup_size=64`) + `Hexagon v81` HMX
(`hmx_used=true`, `sync_fd_used=true`, `used_hvx_copy=true`, `used_l2fetch=true`,
`uid=2000`, `SELinux Enforcing=1`).

| Shape | Arm | `p50` (`us`) | `p95` (`us`) | `FPS` | `stem` (`us`) | `handoff` (`us`) | `proj` (`us`) | `host_copy` | `nmse` | `mismatches` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M=256` | **A: Zero-Copy Shader-Tiled `AHardwareBuffer` + `v81` HMX** | **738.54** | **1,043.44** | **1,170.04** | 146.5 | 303.4 | 284.7 | **0 B** | `3.55e-7` | **0** |
| `M=256` | B: CPU-Staged Crouton Pack + `v81` HMX | 1,863.96 | 1,960.47 | 546.24 | 624.6 | 927.7 | 305.6 | 1.0 MiB | `5.86e-10` | 0 |
| `M=256` | C2: Adreno 840 GPU-Only (FP32-accum) | 2,037.60 | 2,173.85 | 487.44 | — | — | — | 0 B | `6.27e-10` | 0 |
| `M=1024` | **A: Zero-Copy Shader-Tiled `AHardwareBuffer` + `v81` HMX** | **1,595.78** | **1,710.68** | **624.94** | 223.9 | 475.6 | **894.6** | **0 B** | `3.59e-7` | **0** |
| `M=1024` | B: CPU-Staged Crouton Pack + `v81` HMX | 5,442.76 | 5,533.65 | 183.56 | 673.5 | 3,778.0 | 981.1 | 4.0 MiB | `5.53e-10` | 0 |
| `M=1024` | C2: Adreno 840 GPU-Only (FP32-accum) | 6,196.93 | 6,238.65 | 161.27 | — | — | — | 0 B | `5.53e-10` | 0 |

### Headline Speedups (Arm A `p50`)

| Shape | `A vs B` (CPU-Staged) | `A vs C2` (Adreno 840 GPU-Only) | `A vs v1 Baseline` (`proof/sm8850-v81-hmx`) |
| --- | ---: | ---: | ---: |
| `M=256` | **`2.5238x`** | **`2.7590x`** | **`6.3485x`** (`4,688.6 -> 738.5 us`) |
| `M=1024` | **`3.4107x`** | **`3.8833x`** | **`11.9419x`** (`19,056.6 -> 1,595.8 us`) |

---

## 3. Per-Phase On-DSP `19.2 MHz` `UTIMER` Breakdown (Arm A `p50`)

| Shape | `t_inv` (`us`) | `t_a_load` (`us`) | `t_hmx_gemm` (`us`) | `t_hmx_pure` (`us`) | `t_c_store` (`us`) | `t_flush` (`us`) | `t_dsp_total` (`us`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M=256` | `9.69` | `12.19` | `112.50` | `107.40` | `7.71` | `10.16` | `152.66` |
| `M=1024` | `39.01` | `45.52` | `451.51` | `430.99` | `35.31` | `39.69` | `613.39` |

### Honest Remaining Headroom Note
- On-DSP data movement (`t_inv + t_a_load + t_c_store + t_flush`) is now just
  **`159.5 us`** total at `M=1024` (`112x` faster than v1's `17.88 ms`).
- Under continuous interleaved GPU+DSP load, `t_hmx_pure` measured `430.99 us`
  at `M=1024` (compared to `92.87 us` in standalone isolated HMX runs), likely
  due to concurrent GPU+DSP power/thermal/clock contention or inner-loop
  scheduling — leaving another `~338 us` (`~1.26 ms` / `~800 FPS` E2E) of
  documented follow-up headroom.

---

## 4. Reproducible Offline Verification

```sh
# 1. C11/C++17 headers, full unit/mock test suite, and clean-room boundary audit
make clean && make verify

# 2. CMake + CTest verification
cmake -B build-cmake && cmake --build build-cmake -j && ctest --test-dir build-cmake --output-on-failure

# 3. Upstream LLVM Hexagon v81 3-PHDR tiled DSP skeleton build & ELF verification
FH_DOCKER_IMAGE=<arm64-llvm-image> bash scripts/build_freehexagon_v81_tiled_dsp.sh
```
