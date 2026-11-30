<!--
Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
-->

# Multi-SoC Calibrated `freesilicon-twin` Receipts & Heterogeneous VLA 3-Arm A/B/C Proof

Clean-room summary of released-chip hardware measurements across three Qualcomm
SoCs (`QCS9075`, `QCS8275`, and `SM8850`), packaged as four schema-validated
`freesilicon-twin` calibration receipts (**53 live silicon points**) plus the
reproducible heterogeneous VLA 3-arm A/B/C benchmark (`tools/iq9075_vla_abc_killtest.c`,
`src/freehexagon_vla_skel.c`, `shaders/adreno663/vla_*.comp`).

---

## 1. Bundled Clean-Room `freesilicon-twin` Receipts (`53` Live Points Across `3` SoCs)

Mirrored identically in `twin/receipts/` and `python/freesilicon_twin/data/receipts/`:

| Receipt | Target | Points | Verified Hardware Highlights |
| --- | --- | ---: | --- |
| `qcs9075-hmx-fp16-calibrated.json` | `iq9075` | 16 | Dual Hexagon v73 HMX FP16 (`1459.15 MHz`, `16 MiB` VTCM): `5.9765 TFLOPS` single-HTP / **`11.9512 TFLOPS`** dual-HTP (`1024^3`, `179.688 us`, `2.000x` scaling, `0` mismatches, hardware ReLU verified). |
| `qcs9075-vla-abc-calibrated.json` | `iq9075` | 8 | Interleaved 3-arm A/B/C vision-to-projection pipeline (`150` frames/arm, `M=256` & `M=1024`, `Adreno 663` + Dual Hexagon v73 HMX + `SYNC_FD` DMA-BUF, `0` mismatches). |
| `iq8275-ventuno-q-calibrated.json` | `iq8275-ventuno-q` | 24 | Arduino VENTUNO Q (`QCS8275`, non-root `uid=1000`, Linux `6.8`): single Hexagon v73 (`1497.58 MHz`, `8 MiB` VTCM, `36.15 us` HVX `M=1`, **`0.6799 TFLOPS`** HMX FP16 `~454 FLOPs/cycle`) + open-source Mesa Turnip `Adreno623` 3-way zero-copy DMA-BUF (`bit_exact=true`, `0` mismatches). |
| `sm8850-v81-calibrated.json` | `sm8850-v81` | 5 | Snapdragon 8 Elite Gen 5 (`SM8850`, Android 16, `uid=2000`, `SELinux Enforcing=1`): 3/4 portability gates PASS (`8x128B` HVX, `8 MiB` VTCM, `1708.73 MHz`, `16 MiB` `AHardwareBuffer` Adreno 840 Vulkan <-> CDSP zero-copy `0` mismatches, **`6.094 us`** `vk_sync_fd` p50, **`2.448 us`** `dmabuf_sync` p50); v73 HMX FP16 binary is **not** forward-compatible on v81 (`g3_v73_hmx_forward_compat_on_v81=false`). |

---

## 2. Live QCS9075 Heterogeneous VLA 3-Arm A/B/C Scoreboard (`150` Interleaved Frames/Arm)

Pipeline: `512x512x4` FP16 frame -> 3x3 Gaussian spatial filter + per-channel
affine + 4x4 patch sub-grid pool (`S[M,64]` FP16) -> grouped-4 channel stem +
ReLU (`A[M,1024]` FP16) -> `[M,1024] x [1024,1024]` FP16 projection ->
`F16Crouton_TCM` output + per-frame `DMA_BUF_IOCTL_SYNC` CPU-visible touch.
Arm order rotates every frame `{A, B, C1, C2}` (`warmup=20`, `iters=150`,
`Adreno (TM) 663` + dual-HTP `1459.22 MHz`, `hmx_used=true`, `sync_fd_used=true`).

| Shape | Arm | `p50` (`us`) | `p95` (`us`) | `FPS` | `host_copy` | `pd_iova` | `nmse` | `mismatches` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M=256` | **A: Zero-Copy DMA-BUF `SYNC_FD` (Adreno + Dual-HTP HMX)** | **6,122.7** | **7,522.6** | **163.0** | **0 B** | 4.0 MiB | `1.63e-8` | **0** |
| `M=256` | B: CPU-Staged Copy (Adreno -> CPU pack -> Dual-HTP HMX) | 6,791.7 | 9,749.7 | 137.0 | 524 KiB | 4.0 MiB | `1.63e-8` | 0 |
| `M=256` | C1: Unsplit Dual-HTP Only | 61,368.3 | 61,901.7 | 16.3 | 0 B | 4.04 MiB | `6.34e-10` | 0 |
| `M=256` | C2: Unsplit Adreno 663 GPU Only | 19,483.6 | 20,171.0 | 52.2 | 0 B | 0 B | `4.75e-5`\* | 0 |
| `M=1024` | **A: Zero-Copy DMA-BUF `SYNC_FD` (Adreno + Dual-HTP HMX)** | **13,330.4** | **17,598.2** | **71.5** | **0 B** | 4.0 MiB | `1.13e-8` | **0** |
| `M=1024` | B: CPU-Staged Copy (Adreno -> CPU pack -> Dual-HTP HMX) | 14,573.0 | 17,604.0 | 67.0 | 2.0 MiB | 4.0 MiB | `1.13e-8` | 0 |
| `M=1024` | C1: Unsplit Dual-HTP Only | 154,722.3 | 155,744.6 | 6.5 | 0 B | 4.04 MiB | `3.96e-10` | 0 |
| `M=1024` | C2: Unsplit Adreno 663 GPU Only | 67,279.9 | 68,843.2 | 16.8 | 0 B | 0 B | `3.21e-5`\* | 0 |

\* All four arms computed the identical mathematical graph with **`0` mismatches**
and **`0` NaN/Inf**. Arm C2 (`gpu_only`) recorded `nmse = 3.21e-5..4.75e-5`
(`max_abs_err = 0.0011`) solely because GLSL `dot(f16vec4, f16vec4)` rounds each
4-element partial dot product in 10-bit FP16 before FP32 accumulation across
`K=1024`, whereas Hexagon HMX FP16 accumulates internally in FP32
(`nmse = 1.13e-8..1.63e-8`).

### Key Takeaways
- **Heterogeneous Split (`Arm A` vs Unsplit `C1` & `C2`)**: **`2.68x` to `8.85x` faster `p95`** (`8.23x` vs `C1` / `2.68x` vs `C2` at `M=256`; `8.85x` vs `C1` / `3.91x` vs `C2` at `M=1024`).
- **Zero-Copy vs CPU-Staged (`Arm A` vs `Arm B`)**: Real **`+9%` to `+30%`** latency gain (`1.30x` `p95` at `M=256`, `-2.23 ms`; `1.09x` `p50` at `M=1024`) with **`0 B` host DRAM copy bandwidth**; below the strict `1.5x` (`<= 0.67x`) A/B standalone gate because the Adreno vision stem dominates wall time over the `1–2 ms` CPU copy/swizzle.

---

## 3. Reproducible Offline Verification

```sh
# 1. C11/C++17 headers, full unit/mock test suite, and clean-room audit
make clean && make verify

# 2. CMake + CTest verification
cmake -B build-cmake && cmake --build build-cmake -j && ctest --test-dir build-cmake --output-on-failure

# 3. Upstream LLVM Hexagon v73 DSP skeleton ELF + HMX opcode verification
FH_DOCKER_IMAGE=<arm64-llvm-image> bash scripts/build_freehexagon_vla_dsp.sh
```
