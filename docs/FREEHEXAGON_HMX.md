# FreeHexagon v73 HMX Systolic FP16 Matrix Engine

Clean-room, zero-SDK FP16 systolic matrix multiplication runtime for Qualcomm
Hexagon v73 HMX units (Single-HTP `cdsp0` and Dual-HTP `cdsp0+cdsp1` 2x HMX),
compiled with upstream LLVM 18+ (`--target=hexagon -mcpu=hexagonv73 -mhvx
-mhvx-length=128b`).

## Components

| Path | Role |
| --- | --- |
| `include/freehexagon_hmx_abi.h` | Shared fixed-layout C11/C++17 wire ABI (32-bit DSP / 64-bit host) |
| `src/freehexagon_hmx_fp16.S` | Hexagon v73 HMX FP16 `32x32` and multi-tile systolic microkernels |
| `src/freehexagon_hmx_skel.c` | Freestanding 3-PHDR DSP skeleton + VTCM crouton/weight tile packers + host mock |
| `tools/freehexagon_hmx_bench.c` | Single/Dual-HTP runner, `cvt_ctrl` falsification probes, and CPU FP16 oracle |
| `tests/test_freehexagon_hmx.c` | Hermetic C11 unit tests for ABI, tile swizzle bijections, linear/ReLU parity |
| `scripts/build_freehexagon_hmx_dsp.sh` | Reproducible upstream-LLVM Hexagon v73 ELF build + disassembly verifier |

## VTCM Tile Layout & Lifecycle

All HMX FP16 operands reside in 2048-byte-aligned VTCM tiles (`8 MiB` per HTP,
`16 MiB` total across dual HTPs):

- **Activation & output tile (`32x32` FP16, `2048 B`):**
  `crouton_idx(m, c) = (((m >> 2) & 7) << 7) | (((m >> 1) & 1) << 6) | ((c & 31) << 1) | (m & 1)`
- **Weight tile (`32x32` FP16, `2048 B`):**
  `weight_idx(ic, oc) = (((ic >> 1) & 15) << 6) | ((oc & 31) << 1) | (ic & 1)`
- **Post-op scale/bias block (`256 B`, 256-byte aligned):**
  32 FP16 scale entries (`0x00003c00` = `1.0`) followed by 32 FP16 bias entries.
- **Post-op activation control (`cvt_ctrl`):**
  `0x02` = linear NOP, `0x00` = fused hardware ReLU.
- **Resource lifecycle:** DCVS v3 turbo clocks -> HMX power-on -> `compute_resource_acquire`
  (`8 MiB` VTCM + HMX flag) -> `compute_resource_hmx_lock` -> `syncht` + HMX
  systolic loop + `syncht` -> `compute_resource_hmx_unlock` ->
  `compute_resource_release` -> HMX power-off.

## Reproducible Build & Offline Self-Test

```sh
# Build and run all host tests (including test_freehexagon_hmx and --self-test)
make verify

# Run the standalone offline mock self-test (single + dual HTP, linear + ReLU)
./build/freehexagon_hmx_bench --self-test

# Build and verify the freestanding Hexagon v73 HMX DSP skeleton
# (native hexagon-capable clang, or via FH_DOCKER_IMAGE=<image>)
./scripts/build_freehexagon_hmx_dsp.sh
```

## Observed QCS9075 Live-Silicon Verification (Sanitized)

Measured on a QCS9075 dual-HTP platform (`1.459 GHz` Turbo, `8 MiB` VTCM per
HTP = `16 MiB` total, zero vendor ML SDK). All 11 live tests (3 signed
`32x32x32` `cvt_ctrl` probes + 8 single/dual-HTP GEMM benchmarks) matched the
CPU FP16 reference with **`0` mismatches, `max_abs_err = 0`, `nmse = 0`**, and
zero resets.

### Stage 1: Signed `32x32x32` FP16 `cvt_ctrl` Verification (`cdsp0`)

| Probe | `cvt_ctrl` | On-DSP (`us`) | Positive (`+4.0` ref) | Negative (`-4.0` / `0.0` ref) | Mismatches |
| --- | --- | ---: | ---: | ---: | ---: |
| Linear NOP | `0x02` | `0.625` | `+4.0000` | `-4.0000` | `0` |
| Linear NOP (bit 7) | `0x82` | `0.156` | `+4.0000` | `-4.0000` | `0` |
| Fused HW ReLU | `0x00` | `0.104` | `+4.0000` | `0.0000` | `0` |

### Stage 2: Single-HTP (`cdsp0`) & Dual-HTP (`cdsp0+cdsp1`, 2x HMX) FP16 GEMM

| Shape (`M x N x K`) | Mode | Iters | On-DSP (`us`) | Wall (`us`) | Throughput (`TFLOPS`) | Mismatches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `32 x 1024 x 1024` | Single-HTP `cdsp0` | 50 | `11.250` | `217.024` | `5.9652` | `0` |
| `32 x 1024 x 1024` | Dual-HTP `cdsp0+1` (2x HMX) | 50 | **`5.625`** | `158.287` | **`11.9305`** | `0` |
| `64 x 1024 x 1024` | Single-HTP `cdsp0` | 50 | `22.500` | `255.235` | `5.9652` | `0` |
| `64 x 1024 x 1024` | Dual-HTP `cdsp0+1` (2x HMX) | 50 | **`11.250`** | `218.573` | **`11.9305`** | `0` |
| `256 x 1024 x 1024` | Single-HTP `cdsp0` | 30 | `89.844` | `782.848` | `5.9756` | `0` |
| `256 x 1024 x 1024` | Dual-HTP `cdsp0+1` (2x HMX) | 30 | **`44.948`** | `564.145` | **`11.9443`** | `0` |
| `1024 x 1024 x 1024` | Single-HTP `cdsp0` | 20 | `359.323` | `3129.096` | `5.9765` | `0` |
| `1024 x 1024 x 1024` | Dual-HTP `cdsp0+1` (2x HMX) | 20 | **`179.688`** | `1987.225` | **`11.9512`** | `0` |

Sustained dual-HTP throughput reaches **`11.9512 TFLOPS`** (`2.000x` scaling
across both HMX engines, `99.98%` of theoretical `2 x 4096 FP16 FLOPs/cycle` at
`1.459 GHz`).
