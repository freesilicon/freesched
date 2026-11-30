<!--
Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
-->

# Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81`) HMX FP16 & Adreno 840 `AHardwareBuffer` Zero-Copy VLA Proof

Clean-room summary of released-chip hardware bring-up and calibration on
Snapdragon 8 Elite Gen 5 (`SM8850`, Android 16, strict unprivileged `uid=2000`,
`SELinux Enforcing=1`), built purely with upstream LLVM (`hexagonv81`,
`3-PHDR` freestanding ELF, zero vendor SDKs).

---

## 1. Key Clean-Room Bring-Up Findings (`Hexagon v81` HMX)

1. **Unified Power Context & `HAP_power_set_HMX_v2` (`type=14`)**: On `v75+`
   chipsets with an independent HMX clock rail, voting `HAP_power_set_apptype`,
   `DCVS_v3`, `HVX`, and `HAP_power_set_HMX_v2` on **one shared power context**
   (after CRM VTCM/HMX acquisition) cleanly enables HMX power and clocks
   (`hmx_mode_used=1`, `0` resets, `pwr_off_rc=0`).
2. **CRM `compute_resource_hmx_unlock(ctx_id)` & Single-Page VTCM Parameter**:
   Passing the acquired `context_id` to `compute_resource_hmx_unlock(ctx_id)`
   and configuring `compute_resource_attr_set_vtcm_param_v2` with matching
   single-page size (`8 MiB`) yields clean `lock_rc=0`, `unlock_rc=0`, and
   `release_rc=0`.
3. **FP16 HMX Systolic ISA Continuity (`v73 == v81`)**: Clean-room FP16 HMX
   microkernels (`src/freehexagon_v81_hmx_fp16.S`) and `F16Crouton_TCM` tile
   layouts execute bit-exact on `v81` (`0` mismatches, `0` NaN/Inf, hardware
   ReLU `cvt_ctrl=0x0` verified alongside `cvt_ctrl=0x2` NOP).
4. **128-Byte HVX Lock Mode**: `QURT_HVX_MODE_128B = 1` passes `hvx_lock_rc=0`
   with exact checksum `26560` across `8x 128B` HVX units.

---

## 2. Live `SM8850` Hexagon `v81` HMX FP16 Systolic Scoreboard

Mirrored receipt: `twin/receipts/sm8850-v81-hmx-calibrated.json` and
`python/freesilicon_twin/data/receipts/sm8850-v81-hmx-calibrated.json`.
Pure on-DSP HMX compute timed via the `19.2 MHz` hardware timer (`UTIMER`)
and `Q6` `UPCYCLE` (`1823.97 MHz` under `HMX_v2 MAX`, `8 MiB` VTCM, `uid=2000`,
`SELinux Enforcing=1`).

| Shape (`M x N x K`) | Pure HMX (`us`) | Throughput (`TFLOPS`) | `FLOPs / Q6-cycle`\* | `max_abs_err` | `nmse` | `mismatches` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `32 x 1024 x 1024` | `2.969` | `22.6051` | `12,324.86` | `0.0` | `0.0` | **0** |
| `256 x 1024 x 1024` | `23.177` | `23.1639` | `12,690.48` | `0.0` | `0.0` | **0** |
| `512 x 1024 x 1024` | **`46.302`** | **`23.1899`** | **`12,701.14`** | `0.0` | `0.0` | **0** |
| `1024 x 1024 x 1024` | `92.865` | `23.1249` | `12,674.46` | `0.0` | `0.0` | **0** |

\* `12,701.14 FLOPs/Q6-cycle` is reported strictly against the observed
`1.824 GHz` Q6 `UPCYCLE` counter (`46.302 us` UTIMER -> `23.1899 TFLOPS`) and
reflects `v81`'s systolic width and/or independent `HMX_v2` clock rail without
assuming an unmeasured internal HMX clock frequency.

---

## 3. Live `SM8850` Adreno 840 <-> Hexagon `v81` `AHardwareBuffer` Zero-Copy VLA Scoreboard

Mirrored receipt: `twin/receipts/sm8850-v81-ahb-vla-calibrated.json` and
`python/freesilicon_twin/data/receipts/sm8850-v81-ahb-vla-calibrated.json`.
Reproducible tool: `tools/sm8850_v81_vla_ahb.c` + `shaders/adreno840/vla_*.comp`
+ `src/freehexagon_v81_hmx_skel.c`.
Single persistent `16 MiB` `AHardwareBuffer` (`AHARDWAREBUFFER_FORMAT_BLOB`)
imported into `Adreno (TM) 840` (`subgroup_size=64`) via
`VK_ANDROID_external_memory_android_hardware_buffer` and mapped into CDSP via
`fastrpc_mmap` + `remote_register_buf_attr` (`warmup=10`, `iters=60`, rotated
arm order every frame, `hmx_used=true`, `sync_fd_used=true`, `uid=2000`,
`SELinux Enforcing=1`).

| Shape | Arm | `p50` (`us`) | `p95` (`us`) | `FPS` | `stem` (`us`) | `handoff` (`us`) | `proj` (`us`) | `hmx_utimer` (`us`) | `host_copy` | `nmse` | `mismatches` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M=256` | **A: Zero-Copy `AHardwareBuffer` + `SYNC_FD`** | **4,688.6** | **5,341.6** | **211.73** | 322.9 | 546.5 | 3,822.8 | 23.49 | **0 B** | `5.86e-10` | **0** |
| `M=256` | B: CPU-Staged Crouton Pack | 5,947.3 | 7,948.3 | 165.67 | 1,067.3 | 962.9 | 3,897.7 | 23.54 | 1.0 MiB | `5.86e-10` | 0 |
| `M=256` | C: Adreno 840 GPU-Only (FP32-accum) | 2,490.7 | 2,616.7 | 406.26 | — | — | — | — | 0 B | `6.27e-10` | 0 |
| `M=1024` | **A: Zero-Copy `AHardwareBuffer` + `SYNC_FD`** | **19,056.6** | **23,083.0** | **53.11** | 335.2 | 683.4 | 17,972.1 | 93.75 | **0 B** | `5.53e-10` | **0** |
| `M=1024` | B: CPU-Staged Crouton Pack | 22,419.8 | 26,268.8 | 44.47 | 1,025.4 | 3,870.9 | 17,590.8 | 93.70 | 4.0 MiB | `5.53e-10` | 0 |
| `M=1024` | C: Adreno 840 GPU-Only (FP32-accum) | 6,580.8 | 6,729.9 | 152.72 | — | — | — | — | 0 B | `5.53e-10` | 0 |

### Honest Architectural Breakdown & Next Cliff
- **Zero-Copy Handoff Win**: Direct `F16Crouton_TCM` emission from Adreno 840
  into the shared `AHardwareBuffer` + `SYNC_FD` slashes `stem + handoff` by
  **`4.81x`** at `M=1024` (`1,018.6 us` vs `4,896.3 us`) and beats CPU-staged
  end-to-end by **`1.27x` p50 / `1.49x` p95** at `M=256` (`0 B` host copy,
  `0` mismatches, `nmse <= 6.27e-10` across all arms).
- **Measured Scalar DDR<->VTCM Cliff**: At `M=1024`, **`99.5%`** of `proj_p50`
  (`17.88 ms` out of `17.97 ms`, around a `93.75 us` HMX GEMM) is spent in
  scalar `uint64_t` DDR<->VTCM staging and FastRPC buffer marshaling. Replacing
  scalar copies with 128-byte HVX/L2-DMA streaming over persistent mapped DSP
  VAs is the primary follow-up to bring heterogeneous `Adreno 840 + v81 HMX`
  end-to-end latency down toward `~1.1 ms`.

---

## 4. Reproducible Offline Verification

```sh
# 1. C11/C++17 headers, full test & mock suite, and clean-room boundary audit
make clean && make verify

# 2. CMake + CTest verification
cmake -B build-cmake && cmake --build build-cmake -j && ctest --test-dir build-cmake --output-on-failure

# 3. Upstream LLVM Hexagon v81 3-PHDR DSP skeleton build & ELF verification
FH_DOCKER_IMAGE=<arm64-llvm-image> bash scripts/build_freehexagon_v81_hmx_dsp.sh
```
