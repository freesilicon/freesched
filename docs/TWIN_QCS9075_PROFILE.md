<!--
Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
-->

# QCS9075 (Dragonwing IQ-9075) Calibrated freesilicon-twin Profile

Public, clean-room, physics-grounded digital-twin profile for the released
QCS9075 chip, exposed as target `iq9075` (aliases: `qcs9075`, `iq-9075`,
`qcom_iq9075`, `qcom-iq9075`). The model is parameterized only by released-chip
physical constants in `python/freesilicon_twin/data/profiles/iq9075.json` and by
sanitized measured benchmark curves in the calibration receipt. It contains no
private reverse-engineering notes and no vendor binary references.

Legacy `iq9075` specs that do not select a calibrated mode keep the original
SOLAR behavior unchanged. A calibrated mode is selected only when the target
resolves to `iq9075` **and** one of the following is present:

- `engine` in `{"htp", "adreno_vk", "dmabuf_3way"}`, or
- `op` in `{"VLUT4_GEMV", "DMABUF_3WAY_HANDOFF"}`, or
- any of `htp_count`, `dsp_threads`, `use_vtcm`, `clock_mode`, `include_rpc`,
  `batch_dispatches`, `handoff_buffers`, `handoff_stage`,
  `require_storage_8bit`.

All calibrated verdicts satisfy the `freesilicon.twin.v1` reward schema
(`validate_verdict() == []`), are deterministic, fail closed with a negative
reward on invalid or unsupported input, and report `twin_error_pct` whenever
`measured_hw_us` is supplied.

## Hardware envelope

| Domain | Physical envelope |
| --- | --- |
| Dual Hexagon HTP | Hexagon v73, 2 HTPs, 4 HVX units of 128 B per HTP (8 total), up to 4 DSP threads per HTP, 8.0 MiB VTCM per HTP (16.0 MiB total = `sram_limit_bytes`), 1.46 GHz TURBO_PLUS vs 1.13 GHz default clock, 4-bit LUT GEMV/GEMM, bit-exact reference outputs |
| Adreno 663 Vulkan | Vulkan 1.3.295 device, Vulkan 1.2 SPIR-V shaders, subgroup size 64, no 8-bit storage (`has_storage_8bit=false`), 16-bit storage, int8 dot product and shader float16 available, no cooperative matrix |
| 3-way DMA-BUF handoff | CPU (ARMv9) to Adreno Vulkan to Hexagon DSP zero-copy sharing at 3 reference buffers, zero host copies |
| System | 36 GB LPDDR5 with ECC, 76.8 GB/s peak memory bandwidth in the profile |

## Spec keys

Common keys follow the existing twin spec (`op`, `m`, `k`, `n`, `dtype`,
`measured_hw_us`, `nmse`, `max_abs_err`, `sram_bytes`, `fallback_copies`,
`ownership_race`, `require_zero_copy`). The reference shape for the calibrated
HTP and Adreno curves is `[M,1024] x [1024,1024]`; `k` and `n` default to
1024 in calibrated mode and `m` defaults to 1.

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `engine` | string | inferred | `htp`, `adreno_vk`, or `dmabuf_3way` |
| `htp_count` | int | 2 | Active HTPs, must be in 1..2 |
| `dsp_threads` | int | 4 | HVX threads per HTP, must be in 1..4 |
| `use_vtcm` | bool | true | Request VTCM residency (falls back to DDR when the working set does not fit) |
| `clock_mode` | string | `turbo_plus` | `turbo_plus` (1.46 GHz) or `default` (1.13 GHz); `turbo` / `default_clk` accepted as aliases |
| `include_rpc` | bool | false | Add one amortized host RPC dispatch to the on-DSP latency |
| `batch_dispatches` | int | 1 | Number of dispatches sharing one fixed RPC round trip (>= 1) |
| `handoff_buffers` | int | 3 | DMA-BUF buffer count for the handoff model (>= 1) |
| `handoff_stage` | string | `full` | `full` or one stage name (see below) |
| `require_storage_8bit` | bool | false | Reject on Adreno 663 fail-closed (`UNSUPPORTED_FEATURE`) |

Invalid `engine` or `clock_mode`, out-of-range `htp_count` / `dsp_threads`,
non-boolean flags, and `require_storage_8bit=true` on the Adreno domain all
return `valid=false` with a negative reward and code `INVALID_SPEC` or
`UNSUPPORTED_FEATURE`. No calibrated input raises.

## Domain 1: dual-HTP 4-bit LUT roofline

Constants (from `htp_calibration`): VTCM 8,388,608 B per HTP, sustained
per-HVX-thread throughput 18.66 GOPS (VTCM resident) or 17.94 GOPS (DDR),
LUT prologue work 0.90 ops per packed weight byte resident (LUT build and
staging descriptors, parallel over threads and HTPs) or 0.22 ops/byte when
streaming from DDR, thread contention factor 0.039, clocks 1460 / 1130 MHz,
RPC round trip 15.5 us per HTP and RPC marshal bandwidth 1.0 GB/s.

```text
ops           = 2 * M * K * N
weight_bytes  = K * N * 0.5                      (4-bit packed weights)
act_bytes     = M * (K + N) * 2                  (activation marshal bytes)
working_set   = weight_bytes + act_bytes         (or sram_bytes, if larger)
vtcm_limit    = vtcm_bytes_per_htp * htp_count
vtcm_resident = use_vtcm AND working_set <= vtcm_limit

peak = 18.66 if vtcm_resident else 17.94         GOPS per HVX thread
c    = 0.90  if vtcm_resident else 0.22          LUT prologue ops/byte
S(t) = t / (1 + 0.039 * (t - 1))                 HVX thread speedup (~3.58 at t = 4)
clk  = clock_mhz / 1460                          1.0 turbo, 0.774 default

compute_us = (ops + c * weight_bytes) / (peak * S(t) * htp_count * clk)
             with peak in GOPS giving microseconds via ops / (GOPS * 1000)
mem_us     = (weight_bytes + act_bytes) / effective_DDR_bandwidth
dsp_us     = max(compute_us, mem_us)

rpc_us     = (htp_count * 15.5 + (htp_count - 1) * sync_fd_fence_us)
             / batch_dispatches
             + act_bytes / rpc_marshal_bw / htp_count     (0 unless include_rpc)
twin_us    = dsp_us + rpc_us
```

Physical reading of the curves: two HTPs halve the work (2.0x), four HVX
threads reach about 3.58x rather than 4x, the default clock stretches compute
by 1460 / 1130, and at `M = 1` the VTCM path can be slightly slower than
streaming from DDR because its larger LUT prologue is not yet amortized; the
prologue term and the two sustained throughputs reproduce that crossover
without any per-shape lookup.

### VTCM vs DDR crossover

- `checks["vtcm_resident"]` is true only when `use_vtcm` is true and the
  working set fits within the *active* HTPs: 8.0 MiB for one HTP or
  16.0 MiB for two HTPs. `checks["working_set_bytes"]` and
  `checks["vtcm_limit_bytes"]` report both sides of the comparison and
  `checks["memory_path"]` is `VTCM` or `DDR`.
- Above the limit the kernel stays valid but streams from DDR: the model
  switches to the DDR throughput and prologue constant and sets
  `vtcm_resident=false`. Example: `K = N = 4096` has a packed weight working
  set of about 8.4 MiB, so it is resident with two HTPs and DDR-resident with
  one HTP. `K = 8192, N = 4096` exceeds both limits.

## Domain 2: Adreno 663 Vulkan roofline

The Adreno kernels are timed with GPU timestamps, so no host submit term is
added. Packed 32-bit int8 weights run the DP4A path and 16-bit `f16vec4`
weights run the FP16 path; 8-bit storage buffers do not exist on this device.

```text
ops         = 2 * M * K * N
bytes       = K * N * elem_bytes + M * K * elem_bytes + M * N * out_bytes
compute_us  = ops / sustained_peak     44.5 GOPS DP4A, 30.3 GFLOPS FP16
mem_us      = bytes / 8.65 GB/s        coalesced-wave DRAM roofline
twin_us     = max(compute_us, mem_us)
```

At `M = 1` both kernels sit on the 8.65 GB/s memory roofline; at `M = 16`
weight reuse moves them onto the compute roofline. `checks["bottleneck"]`
reports which side binds. `dtype` selects the path: `INT8` family for DP4A
(1 byte/weight, 4 byte int32 output) and `FP16` / `F16` for FP16
(2 byte/weight and output); other dtypes fail closed.

## Domain 3: 3-way zero-copy DMA-BUF handoff

Per-stage latencies at the 3-buffer reference. Stages marked per-buffer scale
linearly with `handoff_buffers / 3`; fence and readback stages are
per-submission and stay fixed. `handoff_stage=full` sums all stages.

| Stage | Reference latency (us) | Scaling |
| --- | ---: | --- |
| `dma_heap_alloc` | 162.0 | per buffer |
| `dma_buf_sync` | 3.0 | per buffer |
| `vk_dmabuf_import` | 284.6 | per buffer |
| `sync_fd_fence` | 37.0 | fixed |
| `fastrpc_mem_map` | 1342.9 | per buffer |
| `fastrpc_mem_unmap` | 613.1 | per buffer |
| `cpu_readback_sync` | 47.8 | fixed |
| `full` (sum, 3 buffers) | 2490.4 | zero host copies |

The same 37.0 us sync-fd fence constant also prices the extra serialization
of a second HTP dispatch in the `include_rpc` wall model. Full-handoff SOL is
the unavoidable synchronization floor (`dma_buf_sync + sync_fd_fence +
cpu_readback_sync`).

## Calibration accuracy

Receipts (identical bytes):

- `twin/receipts/qcs9075-iq9075-calibrated.json`
- `python/freesilicon_twin/data/receipts/qcs9075-iq9075-calibrated.json`

HTP on-DSP points use the 19.2 MHz DSP timer; wall points add one host RPC
dispatch; Adreno points are GPU-timestamp p50 values; handoff points are
per-stage host latencies at 3 buffers plus their full sum.

Overall MAPE is **1.285%** (fraction 0.01285) across all 36 points, against a
receipt requirement of `max_mape_pct = 0.10`. Per-domain MAPE: `htp_vtcm`
0.93%, `htp_ddr_turbo` 0.19%, `htp_ddr_default` 4.44%, `htp_wall_rpc` 2.37%,
`adreno_vulkan` 0.34%, `dmabuf_3way` 0.00%. Latencies in microseconds.

| Point | Group | Measured | Predicted | Abs error |
| --- | --- | ---: | ---: | ---: |
| htp_vlut4_m1_h1_t1_vtcm_turbo_dsp | htp_vtcm | 137.760 | 137.675 | 0.06% |
| htp_vlut4_m1_h2_t1_vtcm_turbo_dsp | htp_vtcm | 68.958 | 68.837 | 0.18% |
| htp_vlut4_m1_h1_t4_vtcm_turbo_dsp | htp_vtcm | 36.927 | 38.446 | 4.11% |
| htp_vlut4_m1_h2_t4_vtcm_turbo_dsp | htp_vtcm | 19.792 | 19.223 | 2.87% |
| htp_vlut4_m16_h1_t1_vtcm_turbo_dsp | htp_vtcm | 1823.698 | 1823.488 | 0.01% |
| htp_vlut4_m16_h2_t1_vtcm_turbo_dsp | htp_vtcm | 911.927 | 911.744 | 0.02% |
| htp_vlut4_m16_h1_t4_vtcm_turbo_dsp | htp_vtcm | 508.802 | 509.209 | 0.08% |
| htp_vlut4_m16_h2_t4_vtcm_turbo_dsp | htp_vtcm | 254.896 | 254.605 | 0.11% |
| htp_vlut4_m1_h1_t1_ddr_turbo_dsp | htp_ddr_turbo | 123.385 | 123.328 | 0.05% |
| htp_vlut4_m1_h2_t1_ddr_turbo_dsp | htp_ddr_turbo | 61.823 | 61.664 | 0.26% |
| htp_vlut4_m16_h1_t1_ddr_turbo_dsp | htp_ddr_turbo | 1876.979 | 1876.799 | 0.01% |
| htp_vlut4_m16_h2_t1_ddr_turbo_dsp | htp_ddr_turbo | 942.656 | 938.400 | 0.45% |
| htp_vlut4_m1_h1_t1_ddr_default_dsp | htp_ddr_default | 171.042 | 159.343 | 6.84% |
| htp_vlut4_m1_h2_t1_ddr_default_dsp | htp_ddr_default | 84.219 | 79.672 | 5.40% |
| htp_vlut4_m16_h1_t1_ddr_default_dsp | htp_ddr_default | 2354.010 | 2424.891 | 3.01% |
| htp_vlut4_m16_h2_t1_ddr_default_dsp | htp_ddr_default | 1182.708 | 1212.445 | 2.51% |
| htp_vlut4_m1_h1_t1_vtcm_turbo_wall_rpc | htp_wall_rpc | 172.877 | 157.271 | 9.03% |
| htp_vlut4_m1_h2_t1_vtcm_turbo_wall_rpc | htp_wall_rpc | 139.168 | 138.885 | 0.20% |
| htp_vlut4_m1_h1_t4_vtcm_turbo_wall_rpc | htp_wall_rpc | 58.001 | 58.042 | 0.07% |
| htp_vlut4_m1_h2_t4_vtcm_turbo_wall_rpc | htp_wall_rpc | 90.596 | 89.271 | 1.46% |
| htp_vlut4_m16_h1_t1_vtcm_turbo_wall_rpc | htp_wall_rpc | 1915.478 | 1904.524 | 0.57% |
| htp_vlut4_m16_h2_t1_vtcm_turbo_wall_rpc | htp_wall_rpc | 1015.755 | 1012.512 | 0.32% |
| htp_vlut4_m16_h1_t4_vtcm_turbo_wall_rpc | htp_wall_rpc | 590.280 | 590.245 | 0.01% |
| htp_vlut4_m16_h2_t4_vtcm_turbo_wall_rpc | htp_wall_rpc | 331.274 | 355.373 | 7.27% |
| adreno663_dp4a_gemv_m1 | adreno_vulkan | 121.356 | 121.815 | 0.38% |
| adreno663_fp16_gemv_m1 | adreno_vulkan | 244.326 | 242.919 | 0.58% |
| adreno663_dp4a_gemm_m16 | adreno_vulkan | 755.993 | 754.032 | 0.26% |
| adreno663_fp16_gemm_m16 | adreno_vulkan | 1108.841 | 1107.407 | 0.13% |
| dmabuf_3way_stage_dma_heap_alloc | dmabuf_3way | 162.000 | 162.000 | 0.00% |
| dmabuf_3way_stage_dma_buf_sync | dmabuf_3way | 3.000 | 3.000 | 0.00% |
| dmabuf_3way_stage_vk_dmabuf_import | dmabuf_3way | 284.600 | 284.600 | 0.00% |
| dmabuf_3way_stage_sync_fd_fence | dmabuf_3way | 37.000 | 37.000 | 0.00% |
| dmabuf_3way_stage_fastrpc_mem_map | dmabuf_3way | 1342.900 | 1342.900 | 0.00% |
| dmabuf_3way_stage_fastrpc_mem_unmap | dmabuf_3way | 613.100 | 613.100 | 0.00% |
| dmabuf_3way_stage_cpu_readback_sync | dmabuf_3way | 47.800 | 47.800 | 0.00% |
| dmabuf_3way_full_handoff_3buf | dmabuf_3way | 2490.400 | 2490.400 | 0.00% |

The largest residuals are the single-dispatch host RPC wall point at
`M = 1` (host dispatch latency is the noisiest measured quantity) and the
default-clock `M = 1` DDR points; both stay below the 10% receipt bound.

## Reproduction

```sh
# Unit and calibration tests (unittest, also collected by pytest)
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m unittest tests.test_twin_qcs9075 -v

# Twin CLI: legacy Tensor G5 receipt (default) and QCS9075 receipt
./twin/freesilicon-twin self-test
./twin/freesilicon-twin verify-receipt
./twin/freesilicon-twin verify-receipt --target iq9075
./twin/freesilicon-twin verify-receipt --receipt twin/receipts/qcs9075-iq9075-calibrated.json

# Score one calibrated kernel from the command line
./twin/freesilicon-twin score '{"op":"VLUT4_GEMV","m":16,"k":1024,"n":1024,"engine":"htp","htp_count":2,"dsp_threads":4,"use_vtcm":true,"clock_mode":"turbo_plus","include_rpc":true}' --target iq9075 --pretty

# Full repository gate, including the clean-room audit
make clean && make verify && make clean
```

Python API:

```python
from freesilicon_twin import load_profile, score_kernel, verify_sol_receipt

profile = load_profile("iq9075")
assert profile["sram_limit_bytes"] == 16777216

receipt = score_kernel(
    {
        "op": "VLUT4_GEMV", "m": 1, "k": 1024, "n": 1024,
        "engine": "htp", "htp_count": 1, "dsp_threads": 4,
        "use_vtcm": True, "clock_mode": "turbo_plus",
        "include_rpc": True, "measured_hw_us": 58.001,
    },
    target="iq9075",
)
assert receipt.valid and receipt.checks["vtcm_resident"]

result = verify_sol_receipt(target="iq9075")
assert result["valid"] and result["mape_pct"] < 0.05
```
