# SOLAR Unpack/Staging Selector

`freesilicon/freesched#3` — SOLAR-calibrated heterogeneous backend selector
for MoE expert unpacking/staging and compute routing into shared `DMA-BUF`
buffers. **ARMv9 CPU (NEON on aarch64, scalar portable fallback) is the
default backend and the permanent fallback.**

## Files

- `include/fs_solar_selector.h` — public C11/C++17 ABI (additive; the frozen
  `include/freesched.h` is untouched).
- `src/fs_solar_selector.cpp` — selector, roofline estimator, CPU unpack
  kernels, micro-benchmark calibration, JSON emission.
- `tests/test_solar_selector.cpp` — unit tests (7 groups, all host-only).
- `Makefile` / `CMakeLists.txt` — minimal additive wiring only.

## CPU default & guarantee

The CPU path unpacks `Q8_0`/`Q4_0` blocks into a contiguous FP32 staging
buffer (the host-mapped view of a `DMA-BUF` staging buffer) with **zero GPU
dependency**. It works on headless/no-GPU boots and is the fallback for
every failure mode below. On `__aarch64__` the kernels use NEON intrinsics
(`arm_neon.h`); elsewhere the scalar reference runs. SVE2 is not required:
the contract is "NEON **or** scalar portable fallback", and both paths are
bit-exact with each other (see test 6a, which memcmps against an independent
scalar reference — including nibble order: low nibbles at lanes 0..15, high
nibbles at lanes 16..31).

Entry points:

- `fs_solar_cpu_unpack_q8_0` / `fs_solar_cpu_unpack_q4_0` — dequantize into
  `float*`.
- `fs_solar_cpu_unpack_staging` — bounded variant with capacity checks
  (`FS_ERR_INVALID_ARG` on overflow, `FS_ERR_UNSUPPORTED` on non-Q/F32
  dtypes).
- `fs_solar_stage_into_dmabuf` — stages at a byte offset into an
  `fs_dmabuf_t` host-mapped staging buffer, range-checked against
  `buf->size`.

## Calibration profile

`fs_solar_calibration_t` captures the per-SoC SOLAR constants:

| Field | Meaning |
| --- | --- |
| `cpu_gflops_fp16`, `cpu_mem_bw_gbps` | CPU peak throughput (roofline) |
| `gpu_gflops_fp16`, `gpu_mem_bw_gbps` | GPU peak throughput (roofline) |
| `submit_overhead_us` | GPU submit + `sync_file` fence launch overhead |
| `cpu_launch_overhead_us` | CPU dispatch overhead |
| `compositor_threshold` | Max tolerable compositor contention fraction, in (0,1] |

Clean-room defaults (derived from the topology cost model):

- `laguna` (Tensor G5): CPU 240 GFLOP/s / 42 GB/s, GPU 2400 GFLOP/s /
  54 GB/s, submit overhead 75 µs, threshold 0.6.
- `malibu` (Tensor G6): CPU 320 GFLOP/s / 56 GB/s, GPU 3600 GFLOP/s /
  68 GB/s, submit overhead 63 µs, threshold 0.6.
- `host_mock`: same constants as malibu under the `host_mock` profile name.
- Aliases `FS_PROFILE_GOOGLE_LAGUNA` / `FS_PROFILE_GOOGLE_MALIBU` map to the
  existing `FS_PROFILE_PIXEL10_LAGUNA` / `FS_PROFILE_PIXEL11_MALIBU` values.

`fs_solar_microbench_calibrate` is a host-runnable micro-benchmark: it times
the CPU unpack kernel on the current host and overwrites the CPU-side
throughput constants, keeping the GPU-side defaults for the requested
profile. `fs_solar_calibration_format_json` emits the profile as canonical
JSON (e.g. for receipt capture).

## Dispatch rule

GPU (`FS_UNPACK_BACKEND_GPU_VK`) is chosen **only when all three gates
pass**:

1. GPU available **and** healthy (`gpu_available`, `gpu_healthy`).
2. Cost: `gpu_compute_us + submit_overhead_us < cpu_time_us`, estimated with
   a roofline `max(compute, memory) + overhead` over the payload shape
   (`M=1` decode vs `M>=64` prefill/attention/vision).
3. Contention: `compositor_contention < compositor_threshold` (strictly
   below — at-threshold stays on CPU).

Otherwise CPU with an explicit reason (`fs_solar_reason_t`):

| Reason | When |
| --- | --- |
| `FS_SOLAR_REASON_GPU_UNAVAILABLE` | GPU offline / headless boot |
| `FS_SOLAR_REASON_GPU_UNHEALTHY` | GPU online but faulted / errored fence |
| `FS_SOLAR_REASON_COMPOSITOR_BUSY` | Contention at/above threshold |
| `FS_SOLAR_REASON_CPU_FASTER` | GPU estimate not strictly cheaper |
| `FS_SOLAR_REASON_CPU_DEFAULT` | Zero payload (no work) |
| `FS_SOLAR_REASON_GPU_SELECTED` | All gates passed |

## Host-verified proof (this change)

Run: `make clean && make verify && make clean`, plus an ASan+UBSan build of
`tests/test_solar_selector.cpp` (all green; strict `-Wall -Wextra -Werror`
C11/C++17 header checks pass), plus `./scripts/clean-room-audit.sh`
(0 violations).

The 7 host test groups prove:

1. Headless/no-GPU boot selects CPU (`GPU_UNAVAILABLE`); zero payload stays
   on `CPU_DEFAULT`.
2. `M=1` decode selects CPU with `CPU_FASTER` (submit+fence overhead
   dominates: cpu = 22.56 µs vs gpu = 79.52 µs on `host_mock` defaults).
3. `M=256` large payload selects GPU with `GPU_SELECTED` at low contention
   (cpu = 1680.22 µs vs gpu = 212.13 µs).
4. Contention 0.95 forces `COMPOSITOR_BUSY` even on large payloads; the
   at-threshold boundary stays on CPU; just-below reopens the GPU gate.
5. Unavailable/unhealthy GPU forces CPU with the matching reason; null
   arguments are rejected (`FS_ERR_INVALID_ARG`), never dispatched to GPU.
6. CPU Q8_0/Q4_0 unpack is bit-exact (memcmp) against the scalar
   reference; the staging helper enforces capacity and dtype policy;
   `fs_solar_stage_into_dmabuf` writes at the correct `DMA-BUF` offset.
7. Micro-benchmark calibration validates and produces positive CPU
   throughputs; JSON emission contains profile, soc, submit overhead, and
   threshold fields; truncated buffers return `FS_ERR_OVERFLOW`.

## Pending: live-hardware latency receipts (NOT in this change)

The numbers above are **host-verified** (estimator + kernel correctness on
the build host). The following require physical SoC runs and are explicitly
**not** claimed here:

- Measured GPU submit + `sync_file` fence latencies on Tensor G5/G6
  (validating `submit_overhead_us` 75/63 µs against a `VK_QUEUE_FAMILY`
  submit and a `sync_file` signal timestamp).
- Measured compositor contention under 120 Hz Wayland / SurfaceFlinger
  frame pressure (validating the 0.6 threshold and the `gpu_available` /
  `gpu_healthy` derivation from device state).
- NEON vs SVE2 throughput receipts on-device (the aarch64 NEON path is
  compile-verified only where the build host is aarch64; the scalar path
  is the portable reference everywhere else).
- End-to-end MoE dispatch receipts showing GPU-selected prefill/vision
  stages matching the estimator within the twin's tolerance band.

Live receipts should be captured with `fs_solar_microbench_calibrate` on
device plus external fence timestamping, then committed under `proof/` with
the device, kernel, and compositor versions recorded.
