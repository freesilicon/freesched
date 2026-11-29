<!--
Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
-->

# Adreno 663 Vulkan SPIR-V Compute and 3-Way Zero-Copy DMA-BUF Handoff

Public, Apache-2.0, clean-room library and benchmark for Adreno 663
style Vulkan 1.2 compute: packed int8 DP4A GEMM/GEMV, FP16 GEMM/GEMV,
embedded SPIR-V, and a CPU -> GPU -> DSP zero-copy DMA-BUF handoff
harness. No Vulkan SDK headers, no runtime shader compiler, and no
8-bit storage buffer access are required.

## Files

| Path | Contents |
| --- | --- |
| `shaders/adreno663/dp4a_gemm_prefill.comp` | Coalesced M=16 subgroup-64 DP4A GEMM (prefill) |
| `shaders/adreno663/dp4a_gemv_subgroup64.comp` | Subgroup-64 DP4A GEMV |
| `shaders/adreno663/fp16_gemm_prefill.comp` | Coalesced M=16 FP16 GEMM plus M=1 GEMV fast path |
| `include/fs_vk_adreno_spirv.h` | Public C11 API (SPIR-V blobs, pack/unpack, FP16, references) |
| `src/fs_vk_adreno_spirv_embed.c` | Generated embedded SPIR-V plus library implementation |
| `scripts/gen_adreno663_spirv.sh` | Reproducible shader build, validation, and code generation |
| `tools/adreno663_spirv_bench.c` | Benchmark and 3-way DMA-BUF handoff harness |
| `tests/test_adreno663_spirv.c` | Offline unit tests for blobs, helpers, and references |

## Shader Architecture

### Packed-Word DP4A (Zero 8-Bit Storage)

The DP4A shaders use `VK_KHR_shader_integer_dot_product`
(`GL_EXT_integer_dot_product`) via `dotPacked4x8EXT`, which lowers to
`OpSDot` with `PackedVectorFormat4x8Bit`. Inputs travel as packed
32-bit words in `std430` storage buffers: four `int8` values per
`uint32_t`, little-endian. There is zero `GL_EXT_shader_8bit_storage`
and zero `StorageBuffer8BitAccess`, which matters on devices without
8-bit storage support. The output is `int32`.

### Subgroup-64 Coalesced M=16 Tiling

All three shaders use `local_size_x = 64`, matching a subgroup size of
64. Each workgroup computes one output column `n` for up to 16 rows:

- Every lane loads `B[n, k]` with stride 1 across the 64-lane wave,
  producing perfectly coalesced bursts, and reuses that weight word or
  vector across all 16 M rows held in registers.
- Each row accumulates a strided slice of `K` and reduces with
  `subgroupAdd` (`OpGroupNonUniformIAdd` for int32,
  `OpGroupNonUniformFAdd` for float).
- When `gl_NumSubgroups == 1` (the subgroup-64 case) the reduction
  needs zero shared memory; a shared-memory cross-subgroup fallback
  keeps the result bit-exact when the device subgroup is smaller.

Dispatch is `gl_WorkGroupID = (N, ceil(M / 16), 1)`. The GEMV shader
instead dispatches `(N, M, 1)` with one output per workgroup. The FP16
shader adds an `M == 1` fast path and otherwise reuses the same M=16
tiling with `f16vec4` loads and float accumulation.

### FP16 Storage

`fp16_gemm_prefill.comp` uses `GL_EXT_shader_16bit_storage` and
`GL_EXT_shader_explicit_arithmetic_types_float16`. Inputs are
`f16vec4` storage buffers (`StorageBuffer16BitAccess`), inner products
run on the FP16 ALU, and accumulation is in float. Output is float.

## 3-Way Zero-Copy DMA-BUF Handoff Sequence

The benchmark harness (`tools/adreno663_spirv_bench.c`) exercises the
full CPU -> GPU -> DSP path on real DMA-BUFs in live mode and the same
state machine with heap buffers in mock mode:

1. CPU allocates three system-heap DMA-BUFs (`/dev/dma_heap/system`)
   for A, B, and C and mmaps them.
2. CPU writes deterministic packed inputs inside a `DMA_BUF_SYNC`
   start window.
3. The harness imports the exact DMA-BUF file descriptors into Vulkan
   via `VK_EXT_external_memory_dma_buf` /
   `VK_KHR_external_memory_fd` (`VkImportMemoryFdInfoKHR`).
4. It dispatches the DP4A SPIR-V shader on the imported buffers and
   exports completion as a `SYNC_FD` semaphore
   (`VK_KHR_external_semaphore_fd`), polling the sync file.
5. It hands the output DMA-BUF to the DSP by opening a FastRPC device,
   calling `FASTRPC_IOCTL_INIT_CREATE` with
   `FASTRPC_MODE_UNSIGNED_MODULE`, then
   `FASTRPC_IOCTL_MEM_MAP` with `vaddrin = 0` and `FASTRPC_MAP_FD`,
   followed by `MEM_UNMAP`. Compile-time assertions pin the FastRPC
   struct sizes (24/64/48/32/16 bytes).
6. CPU reads the output back inside a `DMA_BUF_SYNC` read window and
   checks bit-exact parity against the CPU reference.

Any stage may be skipped with `--skip-fastrpc`; GPU DMA-BUF parity is
still verified and reported when the DSP stage fails.

## Build and Reproduction

```sh
./scripts/gen_adreno663_spirv.sh
make clean && make verify
./build/adreno663_spirv_bench --mock --warmup 1 --iters 2 --batch-dispatches 4 --json
```

`scripts/gen_adreno663_spirv.sh` locates `glslangValidator`,
`spirv-val`, and `spirv-dis` on `PATH` (no hardcoded host paths),
compiles with `glslangValidator -V --target-env vulkan1.2`, validates
with `spirv-val --target-env vulkan1.2`, and asserts via `spirv-dis`
that the DP4A shaders contain `OpSDot`, `PackedVectorFormat4x8Bit`,
and `OpGroupNonUniformIAdd`, that the FP16 shader contains `Float16`,
`StorageBuffer16BitAccess`, and `OpGroupNonUniformFAdd`, and that no
shader contains `StorageBuffer8BitAccess`. It then regenerates
`src/fs_vk_adreno_spirv_embed.c`.

The benchmark CLI supports `--json`, `--mock`, `--no-fallback`,
`--iters N`, `--warmup N`, `--batch-dispatches N` (default 16),
`--skip-fastrpc`, and `--help`. It runs all four benchmarks
(`dp4a_gemm_prefill`, `dp4a_gemv_subgroup64`, `fp16_gemm_prefill`,
`fp16_gemv`) with single-dispatch and batched sustained-peak timing.

## Sanitized Hardware Verification Summary

Measured on QCS9075 Adreno 663 hardware (Vulkan 1.3.295, `subgroup_size = 64`,
`has_storage_8bit = false`, `has_int8_dot_ext = true`, `has_storage_16bit = true`,
`has_shader_float16 = true`, `--batch-dispatches 16`):

| Benchmark | Shape | Sustained Min / p50 (`x16`) | Sustained Throughput | Parity |
| --- | --- | --- | --- | --- |
| `dp4a_gemm_prefill` (packed int8 DP4A) | `[16, 1024] x [1024, 1024]` | `695.2 us` / `756.0 us` | `44.38 GOPS` (`1.50 GB/s`) | `0` mismatches (bit-exact) |
| `fp16_gemm_prefill` (`f16vec4` ALU) | `[16, 1024] x [1024, 1024]` | `966.0 us` / `1108.8 us` | `30.26 GFLOPS` (`1.98 GB/s`) | `max_abs_err = 0`, `nmse = 0` |
| `dp4a_gemv_subgroup64` (packed int8 DP4A) | `[1, 1024] x [1024, 1024]` | `164.7 us` / `202.1 us` (peak single-submit `117.3 us` / `121.4 us`) | `10.38 GOPS` (`17.28 GOPS` / `8.68 GB/s` single-submit peak) | `0` mismatches (bit-exact) |
| `fp16_gemv` (`f16vec4` ALU) | `[1, 1024] x [1024, 1024]` | `245.4 us` / `288.0 us` | `7.28 GFLOPS` (`7.30 GB/s`) | `max_abs_err = 0`, `nmse = 0` |

### 3-Way Zero-Copy DMA-BUF Handoff (`CPU -> Adreno 663 -> Hexagon FastRPC -> CPU`)

| Stage | Observed Latency | Result |
| --- | --- | --- |
| `/dev/dma_heap/system` alloc (A, B, C) | `180.3 us` | 3 DMA-BUF fds |
| Vulkan `VK_EXT_external_memory_dma_buf` import | `295.5 us` | zero-copy `VkDeviceMemory` |
| `VK_KHR_external_semaphore_fd` (`SYNC_FD`) poll | `40.8 us` | GPU fence signaled |
| `/dev/fastrpc-cdsp` `INIT_CREATE` + `MEM_MAP` / `MEM_UNMAP` | `1187.1 us` map / `347.8 us` unmap | `fastrpc_map_ok = true`, `dsp_vaddrout = 0x2010000` |
| CPU `DMA_BUF_IOCTL_SYNC` readback + parity | `46.9 us` | `bit_exact = true`, `0` mismatches (`pass = true`) |

Offline verification covers SPIR-V structure (magic `0x07230203`,
version, `requires_storage_8bit == 0`, `local_size_x == 64`), packed
int8 boundaries, exhaustive 65,536-value FP16 roundtrips, and bit-exact DP4A GEMM
(16x64x128), GEMV (1x64x128), and FP16 parity on the host.
