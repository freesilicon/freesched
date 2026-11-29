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

Measured on QCS9075 Adreno 663 hardware with Vulkan 1.3.295:

| Benchmark | Result |
| --- | --- |
| `dp4a_gemv_subgroup64` | 117.3 us min / 121.4 us p50 = 17.28 GOPS |
| Coalesced M=16 prefill (FP16) | 1.34 ms |
| Coalesced M=16 prefill (DP4A) | 1.60 ms |
| Full 3-way zero-copy DMA-BUF pass | 0 mismatches, bit-exact |

Offline verification covers SPIR-V structure (magic `0x07230203`,
version, `requires_storage_8bit == 0`, `local_size_x == 64`), packed
int8 boundaries, exhaustive FP16 roundtrips, and bit-exact DP4A GEMM
(16x64x128), GEMV (1x64x128), and FP16 parity on the host.
