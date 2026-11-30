# FreeHexagon v73 End-to-End 4-Bit LLM Streaming Runtime

Clean-room, zero-SDK end-to-end 4-bit transformer streaming runtime for dual
Hexagon v73 HVX 128B HTP accelerators (`QCS9075` / Dragonwing IQ-9075). The
Hexagon DSP skeleton compiles with upstream LLVM 18+ (`--target=hexagon
-mcpu=hexagonv73 -mhvx -mhvx-length=128b`) and requires no vendor ML SDK.

## Components

| Path | Role |
| --- | --- |
| `include/freehexagon_fh4.h` | Fixed-layout `FH4M` v1 4-bit model container & `FH4T` v1 byte-vocab tokenizer format |
| `include/freehexagon_llm_abi.h` | Fixed-layout wire ABI shared by 32-bit Hexagon v73 DSP and 64-bit host |
| `src/freehexagon_llm_skel.c` | Freestanding Hexagon v73 HVX 128B transformer skeleton + portable host mock |
| `tools/freehexagon_llm_runner.c` | Host C11 runner (`cpu`, `mock-single-htp`, `mock-dual-htp`, `single-htp`, `dual-htp`) |
| `tests/test_freehexagon_llm.c` | Hermetic C11 unit tests for ABI, step flags, and synthetic transformer parity |
| `scripts/build_freehexagon_llm_dsp.sh` | Reproducible upstream-LLVM Hexagon v73 ELF build + disassembly verifier |

## Architecture

### `FH4M` v1 split-half Q4G128 layout

Every quantized matrix stores weights in 256-column blocks (`128 B` packed per
block, 128-byte aligned):

- Low nibbles (`byte & 0x0F`) index columns `blk * 256 + 0..127`.
- High nibbles (`byte >> 4`) index columns `blk * 256 + 128..255`.
- Each 128-element half shares one FP32 weight scale (`scales[row, col / 128]`)
  and a 16-entry signed `int8` codebook (e.g., NF4 quantized to `[-127, 127]`).

### Hexagon v73 HVX 128B 2-row kernel + `l2fetch`

For 128-byte aligned weight rows and VTCM-staged W4A8 activations (`x_q`,
`x_scale`), `src/freehexagon_llm_skel.c` runs:

1. **2-row aligned `vmem` unrolling (`fh_gemv_2rows_hvx_aligned`)**: loads
   VTCM activation vectors once per 256-column block and shares them across two
   output rows (`V6_vlutvvb_128B` + `V6_vrmpybv_128B`), with 4-wide interleaved
   horizontal word reductions (`fh_hvx_hsum4_w`) to keep both HVX vector
   pipelines saturated.
2. **Asynchronous L2 streaming (`__builtin_HEXAGON_Y5_l2fetch`)**: prefetches
   weight rows and scales 4–8 KiB ahead of the HVX loop to hide LPDDR5 latency.
3. **Activation quantization reuse (`fh_gemv_ex`)**: reuses VTCM-resident
   quantized activations across `Q`/`K`/`V` and `gate`/`up` projections.
4. **Freestanding scalar math**: uses a freestanding range-reduced polynomial
   `fh_expf_fallback` and clamped SwiGLU (`[-20, +20]`) with zero `expf`
   external symbol dependency.
5. **Prefill & capture fast paths**: `FH_STEP_SKIP_LM_HEAD` skips the vocabulary
   projection on non-final prefill tokens; `FH_STEP_STOP_AFTER_LAYER0` exits
   immediately after layer 0 for parity captures.
6. **Persistent 4-thread HVX pool per HTP**: worker threads lock HVX 128B once
   at `INIT_RUNTIME` and synchronize over `qurt_barrier_wait`, with DCVS v3
   turbo clocks and `8 MiB` VTCM per HTP (`16 MiB` total in dual-HTP mode).

### Single-HTP vs. Dual-HTP tensor parallelism

- **Single-HTP (`cdsp0`)**: runs the entire token forward pass (embedding, all
  transformer layers, KV cache update, final RMSNorm, and `lm_head` argmax) in
  one FastRPC call per token (`SINGLE_HTP_STEP`).
- **Dual-HTP (`cdsp0 + cdsp1`)**: splits attention heads, FFN intermediate
  channels, and `lm_head` vocabulary rows 50/50 across both HTPs with a
  persistent host worker thread (`fh_dual_worker_t`) and reusable 128B-aligned
  I/O buffers (`DUAL_LAYER_ATTN`, `DUAL_LAYER_FFN`, `DUAL_LM_HEAD`).

## Reproducible Build & Offline Self-Test

```sh
# Build and run all host tests (including test_freehexagon_llm and --self-test)
make verify

# Run the standalone synthetic parity self-test across cpu / mock-single-htp / mock-dual-htp
./build/freehexagon_llm_runner --self-test --json

# Build and verify the freestanding Hexagon v73 HVX 128B DSP skeleton
# (native hexagon-capable clang, or via FH_DOCKER_IMAGE=<image>)
./scripts/build_freehexagon_llm_dsp.sh
```

## Observed QCS9075 Live-Silicon Verification (Sanitized)

Measured end-to-end on a QCS9075 dual-HTP platform running a 4-bit group-128
`Qwen3-0.6B` (`302.2 MiB` `FH4M` v1, 28 layers, `151,936` vocab, `310` tensors)
with zero vendor ML SDK. All three backends (`cpu`, `single-htp`, `dual-htp`)
streamed token-for-token identical coherent English output with `0` NaN/Inf
against the FP32 PyTorch reference (`golden_token_match = 1` on prompt 1).

| Backend | DSP Clock | VTCM | Prompt 1 Prefill / Decode | Prompt 2 Prefill / Decode | Pure DSP / RPC (`ms/tok`) | Layer-0 Cosine | Logits Cosine | NaN/Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARMv9 8-Thread NEON CPU (ref) | — | 0 | `4.87` / `7.99 tok/s` | `7.96` / `7.43 tok/s` | `125.2` / `0.0` | `0.999969` / `0.999959` | `0.9978` / `0.9984` | `0` |
| FreeHexagon Single-HTP (`cdsp0`, 4 HVX) | `1459.3 MHz` | `8 MiB` | **`9.68`** / **`8.65 tok/s`** | **`9.64`** / **`7.61 tok/s`** | `130.0–134.3` / `0.0` | `0.999969` / `0.999961` | `0.9982` / `0.9985` | `0` |
| FreeHexagon Dual-HTP (`cdsp0+1` TP, 8 HVX) | `1459.2 MHz` | `16 MiB` | `7.54` / `7.70 tok/s` | `7.56` / `7.54 tok/s` | **`69.4–71.5`** (`14.4–14.0 tok/s`) / `60.4–61.1` | `0.999969` / `0.999961` | `0.9985` / `0.9982` | `0` |

Dual-HTP per-phase on-DSP decode breakdown (`69.41–71.49 ms/tok`, **`1.87–1.88x`**
pure-DSP scaling over single-HTP `129.96–134.25 ms/tok`):

- Attention (`28` layers): `26.57–28.65 ms/tok`
- FFN (`28` layers): `30.31–30.32 ms/tok`
- LM Head (`151,936` vocab, 50/50 sharded): `12.52 ms/tok`
