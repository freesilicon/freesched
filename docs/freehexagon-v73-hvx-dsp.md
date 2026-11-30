# FreeHexagon v73 HVX 128B `vlut32` DSP Skeleton

Clean-room, upstream-LLVM-built Hexagon v73 DSP skeleton that runs a 4-bit
codebook `vlut32` + `vrmpy` GEMV on HVX 128B units, plus a dual-HTP host
runner. Everything here builds with open toolchains only (LLVM 18+); no
vendor DSP SDK is required.

Components:

| Path | Role |
| --- | --- |
| `include/freehexagon_dsp_abi.h` | Shared fixed-layout C11 ABI (32-bit DSP / 64-bit host) |
| `src/freehexagon_vlut_skel.c` | Freestanding skeleton + portable host scalar fallback |
| `src/hexagon_skel.lds` | 3-PHDR freestanding Hexagon ELF linker script |
| `tools/freehexagon_dsp_bench.c` | Dual-HTP host runner (mock / libcdsprpc / direct ioctl) |
| `tests/test_freehexagon_dsp_skel.c` | Hermetic host unit tests with a scalar oracle |
| `scripts/build_freehexagon_dsp.sh` | Reproducible skeleton build + ELF verification |

## Split-half 4-bit packed weight layout

Columns are processed in 256-element blocks. Each block occupies 128 packed
bytes of 4-bit codebook indices. Within block `blk`, for `j = 0..127`:

- low nibble of byte `j` = index of element `blk*256 + j`
- high nibble of byte `j` = index of element `blk*256 + 128 + j`

This maps directly onto HVX 128B: one 128-byte `vmemu` load brings in 256
nibbles. Masking with `0x0F` yields indices for elements 0..127 in lane
order; shifting right by 4 and masking yields elements 128..255. Two
`V6_vlutvvb_128B` (`vlut32`) instructions expand both halves through a
16-entry int8 codebook, and two `V6_vrmpybv_acc_128B` instructions perform
the signed int8 x int8 -> int32 reduce-accumulate. Summing the 32 int32
lanes gives the exact scalar dot product, bit-for-bit, with zero shuffles.

With `Rt = 0`, `vlut32` selects the even byte of halfword `idx` of the LUT
vector, so the 128-byte LUT is built as
`lut[2*h] = lut[2*h+1] = codebook[h & 15]` for `h = 0..63`.

## 3-PHDR freestanding Hexagon ELF contract

The DSP dynamic loader requires a strict ELF shape, encoded in
`src/hexagon_skel.lds`:

- Segment 0: `PT_LOAD` (R E, 4 KiB) at file offset 0, including ELF header
  and program headers (`FILEHDR PHDRS`).
- Segment 1: `PT_LOAD` (RW, 4 KiB).
- Segment 2: `PT_DYNAMIC` (RW).
- SysV `DT_HASH` only (no `DT_GNU_HASH`), zero `DT_NEEDED`, no `PT_PHDR`,
  no `GNU_RELRO`, no `GNU_STACK`.

The skeleton is freestanding C11 (`-ffreestanding -fno-builtin -nostdlib`)
with hidden local `memset`/`memcpy`/`memmove`, no libc, and weak runtime
capability symbols (`qurt_hvx_lock`, `qurt_hvx_unlock`,
`qurt_hvx_get_units`, `HAP_query_total_VTCM`). HMX/CRM symbols are probed
for presence only; raw HMX lock traps are never invoked.

`pcycle_*` ABI fields sample the 19.2 MHz hardware timer through the
`c31:30` register pair (QTimer ticks); `ticks / 19.2 = microseconds`.

## FastRPC ABI and dual-HTP row sharding

`include/freehexagon_dsp_abi.h` is shared verbatim by the 32-bit skeleton
and the 64-bit host: payload structs contain only fixed-width integers (no
pointers, no `size_t`) and are pinned with static asserts.

- Method 0 (`PING`): liveness + optional HVX-lock probe.
- Method 1 (`VLUT4_GEMV`): `out[b*rows+r] = sum_c codebook[idx(r,c)] * act[b*cols+c]`.
- Method 2 (`HMX_PROBE`): VTCM/capability probe (safe, presence-only).

Exports: `freehexagon_vlut_skel_invoke`,
`freehexagon_vlut_skel_handle_invoke` (multi-domain handle open
`0x00020001` / close `0x01000010`), and `skel_invoke`.

For dual-HTP execution the host splits weight rows across `cdsp0` and
`cdsp1`, runs one GEMV per shard concurrently, and merges the two
batch-major shard outputs row-wise. The merged result is bit-identical to
a single full-matrix GEMV (covered by the unit tests).

## Safe staged execution

The bench stages bring-up so each step can be isolated:

- `--minimal-ping` — method 0 only, without the HVX-lock probe.
- `--no-hmx-probe` — skip method 2.
- `--probe-gdsp` — additionally probe `gdsp0`/`gdsp1`.
- `--transport mock|libcdsprpc|direct` — transport selection.
- `--json` — machine-readable output (`pcycle_per_iter` plus
  `qtimer_us_per_iter = pcycle_per_iter / 19.2`).

FastRPC shell URIs are constructed dynamically from a scheme constant at
runtime; the URI prefix substring intentionally never appears literally in
source (enforced by `scripts/clean-room-audit.sh`).

## Reproducible build and mock tests

```sh
# Hermetic host tests + bench (no hardware needed)
make verify

# Real Hexagon v73 skeleton (native hexagon clang, or FH_DOCKER_IMAGE=...)
./scripts/build_freehexagon_dsp.sh

# Mock dual-HTP bench with JSON output
./build/freehexagon_dsp_bench --transport mock --probe-gdsp --iters 2 --json
```

## Observed QCS9075 dual-HTP verification (sanitized)

Measured on a QCS9075-class dual-HTP device (`[M, 1024] x [1024, 1024]` 4-bit
codebook `vlut32` GEMV) with the upstream-LLVM-built Hexagon v73 skeleton;
all GEMV outputs verified bit-exact (`0` mismatches) against the host scalar
oracle across every configuration below.

### Baseline (default clocks, DDR-resident weights, 1 HVX thread per HTP)

| Metric | Value |
| --- | --- |
| Dual-HTP `cdsp0+cdsp1` 4-bit `vlut32` GEMV, M=1, on-DSP | 84.2 us |
| Dual-HTP `cdsp0+cdsp1` 4-bit `vlut32` GEMV, M=16, on-DSP | 1,182.7 us |
| Dual-HTP scaling, M=1 / M=16 | 2.03x / 1.99x |
| Output mismatches vs scalar oracle | 0 |
| VTCM | 2 x 8 MiB = 16 MiB |
| HVX | 8 x 128B units (4 per HTP) |
| Live execution domains | `cdsp0`, `cdsp1`, `gdsp0`, `gdsp1` (all 4) |

### Turbo + VTCM + 4-thread HVX per HTP (`8/8` HVX across `cdsp0+cdsp1`)

Measured with `1.46 GHz` Turbo clocks (`1459.2–1462.1 MHz` observed via
`c15:14` core cycle counter vs `19.2 MHz` `c31:30` hardware timer), `16 MiB`
total VTCM (`8 MiB` per HTP acquired through `compute_resource` CRM), and
4 HVX worker threads per HTP:

| Configuration (`[M, 1024] x [1024, 1024]`) | On-DSP latency | Wall latency (incl. RPC) | Throughput | Mismatches |
| --- | --- | --- | --- | --- |
| Dual-HTP `cdsp0+cdsp1`, M=1, `8/8` HVX, VTCM | 19.792 us | 90.596 us | 105.96 GOPS | 0 |
| Single-HTP `cdsp0`, M=1, `4/8` HVX, VTCM | 36.927 us | 58.001 us | 56.79 GOPS | 0 |
| Dual-HTP `cdsp0+cdsp1`, M=16, `8/8` HVX, VTCM | 254.896 us | 331.274 us | 131.64 GOPS | 0 |
| Single-HTP `cdsp0`, M=16, `4/8` HVX, VTCM | 508.802 us | 590.280 us | 65.95 GOPS | 0 |

The clean `compute_resource` VTCM and HMX power/lock/unlock/release lifecycle
also verified cleanly (`rc=0`, zero resets) on live QCS9075 silicon.

For the full end-to-end 4-bit transformer streaming runtime built on this
Hexagon v73 HVX architecture, see [FREEHEXAGON_LLM.md](FREEHEXAGON_LLM.md).
