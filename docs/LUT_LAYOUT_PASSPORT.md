# LUT Layout Passport (freesilicon/freesched#20)

One `.fspack` quantized expert payload, readable by multiple consumers
without a private repack step. Public clean-room design: synthetic
descriptors and vectors only, no vendor unpublished packing specs, no
Hexagon DSP/FastRPC loader, host tests only.

## Files

- Schema: [schemas/lut_layout_passport.schema.json](../schemas/lut_layout_passport.schema.json)
- ABI: [include/fs_lut_passport.h](../include/fs_lut_passport.h)
- Implementation: [src/fs_lut_passport.cpp](../src/fs_lut_passport.cpp)
- Tests: [tests/test_lut_passport.cpp](../tests/test_lut_passport.cpp)

## Descriptor (v1)

| Field | Values |
| --- | --- |
| `version` | `1`; unknown versions rejected |
| `quant_format` | `Q4_0`, `Q4_K`, `Q8_0`, `LUT4`, `INT8` |
| `nibble_order` | `LOW_FIRST`, `HIGH_FIRST`, `SPLIT_PLANE` |
| `scale_layout` | `INLINE_FP16`, `INLINE_E8M0`, `SEPARATED_FP16`, `SEPARATED_E8M0` |
| `rounding_mode` | `RNE`, `HALF_AWAY`, `TRUNCATE` |
| `block_size` | power of two, 8..256 elements per scale block |
| `scale_element_bytes` | 2 for FP16 scales, 1 for E8M0 (must agree with layout) |
| `data_align_bytes` / `scale_align_bytes` | power of two, 1..128 |
| `row_stride_bytes` | 0 = unconstrained; else multiple of `data_align_bytes` |
| `num_elements` | >= 1; odd nibble counts supported |

Payload layout: inline layouts interleave `[scale][packed data]` per
block; separated layouts put the data plane first (padded to
`data_align_bytes`), then the scale plane. 4-bit nibbles use the
declared order per block (inline) or per data plane (separated);
raw nibble `0..15` is two's-complement int4. E8M0 `0x00` means scale
0, otherwise `2^(byte-127)`.

Alignment constraints per consumer: Volcanic DOT8 needs >= 4 B data
alignment with row stride a multiple of 4 B; SME2 LUTI4 needs the
host vector length (queried, never fixed); HVX needs 128 B vector
alignment on both data and scale planes.

## Negotiation API

- `fs_lut_passport_validate()` strictly checks version, enum ranges,
  power-of-two alignments, scale-element consistency, and
  reserved-zero.
- `fs_lut_passport_negotiate()` compares a descriptor against
  `fs_lut_consumer_req_{cpu,volcanic,sme2,hvx}()` *before* payload
  activation and returns `ACCEPT` or `FALLBACK_CPU` with a reason
  (`VERSION/QUANT/NIBBLE/SCALE/ROUNDING/ALIGNMENT_MISMATCH`,
  `UNSUPPORTED`).
- `fs_lut_dot_with_fallback()` negotiates, runs the named consumer on
  `ACCEPT`, otherwise runs the tested CPU/default path and reports
  which consumer actually executed.
- `fs_lut_quantize_float()` honors the declared rounding semantics
  (`RNE` via `nearbyint`, `HALF_AWAY`, `TRUNCATE`) with int4/int8
  clamping.

Consumers validate descriptor, payload-pointer alignment, payload
length, and NaN/Inf FP16 scales *before* decoding; on failure they
write nothing.

## Consumers

- Reference CPU (`fs_lut_cpu_dot`): scalar dequant + integer dot, all
  layouts.
- Volcanic DOT8 emulation (`fs_lut_volcanic_dot8`): nibbles expanded
  to int8, then Dot8 groups of 8 with int32 accumulation; inline
  layouts, low/high nibble only.
- SME2 LUTI4 (`fs_lut_sme2_luti4_dot`): 16-entry table lookup (NOT a
  matmul), low/split nibble, all scale layouts. On `__aarch64__` the
  lookup uses NEON `vqtbl1q_u8`; elsewhere scalar. Linux aarch64
  SME2 detection reads `getauxval(AT_HWCAP2)` SME/SME2 and
  `PR_SME_GET_VL` behind `#if defined(__linux__) && defined(__aarch64__)`;
  other hosts report 16 B and use the fallback. Do not size signal
  alt-stacks from a fixed VL; use `fs_lut_sme2_vector_bytes()`.
- HVX: layout constraint only (`fs_lut_consumer_req_hvx()` requires
  128 B); this repo contains no DSP loader. Host dispatch on HVX
  accept runs the CPU/default decode.

## Golden vectors

`tests/test_lut_passport.cpp` builds 14 deterministic synthetic
vectors (zero scales; subnormal `0x0001` and negative `-1.0` scales;
int4 `-8/+7` and int8 `-128/+127` boundaries; odd 31/5-element
vectors; split-plane inline/separated; separated FP16; E8M0
inline/separated; Q4_K multi-block 300 elements; 16 B and 128 B
boundary alignments; FP16-max scale). Each vector is checked against
an independent oracle (`sum(w_i * a_i)` and per-element
`scale * w_i`) and all cross-consumers must produce bit-identical
dot values and dequantized floats (`memcmp`).

Negative tests prove unknown version, changed scale layout, changed
nibble order, unknown rounding, invalid/non-power-of-two alignment,
misaligned payload pointer, truncated payload, and NaN scales are
all rejected before activation, with `fs_lut_dot_with_fallback()`
executing the CPU/default path on mismatch.

## Host-verified vs hardware boundary

Host-verified: descriptor validation/negotiation, all golden-vector
equivalence across the three consumers, negative rejection +
fallback, rounding semantics, and clean `ubuntu-latest` /
`macos-latest` builds (Linux-aarch64 SME probe is compiled out on
non-Linux/non-aarch64 hosts). Not verified here: on-device SME2
`LUTI4` execution, Volcanic DOT8 kernels, and Hexagon HVX execution
(no device access; HVX remains a layout constraint for an
authorized delegate). Never assume a future handset matches a fixed
SME2 vector length; always query `fs_lut_sme2_vector_bytes()`.
