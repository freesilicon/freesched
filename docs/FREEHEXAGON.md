# FreeHexagon: clean-room C11 scaffold + HVX 4-bit `vlut` simulator

Public, Apache-2.0, clean-room userspace kit for the IQ-9075 profile's
dual Hexagon HTP engines (`CDSP0`/`CDSP1`): a C11 session scaffold with
a host-mock backend, plus a bit-exact host simulator and golden-vector
verifier for 4-bit codebook vector lookup on 128-byte HVX vectors.

This kit contains **no vendor shared libraries, no DSP module loader,
no FastRPC wire encoding, and no device access**: the session layer
models an unsigned protection domain (`UNSIGNED_PD`), capability
probing, a bounded dual-HTP dispatch queue, and DMA-BUF fd
registration bookkeeping; the `vlut` layer is a host model whose
contract is specified below. Hardware binding is left to a backend
vtable (`fh_backend_ops_t`).

## Files

| Path | Contents |
| --- | --- |
| `include/freehexagon.h` | Session/queue/registry C11 ABI |
| `src/freehexagon_session.c` | Host-mock dual-HTP session |
| `include/freehexagon_vlut.h` | Passport mirror + lookup/GEMV ABI |
| `src/freehexagon_vlut.c` | HVX simulator, scalar oracle, golden suite |
| `tests/test_freehexagon.c` | Host tests + 50,000-case property fuzz |

## Profile constants (IQ-9075)

Mirrors `FS_PROFILE_QCOM_IQ9075` from the IQ-9075 topology work:
profile value `4`, `36 GB` LPDDR5 with inline ECC
(`36000000000` bytes), two HTP engines at 50 INT8 TOPS each, 4 MiB
per-engine SRAM budget, 128-byte (1024-bit) HVX vectors. The mirrors
(`FH_PROFILE_QCOM_IQ9075_VALUE`, `FH_QCOM_IQ9075_RAM_BYTES`, ...) are
self-contained so this kit builds against trees without that profile.

## Session ABI (`freehexagon.h`)

- `fh_probe(mock, &info)` reports per-HTP caps
  (`HVX_128B | VLUT4 | UNSIGNED_PD | DMABUF_FD | INLINE_ECC | MOCK`).
- `fh_session_create/destroy`: the mock backend is the only backend in
  this scaffold; `fh_session_set_backend` installs an executor vtable
  (`fh_vlut_mock_backend` provides NOP + `VLUT_GEMV` execution).
- `fh_session_register_buf/unregister_buf/find_buf`: DMA-BUF fd
  bookkeeping. Fails closed on size 0, `fd < -1`, non-power-of-two
  alignment, misaligned host pointer, duplicate `(fd, ptr, size)`, or
  a full registry (64). The library never duplicates or closes fds.
- `fh_session_submit/drain/submit_sync`: bounded FIFO per session
  (default depth 16, max 256; `FS_ERR_BUSY` when full). `FH_HTP_ANY`
  routes to the less-loaded enabled engine; a job targeted at a
  disabled engine fails with `FS_ERR_DEVICE`.
- `fh_shard_rows(n, ...)`: contiguous dual-HTP row split, CDSP0 takes
  `ceil(n/2)`.

## `vlut` lookup contract (`freehexagon_vlut.h`)

Normative for this simulator:

1. A codebook has exactly **16 entries** selected by a 4-bit index.
   Kinds: `FH_CB_FP16` (`vlut16`, binary16 entries), `FH_CB_FP32`
   (`vlut32`), `FH_CB_INT8` (integer-exact path).
2. Indices are packed two per byte in passport nibble order
   (`LOW_FIRST`, `HIGH_FIRST`, `SPLIT_PLANE`); see Passport below.
   `fh_packed4_plane_bytes` gives the exact plane size (split-plane
   pads each parity plane to a whole byte; equal to `ceil(n/2)`
   whenever both planes hold an even count, e.g. all full blocks).
3. One 128-byte HVX lane-group consumes **256 packed nibble indices**.
   Lookup runs in **4 stripes of 64 elements** (stripe `s` = positions
   `== s (mod 4)`) fed from a striped 128-byte codebook bank
   (`fh_vlut_build_bank16/32`, `fh_vlut_build_banki8`; lane `j` holds
   entry `j % 16`).
4. Dequant, element `i`, group `g = i / group_size`
   (`group_size` = passport `block_size`, power of two 8..256):
   symmetric `w = scale[g] * cb[idx]`; affine
   `w = scale[g] * (cb[idx] - zero_point[g])`, computed in double and
   rounded once to float.
5. Accumulation is canonical: per-stripe partials (double for float
   paths, int64 for the integer path) summed in stripe order. The
   scalar oracle (`*_ref`) and the HVX simulator (`*_hvx`) therefore
   agree **bit-for-bit** while decoding through independent paths
   (logical indexing vs packed-bank lane lookup). The integer path
   saturates to int32 and reports it via `out_saturated`.
6. Fail-closed: NaN/Inf codebook entries, scales, zero-points, or
   activations, short/misaligned buffers, and invalid descriptors are
   rejected **before any output byte is written**. binary16 decode is
   exact including subnormals (`0x0001 -> 2^-24`); E8M0 is
   `0 -> 0`, else `2^(byte-127)` (`0xFF -> +Inf`).

`fh_vlut_nearest_index` quantizes by nearest dequantized entry with
passport rounding modes breaking exact midpoints (RNE / half-away /
truncate). `fh_passport_quantize_float` matches passport semantics
(`round(v/scale)` clamped to int4/int8 ranges).

## LUT Layout Passport compatibility (freesched#20)

`fh_passport_t` is layout- and value-identical to passport v1
`fs_lut_passport_t` (60 bytes; same quant/nibble/scale/rounding enum
values), so descriptors can be `memcpy`d between the two when both
headers are present. `fh_passport_validate` applies the same strict
v1 rules, `fh_passport_payload_bytes` the same inline/separated size
accounting, and `fh_passport_dot` the same consumer semantics:
per-block (inline) or per-plane (separated) nibble decode, raw nibble
as two's-complement int4, exact integer dot, `scale * w` dequant,
NaN/Inf FP16 scales and misaligned/truncated payloads rejected
before activation. Integer accumulation here uses int64 with int32
saturation instead of wrapping. The HVX consumer requirement from the
passport (128-byte data/scale alignment) matches `FH_HVX_VECTOR_BYTES`.

## Golden vectors & verification

`fh_golden_cases` / `fh_golden_verify` ship 10 deterministic synthetic
vectors (all nibble orders, inline/separated FP16+E8M0, int4/int8
boundaries, odd tail `n=5`, zero and negative scales, multi-block).
Host checks:

```sh
make verify-headers test          # Makefile path (C11 pedantic + C++17)
cmake -S . -B build-cmake && cmake --build build-cmake -j4
(cd build-cmake && ctest -R test_freehexagon --output-on-failure)
# ASan+UBSan over the new TUs + test (link against the normal libfreesched.a):
for f in src/freehexagon_session src/freehexagon_vlut tests/test_freehexagon; do
  clang -std=c11 -pedantic -Wall -Wextra -Werror -g -O1 \
    -fsanitize=address,undefined -Iinclude -c $f.c -o /tmp/$(basename $f).o
done
clang++ -fsanitize=address,undefined /tmp/freehexagon_session.o /tmp/freehexagon_vlut.o \
  /tmp/test_freehexagon.o build/libfreesched.a -o /tmp/fh-asan -lm -lpthread && /tmp/fh-asan
./scripts/clean-room-audit.sh
```

`tests/test_freehexagon.c` covers: ABI static asserts, dual-HTP
`UNSIGNED_PD` session lifecycle and every error path, binary16
roundtrip over all 65536 patterns, pack/unpack roundtrips, passport
negatives, golden vectors against an independent naive oracle,
known-answer GEMV (symmetric/affine/integer), an IQ4-style
non-uniform 16-entry codebook over a 256-element block, end-to-end
dual-HTP sharded execution, adversarial edge dims (zero/huge/NaN) and
malformed descriptors, a concurrent Dual-HTP session stress (8 threads
x 2000 `submit_sync` plus concurrent golden verification), and 50,000
randomized cases (all codebook kinds, nibble orders, group sizes, tail
dimensions) requiring bit-exact `memcmp` equality between the HVX
simulator and the scalar oracle. The session API documents its thread
safety contract (per-session recursive mutex; `destroy` must not race);
all dimensions use checked 64-bit arithmetic (no 32-bit wrap on
`UINT32_MAX` row/element counts).

## Host-verified vs hardware boundary

Host-verified: everything above on the host toolchain. Not claimed:
on-device HTP/HVX execution, FastRPC session establishment, or any
vendor-ABI compatibility - those require an authorized hardware
backend behind `fh_backend_ops_t`, which this clean-room scaffold
deliberately does not ship.
