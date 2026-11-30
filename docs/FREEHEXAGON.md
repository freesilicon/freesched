# FreeHexagon: clean-room C11 scaffold + HVX 4-bit `vlut` simulator + FastRPC live transport

Public, Apache-2.0, clean-room userspace kit for the IQ-9075 profile's
dual Hexagon HTP engines (`CDSP0`/`CDSP1`): a C11 session scaffold with
a host-mock backend, a bit-exact host simulator and golden-vector
verifier for 4-bit codebook vector lookup on 128-byte HVX vectors, and
a clean-room Linux FastRPC userspace transport plus a standalone
live-silicon test tool.

This kit contains **no vendor shared libraries and no DSP module**:
the session layer models protection domains (`UNSIGNED_PD` /
`SIGNED_PD`), capability probing, a bounded dual-HTP dispatch queue,
and DMA-BUF fd registration; the FastRPC layer implements only the
public mainline Linux UAPI client side (device open, capability
probe, PD attach, DMA-BUF mapping, generic invoke) behind the
session backend vtable (`fh_backend_ops_t`); the `vlut` layer is a
host model whose contract is specified below. Because no DSP-side
module ships here, VLUT jobs on the live transport run on the
verified host engine only when the caller explicitly opts in, and
are always reported as host fallbacks - see the boundary section.

## Files

| Path | Contents |
| --- | --- |
| `include/freehexagon.h` | Session/queue/registry C11 ABI |
| `src/freehexagon_session.c` | Host-mock dual-HTP session |
| `include/freehexagon_vlut.h` | Passport mirror + lookup/GEMV ABI |
| `src/freehexagon_vlut.c` | HVX simulator, scalar oracle, golden suite |
| `include/freehexagon_fastrpc.h` | FastRPC UAPI structs/ioctls + backend ABI |
| `src/freehexagon_fastrpc.c` | Probe/PD attach, DMA-BUF map, invoke |
| `tools/freehexagon_vlut_live.c` | Standalone live/mock silicon test tool |
| `tests/test_freehexagon.c` | Host tests + 50,000-case property fuzz |
| `tests/test_freehexagon_fastrpc.c` | Hermetic mock-ioctl FastRPC suite |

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
- `fh_session_create/destroy`: `fh_session_set_backend` installs an
  executor vtable (`fh_vlut_mock_backend` provides host NOP +
  `VLUT_GEMV` execution; the FastRPC backend below provides the live
  transport). The vtable's optional `map_buf`/`unmap_buf` hooks map
  registered DMA-BUF fds into the DSP before commit and unmap them
  on unregister/destroy.
- `fh_session_degradation/update_runtime/record_dispatch`: runtime
  degradation telemetry (single-HTP, signed-PD, host-fallback, and
  legacy-ioctl flags with dispatch/map counters) synced by live
  backends and readable by callers.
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

## FastRPC live transport (`freehexagon_fastrpc.h`)

The structs, ioctl numbers (`ALLOC_DMA_BUFF` `1` through `INVOKE2`
`14`, family `'R'`), capability attribute ids, map flags, and the
scalars encoding mirror the mainline Linux UAPI in
`include/uapi/misc/fastrpc.h`; sizes are pinned with static asserts
(16/24/32/48/64-byte ABIs, 28-byte capability struct). On Linux the
request codes come from the system `_IOWR`; off Linux the header
encodes the identical Linux-generic values so mock-ioctl tests are
bit-identical on every host. All `open`/`close`/`ioctl` traffic goes
through the injectable `fh_fastrpc_syscalls_t` vtable (`NULL` = the
real Linux syscalls, `EINTR`-retried; `ENOSYS` off Linux).

- **Probe** (`fh_fastrpc_probe`, also the first phase of
  `fh_fastrpc_backend_create`): opens `/dev/fastrpc-cdsp0` (falling
  back to `/dev/fastrpc-cdsp` on `ENOENT`) and `/dev/fastrpc-cdsp1`
  (configurable), queries domain/unsigned-PD/HVX-128B/VTCM/arch
  capabilities via `GET_DSP_INFO` (`ENOTTY` recorded, not fatal),
  then attaches per PD policy. `unsigned-only` requires an unsigned
  PD (`INIT_CREATE` with the unsigned-module mode) and fails closed;
  `fallback-signed` (default) retries via `INIT_ATTACH` as a signed
  PD and records the degradation with the refusing errno in the
  diagnostic; `signed-only` attaches signed directly. Backend
  creation succeeds with any single HTP attached
  (`single_htp_degraded`), and fails closed with `FS_ERR_DEVICE`
  when none do.
- **DMA-BUF mapping** (`fh_fastrpc_map_dmabuf` /
  `fh_fastrpc_unmap_dmabuf`): prefers `MEM_MAP`/`MEM_UNMAP` and
  falls back to the legacy `MMAP`/`MUNMAP` pair on `ENOTTY`
  (`used_legacy_mmap` keeps the unmap path matched).
  `fh_fastrpc_invoke2` similarly falls back to `INVOKE` on `ENOTTY`.
  Every fallback is counted in `fh_fastrpc_stats_t` and, once a
  session is attached, flagged as `FH_DEGRADE_LEGACY_IOCTL`.
- **Session binding** (`fh_fastrpc_backend_attach_session`): installs
  `exec`/`map_buf`/`unmap_buf` backend hooks and syncs live
  availability plus degradation state into the session. Registering
  a DMA-BUF fd (`fh_session_register_buf`, or
  `fh_session_register_fs_dmabuf` for an `fs_dmabuf_t`, which
  enforces the 128-byte HVX alignment contract for zero-copy
  handoff) maps it into the DSP before the registration commits and
  unmaps it on unregister/destroy; backend destroy unmaps and
  closes everything left. Destroy sessions before their backend.
- **Sharded dispatch** (`fh_vlut_session_submit_sharded`): with both
  HTPs online, rows split across CDSP0/CDSP1; with one HTP online,
  all rows route there and the single-HTP degradation is recorded
  in `fh_session_degradation_t` (flags, per-kind dispatch counters,
  DMA-BUF map/unmap counts, effective PDs, diagnostic string).

## Live-silicon test tool (`freehexagon_vlut_live`)

Standalone C11 binary linking only the three FreeHexagon
translation units (cross-compiles for aarch64 Linux). It probes the
FastRPC devices, attaches per `--pd-policy`, round-trips a real
DMA-BUF allocation (`ALLOC_DMA_BUFF`, or the system dma-heap) through
`MEM_MAP`/`MEM_UNMAP`, then runs sharded VLUT GEMV plus the golden
suite against the scalar oracle bit-exactly. `--mock
<dual|single|signed-pd|enotty>` replays a deterministic kernel
scenario on any host; `--probe-only` stops after probing; `--json`
switches the stable `key=value` report to JSON. Exit codes: `0`
pass, `1` failure, `2` degraded / no device (host engines still
verified, reported as `exec_mode=host_vlut_verifier_only`).

```sh
build/freehexagon_vlut_live --mock dual --json   # hermetic, any host
./freehexagon_vlut_live --rows 1024 --cols 4096  # on target hardware
```

## Host-verified vs live-silicon boundary

- **Host-verified**: all session, passport, golden-vector, and HVX
  `vlut` simulator/oracle tests (`tests/test_freehexagon.c`, 50k
  randomized fuzz) plus the FastRPC transport against the
  deterministic mock kernel (`tests/test_freehexagon_fastrpc.c`:
  dual/single HTP, signed-PD fallback, legacy `ENOTTY` paths,
  `EINTR`, error injection, concurrent dispatch), verified on macOS
  and `linux/arm64` (GCC + Clang + ASan/UBSan + TSan).
- **Live-silicon verified (Dragonwing IQ-9075 / QCS9075 EVK, Qualcomm
  Linux 1.9, kernel 6.6)**: running the standalone static `aarch64`
  `freehexagon_vlut_live` binary (`--json` and
  `--pd-policy unsigned-only --probe-only --json`) passed (`rc=0`)
  against live `/dev/fastrpc-cdsp` and `/dev/fastrpc-cdsp1`:
  - `online_htp_mask=3` (both `CDSP0` and `CDSP1` attached with
    `effective_pd=UNSIGNED_PD` via `FASTRPC_IOCTL_INIT_CREATE` /
    `FASTRPC_MODE_UNSIGNED_MODULE`);
  - `FASTRPC_IOCTL_GET_DSP_INFO` reported `hvx_128b_units=4` and
    `arch_ver=0x8173` (Hexagon v73) on both HTPs;
  - `FASTRPC_IOCTL_MEM_MAP` / `MEM_UNMAP` zero-copy DMA-BUF roundtrip
    passed (`mem_map_calls=1`, `mmap_fallback_calls=0`,
    `ioctl_calls=16`, `ioctl_errors=0`, `active_mappings=0`);
  - Dual-HTP sharded session plumbing (`rows_per_htp=[32, 32]`),
    10/10 golden vectors, and bit-exact VLUT parity passed.
- **Not claimed**: on-DSP HTP/HVX kernel execution — no DSP-side
  module ships in this tree, so VLUT math runs on the verified host
  engine (opt-in `allow_vlut_host_fallback`, reported as
  `exec_mode=fastrpc_verified_host_vlut` with host-fallback counters)
  and is never presented as on-DSP work.
