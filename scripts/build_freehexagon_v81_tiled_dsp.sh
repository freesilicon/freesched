#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
#
# build_freehexagon_v81_tiled_dsp.sh - Build and verify the clean-room
# FreeHexagon v81 shader-direct tiled VLA HMX DSP skeleton
# (libfreehexagon_v81_hmx_tiled_skel.so) using upstream LLVM with zero
# vendor SDK dependencies.
#
# Output goes to build/ and is never tracked in git.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p build
SO="build/libfreehexagon_v81_hmx_tiled_skel.so"

build_and_verify() {
  local cc="${1:-clang}"
  "$cc" --version | head -n 1
  "$cc" --target=hexagon -mcpu=hexagonv81 -mhvx -mhvx-length=128b \
    -DFH_HMX_ENABLE_LIVE_ISA=1 \
    -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -O3 -fPIC \
    -nostdlib -shared -fuse-ld=lld \
    -Wl,-T,src/hexagon_skel.lds \
    -Wl,-z,max-page-size=4096 -Wl,-z,common-page-size=4096 \
    -Wl,-z,norelro -Wl,--hash-style=sysv -Wl,-Bsymbolic -Wl,--build-id=none \
    -Wl,-soname,libfreehexagon_v81_hmx_tiled_skel.so \
    -Iinclude -o "$SO" src/freehexagon_v81_tiled_skel.c src/freehexagon_v81_tiled_kernels.S
  ls -l "$SO"

  local readelf="llvm-readelf"
  command -v llvm-readelf >/dev/null 2>&1 || readelf="readelf"
  local objdump="llvm-objdump"
  command -v llvm-objdump >/dev/null 2>&1 || objdump="objdump"

  "$readelf" -h "$SO" > build/v81_tiled_hdr.txt
  "$readelf" -l "$SO" > build/v81_tiled_phdr.txt
  "$readelf" -d "$SO" > build/v81_tiled_dyn.txt
  "$readelf" --dyn-syms "$SO" > build/v81_tiled_dynsyms.txt

  grep -qi 'Hexagon' build/v81_tiled_hdr.txt || { echo "FAIL: not EM_HEXAGON" >&2; exit 1; }
  grep -q '0x81' build/v81_tiled_hdr.txt || { echo "FAIL: missing Flags 0x81" >&2; exit 1; }
  grep -q 'ELF32' build/v81_tiled_hdr.txt || { echo "FAIL: not ELF32" >&2; exit 1; }
  if grep -qE '^  (PHDR|GNU_RELRO|GNU_STACK)' build/v81_tiled_phdr.txt; then
    echo "FAIL: forbidden PHDR/GNU_RELRO/GNU_STACK" >&2; exit 1
  fi
  if grep -q 'NEEDED' build/v81_tiled_dyn.txt; then
    echo "FAIL: skeleton has DT_NEEDED" >&2; exit 1
  fi
  grep -q '(HASH)' build/v81_tiled_dyn.txt || { echo "FAIL: missing SysV DT_HASH" >&2; exit 1; }
  for sym in fh_v81_tiled_skel_invoke fh_v81_tiled_skel_handle_invoke skel_invoke; do
    grep -q "GLOBAL DEFAULT.* $sym\$" build/v81_tiled_dynsyms.txt || { echo "FAIL: missing export $sym" >&2; exit 1; }
  done
  if grep -qE '(qurt_hmx_|expf)' build/v81_tiled_dynsyms.txt; then
    echo "FAIL: forbidden qurt_hmx_* or expf symbol in .dynsym" >&2; exit 1
  fi
  if [ "$objdump" = "llvm-objdump" ]; then
    "$objdump" -d --mattr=+hvxv81,+hvx-length128b "$SO" > build/libfreehexagon_v81_hmx_tiled_skel.dis
  else
    "$objdump" -d "$SO" > build/libfreehexagon_v81_hmx_tiled_skel.dis
  fi
  for tok in syncht l2fetch vmem; do
    grep -q "$tok" build/libfreehexagon_v81_hmx_tiled_skel.dis || { echo "FAIL: missing $tok" >&2; exit 1; }
  done
  echo "build_freehexagon_v81_tiled_dsp: OK ($SO)"
}

if [ -n "${FH_DOCKER_IMAGE:-}" ]; then
  echo "build_freehexagon_v81_tiled_dsp: docker image=$FH_DOCKER_IMAGE"
  docker run --rm -i --platform linux/arm64 -v "$REPO_ROOT:/w" -w /w \
    "$FH_DOCKER_IMAGE" bash scripts/build_freehexagon_v81_tiled_dsp.sh
else
  build_and_verify "${CC:-clang}"
fi
