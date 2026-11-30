#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
#
# build_freehexagon_vla_dsp.sh - Build and verify the FreeHexagon v73
# heterogeneous VLA A/B/C DSP skeleton (libfreehexagon_vla_skel.so) using
# upstream LLVM with zero vendor SDK dependencies.
#
# Output goes to build/ and is never tracked in git.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p build
SO="build/libfreehexagon_vla_skel.so"

build_and_verify() {
  local cc="${1:-clang}"
  "$cc" --version | head -n 1
  "$cc" --target=hexagon -mcpu=hexagonv73 -mhvx -mhvx-length=128b \
    -DFH_VLA_ENABLE_LIVE_ISA=1 \
    -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -O3 -fPIC \
    -nostdlib -shared -fuse-ld=lld \
    -Wl,-T,src/hexagon_skel.lds \
    -Wl,-z,max-page-size=4096 -Wl,-z,common-page-size=4096 \
    -Wl,-z,norelro -Wl,--hash-style=sysv -Wl,-Bsymbolic -Wl,--build-id=none \
    -Wl,-soname,libfreehexagon_vla_skel.so \
    -Iinclude -o "$SO" src/freehexagon_vla_skel.c src/freehexagon_hmx_fp16.S
  ls -l "$SO"
  local readelf="llvm-readelf"
  command -v llvm-readelf >/dev/null 2>&1 || readelf="readelf"
  local objdump="llvm-objdump"
  command -v llvm-objdump >/dev/null 2>&1 || objdump="objdump"
  "$readelf" -h "$SO" > build/vla_hdr.txt
  "$readelf" -l "$SO" > build/vla_phdr.txt
  "$readelf" -d "$SO" > build/vla_dyn.txt
  "$readelf" --dyn-syms "$SO" > build/vla_dynsyms.txt
  grep -qi 'Hexagon' build/vla_hdr.txt || { echo "FAIL: not EM_HEXAGON" >&2; exit 1; }
  grep -q '0x73' build/vla_hdr.txt || { echo "FAIL: missing Flags 0x73" >&2; exit 1; }
  grep -q 'ELF32' build/vla_hdr.txt || { echo "FAIL: not ELF32" >&2; exit 1; }
  if grep -qE '^  (PHDR|GNU_RELRO|GNU_STACK)' build/vla_phdr.txt; then
    echo "FAIL: forbidden PHDR/GNU_RELRO/GNU_STACK" >&2; exit 1
  fi
  if grep -q 'NEEDED' build/vla_dyn.txt; then
    echo "FAIL: skeleton has DT_NEEDED" >&2; exit 1
  fi
  grep -q '(HASH)' build/vla_dyn.txt || { echo "FAIL: missing SysV DT_HASH" >&2; exit 1; }
  for sym in freehexagon_vla_skel_invoke freehexagon_vla_skel_handle_invoke skel_invoke; do
    grep -q "GLOBAL DEFAULT.* $sym\$" build/vla_dynsyms.txt || { echo "FAIL: missing export $sym" >&2; exit 1; }
  done
  if grep -qE '(qurt_hmx_|expf)' build/vla_dynsyms.txt; then
    echo "FAIL: forbidden qurt_hmx_* or expf symbol in .dynsym" >&2; exit 1
  fi
  if [ "$objdump" = "llvm-objdump" ]; then
    "$objdump" -d --mattr=+hvxv73,+hvx-length128b "$SO" > build/libfreehexagon_vla_skel.dis
  else
    "$objdump" -d "$SO" > build/libfreehexagon_vla_skel.dis
  fi
  for word in a6e0c013 920647e4 9208e9ef 9203c3fe a6ffda10 a6eacb18 syncht; do
    grep -q "$word" build/libfreehexagon_vla_skel.dis || { echo "FAIL: missing $word in disassembly" >&2; exit 1; }
  done
  echo "build_freehexagon_vla_dsp: OK ($SO)"
}

if [ -n "${FH_DOCKER_IMAGE:-}" ]; then
  echo "build_freehexagon_vla_dsp: docker image=$FH_DOCKER_IMAGE"
  docker run --rm -i --platform linux/arm64 -v "$REPO_ROOT:/w" -w /w \
    "$FH_DOCKER_IMAGE" bash scripts/build_freehexagon_vla_dsp.sh
else
  build_and_verify "${CC:-clang}"
fi
