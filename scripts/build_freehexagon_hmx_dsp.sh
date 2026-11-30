#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# build_freehexagon_hmx_dsp.sh - Build and verify the FreeHexagon v73 HMX FP16
# systolic matrix DSP skeleton (libfreehexagon_hmx_skel.so) with upstream LLVM.
#
# Output goes to build/ and is never tracked in git.  Uses a native
# hexagon-capable clang when FH_DOCKER_IMAGE is unset, otherwise runs inside
# the given Docker image with the repo mounted read-write.
#
# Overrides: FH_DOCKER_IMAGE, CC (native mode hexagon clang).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p build
SO="build/libfreehexagon_hmx_skel.so"

build_and_verify() {
  local cc="${1:-clang}"
  "$cc" --version | head -n 1
  "$cc" --target=hexagon -mcpu=hexagonv73 -mhvx -mhvx-length=128b \
    -DFH_HMX_ENABLE_LIVE_ISA=1 \
    -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -O3 -fPIC \
    -nostdlib -shared -fuse-ld=lld \
    -Wl,-T,src/hexagon_skel.lds \
    -Wl,-z,max-page-size=4096 -Wl,-z,common-page-size=4096 \
    -Wl,-z,norelro -Wl,--hash-style=sysv -Wl,-Bsymbolic -Wl,--build-id=none \
    -Wl,-soname,libfreehexagon_hmx_skel.so \
    -Iinclude -o "$SO" src/freehexagon_hmx_skel.c src/freehexagon_hmx_fp16.S
  ls -l "$SO"
  local readelf="llvm-readelf"
  command -v llvm-readelf >/dev/null 2>&1 || readelf="readelf"
  local objdump="llvm-objdump"
  command -v llvm-objdump >/dev/null 2>&1 || objdump="objdump"
  "$readelf" -h "$SO" > build/hmx_hdr.txt
  "$readelf" -l "$SO" > build/hmx_phdr.txt
  "$readelf" -d "$SO" > build/hmx_dyn.txt
  "$readelf" --dyn-syms "$SO" > build/hmx_dynsyms.txt
  grep -qi 'Hexagon' build/hmx_hdr.txt || { echo "FAIL: not EM_HEXAGON" >&2; exit 1; }
  grep -q '0x73' build/hmx_hdr.txt || { echo "FAIL: missing Flags 0x73" >&2; exit 1; }
  grep -q 'ELF32' build/hmx_hdr.txt || { echo "FAIL: not ELF32" >&2; exit 1; }
  if grep -qE '^  (PHDR|GNU_RELRO|GNU_STACK)' build/hmx_phdr.txt; then
    echo "FAIL: forbidden PHDR/GNU_RELRO/GNU_STACK" >&2; exit 1
  fi
  if grep -q 'NEEDED' build/hmx_dyn.txt; then
    echo "FAIL: skeleton has DT_NEEDED" >&2; exit 1
  fi
  grep -q '(HASH)' build/hmx_dyn.txt || { echo "FAIL: missing SysV DT_HASH" >&2; exit 1; }
  for sym in freehexagon_hmx_skel_invoke freehexagon_hmx_skel_handle_invoke skel_invoke; do
    grep -q "GLOBAL DEFAULT.* $sym\$" build/hmx_dynsyms.txt || { echo "FAIL: missing export $sym" >&2; exit 1; }
  done
  if grep -qE '(qurt_hmx_|expf)' build/hmx_dynsyms.txt; then
    echo "FAIL: forbidden qurt_hmx_* or expf symbol in .dynsym" >&2; exit 1
  fi
  if [ "$objdump" = "llvm-objdump" ]; then
    "$objdump" -d --mattr=+hvxv73,+hvx-length128b "$SO" > build/libfreehexagon_hmx_skel.dis
  else
    "$objdump" -d "$SO" > build/libfreehexagon_hmx_skel.dis
  fi
  for word in a6e0c013 920647e4 9208e9ef 9203c3fe a6ffda10 a6eacb18 syncht; do
    grep -q "$word" build/libfreehexagon_hmx_skel.dis || { echo "FAIL: missing $word in disassembly" >&2; exit 1; }
  done
  echo "build_freehexagon_hmx_dsp: OK ($SO)"
}

if [ -n "${FH_DOCKER_IMAGE:-}" ]; then
  echo "build_freehexagon_hmx_dsp: docker image=$FH_DOCKER_IMAGE"
  docker run --rm -i --platform linux/arm64 -v "$REPO_ROOT:/w" -w /w \
    "$FH_DOCKER_IMAGE" bash scripts/build_freehexagon_hmx_dsp.sh
else
  build_and_verify "${CC:-clang}"
fi
