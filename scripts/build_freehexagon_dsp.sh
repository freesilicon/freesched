#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# build_freehexagon_dsp.sh - Build and verify the FreeHexagon v73 HVX 128B
# DSP skeleton (libfreehexagon_vlut_skel.so) with upstream LLVM.
#
# Output goes to build/ and is never tracked in git.  Uses a native
# hexagon-capable clang when FH_DOCKER_IMAGE is unset, otherwise runs the
# build inside the given Docker image with the repo mounted read-write.
#
# Overrides: FH_DOCKER_IMAGE, CC (native mode hexagon clang).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p build
SO="build/libfreehexagon_vlut_skel.so"

build_and_verify() {
  local cc="${1:-clang}"
  "$cc" --version | head -n 1
  "$cc" --target=hexagon -mcpu=hexagonv73 -mhvx -mhvx-length=128b \
    -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -O2 -fPIC \
    -nostdlib -shared -fuse-ld=lld \
    -Wl,-T,src/hexagon_skel.lds \
    -Wl,-z,max-page-size=4096 -Wl,-z,common-page-size=4096 \
    -Wl,-z,norelro -Wl,--hash-style=sysv -Wl,-Bsymbolic -Wl,--build-id=none \
    -Wl,-soname,libfreehexagon_vlut_skel.so \
    -Iinclude -o "$SO" src/freehexagon_vlut_skel.c
  ls -l "$SO"
  local readelf="llvm-readelf"
  command -v llvm-readelf >/dev/null 2>&1 || readelf="readelf"
  local objdump="llvm-objdump"
  command -v llvm-objdump >/dev/null 2>&1 || objdump="objdump"
  "$readelf" -h "$SO"
  "$readelf" -h "$SO" | grep -qi 'Hexagon' || { echo "FAIL: not EM_HEXAGON" >&2; exit 1; }
  "$readelf" -h "$SO" | grep -q '0x73' || { echo "FAIL: missing Flags 0x73" >&2; exit 1; }
  "$readelf" -h "$SO" | grep -q 'ELF32' || { echo "FAIL: not ELF32" >&2; exit 1; }
  "$readelf" -l "$SO"
  if "$readelf" -l "$SO" | grep -qE '^  (PHDR|GNU_RELRO|GNU_STACK)'; then
    echo "FAIL: forbidden PHDR/GNU_RELRO/GNU_STACK" >&2; exit 1
  fi
  "$readelf" -d "$SO" || true
  if "$readelf" -d "$SO" 2>/dev/null | grep -q 'NEEDED'; then
    echo "FAIL: skeleton has DT_NEEDED" >&2; exit 1
  fi
  "$readelf" -d "$SO" | grep -q '(HASH)' || { echo "FAIL: missing SysV DT_HASH" >&2; exit 1; }
  for sym in freehexagon_vlut_skel_invoke freehexagon_vlut_skel_handle_invoke skel_invoke; do
    "$readelf" --dyn-syms "$SO" | grep -q "$sym" || { echo "FAIL: missing export $sym" >&2; exit 1; }
  done
  # llvm-objdump needs +hvx to decode HVX packets in v73 ELFs.
  if [ "$objdump" = "llvm-objdump" ]; then
    "$objdump" -d --mattr=+hvx "$SO" > build/libfreehexagon_vlut_skel.dis
  else
    "$objdump" -d "$SO" > build/libfreehexagon_vlut_skel.dis
  fi
  grep -qi 'vlut32' build/libfreehexagon_vlut_skel.dis || { echo "FAIL: no vlut32 in disassembly" >&2; exit 1; }
  grep -qi 'vrmpy' build/libfreehexagon_vlut_skel.dis || { echo "FAIL: no vrmpy in disassembly" >&2; exit 1; }
  grep -qi 'vmemu' build/libfreehexagon_vlut_skel.dis || { echo "FAIL: no vmemu in disassembly" >&2; exit 1; }
  grep -q 'c31:30' build/libfreehexagon_vlut_skel.dis || { echo "FAIL: no c31:30 timer read" >&2; exit 1; }
  echo "build_freehexagon_dsp: OK ($SO)"
}

if [ -n "${FH_DOCKER_IMAGE:-}" ]; then
  echo "build_freehexagon_dsp: docker image=$FH_DOCKER_IMAGE"
  docker run --rm -i --platform linux/arm64 -v "$REPO_ROOT:/w" -w /w \
    "$FH_DOCKER_IMAGE" bash scripts/build_freehexagon_dsp.sh
else
  build_and_verify "${CC:-clang}"
fi
