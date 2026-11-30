#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# build_freehexagon_llm_dsp.sh - Build and verify the FreeHexagon v73 HVX 128B
# end-to-end 4-bit LLM DSP skeleton (libfreehexagon_llm_skel.so) with upstream
# LLVM.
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
SO="build/libfreehexagon_llm_skel.so"

build_and_verify() {
  local cc="${1:-clang}"
  "$cc" --version | head -n 1
  "$cc" --target=hexagon -mcpu=hexagonv73 -mhvx -mhvx-length=128b \
    -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -O3 -fPIC \
    -nostdlib -shared -fuse-ld=lld \
    -Wl,-T,src/hexagon_skel.lds \
    -Wl,-z,max-page-size=4096 -Wl,-z,common-page-size=4096 \
    -Wl,-z,norelro -Wl,--hash-style=sysv -Wl,-Bsymbolic -Wl,--build-id=none \
    -Wl,-soname,libfreehexagon_llm_skel.so \
    -Iinclude -o "$SO" src/freehexagon_llm_skel.c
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
  for sym in freehexagon_llm_skel_invoke freehexagon_llm_skel_handle_invoke skel_invoke; do
    "$readelf" --dyn-syms "$SO" | grep -q "$sym" || { echo "FAIL: missing export $sym" >&2; exit 1; }
  done
  if "$readelf" --dyn-syms "$SO" | grep -qE '(qurt_hmx_|expf)'; then
    echo "FAIL: forbidden qurt_hmx_* or expf symbol in .dynsym" >&2; exit 1
  fi
  if [ "$objdump" = "llvm-objdump" ]; then
    "$objdump" -d --mattr=+hvxv73,+hvx-length128b "$SO" > build/libfreehexagon_llm_skel.dis
  else
    "$objdump" -d "$SO" > build/libfreehexagon_llm_skel.dis
  fi
  for pat in vlut32 vrmpy l2fetch 'vmem(' 'c31:30' 'c15:14'; do
    grep -q "$pat" build/libfreehexagon_llm_skel.dis || { echo "FAIL: no $pat in disassembly" >&2; exit 1; }
  done
  echo "build_freehexagon_llm_dsp: OK ($SO)"
}

if [ -n "${FH_DOCKER_IMAGE:-}" ]; then
  echo "build_freehexagon_llm_dsp: docker image=$FH_DOCKER_IMAGE"
  docker run --rm -i --platform linux/arm64 -v "$REPO_ROOT:/w" -w /w \
    "$FH_DOCKER_IMAGE" bash scripts/build_freehexagon_llm_dsp.sh
else
  build_and_verify "${CC:-clang}"
fi
