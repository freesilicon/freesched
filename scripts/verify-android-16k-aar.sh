#!/usr/bin/env bash
# Verify 16 KiB-page compatibility of an Android AAR (or a bare .so):
#   1. Every ELF LOAD segment is aligned to at least 16384 bytes.
#   2. Native libraries in the AAR are stored uncompressed.
#   3. The AAR passes zipalign -P 16 verification when zipalign exists.
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Usage: scripts/verify-android-16k-aar.sh <file.aar|libfreesched.so> [...]
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Usage: $0 <file.aar|libfreesched.so> [...]" >&2
  exit 2
fi

READELF="${READELF:-}"
if [ -z "$READELF" ]; then
  if command -v readelf >/dev/null 2>&1; then
    READELF=readelf
  elif command -v llvm-readelf >/dev/null 2>&1; then
    READELF=llvm-readelf
  elif [ -n "${ANDROID_NDK_HOME:-}" ]; then
    READELF="$(ls "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/*/bin/llvm-readelf 2>/dev/null | head -n 1 || true)"
  fi
fi
if [ -z "$READELF" ] || ! command -v "$READELF" >/dev/null 2>&1 && [ ! -x "$READELF" ]; then
  echo "ERROR: readelf/llvm-readelf not found (set READELF or ANDROID_NDK_HOME)" >&2
  exit 1
fi

TMP_DIRS=()
cleanup_tmp() {
  local d
  for d in "${TMP_DIRS[@]+"${TMP_DIRS[@]}"}"; do
    rm -rf "$d"
  done
}
trap cleanup_tmp EXIT

check_so() {
  local so="$1"
  local phdrs
  if ! phdrs="$("$READELF" -lW "$so")"; then
    echo "ERROR: readelf failed on $so" >&2
    return 1
  fi
  local aligns
  aligns="$(printf '%s\n' "$phdrs" | awk '$1=="LOAD" {print $2, $3, $NF}')" || return 1
  if [ -z "$aligns" ]; then
    echo "ERROR: no LOAD segments in $so" >&2
    return 1
  fi
  local p_off p_vaddr p_align
  while read -r p_off p_vaddr p_align; do
    local a_dec=$((p_align)) o_dec=$((p_off)) v_dec=$((p_vaddr))
    if [ "$a_dec" -lt 16384 ] || [ $((a_dec & (a_dec - 1))) -ne 0 ] || \
       [ $((o_dec % a_dec)) -ne $((v_dec % a_dec)) ] || \
       [ $((o_dec % 16384)) -ne $((v_dec % 16384)) ]; then
      echo "ERROR: $so invalid LOAD alignment (off=$p_off vaddr=$p_vaddr align=$p_align)" >&2
      return 1
    fi
  done <<< "$aligns"
  local bytes
  bytes="$(wc -c < "$so" | tr -d ' ')"
  local align_summary
  align_summary="$(printf '%s\n' "$aligns" | awk '{print $3}' | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
  echo "OK 16 KiB LOAD alignment: $so (bytes=${bytes}, PT_LOAD align=[${align_summary}])"
}

FAIL=0
for artifact in "$@"; do
  case "$artifact" in
    *.so)
      check_so "$artifact" || FAIL=1
      ;;
    *.aar|*.apk)
      TMP="$(mktemp -d)"
      TMP_DIRS+=("$TMP")
      # Reject zip-slip, symlink, and duplicate .so entries before extraction.
      python3 - "$artifact" <<'PY' || { FAIL=1; continue; }
import stat, sys, zipfile
path = sys.argv[1]
seen_so = set()
bad = []
with zipfile.ZipFile(path) as zf:
    infos = zf.infolist()
    names = {i.filename for i in infos}
    for info in infos:
        name = info.filename
        if name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/"):
            bad.append(f"ERROR: zip-slip entry in {path}: {name}")
        if stat.S_ISLNK((info.external_attr >> 16) & 0o170000):
            bad.append(f"ERROR: symlink entry rejected in {path}: {name}")
        if name.endswith(".so"):
            if name in seen_so:
                bad.append(f"ERROR: duplicate .so entry in {path}: {name}")
            seen_so.add(name)
    if path.endswith(".aar") and not ({"LICENSE", "META-INF/LICENSE"} & names):
        bad.append(f"ERROR: missing LICENSE or META-INF/LICENSE in {path} (L-02/L-07)")
for msg in bad:
    print(msg, file=sys.stderr)
sys.exit(1 if bad else 0)
PY
      unzip -o -q "$artifact" -d "$TMP"
      FOUND=0
      while IFS= read -r so; do
        FOUND=1
        check_so "$so" || FAIL=1
      done <<EOF
$(find "$TMP" -name '*.so' -type f | sort)
EOF
      if [ "$FOUND" -eq 0 ]; then
        echo "ERROR: no .so entries in $artifact" >&2
        FAIL=1
      fi
      # Native libs must be stored (method 0 = Stored), not deflated,
      # and start at a 16 KiB-aligned payload offset in the archive so the
      # platform can mmap them directly on 16 KiB-page devices.
      python3 - "$artifact" <<'PY' || FAIL=1
import struct, sys, zipfile
path = sys.argv[1]
bad = []
with open(path, "rb") as raw, zipfile.ZipFile(path) as zf:
    for info in zf.infolist():
        if not info.filename.endswith(".so"):
            continue
        if info.compress_type != zipfile.ZIP_STORED:
            bad.append(f"ERROR: .so not stored uncompressed: {info.filename}")
            continue
        raw.seek(info.header_offset)
        lfh = raw.read(30)
        if len(lfh) != 30 or lfh[:4] != b"PK\x03\x04":
            bad.append(f"ERROR: invalid local file header for {info.filename}")
            continue
        name_len, extra_len = struct.unpack_from("<HH", lfh, 26)
        data_offset = info.header_offset + 30 + name_len + extra_len
        if data_offset % 16384 != 0:
            bad.append(
                f"ERROR: .so data offset {data_offset} (0x{data_offset:x}) "
                f"not 16 KiB aligned: {info.filename}"
            )
for msg in bad:
    print(msg, file=sys.stderr)
sys.exit(1 if bad else 0)
PY
      ZIPALIGN="${ZIPALIGN:-}"
      if [ -z "$ZIPALIGN" ] && command -v zipalign >/dev/null 2>&1; then
        ZIPALIGN=zipalign
      fi
      if [ -n "$ZIPALIGN" ]; then
        if "$ZIPALIGN" -c -P 16 -v 4 "$artifact" >/dev/null 2>&1; then
          echo "OK zipalign -P 16: $artifact"
        else
          echo "ERROR: zipalign -P 16 verification failed: $artifact" >&2
          FAIL=1
        fi
      elif [ "${REQUIRE_ZIPALIGN:-0}" = "1" ]; then
        echo "ERROR: zipalign not found and REQUIRE_ZIPALIGN=1 for $artifact" >&2
        FAIL=1
      else
        echo "NOTE: zipalign not found; skipped zipalign -P 16 check for $artifact"
      fi
      AAR_BYTES="$(wc -c < "$artifact" | tr -d ' ')"
      echo "OK AAR package: $artifact (bytes=${AAR_BYTES})"
      ;;
    *)
      echo "ERROR: unsupported artifact (want .aar or .so): $artifact" >&2
      FAIL=1
      ;;
  esac
done

if [ "$FAIL" -ne 0 ]; then
  echo "16 KiB AAR verification FAILED" >&2
  exit 1
fi
echo "16 KiB AAR verification PASSED."
