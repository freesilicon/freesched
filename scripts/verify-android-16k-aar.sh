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

check_so() {
  local so="$1"
  local aligns
  aligns="$("$READELF" -lW "$so" | awk '$1=="LOAD" {print $NF}')"
  if [ -z "$aligns" ]; then
    echo "ERROR: no LOAD segments in $so" >&2
    return 1
  fi
  local a
  for a in $aligns; do
    local dec
    dec=$((a))
    if [ "$dec" -lt 16384 ]; then
      echo "ERROR: $so LOAD segment alignment $a < 16384 (16 KiB)" >&2
      return 1
    fi
  done
  local bytes
  bytes="$(wc -c < "$so" | tr -d ' ')"
  local align_summary
  align_summary="$(echo "$aligns" | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
  echo "OK 16 KiB LOAD alignment: $so (bytes=${bytes}, PT_LOAD align=[${align_summary}])"
}

FAIL=0
for artifact in "$@"; do
  case "$artifact" in
    *.so)
      check_so "$artifact" || FAIL=1
      ;;
    *.aar)
      TMP="$(mktemp -d)"
      # shellcheck disable=SC2064
      trap "rm -rf \"$TMP\"" EXIT
      # Reject zip-slip entries before extraction (defense in depth).
      python3 - "$artifact" <<'PY' || FAIL=1
import sys, zipfile
for name in zipfile.ZipFile(sys.argv[1]).namelist():
    if name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/"):
        print(f"ERROR: zip-slip entry in {sys.argv[1]}: {name}", file=sys.stderr)
        sys.exit(1)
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
      # so the platform can mmap them directly at 16 KiB alignment.
      if command -v zipinfo >/dev/null 2>&1; then
        while IFS= read -r line; do
          case "$line" in
            *"defN"*".so"*|*"defX"*".so"*|*"bzip2"*".so"*)
              echo "ERROR: compressed native library in $artifact: $line" >&2
              FAIL=1
              ;;
          esac
        done <<EOF
$(zipinfo -v "$artifact" 2>/dev/null | grep -E 'file security status|compression method:' || true)
EOF
        # Simpler authoritative check via python zipfile metadata.
        python3 - "$artifact" <<'PY' || FAIL=1
import sys, zipfile
bad = [i.filename for i in zipfile.ZipFile(sys.argv[1]).infolist()
       if i.filename.endswith(".so") and i.compress_type != zipfile.ZIP_STORED]
for name in bad:
    print(f"ERROR: .so not stored uncompressed: {name}", file=sys.stderr)
sys.exit(1 if bad else 0)
PY
      fi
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
      else
        echo "NOTE: zipalign not found; skipped zipalign -P 16 check for $artifact"
      fi
      AAR_BYTES="$(wc -c < "$artifact" | tr -d ' ')"
      echo "OK AAR package: $artifact (bytes=${AAR_BYTES})"
      rm -rf "$TMP"
      trap - EXIT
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
