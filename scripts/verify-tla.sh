#!/usr/bin/env bash
# Bounded TLA+/TLC verification for freesched DMA-BUF, sync_file, and fence ownership.
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

TLA_TOOLS_URL="https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar"
TLA_TOOLS_SHA256="b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7"
CACHE_JAR="${TLA2TOOLS_JAR:-${HOME}/.cache/freesched/tla2tools.jar}"

resolve_java() {
  if [ -n "${JAVA_HOME:-}" ] && [ -x "${JAVA_HOME}/bin/java" ]; then
    echo "${JAVA_HOME}/bin/java"
    return 0
  fi
  if [ -x "${HOME}/.local/share/mise/installs/java/21/bin/java" ]; then
    echo "${HOME}/.local/share/mise/installs/java/21/bin/java"
    return 0
  fi
  if command -v java >/dev/null 2>&1; then
    command -v java
    return 0
  fi
  return 1
}

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual=""
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    echo "ERROR: neither sha256sum nor shasum found to verify tla2tools.jar" >&2
    return 1
  fi
  if [ "$actual" != "$expected" ]; then
    echo "ERROR: tla2tools.jar SHA-256 mismatch (expected $expected, got $actual)" >&2
    return 1
  fi
}

JAVA_BIN="$(resolve_java || true)"
if [ -z "$JAVA_BIN" ]; then
  echo "ERROR: Java 21 runtime not found (set JAVA_HOME or install java on PATH)" >&2
  exit 1
fi

if [ ! -f "$CACHE_JAR" ]; then
  if [ "${TLA_FETCH:-0}" = "1" ] || [ "${CI:-false}" = "true" ]; then
    mkdir -p "$(dirname "$CACHE_JAR")"
    echo "Fetching pinned tla2tools.jar (v1.8.0) into $CACHE_JAR..."
    curl -fsSL -o "${CACHE_JAR}.tmp" "$TLA_TOOLS_URL"
    verify_sha256 "${CACHE_JAR}.tmp" "$TLA_TOOLS_SHA256"
    mv "${CACHE_JAR}.tmp" "$CACHE_JAR"
  else
    echo "ERROR: tla2tools.jar not found at $CACHE_JAR (run with TLA_FETCH=1 or set TLA2TOOLS_JAR)" >&2
    exit 1
  fi
else
  verify_sha256 "$CACHE_JAR" "$TLA_TOOLS_SHA256"
fi

WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/freesched-tlc.XXXXXX")"
trap 'rm -rf "$WORK_TMP"' EXIT

run_tlc() {
  local cfg="$1"
  local label="$2"
  local meta="${WORK_TMP}/${label}"
  mkdir -p "$meta"
  echo "=== TLC: ${label} (${cfg}) ==="
  "$JAVA_BIN" -XX:+UseParallelGC -cp "$CACHE_JAR" tlc2.TLC \
    -workers auto -cleanup -metadir "$meta" \
    -config "$cfg" spec/tla/DmabufFenceOwnership.tla
}

run_tlc "spec/tla/DmabufFenceOwnership.cfg" "safety_2buf_symmetry"
run_tlc "spec/tla/DmabufFenceOwnershipMultiHandoff.cfg" "safety_1buf_multihandoff"
run_tlc "spec/tla/DmabufFenceOwnershipLiveness.cfg" "liveness_1buf_fair"

echo "TLA+/TLC verification PASSED."
