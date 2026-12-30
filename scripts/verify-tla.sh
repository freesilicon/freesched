#!/usr/bin/env bash
# Bounded TLA+ verification for freesched DMA-BUF, sync_file, and fence ownership.
#
# Defaults to pinned native everystate (v0.4.14, MIT) running spec/tla/suite.json
# (positive safety/liveness configs + broken-mutation controls). Supports
# --engine tlc for Java 21 + tla2tools.jar fallback and --conform for debug-only
# C++ runtime trace conformance replay.
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

EVERYSTATE_VERSION="0.4.14"
EVERYSTATE_BASE_URL="https://github.com/mattzcarey/everystate/releases/download/v${EVERYSTATE_VERSION}"
TLA_TOOLS_URL="https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar"
TLA_TOOLS_SHA256="b6cd3c359d6b9f5ee8af6699fb8e0e87606cbbff644954fbe79fd8f4b68da6f7"
CACHE_ROOT="${FREESCHED_TLA_CACHE:-${HOME}/.cache/freesched}"
CACHE_JAR="${TLA2TOOLS_JAR:-${CACHE_ROOT}/tla2tools.jar}"

ENGINE="${TLA_ENGINE:-everystate}"
RUN_CONFORM=0
PRINT_BIN=0

usage() {
  cat <<'EOF'
Usage: scripts/verify-tla.sh [options]

Options:
  --engine <everystate|tlc>  Model checker engine (default: everystate, or $TLA_ENGINE)
  --conform                  Also build debug-trace C++ test, replay emitted traces via
                             everystate conform, and verify negative controls
  --print-bin                Print resolved pinned everystate binary path and exit
  -h, --help                 Show this help message

Environment:
  EVERYSTATE_BIN             User-trusted override path to an exact everystate 0.4.14 binary
                             (skips SHA-256 pin; implicitly resolved PATH and cached binaries
                             are always verified against hardcoded platform SHA-256 pins).
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --engine)
      if [ $# -lt 2 ]; then
        echo "ERROR: --engine requires an argument (everystate|tlc)" >&2
        exit 2
      fi
      ENGINE="$2"
      shift 2
      ;;
    --engine=*)
      ENGINE="${1#--engine=}"
      shift
      ;;
    --conform)
      RUN_CONFORM=1
      shift
      ;;
    --print-bin)
      PRINT_BIN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$ENGINE" in
  everystate|tlc) ;;
  *)
    echo "ERROR: unsupported --engine '$ENGINE' (expected everystate or tlc)" >&2
    exit 2
    ;;
esac

if [ "$RUN_CONFORM" = "1" ] && [ "$ENGINE" != "everystate" ]; then
  echo "ERROR: --conform requires --engine everystate" >&2
  exit 2
fi

verify_sha256() {
  local file="$1"
  local expected="$2"
  local label="$3"
  local actual=""
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    echo "ERROR: neither sha256sum nor shasum found to verify ${label}" >&2
    return 1
  fi
  if [ "$actual" != "$expected" ]; then
    echo "ERROR: ${label} SHA-256 mismatch (expected $expected, got $actual)" >&2
    return 1
  fi
}

detect_everystate_platform() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    Darwin:arm64)              echo "darwin-arm64" ;;
    Darwin:x86_64)             echo "darwin-x64" ;;
    Linux:x86_64|Linux:amd64)  echo "linux-x64" ;;
    Linux:aarch64|Linux:arm64) echo "linux-arm64" ;;
    *)
      echo "ERROR: unsupported platform for prebuilt everystate: ${os}/${arch}" >&2
      return 1
      ;;
  esac
}

everystate_tar_sha256_for_platform() {
  case "$1" in
    darwin-arm64) echo "add05a1632a573fd7b93a1b1e070fc1b9599831146fa3ee2b0ab0a573329d9ff" ;;
    darwin-x64)   echo "856fbb62f983933bd91bedbd42a7e4933b9a8f111352f7fd96e7609579d80981" ;;
    linux-x64)    echo "ea859928a337615de7eb28498c0788bdbe705238134728af9c25c62d435dcb6e" ;;
    linux-arm64)  echo "0cedff4c1bf5a1e8aa1476937c176260637018f1984640fbf2c4fedb18041869" ;;
    *)
      echo "ERROR: no pinned tarball SHA-256 for everystate platform '$1'" >&2
      return 1
      ;;
  esac
}

everystate_bin_sha256_for_platform() {
  case "$1" in
    darwin-arm64) echo "8a57e15a2518f07eb06935644033cc29fb85f78f3e6a34fbcf357b66a70cae6c" ;;
    darwin-x64)   echo "124cb103039740e505cbfa2ec2b8ecd67cafa7de8c9b1532e10b2337c8fea20e" ;;
    linux-x64)    echo "8f61283457f97336026e78f0c7fa16a513eb1d9dbf999cbafa00d582f5fd1ece" ;;
    linux-arm64)  echo "f9fc450b5a23af0777d86ed7ea0973a9176f583709dd97f97ca0d2a8e16a85db" ;;
    *)
      echo "ERROR: no pinned binary SHA-256 for everystate platform '$1'" >&2
      return 1
      ;;
  esac
}

is_exact_everystate_version() {
  local bin="$1"
  local ver=""
  [ -x "$bin" ] || return 1
  ver="$("$bin" --version 2>/dev/null)" || return 1
  [ "$ver" = "everystate ${EVERYSTATE_VERSION}" ]
}

EVERYSTATE_RESOLVED=""

resolve_everystate() {
  EVERYSTATE_RESOLVED=""

  # Explicit user-trusted override: must still report exact version and exit 0.
  if [ -n "${EVERYSTATE_BIN:-}" ]; then
    if is_exact_everystate_version "$EVERYSTATE_BIN"; then
      EVERYSTATE_RESOLVED="$EVERYSTATE_BIN"
      return 0
    fi
    echo "ERROR: EVERYSTATE_BIN='$EVERYSTATE_BIN' is missing or not exact 'everystate ${EVERYSTATE_VERSION}'" >&2
    return 1
  fi

  local platform="" expected_tar_sha="" expected_bin_sha="" asset_name="" cache_dir="" cache_bin=""
  platform="$(detect_everystate_platform)" || return 1
  expected_tar_sha="$(everystate_tar_sha256_for_platform "$platform")" || return 1
  expected_bin_sha="$(everystate_bin_sha256_for_platform "$platform")" || return 1
  asset_name="everystate-${platform}.tar.gz"
  cache_dir="${CACHE_ROOT}/everystate-v${EVERYSTATE_VERSION}-${platform}"
  cache_bin="${cache_dir}/everystate"

  # Implicit PATH binary is accepted only if it matches the cryptographic pin AND exact version.
  local path_bin=""
  path_bin="$(command -v everystate 2>/dev/null || true)"
  if [ -n "$path_bin" ] && [ -x "$path_bin" ]; then
    if verify_sha256 "$path_bin" "$expected_bin_sha" "$path_bin" 2>/dev/null && \
       is_exact_everystate_version "$path_bin"; then
      EVERYSTATE_RESOLVED="$path_bin"
      return 0
    fi
  fi

  # Cached binary must pass cryptographic SHA-256 verification BEFORE execution.
  if [ -e "$cache_bin" ]; then
    if ! verify_sha256 "$cache_bin" "$expected_bin_sha" "$cache_bin"; then
      echo "ERROR: cached everystate failed SHA-256 verification; remove ${cache_bin} and retry" >&2
      return 1
    fi
    if ! is_exact_everystate_version "$cache_bin"; then
      echo "ERROR: cached everystate failed exact version check (expected 'everystate ${EVERYSTATE_VERSION}')" >&2
      return 1
    fi
    EVERYSTATE_RESOLVED="$cache_bin"
    return 0
  fi

  if [ "${TLA_FETCH:-1}" = "0" ] && [ "${CI:-false}" != "true" ]; then
    echo "ERROR: pinned everystate v${EVERYSTATE_VERSION} not found at ${cache_bin} (set TLA_FETCH=1 or EVERYSTATE_BIN)" >&2
    return 1
  fi

  mkdir -p "$cache_dir"
  local tmp_dir=""
  tmp_dir="$(mktemp -d "${cache_dir}/.download.XXXXXX")" || return 1
  local tmp_tar="${tmp_dir}/${asset_name}"
  echo "Fetching pinned everystate v${EVERYSTATE_VERSION} (${platform}) into ${cache_bin}..." >&2
  if ! curl -fsSL -o "$tmp_tar" "${EVERYSTATE_BASE_URL}/${asset_name}"; then
    rm -rf "$tmp_dir"
    return 1
  fi
  if ! verify_sha256 "$tmp_tar" "$expected_tar_sha" "$asset_name"; then
    rm -rf "$tmp_dir"
    return 1
  fi
  if ! tar -xzf "$tmp_tar" -C "$tmp_dir"; then
    rm -rf "$tmp_dir"
    return 1
  fi
  if [ ! -f "${tmp_dir}/everystate" ] || \
     ! verify_sha256 "${tmp_dir}/everystate" "$expected_bin_sha" "everystate (${platform})"; then
    rm -rf "$tmp_dir"
    return 1
  fi
  if ! chmod +x "${tmp_dir}/everystate"; then
    rm -rf "$tmp_dir"
    return 1
  fi
  if ! is_exact_everystate_version "${tmp_dir}/everystate"; then
    rm -rf "$tmp_dir"
    echo "ERROR: extracted everystate binary failed exact version check ('everystate ${EVERYSTATE_VERSION}')" >&2
    return 1
  fi
  if ! mv "${tmp_dir}/everystate" "$cache_bin"; then
    rm -rf "$tmp_dir"
    return 1
  fi
  rm -rf "$tmp_dir"
  EVERYSTATE_RESOLVED="$cache_bin"
}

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

WORK_TMP=""
cleanup_work_tmp() {
  if [ -n "${WORK_TMP:-}" ]; then
    rm -rf "$WORK_TMP"
  fi
}
trap cleanup_work_tmp EXIT

run_tlc_engine() {
  local java_bin=""
  java_bin="$(resolve_java || true)"
  if [ -z "$java_bin" ]; then
    echo "ERROR: Java 21 runtime not found (set JAVA_HOME or install java on PATH)" >&2
    exit 1
  fi

  if [ ! -f "$CACHE_JAR" ]; then
    if [ "${TLA_FETCH:-1}" != "0" ] || [ "${CI:-false}" = "true" ]; then
      local jar_dir="" tmp_jar=""
      jar_dir="$(dirname "$CACHE_JAR")"
      mkdir -p "$jar_dir"
      tmp_jar="$(mktemp "${jar_dir}/.tla2tools.XXXXXX")"
      echo "Fetching pinned tla2tools.jar (v1.8.0) into $CACHE_JAR..."
      if ! curl -fsSL -o "$tmp_jar" "$TLA_TOOLS_URL" || \
         ! verify_sha256 "$tmp_jar" "$TLA_TOOLS_SHA256" "tla2tools.jar"; then
        rm -f "$tmp_jar"
        exit 1
      fi
      mv "$tmp_jar" "$CACHE_JAR"
    else
      echo "ERROR: tla2tools.jar not found at $CACHE_JAR (run with TLA_FETCH=1 or set TLA2TOOLS_JAR)" >&2
      exit 1
    fi
  else
    verify_sha256 "$CACHE_JAR" "$TLA_TOOLS_SHA256" "tla2tools.jar"
  fi

  WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/freesched-tlc.XXXXXX")"

  run_tlc_cfg() {
    local cfg="$1"
    local label="$2"
    local meta="${WORK_TMP}/${label}"
    mkdir -p "$meta"
    echo "=== TLC: ${label} (${cfg}) ==="
    "$java_bin" -XX:+UseParallelGC -cp "$CACHE_JAR" tlc2.TLC \
      -workers auto -cleanup -metadir "$meta" \
      -config "$cfg" spec/tla/DmabufFenceOwnership.tla
  }

  run_tlc_cfg "spec/tla/DmabufFenceOwnership.cfg" "safety_2buf_symmetry"
  run_tlc_cfg "spec/tla/DmabufFenceOwnershipMultiHandoff.cfg" "safety_1buf_multihandoff"
  run_tlc_cfg "spec/tla/DmabufFenceOwnershipLiveness.cfg" "liveness_1buf_fair"
  echo "TLA+/TLC verification PASSED."
}

assert_conform_rejects() {
  local es_bin="$1"
  local trace_file="$2"
  local expected_action="$3"
  local label="$4"

  echo "=== everystate conform (negative control: ${label}) ==="
  set +e
  local neg_out=""
  neg_out="$("$es_bin" conform -json -config spec/tla/DmabufFenceOwnership.cfg \
    -trace "$trace_file" spec/tla/DmabufFenceOwnership.tla 2>&1)"
  local neg_rc=$?
  set -e
  echo "$neg_out"
  if [ "$neg_rc" -ne 20 ]; then
    echo "ERROR: [${label}] expected everystate conform exit 20, got ${neg_rc}" >&2
    exit 1
  fi
  python3 - "$neg_out" "$expected_action" "$label" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
expected_action = sys.argv[2]
label = sys.argv[3]
assert data.get("status") == "mismatch", f"{label}: expected status=mismatch, got {data.get('status')!r}"
got_action = ((data.get("failed") or {}).get("observation") or {}).get("action")
assert got_action == expected_action, (
    f"{label}: expected rejection at action {expected_action!r}, got {got_action!r}"
)
PY
}

run_conform_check() {
  local es_bin="$1"
  local host_cc="${CC:-${HOST_CC:-}}"
  local host_cxx="${CXX:-${HOST_CXX:-}}"
  if [ -z "$host_cc" ]; then
    if command -v clang >/dev/null 2>&1; then
      host_cc="clang"
    elif command -v gcc >/dev/null 2>&1; then
      host_cc="gcc"
    else
      echo "ERROR: neither clang nor gcc found for debug trace conformance build" >&2
      exit 1
    fi
  fi
  if [ -z "$host_cxx" ]; then
    if command -v clang++ >/dev/null 2>&1; then
      host_cxx="clang++"
    elif command -v g++ >/dev/null 2>&1; then
      host_cxx="g++"
    else
      echo "ERROR: neither clang++ nor g++ found for debug trace conformance build" >&2
      exit 1
    fi
  fi

  local jobs="4"
  if command -v nproc >/dev/null 2>&1; then
    jobs="$(nproc)"
  elif command -v sysctl >/dev/null 2>&1; then
    jobs="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  fi

  WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/freesched-tla-conform.XXXXXX")"

  local bdir="${WORK_TMP}/build"
  local tdir="${WORK_TMP}/traces"
  mkdir -p "$bdir" "$tdir"

  echo "=== Building debug-trace test_dmabuf_fence_faults (FS_ENABLE_TLA_TRACE=1) ==="
  make -j"$jobs" \
    HOST_CC="$host_cc" \
    HOST_CXX="$host_cxx" \
    BUILD_DIR="$bdir" \
    CXXFLAGS="-std=c++17 -O1 -g -Wall -Wextra -Werror -fno-exceptions -fno-rtti -DFS_ENABLE_TLA_TRACE=1 -I${REPO_ROOT}/include -I${REPO_ROOT}/src" \
    "${bdir}/test_dmabuf_fence_faults"

  echo "=== Emitting runtime DMA-BUF/fence/cancel traces ==="
  FREESCHED_MOCK=1 FS_TLA_TRACE_DIR="$tdir" "${bdir}/test_dmabuf_fence_faults"

  local tr_iova="${tdir}/trace_iova_cancel.jsonl"
  local tr_handoff="${tdir}/trace_handoff_rollback_pool.jsonl"

  echo "=== Checking required ordered trace milestones ==="
  python3 - "$tr_iova" "$tr_handoff" <<'PY'
import json, sys

def load_trace(path):
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert rows, f"empty trace: {path}"
    return rows

def assert_subsequence(rows, expected, label):
    actions = [r.get("action") for r in rows]
    idx = 0
    for act in actions:
        if idx < len(expected) and act == expected[idx]:
            idx += 1
    assert idx == len(expected), (
        f"{label}: missing ordered milestone {expected[idx]!r}; got actions={actions}"
    )

iova_rows = load_trace(sys.argv[1])
assert_subsequence(
    iova_rows,
    ["SubmitOp", "CancelFence", "PhysicalCompleteOk", "CloseFence", "ReleaseBuffer"],
    "trace_iova_cancel",
)

handoff_rows = load_trace(sys.argv[2])
assert_subsequence(
    handoff_rows,
    ["HandoffStart", "HandoffMapRollback", "HandoffStart", "HandoffMapCommit", "ReleaseBuffer", "AllocFromPool"],
    "trace_handoff_rollback_pool",
)
pool_rel = [
    r for r in handoff_rows
    if r.get("action") == "ReleaseBuffer" and (r.get("params") or {}).get("toPool") is True
]
assert pool_rel, "trace_handoff_rollback_pool: expected ReleaseBuffer with toPool=true before AllocFromPool"
print(f"Trace milestones OK: iova={len(iova_rows)} steps, handoff_rollback_pool={len(handoff_rows)} steps")
PY

  for tr in "$tr_iova" "$tr_handoff"; do
    echo "=== everystate conform (positive): $(basename "$tr") ==="
    "$es_bin" conform -json -config spec/tla/DmabufFenceOwnership.cfg \
      -trace "$tr" spec/tla/DmabufFenceOwnership.tla
  done

  # Negative control 1 (Trace 1): closing an unsignaled fence without PhysicalCompleteOk.
  local bad_close="${tdir}/trace_neg_unsignaled_close.jsonl"
  grep -v '"PhysicalCompleteOk"' "$tr_iova" > "$bad_close"
  assert_conform_rejects "$es_bin" "$bad_close" "CloseFence" \
    "Trace 1 unsignaled CloseFence (missing PhysicalCompleteOk)"

  # Negative control 2 (Trace 1): premature ReleaseBuffer directly after CancelFence while hw active.
  local bad_release="${tdir}/trace_neg_premature_release.jsonl"
  grep -Ev '"(PhysicalCompleteOk|CloseFence)"' "$tr_iova" > "$bad_release"
  assert_conform_rejects "$es_bin" "$bad_release" "ReleaseBuffer" \
    "Trace 1 premature ReleaseBuffer after CancelFence"

  # Negative control 3 (Trace 2): AllocFromPool on a live buffer without prior ReleaseBuffer to pool.
  local bad_pool="${tdir}/trace_neg_alloc_from_pool_live.jsonl"
  python3 - "$tr_handoff" "$bad_pool" <<'PY'
import json, sys
dropped = False
with open(sys.argv[1], encoding="utf-8") as src, open(sys.argv[2], "w", encoding="utf-8") as dst:
    for line in src:
        row = json.loads(line)
        if not dropped and row.get("action") == "ReleaseBuffer" and (row.get("params") or {}).get("toPool") is True:
            dropped = True
            continue
        dst.write(line)
assert dropped, "failed to construct negative control for trace_handoff_rollback_pool"
PY
  assert_conform_rejects "$es_bin" "$bad_pool" "AllocFromPool" \
    "Trace 2 AllocFromPool without ReleaseBuffer to pool"

  echo "TLA+ debug trace conformance PASSED (2 positive traces + 3 negative controls)."
}

if [ "$ENGINE" = "tlc" ]; then
  run_tlc_engine
  exit 0
fi

resolve_everystate
if [ "$PRINT_BIN" = "1" ]; then
  echo "$EVERYSTATE_RESOLVED"
  exit 0
fi

echo "=== everystate (${EVERYSTATE_VERSION}): spec/tla/suite.json ==="
"$EVERYSTATE_RESOLVED" test --no-history --format human spec/tla/suite.json

if [ "$RUN_CONFORM" = "1" ]; then
  run_conform_check "$EVERYSTATE_RESOLVED"
fi

echo "TLA+/everystate verification PASSED."
