#!/usr/bin/env bash
# Companion Android stock-device helper for fsbench & fs_route_replay.
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Strictly separates:
#   - adb_shell lane (UID 2000 control lane over ADB)
#   - termux_app lane (Zygote app-seccomp lane executed inside Termux)
#
# Honest scope disclaimers:
#   - Controlled restart parity is NOT an Android lmkd/OOM-killer proof.
#   - Termux app-seccomp execution is NOT a full embedding-APK proof.
#   - No kill immunity or unverified speedup ratios are claimed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LANE=""
SERIAL=""
BIN_DIR="${REPO_ROOT}/build/android-arm64"
OUT_DIR="${REPO_ROOT}/build/android-results"
REMOTE_DIR="/data/local/tmp/freesched-proof"
EXPERTS=128
EXPERT_KIB=256
TOP_K=8
SLOTS=24
IO_THREADS=4
IO_OP="pread"
CACHE_STATE="first_pass_unknown_residency"
DURATION_SEC=60
VERIFY_RESTART=0
FOREGROUND_SWITCHES=0

usage() {
  cat <<'EOF'
Usage: scripts/fsbench-android.sh --lane <adb_shell|termux_app> [options]

Lanes (NEVER mixed):
  --lane adb_shell             Push arm64 binaries to /data/local/tmp/freesched-proof
                               and run UID 2000 control lane via adb shell.
  --lane termux_app            Run directly inside Termux (Zygote app seccomp) OR
                               print exact Termux staging instructions if invoked on host.

Options:
  --serial <adb_serial>        Target ADB device serial (optional)
  --bin-dir <dir>              Directory holding android-arm64 fsbench binary
  --out-dir <dir>              Output directory for JSON + Markdown result cards
  --experts <N>                Synthetic expert count (default: 128)
  --expert-kib <N>             Synthetic expert size in KiB (default: 256)
  --top-k <N>                  Top-K experts per token (default: 8)
  --slots <N>                  LFU cache slots (default: 24)
  --io-threads <N>             Bounded pread/preadv pool threads (default: 4)
  --io-op <pread|preadv>       64-bit I/O op (default: pread)
  --cache-state <state>        first_pass_unknown_residency|warm_repeat|fadvise_dontneed
  --duration-sec <N>           Wall-clock benchmark duration in seconds (default: 60)
  --verify-restart             Include controlled SIGKILL checkpoint/resume check
  --foreground-switches <N>    Optional scripted foreground app switches (e.g. 5)
                               for Termux lane observation (honest disclaimer: NOT
                               lmkd or embedding-APK proof)
  -h, --help                   Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lane) LANE="$2"; shift 2 ;;
    --serial) SERIAL="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --experts) EXPERTS="$2"; shift 2 ;;
    --expert-kib) EXPERT_KIB="$2"; shift 2 ;;
    --top-k) TOP_K="$2"; shift 2 ;;
    --slots) SLOTS="$2"; shift 2 ;;
    --io-threads) IO_THREADS="$2"; shift 2 ;;
    --io-op) IO_OP="$2"; shift 2 ;;
    --cache-state) CACHE_STATE="$2"; shift 2 ;;
    --duration-sec) DURATION_SEC="$2"; shift 2 ;;
    --verify-restart) VERIFY_RESTART=1; shift ;;
    --foreground-switches) FOREGROUND_SWITCHES="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "$LANE" != "adb_shell" && "$LANE" != "termux_app" ]]; then
  echo "ERROR: --lane must be explicitly 'adb_shell' or 'termux_app' (never mixed)." >&2
  usage
  exit 2
fi

ADB=(adb)
if [[ -n "$SERIAL" ]]; then
  ADB=(adb -s "$SERIAL")
fi

EXTRA_FLAGS=()
if [[ "$VERIFY_RESTART" -eq 1 ]]; then
  EXTRA_FLAGS+=(--verify-restart)
fi

mkdir -p "$OUT_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

if [[ "$LANE" == "adb_shell" ]]; then
  if [[ -n "${TERMUX_VERSION:-}" ]] || [[ "${PREFIX:-}" == *"com.termux"* ]]; then
    echo "ERROR: refusing to run adb_shell lane from inside Termux (never mix lanes)." >&2
    exit 2
  fi
  FSBENCH_BIN="${BIN_DIR}/fsbench"
  if [[ ! -x "$FSBENCH_BIN" ]]; then
    echo "ERROR: missing Android arm64 binary at ${FSBENCH_BIN}." >&2
    echo "Build first with: NDK=<path-to-ndk> make android-arm64" >&2
    exit 1
  fi

  echo "[adb_shell] Pushing fsbench to ${REMOTE_DIR} (UID 2000 control lane)..."
  "${ADB[@]}" shell "mkdir -p '${REMOTE_DIR}'"
  "${ADB[@]}" push "$FSBENCH_BIN" "${REMOTE_DIR}/fsbench" >/dev/null
  "${ADB[@]}" shell "chmod 755 '${REMOTE_DIR}/fsbench'"

  REMOTE_JSON="${REMOTE_DIR}/fsbench_adb_shell_${STAMP}.json"
  REMOTE_MD="${REMOTE_DIR}/fsbench_adb_shell_${STAMP}.md"
  REMOTE_CKPT="${REMOTE_DIR}/fsbench_adb_shell_${STAMP}.ckpt"

  echo "[adb_shell] Running fsbench (duration=${DURATION_SEC}s, cache_state=${CACHE_STATE}, io_op=${IO_OP})..."
  "${ADB[@]}" shell "'${REMOTE_DIR}/fsbench' \
    --synthetic \
    --experts '${EXPERTS}' \
    --expert-kib '${EXPERT_KIB}' \
    --top-k '${TOP_K}' \
    --slots '${SLOTS}' \
    --io-threads '${IO_THREADS}' \
    --io-op '${IO_OP}' \
    --lane adb_shell \
    --storage-class app_private \
    --cache-state '${CACHE_STATE}' \
    --duration-sec '${DURATION_SEC}' \
    --work-dir '${REMOTE_DIR}' \
    --checkpoint '${REMOTE_CKPT}' \
    ${EXTRA_FLAGS[*]:-} \
    --out-json '${REMOTE_JSON}' \
    --out-md '${REMOTE_MD}'"

  LOCAL_JSON="${OUT_DIR}/fsbench_adb_shell_${STAMP}.json"
  LOCAL_MD="${OUT_DIR}/fsbench_adb_shell_${STAMP}.md"
  "${ADB[@]}" pull "$REMOTE_JSON" "$LOCAL_JSON" >/dev/null
  "${ADB[@]}" pull "$REMOTE_MD" "$LOCAL_MD" >/dev/null

  echo "[adb_shell] Result cards saved:"
  echo "  JSON: ${LOCAL_JSON}"
  echo "  MD:   ${LOCAL_MD}"
  exit 0
fi

# termux_app lane (Zygote app-seccomp lane)
if [[ -n "${TERMUX_VERSION:-}" ]] || [[ "${PREFIX:-}" == *"com.termux"* ]]; then
  # Executing directly inside Termux on the Android device.
  TERMUX_WORK="${PREFIX:-/tmp}/tmp/freesched-proof"
  mkdir -p "$TERMUX_WORK"
  FSBENCH_BIN="${BIN_DIR}/fsbench"
  if [[ ! -x "$FSBENCH_BIN" ]]; then
    FSBENCH_BIN="$(command -v fsbench || true)"
  fi
  if [[ -z "$FSBENCH_BIN" || ! -x "$FSBENCH_BIN" ]]; then
    echo "ERROR: fsbench binary not found in ${BIN_DIR} or PATH inside Termux." >&2
    exit 1
  fi

  OUT_JSON="${OUT_DIR}/fsbench_termux_app_${STAMP}.json"
  OUT_MD="${OUT_DIR}/fsbench_termux_app_${STAMP}.md"
  CKPT_FILE="${TERMUX_WORK}/fsbench_termux_app_${STAMP}.ckpt"

  echo "[termux_app] Running inside Termux (Zygote app seccomp; NOT embedding-APK proof)..."
  "$FSBENCH_BIN" \
    --synthetic \
    --experts "$EXPERTS" \
    --expert-kib "$EXPERT_KIB" \
    --top-k "$TOP_K" \
    --slots "$SLOTS" \
    --io-threads "$IO_THREADS" \
    --io-op "$IO_OP" \
    --lane termux_app \
    --storage-class app_private \
    --cache-state "$CACHE_STATE" \
    --duration-sec "$DURATION_SEC" \
    --work-dir "$TERMUX_WORK" \
    --checkpoint "$CKPT_FILE" \
    "${EXTRA_FLAGS[@]}" \
    --out-json "$OUT_JSON" \
    --out-md "$OUT_MD"

  echo "[termux_app] Result cards saved:"
  echo "  JSON: ${OUT_JSON}"
  echo "  MD:   ${OUT_MD}"
  exit 0
fi

# Host-side helper for Termux lane: NEVER silently executes in adb_shell!
cat <<EOF
[termux_app] Host-side mode: adb_shell (UID 2000) and termux_app (Zygote app seccomp)
lanes are strictly separate. Copy the arm64 binary into Termux app-private storage
and execute inside the Termux app shell:

  # Inside Termux (Zygote app seccomp lane):
  ./fsbench --synthetic --experts ${EXPERTS} --expert-kib ${EXPERT_KIB} --top-k ${TOP_K} \\
    --slots ${SLOTS} --io-threads ${IO_THREADS} --io-op ${IO_OP} \\
    --lane termux_app --storage-class app_private --cache-state ${CACHE_STATE} \\
    --duration-sec ${DURATION_SEC} ${EXTRA_FLAGS[*]:-} \\
    --out-json "\$PREFIX/tmp/fsbench_termux_${STAMP}.json" \\
    --out-md "\$PREFIX/tmp/fsbench_termux_${STAMP}.md"
EOF

if [[ "$FOREGROUND_SWITCHES" -gt 0 ]]; then
  echo ""
  echo "[termux_app] Performing ${FOREGROUND_SWITCHES} scripted foreground app switches via ADB"
  echo "  DISCLAIMER: Scripted foreground app switches in Termux are observational only;"
  echo "  termux_not_embedding_apk_proof=true and controlled_restart_not_lmkd=true."
  echo "  No kill immunity is claimed."
  for ((i = 1; i <= FOREGROUND_SWITCHES; ++i)); do
    echo "  Switch ${i}/${FOREGROUND_SWITCHES}: Settings -> Home -> Termux"
    "${ADB[@]}" shell am start -a android.settings.SETTINGS >/dev/null 2>&1 || true
    sleep 2
    "${ADB[@]}" shell input keyevent KEYCODE_HOME >/dev/null 2>&1 || true
    sleep 2
    "${ADB[@]}" shell am start -n com.termux/.app.TermuxActivity >/dev/null 2>&1 || true
    sleep 2
  done
fi
