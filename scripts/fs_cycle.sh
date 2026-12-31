#!/usr/bin/env bash
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Fail-closed verification & autoresearch cycle runner for freesilicon/freesched.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="screening"
OUT_DIR="runs/fs-cycle"
SKIP_HOST_GATES=0
RUNNER_CMD=""
BASELINE_RECEIPT=""
NOISE_PCT="3.0"
MAX_BAT_C="35.0"
MIN_BAT_PCT="40"
MAX_BAT_PCT="80"
PAIRED_START_BAT_C=""
THERMAL_JSON=""
OUTER_CONFIRM=0
MODEL_PATH=""
TOKENIZER_PATH=""
DEVICE_DIR="${FREESCHED_DEVICE_DIR:-}"
NDK_ARG="${NDK:-${ANDROID_NDK_HOME:-}}"
BUILD_ANDROID_DIR="${BUILD_ANDROID_DIR:-build-android-aar}"

usage() {
  cat <<'EOF'
Usage: scripts/fs_cycle.sh [options]

Modes:
  --mode <host-only|self-test|screen|outer-confirm>  Cycle mode (default: screen)

Options:
  --out-dir <dir>              Output directory for receipt.json (default: runs/fs-cycle)
  --skip-host-gates            Skip host verification gates (marks host_gates_skipped: true)
  --runner <cmd>               Device runner command printing JSON result to stdout
  --baseline-receipt <path>    Baseline freesched.cycle-receipt.v1 JSON for oracle gating
  --noise-pct <float>          Measurement noise percent for keep threshold (default: 3.0)
  --max-bat-c <float>          Max pre-run battery temperature C (default: 35.0)
  --min-bat-pct <int>          Min battery percentage (default: 40)
  --max-bat-pct <int>          Max battery percentage (default: 80)
  --paired-start-bat-c <float> Optional paired baseline start battery C (+/- 1.0 C gate)
  --thermal-json <path>        Optional pre/post thermal telemetry JSON file
  --outer-confirm              Allow MAX_CYCLE_SECONDS up to 1800 (default cap: 300)
  --model-path <path>          Optional model path (for SHA-256 artifact tracking)
  --tokenizer-path <path>      Optional tokenizer path (for SHA-256 artifact tracking)
  --device-dir <path>          Device working directory (or FREESCHED_DEVICE_DIR env)
  --ndk <path>                 Android NDK root (or NDK / ANDROID_NDK_HOME env)
  -h, --help                   Show this help message

Environment:
  MAX_CYCLE_SECONDS            Strict base-10 wall-clock cap (1..300, or 1..1800 with --outer-confirm)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { echo "ERROR: --mode requires a value" >&2; exit 2; }
      case "$2" in
        host-only|host_only) MODE="host_only" ;;
        self-test|self_test) MODE="self_test" ;;
        screen|screening) MODE="screening" ;;
        outer-confirm|outer_confirm) MODE="outer_confirm"; OUTER_CONFIRM=1 ;;
        *) echo "ERROR: invalid --mode '$2'" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --out-dir requires a value" >&2; exit 2; }
      OUT_DIR="$2"; shift 2 ;;
    --skip-host-gates)
      SKIP_HOST_GATES=1; shift ;;
    --runner)
      [[ $# -ge 2 ]] || { echo "ERROR: --runner requires a value" >&2; exit 2; }
      RUNNER_CMD="$2"; shift 2 ;;
    --baseline-receipt)
      [[ $# -ge 2 ]] || { echo "ERROR: --baseline-receipt requires a value" >&2; exit 2; }
      BASELINE_RECEIPT="$2"; shift 2 ;;
    --noise-pct)
      [[ $# -ge 2 ]] || { echo "ERROR: --noise-pct requires a value" >&2; exit 2; }
      NOISE_PCT="$2"; shift 2 ;;
    --max-bat-c)
      [[ $# -ge 2 ]] || { echo "ERROR: --max-bat-c requires a value" >&2; exit 2; }
      MAX_BAT_C="$2"; shift 2 ;;
    --min-bat-pct)
      [[ $# -ge 2 ]] || { echo "ERROR: --min-bat-pct requires a value" >&2; exit 2; }
      MIN_BAT_PCT="$2"; shift 2 ;;
    --max-bat-pct)
      [[ $# -ge 2 ]] || { echo "ERROR: --max-bat-pct requires a value" >&2; exit 2; }
      MAX_BAT_PCT="$2"; shift 2 ;;
    --paired-start-bat-c)
      [[ $# -ge 2 ]] || { echo "ERROR: --paired-start-bat-c requires a value" >&2; exit 2; }
      PAIRED_START_BAT_C="$2"; shift 2 ;;
    --thermal-json)
      [[ $# -ge 2 ]] || { echo "ERROR: --thermal-json requires a value" >&2; exit 2; }
      THERMAL_JSON="$2"; shift 2 ;;
    --outer-confirm)
      OUTER_CONFIRM=1; shift ;;
    --model-path)
      [[ $# -ge 2 ]] || { echo "ERROR: --model-path requires a value" >&2; exit 2; }
      MODEL_PATH="$2"; shift 2 ;;
    --tokenizer-path)
      [[ $# -ge 2 ]] || { echo "ERROR: --tokenizer-path requires a value" >&2; exit 2; }
      TOKENIZER_PATH="$2"; shift 2 ;;
    --device-dir)
      [[ $# -ge 2 ]] || { echo "ERROR: --device-dir requires a value" >&2; exit 2; }
      DEVICE_DIR="$2"; shift 2 ;;
    --ndk)
      [[ $# -ge 2 ]] || { echo "ERROR: --ndk requires a value" >&2; exit 2; }
      NDK_ARG="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Strict base-10 wall-clock cap validation (no leading zeros, no overflow, fail-closed).
RAW_CAP="${MAX_CYCLE_SECONDS:-300}"
if [[ "$OUTER_CONFIRM" -eq 1 ]]; then
  if [[ ! "$RAW_CAP" =~ ^[1-9][0-9]{0,3}$ ]] || (( 10#$RAW_CAP > 1800 )); then
    echo "ERROR: MAX_CYCLE_SECONDS='${RAW_CAP}' must be decimal 1..1800 (no leading zeros)" >&2
    exit 2
  fi
else
  if [[ ! "$RAW_CAP" =~ ^[1-9][0-9]{0,2}$ ]] || (( 10#$RAW_CAP > 300 )); then
    echo "ERROR: MAX_CYCLE_SECONDS='${RAW_CAP}' must be decimal 1..300 (no leading zeros; use --outer-confirm for <= 1800)" >&2
    exit 2
  fi
fi
DEADLINE_SECONDS=$((10#$RAW_CAP))

if (( DEADLINE_SECONDS > 20 )); then
  INNER_CAP=$((DEADLINE_SECONDS - 15))
  KILL_AFTER=5
elif (( DEADLINE_SECONDS == 20 )); then
  INNER_CAP=5
  KILL_AFTER=5
elif (( DEADLINE_SECONDS >= 2 )); then
  INNER_CAP=$((DEADLINE_SECONDS - 1))
  KILL_AFTER=1
else
  INNER_CAP=1
  KILL_AFTER=1
fi

mkdir -p "$OUT_DIR"
OUT_DIR_ABS="$(cd "$OUT_DIR" && pwd)"
RECEIPT_PATH="${OUT_DIR_ABS}/receipt.json"
RUNNER_OUT_JSON="${OUT_DIR_ABS}/runner_result.json"
RUNNER_STDOUT_FILE="${OUT_DIR_ABS}/.runner_stdout.$$"
AUDIT_OUT_JSON="${OUT_DIR_ABS}/arm64_sme2_audit.json"

START_MONOTONIC="$(python3 -c 'import time; print(f"{time.monotonic():.6f}")')"
GIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY="false"
if [[ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)" ]]; then
  GIT_DIRTY="true"
fi

GATE_MAKE_VERIFY="not_run"
GATE_CTEST_RELEASE="not_run"
GATE_TLA_CONFORM="not_run"
GATE_ANDROID_16K="not_run"
GATE_ARM64_SME2_AUDIT="not_run"
if [[ "$SKIP_HOST_GATES" -eq 1 ]]; then
  GATE_MAKE_VERIFY="skipped"
  GATE_CTEST_RELEASE="skipped"
  GATE_TLA_CONFORM="skipped"
  GATE_ANDROID_16K="skipped"
  GATE_ARM64_SME2_AUDIT="skipped"
fi

TIMED_OUT="false"
DISPOSITION="aborted"
FAILURE_REASON=""
LIBFREESCHED_SO_PATH=""
RECEIPT_WRITTEN=0
SELF_TEST_CASES_JSON="null"

write_receipt_python() {
  local runner_payload_file="$1"
  python3 - "$RECEIPT_PATH" "$START_MONOTONIC" "$GIT_SHA" "$GIT_DIRTY" "$MODE" \
    "$DEADLINE_SECONDS" "$TIMED_OUT" "$SKIP_HOST_GATES" \
    "$GATE_MAKE_VERIFY" "$GATE_CTEST_RELEASE" "$GATE_TLA_CONFORM" \
    "$GATE_ANDROID_16K" "$GATE_ARM64_SME2_AUDIT" \
    "$DISPOSITION" "$FAILURE_REASON" \
    "$LIBFREESCHED_SO_PATH" "$MODEL_PATH" "$TOKENIZER_PATH" \
    "$THERMAL_JSON" "$BASELINE_RECEIPT" "$NOISE_PCT" \
    "$MAX_BAT_C" "$MIN_BAT_PCT" "$MAX_BAT_PCT" "$PAIRED_START_BAT_C" \
    "$runner_payload_file" "$SELF_TEST_CASES_JSON" <<'PY'
import datetime
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

(
    receipt_path_s,
    start_mono_s,
    git_sha,
    git_dirty_s,
    mode,
    deadline_s,
    timed_out_s,
    host_skipped_s,
    g_make,
    g_ctest,
    g_tla,
    g_16k,
    g_audit,
    disposition,
    failure_reason,
    so_path_s,
    model_path_s,
    tok_path_s,
    thermal_json_s,
    baseline_path_s,
    noise_pct_s,
    max_bat_c_s,
    min_bat_pct_s,
    max_bat_pct_s,
    paired_bat_c_s,
    runner_payload_s,
    self_test_cases_s,
) = sys.argv[1:28]


def sha256_or_none(path_str):
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_json_file(path_str):
    if not path_str or not Path(path_str).is_file():
        return None
    raw = Path(path_str).read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Support runners that emit logs before a final JSON line.
        for line in reversed(raw.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    pass
        return None


def parse_finite_float(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def norm_thermal_sample(raw):
    if not isinstance(raw, dict):
        return None
    bat_pct = parse_finite_float(raw.get("battery_pct"))
    if bat_pct is not None and not (0.0 <= bat_pct <= 100.0):
        bat_pct = None
    age_s = parse_finite_float(raw.get("age_seconds"))
    if age_s is not None and age_s < 0.0:
        age_s = None
    t_stat = raw.get("thermal_status")
    allowed_tstat = {"NONE", "LIGHT", "MODERATE", "SEVERE", "CRITICAL", "EMERGENCY", "SHUTDOWN", "UNKNOWN"}
    if not isinstance(t_stat, str) or t_stat not in allowed_tstat:
        t_stat = None
    out = {
        "battery_c": parse_finite_float(raw.get("battery_c")),
        "skin_c": parse_finite_float(raw.get("skin_c")),
        "battery_pct": bat_pct,
        "thermal_status": t_stat,
        "governor": raw.get("governor") if isinstance(raw.get("governor"), str) else None,
    }
    if "timestamp_utc" in raw:
        ts = raw.get("timestamp_utc")
        out["timestamp_utc"] = ts if isinstance(ts, str) else None
    if "age_seconds" in raw:
        out["age_seconds"] = age_s
    return out


elapsed = max(0.0, round(time.monotonic() - float(start_mono_s), 6))
runner_data = parse_json_file(runner_payload_s) or {}
thermal_file_data = parse_json_file(thermal_json_s) or {}
baseline_data = parse_json_file(baseline_path_s) or {}

artifact_hashes = {
    "libfreesched_so": sha256_or_none(so_path_s),
    "runner": None,
    "oracle": None,
    "model": sha256_or_none(model_path_s),
    "tokenizer": sha256_or_none(tok_path_s),
}
if isinstance(runner_data.get("artifact_hashes"), dict):
    for k in artifact_hashes:
        if artifact_hashes[k] is None and runner_data["artifact_hashes"].get(k) is not None:
            artifact_hashes[k] = runner_data["artifact_hashes"][k]

raw_dc = runner_data.get("device_context") if isinstance(runner_data.get("device_context"), dict) else {}
uid_ctx = str(raw_dc.get("uid_context") or ("host" if mode in ("host_only", "self_test") else "unknown"))
uid_lower = uid_ctx.lower()
is_unprivileged_shell = any(tok in uid_lower for tok in ("shell", "2000", "termux", "unprivileged", "host"))
energy_verified = bool(
    raw_dc.get("energy_verified") is True
    and raw_dc.get("energy_measurement_source") == "validated_power_rail"
)
retail_claim = False if is_unprivileged_shell else bool(raw_dc.get("retail_bootloader_claim", False))

device_context = {
    "fingerprint": raw_dc.get("fingerprint"),
    "uid_context": uid_ctx,
    "usb_tethered": raw_dc.get("usb_tethered"),
    "energy_verified": energy_verified,
    "retail_bootloader_claim": retail_claim,
}

raw_therm = runner_data.get("thermal_samples")
if not isinstance(raw_therm, dict) and isinstance(thermal_file_data, dict):
    raw_therm = thermal_file_data.get("thermal_samples", thermal_file_data)
if not isinstance(raw_therm, dict):
    raw_therm = {}
pre_sample = norm_thermal_sample(raw_therm.get("pre"))
post_sample = norm_thermal_sample(raw_therm.get("post"))

raw_metrics = runner_data.get("metrics") if isinstance(runner_data.get("metrics"), dict) else {}
metrics = {}
for k in (
    "pp256",
    "pp512",
    "tg64",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "peak_ram_mib",
    "wall_ms",
):
    mv = parse_finite_float(raw_metrics.get(k))
    metrics[k] = mv if (mv is not None and mv >= 0.0) else None

raw_parity = runner_data.get("parity") if isinstance(runner_data.get("parity"), dict) else {}
b_par = baseline_data.get("parity") if isinstance(baseline_data.get("parity"), dict) else {}
auth_base_digest = b_par.get("token_digest_sha256")
baseline_digest = auth_base_digest if auth_base_digest is not None else raw_parity.get("baseline_digest_sha256")
parity = {
    "exact_match": raw_parity.get("exact_match") if isinstance(raw_parity.get("exact_match"), bool) else None,
    "token_digest_sha256": raw_parity.get("token_digest_sha256"),
    "baseline_digest_sha256": baseline_digest,
    "divergence_offset": raw_parity.get("divergence_offset"),
}

raw_faults = runner_data.get("faults") if isinstance(runner_data.get("faults"), dict) else {}
try:
    nf_val = int(raw_faults.get("new_faults") or 0)
except (TypeError, ValueError):
    nf_val = 0
faults = {
    "status": str(raw_faults.get("status") or ("NOT_RUN" if mode in ("host_only", "self_test") else "UNAVAILABLE")),
    "new_faults": max(0, nf_val),
}

build_flags = runner_data.get("build_flags")
if not isinstance(build_flags, list):
    build_flags = ["-DCMAKE_BUILD_TYPE=Release", "-DANDROID_ABI=arm64-v8a"]

receipt = {
    "schema": "freesched.cycle-receipt.v1",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "git_sha": git_sha,
    "git_dirty": git_dirty_s == "true",
    "mode": mode,
    "deadline_seconds": int(deadline_s),
    "elapsed_seconds": elapsed,
    "timed_out": timed_out_s == "true",
    "host_gates_skipped": host_skipped_s == "1",
    "host_gates": {
        "make_verify": g_make,
        "ctest_release": g_ctest,
        "tla_conform": g_tla,
        "android_16k": g_16k,
        "arm64_sme2_audit": g_audit,
    },
    "artifact_hashes": artifact_hashes,
    "build_flags": [str(x) for x in build_flags],
    "device_context": device_context,
    "arm_order": runner_data.get("arm_order"),
    "thermal_samples": {
        "pre": pre_sample,
        "post": post_sample,
    },
    "metrics": metrics,
    "parity": parity,
    "faults": faults,
    "disposition": disposition,
    "failure_reason": failure_reason or None,
}
if isinstance(runner_data.get("freesched_stats"), dict):
    receipt["freesched_stats"] = runner_data["freesched_stats"]
st_cases = json.loads(self_test_cases_s)
if isinstance(st_cases, dict):
    receipt["self_test_cases"] = st_cases

out_p = Path(receipt_path_s)
out_p.parent.mkdir(parents=True, exist_ok=True)
tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}")
tmp_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
os.replace(tmp_p, out_p)
PY
  RECEIPT_WRITTEN=1
}

emit_fallback_receipt() {
  local rc=$?
  if [[ "$RECEIPT_WRITTEN" -eq 1 ]]; then
    rm -f "$RUNNER_STDOUT_FILE"
    return
  fi
  if [[ -z "$FAILURE_REASON" ]]; then
    FAILURE_REASON="unexpected termination (exit_code=${rc})"
  fi
  if [[ "$rc" -eq 124 ]]; then
    TIMED_OUT="true"
    DISPOSITION="aborted"
  fi
  local payload=""
  if [[ -s "$RUNNER_OUT_JSON" ]]; then
    payload="$RUNNER_OUT_JSON"
  elif [[ -s "$RUNNER_STDOUT_FILE" ]]; then
    payload="$RUNNER_STDOUT_FILE"
  fi
  write_receipt_python "$payload" || true
  rm -f "$RUNNER_STDOUT_FILE"
}
trap emit_fallback_receipt EXIT INT TERM

remaining_inner_seconds() {
  python3 - "$START_MONOTONIC" "$INNER_CAP" <<'PY'
import sys, time
start = float(sys.argv[1])
cap = int(sys.argv[2])
rem = cap - (time.monotonic() - start)
print(0 if rem <= 0 else max(1, int(rem)))
PY
}

run_with_deadline() {
  local stdout_target="$1"
  shift
  local rem
  rem="$(remaining_inner_seconds)"
  if [[ "$rem" -le 0 ]]; then
    return 124
  fi
  python3 - "$rem" "$KILL_AFTER" "$stdout_target" "$@" <<'PY'
import os, signal, subprocess, sys

timeout_s = float(sys.argv[1])
kill_after_s = float(sys.argv[2])
stdout_path = sys.argv[3]
cmd = sys.argv[4:]

out_f = open(stdout_path, "wb") if stdout_path else None
try:
    proc = subprocess.Popen(
        cmd,
        stdout=out_f if out_f else None,
        start_new_session=True,
    )
    try:
        rc = proc.wait(timeout=timeout_s)
        sys.exit(rc)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=kill_after_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        sys.exit(124)
finally:
    if out_f:
        out_f.close()
PY
}

resolve_ndk() {
  if [[ -n "$NDK_ARG" && -d "$NDK_ARG" ]]; then
    echo "$NDK_ARG"
    return 0
  fi
  local ah="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
  if [[ -n "$ah" ]]; then
    local found
    found="$(ls -1d "$ah"/ndk/* 2>/dev/null | sort | tail -n 1 || true)"
    if [[ -n "$found" && -d "$found" ]]; then
      echo "$found"
      return 0
    fi
  fi
  return 1
}

abort_gate() {
  local reason="$1"
  local code="${2:-1}"
  DISPOSITION="fail"
  FAILURE_REASON="$reason"
  if [[ "$code" -eq 124 ]]; then
    TIMED_OUT="true"
    DISPOSITION="aborted"
  fi
  write_receipt_python ""
  echo "ERROR: $reason" >&2
  exit "$code"
}

if [[ "$SKIP_HOST_GATES" -eq 0 ]]; then
  echo "=== [1/5] Host Gate: make verify ==="
  rc=0
  run_with_deadline "" make verify || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    GATE_MAKE_VERIFY="fail"
    abort_gate "host gate make verify failed (rc=${rc})" "$rc"
  fi
  GATE_MAKE_VERIFY="pass"

  echo "=== [2/5] Host Gate: CMake Release + FREESCHED_MOCK=1 ctest ==="
  rc=0
  run_with_deadline "" bash -c '
    set -euo pipefail
    cmake -S . -B build-cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build-cmake -j
    FREESCHED_MOCK=1 ctest --test-dir build-cmake --output-on-failure
  ' || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    GATE_CTEST_RELEASE="fail"
    abort_gate "host gate ctest_release failed (rc=${rc})" "$rc"
  fi
  GATE_CTEST_RELEASE="pass"

  echo "=== [3/5] Host Gate: ./scripts/verify-tla.sh --conform ==="
  rc=0
  run_with_deadline "" ./scripts/verify-tla.sh --conform || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    GATE_TLA_CONFORM="fail"
    abort_gate "host gate tla_conform failed (rc=${rc})" "$rc"
  fi
  GATE_TLA_CONFORM="pass"

  echo "=== [4/5] Host Gate: Android arm64-v8a Release + 16 KiB check ==="
  NDK_ROOT="$(resolve_ndk || true)"
  if [[ -z "$NDK_ROOT" ]]; then
    GATE_ANDROID_16K="fail"
    abort_gate "Android NDK not found (set --ndk, NDK, or ANDROID_NDK_HOME)" 1
  fi
  rc=0
  run_with_deadline "" env ANDROID_NDK_HOME="$NDK_ROOT" BUILD_ANDROID_DIR="$BUILD_ANDROID_DIR" bash -c '
    set -euo pipefail
    cmake -S android/freesched-sdk/src/main/cpp -B "$BUILD_ANDROID_DIR" -G Ninja \
      -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
      -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DCMAKE_BUILD_TYPE=Release
    cmake --build "$BUILD_ANDROID_DIR" -j
    ./scripts/verify-android-16k-aar.sh "$BUILD_ANDROID_DIR/libfreesched.so"
  ' || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    GATE_ANDROID_16K="fail"
    abort_gate "host gate android_16k failed (rc=${rc})" "$rc"
  fi
  GATE_ANDROID_16K="pass"
  LIBFREESCHED_SO_PATH="${REPO_ROOT}/${BUILD_ANDROID_DIR}/libfreesched.so"

  echo "=== [5/5] Host Gate: ARM64/SME2 disassembly audit ==="
  rc=0
  run_with_deadline "" env NDK="$NDK_ROOT" ANDROID_NDK_HOME="$NDK_ROOT" \
    python3 scripts/audit_arm64_sme2.py --target "$LIBFREESCHED_SO_PATH" --strict --out-json "$AUDIT_OUT_JSON" || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    GATE_ARM64_SME2_AUDIT="fail"
    abort_gate "host gate arm64_sme2_audit failed (rc=${rc})" "$rc"
  fi
  GATE_ARM64_SME2_AUDIT="pass"
fi

if [[ "$MODE" == "host_only" ]]; then
  DISPOSITION="pass"
  FAILURE_REASON=""
  write_receipt_python ""
  echo "host_only: PASS receipt=${RECEIPT_PATH}"
  exit 0
fi

if [[ "$MODE" == "self_test" ]]; then
  echo "=== Running fs_cycle.sh fail-closed self-test ==="
  SELF_SCRIPT="${BASH_SOURCE[0]}"
  ST_SUMMARY_JSON="$(python3 - "$SELF_SCRIPT" "$OUT_DIR_ABS" <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

fs_cycle_sh = sys.argv[1]
out_root = Path(sys.argv[2])
st_dir = out_root / "selftest"
st_dir.mkdir(parents=True, exist_ok=True)

base_digest = "a" * 64
bad_digest = "b" * 64

baseline_receipt = {
    "schema": "freesched.cycle-receipt.v1",
    "timestamp_utc": "2026-12-30T00:00:00Z",
    "git_sha": "0000000",
    "git_dirty": False,
    "mode": "screening",
    "deadline_seconds": 60,
    "elapsed_seconds": 1.0,
    "timed_out": False,
    "host_gates_skipped": True,
    "host_gates": {k: "skipped" for k in ("make_verify", "ctest_release", "tla_conform", "android_16k", "arm64_sme2_audit")},
    "artifact_hashes": {k: None for k in ("libfreesched_so", "runner", "oracle", "model", "tokenizer")},
    "build_flags": [],
    "device_context": {"fingerprint": "selftest", "uid_context": "host", "usb_tethered": True, "energy_verified": False, "retail_bootloader_claim": False},
    "arm_order": "A",
    "thermal_samples": {
        "pre": {"battery_c": 30.0, "skin_c": 30.0, "battery_pct": 60, "thermal_status": "NONE", "governor": "schedutil"},
        "post": {"battery_c": 31.0, "skin_c": 31.0, "battery_pct": 60, "thermal_status": "NONE", "governor": "schedutil"},
    },
    "metrics": {"pp256": 100.0, "pp512": 95.0, "tg64": 20.0, "ttft_p50_ms": 100.0, "ttft_p95_ms": 110.0, "itl_p50_ms": 50.0, "itl_p95_ms": 55.0, "peak_ram_mib": 1000.0, "wall_ms": 5000.0},
    "parity": {"exact_match": True, "token_digest_sha256": base_digest, "baseline_digest_sha256": base_digest, "divergence_offset": None},
    "faults": {"status": "CLEAN", "new_faults": 0},
    "disposition": "pass",
    "failure_reason": None,
}
base_path = st_dir / "baseline_receipt.json"
base_path.write_text(json.dumps(baseline_receipt, indent=2), encoding="utf-8")


def write_runner(name, payload):
    p = st_dir / f"{name}_runner.py"
    p.write_text(
        "import json\nprint(json.dumps(" + repr(payload) + "))\n",
        encoding="utf-8",
    )
    return p


base_payload = {
    "device_context": {"fingerprint": "selftest", "uid_context": "host", "usb_tethered": True, "energy_verified": False, "retail_bootloader_claim": False},
    "arm_order": "B",
    "thermal_samples": baseline_receipt["thermal_samples"],
    "metrics": dict(baseline_receipt["metrics"]),
    "parity": {"exact_match": True, "token_digest_sha256": base_digest, "baseline_digest_sha256": base_digest, "divergence_offset": None},
    "faults": {"status": "CLEAN", "new_faults": 0},
}

parity_payload = json.loads(json.dumps(base_payload))
parity_payload["parity"] = {"exact_match": False, "token_digest_sha256": bad_digest, "baseline_digest_sha256": base_digest, "divergence_offset": 17}
parity_runner = write_runner("parity", parity_payload)

slow_payload = json.loads(json.dumps(base_payload))
slow_payload["metrics"]["tg64"] = 18.0  # 10% slowdown vs 20.0 baseline
slow_runner = write_runner("slowdown", slow_payload)

therm_payload = json.loads(json.dumps(base_payload))
therm_payload["thermal_samples"]["pre"]["thermal_status"] = "MODERATE"
therm_runner = write_runner("thermal", therm_payload)

cases = [
    ("injected_parity_error", parity_runner, "rejected_parity", st_dir / "parity_case"),
    ("injected_10pct_slowdown", slow_runner, "rejected_slowdown", st_dir / "slowdown_case"),
    ("injected_thermal_moderate", therm_runner, "aborted", st_dir / "thermal_case"),
]

results = {}
all_ok = True
for cname, runner_p, expected_disp, case_out in cases:
    proc = subprocess.run(
        [
            "bash",
            fs_cycle_sh,
            "--mode", "screen",
            "--skip-host-gates",
            "--out-dir", str(case_out),
            "--baseline-receipt", str(base_path),
            "--runner", f"python3 {runner_p}",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "MAX_CYCLE_SECONDS": "60"},
    )
    rpath = case_out / "receipt.json"
    disp = None
    if rpath.is_file():
        disp = json.loads(rpath.read_text(encoding="utf-8")).get("disposition")
    ok = (proc.returncode != 0) and (disp == expected_disp)
    if not ok:
        all_ok = False
    results[cname] = {
        "passed": ok,
        "expected_disposition": expected_disp,
        "actual_disposition": disp,
        "returncode": proc.returncode,
        "receipt_path": str(rpath),
    }

print(json.dumps({"all_ok": all_ok, "cases": results}))
sys.exit(0 if all_ok else 1)
PY
)" || {
    DISPOSITION="fail"
    FAILURE_REASON="self-test failed"
    write_receipt_python ""
    echo "self_test: FAIL" >&2
    exit 1
  }
  SELF_TEST_CASES_JSON="$ST_SUMMARY_JSON"
  DISPOSITION="pass"
  FAILURE_REASON=""
  write_receipt_python ""
  echo "self_test: PASS receipt=${RECEIPT_PATH}"
  python3 - "$ST_SUMMARY_JSON" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
for name, info in data["cases"].items():
    print(f"  {name}: disposition={info['actual_disposition']} rc={info['returncode']} receipt={info['receipt_path']}")
PY
  exit 0
fi

# Screening / outer_confirm mode requires --runner.
if [[ -z "$RUNNER_CMD" ]]; then
  DISPOSITION="aborted"
  FAILURE_REASON="no --runner command provided for mode=${MODE}"
  write_receipt_python ""
  echo "ERROR: ${FAILURE_REASON}" >&2
  exit 1
fi

# Pre-validate --baseline-receipt if provided.
if [[ -n "$BASELINE_RECEIPT" ]]; then
  BASE_PRE_ERR=""
  base_pre_rc=0
  BASE_PRE_ERR="$(python3 - "$BASELINE_RECEIPT" <<'PY' 2>&1
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    print(f"missing --baseline-receipt: {p}")
    sys.exit(1)
try:
    data = json.loads(p.read_text(encoding="utf-8"))
except Exception as e:
    print(f"invalid --baseline-receipt JSON: {e}")
    sys.exit(1)
if not isinstance(data, dict):
    print("invalid --baseline-receipt: root must be JSON object")
    sys.exit(1)
PY
)" || base_pre_rc=$?
  if [[ "$base_pre_rc" -ne 0 ]] || [[ -n "$BASE_PRE_ERR" ]]; then
    DISPOSITION="aborted"
    FAILURE_REASON="${BASE_PRE_ERR:-invalid --baseline-receipt (rc=${base_pre_rc})}"
    write_receipt_python ""
    echo "ABORT: $FAILURE_REASON" >&2
    exit 1
  fi
fi

# Pre-run thermal gate if --thermal-json was provided ahead of runner launch.
if [[ -n "$THERMAL_JSON" ]]; then
  PRE_CHECK_ERR=""
  pre_rc=0
  PRE_CHECK_ERR="$(python3 - "$THERMAL_JSON" "$MAX_BAT_C" "$MIN_BAT_PCT" "$MAX_BAT_PCT" "$PAIRED_START_BAT_C" <<'PY' 2>&1
import json, math, sys
from pathlib import Path


def parse_finite_float(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


p = Path(sys.argv[1])
max_bat_c = float(sys.argv[2])
min_bat_pct = int(sys.argv[3])
max_bat_pct = int(sys.argv[4])
paired = float(sys.argv[5]) if sys.argv[5] else None

if not p.is_file():
    print(f"missing thermal telemetry file: {p}")
    sys.exit(1)
try:
    data = json.loads(p.read_text(encoding="utf-8"))
except Exception as e:
    print(f"invalid thermal JSON: {e}")
    sys.exit(1)

if not isinstance(data, dict):
    print("invalid thermal JSON: root must be JSON object")
    sys.exit(1)

if "thermal_samples" in data:
    ts = data.get("thermal_samples")
    if not isinstance(ts, dict):
        print("invalid thermal_samples in thermal JSON")
        sys.exit(1)
    pre = ts.get("pre")
elif "pre" in data:
    pre = data.get("pre")
else:
    pre = data

if not isinstance(pre, dict):
    print("missing pre thermal sample")
    sys.exit(1)

bat_c = parse_finite_float(pre.get("battery_c"))
bat_pct = parse_finite_float(pre.get("battery_pct"))
t_stat = pre.get("thermal_status")
raw_age = pre.get("age_seconds")
age_s = parse_finite_float(raw_age) if raw_age is not None else None
raw_skin = pre.get("skin_c")
skin_c = parse_finite_float(raw_skin) if raw_skin is not None else None

if bat_c is None or bat_pct is None or not isinstance(t_stat, str) or not t_stat.strip():
    print("missing or invalid required pre thermal telemetry fields (battery_c/battery_pct/thermal_status)")
    sys.exit(1)
if raw_skin is not None and skin_c is None:
    print("non-finite pre skin_c telemetry")
    sys.exit(1)
if raw_age is not None and (age_s is None or age_s > 30.0 or age_s < 0.0):
    print(f"invalid or stale pre thermal telemetry (age_seconds={raw_age})")
    sys.exit(1)
if t_stat.upper() != "NONE":
    print(f"thermal admission abort: pre thermal_status={t_stat} != NONE")
    sys.exit(1)
if bat_c >= 40.0 or bat_c > max_bat_c:
    print(f"thermal admission abort: pre battery_c={bat_c} exceeds limit ({max_bat_c}/40.0)")
    sys.exit(1)
if bat_pct < min_bat_pct or bat_pct > max_bat_pct:
    print(f"power admission abort: pre battery_pct={bat_pct} outside [{min_bat_pct}, {max_bat_pct}]")
    sys.exit(1)
if paired is not None and abs(bat_c - paired) > 1.0:
    print(f"paired thermal drift abort: |{bat_c} - {paired}| > 1.0 C")
    sys.exit(1)
PY
)" || pre_rc=$?
  if [[ "$pre_rc" -ne 0 ]] || [[ -n "$PRE_CHECK_ERR" ]]; then
    DISPOSITION="aborted"
    FAILURE_REASON="${PRE_CHECK_ERR:-thermal pre-check failed (rc=${pre_rc})}"
    write_receipt_python ""
    echo "ABORT: $FAILURE_REASON" >&2
    exit 1
  fi
fi

export FS_CYCLE_MODE="$MODE"
export FS_CYCLE_OUT_DIR="$OUT_DIR_ABS"
export FS_CYCLE_DEVICE_DIR="$DEVICE_DIR"
export FS_CYCLE_MODEL_PATH="$MODEL_PATH"
export FS_CYCLE_TOKENIZER_PATH="$TOKENIZER_PATH"
export FS_CYCLE_LIBFREESCHED_SO="$LIBFREESCHED_SO_PATH"
export FS_CYCLE_BASELINE_RECEIPT="$BASELINE_RECEIPT"
export FS_CYCLE_DEADLINE_SECONDS="$DEADLINE_SECONDS"
export FS_CYCLE_INNER_CAP_SECONDS="$INNER_CAP"
export FS_CYCLE_RUNNER_OUT_JSON="$RUNNER_OUT_JSON"

rm -f "$RUNNER_OUT_JSON" "$RUNNER_STDOUT_FILE"
rc=0
run_with_deadline "$RUNNER_STDOUT_FILE" bash -c "$RUNNER_CMD" || rc=$?
if [[ "$rc" -eq 124 ]]; then
  TIMED_OUT="true"
  DISPOSITION="aborted"
  FAILURE_REASON="runner exceeded wall-clock deadline (${DEADLINE_SECONDS}s)"
  PAYLOAD=""
  [[ -s "$RUNNER_OUT_JSON" ]] && PAYLOAD="$RUNNER_OUT_JSON"
  [[ -z "$PAYLOAD" && -s "$RUNNER_STDOUT_FILE" ]] && PAYLOAD="$RUNNER_STDOUT_FILE"
  write_receipt_python "$PAYLOAD"
  rm -f "$RUNNER_STDOUT_FILE"
  echo "ABORT: ${FAILURE_REASON}" >&2
  exit 124
fi

PAYLOAD=""
if [[ -s "$RUNNER_OUT_JSON" ]]; then
  PAYLOAD="$RUNNER_OUT_JSON"
elif [[ -s "$RUNNER_STDOUT_FILE" ]]; then
  PAYLOAD="$RUNNER_STDOUT_FILE"
fi

if [[ "$rc" -ne 0 && -z "$PAYLOAD" ]]; then
  DISPOSITION="aborted"
  FAILURE_REASON="runner failed (rc=${rc}) with empty output"
  write_receipt_python ""
  rm -f "$RUNNER_STDOUT_FILE"
  echo "ABORT: ${FAILURE_REASON}" >&2
  exit "$rc"
fi

EVAL_RESULT="$(python3 - "$PAYLOAD" "$THERMAL_JSON" "$BASELINE_RECEIPT" "$NOISE_PCT" \
  "$MAX_BAT_C" "$MIN_BAT_PCT" "$MAX_BAT_PCT" "$PAIRED_START_BAT_C" "$rc" <<'PY'
import json
import math
import sys
from pathlib import Path

(
    payload_s,
    thermal_json_s,
    baseline_s,
    noise_pct_s,
    max_bat_c_s,
    min_bat_pct_s,
    max_bat_pct_s,
    paired_bat_c_s,
    runner_rc_s,
) = sys.argv[1:10]

noise_pct = float(noise_pct_s)
max_bat_c = float(max_bat_c_s)
min_bat_pct = int(min_bat_pct_s)
max_bat_pct = int(max_bat_pct_s)
paired_bat_c = float(paired_bat_c_s) if paired_bat_c_s else None
runner_rc = int(runner_rc_s)


def parse_finite_float(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def load_json(path_s):
    if not path_s or not Path(path_s).is_file():
        return None
    raw = Path(path_s).read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        for line in reversed(raw.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    pass
        return None


def emit(disposition, reason, exit_code):
    print(json.dumps({"disposition": disposition, "reason": reason, "exit_code": exit_code}))
    sys.exit(0)


data = load_json(payload_s)
if not isinstance(data, dict):
    emit("aborted", f"runner output is missing or invalid JSON (rc={runner_rc})", 1)

if runner_rc != 0 and not data.get("parity") and not data.get("metrics"):
    emit("aborted", str(data.get("failure_reason") or f"runner exited with rc={runner_rc}"), runner_rc)

# 1. Thermal & power telemetry gate (fail-closed on pre and post).
therm = data.get("thermal_samples")
if not isinstance(therm, dict) and thermal_json_s:
    tfile = load_json(thermal_json_s)
    if isinstance(tfile, dict):
        therm = tfile.get("thermal_samples", tfile)
if not isinstance(therm, dict):
    emit("aborted", "missing thermal_samples telemetry", 1)

pre = therm.get("pre")
post = therm.get("post")
parsed_pre = {}
for label, samp in (("pre", pre), ("post", post)):
    if not isinstance(samp, dict):
        emit("aborted", f"missing {label} thermal telemetry", 1)
    bat_c = parse_finite_float(samp.get("battery_c"))
    bat_pct = parse_finite_float(samp.get("battery_pct"))
    t_stat = samp.get("thermal_status")
    raw_age = samp.get("age_seconds")
    age_s = parse_finite_float(raw_age) if raw_age is not None else None
    raw_skin = samp.get("skin_c")
    skin_c = parse_finite_float(raw_skin) if raw_skin is not None else None
    if bat_c is None or bat_pct is None or not isinstance(t_stat, str) or not t_stat.strip():
        emit("aborted", f"missing or invalid required {label} thermal telemetry fields", 1)
    if raw_skin is not None and skin_c is None:
        emit("aborted", f"non-finite {label} skin_c telemetry", 1)
    if raw_age is not None and (age_s is None or age_s > 30.0 or age_s < 0.0):
        emit("aborted", f"invalid or stale {label} thermal telemetry (age_seconds={raw_age})", 1)
    if t_stat.upper() != "NONE":
        emit("aborted", f"{label} thermal_status={t_stat} != NONE", 1)
    if bat_c >= 40.0:
        emit("aborted", f"{label} battery_c={bat_c} >= 40.0 C hard abort threshold", 1)
    if not (0.0 <= bat_pct <= 100.0):
        emit("aborted", f"{label} battery_pct={bat_pct} out of [0, 100]", 1)
    if label == "pre":
        parsed_pre = {"bat_c": bat_c, "bat_pct": bat_pct}

pre_bat_c = parsed_pre["bat_c"]
pre_bat_pct = parsed_pre["bat_pct"]
if pre_bat_c > max_bat_c:
    emit("aborted", f"pre battery_c={pre_bat_c} > max_bat_c={max_bat_c}", 1)
if pre_bat_pct < min_bat_pct or pre_bat_pct > max_bat_pct:
    emit("aborted", f"pre battery_pct={pre_bat_pct} outside [{min_bat_pct}, {max_bat_pct}]", 1)
if paired_bat_c is not None and abs(pre_bat_c - paired_bat_c) > 1.0:
    emit("aborted", f"paired start battery_c drift |{pre_bat_c} - {paired_bat_c}| > 1.0 C", 1)

# 2. Fault gate.
faults = data.get("faults") if isinstance(data.get("faults"), dict) else {}
f_status = str(faults.get("status") or "UNAVAILABLE").upper()
try:
    new_faults = int(faults.get("new_faults") or 0)
except (TypeError, ValueError):
    emit("aborted", "invalid faults.new_faults value", 1)
if f_status != "CLEAN" or new_faults > 0:
    emit("aborted", f"fault gate failed (status={f_status}, new_faults={new_faults})", 1)

# 3. Parity gate (baseline receipt digest is authoritative when provided).
parity = data.get("parity") if isinstance(data.get("parity"), dict) else {}
exact_match = parity.get("exact_match")
tok_digest = parity.get("token_digest_sha256")
runner_base_digest = parity.get("baseline_digest_sha256")

baseline_data = None
if baseline_s:
    baseline_data = load_json(baseline_s)
    if not isinstance(baseline_data, dict):
        emit("aborted", f"missing or invalid --baseline-receipt: {baseline_s}", 1)
    b_par = baseline_data.get("parity") if isinstance(baseline_data.get("parity"), dict) else {}
    auth_base_digest = b_par.get("token_digest_sha256")
    if not auth_base_digest:
        emit("aborted", "baseline receipt missing parity.token_digest_sha256", 1)
    if runner_base_digest is not None and runner_base_digest != auth_base_digest:
        emit("rejected_parity", "runner baseline_digest_sha256 != authoritative baseline digest", 1)
    base_digest = auth_base_digest
else:
    base_digest = runner_base_digest

if exact_match is False:
    emit("rejected_parity", f"parity exact_match=false (divergence_offset={parity.get('divergence_offset')})", 1)
if base_digest is not None and tok_digest != base_digest:
    emit("rejected_parity", "token_digest_sha256 != baseline_digest_sha256", 1)
if baseline_s and exact_match is not True:
    emit("rejected_parity", "missing parity exact_match=true against baseline", 1)

# 4. Enforce non-zero runner exit before any keep/pass/neutral-revert disposition.
if runner_rc != 0:
    emit("aborted", str(data.get("failure_reason") or f"runner exited with rc={runner_rc}"), runner_rc)

# 5. Oracle slowdown & guardrail comparison.
if baseline_data is None:
    emit("pass", "", 0)

cur_m = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
base_m = baseline_data.get("metrics") if isinstance(baseline_data.get("metrics"), dict) else {}

base_tg64 = parse_finite_float(base_m.get("tg64"))
cur_tg64 = parse_finite_float(cur_m.get("tg64"))
if base_tg64 is None or cur_tg64 is None or base_tg64 <= 0.0 or cur_tg64 < 0.0:
    emit("aborted", "missing or non-finite tg64 metric for baseline comparison", 1)

if cur_tg64 < base_tg64 * (1.0 - 0.03):
    pct = ((cur_tg64 - base_tg64) / base_tg64) * 100.0
    emit("rejected_slowdown", f"tg64 regression {pct:.2f}% ({cur_tg64:.3f} < {base_tg64 * 0.97:.3f})", 1)

regressions = []
for metric_name in ("pp256", "pp512"):
    raw_bv = base_m.get(metric_name)
    raw_cv = cur_m.get(metric_name)
    if raw_cv is not None and parse_finite_float(raw_cv) is None:
        emit("aborted", f"non-finite {metric_name} metric", 1)
    bv = parse_finite_float(raw_bv)
    cv = parse_finite_float(raw_cv)
    if bv is not None and cv is not None and bv > 0.0:
        if cv < bv * (1.0 - 0.03):
            regressions.append(f"{metric_name} regressed ({cv} < {bv * 0.97:.3f})")

raw_bram = base_m.get("peak_ram_mib")
raw_cram = cur_m.get("peak_ram_mib")
if raw_cram is not None and parse_finite_float(raw_cram) is None:
    emit("aborted", "non-finite peak_ram_mib metric", 1)
b_ram = parse_finite_float(raw_bram)
c_ram = parse_finite_float(raw_cram)
if b_ram is not None and c_ram is not None and b_ram > 0.0:
    if c_ram > b_ram * 1.03:
        regressions.append(f"peak_ram_mib regressed ({c_ram} > {b_ram * 1.03:.3f})")

if regressions:
    emit("revert", "guardrail regression: " + "; ".join(regressions), 1)

keep_margin = max(0.03, 2.0 * noise_pct / 100.0)
if cur_tg64 > base_tg64 * (1.0 + keep_margin):
    emit("keep", "", 0)
emit("revert", f"tg64 {cur_tg64:.3f} did not exceed keep threshold {base_tg64 * (1.0 + keep_margin):.3f}", 0)
PY
)"

EVAL_PARSED="$(python3 - "$EVAL_RESULT" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
print(d["disposition"])
print(d["exit_code"])
print(d["reason"])
PY
)"
DISPOSITION="$(printf '%s\n' "$EVAL_PARSED" | sed -n '1p')"
FINAL_EXIT="$(printf '%s\n' "$EVAL_PARSED" | sed -n '2p')"
FAILURE_REASON="$(printf '%s\n' "$EVAL_PARSED" | sed -n '3p')"

write_receipt_python "$PAYLOAD"
rm -f "$RUNNER_STDOUT_FILE"

if [[ "$FINAL_EXIT" -ne 0 ]]; then
  echo "CYCLE REJECTED (${DISPOSITION}): ${FAILURE_REASON} receipt=${RECEIPT_PATH}" >&2
  exit "$FINAL_EXIT"
fi
echo "CYCLE ${DISPOSITION}: receipt=${RECEIPT_PATH}"
exit 0
