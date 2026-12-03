#!/usr/bin/env python3
"""Validate token-loop JSON output with a strict JSON parser (CTest helper).

  token_loop_json_check.py nonfinite <test_token_loop_riif>
      The non-finite diagnostics document must parse, report null for
      inf/nan fields and keep pass=false.
  token_loop_json_check.py escape <test_token_loop_riif>
      The IIF probe JSON for a device path containing a quote, backslashes
      and control characters must parse and round-trip the exact path.
  token_loop_json_check.py probe <volcanic_tpu_token_loop_bench>
      `--iif-probe-only --iif-dev <hostile path>` must exit 0 and print strict
      JSON whose "dev" decodes to exactly that path.
  token_loop_json_check.py bench <volcanic_tpu_token_loop_bench> <args...>
      The bench must exit 0 and print one JSON object whose top-level pass is
      true and whose every number is finite.
  token_loop_json_check.py recover <volcanic_tpu_token_loop_bench>
      Mock fault injection: a GPU fence failure mid-arm (pool slot left
      INFLIGHT) is drained and retired so the next arm runs and passes; when the
      drain cannot prove the device idle the executor is tainted and every later
      arm is skipped (executor_tainted) without running.
  token_loop_json_check.py mockiif <volcanic_tpu_token_loop_bench>
      --mock never opens the IIF node (dev_open_calls == 0, probe.probed false)
      even when --iif-dev names an existing file; --iif-probe-only still does.
  token_loop_json_check.py badargs <volcanic_tpu_token_loop_bench>
      Malformed numeric options (Unicode minus, 0, nan, trailing garbage, ...)
      must exit exactly 2.

Leading --emulator-arg=<arg> options (one per CMAKE_CROSSCOMPILING_EMULATOR list
element, command first) are prepended to every launched target executable, as
CTest does for tests that name an executable target.

Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


# A valid path containing a quote and a backslash (never a real IIF node).
HOSTILE_IIF_DEV = '/tmp/iif"\\test'


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-JSON constant {name}")


def _load(text: str):
    return json.loads(text, parse_constant=_reject_constant)


def _split_emulator(argv: list[str]) -> tuple[list[str], list[str]]:
    emu: list[str] = []
    rest = [argv[0]]
    i = 1
    while i < len(argv) and argv[i].startswith("--emulator-arg="):
        emu.append(argv[i][len("--emulator-arg="):])
        i += 1
    rest.extend(argv[i:])
    return emu, rest


def _run_json(emu: list[str], exe: str, args: list[str], want_rc: int):
    proc = subprocess.run([*emu, exe, *args], capture_output=True, text=True, check=False)
    assert proc.returncode == want_rc, f"exit code {proc.returncode} != {want_rc}\n{proc.stdout}\n{proc.stderr}"
    return _load(proc.stdout)


def _arm(doc, name):
    return next(a for a in doc["arms"] if a["arm"] == name)


def _check_recover(emu: list[str], exe: str) -> int:
    base = ["--mock", "--layers", "4", "--tokens", "4", "--warmup", "1", "--d", "512", "--json"]
    # 1. Drained + retired: the failing arm reports its own error, the next arms run and pass.
    for backend, arms, fault in (("auto", "sync_file_poll,r_iif", "sync_file_poll:3:2"),
                                 ("nnapi", "host_staged,sync_file_poll,r_iif", "host_staged:0:0"),
                                 ("auto", "host_staged,r_iif", "host_staged:2:3")):
        doc = _run_json(emu, exe, [*base, "--tpu-backend", backend, "--arms", arms,
                                   "--fault-inject-gpu-fence", fault], 1)
        failed = _arm(doc, fault.split(":")[0])
        assert failed["ran"] is False and "injected GPU fence failure" in failed["error"], failed
        assert failed["recovery"] == "drained_retired", failed
        later = [a for a in arms.split(",") if a != failed["arm"]]
        for name in later:
            a = _arm(doc, name)
            assert a["ran"] is True and a["pass"] is True, a
        st = doc["executor_state"]
        assert st["tainted"] is False and st["failure_recoveries"] == 1, st
        assert st["submissions_retired_after_drain"] >= 1, st
        assert st["ledger_inflight_at_exit"] == 0 and st["pool_inflight_slots_at_exit"] == 0, st
        assert doc["pass"] is False, "a failed arm must fail the run"
    # 2. Drain cannot prove idle: tainted, the later arm is skipped before it runs.
    doc = _run_json(emu, exe, [*base, "--arms", "sync_file_poll,r_iif", "--fault-inject-gpu-fence",
                               "sync_file_poll:3:2", "--fault-inject-quiesce-fail"], 1)
    assert _arm(doc, "sync_file_poll")["recovery"] == "tainted", doc
    r = _arm(doc, "r_iif")
    assert r["ran"] is False and r["skip_reason"] == "executor_tainted", r
    assert "recovery" not in r, r
    st = doc["executor_state"]
    assert st["tainted"] is True and st["submissions_retired_after_drain"] == 0, st
    assert st["ledger_inflight_at_exit"] == 1 and st["pool_inflight_slots_at_exit"] == 1, st
    # 3. The seam is mock-only.
    proc = subprocess.run([*emu, exe, "--live", "--fault-inject-quiesce-fail", "--json"], capture_output=True,
                          text=True, check=False)
    assert proc.returncode == 2, proc.returncode
    print("failure recovery: drained+retired arms continue; tainted executor skips later arms")
    return 0


def _check_mock_iif(emu: list[str], exe: str) -> int:
    with tempfile.TemporaryDirectory() as td:
        node = os.path.join(td, "iif-node")
        with open(node, "w", encoding="utf-8") as f:
            f.write("not an iif node\n")
        doc = _run_json(emu, exe, ["--mock", "--layers", "2", "--tokens", "2", "--d", "512", "--iif-dev", node,
                                   "--require-iif", "--json"], 0)
        iif = doc["iif"]
        assert iif["dev_open_calls"] == 0, iif
        assert iif["backend"] == "sw_emulated" and iif["signal_path"] == "sw_emulated", iif
        p = iif["probe"]
        assert p["probed"] is False and p["reason"] == "not_probed_mock", p
        assert p["node_present"] is False and p["opened"] is False and p["open_errno"] == 0, p
        probe = _run_json(emu, exe, ["--iif-probe-only", "--iif-dev", node], 0)
        assert probe["probed"] is True, probe
        if probe["reason"] != "unsupported_os":  # Linux/Android: the explicit probe does open the node
            assert probe["node_present"] is True and probe["opened"] is True, probe
    print("--mock: 0 IIF node opens (software fences only); --iif-probe-only still probes")
    return 0


BAD_ARGS = (
    ["--odpm-unit-j", "1e\u22126"],
    ["--odpm-unit-j", "0"],
    ["--odpm-unit-j", "nan"],
    ["--odpm-unit-j", "inf"],
    ["--odpm-unit-j", "-1e-6"],
    ["--odpm-unit-j", "1e-400"],
    ["--odpm-unit-j", "1e-6J"],
    ["--layers", "12x"],
    ["--layers", "-1"],
    ["--layers", " 12"],
    ["--tokens", "4294967296"],
    ["--warmup", "2.0"],
    ["--min-cos", "0.99x"],
    ["--min-cos", "nan"],
    ["--min-cos", "0"],
    ["--seed", ""],
    ["--iif-ioctl-bridge", "0x8004697fz"],
    ["--iif-signaler-ip", "256"],
    ["--fault-inject-gpu-fence", "r_iif:1"],
)


def _check_badargs(emu: list[str], exe: str) -> int:
    for bad in BAD_ARGS:
        proc = subprocess.run([*emu, exe, "--mock", "--layers", "2", "--tokens", "2", *bad, "--json"],
                              capture_output=True, check=False)
        assert proc.returncode == 2, (bad, proc.returncode)
    ok = subprocess.run([*emu, exe, "--mock", "--layers", "2", "--tokens", "2", "--odpm-unit-j", "1e-6", "--json"],
                        capture_output=True, check=False)
    assert ok.returncode == 0, ok.returncode
    print(f"{len(BAD_ARGS)} malformed numeric options exit 2; a valid --odpm-unit-j still runs")
    return 0


def main(argv: list[str]) -> int:
    emu, argv = _split_emulator(argv)
    if len(argv) < 3 or argv[1] not in ("nonfinite", "escape", "probe", "bench", "recover", "mockiif", "badargs"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, exe = argv[1], argv[2]
    if mode == "nonfinite":
        proc = subprocess.run([*emu, exe, "--emit-nonfinite-json"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"exit code {proc.returncode}", file=sys.stderr)
            return 1
        doc = _load(proc.stdout)
        assert doc["pass"] is False, doc
        for key in ("max_abs_err", "neg_inf", "cross_arm_max_abs_diff", "ms_per_tok_p50", "j_per_tok_vsys"):
            assert doc[key] is None, (key, doc[key])
        assert doc["cos"] == 0.0 and doc["tok_per_s"] == 12.5, doc
        print("nonfinite diagnostics: valid JSON, inf/nan -> null")
        return 0
    if mode == "escape":
        proc = subprocess.run([*emu, exe, "--emit-hostile-probe-json"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"exit code {proc.returncode}", file=sys.stderr)
            return 1
        doc = _load(proc.stdout)
        assert doc["dev"] == HOSTILE_IIF_DEV + "\n\x01\x1f", doc["dev"]
        assert doc["reason"] == 'say "hi"\\', doc["reason"]
        print("hostile IIF probe JSON: valid, dev and reason round-trip")
        return 0
    if mode == "probe":
        proc = subprocess.run([*emu, exe, "--iif-probe-only", "--iif-dev", HOSTILE_IIF_DEV], capture_output=True,
                              text=True, check=False)
        if proc.returncode != 0:
            print(f"exit code {proc.returncode}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 1
        doc = _load(proc.stdout)
        assert doc["dev"] == HOSTILE_IIF_DEV, doc["dev"]
        assert doc["usable"] is False and doc["abi"] == "google-iif-uapi", doc
        print("--iif-probe-only with a hostile --iif-dev: valid JSON, dev round-trips")
        return 0
    if mode == "recover":
        return _check_recover(emu, exe)
    if mode == "mockiif":
        return _check_mock_iif(emu, exe)
    if mode == "badargs":
        return _check_badargs(emu, exe)
    proc = subprocess.run([*emu, exe, *argv[3:]], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"exit code {proc.returncode}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
        return 1
    doc = _load(proc.stdout)
    assert doc["pass"] is True, "top-level pass must be true"
    print(f"bench JSON valid; top-level pass={doc['pass']}, arms={[a['arm'] for a in doc['arms']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
