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
  token_loop_json_check.py scripts <proof_dir>
      Unit tests for scripts/token_loop_capture.py and scripts/token_loop_receipt.py.

Leading --emulator-arg=<arg> options (one per CMAKE_CROSSCOMPILING_EMULATOR list
element, command first) are prepended to every launched target executable, as
CTest does for tests that name an executable target.

Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock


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


def _load_script_module(name: str, rel_path: str):
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(name, os.path.join(repo, rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_scripts(proof_dir: str) -> int:
    cap = _load_script_module("token_loop_capture", "scripts/token_loop_capture.py")
    rec = _load_script_module("token_loop_receipt", "scripts/token_loop_receipt.py")

    class TestTokenLoopScripts(unittest.TestCase):
        def _make_fake_build(self, td: str) -> tuple[str, str, str]:
            bdir = os.path.join(td, "build")
            os.makedirs(bdir, exist_ok=True)
            bench_p = os.path.join(bdir, cap.BENCH)
            unit_p = os.path.join(bdir, cap.UNIT)
            with open(bench_p, "wb") as f:
                f.write(b"fake-bench-binary\n")
            with open(unit_p, "wb") as f:
                f.write(b"fake-unit-binary\n")
            return bdir, cap.sha256_file(bench_p), cap.sha256_file(unit_p)

        def _run_capture_mocked(
            self,
            device_dir: str = "/data/local/tmp/fs59test",
            existing_tmp: tuple[str, ...] = ("other_file",),
            mkdir_rc: int = 0,
            push_rc: int = 0,
            dmesg_rcs: tuple[int, int] = (0, 0),
            crash_rcs: tuple[int, int] = (0, 0),
            unit_outcomes: tuple[tuple[int, str], ...] = (
                (0, "test_token_loop_riif: all checks passed\n"),
                (0, "test_token_loop_riif: all checks passed\n"),
                (0, "test_token_loop_riif: all checks passed\n"),
            ),
            dmesg_after_extra: bytes = b"",
            crash_after_extra: bytes = b"",
            hal_pids: tuple[str, ...] = (),
        ) -> tuple[int, str, list[list[str]]]:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            bdir, bsha, usha = self._make_fake_build(td)
            out_dir = os.path.join(td, "out")
            lock_p = os.path.join(td, "adb.lock")
            calls: list[list[str]] = []
            state = {"dmesg": 0, "crash": 0, "unit": 0, "dir_exists": False}

            def fake_run(cmd, capture_output=True, check=False, **_kw):
                calls.append(list(cmd))
                assert cmd[:2] == ["adb", "-s"]
                if cmd[3] == "push":
                    return subprocess.CompletedProcess(cmd, push_rc, b"", b"push err" if push_rc else b"")
                assert cmd[3] == "shell"
                sh = cmd[4]
                inner = sh
                if sh.startswith("su -c "):
                    inner = sh[len("su -c "):].strip("'")
                if inner.startswith("getprop "):
                    return subprocess.CompletedProcess(cmd, 0, b"val\n", b"")
                if inner == "ls /data/local/tmp":
                    ents = list(existing_tmp) + (["fs59test"] if state["dir_exists"] else [])
                    return subprocess.CompletedProcess(cmd, 0, ("\n".join(ents) + "\n").encode(), b"")
                if inner.startswith("pidof " + cap.BENCH):
                    return subprocess.CompletedProcess(cmd, 1, b"", b"")
                if inner.startswith("pidof "):
                    n = state.get("hal_n", 0)
                    state["hal_n"] = n + 1
                    pid = hal_pids[n] if n < len(hal_pids) else "1234"
                    return subprocess.CompletedProcess(cmd, 0, (pid + "\n").encode(), b"")
                if inner == "dmesg":
                    idx = state["dmesg"]
                    state["dmesg"] += 1
                    rc = dmesg_rcs[min(idx, 1)]
                    body = b"[1.0] boot\n" if rc == 0 else b""
                    if idx >= 1 and rc == 0:
                        body += dmesg_after_extra
                    return subprocess.CompletedProcess(cmd, rc, body, b"denied")
                if inner == "logcat -b crash -d":
                    idx = state["crash"]
                    state["crash"] += 1
                    rc = crash_rcs[min(idx, 1)]
                    body = b"" if rc != 0 else b"--------- beginning of crash\n"
                    if idx >= 1 and rc == 0:
                        body += crash_after_extra
                    return subprocess.CompletedProcess(cmd, rc, body, b"err")
                if inner.startswith("mkdir "):
                    if mkdir_rc == 0:
                        state["dir_exists"] = True
                    return subprocess.CompletedProcess(cmd, mkdir_rc, b"", b"File exists" if mkdir_rc else b"")
                if inner.startswith("chmod "):
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if inner.startswith("sha256sum "):
                    sha = usha if cap.UNIT in inner else bsha
                    return subprocess.CompletedProcess(cmd, 0, f"{sha}  bin\n".encode(), b"")
                if f"./{cap.BENCH} " in inner:
                    want = 0
                    for _fn, _u, rargs, rwant, _w in cap.RUNS:
                        if all(x in inner for x in rargs[:3]) and ("--fault-inject" in inner) == ("--fault-inject-gpu-fence" in rargs):
                            pass
                    # Match exact run by call count across RUNS
                    run_idx = state.get("bench_idx", 0)
                    state["bench_idx"] = run_idx + 1
                    _, _, _, want, _ = cap.RUNS[run_idx]
                    return subprocess.CompletedProcess(cmd, want, b"{\"pass\":true}\n", b"")
                if inner.startswith("cat ") and "iif-watch.txt" in inner:
                    ev = b"r /dev/iif\n" if state.get("bench_idx", 0) == 10 else b""
                    return subprocess.CompletedProcess(cmd, 0, ev, b"")
                if inner.startswith("rm -f") and "iif-watch.txt" in inner:
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if f"./{cap.UNIT}" in inner:
                    uidx = state["unit"]
                    state["unit"] += 1
                    urc, uout = unit_outcomes[uidx]
                    return subprocess.CompletedProcess(cmd, urc, uout.encode(), b"")
                if inner.startswith("rm -rf "):
                    state["dir_exists"] = False
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if inner.startswith("ls -d "):
                    if state["dir_exists"]:
                        return subprocess.CompletedProcess(cmd, 0, b"/data/local/tmp/fs59test\n", b"")
                    return subprocess.CompletedProcess(cmd, 1, b"ls: No such file or directory\n", b"")
                raise AssertionError(f"unhandled adb shell cmd: {sh!r} (inner={inner!r})")

            buf_out, buf_err = io.StringIO(), io.StringIO()
            with mock.patch.object(cap.subprocess, "run", side_effect=fake_run), redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = cap.main(["token_loop_capture.py", "--serial", "FAKE123", "--build", bdir,
                               "--out", out_dir, "--lock", lock_p, "--device-dir", device_dir])
            return rc, out_dir, calls

        def test_device_dir_validation_and_exclusive_cleanup(self) -> None:
            self.assertEqual(cap.validate_device_dir("/data/local/tmp/fs59g7"), "/data/local/tmp/fs59g7")
            self.assertEqual(cap.validate_device_dir("/data/local/tmp/fs59g7/"), "/data/local/tmp/fs59g7")
            for bad in (
                "",
                "fs59g7",
                "data/local/tmp/fs59g7",
                "/data/local/tmp",
                "/data/local/tmp/",
                "/data/local/tmp/.",
                "/data/local/tmp/..",
                "/data/local/tmp/a/../b",
                "/data/local/tmp/../tmp/fs59g7",
                "/data/local/tmp/nested/dir",
                "/sdcard/fs59g7",
                "//data/local/tmp/fs59g7",
                "/data/local/tmp/bad space",
                "/data/local/tmp/bad;rm",
                "/data/local/tmp/$var",
                "/data/local/tmp/.hidden",
                "/data/local/tmp/-rf",
            ):
                with self.assertRaises(ValueError, msg=bad):
                    cap.validate_device_dir(bad)
            # Invalid --device-dir exits 2 before touching adb.
            rc, _, calls = self._run_capture_mocked(device_dir="/data/local/tmp/")
            self.assertEqual(rc, 2)
            self.assertEqual(calls, [])
            # Trailing slash on an already-existing dir: rejected before mkdir/push, never rm -rf'd.
            rc, out_dir, calls = self._run_capture_mocked(
                device_dir="/data/local/tmp/existing/", existing_tmp=("existing",))
            self.assertEqual(rc, 1)
            self.assertFalse(os.path.exists(os.path.join(out_dir, "session.json")))
            flat = [" ".join(c) for c in calls]
            self.assertFalse(any("mkdir" in c for c in flat), flat)
            self.assertFalse(any(" push " in c for c in flat), flat)
            self.assertFalse(any("rm -rf" in c for c in flat), flat)
            # Exclusive mkdir (no -p) failing on race: aborts before push and never runs rm -rf.
            rc, out_dir, calls = self._run_capture_mocked(device_dir="/data/local/tmp/fs59test/", mkdir_rc=1)
            self.assertEqual(rc, 1)
            flat = [" ".join(c) for c in calls]
            mkdir_cmds = [c for c in flat if "mkdir" in c]
            self.assertEqual(len(mkdir_cmds), 1, flat)
            self.assertNotIn("-p", mkdir_cmds[0])
            self.assertFalse(any(" push " in c for c in flat), flat)
            self.assertFalse(any("rm -rf" in c for c in flat), flat)
            # Once exclusive mkdir succeeds, a later failure DOES clean up the newly created dir.
            rc, _, calls = self._run_capture_mocked(device_dir="/data/local/tmp/fs59test/", mkdir_rc=0, push_rc=1)
            self.assertEqual(rc, 1)
            flat = [" ".join(c) for c in calls]
            self.assertTrue(any("rm -rf -- /data/local/tmp/fs59test" in c for c in flat), flat)

        def test_device_log_failures_fail_health_capture(self) -> None:
            # Device.text() itself must raise on non-zero exit rather than returning empty text.
            dev = cap.Device("FAKE", "/data/local/tmp/fs59test")
            with mock.patch.object(cap.subprocess, "run",
                                   return_value=subprocess.CompletedProcess(["adb"], 1, b"", b"permission denied")):
                with self.assertRaises(RuntimeError):
                    dev.text("dmesg", "root")
            for dmesg_rcs, crash_rcs, expect_rm in (
                ((1, 0), (0, 0), False),
                ((0, 0), (1, 0), False),
                ((0, 1), (0, 0), True),
                ((0, 0), (0, 1), True),
            ):
                rc, out_dir, calls = self._run_capture_mocked(dmesg_rcs=dmesg_rcs, crash_rcs=crash_rcs)
                self.assertEqual(rc, 1, (dmesg_rcs, crash_rcs))
                self.assertFalse(os.path.exists(os.path.join(out_dir, "session.json")))
                flat = [" ".join(c) for c in calls]
                self.assertEqual(any("rm -rf -- /data/local/tmp/fs59test" in c for c in flat), expect_rm)

        def test_unit_test_exit_codes_checked_in_capture(self) -> None:
            # Positive baseline
            rc, out_dir, _ = self._run_capture_mocked()
            self.assertEqual(rc, 0)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertTrue(sess["overall_ok"])
            self.assertEqual([u["exit_code"] for u in sess["unit_test_runs"]], [0, 0, 0])
            # Any unit test exiting non-zero must fail capture and record the exit code.
            rc, out_dir, _ = self._run_capture_mocked(unit_outcomes=(
                (0, "test_token_loop_riif: all checks passed\n"),
                (1, "test_token_loop_riif: 1 failure(s)\n"),
                (0, "test_token_loop_riif: all checks passed\n"),
            ))
            self.assertEqual(rc, 1)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertFalse(sess["overall_ok"])
            self.assertEqual([u["exit_code"] for u in sess["unit_test_runs"]], [0, 1, 0])

        def test_health_gate_fails_capture_on_faults_crashes_or_hal_restart(self) -> None:
            rc, out_dir, _ = self._run_capture_mocked()
            self.assertEqual(rc, 0)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertEqual(sess["health_gate"],
                             {"new_kernel_faults": 0, "new_crash_entries": 0, "hal_pids_unchanged": True})
            rc, out_dir, _ = self._run_capture_mocked(dmesg_after_extra=b"[2.0] edgetpu: fault on dma-buf\n")
            self.assertEqual(rc, 1)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertGreater(sess["health_gate"]["new_kernel_faults"], 0)
            self.assertFalse(sess["overall_ok"])
            rc, out_dir, _ = self._run_capture_mocked(crash_after_extra=b"Fatal signal 11\n")
            self.assertEqual(rc, 1)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertGreater(sess["health_gate"]["new_crash_entries"], 0)
            self.assertFalse(sess["overall_ok"])
            rc, out_dir, _ = self._run_capture_mocked(hal_pids=("111", "111", "111", "222"))
            self.assertEqual(rc, 1)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertFalse(sess["health_gate"]["hal_pids_unchanged"])
            self.assertFalse(sess["overall_ok"])

        def test_receipt_archived_unexpected_exit_and_manifest_checks(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            pdir = os.path.join(td, "proof")
            shutil.copytree(proof_dir, pdir)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(rec.cmd_check(pdir), 0, err.getvalue())
            # Locate archived unexpected-exit raw file (successful runs in that session are already manifest-only).
            arch_dir = os.path.join(pdir, "observed-failures", "session3-r_iif-d1024")
            raw_fail = os.path.join(arch_dir, "bench-L12-T64-d1024.json")
            with open(raw_fail, "rb") as f:
                orig_bytes = f.read()
            # 1. Missing raw file for recorded unexpected exit must fail BOTH write and check.
            os.remove(raw_fail)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(rec.cmd_write(pdir), 1)
                self.assertEqual(rec.cmd_check(pdir), 1)
            with open(os.path.join(pdir, "receipt.json"), encoding="utf-8") as f:
                self.assertTrue(len(json.load(f)["observed_failures"]) >= 1)
            # 2. Present raw file with mismatched SHA-256 must fail BOTH write and check.
            with open(raw_fail, "wb") as f:
                f.write(orig_bytes + b"\n")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(rec.cmd_write(pdir), 1)
                self.assertEqual(rec.cmd_check(pdir), 1)
            # Restore valid archived raw file and verify check passes again.
            with open(raw_fail, "wb") as f:
                f.write(orig_bytes)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(rec.cmd_check(pdir), 0)
            # 3. Receipt check also rejects failed unit_test_runs or failed log snapshot reads in session.json.
            sess_p = os.path.join(pdir, "session.json")
            with open(sess_p, encoding="utf-8") as f:
                orig_sess = f.read()
            sdoc = json.loads(orig_sess)
            sdoc["unit_test_runs"][0]["exit_code"] = 1
            with open(sess_p, "w", encoding="utf-8") as f:
                json.dump(sdoc, f)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(rec.cmd_check(pdir), 1)
            sdoc = json.loads(orig_sess)
            sdoc["kernel_log"]["after_exit_code"] = 1
            with open(sess_p, "w", encoding="utf-8") as f:
                json.dump(sdoc, f)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(rec.cmd_check(pdir), 1)

        def test_write_validates_before_replacing_proof_files(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            pdir = os.path.join(td, "proof")
            shutil.copytree(proof_dir, pdir)
            rp = os.path.join(pdir, "receipt.json")
            pp = os.path.join(pdir, "PROOF.md")
            with open(rp, "rb") as f:
                receipt_before = f.read()
            with open(pp, "rb") as f:
                proof_before = f.read()
            sess_p = os.path.join(pdir, "session.json")
            with open(sess_p, encoding="utf-8") as f:
                sdoc = json.load(f)
            sdoc["kernel_log"]["subsystem_fault_lines"] = ["edgetpu: fault"]
            sdoc["overall_ok"] = True
            with open(sess_p, "w", encoding="utf-8") as f:
                json.dump(sdoc, f)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(rec.cmd_write(pdir), 1)
            self.assertIn("new_kernel_faults", err.getvalue())
            with open(rp, "rb") as f:
                self.assertEqual(f.read(), receipt_before)
            with open(pp, "rb") as f:
                self.assertEqual(f.read(), proof_before)
            self.assertFalse(any(n.startswith(".receipt.json.") or n.startswith(".PROOF.md.")
                             for n in os.listdir(pdir)))

        def test_negative_runs_must_fail_for_the_structured_reason(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            pdir = os.path.join(td, "proof")
            shutil.copytree(proof_dir, pdir)
            rp = os.path.join(pdir, "receipt.json")
            with open(rp, "rb") as f:
                receipt_before = f.read()
            raw_name = "neg-nobridge-require-iif-L4-T8-d512.json"
            raw_p = os.path.join(pdir, raw_name)
            with open(raw_p, encoding="utf-8") as f:
                doc = json.load(f)
            doc["iif"]["requirement_met"] = True
            raw = (json.dumps(doc) + "\n").encode()
            with open(raw_p, "wb") as f:
                f.write(raw)
            with open(os.path.join(pdir, "session.json"), encoding="utf-8") as f:
                sdoc = json.load(f)
            for run in sdoc["runs"]:
                if run["file"] == raw_name:
                    run["stdout_sha256"] = hashlib.sha256(raw).hexdigest()
            with open(os.path.join(pdir, "session.json"), "w", encoding="utf-8") as f:
                json.dump(sdoc, f)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(rec.cmd_write(pdir), 1)
                self.assertEqual(rec.cmd_check(pdir), 1)
            self.assertIn("require-iif gate not the failure cause", err.getvalue())
            with open(rp, "rb") as f:
                self.assertEqual(f.read(), receipt_before)

        def test_ndk_cxx_follows_the_host(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            ndk = os.path.join(td, "ndk")
            for host in ("darwin-x86_64", "darwin-arm64", "linux-x86_64"):
                bindir = os.path.join(ndk, "toolchains", "llvm", "prebuilt", host, "bin")
                os.makedirs(bindir)
                with open(os.path.join(bindir, "clang++"), "w", encoding="utf-8") as f:
                    f.write("#!/bin/sh\n")
            self.assertTrue(rec.resolve_ndk_cxx(ndk, platform_name="darwin", machine="arm64").endswith(
                "darwin-arm64/bin/clang++"))
            self.assertTrue(rec.resolve_ndk_cxx(ndk, platform_name="darwin", machine="x86_64").endswith(
                "darwin-x86_64/bin/clang++"))
            self.assertTrue(rec.resolve_ndk_cxx(ndk, platform_name="linux", machine="x86_64").endswith(
                "linux-x86_64/bin/clang++"))
            only = os.path.join(td, "ndk-x86")
            bindir = os.path.join(only, "toolchains", "llvm", "prebuilt", "linux-x86_64", "bin")
            os.makedirs(bindir)
            with open(os.path.join(bindir, "clang++"), "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\n")
            self.assertTrue(rec.resolve_ndk_cxx(only, platform_name="darwin", machine="arm64").endswith(
                "linux-x86_64/bin/clang++"))
            custom = os.path.join(td, "clang++")
            with open(custom, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\n")
            self.assertEqual(rec.resolve_ndk_cxx(ndk, override=custom, platform_name="linux", machine="x86_64"),
                             custom)
            with self.assertRaises(RuntimeError):
                rec.resolve_ndk_cxx(os.path.join(td, "missing-ndk"), platform_name="linux", machine="x86_64")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTokenLoopScripts)
    res = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


def main(argv: list[str]) -> int:
    emu, argv = _split_emulator(argv)
    if len(argv) >= 3 and argv[1] == "scripts":
        return _check_scripts(argv[2])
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
