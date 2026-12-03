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
import posixpath
import shutil
import subprocess
import sys
import tempfile
import time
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
    # 3. Fence wait timeout: bounded recovery returns immediately without calling quiesce(),
    #    taints the executor, quarantines the in-flight slot, and skips every later arm.
    for arms, fault in (("sync_file_poll,r_iif", "sync_file_poll:2:1"),
                        ("host_staged,sync_file_poll,r_iif", "host_staged:0:0"),
                        ("r_iif", "r_iif:1:0")):
        t0 = time.monotonic()
        doc = _run_json(emu, exe, [*base, "--tpu-backend", "nnapi", "--arms", arms,
                                   "--fault-inject-fence-timeout", fault], 1)
        elapsed = time.monotonic() - t0
        assert elapsed < 5.0, f"timeout recovery took too long: {elapsed:.2f}s"
        failed_name = fault.split(":")[0]
        failed = _arm(doc, failed_name)
        assert failed["ran"] is False and "timeout" in failed["error"], failed
        assert failed["recovery"] == "tainted", failed
        later = [a for a in arms.split(",") if a != failed_name]
        for name in later:
            a = _arm(doc, name)
            assert a["ran"] is False and a["skip_reason"] == "executor_tainted", a
        st = doc["executor_state"]
        assert st["tainted"] is True and "BUG: quiesce()" not in st["taint_reason"], st
        assert "timeout" in st["taint_reason"], st
        assert st["failure_recoveries"] == 1 and st["submissions_retired_after_drain"] == 0, st
        assert st["ledger_inflight_at_exit"] == 1 and st["pool_inflight_slots_at_exit"] == 1, st
    # 4. The seams are mock-only.
    for live_flag in (["--fault-inject-quiesce-fail"], ["--fault-inject-fence-timeout", "r_iif:0:0"]):
        proc = subprocess.run([*emu, exe, "--live", *live_flag, "--json"], capture_output=True,
                              text=True, check=False)
        assert proc.returncode == 2, (live_flag, proc.returncode)
    print("failure recovery: drained+retired arms continue; timeout & tainted executor skip later arms without blocking")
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
    ["--fault-inject-fence-timeout", "r_iif:1"],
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

        def _load_valid_run_payloads(self) -> dict[str, bytes]:
            payloads: dict[str, bytes] = {}
            for fname, _uid, _args, _want, _watch in cap.RUNS:
                src = os.path.join(proof_dir, fname)
                with open(src, "rb") as f:
                    raw = f.read()
                if fname == "iif-probe-only-hostile-dev.json":
                    doc = json.loads(raw.decode("utf-8"))
                    doc["dev"] = cap.HOSTILE_DEV
                    raw = (json.dumps(doc) + "\n").encode("utf-8")
                payloads[fname] = raw
            return payloads

        def _run_capture_mocked(
            self,
            device_dir: str | None = None,
            existing_tmp: tuple[str, ...] = ("other_file",),
            session_mkdir_rc: int = 0,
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
            crash_before_body: bytes = b"--------- beginning of crash\n",
            hal_pids: tuple[str, ...] = (),
            hal_rcs: tuple[int, ...] = (),
            date_rc: int = 0,
            date_out: bytes = b"12-03 18:02:00.123456789\n",
            prepopulate_out: dict[str, bytes] | None = None,
            run_stdout_overrides: dict[str, bytes] | None = None,
            watch_event_overrides: dict[str, bytes] | None = None,
            tamper_sha_after_n: int | None = None,
            extra_cli: tuple[str, ...] = (),
        ) -> tuple[int, str, list[list[str]], dict]:
            if device_dir is None:
                device_dir = posixpath.join(cap.ROOT_EXEC_PARENT, "fs59test")
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            bdir, bsha, usha = self._make_fake_build(td)
            out_dir = os.path.join(td, "out")
            if prepopulate_out:
                os.makedirs(out_dir, exist_ok=True)
                for fn, data in prepopulate_out.items():
                    with open(os.path.join(out_dir, fn), "wb") as f:
                        f.write(data)
            lock_p = os.path.join(td, "adb.lock")
            payloads = self._load_valid_run_payloads()
            if run_stdout_overrides:
                payloads.update(run_stdout_overrides)
            calls: list[list[str]] = []
            state = {"dmesg": 0, "crash": 0, "unit": 0, "session_dir_exists": False,
                     "sha_calls": 0, "last_fname": "", "streamed_files": 0}
            tmp_root = cap.DEVICE_TMP_ROOT
            root_parent = cap.ROOT_EXEC_PARENT

            def fake_run(cmd, input=None, capture_output=True, check=False, **_kw):
                calls.append(list(cmd))
                assert cmd[:2] == ["adb", "-s"]
                assert cmd[3] == "shell", f"unexpected non-shell adb command (adb push forbidden): {cmd!r}"
                sh = cmd[4]
                is_root = sh.startswith("su -c ")
                inner = sh[len("su -c "):].strip("'") if is_root else sh
                if is_root:
                    assert tmp_root not in inner, f"privileged su command touched shell-writable tmp: {inner!r}"
                if inner.startswith("getprop "):
                    return subprocess.CompletedProcess(cmd, 0, b"val\n", b"")
                if inner == f"ls {tmp_root}":
                    assert not is_root, "ls of device tmp must run unprivileged as shell"
                    return subprocess.CompletedProcess(cmd, 0, ("\n".join(existing_tmp) + "\n").encode(), b"")
                if inner.startswith("pidof " + cap.BENCH):
                    return subprocess.CompletedProcess(cmd, 1, b"", b"")
                if inner.startswith("pidof "):
                    n = state.get("hal_n", 0)
                    state["hal_n"] = n + 1
                    pid = hal_pids[n] if n < len(hal_pids) else "1234"
                    hrc = hal_rcs[n] if n < len(hal_rcs) else 0
                    return subprocess.CompletedProcess(cmd, hrc, (pid + "\n").encode(), b"")
                if inner.startswith("date "):
                    return subprocess.CompletedProcess(cmd, date_rc, date_out if date_rc == 0 else b"", b"date err")
                if inner == "dmesg":
                    idx = state["dmesg"]
                    state["dmesg"] += 1
                    rc = dmesg_rcs[min(idx, 1)]
                    body = b"[1.0] boot\n" if rc == 0 else b""
                    if idx >= 1 and rc == 0:
                        body += dmesg_after_extra
                    return subprocess.CompletedProcess(cmd, rc, body, b"denied")
                if inner.startswith("logcat -b crash -T ") and inner.endswith(" -d"):
                    idx = state["crash"]
                    state["crash"] += 1
                    rc = crash_rcs[min(idx, 1)]
                    body = b"" if rc != 0 else crash_before_body
                    if idx >= 1 and rc == 0:
                        body += crash_after_extra
                    return subprocess.CompletedProcess(cmd, rc, body, b"err")
                if inner.startswith("set -e; test -d /data/local;"):
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if inner.startswith("mkdir -m 0711 -- "):
                    if session_mkdir_rc == 0:
                        state["session_dir_exists"] = True
                    return subprocess.CompletedProcess(
                        cmd, session_mkdir_rc, b"", b"File exists" if session_mkdir_rc else b"")
                if inner.startswith("set -e; umask 077;") and "base64 -d" in inner:
                    assert input is not None and len(input) > 0, "expected base64 binary payload on stdin"
                    state["streamed_files"] += 1
                    return subprocess.CompletedProcess(cmd, push_rc, b"", b"stream err" if push_rc else b"")
                if inner.startswith("set -e; chown 0:0 ") or inner.startswith("set -e; mkdir -m 0755 -- "):
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if inner.startswith("sha256sum "):
                    state["sha_calls"] += 1
                    if tamper_sha_after_n is not None and state["sha_calls"] >= tamper_sha_after_n:
                        sha = "0" * 64
                    else:
                        sha = usha if cap.UNIT in inner else bsha
                    return subprocess.CompletedProcess(cmd, 0, f"{sha}  bin\n".encode(), b"")
                if f"./{cap.BENCH} " in inner:
                    run_idx = state.get("bench_idx", 0)
                    state["bench_idx"] = run_idx + 1
                    fname, _, _, want, _ = cap.RUNS[run_idx]
                    state["last_fname"] = fname
                    return subprocess.CompletedProcess(cmd, want, payloads[fname], b"")
                if inner.startswith("cat ") and "iif-watch.status" in inner:
                    return subprocess.CompletedProcess(cmd, 0, b"watcher_active: true\n", b"")
                if inner.startswith("cat ") and "iif-watch.txt" in inner:
                    last_fn = state.get("last_fname", "")
                    if watch_event_overrides and last_fn in watch_event_overrides:
                        ev = watch_event_overrides[last_fn]
                    else:
                        ev = b"r /dev/iif\n" if last_fn == "iif-probe-only.json" else b""
                    return subprocess.CompletedProcess(cmd, 0, ev, b"")
                if inner.startswith("rm -f") and "iif-watch.txt" in inner:
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if f"./{cap.UNIT}" in inner:
                    uidx = state["unit"]
                    state["unit"] += 1
                    urc, uout = unit_outcomes[uidx]
                    return subprocess.CompletedProcess(cmd, urc, uout.encode(), b"")
                if inner.startswith("rm -rf "):
                    if root_parent in inner:
                        state["session_dir_exists"] = False
                    return subprocess.CompletedProcess(cmd, 0, b"", b"")
                if inner.startswith("ls -d "):
                    if state["session_dir_exists"]:
                        return subprocess.CompletedProcess(cmd, 0, f"{root_parent}/fs59test\n".encode(), b"")
                    return subprocess.CompletedProcess(cmd, 1, b"ls: No such file or directory\n", b"")
                raise AssertionError(f"unhandled adb shell cmd: {sh!r} (inner={inner!r})")

            buf_out, buf_err = io.StringIO(), io.StringIO()
            with mock.patch.object(cap.subprocess, "run", side_effect=fake_run), redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = cap.main(["token_loop_capture.py", "--serial", "FAKE123", "--build", bdir,
                               "--out", out_dir, "--lock", lock_p, "--device-dir", device_dir, *extra_cli])
            summary: dict = {}
            lines = [ln.strip() for ln in buf_out.getvalue().splitlines() if ln.strip()]
            if lines and lines[-1].startswith("{"):
                summary = json.loads(lines[-1])
            return rc, out_dir, calls, summary

        def test_device_dir_validation_and_exclusive_cleanup(self) -> None:
            root = cap.ROOT_EXEC_PARENT
            g12 = posixpath.join(root, "fs59g12")
            test_dir = posixpath.join(root, "fs59test")
            self.assertEqual(cap.validate_device_dir(g12), g12)
            self.assertEqual(cap.validate_device_dir(g12 + "/"), g12)
            for bad in (
                "",
                "fs59g12",
                root.lstrip("/") + "/fs59g12",
                root,
                root + "/",
                root + "/.",
                root + "/..",
                root + "/a/../b",
                root + "/../tmp/fs59g12",
                root + "/nested/dir",
                posixpath.join(cap.DEVICE_TMP_ROOT, "fs59g12"),
                "/sdcard/fs59g12",
                "/" + root + "/fs59g12",
                root + "/bad space",
                root + "/bad;rm",
                root + "/$var",
                root + "/.hidden",
                root + "/-rf",
            ):
                with self.assertRaises(ValueError, msg=bad):
                    cap.validate_device_dir(bad)
            # Invalid --device-dir exits 2 before touching adb.
            rc, _, calls, _ = self._run_capture_mocked(device_dir=root + "/")
            self.assertEqual(rc, 2)
            self.assertEqual(calls, [])
            # Exclusive mkdir -m 0711 (no -p) failing on pre-existing dir: aborts before streaming and never runs rm -rf.
            rc, out_dir, calls, _ = self._run_capture_mocked(device_dir=test_dir + "/", session_mkdir_rc=1)
            self.assertEqual(rc, 1)
            self.assertFalse(os.path.exists(os.path.join(out_dir, "session.json")))
            flat = [" ".join(c) for c in calls]
            mkdir_cmds = [c for c in flat if f"mkdir -m 0711 -- {test_dir}" in c]
            self.assertEqual(len(mkdir_cmds), 1, flat)
            self.assertNotIn("-p", mkdir_cmds[0])
            self.assertFalse(any("base64 -d" in c for c in flat), flat)
            self.assertFalse(any("rm -rf" in c for c in flat), flat)
            # Once exclusive mkdir succeeds, a later streaming failure DOES clean up the newly created session dir.
            rc, _, calls, _ = self._run_capture_mocked(device_dir=test_dir + "/", session_mkdir_rc=0, push_rc=1)
            self.assertEqual(rc, 1)
            flat = [" ".join(c) for c in calls]
            self.assertTrue(any(f"rm -rf -- {test_dir}" in c for c in flat), flat)

        def test_privileged_file_ops_stay_outside_shell_writable_dir(self) -> None:
            test_dir = posixpath.join(cap.ROOT_EXEC_PARENT, "fs59test")
            root_exec = cap.root_exec_dir_for(test_dir)
            shell_exec = cap.shell_exec_dir_for(test_dir)
            shell_tmp = cap.shell_tmp_dir_for(test_dir)
            rc, out_dir, calls, summary = self._run_capture_mocked(device_dir=test_dir)
            self.assertEqual(rc, 0, summary)
            self.assertTrue(summary["published"])
            flat = [" ".join(c) for c in calls]
            # 1. Zero adb push calls and zero su commands referencing /data/local/tmp.
            self.assertFalse(any(len(c) > 3 and c[3] == "push" for c in calls), flat)
            for c in flat:
                if "su -c" in c:
                    self.assertNotIn(cap.DEVICE_TMP_ROOT, c)
            # 2. Exclusive mkdir -m 0711 (no -p) on session dir and 0700 on root-exec.
            sess_mkdir_idx = next(i for i, c in enumerate(flat) if f"mkdir -m 0711 -- {test_dir}" in c)
            self.assertIn("su -c", flat[sess_mkdir_idx])
            self.assertNotIn("-p", flat[sess_mkdir_idx])
            self.assertTrue(any(f"mkdir -m 0700 -- {root_exec}" in c for c in flat), flat)
            # 3. Binaries streamed via base64 -d into root_exec BEFORE first sha256sum and BEFORE execution.
            stream_idxs = [i for i, c in enumerate(flat) if "base64 -d" in c]
            self.assertEqual(len(stream_idxs), 2, flat)
            for si in stream_idxs:
                self.assertIn(root_exec, flat[si])
            first_sha_idx = next(i for i, c in enumerate(flat) if "sha256sum" in c)
            first_bench_idx = next(i for i, c in enumerate(flat) if f"./{cap.BENCH}" in c)
            self.assertLess(max(stream_idxs), first_sha_idx)
            self.assertLess(first_sha_idx, first_bench_idx)
            # 4. Every privileged su bench/unit/inotifyd command runs ONLY from root_exec, never shell_exec or shell_tmp.
            su_execs = [c for c in flat if "su -c" in c and (f"./{cap.BENCH}" in c or f"./{cap.UNIT}" in c or "inotifyd" in c)]
            self.assertTrue(len(su_execs) >= 13, su_execs)
            for c in su_execs:
                self.assertIn(root_exec, c)
                self.assertNotIn(shell_exec, c)
                self.assertNotIn(shell_tmp, c)
            # 4b. Unprivileged shell runs execute from root-owned 0755 shell_exec (with 0700 shell_tmp as TMPDIR).
            shell_execs = [c for c in flat if "su -c" not in c and (f"./{cap.BENCH}" in c or f"./{cap.UNIT}" in c)]
            self.assertTrue(len(shell_execs) >= 4, shell_execs)
            for c in shell_execs:
                self.assertIn(shell_exec, c)
                self.assertNotIn(root_exec, c)
            self.assertTrue(any(f"TMPDIR={shell_tmp} " in c for c in shell_execs), shell_execs)
            setup = next(c for c in flat if f"mkdir -m 0755 -- {shell_exec}" in c and "chcon -h" in c)
            self.assertNotIn("chcon -R", setup)
            tmp_root_own = f"chown 0:0 {shell_tmp}"
            tmp_chcon = f"chcon -h u:object_r:shell_data_file:s0 {shell_tmp}"
            tmp_chown = f"chown shell:shell {shell_tmp}"
            self.assertLess(setup.index(tmp_root_own), setup.index(tmp_chcon))
            self.assertLess(setup.index(tmp_chcon), setup.index(tmp_chown))
            for path in (shell_exec, f"{shell_exec}/{cap.BENCH}", f"{shell_exec}/{cap.UNIT}"):
                self.assertIn(f"chcon -h u:object_r:shell_data_file:s0 {path}", setup)
            self.assertNotIn(f"chown shell:shell {shell_exec}", setup)
            watched = [c for c in flat if "inotifyd" in c and f"./{cap.BENCH}" in c]
            self.assertGreaterEqual(len(watched), 4, watched)
            for c in watched:
                self.assertIn("iif-watch.err", c)
                self.assertNotIn("iif-watch.txt 2>/dev/null", c)
                self.assertIn("2> ", c.split("inotifyd", 1)[1].split("&", 1)[0])
                bench_at = c.index(f"./{cap.BENCH}")
                first_alive = c.index("kill -0")
                second_alive = c.index("kill -0", first_alive + 1)
                kill_at = c.rindex("kill ")
                self.assertLess(first_alive, bench_at)
                self.assertLess(bench_at, second_alive)
                self.assertLess(second_alive, kill_at)
                self.assertIn("watcher_active: false", c)
                self.assertIn("sleep 0.1", c)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            for run in sess["runs"]:
                if run.get("iif_dev_open_watch_expect") in ("zero", "nonzero"):
                    self.assertIs(run.get("watcher_active"), True, run["file"])
            # 4c. The root unit-test invocation MUST explicitly set TMPDIR=<root_exec>.
            root_unit_execs = [c for c in flat if "su -c" in c and f"./{cap.UNIT}" in c]
            self.assertEqual(len(root_unit_execs), 1, root_unit_execs)
            self.assertIn(f"TMPDIR={root_exec} ", root_unit_execs[0])
            self.assertIn("unset LD_LIBRARY_PATH", root_unit_execs[0])
            # 5. Session dir cleaned up, and session.json contains zero forbidden device-tmp prefix.
            self.assertTrue(any(f"rm -rf -- {test_dir}" in c for c in flat), flat)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess_text = f.read()
            self.assertNotIn(cap.DEVICE_TMP_ROOT + "/", sess_text)
            # 6. Tampered binary hash on device aborts BEFORE running the bench.
            rc_tamper, out_tamper, calls_tamper, _ = self._run_capture_mocked(tamper_sha_after_n=1)
            self.assertEqual(rc_tamper, 1)
            self.assertFalse(os.path.exists(os.path.join(out_tamper, "session.json")))
            self.assertFalse(any(f"./{cap.BENCH}" in " ".join(c) for c in calls_tamper))

        def test_sweep_requires_nnapi_edgetpu_and_kernel_iif(self) -> None:
            # Verify capture RUNS explicitly pin --tpu-backend nnapi on smoke and the main L=12 sweep.
            by_file = {f: args for f, _u, args, _w, _wa in cap.RUNS}
            for fname in ("smoke-L4-T8-d512.json", "bench-L12-T64-d512.json",
                          "bench-L12-T64-d1024.json", "bench-L12-T64-d2048.json"):
                self.assertTrue(rec._has_cli_flag_value(by_file[fname], "--tpu-backend", "nnapi"), fname)
            with open(os.path.join(proof_dir, "bench-L12-T64-d512.json"), encoding="utf-8") as f:
                orig = json.load(f)
            mutations = [
                ("cpu backend", lambda d: d.update({"tpu_backend": "cpu"}), "tpu_backend='nnapi'"),
                ("auto requested", lambda d: d.update({"tpu_backend_requested": "auto"}), "tpu_backend_requested='nnapi'"),
                ("non-edgetpu device", lambda d: d["nnapi"].update({"device": "nnapi-reference"}), "google-edgetpu"),
                ("low feature level", lambda d: d["nnapi"].update({"device_feature_level": 29}), "device_feature_level"),
                ("dmabuf shared_mem", lambda d: d["nnapi"].update({"shared_mem": "dmabuf_fd"}), "ahb_blob_gpu_data_buffer"),
                ("no bridge_dma", lambda d: d["iif"].update({"bridge_dma_ok": False}), "bridge_dma_ok=true"),
                ("zero iif fences", lambda d: next(a for a in d["arms"] if a["arm"] == "r_iif").update({"iif_fences_per_tok": 0.0}),
                 "iif_fences_per_tok > 0"),
                ("unfenced fallback", lambda d: next(a for a in d["arms"] if a["arm"] == "r_iif").update({"nnapi_unfenced_hops_per_tok": 1.0}),
                 "nnapi_unfenced_hops_per_tok == 0"),
            ]
            for label, mutate, needle in mutations:
                mut = json.loads(json.dumps(orig))
                mut["tpu_backend_requested"] = "nnapi"
                mut["nnapi"]["device_feature_level"] = 1000008
                mutate(mut)
                rc, _, _, summary = self._run_capture_mocked(
                    run_stdout_overrides={"bench-L12-T64-d512.json": (json.dumps(mut) + "\n").encode()},
                )
                self.assertEqual(rc, 1, (label, summary))
                self.assertFalse(summary["published"], label)
                self.assertTrue(any(needle in e for e in summary.get("validation_errors", [])),
                                (label, needle, summary.get("validation_errors")))

        def test_staged_capture_rejects_invalid_proof_outcomes_before_publish(self) -> None:
            prev = {
                "session.json": b'{"previous": true}\n',
                "neg-nobridge-require-iif-L4-T8-d512.json": b'{"old_neg": 1}\n',
                "PROOF.md": b"# existing proof\n",
            }
            # 1. Negative run exits with expected code 1, but reports requirement_met=true -> must NOT publish!
            with open(os.path.join(proof_dir, "neg-nobridge-require-iif-L4-T8-d512.json"), encoding="utf-8") as f:
                bad_neg = json.load(f)
            bad_neg["iif"]["requirement_met"] = True
            rc, out_dir, _, summary = self._run_capture_mocked(
                prepopulate_out=prev,
                run_stdout_overrides={"neg-nobridge-require-iif-L4-T8-d512.json": (json.dumps(bad_neg) + "\n").encode()},
            )
            self.assertEqual(rc, 1)
            self.assertFalse(summary["published"])
            self.assertTrue(any("require-iif gate not the failure cause" in e for e in summary.get("validation_errors", [])), summary)
            for fn, expected_bytes in prev.items():
                with open(os.path.join(out_dir, fn), "rb") as f:
                    self.assertEqual(f.read(), expected_bytes, fn)
            # 2. IIF watch positive control sees 0 events -> must NOT publish!
            rc2, out_dir2, _, summary2 = self._run_capture_mocked(
                prepopulate_out=prev,
                watch_event_overrides={"iif-probe-only.json": b""},
            )
            self.assertEqual(rc2, 1)
            self.assertFalse(summary2["published"])
            self.assertTrue(any("open watch positive control" in e for e in summary2.get("validation_errors", [])), summary2)
            for fn, expected_bytes in prev.items():
                with open(os.path.join(out_dir2, fn), "rb") as f:
                    self.assertEqual(f.read(), expected_bytes, fn)
            # 3. Positive run exits 0 but reports pass=false -> must NOT publish!
            with open(os.path.join(proof_dir, "smoke-L4-T8-d512.json"), encoding="utf-8") as f:
                bad_smoke = json.load(f)
            bad_smoke["pass"] = False
            rc3, out_dir3, _, summary3 = self._run_capture_mocked(
                prepopulate_out=prev,
                run_stdout_overrides={"smoke-L4-T8-d512.json": (json.dumps(bad_smoke) + "\n").encode()},
            )
            self.assertEqual(rc3, 1)
            self.assertFalse(summary3["published"])
            for fn, expected_bytes in prev.items():
                with open(os.path.join(out_dir3, fn), "rb") as f:
                    self.assertEqual(f.read(), expected_bytes, fn)
            # 4. Sweep passes with iif.requirement_met=true, but host_staged was skipped (isolated staging unavailable)
            #    -> validate_staged_capture() must reject BEFORE publishing and preserve previous --out!
            with open(os.path.join(proof_dir, "bench-L12-T64-d512.json"), encoding="utf-8") as f:
                orig_sweep = json.load(f)
            skipped_sweep = json.loads(json.dumps(orig_sweep))
            skipped_sweep["arms"][0] = {
                "arm": "host_staged",
                "ran": False,
                "pass": True,
                "skip_reason": "isolated_staging_unavailable",
            }
            rc4, out_dir4, _, summary4 = self._run_capture_mocked(
                prepopulate_out=prev,
                run_stdout_overrides={"bench-L12-T64-d512.json": (json.dumps(skipped_sweep) + "\n").encode()},
            )
            self.assertEqual(rc4, 1, summary4)
            self.assertFalse(summary4["published"])
            self.assertTrue(summary4.get("validation_errors"), summary4)
            self.assertTrue(rec.validate_staged_capture(summary4["staging_dir"]), summary4)
            for fn, expected_bytes in prev.items():
                with open(os.path.join(out_dir4, fn), "rb") as f:
                    self.assertEqual(f.read(), expected_bytes, fn)
            # 5. Sweep passes with all arms ran, but host_staged VSYS energy is null or 0 (ODPM unavailable)
            #    -> validate_staged_capture() must reject BEFORE publishing and preserve previous --out!
            for bad_vsys in (None, 0.0):
                null_vsys_sweep = json.loads(json.dumps(orig_sweep))
                null_vsys_sweep["arms"][0]["j_per_tok_vsys"] = bad_vsys
                rc5, out_dir5, _, summary5 = self._run_capture_mocked(
                    prepopulate_out=prev,
                    run_stdout_overrides={"bench-L12-T64-d512.json": (json.dumps(null_vsys_sweep) + "\n").encode()},
                )
                self.assertEqual(rc5, 1, (bad_vsys, summary5))
                self.assertFalse(summary5["published"])
                self.assertTrue(any("j_per_tok_vsys" in e or "render failed" in e
                                    for e in summary5.get("validation_errors", [])), summary5)
                self.assertTrue(rec.validate_staged_capture(summary5["staging_dir"]), summary5)
                for fn, expected_bytes in prev.items():
                    with open(os.path.join(out_dir5, fn), "rb") as f:
                        self.assertEqual(f.read(), expected_bytes, fn)

        def test_device_log_failures_fail_health_capture(self) -> None:
            test_dir = posixpath.join(cap.ROOT_EXEC_PARENT, "fs59test")
            # Device.text() itself must raise on non-zero exit rather than returning empty text.
            dev = cap.Device("FAKE", test_dir)
            with mock.patch.object(cap.subprocess, "run",
                                   return_value=subprocess.CompletedProcess(["adb"], 1, b"", b"permission denied")):
                with self.assertRaises(RuntimeError):
                    dev.text("dmesg", "root")
            for dmesg_rcs, crash_rcs, date_rc, expect_rm in (
                ((1, 0), (0, 0), 0, False),
                ((0, 0), (1, 0), 0, False),
                ((0, 0), (0, 0), 1, False),
                ((0, 1), (0, 0), 0, True),
                ((0, 0), (0, 1), 0, True),
            ):
                rc, out_dir, calls, _ = self._run_capture_mocked(
                    dmesg_rcs=dmesg_rcs, crash_rcs=crash_rcs, date_rc=date_rc)
                self.assertEqual(rc, 1, (dmesg_rcs, crash_rcs, date_rc))
                self.assertFalse(os.path.exists(os.path.join(out_dir, "session.json")))
                flat = [" ".join(c) for c in calls]
                self.assertEqual(any(f"rm -rf -- {test_dir}" in c for c in flat), expect_rm)

        def test_staged_capture_preserves_previous_outputs_until_overall_ok(self) -> None:
            prev = {
                "session.json": b'{"previous": true}\n',
                "smoke-L4-T8-d512.json": b'{"old_smoke": 1}\n',
                "unit-test-device.txt": b"old unit transcript\n",
                "PROOF.md": b"# existing proof\n",
            }
            # 1. Failed capture (health gate failure) leaves pre-existing out_dir untouched and retains staging dir.
            rc, out_dir, _, summary = self._run_capture_mocked(
                dmesg_after_extra=b"[2.0] edgetpu: fault on dma-buf\n", prepopulate_out=prev)
            self.assertEqual(rc, 1)
            self.assertFalse(summary["published"])
            stage_dir = summary["staging_dir"]
            self.assertTrue(stage_dir and os.path.isdir(stage_dir))
            self.assertTrue(os.path.isfile(os.path.join(stage_dir, "session.json")))
            self.assertTrue(os.path.isfile(os.path.join(stage_dir, "smoke-L4-T8-d512.json")))
            for fn, expected_bytes in prev.items():
                with open(os.path.join(out_dir, fn), "rb") as f:
                    self.assertEqual(f.read(), expected_bytes, fn)
            # 2. Mid-session RuntimeError (after runs wrote staged outputs) ALSO leaves out_dir untouched.
            rc, out_dir, _, _ = self._run_capture_mocked(dmesg_rcs=(0, 1), prepopulate_out=prev)
            self.assertEqual(rc, 1)
            for fn, expected_bytes in prev.items():
                with open(os.path.join(out_dir, fn), "rb") as f:
                    self.assertEqual(f.read(), expected_bytes, fn)
            # 3. Successful capture atomically publishes into out_dir, preserves PROOF.md, and cleans staging.
            rc, out_dir, _, summary = self._run_capture_mocked(prepopulate_out=prev)
            self.assertEqual(rc, 0)
            self.assertTrue(summary["published"])
            self.assertIsNone(summary["staging_dir"])
            with open(os.path.join(out_dir, "PROOF.md"), "rb") as f:
                self.assertEqual(f.read(), prev["PROOF.md"])
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertTrue(sess["overall_ok"])
            parent_entries = os.listdir(os.path.dirname(out_dir))
            self.assertFalse(any(".staging-" in n or ".backup-" in n for n in parent_entries), parent_entries)
            # 4. --staging-dir inside --out is rejected (exit 2).
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            with self.assertRaises(ValueError):
                cap.create_staging_dir(os.path.join(td, "out"), os.path.join(td, "out", "sub"))

        def test_unit_test_exit_codes_checked_in_capture(self) -> None:
            # Positive baseline
            rc, out_dir, _, summary = self._run_capture_mocked()
            self.assertEqual(rc, 0)
            self.assertTrue(summary["published"])
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertTrue(sess["overall_ok"])
            self.assertEqual([u["exit_code"] for u in sess["unit_test_runs"]], [0, 0, 0])
            # Any unit test exiting non-zero must fail capture and record the exit code in retained staging.
            rc, out_dir, _, summary = self._run_capture_mocked(unit_outcomes=(
                (0, "test_token_loop_riif: all checks passed\n"),
                (1, "test_token_loop_riif: 1 failure(s)\n"),
                (0, "test_token_loop_riif: all checks passed\n"),
            ))
            self.assertEqual(rc, 1)
            self.assertFalse(os.path.exists(os.path.join(out_dir, "session.json")))
            with open(os.path.join(summary["staging_dir"], "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertFalse(sess["overall_ok"])
            self.assertEqual([u["exit_code"] for u in sess["unit_test_runs"]], [0, 1, 0])

        def test_health_gate_fails_capture_on_faults_crashes_or_hal_restart(self) -> None:
            rc, out_dir, calls, _ = self._run_capture_mocked(hal_pids=("9820 9829",) * 4)
            self.assertEqual(rc, 0)
            with open(os.path.join(out_dir, "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertEqual(sess["health_gate"],
                             {"new_kernel_faults": 0, "new_crash_entries": 0, "hal_pids_unchanged": True})
            self.assertEqual(sess["crash_buffer"]["cursor_mode"], "logcat_T")
            self.assertEqual(sess["crash_buffer"]["start_timestamp"], "12-03 18:02:00.123")
            self.assertEqual(sess["hal_pid_exit_codes"],
                             {"before": 0, "before_dmabuf_guard": 0, "after_dmabuf_guard": 0, "end": 0})
            flat = [" ".join(c) for c in calls]
            self.assertTrue(any("logcat -b crash -T '12-03 18:02:00.123' -d" in c for c in flat), flat)
            # Kernel fault fails capture.
            rc, _, _, summary = self._run_capture_mocked(dmesg_after_extra=b"[2.0] edgetpu: fault on dma-buf\n")
            self.assertEqual(rc, 1)
            with open(os.path.join(summary["staging_dir"], "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertGreater(sess["health_gate"]["new_kernel_faults"], 0)
            self.assertFalse(sess["overall_ok"])
            # Crash entry detected even when crash buffer rolled over (cursor-based logcat -T, header stripped).
            rc, _, _, summary = self._run_capture_mocked(
                crash_before_body=b"--------- beginning of crash\n",
                crash_after_extra=b"12-03 18:02:05.456 9999 9999 F DEBUG : Fatal signal 11\n")
            self.assertEqual(rc, 1)
            with open(os.path.join(summary["staging_dir"], "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertEqual(sess["health_gate"]["new_crash_entries"], 1)
            self.assertEqual(sess["crash_buffer"]["new_lines"], 1)
            self.assertFalse(sess["overall_ok"])
            # HAL restart fails capture.
            rc, _, _, summary = self._run_capture_mocked(hal_pids=("111", "111", "111", "222"))
            self.assertEqual(rc, 1)
            with open(os.path.join(summary["staging_dir"], "session.json"), encoding="utf-8") as f:
                sess = json.load(f)
            self.assertFalse(sess["health_gate"]["hal_pids_unchanged"])
            self.assertFalse(sess["overall_ok"])
            # Empty HAL PIDs ("" == ""), invalid PIDs ("0", "abc"), or non-zero pidof rc MUST NEVER pass!
            for bad_pids, bad_rcs in (
                (("", "", "", ""), (0, 0, 0, 0)),
                (("", "", "", ""), (1, 1, 1, 1)),
                (("0", "0", "0", "0"), (0, 0, 0, 0)),
                (("abc", "abc", "abc", "abc"), (0, 0, 0, 0)),
                (("1234", "1234", "1234", "1234"), (0, 0, 1, 0)),
            ):
                rc, _, _, summary = self._run_capture_mocked(hal_pids=bad_pids, hal_rcs=bad_rcs)
                self.assertEqual(rc, 1, (bad_pids, bad_rcs))
                with open(os.path.join(summary["staging_dir"], "session.json"), encoding="utf-8") as f:
                    sess = json.load(f)
                self.assertFalse(sess["health_gate"]["hal_pids_unchanged"], (bad_pids, bad_rcs))
                self.assertFalse(sess["overall_ok"], (bad_pids, bad_rcs))

        def test_receipt_rejects_invalid_hal_pids_and_non_cursor_crash_buffer(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            pdir = os.path.join(td, "proof")
            shutil.copytree(proof_dir, pdir)
            sess_p = os.path.join(pdir, "session.json")
            with open(sess_p, encoding="utf-8") as f:
                orig = json.load(f)
            # Ensure empty HAL pids, non-zero HAL exit code, and missing logcat_T cursor are each rejected.
            for mutate, needle in (
                (lambda s: s["hal_pids"].update({k: "" for k in rec.HAL_SNAPSHOT_KEYS}), "numeric PID"),
                (lambda s: s["hal_pid_exit_codes"].update({"end": 1}), "hal_pid_exit_codes"),
                (lambda s: s["crash_buffer"].update({"cursor_mode": "line_count"}), "logcat_T"),
                (lambda s: s["crash_buffer"].update({"start_timestamp": "bad-ts"}), "start_timestamp"),
            ):
                sdoc = json.loads(json.dumps(orig))
                sdoc.setdefault("hal_pid_exit_codes", {k: 0 for k in rec.HAL_SNAPSHOT_KEYS})
                sdoc["crash_buffer"].setdefault("cursor_mode", "logcat_T")
                sdoc["crash_buffer"].setdefault("start_timestamp", "12-03 18:02:00.123")
                mutate(sdoc)
                with open(sess_p, "w", encoding="utf-8") as f:
                    json.dump(sdoc, f)
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    self.assertEqual(rec.cmd_check(pdir), 1, needle)
                self.assertIn(needle, err.getvalue())

        def test_arm64_matrix_verification_checks_cache_distinct_dirs_and_build(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            repo_dir = os.path.join(td, "repo")
            ndk_dir = os.path.join(td, "ndk", "27.3.13750724")
            os.makedirs(repo_dir)
            os.makedirs(ndk_dir)
            elf_a64 = b"\x7fELF\x02\x01\x01" + b"\x00" * 11 + (183).to_bytes(2, "little")

            def mk_build(name: str, with_ob: bool, abi: str = "arm64-v8a", bench_tag: bytes = b"A",
                         elf_hdr: bytes = elf_a64) -> str:
                bdir = os.path.join(td, name)
                os.makedirs(bdir, exist_ok=True)
                lines = [
                    f"CMAKE_HOME_DIRECTORY:INTERNAL={repo_dir}",
                    "CMAKE_SYSTEM_NAME:STRING=Android",
                    f"ANDROID_ABI:STRING={abi}",
                    f"ANDROID_NDK:PATH={ndk_dir}",
                    f"CMAKE_TOOLCHAIN_FILE:FILEPATH={ndk_dir}/build/cmake/android.toolchain.cmake",
                ]
                if with_ob:
                    lines.extend([
                        f"FREESCHED_OPENBUENOS_DIR:PATH={td}/ob",
                        f"_FREESCHED_OB_INCLUDE:PATH={td}/ob/include",
                        f"_FREESCHED_OB_LIB:FILEPATH={td}/ob/libopenbuenos.a",
                    ])
                with open(os.path.join(bdir, "CMakeCache.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                with open(os.path.join(bdir, "volcanic_tpu_token_loop_bench"), "wb") as f:
                    f.write(elf_hdr + bench_tag)
                with open(os.path.join(bdir, "test_token_loop_riif"), "wb") as f:
                    f.write(elf_hdr + b"unit-" + bench_tag)
                return bdir

            ob_dir = mk_build("a64-ob", True, bench_tag=b"with-ob")
            noob_dir = mk_build("a64-noob", False, bench_tag=b"without-ob")
            with mock.patch.object(rec, "_run", return_value=(0, "ok")):
                # 1. Valid distinct dirs with opposite libopenbuenos settings PASS.
                rows = rec.verify_arm64_matrix(ob_dir, noob_dir, ndk_dir, repo_dir)
                self.assertTrue(all(r.startswith("PASS:") for _, r in rows), rows)
                # 2. Passing the same dir for both MUST FAIL.
                rows = rec.verify_arm64_matrix(ob_dir, ob_dir, ndk_dir, repo_dir)
                self.assertTrue(all(r.startswith("FAIL:") for _, r in rows), rows)
                # 3. Swapped dirs (wrong libopenbuenos config in each) MUST FAIL.
                rows = rec.verify_arm64_matrix(noob_dir, ob_dir, ndk_dir, repo_dir)
                self.assertTrue(all(r.startswith("FAIL:") for _, r in rows), rows)
                # 4. Identical bench SHA-256 across with/without MUST FAIL.
                same_noob = mk_build("a64-noob-same", False, bench_tag=b"with-ob")
                rows = rec.verify_arm64_matrix(ob_dir, same_noob, ndk_dir, repo_dir)
                self.assertTrue(all(r.startswith("FAIL:") for _, r in rows), rows)
                # 5. Wrong ABI or non-ELF64-AArch64 binary MUST FAIL.
                bad_abi = mk_build("a64-x86", False, abi="x86_64", bench_tag=b"x86")
                rows = rec.verify_arm64_matrix(ob_dir, bad_abi, ndk_dir, repo_dir)
                self.assertTrue(rows[1][1].startswith("FAIL:"), rows)
                bad_elf = mk_build("a64-badelf", False, bench_tag=b"notelf", elf_hdr=b"not-an-elf-binary-xx")
                rows = rec.verify_arm64_matrix(ob_dir, bad_elf, ndk_dir, repo_dir)
                self.assertTrue(rows[1][1].startswith("FAIL:"), rows)
            # 6. Failing cmake --build MUST FAIL.
            with mock.patch.object(rec, "_run", return_value=(1, "compile error")):
                rows = rec.verify_arm64_matrix(ob_dir, noob_dir, ndk_dir, repo_dir)
                self.assertTrue(all(r.startswith("FAIL:") for _, r in rows), rows)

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

        def test_archived_failure_without_json_is_preserved(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            pdir = os.path.join(td, "proof")
            shutil.copytree(proof_dir, pdir)
            arch = os.path.join(pdir, "observed-failures", "session-crash-nojson")
            os.makedirs(arch)
            empty_bytes = b""
            partial_bytes = b'{"pass":false,"arms":['
            empty_sha = hashlib.sha256(empty_bytes).hexdigest()
            partial_sha = hashlib.sha256(partial_bytes).hexdigest()
            with open(os.path.join(arch, "bench-L12-T64-d512.json"), "wb") as f:
                f.write(empty_bytes)
            with open(os.path.join(arch, "bench-L12-T64-d1024.json"), "wb") as f:
                f.write(partial_bytes)
            bsha = "a" * 64
            sess = {
                "started_utc": "2026-12-03T10:00:00Z",
                "binary": {
                    "bench_sha256_host": bsha,
                    "bench_sha256_device": bsha,
                    "bench_sha256_device_at_end": bsha,
                },
                "runs": [
                    {
                        "file": "bench-L12-T64-d512.json",
                        "uid": "root",
                        "args": ["--live", "--d", "512", "--json"],
                        "exit_code": -11,
                        "expected_exit_code": 0,
                        "binary_sha256": bsha,
                        "stdout_sha256": empty_sha,
                    },
                    {
                        "file": "bench-L12-T64-d1024.json",
                        "uid": "root",
                        "args": ["--live", "--d", "1024", "--json"],
                        "exit_code": 139,
                        "expected_exit_code": 0,
                        "binary_sha256": bsha,
                        "stdout_sha256": partial_sha,
                    },
                ],
            }
            with open(os.path.join(arch, "session.json"), "w", encoding="utf-8") as f:
                json.dump(sess, f)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(rec.cmd_write(pdir), 0, err.getvalue())
                self.assertEqual(rec.cmd_check(pdir), 0, err.getvalue())
            with open(os.path.join(pdir, "receipt.json"), encoding="utf-8") as f:
                receipt = json.load(f)
            crashes = [x for x in receipt["observed_failures"] if x["dir"] == "observed-failures/session-crash-nojson"]
            self.assertEqual(len(crashes), 2, crashes)
            by_file = {x["file"]: x for x in crashes}
            self.assertIs(by_file["bench-L12-T64-d512.json"]["json_parsed"], False)
            self.assertEqual(by_file["bench-L12-T64-d512.json"]["exit_code"], -11)
            self.assertEqual(by_file["bench-L12-T64-d512.json"]["stdout_bytes"], 0)
            self.assertTrue(by_file["bench-L12-T64-d512.json"]["json_parse_error"])
            self.assertIs(by_file["bench-L12-T64-d1024.json"]["json_parsed"], False)
            self.assertEqual(by_file["bench-L12-T64-d1024.json"]["exit_code"], 139)
            self.assertEqual(by_file["bench-L12-T64-d1024.json"]["stdout_bytes"], len(partial_bytes))
            self.assertTrue(by_file["bench-L12-T64-d1024.json"]["json_parse_error"])
            # Tampering with the raw non-JSON crash file must still fail SHA-256 verification.
            with open(os.path.join(arch, "bench-L12-T64-d512.json"), "wb") as f:
                f.write(b"tampered")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(rec.cmd_check(pdir), 1)

        def test_asan_ubsan_verification_rejects_uninstrumented_builds(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            repo_dir = os.path.join(td, "repo")
            os.makedirs(repo_dir)

            def mk_build(name: str, cxx_flags: str, linker_flags: str = "", create_bins: bool = True,
                         flags_make_cxx: str | None = None) -> str:
                bdir = os.path.join(td, name)
                os.makedirs(bdir, exist_ok=True)
                lines = [
                    f"CMAKE_HOME_DIRECTORY:INTERNAL={repo_dir}",
                    "CMAKE_BUILD_TYPE:STRING=Debug",
                    f"CMAKE_CXX_FLAGS:STRING={cxx_flags}",
                    f"CMAKE_C_FLAGS:STRING={cxx_flags}",
                    f"CMAKE_EXE_LINKER_FLAGS:STRING={linker_flags}",
                ]
                with open(os.path.join(bdir, "CMakeCache.txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                if create_bins:
                    for tgt in ("volcanic_tpu_token_loop_bench", "test_token_loop_riif"):
                        with open(os.path.join(bdir, tgt), "wb") as f:
                            f.write(b"fake-bin")
                if flags_make_cxx is not None:
                    fdir = os.path.join(bdir, "CMakeFiles", "volcanic_tpu_token_loop_bench.dir")
                    os.makedirs(fdir, exist_ok=True)
                    with open(os.path.join(fdir, "flags.make"), "w", encoding="utf-8") as f:
                        f.write(f"CXX_FLAGS = {flags_make_cxx}\n")
                return bdir

            host_dir = mk_build("host", "-O3")
            uninst_dir = mk_build("uninst", "-O2")
            linker_only_dir = mk_build("linker-only", "-O2", linker_flags="-fsanitize=address,undefined")
            asan_only_dir = mk_build("asan-only", "-fsanitize=address")
            negated_dir = mk_build("negated", "-fsanitize=address,undefined -fno-sanitize=undefined")
            bad_fmake_dir = mk_build("bad-fmake", "-fsanitize=address,undefined", flags_make_cxx="-O2 -g")
            full_dir = mk_build("asan-ubsan", "-fsanitize=address,undefined",
                                flags_make_cxx="-g -fsanitize=address,undefined")

            # 1. Passing --asan-build == --host-build must fail.
            ok, msg = rec.verify_asan_ubsan_build_dir(host_dir, host_dir, repo_dir)
            self.assertFalse(ok)
            self.assertIn("same directory", msg)
            # 2. Uninstrumented build dir must fail on CMakeCache.txt.
            ok, msg = rec.verify_asan_ubsan_build_dir(uninst_dir, host_dir, repo_dir)
            self.assertFalse(ok)
            self.assertIn("missing CXX compile -fsanitize flags", msg)
            # 2b. Linker-only sanitizer flags (without compile flags) MUST be rejected!
            ok, msg = rec.verify_asan_ubsan_build_dir(linker_only_dir, host_dir, repo_dir)
            self.assertFalse(ok)
            self.assertIn("missing CXX compile -fsanitize flags", msg)
            # 3. ASan-only or negated compile flags must fail.
            ok, msg = rec.verify_asan_ubsan_build_dir(asan_only_dir, host_dir, repo_dir)
            self.assertFalse(ok)
            self.assertIn("undefined", msg)
            ok, msg = rec.verify_asan_ubsan_build_dir(negated_dir, host_dir, repo_dir)
            self.assertFalse(ok)
            self.assertIn("undefined", msg)
            # 3b. flags.make without compile sanitizer flags must fail even if CMakeCache has them.
            ok, msg = rec.verify_asan_ubsan_build_dir(bad_fmake_dir, host_dir, repo_dir)
            self.assertFalse(ok)
            self.assertIn("flags.make", msg)
            # 4. Cache claims ASan+UBSan, but binary symbols lack instrumentation -> must fail.
            with mock.patch.object(rec.shutil, "which", side_effect=lambda x: "/usr/bin/nm" if x == "nm" else None):
                with mock.patch.object(rec, "_run", return_value=(0, "U _malloc\nU _free\n")):
                    ok, msg = rec.verify_asan_ubsan_build_dir(full_dir, host_dir, repo_dir)
                    self.assertFalse(ok)
                    self.assertIn("lacks sanitizer instrumentation", msg)
                # 4b. Linked runtime names / bare __asan_init WITHOUT __asan_report_ + __ubsan_handle_ MUST FAIL!
                with mock.patch.object(rec, "_run",
                                       return_value=(0, "U ___asan_init\nlibclang_rt.asan\nlibclang_rt.ubsan\n")):
                    ok, msg = rec.verify_asan_ubsan_build_dir(full_dir, host_dir, repo_dir)
                    self.assertFalse(ok)
                    self.assertIn("asan_report=False", msg)
                # 5. Binary has ASan report only (missing UBSan handler) -> must fail.
                with mock.patch.object(rec, "_run", return_value=(0, "U ___asan_report_load4\n")):
                    ok, msg = rec.verify_asan_ubsan_build_dir(full_dir, host_dir, repo_dir)
                    self.assertFalse(ok)
                    self.assertIn("ubsan_handle=False", msg)
                # 6. Binary has BOTH __asan_report_ and __ubsan_handle_ call symbols -> must PASS.
                with mock.patch.object(rec, "_run",
                                       return_value=(0, "U ___asan_report_load4\nU ___ubsan_handle_add_overflow\n")):
                    ok, msg = rec.verify_asan_ubsan_build_dir(full_dir, host_dir, repo_dir)
                    self.assertTrue(ok, msg)
                calls: list[list[str]] = []

                def _record(cmd, cwd=None, env=None):
                    calls.append(list(cmd))
                    if cmd and cmd[0] == "cmake":
                        return 0, "built"
                    return 0, "U __asan_report_load4\nU __ubsan_handle_add_overflow\n"

                with mock.patch.object(rec, "_run", side_effect=_record):
                    ok, msg = rec.verify_asan_ubsan_build_dir(full_dir, host_dir, repo_dir)
                    self.assertTrue(ok, msg)
                build_i = next(i for i, c in enumerate(calls) if c[:2] == ["cmake", "--build"])
                sym_i = next(i for i, c in enumerate(calls) if c and c[0] == "nm")
                self.assertLess(build_i, sym_i)

        def test_validate_capture_rejects_mismatched_d_model_and_dead_watcher(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            pdir = os.path.join(td, "proof")
            shutil.copytree(proof_dir, pdir)
            raw_p = os.path.join(pdir, "bench-L12-T64-d512.json")
            with open(raw_p, encoding="utf-8") as f:
                doc = json.load(f)
            doc["d_model"] = 256
            with open(raw_p, "w", encoding="utf-8") as f:
                json.dump(doc, f)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(rec.cmd_check(pdir), 1)
            self.assertIn("reported d_model=256", err.getvalue())

            shutil.rmtree(pdir)
            shutil.copytree(proof_dir, pdir)
            sess_p = os.path.join(pdir, "session.json")
            with open(sess_p, encoding="utf-8") as f:
                sess = json.load(f)
            for run in sess["runs"]:
                if run.get("iif_dev_open_watch_expect") in ("zero", "nonzero"):
                    run["watcher_active"] = run["file"] != "mock-root-L4-T8-d512.json"
            with open(sess_p, "w", encoding="utf-8") as f:
                json.dump(sess, f)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(rec.cmd_check(pdir), 1)
            self.assertIn("mock-root-L4-T8-d512.json: watcher_active must be true", err.getvalue())

        def test_host_verify_rebuilds_release_tree_before_ctest(self) -> None:
            td = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, td, True)
            repo = os.path.dirname(os.path.dirname(os.path.abspath(rec.__file__)))
            host = os.path.join(td, "host")
            os.makedirs(host)
            with open(os.path.join(host, "CMakeCache.txt"), "w", encoding="utf-8") as f:
                f.write(f"CMAKE_HOME_DIRECTORY:INTERNAL={repo}\nCMAKE_BUILD_TYPE:STRING=Debug\n")
            ok, msg = rec.prepare_host_build(host, repo)
            self.assertFalse(ok)
            self.assertIn("expected 'Release'", msg)
            with open(os.path.join(host, "CMakeCache.txt"), "w", encoding="utf-8") as f:
                f.write("CMAKE_HOME_DIRECTORY:INTERNAL=/not/this/repo\nCMAKE_BUILD_TYPE:STRING=Release\n")
            ok, msg = rec.prepare_host_build(host, repo)
            self.assertFalse(ok)
            self.assertIn("CMAKE_HOME_DIRECTORY", msg)
            with open(os.path.join(host, "CMakeCache.txt"), "w", encoding="utf-8") as f:
                f.write(f"CMAKE_HOME_DIRECTORY:INTERNAL={repo}\nCMAKE_BUILD_TYPE:STRING=Release\n")
            calls: list[list[str]] = []

            def _record(cmd, cwd=None, env=None):
                calls.append(list(cmd))
                if cmd and cmd[0] == "ctest":
                    return 0, "100% tests passed out of 1\n"
                return 0, "built"

            proof = os.path.join(td, "proof")
            os.makedirs(proof)
            ns = rec.argparse.Namespace(host_build=host, asan_build=None, a64_ob=os.path.join(td, "missing-ob"),
                                    a64_noob=os.path.join(td, "missing-noob"), ndk=os.path.join(td, "missing-ndk"),
                                    ob_include=os.path.join(td, "ob"), ndk_cxx=None, proof_dir=proof)
            with mock.patch.object(rec, "_run", side_effect=_record):
                self.assertEqual(rec.cmd_host_verify(ns), 1)
            build_i = next(i for i, c in enumerate(calls) if c[:2] == ["cmake", "--build"] and c[2] == host)
            ctest_i = next(i for i, c in enumerate(calls) if c and c[0] == "ctest" and "-E" in c)
            self.assertLess(build_i, ctest_i)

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
