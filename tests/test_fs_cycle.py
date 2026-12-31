#!/usr/bin/env python3
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for schemas/freesched_cycle_receipt.v1.json, audit_arm64_sme2.py, and fs_cycle.sh."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
SCHEMA_PATH = REPO_ROOT / "schemas" / "freesched_cycle_receipt.v1.json"

for p in (str(TESTS_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import audit_arm64_sme2  # noqa: E402
from test_android_wedge_schemas import validate_json_schema  # noqa: E402

FS_CYCLE_SH = SCRIPTS_DIR / "fs_cycle.sh"
AUDIT_PY = SCRIPTS_DIR / "audit_arm64_sme2.py"


def _make_receipt_payload(
    *,
    exact_match=True,
    token_digest="a" * 64,
    baseline_digest="a" * 64,
    tg64=20.0,
    pp256=100.0,
    pp512=95.0,
    peak_ram_mib=1024.0,
    thermal_status_pre="NONE",
    thermal_status_post="NONE",
    bat_c_pre=30.0,
    bat_c_post=31.0,
    bat_pct_pre=60,
    bat_pct_post=59,
    fault_status="CLEAN",
    new_faults=0,
    uid_context="adb_shell",
    sleep_seconds=0.0,
):
    return {
        "device_context": {
            "fingerprint": "test-device-arm64",
            "uid_context": uid_context,
            "usb_tethered": True,
            "energy_verified": False,
            "retail_bootloader_claim": True,
        },
        "arm_order": "A",
        "thermal_samples": {
            "pre": {
                "battery_c": bat_c_pre,
                "skin_c": 31.0,
                "battery_pct": bat_pct_pre,
                "thermal_status": thermal_status_pre,
                "governor": "schedutil",
            },
            "post": {
                "battery_c": bat_c_post,
                "skin_c": 32.0,
                "battery_pct": bat_pct_post,
                "thermal_status": thermal_status_post,
                "governor": "schedutil",
            },
        },
        "metrics": {
            "pp256": pp256,
            "pp512": pp512,
            "tg64": tg64,
            "ttft_p50_ms": 120.0,
            "ttft_p95_ms": 140.0,
            "itl_p50_ms": 50.0,
            "itl_p95_ms": 55.0,
            "peak_ram_mib": peak_ram_mib,
            "wall_ms": 3200.0,
        },
        "parity": {
            "exact_match": exact_match,
            "token_digest_sha256": token_digest,
            "baseline_digest_sha256": baseline_digest,
            "divergence_offset": None if exact_match else 12,
        },
        "faults": {
            "status": fault_status,
            "new_faults": new_faults,
        },
        "sleep_seconds": sleep_seconds,
    }


def _write_mock_runner(directory: Path, name: str, payload: dict) -> Path:
    runner_path = directory / f"{name}.py"
    code = (
        "import json, sys, time\n"
        f"data = {payload!r}\n"
        "s = data.pop('sleep_seconds', 0.0)\n"
        "if s > 0:\n"
        "    time.sleep(s)\n"
        "print(json.dumps(data))\n"
    )
    runner_path.write_text(code, encoding="utf-8")
    return runner_path


class TestFsCycleHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    def _run_cycle(self, args, max_cycle_seconds="60"):
        env = dict(os.environ)
        env["MAX_CYCLE_SECONDS"] = str(max_cycle_seconds)
        return subprocess.run(
            ["bash", str(FS_CYCLE_SH), *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def _read_and_validate_receipt(self, out_dir: Path) -> dict:
        receipt_path = out_dir / "receipt.json"
        self.assertTrue(receipt_path.is_file(), f"missing receipt at {receipt_path}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        validate_json_schema(receipt, self.schema)
        return receipt

    def test_max_cycle_seconds_strict_validation(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            for bad_cap in ("0", "0300", "301", "abc", "99999999999999999999", "-5"):
                proc = self._run_cycle(
                    ["--mode", "host-only", "--skip-host-gates", "--out-dir", str(out)],
                    max_cycle_seconds=bad_cap,
                )
                self.assertEqual(proc.returncode, 2, f"expected rc=2 for MAX_CYCLE_SECONDS={bad_cap}")

            for good_cap in ("1", "300"):
                proc = self._run_cycle(
                    ["--mode", "host-only", "--skip-host-gates", "--out-dir", str(out)],
                    max_cycle_seconds=good_cap,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                receipt = self._read_and_validate_receipt(out)
                self.assertEqual(receipt["deadline_seconds"], int(good_cap))

            # 1800 requires --outer-confirm or --mode outer-confirm.
            proc_no_outer = self._run_cycle(
                ["--mode", "host-only", "--skip-host-gates", "--out-dir", str(out)],
                max_cycle_seconds="1800",
            )
            self.assertEqual(proc_no_outer.returncode, 2)

            proc_outer = self._run_cycle(
                ["--mode", "host-only", "--skip-host-gates", "--outer-confirm", "--out-dir", str(out)],
                max_cycle_seconds="1800",
            )
            self.assertEqual(proc_outer.returncode, 0, proc_outer.stderr)
            receipt_outer = self._read_and_validate_receipt(out)
            self.assertEqual(receipt_outer["deadline_seconds"], 1800)

            for bad_outer in ("1801", "01800"):
                proc_bad_outer = self._run_cycle(
                    ["--mode", "host-only", "--skip-host-gates", "--outer-confirm", "--out-dir", str(out)],
                    max_cycle_seconds=bad_outer,
                )
                self.assertEqual(proc_bad_outer.returncode, 2)

    def test_timeout_emits_fallback_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out = td_p / "timeout_out"
            runner = _write_mock_runner(td_p, "sleeper", _make_receipt_payload(sleep_seconds=10.0))
            proc = self._run_cycle(
                ["--mode", "screen", "--skip-host-gates", "--out-dir", str(out), "--runner", f"python3 {runner}"],
                max_cycle_seconds="2",
            )
            self.assertNotEqual(proc.returncode, 0)
            receipt = self._read_and_validate_receipt(out)
            self.assertTrue(receipt["timed_out"])
            self.assertEqual(receipt["disposition"], "aborted")
            self.assertIn("deadline", receipt["failure_reason"])

    def test_baseline_oracle_keep_revert_parity_and_slowdown(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_out = td_p / "baseline"
            base_runner = _write_mock_runner(td_p, "base", _make_receipt_payload(tg64=20.0))
            proc_base = self._run_cycle(
                ["--mode", "screen", "--skip-host-gates", "--out-dir", str(base_out), "--runner", f"python3 {base_runner}"]
            )
            self.assertEqual(proc_base.returncode, 0, proc_base.stderr)
            base_receipt = self._read_and_validate_receipt(base_out)
            self.assertEqual(base_receipt["disposition"], "pass")
            self.assertFalse(base_receipt["device_context"]["retail_bootloader_claim"])
            self.assertFalse(base_receipt["device_context"]["energy_verified"])

            # 1. Injected 1-token parity error -> rejected_parity + non-zero exit.
            par_out = td_p / "parity_err"
            par_runner = _write_mock_runner(
                td_p,
                "par_err",
                _make_receipt_payload(exact_match=False, token_digest="b" * 64, baseline_digest="a" * 64),
            )
            proc_par = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(par_out),
                    "--baseline-receipt", str(base_out / "receipt.json"),
                    "--runner", f"python3 {par_runner}",
                ]
            )
            self.assertNotEqual(proc_par.returncode, 0)
            par_receipt = self._read_and_validate_receipt(par_out)
            self.assertEqual(par_receipt["disposition"], "rejected_parity")

            # 2. Injected 10% slowdown -> rejected_slowdown + non-zero exit.
            slow_out = td_p / "slowdown"
            slow_runner = _write_mock_runner(td_p, "slow", _make_receipt_payload(tg64=18.0))
            proc_slow = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(slow_out),
                    "--baseline-receipt", str(base_out / "receipt.json"),
                    "--runner", f"python3 {slow_runner}",
                ]
            )
            self.assertNotEqual(proc_slow.returncode, 0)
            slow_receipt = self._read_and_validate_receipt(slow_out)
            self.assertEqual(slow_receipt["disposition"], "rejected_slowdown")

            # 3. Guardrail regression on pp256 (>3% slower) -> revert + non-zero exit.
            reg_out = td_p / "pp_regress"
            reg_runner = _write_mock_runner(td_p, "pp_reg", _make_receipt_payload(tg64=22.0, pp256=90.0))
            proc_reg = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(reg_out),
                    "--baseline-receipt", str(base_out / "receipt.json"),
                    "--runner", f"python3 {reg_runner}",
                ]
            )
            self.assertNotEqual(proc_reg.returncode, 0)
            reg_receipt = self._read_and_validate_receipt(reg_out)
            self.assertEqual(reg_receipt["disposition"], "revert")

            # 4. Target beats threshold (> max(3%, 2*noise=6%)) with zero regressions -> keep + exit 0.
            keep_out = td_p / "keep"
            keep_runner = _write_mock_runner(td_p, "keep", _make_receipt_payload(tg64=22.0))
            proc_keep = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(keep_out),
                    "--baseline-receipt", str(base_out / "receipt.json"),
                    "--runner", f"python3 {keep_runner}",
                ]
            )
            self.assertEqual(proc_keep.returncode, 0, proc_keep.stderr)
            keep_receipt = self._read_and_validate_receipt(keep_out)
            self.assertEqual(keep_receipt["disposition"], "keep")

    def test_thermal_and_telemetry_fail_closed_aborts(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cases = [
                ("moderate_thermal", _make_receipt_payload(thermal_status_pre="MODERATE")),
                ("post_moderate_thermal", _make_receipt_payload(thermal_status_post="MODERATE")),
                ("hot_battery_40c", _make_receipt_payload(bat_c_pre=40.0)),
                ("hot_battery_post_40c", _make_receipt_payload(bat_c_post=40.5)),
                ("above_max_bat_c", _make_receipt_payload(bat_c_pre=36.0)),
                ("battery_too_low", _make_receipt_payload(bat_pct_pre=35)),
                ("battery_too_high", _make_receipt_payload(bat_pct_pre=85)),
                ("missing_battery_c", _make_receipt_payload(bat_c_pre=None)),
                ("fault_detected", _make_receipt_payload(fault_status="FAULT", new_faults=1)),
            ]
            for idx, (cname, payload) in enumerate(cases):
                out = td_p / f"case_{idx}_{cname}"
                runner = _write_mock_runner(td_p, cname, payload)
                proc = self._run_cycle(
                    ["--mode", "screen", "--skip-host-gates", "--out-dir", str(out), "--runner", f"python3 {runner}"]
                )
                self.assertNotEqual(proc.returncode, 0, f"{cname} should abort")
                receipt = self._read_and_validate_receipt(out)
                self.assertEqual(receipt["disposition"], "aborted", f"{cname} receipt={receipt}")

            # Paired start battery temperature drift > 1.0 C.
            drift_out = td_p / "drift"
            drift_runner = _write_mock_runner(td_p, "drift", _make_receipt_payload(bat_c_pre=32.5))
            proc_drift = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--paired-start-bat-c", "30.0",
                    "--out-dir", str(drift_out),
                    "--runner", f"python3 {drift_runner}",
                ]
            )
            self.assertNotEqual(proc_drift.returncode, 0)
            self.assertEqual(self._read_and_validate_receipt(drift_out)["disposition"], "aborted")

    def test_self_test_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "selftest_out"
            proc = self._run_cycle(["--mode", "self-test", "--skip-host-gates", "--out-dir", str(out)])
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("self_test: PASS", proc.stdout)
            receipt = self._read_and_validate_receipt(out)
            self.assertEqual(receipt["mode"], "self_test")
            self.assertEqual(receipt["disposition"], "pass")
            self.assertTrue(receipt["self_test_cases"]["all_ok"])
            for case_info in receipt["self_test_cases"]["cases"].values():
                self.assertTrue(case_info["passed"])
                sub_receipt = json.loads(Path(case_info["receipt_path"]).read_text(encoding="utf-8"))
                validate_json_schema(sub_receipt, self.schema)

    def test_fail_closed_regressions(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_out = td_p / "base"
            base_runner = _write_mock_runner(td_p, "base", _make_receipt_payload(tg64=20.0))
            self.assertEqual(
                self._run_cycle(
                    ["--mode", "screen", "--skip-host-gates", "--out-dir", str(base_out), "--runner", f"python3 {base_runner}"]
                ).returncode,
                0,
            )
            base_receipt_path = base_out / "receipt.json"

            marker = td_p / "runner_ran.marker"
            marker_runner = td_p / "marker_runner.py"
            marker_runner.write_text(
                f"import json, pathlib\npathlib.Path({str(marker)!r}).write_text('ran')\n"
                f"print(json.dumps({_make_receipt_payload(tg64=25.0)!r}))\n",
                encoding="utf-8",
            )

            # 1. Missing and corrupt --baseline-receipt must abort without passing.
            for idx, bad_base in enumerate((td_p / "nonexistent.json", td_p / "corrupt_base.json")):
                if bad_base.name == "corrupt_base.json":
                    bad_base.write_text("{not json", encoding="utf-8")
                out = td_p / f"bad_base_{idx}"
                proc = self._run_cycle(
                    [
                        "--mode", "screen", "--skip-host-gates",
                        "--out-dir", str(out),
                        "--baseline-receipt", str(bad_base),
                        "--runner", f"python3 {marker_runner}",
                    ]
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(marker.exists(), "runner must not launch on invalid --baseline-receipt")
                self.assertEqual(self._read_and_validate_receipt(out)["disposition"], "aborted")

            # 2. Malformed --thermal-json must abort before launching runner.
            for idx, bad_therm in enumerate(({"thermal_samples": None}, {"battery_c": "NaN", "battery_pct": 60, "thermal_status": "NONE"})):
                tfile = td_p / f"bad_therm_{idx}.json"
                tfile.write_text(json.dumps(bad_therm), encoding="utf-8")
                out = td_p / f"bad_therm_out_{idx}"
                proc = self._run_cycle(
                    [
                        "--mode", "screen", "--skip-host-gates",
                        "--out-dir", str(out),
                        "--thermal-json", str(tfile),
                        "--runner", f"python3 {marker_runner}",
                    ]
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse(marker.exists(), "runner must not launch on malformed --thermal-json")
                self.assertEqual(self._read_and_validate_receipt(out)["disposition"], "aborted")

            # 3. Runner baseline_digest_sha256 cannot shadow authoritative --baseline-receipt digest.
            shadow_out = td_p / "shadow"
            shadow_runner = _write_mock_runner(
                td_p,
                "shadow",
                _make_receipt_payload(tg64=25.0, token_digest="c" * 64, baseline_digest="c" * 64),
            )
            proc_shadow = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(shadow_out),
                    "--baseline-receipt", str(base_receipt_path),
                    "--runner", f"python3 {shadow_runner}",
                ]
            )
            self.assertNotEqual(proc_shadow.returncode, 0)
            self.assertEqual(self._read_and_validate_receipt(shadow_out)["disposition"], "rejected_parity")

            # 4. Non-zero runner exit must abort even if JSON metrics look like a speedup.
            rc_fail_runner = td_p / "rc_fail.py"
            rc_fail_runner.write_text(
                f"import json, sys\nprint(json.dumps({_make_receipt_payload(tg64=25.0)!r}))\nsys.exit(1)\n",
                encoding="utf-8",
            )
            rc_fail_out = td_p / "rc_fail_out"
            proc_rc = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(rc_fail_out),
                    "--baseline-receipt", str(base_receipt_path),
                    "--runner", f"python3 {rc_fail_runner}",
                ]
            )
            self.assertNotEqual(proc_rc.returncode, 0)
            self.assertEqual(self._read_and_validate_receipt(rc_fail_out)["disposition"], "aborted")

            # 5. Non-finite NaN/Inf/bool numeric values in thermal or metrics must abort cleanly.
            for idx, payload in enumerate((
                _make_receipt_payload(bat_c_pre="NaN"),
                _make_receipt_payload(bat_c_post="Infinity"),
                _make_receipt_payload(tg64="NaN"),
                _make_receipt_payload(tg64=25.0, pp256="Infinity"),
                _make_receipt_payload(bat_c_pre=True),
            )):
                out = td_p / f"nonfinite_{idx}"
                r = _write_mock_runner(td_p, f"nonfinite_{idx}", payload)
                args = ["--mode", "screen", "--skip-host-gates", "--out-dir", str(out), "--runner", f"python3 {r}"]
                if idx in (2, 3):
                    args.extend(["--baseline-receipt", str(base_receipt_path)])
                proc = self._run_cycle(args)
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(self._read_and_validate_receipt(out)["disposition"], "aborted")

            # 6. Non-object JSON runner output must overwrite prior keep receipt with aborted.
            nonobj_out = td_p / "nonobj"
            keep_r = _write_mock_runner(td_p, "keep_first", _make_receipt_payload(tg64=22.0))
            self.assertEqual(
                self._run_cycle(
                    [
                        "--mode", "screen", "--skip-host-gates",
                        "--out-dir", str(nonobj_out),
                        "--baseline-receipt", str(base_receipt_path),
                        "--runner", f"python3 {keep_r}",
                    ]
                ).returncode,
                0,
            )
            self.assertEqual(self._read_and_validate_receipt(nonobj_out)["disposition"], "keep")
            for idx, raw_out in enumerate(("[1]", '"oops"')):
                bad_r = td_p / f"nonobj_{idx}.py"
                bad_r.write_text(f"print({raw_out!r})\n", encoding="utf-8")
                proc = self._run_cycle(
                    [
                        "--mode", "screen", "--skip-host-gates",
                        "--out-dir", str(nonobj_out),
                        "--baseline-receipt", str(base_receipt_path),
                        "--runner", f"python3 {bad_r}",
                    ]
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(self._read_and_validate_receipt(nonobj_out)["disposition"], "aborted")

            # 7. Missing/negative/fractional/boolean faults.new_faults must abort cleanly.
            for idx, bad_faults in enumerate((
                {"status": "CLEAN", "new_faults": -1},
                {"status": "CLEAN", "new_faults": 0.5},
                {"status": "CLEAN", "new_faults": False},
                {"status": "CLEAN"},
            )):
                payload = _make_receipt_payload(tg64=22.0)
                payload["faults"] = bad_faults
                out = td_p / f"bad_nf_{idx}"
                r = _write_mock_runner(td_p, f"bad_nf_{idx}", payload)
                proc = self._run_cycle(
                    [
                        "--mode", "screen", "--skip-host-gates",
                        "--out-dir", str(out),
                        "--baseline-receipt", str(base_receipt_path),
                        "--runner", f"python3 {r}",
                    ]
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(self._read_and_validate_receipt(out)["disposition"], "aborted")

            # 8. Rejected-parity receipt must be refused as --baseline-receipt before runner launch.
            rej_out = td_p / "rej_base"
            rej_r = _write_mock_runner(
                td_p,
                "rej_r",
                _make_receipt_payload(exact_match=False, token_digest="b" * 64, baseline_digest="a" * 64),
            )
            self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(rej_out),
                    "--baseline-receipt", str(base_receipt_path),
                    "--runner", f"python3 {rej_r}",
                ]
            )
            self.assertEqual(self._read_and_validate_receipt(rej_out)["disposition"], "rejected_parity")
            poison_out = td_p / "poison"
            proc_poison = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(poison_out),
                    "--baseline-receipt", str(rej_out / "receipt.json"),
                    "--runner", f"python3 {marker_runner}",
                ]
            )
            self.assertNotEqual(proc_poison.returncode, 0)
            self.assertFalse(marker.exists())
            self.assertEqual(self._read_and_validate_receipt(poison_out)["disposition"], "aborted")

            # 9. Omitted guardrail metric (pp256/pp512/peak_ram_mib) must abort instead of keep.
            for idx, omitted in enumerate(("pp256", "pp512", "peak_ram_mib")):
                payload = _make_receipt_payload(tg64=22.0)
                payload["metrics"][omitted] = None
                out = td_p / f"omit_{idx}"
                r = _write_mock_runner(td_p, f"omit_{idx}", payload)
                proc = self._run_cycle(
                    [
                        "--mode", "screen", "--skip-host-gates",
                        "--out-dir", str(out),
                        "--baseline-receipt", str(base_receipt_path),
                        "--runner", f"python3 {r}",
                    ]
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(self._read_and_validate_receipt(out)["disposition"], "aborted")

            # 10. Stale external --thermal-json (old/missing timestamp_utc) must abort pre-launch.
            stale_tfile = td_p / "stale_therm.json"
            stale_tfile.write_text(
                json.dumps({
                    "thermal_samples": {
                        "pre": {"battery_c": 30.0, "battery_pct": 60, "thermal_status": "NONE", "timestamp_utc": "2020-01-01T00:00:00Z"},
                        "post": {"battery_c": 31.0, "battery_pct": 60, "thermal_status": "NONE", "timestamp_utc": "2020-01-01T00:00:05Z"},
                    }
                }),
                encoding="utf-8",
            )
            stale_out = td_p / "stale_out"
            proc_stale = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(stale_out),
                    "--thermal-json", str(stale_tfile),
                    "--runner", f"python3 {marker_runner}",
                ]
            )
            self.assertNotEqual(proc_stale.returncode, 0)
            self.assertFalse(marker.exists())
            self.assertEqual(self._read_and_validate_receipt(stale_out)["disposition"], "aborted")

            # 11. Timeout cleanup must SIGKILL SIGTERM-ignoring children in the runner process group.
            import signal as _sig, time as _time
            child_pid_file = td_p / "child.pid"
            term_ignore = td_p / "term_ignore.py"
            term_ignore.write_text(
                "import pathlib, signal, subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', "
                "\"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)\"])\n"
                f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            pg_out = td_p / "pg_timeout"
            proc_pg = self._run_cycle(
                ["--mode", "screen", "--skip-host-gates", "--out-dir", str(pg_out), "--runner", f"python3 {term_ignore}"],
                max_cycle_seconds="2",
            )
            self.assertNotEqual(proc_pg.returncode, 0)
            self.assertTrue(child_pid_file.is_file())
            child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            alive = True
            for _ in range(10):
                try:
                    os.kill(child_pid, 0)
                    _time.sleep(0.05)
                except ProcessLookupError:
                    alive = False
                    break
            if alive:
                os.kill(child_pid, _sig.SIGKILL)
            self.assertFalse(alive, f"orphan worker pid={child_pid} survived timeout cleanup")

            # 12. Initial no-baseline screening run must reject missing parity or non-finite tg64.
            for idx, mut in enumerate(("no_parity", "nan_tg64")):
                payload = _make_receipt_payload(tg64=20.0)
                if mut == "no_parity":
                    payload.pop("parity", None)
                else:
                    payload["metrics"]["tg64"] = "NaN"
                out = td_p / f"init_bad_{idx}"
                r = _write_mock_runner(td_p, f"init_bad_{idx}", payload)
                proc = self._run_cycle(
                    ["--mode", "screen", "--skip-host-gates", "--out-dir", str(out), "--runner", f"python3 {r}"]
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertEqual(self._read_and_validate_receipt(out)["disposition"], "aborted")

            # 13. Non-finite CLI thresholds must fail closed with rc=2 before launch.
            for bad_args in (
                ["--max-bat-c", "NaN"],
                ["--paired-start-bat-c", "NaN"],
                ["--noise-pct", "Infinity"],
            ):
                proc_bad_cli = self._run_cycle(
                    ["--mode", "host-only", "--skip-host-gates", "--out-dir", str(td_p / "bad_cli"), *bad_args]
                )
                self.assertEqual(proc_bad_cli.returncode, 2, f"expected rc=2 for {bad_args}")

            # 14. External --thermal-json pre timestamp fresh at launch (28s old) remains valid
            # even when completion occurs >30s after pre sample (3.5s run -> 31.5s total age).
            import datetime as _dt
            t_start = _dt.datetime.now(_dt.timezone.utc)
            ext_tfile = td_p / "ext_long_therm.json"
            ext_tfile.write_text(
                json.dumps({
                    "thermal_samples": {
                        "pre": {
                            "battery_c": 30.0,
                            "battery_pct": 60,
                            "thermal_status": "NONE",
                            "timestamp_utc": (t_start - _dt.timedelta(seconds=28)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                        "post": {
                            "battery_c": 31.0,
                            "battery_pct": 60,
                            "thermal_status": "NONE",
                            "timestamp_utc": (t_start + _dt.timedelta(seconds=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        },
                    }
                }),
                encoding="utf-8",
            )
            ext_runner = td_p / "ext_long_runner.py"
            ext_payload = _make_receipt_payload(tg64=22.0, sleep_seconds=3.5)
            ext_payload.pop("thermal_samples", None)
            ext_runner.write_text(
                f"import json, time\ntime.sleep(3.5)\nprint(json.dumps({ext_payload!r}))\n",
                encoding="utf-8",
            )
            ext_out = td_p / "ext_long_out"
            proc_ext = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(ext_out),
                    "--baseline-receipt", str(base_receipt_path),
                    "--thermal-json", str(ext_tfile),
                    "--runner", f"python3 {ext_runner}",
                ]
            )
            self.assertEqual(proc_ext.returncode, 0, proc_ext.stderr)
            self.assertEqual(self._read_and_validate_receipt(ext_out)["disposition"], "keep")

            # Runner-supplied pre timestamp >30s before launch still aborts cleanly.
            old_pre_payload = _make_receipt_payload(tg64=22.0)
            old_pre_payload["thermal_samples"]["pre"]["timestamp_utc"] = (
                t_start - _dt.timedelta(seconds=45)
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
            old_pre_payload["thermal_samples"]["post"]["timestamp_utc"] = (
                _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            )
            old_pre_r = _write_mock_runner(td_p, "old_pre_ts", old_pre_payload)
            old_pre_out = td_p / "old_pre_out"
            proc_old_pre = self._run_cycle(
                [
                    "--mode", "screen", "--skip-host-gates",
                    "--out-dir", str(old_pre_out),
                    "--baseline-receipt", str(base_receipt_path),
                    "--runner", f"python3 {old_pre_r}",
                ]
            )
            self.assertNotEqual(proc_old_pre.returncode, 0)
            self.assertEqual(self._read_and_validate_receipt(old_pre_out)["disposition"], "aborted")

            # 15. Artifact hashing runs inside deadline before receipt emission (no post-timeout hashing).
            import hashlib as _hashlib
            fake_model = td_p / "model.gguf"
            fake_model.write_bytes(b"freesched-test-model-bytes")
            fake_tok = td_p / "tokenizer.json"
            fake_tok.write_bytes(b'{"vocab": 42}')
            hash_out = td_p / "hash_out"
            proc_hash = self._run_cycle(
                [
                    "--mode", "host-only", "--skip-host-gates",
                    "--model-path", str(fake_model),
                    "--tokenizer-path", str(fake_tok),
                    "--out-dir", str(hash_out),
                ]
            )
            self.assertEqual(proc_hash.returncode, 0, proc_hash.stderr)
            h_receipt = self._read_and_validate_receipt(hash_out)
            self.assertEqual(h_receipt["artifact_hashes"]["model"], _hashlib.sha256(b"freesched-test-model-bytes").hexdigest())
            self.assertEqual(h_receipt["artifact_hashes"]["tokenizer"], _hashlib.sha256(b'{"vocab": 42}').hexdigest())

            # Hashing must precede the external pre-run thermal admission check so large
            # models cannot expire the sample before runner launch.
            script_src = FS_CYCLE_SH.read_text(encoding="utf-8")
            hash_call = script_src.index("\nhash_artifacts_bounded\n\n# Pre-run thermal gate")
            therm_gate = script_src.index("# Pre-run thermal gate")
            self.assertLess(hash_call, therm_gate)


class TestArm64Sme2Audit(unittest.TestCase):
    def test_clean_neon_and_sme2_fixtures_pass_strict(self):
        disasm = """
0000000000010000 <(anonymous namespace)::gemv_q4k_panel_usdot(unsigned char const*, unsigned long)>:
   10000: d10103ff      sub     sp, sp, #0x40
   10004: a9037bfd      stp     x29, x30, [sp, #0x30]
   10008: 4e821c20      usdot   v0.4s, v1.16b, v2.16b
   1000c: 4e021820      zip1    v0.16b, v1.16b, v2.16b
   10010: f1000421      subs    x1, x1, #0x1
   10014: 54ffffa1      b.ne    0x10008 <loop>
   10018: a9437bfd      ldp     x29, x30, [sp, #0x30]
   1001c: 910103ff      add     sp, sp, #0x40
   10020: d65f03c0      ret

0000000000010100 <fs_sme2_gemv_q4_k_f16(unsigned long, unsigned short const*, void const*, float*, unsigned long)>:
   10100: 6dbc3bef      stp     d15, d14, [sp, #-0x40]!
   10104: d503477f      smstart
   10108: c08a5204      luti4   { z4.h, z5.h }, zt0, z16[0]
   1010c: 64a0809c      fmlalb  z28.s, z4.h, z0.h
   10110: f1000400      subs    x0, x0, #0x1
   10114: 54ffffa1      b.ne    0x10108 <loop>
   10118: d503467f      smstop
   1011c: 6cc43bef      ldp     d15, d14, [sp], #0x40
   10120: d65f03c0      ret
"""
        syms = audit_arm64_sme2.parse_disassembly_text(disasm)
        self.assertEqual(len(syms), 2)
        passed, violations = audit_arm64_sme2.evaluate_strict(syms, max_decode_spills=0)
        self.assertTrue(passed, violations)
        q4k = syms[0]
        self.assertEqual(q4k["name"], "gemv_q4k_panel_usdot")
        self.assertEqual(q4k["frame_bytes"], 64)
        self.assertEqual(q4k["spill_stores"], 0)
        self.assertEqual(q4k["spill_loads"], 0)
        self.assertEqual(q4k["usdot_count"], 1)
        self.assertEqual(q4k["vzip_count"], 1)
        sme2 = syms[1]
        self.assertEqual(sme2["smstart_count"], 1)
        self.assertEqual(sme2["smstop_count"], 1)
        self.assertEqual(sme2["sm_transitions_in_loop"], 0)
        self.assertEqual(sme2["luti4_count"], 1)
        self.assertEqual(sme2["fmlal_count"], 1)

    def test_catches_smstart_in_loop_and_spills_and_scalar_fallback(self):
        bad_sm_in_loop = """
0000000000020000 <fs_sme2_gemv_q4_0_f16(unsigned long)>:
   20000: d503477f      smstart
   20004: 64a0809c      fmlalb  z28.s, z4.h, z0.h
   20008: d503467f      smstop
   2000c: 54ffffa1      b.ne    0x20000 <loop>
   20010: d65f03c0      ret
"""
        syms_sm = audit_arm64_sme2.parse_disassembly_text(bad_sm_in_loop)
        self.assertEqual(syms_sm[0]["sm_transitions_in_loop"], 2)
        passed_sm, _ = audit_arm64_sme2.evaluate_strict(syms_sm)
        self.assertFalse(passed_sm)

        bad_spills_and_fallback = """
0000000000030000 <(anonymous namespace)::gemv_q4k_panel_usdot(unsigned char const*, unsigned long)>:
   30000: b40000c1      cbz     x1, 0x30018 <(anonymous namespace)::gemv_q4k_panel_usdot(unsigned char const*, unsigned long)+0x18>
   30004: 6db63bef      stp     d15, d14, [sp, #-0xa0]!
   30008: f90007e0      str     x0, [sp, #0x8]
   3000c: f94007e1      ldr     x1, [sp, #0x8]
   30010: 1e202800      fadd    s0, s0, s0
   30014: 54ffffa1      b.ne    0x30008 <(anonymous namespace)::gemv_q4k_panel_usdot(unsigned char const*, unsigned long)+0x8>
   30018: 6cca3bef      ldp     d15, d14, [sp], #0xa0
   3001c: d65f03c0      ret
"""
        syms_sp = audit_arm64_sme2.parse_disassembly_text(bad_spills_and_fallback)
        self.assertEqual(syms_sp[0]["frame_bytes"], 160)
        self.assertEqual(syms_sp[0]["spill_stores"], 1)
        self.assertEqual(syms_sp[0]["spill_loads"], 1)
        self.assertEqual(syms_sp[0]["usdot_count"], 0)
        self.assertEqual(syms_sp[0]["scalar_fp_ops"], 1)
        passed_sp, violations = audit_arm64_sme2.evaluate_strict(syms_sp, max_decode_spills=0)
        self.assertFalse(passed_sp)
        self.assertGreaterEqual(len(violations), 2)

        bad_q6k = """
0000000000040000 <(anonymous namespace)::gemv_q6k_panel_sdot(unsigned char const*)>:
   40000: d503477f      smstart
   40004: d65f03c0      ret
"""
        syms_q6 = audit_arm64_sme2.parse_disassembly_text(bad_q6k)
        passed_q6, _ = audit_arm64_sme2.evaluate_strict(syms_q6)
        self.assertFalse(passed_q6)

        # Zero matching symbols must fail strict mode.
        passed_empty, _ = audit_arm64_sme2.evaluate_strict([])
        self.assertFalse(passed_empty)

        # Probe-only target must fail when --require-decode-kernels is enabled.
        probe_only = (
            "0000000000001000 <fs_sme2_probe>:\n"
            "   1000: d65f03c0      ret\n"
        )
        syms_probe = audit_arm64_sme2.parse_disassembly_text(probe_only)
        passed_probe, violations_probe = audit_arm64_sme2.evaluate_strict(
            syms_probe, require_decode_kernels=True
        )
        self.assertFalse(passed_probe)
        self.assertGreaterEqual(len(violations_probe), 3)

    def test_cli_with_mock_objdump(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_so = td_p / "libfreesched.so"
            fake_so.write_bytes(b"ELF_PLACEHOLDER")
            fixture = td_p / "disasm.txt"
            fixture.write_text(
                "0000000000010000 <(anonymous namespace)::gemv_q6k_panel_sdot()>:\n"
                "   10000: 4e829420      sdot    v0.4s, v1.16b, v2.16b\n"
                "   10004: d65f03c0      ret\n",
                encoding="utf-8",
            )
            mock_objdump = td_p / "llvm-objdump"
            mock_objdump.write_text(f"#!/bin/sh\ncat '{fixture}'\n", encoding="utf-8")
            mock_objdump.chmod(mock_objdump.stat().st_mode | stat.S_IEXEC)

            out_json = td_p / "audit.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(AUDIT_PY),
                    "--target", str(fake_so),
                    "--objdump", str(mock_objdump),
                    "--strict",
                    "--max-decode-spills", "0",
                    "--out-json", str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(report["strict_passed"])
            self.assertEqual(report["symbol_count"], 1)


if __name__ == "__main__":
    unittest.main()
