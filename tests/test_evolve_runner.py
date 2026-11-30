# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Tests for AlphaEvolveRunner, SubprocessEvaluator, EnsembleMutator, and DpoTraceExporter."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from freesilicon_twin import (  # noqa: E402
    AlphaEvolveRunner,
    DpoTraceExporter,
    EnsembleMutator,
    FeatureAxis,
    SubprocessEvaluator,
    apply_diff_blocks,
)

CLI = REPO_ROOT / "twin" / "freesilicon-twin"


class TestEvolveRunner(unittest.TestCase):
    def test_apply_diff_blocks_and_fail_closed(self) -> None:
        src = "function add(a, b) {\n  return a + b;\n}\n"
        diff = "<<<SEARCH\n  return a + b;\n===\n  return (a | 0) + (b | 0);\n>>>REPLACE\n"
        out = apply_diff_blocks(src, diff)
        self.assertIn("(a | 0) + (b | 0)", out)

        with self.assertRaises(ValueError):
            apply_diff_blocks(src, "no blocks here")
        with self.assertRaises(ValueError):
            apply_diff_blocks("x\nx\n", "<<<SEARCH\nx\n===\ny\n>>>REPLACE")

    def test_subprocess_evaluator_sandbox_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            verifier = Path(tmp) / "verify.py"
            verifier.write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "code = Path(os.environ['FREESILICON_CANDIDATE_FILE']).read_text()\n"
                "if '--sleep' in sys.argv:\n"
                "    import time; time.sleep(1.5)\n"
                "if os.environ.get('FREESILICON_DUMMY_SECRET'):\n"
                "    print(json.dumps({'pass': False, 'fault_reason': 'ENV_LEAKED'})); sys.exit(0)\n"
                "ok = 'fast' in code\n"
                "fit = 0.9 if ok else -0.5\n"
                "print(json.dumps({'pass': ok, 'fitness': fit, 'latency_us': 12.0 if ok else 50.0, 'sram_bytes': 128, 'pct_sol': 0.8 if ok else 0.2, 'features': {'loc': len(code)}}))\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"FREESILICON_DUMMY_SECRET": "do-not-leak"}):
                ev = SubprocessEvaluator([sys.executable, str(verifier)], timeout_s=2.0, sandbox_mode="auto")
                ok_rec = ev({"code": "// fast\nreturn 1;"}, "host-mock")
                self.assertTrue(ok_rec.valid, ok_rec.fault_reason)
                self.assertAlmostEqual(ok_rec.reward, 0.9)
                self.assertEqual(ok_rec.checks["loc"], 17)

                bad_rec = ev({"code": "// slow\nreturn 0;"}, "host-mock")
                self.assertFalse(bad_rec.valid)

                slow_ev = SubprocessEvaluator([sys.executable, str(verifier), "--sleep"], timeout_s=0.15, sandbox_mode="auto")
                to_rec = slow_ev({"code": "// fast"}, "host-mock")
                self.assertFalse(to_rec.valid)
                self.assertIn("EVAL_TIMEOUT", to_rec.fault_reason or "")

            # strict mode must fail closed when no OS sandbox backend is available
            with mock.patch("freesilicon_twin.evolve_runner.sys.platform", "linux"), mock.patch(
                "freesilicon_twin.evolve_runner._linux_sandbox_backend", return_value=None
            ):
                strict_ev = SubprocessEvaluator([sys.executable, str(verifier)], sandbox_mode="strict")
                fail_rec = strict_ev({"code": "// fast"}, "host-mock")
                self.assertFalse(fail_rec.valid)
                self.assertIn("SANDBOX_UNAVAILABLE", fail_rec.fault_reason or "")

            # On macOS (sandbox-exec), strict mode blocks outside writes and network
            if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
                host_probe = Path(tmp) / "host_forbidden.txt"
                escape_script = Path(tmp) / "escape.py"
                escape_script.write_text(
                    "import json, pathlib\n"
                    f"try:\n    pathlib.Path({str(host_probe)!r}).write_text('pwn')\n    wrote = True\nexcept Exception:\n    wrote = False\n"
                    "print(json.dumps({'pass': not wrote, 'fitness': 0.5 if not wrote else -1.0, 'latency_us': 1.0, 'sram_bytes': 0, 'pct_sol': 0.1}))\n",
                    encoding="utf-8",
                )
                strict_mac = SubprocessEvaluator([sys.executable, str(escape_script)], sandbox_mode="strict")
                res_mac = strict_mac({"code": "x"}, "host-mock")
                self.assertTrue(res_mac.valid, res_mac.fault_reason)
                self.assertFalse(host_probe.exists())

    def test_stagnation_triggers_frontier_crossover_and_dpo_export(self) -> None:
        """Frontier crossover is invoked ONLY on stagnant islands and DPO exports ONLY verified strict gains."""
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "run.sqlite"
            dpo_path = Path(tmp) / "dpo.jsonl"

            def cheap_fn(parent: dict, rng: random.Random, isl: int) -> dict:
                cand = dict(parent)
                step = cand.get("step", 0) + 1
                cand["step"] = step
                # Alternate between an invalid candidate and a non-improving one to induce stagnation on island 0
                if isl == 0 and step >= 2:
                    cand["fallback_copies"] = 1 if step % 2 == 0 else 0
                    cand["dsp_threads"] = 1
                else:
                    cand["dsp_threads"] = rng.choice([2, 4])
                    cand["htp_count"] = 2
                    cand["use_vtcm"] = True
                    cand["clock_mode"] = "turbo_plus"
                return cand

            frontier_parents_seen: list[tuple[str, str]] = []

            def frontier_fn(pa: dict, pb: dict, _rng: random.Random, _isl: int) -> dict:
                frontier_parents_seen.append((str(pa.get("k")), str(pb.get("k"))))
                merged = dict(pa)
                merged["fallback_copies"] = 0
                merged["htp_count"] = 2
                merged["dsp_threads"] = 4
                merged["use_vtcm"] = True
                merged["clock_mode"] = "turbo_plus"
                merged["batch_dispatches"] = 8
                return merged

            mutator = EnsembleMutator(target="iq9075", cheap_fn=cheap_fn, frontier_fn=frontier_fn)
            exporter = DpoTraceExporter(dpo_path)
            seeds = [
                {"op": "VLUT4_GEMV", "m": 1, "k": 1024, "n": 1024, "engine": "htp", "htp_count": 1, "dsp_threads": 1, "use_vtcm": False, "clock_mode": "default", "include_rpc": True, "batch_dispatches": 1},
                {"op": "VLUT4_GEMV", "m": 1, "k": 2048, "n": 2048, "engine": "htp", "htp_count": 1, "dsp_threads": 1, "use_vtcm": True, "clock_mode": "default", "include_rpc": True, "batch_dispatches": 1},
            ]
            with AlphaEvolveRunner(
                db,
                target="iq9075",
                num_islands=2,
                migration_interval=10,
                stagnation_threshold=3,
                seed=9,
                mutator=mutator,
                dpo_exporter=exporter,
            ) as runner:
                summary = runner.run(seeds, budget=20)

            self.assertGreater(summary["runner"]["cheap_calls"], 0)
            self.assertGreaterEqual(summary["runner"]["frontier_calls"], 1)
            self.assertGreaterEqual(summary["runner"]["stagnation_escalations"], 1)
            self.assertEqual(len(frontier_parents_seen), summary["runner"]["frontier_calls"])

            dpo_lines = [json.loads(ln) for ln in dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(dpo_lines), summary["runner"]["dpo_pairs_exported"])
            self.assertGreaterEqual(len(dpo_lines), 1)
            for row in dpo_lines:
                self.assertEqual(row["schema_version"], "freesilicon.dpo_trace.v1")
                self.assertGreater(row["fitness_delta"], 0.0)
                self.assertGreater(row["child_fitness"], row["parent_fitness"])
                self.assertIn("prompt", row)
                self.assertIn("chosen", row)
                self.assertIn("rejected", row)

    def test_cli_evolve_run_qcs9075_with_dpo_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cli.sqlite"
            dpo_out = Path(tmp) / "cli_dpo.jsonl"
            export_out = Path(tmp) / "cli_export.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "evolve-run",
                    "--target",
                    "iq9075",
                    "--db",
                    str(db),
                    "--budget",
                    "28",
                    "--islands",
                    "4",
                    "--stagnation-threshold",
                    "5",
                    "--dpo-out",
                    str(dpo_out),
                    "--export",
                    str(export_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            res = json.loads(proc.stdout.decode("utf-8"))
            self.assertEqual(res["total_evals"], 28)
            self.assertIn("runner", res)
            self.assertGreater(res["runner"]["final_best_fitness"], res["runner"]["initial_best_fitness"])
            self.assertTrue(export_out.is_file())
            self.assertTrue(dpo_out.is_file())


if __name__ == "__main__":
    unittest.main()
