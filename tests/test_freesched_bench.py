# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Failing-first unit tests for the SOLAR hill-climb benchmark harness."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from freesched_bench import (  # noqa: E402
    bytes_per_token,
    decode_ceiling_tok_s,
    default_geometry,
    evaluate_aba,
    get_profile,
    kv_footprint_bytes,
    median,
    run_benchmark,
)
from freesched_bench.cli import build_parser, main  # noqa: E402
from freesched_bench.levers import evaluate_levers  # noqa: E402
from freesched_bench.quality import (  # noqa: E402
    needle_pass,
    needle_suite,
    parity_metrics,
    parity_pass,
    soak_pass,
)
from freesched_bench.roofline import memory_fits, prefill_ceiling_tok_s  # noqa: E402


class TestCeilingMath(unittest.TestCase):
    def test_kv_footprint_full_vs_swa(self) -> None:
        geom = default_geometry()
        full = kv_footprint_bytes(geom, 32768, sliding=False)
        swa = kv_footprint_bytes(geom, 32768, sliding=True)
        self.assertGreater(full, swa * 3)
        self.assertLess(swa, full)

    def test_bytes_per_token_and_decode_ceiling(self) -> None:
        geom = default_geometry()
        prof = get_profile("tensor-g5")
        self.assertGreater(
            bytes_per_token(geom, 32768, sliding=False),
            bytes_per_token(geom, 32768, sliding=True),
        )
        self.assertGreater(
            decode_ceiling_tok_s(prof, geom, 32768, sliding=True),
            decode_ceiling_tok_s(prof, geom, 32768, sliding=False),
        )
        self.assertGreater(prefill_ceiling_tok_s(prof, geom), 0)

    def test_mobile_cap_full_ooms_swa_fits(self) -> None:
        geom = default_geometry()
        mobile = get_profile("tensor-g5")
        self.assertEqual(mobile.ram_bytes, 16 * 1024 * 1024 * 1024)
        self.assertFalse(memory_fits(geom, 32768, sliding=False, profile=mobile))
        self.assertTrue(memory_fits(geom, 32768, sliding=True, profile=mobile))
        self.assertFalse(memory_fits(geom, 131072, sliding=False, profile=mobile))
        self.assertTrue(memory_fits(geom, 131072, sliding=True, profile=mobile))

    def test_profiles(self) -> None:
        self.assertEqual(get_profile("apple-silicon").key, "apple-silicon")
        self.assertEqual(get_profile("tensor-g5").key, "tensor-g5")
        with self.assertRaises(ValueError):
            get_profile("nope")

    def test_median(self) -> None:
        self.assertEqual(median([3, 1, 2]), 2.0)


class TestABAGate(unittest.TestCase):
    def test_accepts_clean_win(self) -> None:
        res = evaluate_aba([10.0] * 6, [11.0] * 6, [10.0] * 6)
        self.assertTrue(res["accepted"])

    def test_rejects_drift_beats_only_pre(self) -> None:
        res = evaluate_aba([10.0] * 6, [11.0] * 6, [11.5] * 6)
        self.assertFalse(res["accepted"])

    def test_rejects_drift_beats_only_post(self) -> None:
        res = evaluate_aba([11.5] * 6, [11.0] * 6, [10.0] * 6)
        self.assertFalse(res["accepted"])

    def test_rejects_guardrail_regression(self) -> None:
        guard = {"ttft_ms": {"control_pre": [100.0] * 6, "candidate": [110.0] * 6, "control_post": [100.0] * 6}}
        res = evaluate_aba([10.0] * 6, [11.0] * 6, [10.0] * 6, guardrails=guard, guardrail_higher_better={"ttft_ms": False})
        self.assertFalse(res["accepted"])

    def test_rejects_small_samples(self) -> None:
        res = evaluate_aba([10.0] * 3, [11.0] * 3, [10.0] * 3)
        self.assertFalse(res["accepted"])
        self.assertTrue(any("samples" in r for r in res["reasons"]))

    def test_allows_small_guardrail_jitter(self) -> None:
        guard = {"q": {"control_pre": [100.0] * 6, "candidate": [98.0] * 6, "control_post": [100.0] * 6}}
        res = evaluate_aba([10.0] * 6, [11.0] * 6, [10.0] * 6, guardrails=guard, guardrail_higher_better={"q": True})
        self.assertTrue(res["accepted"])

    def test_gate_logs_rejections(self) -> None:
        res = evaluate_aba([10.0] * 6, [10.0] * 6, [10.0] * 6)
        self.assertFalse(res["accepted"])
        self.assertTrue(len(res["reasons"]) >= 1)


class TestLeversAndHarness(unittest.TestCase):
    def test_all_four_levers_evaluated(self) -> None:
        prof = get_profile("tensor-g5")
        out = evaluate_levers(prof, default_geometry(), samples=6)
        self.assertEqual(set(out["samples"].keys()), {"lever1_swa_kv", "lever2_moe_dedup", "lever3_dspark_verify", "lever4_fused_attn"})
        for phases in out["samples"].values():
            self.assertEqual(len(phases["candidate"]["tok_s"]), 6)
        self.assertGreater(out["dedup"]["naive_bytes"], out["dedup"]["dedup_bytes"])

    def test_harness_accepts_synthetic_wins(self) -> None:
        report = run_benchmark("tensor-g5", samples=6)
        self.assertEqual(len(report["levers"]), 4)
        self.assertTrue(report["host_only"])
        self.assertFalse(report["usb_access"])
        self.assertEqual(report["schema_version"], "freesched.bench.v1")

    def test_harness_deterministic(self) -> None:
        a = run_benchmark("apple-silicon", samples=6, seed=99)
        b = run_benchmark("apple-silicon", samples=6, seed=99)
        self.assertEqual(a["levers"], b["levers"])

    def test_harness_rejects_few_samples(self) -> None:
        report = run_benchmark("tensor-g5", samples=3)
        self.assertEqual(len(report["rejected"]), 4)


class TestQualityGates(unittest.TestCase):
    def test_parity(self) -> None:
        m = parity_metrics([0.5, 0.3, 0.2], [0.5005, 0.2998, 0.2002])
        self.assertTrue(parity_pass(m))
        self.assertEqual(m["greedy_match"], 1.0)
        bad = parity_metrics([0.9, 0.1], [0.1, 0.9])
        self.assertFalse(parity_pass(bad, max_abs_tol=1e-3, kl_tol=0.05))
        with self.assertRaises(ValueError):
            parity_metrics([1.0], [1.0, 2.0])

    def test_needle(self) -> None:
        self.assertTrue(needle_pass(16384, 512))
        self.assertTrue(needle_pass(32768, 512))
        self.assertTrue(needle_pass(32768, 5000, full_context_visits=8))
        self.assertFalse(needle_pass(32768, 5000, full_context_visits=0))
        self.assertFalse(needle_pass(32768, 32768))
        self.assertFalse(needle_pass(0, 0))
        suite = needle_suite(32768)
        self.assertTrue(suite["near_512"])

    def test_soak_boundaries(self) -> None:
        self.assertTrue(soak_pass(100.0, 100.0))
        self.assertFalse(soak_pass(100.1, 100.0))
        self.assertTrue(soak_pass(0.0, 100.0))


class TestCLI(unittest.TestCase):
    def test_parser_defaults(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.profile, "apple-silicon")
        self.assertEqual(args.samples, 6)

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "r.json"
            mpath = Path(tmp) / "r.md"
            rc = main(["--profile", "tensor-g5", "--samples", "6", "--output-json", str(jpath), "--output-md", str(mpath)])
            self.assertEqual(rc, 0)
            doc = json.loads(jpath.read_text(encoding="utf-8"))
            self.assertEqual(doc["profile"]["key"], "tensor-g5")
            self.assertIn("levers", doc)
            md = mpath.read_text(encoding="utf-8")
            self.assertIn("A/B/A", md)
            self.assertIn("Metric | Baseline", md)

    def test_cli_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "m.json"
            proc = subprocess.run(
                [sys.executable, "-m", "freesched_bench", "--profile", "apple-silicon", "--samples", "6", "--output-json", str(jpath)],
                env={"PYTHONPATH": str(PY_ROOT)},
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            self.assertTrue(jpath.exists())


if __name__ == "__main__":
    unittest.main()
