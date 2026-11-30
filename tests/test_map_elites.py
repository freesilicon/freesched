# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Tests for the SQLite WAL MAP-Elites + multi-island archive on freesilicon-twin."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from freesilicon_twin import FeatureAxis, MapElitesArchive  # noqa: E402

CLI = REPO_ROOT / "twin" / "freesilicon-twin"


class TestMapElitesArchive(unittest.TestCase):
    def test_niche_preservation_and_invalid_gate(self) -> None:
        """Fast-prefill niche stays preserved even when another niche has higher overall reward."""
        axes = [
            FeatureAxis(
                name="prefill_us",
                edges=(150.0,),
                extractor=lambda spec, _rec: float(spec.get("prefill_us_tag", 200.0)),
            ),
            FeatureAxis(
                name="decode_us",
                edges=(100.0,),
                extractor=lambda _spec, rec: float(rec.latency_us),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "archive.sqlite"
            with MapElitesArchive(db, target="iq9075", axes=axes, num_islands=2) as arch:
                fast_prefill = {
                    "op": "VLUT4_GEMV",
                    "m": 1,
                    "k": 1024,
                    "n": 1024,
                    "engine": "htp",
                    "htp_count": 1,
                    "dsp_threads": 2,
                    "use_vtcm": True,
                    "clock_mode": "default",
                    "prefill_us_tag": 90.0,
                }
                fast_decode_higher_reward = {
                    "op": "VLUT4_GEMV",
                    "m": 1,
                    "k": 1024,
                    "n": 1024,
                    "engine": "htp",
                    "htp_count": 2,
                    "dsp_threads": 4,
                    "use_vtcm": True,
                    "clock_mode": "turbo_plus",
                    "prefill_us_tag": 240.0,
                }
                r1 = arch.evaluate_and_insert(fast_prefill, island_id=0)
                r2 = arch.evaluate_and_insert(fast_decode_higher_reward, island_id=0)
                self.assertTrue(r1["valid"])
                self.assertTrue(r2["valid"])
                self.assertGreater(r2["fitness"], r1["fitness"])
                self.assertNotEqual(r1["cell_key"], r2["cell_key"])

                # Invalid candidate in the same niche must never evict a valid elite
                bad_cand = dict(fast_prefill, fallback_copies=2)
                r_bad = arch.evaluate_and_insert(bad_cand, island_id=0)
                self.assertFalse(r_bad["valid"])
                self.assertFalse(r_bad["inserted"])

                elites = arch.elites(island_id=0)
                self.assertEqual(len(elites), 2)
                tags = {e["spec"]["prefill_us_tag"] for e in elites}
                self.assertEqual(tags, {90.0, 240.0})

    def test_ring_migration_and_stagnation_escalation(self) -> None:
        """Ring migration propagates top elites (i -> i+1 % N) and stagnation emits 2 diverse parents."""
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "migrate.sqlite"
            with MapElitesArchive(
                db,
                target="iq9075",
                num_islands=3,
                migration_interval=10,
                migration_count=1,
                stagnation_threshold=4,
            ) as arch:
                elite_hi = {
                    "op": "VLUT4_GEMV",
                    "m": 1,
                    "k": 1024,
                    "n": 1024,
                    "engine": "htp",
                    "htp_count": 2,
                    "dsp_threads": 4,
                    "use_vtcm": True,
                    "clock_mode": "turbo_plus",
                }
                elite_alt_niche = {
                    "op": "VLUT4_GEMV",
                    "m": 1,
                    "k": 2048,
                    "n": 2048,
                    "engine": "htp",
                    "htp_count": 1,
                    "dsp_threads": 1,
                    "use_vtcm": False,
                    "clock_mode": "default",
                }
                arch.evaluate_and_insert(elite_hi, island_id=0)
                arch.evaluate_and_insert(elite_alt_niche, island_id=0)
                arch.evaluate_and_insert(elite_alt_niche, island_id=1)

                migs = arch.migrate_ring()
                self.assertTrue(any(m["from_island"] == 0 and m["to_island"] == 1 for m in migs))
                isl1_hashes = {e["spec_hash"] for e in arch.elites(island_id=1)}
                self.assertIn(arch.elites(island_id=0)[0]["spec_hash"], isl1_hashes)

                # Feed 4 non-improving candidates into island 0 to trigger stagnation escalation
                signals = []
                for _ in range(4):
                    res = arch.evaluate_and_insert(elite_alt_niche, island_id=0)
                    if res["stagnation_signal"] is not None:
                        signals.append(res["stagnation_signal"])
                self.assertEqual(len(signals), 1)
                sig = signals[0]
                self.assertEqual(sig["island_id"], 0)
                self.assertEqual(sig["status"], "stagnant")
                self.assertEqual(sig["action"], "escalate_to_frontier_crossover")
                self.assertEqual(len(sig["parents"]), 2)
                self.assertNotEqual(sig["parents"][0]["spec_hash"], sig["parents"][1]["spec_hash"])

    def test_qcs9075_end_to_end_wal_resume_determinism_and_pareto(self) -> None:
        """Calibrated QCS9075 run completes in <2s, uses SQLite WAL, resumes deterministically, and exports Pareto front."""
        seed = {
            "op": "VLUT4_GEMV",
            "m": 1,
            "k": 1024,
            "n": 1024,
            "engine": "htp",
            "htp_count": 1,
            "dsp_threads": 1,
            "use_vtcm": False,
            "clock_mode": "default",
            "include_rpc": True,
            "batch_dispatches": 1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            db_one = Path(tmp) / "one.sqlite"
            db_split = Path(tmp) / "split.sqlite"
            export_path = Path(tmp) / "pareto.json"

            t0 = time.perf_counter()
            with MapElitesArchive(
                db_one,
                target="iq9075",
                num_islands=4,
                migration_interval=12,
                stagnation_threshold=10,
                seed=7,
            ) as full:
                res_full = full.run([seed], budget=40)
                full.export_json(export_path, stagnation_signals=res_full["stagnation_signals"], migrations=res_full["migrations"])
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 2.0)

            with sqlite3.connect(str(db_one)) as conn:
                mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(mode.lower(), "wal")

            exported = json.loads(export_path.read_text(encoding="utf-8"))
            self.assertEqual(exported["schema_version"], "freesilicon.map_elites.v1")
            self.assertEqual(exported["total_evals"], 40)
            self.assertGreaterEqual(exported["unique_niches_global"], 2)
            pareto = exported["pareto_front"]
            self.assertGreaterEqual(len(pareto), 1)
            self.assertLess(pareto[0]["latency_us"], 200.0)
            # Pareto points must be sorted ascending by latency_us and non-dominated
            for a, b in zip(pareto, pareto[1:]):
                self.assertLessEqual(a["latency_us"], b["latency_us"])
                self.assertGreater(a["sram_bytes"], b["sram_bytes"])

            # Split 20 + 20 resume must match uninterrupted 40-eval Pareto front and totals
            with MapElitesArchive(
                db_split,
                target="iq9075",
                num_islands=4,
                migration_interval=12,
                stagnation_threshold=10,
                seed=7,
            ) as part1:
                part1.run([seed], budget=20)
            with MapElitesArchive(db_split) as part2:
                res_split = part2.run([seed], budget=20)
            self.assertEqual(res_split["total_evals"], 40)
            self.assertEqual(
                [p["spec_hash"] for p in res_split["pareto_front"]],
                [p["spec_hash"] for p in pareto],
            )

    def test_multi_target_offline_and_cli_evolve(self) -> None:
        """Tensor G5 / Volcanic / Buenos-a0 profiles and CLI evolve subcommand run cleanly offline."""
        for tgt, seed in (
            ("tensor_g5", {"op": "SWIGLU", "m": 1, "k": 576, "h": 1536, "n": 576, "chained_in_sram": False, "num_chunks": 4}),
            ("volcanic-dxt-48-1536", {"op": "GEMM", "m": 64, "k": 256, "n": 256}),
            ("buenos-a0", {"op": "DECODE_GEMV", "m": 1, "k": 512, "n": 512}),
        ):
            with MapElitesArchive(":memory:", target=tgt, num_islands=3, seed=11) as arch:
                out = arch.run([seed], budget=15)
                self.assertEqual(out["total_evals"], 15)
                self.assertGreaterEqual(len(out["pareto_front"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "cli.sqlite"
            export_path = Path(tmp) / "cli_pareto.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "evolve",
                    "--target",
                    "iq9075",
                    "--db",
                    str(db),
                    "--budget",
                    "24",
                    "--islands",
                    "3",
                    "--export",
                    str(export_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            cli_res = json.loads(proc.stdout.decode("utf-8"))
            self.assertEqual(cli_res["total_evals"], 24)
            self.assertTrue(export_path.is_file())


if __name__ == "__main__":
    unittest.main()
