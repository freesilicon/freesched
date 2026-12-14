# SPDX-License-Identifier: Apache-2.0
"""Deterministic routing and traffic checks, not wall-clock performance gates."""

import json
import os
from pathlib import Path
import subprocess
import unittest


BUILD = Path(os.environ.get("FS_BUILD_DIR", Path(__file__).resolve().parents[1] / "build"))
BENCH = BUILD / "fs_cell_bench"
KV_TOKEN = 128 * 1024
GB = 10**9


class CellProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BENCH.is_file():
            if os.environ.get("FS_REQUIRE_BINARIES") == "1":
                raise FileNotFoundError(BENCH)
            raise unittest.SkipTest("build fs_cell_bench to run cell simulations")

    def bench(self, profile, *args, error=None):
        # One client, one growing session. No scheduling races or timing thresholds.
        result = subprocess.run(
            [BENCH, "--json", "--profile", profile, "--sessions", "1", "--turns", "3",
             "--concurrency", "1", "--time-scale", "0.001", "--sys-tokens", "64",
             "--turn-delta", "16", "--gen-tokens", "1", *args],
            capture_output=True, text=True, timeout=20,
        )
        if error is not None:
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_public_topologies(self):
        # Each request sends 80, 96, then 112 prompt tokens. Only 80 + 96 are warm.
        for name, nodes, gb, bandwidth, link in (
            ("spark_1", 1, 128, 273, 0),
            ("spark_2", 2, 128, 273, 25),
            ("mac_studio_m5_512gb", 1, 512, 1200, 0),
            ("gb300_superchip", 2, 288, 8000, 900),
            ("gb300_nvl72_4gpu", 4, 288, 8000, 900),
        ):
            with self.subTest(profile=name):
                data = self.bench(name)
                self.assertEqual(data["mode"], "local_memory_traffic_sim")
                self.assertEqual(data["profile"], name)
                self.assertEqual(data["replicas"], nodes)
                self.assertEqual(data["prefill_nodes"], nodes // 2)
                self.assertEqual(data["memory_bytes_per_node"], gb * GB)
                self.assertEqual(data["memory_GB_s"], bandwidth)
                self.assertEqual(data["one_way_link_GB_s"], link)
                self.assertEqual(data["kv_block_bytes"], 16 * KV_TOKEN)
                self.assertEqual(data["kv_cap_blocks_per_node"], (gb - 36) * GB // (16 * KV_TOKEN))
                self.assertEqual(data["requests"], 3)
                policies = ["round_robin", "prefix_affinity"]
                if nodes > 1:
                    policies.append("disaggregated")
                self.assertEqual([a["policy"] for a in data["arms"]], policies)
                for arm in data["arms"]:
                    split = arm["policy"] == "disaggregated"
                    self.assertEqual(arm["role_pinned_routes"], 6 if split else 0)
                    self.assertEqual(arm["kv_handoff_bytes"], 288 * KV_TOKEN if split else 0)
                    phase = arm["phase_breakdown_avg"]
                    expected_ms = 96 * KV_TOKEN * 1000 / (link * GB) if split else 0
                    self.assertAlmostEqual(phase["kv_handoff_ms"], expected_ms, delta=0.005)
                    self.assertAlmostEqual(phase["decode_ms"], 32000 / bandwidth, delta=0.005)
                    for key in ("transport_errors", "oom_rejections", "weight_thrash_events"):
                        self.assertEqual(arm[key], 0)
                    hits = 176
                    if arm["policy"] == "round_robin" and nodes > 1:
                        hits = 80 if nodes == 2 else 0
                    self.assertEqual(arm["cache_hit_rate_pct"], round(100 * hits / 288, 2))

    def test_partial_block_and_capacity(self):
        # 81 tokens need three 32-token blocks, plus one for generation.
        args = ("--turns", "1", "--sys-tokens", "65", "--block-tokens", "32")
        data = self.bench("spark_2", *args, "--kv-cap-blocks", "4")
        self.assertEqual(data["kv_cap_blocks_per_node"], 4)
        self.assertEqual(data["kv_block_bytes"], 32 * KV_TOKEN)
        self.assertEqual(data["arms"][2]["kv_handoff_bytes"], 81 * KV_TOKEN)
        self.bench("spark_2", *args, "--kv-cap-blocks", "3", error="Benchmark failed")
        # A fully warm prefix still occupies space in the last turn's live context.
        self.bench("spark_1", "--kv-cap-blocks", "7", error="Benchmark failed")

    def test_reject_invalid_topology_and_pooled_capacity(self):
        for name, args, error in (
            ("spark_1", ["--prefill-nodes", "1"], "Invalid prefill pool"),
            ("spark_2", ["--prefill-nodes", "0"], "Invalid prefill pool"),
            ("spark_2", ["--kv-cap-blocks", "0"], "per-replica budget"),
            ("spark_2", ["--kv-cap-blocks", "43870"], "per-replica budget"),
            ("gb300_superchip", ["--endpoints", "127.0.0.1:1"], "Expected 2 endpoints"),
        ):
            with self.subTest(profile=name, args=args):
                self.bench(name, *args, error=error)

    def test_legacy_defaults_and_fixed_handoff(self):
        data = self.bench("cloud_tpu_v5e")
        self.assertEqual(data["mode"], "local_multiprocess_calibrated_sim")
        self.assertEqual(data["replicas"], 4)
        self.assertEqual(data["kv_cap_blocks_per_node"], 256)
        self.assertEqual(data["arms"][2]["phase_breakdown_avg"]["kv_handoff_ms"], 0.8)
