# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Clean-room unit tests for SM8850 Hexagon v81 HMX and AHardwareBuffer VLA receipts."""

from __future__ import annotations

import filecmp
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import freesilicon_twin as fst  # noqa: E402

TWIN_RECEIPTS_DIR = REPO_ROOT / "twin" / "receipts"
PKG_RECEIPTS_DIR = REPO_ROOT / "python" / "freesilicon_twin" / "data" / "receipts"

SM8850_V81_RECEIPTS = {
    "sm8850-v81-hmx-calibrated.json": 4,
    "sm8850-v81-ahb-vla-calibrated.json": 6,
}


class TestSm8850V81Receipts(unittest.TestCase):
    def test_receipts_listed_mirrored_and_schema_valid(self) -> None:
        listed = set(fst.list_bundled_receipts())
        for fname, expected_count in SM8850_V81_RECEIPTS.items():
            self.assertIn(fname, listed)
            twin_path = TWIN_RECEIPTS_DIR / fname
            pkg_path = PKG_RECEIPTS_DIR / fname
            self.assertTrue(twin_path.is_file(), f"missing {twin_path}")
            self.assertTrue(pkg_path.is_file(), f"missing {pkg_path}")
            self.assertTrue(
                filecmp.cmp(twin_path, pkg_path, shallow=False),
                f"{twin_path} and {pkg_path} must be byte-identical",
            )
            doc = fst.load_bundled_receipt(fname)
            self.assertEqual(fst.validate_calibration_receipt(doc), [], fname)
            self.assertEqual(doc["target"], "sm8850-v81")
            self.assertEqual(len(doc["calibration_points"]), expected_count)

    def test_sm8850_v81_hmx_fp16_facts(self) -> None:
        doc = fst.load_bundled_receipt("sm8850-v81-hmx-calibrated")
        env = doc["hardware_envelope"]
        self.assertEqual(env["soc"], "SM8850")
        self.assertEqual(env["isa"], "hexagonv81")
        self.assertEqual(env["hvx_128b_units"], 8)
        self.assertEqual(env["vtcm_bytes_per_htp"], 8388608)
        self.assertTrue(env["hmx_power_v2_required"])
        self.assertTrue(env["hw_relu_verified"])
        self.assertEqual(env["uid_tested"], 2000)
        self.assertEqual(env["selinux_enforce"], "1")
        self.assertAlmostEqual(env["peak_tflops_fp16_single"], 23.1899, places=3)
        self.assertAlmostEqual(env["peak_flops_per_q6_cycle_fp16"], 12701.14, places=1)
        for pt in doc["calibration_points"]:
            self.assertEqual(pt["mismatches"], 0)
            self.assertEqual(pt["nmse"], 0.0)
            self.assertGreater(pt["tflops"], 22.0)

    def test_sm8850_v81_ahb_vla_facts(self) -> None:
        doc = fst.load_bundled_receipt("sm8850-v81-ahb-vla-calibrated")
        env = doc["hardware_envelope"]
        self.assertEqual(env["soc"], "SM8850")
        self.assertEqual(env["gpu_name"], "Adreno (TM) 840")
        self.assertEqual(env["adreno_subgroup_size"], 64)
        self.assertTrue(env["hmx_used"])
        self.assertTrue(env["sync_fd_used"])
        self.assertGreater(env["ratios"]["m256"]["a_vs_b_speedup"], 1.20)
        self.assertGreater(env["ratios"]["m1024"]["a_vs_b_speedup"], 1.15)

        pts = {p["name"]: p for p in doc["calibration_points"]}
        for pt in pts.values():
            self.assertEqual(pt["mismatches"], 0)
            self.assertLessEqual(pt["nmse"], 1e-8)

        # Verify zero-copy AHB slashes stem+handoff time at M=1024 (>4.5x).
        a1024 = pts["sm8850_vla_zero_copy_ahb_m1024_p50"]
        b1024 = pts["sm8850_vla_cpu_staged_m1024_p50"]
        self.assertEqual(a1024["host_copy_bytes"], 0)
        self.assertEqual(b1024["host_copy_bytes"], 4194304)
        a_handoff_total = a1024["stem_p50_us"] + a1024["handoff_p50_us"]
        b_handoff_total = b1024["stem_p50_us"] + b1024["handoff_p50_us"]
        self.assertGreater(b_handoff_total / a_handoff_total, 4.5)

    def test_receipts_pass_public_clean_room_boundary(self) -> None:
        forbidden = re.compile(
            "("
            + "|".join(
                [
                    "/" + "Users/",
                    "/" + "home/",
                    "/" + "ven" + "dor/",
                    "file" + "://",
                    "side-" + "quests",
                    "saari" + "-co",
                ]
            )
            + ")",
            re.IGNORECASE,
        )
        for fname in SM8850_V81_RECEIPTS:
            text = (TWIN_RECEIPTS_DIR / fname).read_text(encoding="utf-8")
            self.assertIsNone(forbidden.search(text), f"boundary violation in {fname}")


if __name__ == "__main__":
    unittest.main()
