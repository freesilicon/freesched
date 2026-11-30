# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Clean-room unit tests for SM8850 shader-direct tiled AHardwareBuffer <-> v81 HMX VLA receipt."""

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
RECEIPT_NAME = "sm8850-v81-tiled-vla-abc-calibrated.json"


class TestSm8850V81TiledVlaReceipt(unittest.TestCase):
    def test_receipt_listed_mirrored_and_schema_valid(self) -> None:
        listed = set(fst.list_bundled_receipts())
        self.assertIn(RECEIPT_NAME, listed)
        twin_path = TWIN_RECEIPTS_DIR / RECEIPT_NAME
        pkg_path = PKG_RECEIPTS_DIR / RECEIPT_NAME
        self.assertTrue(twin_path.is_file(), f"missing {twin_path}")
        self.assertTrue(pkg_path.is_file(), f"missing {pkg_path}")
        self.assertTrue(
            filecmp.cmp(twin_path, pkg_path, shallow=False),
            f"{twin_path} and {pkg_path} must be byte-identical",
        )
        doc = fst.load_bundled_receipt(RECEIPT_NAME)
        self.assertEqual(fst.validate_calibration_receipt(doc), [])
        self.assertEqual(doc["target"], "sm8850-v81")
        self.assertEqual(len(doc["calibration_points"]), 6)

    def test_tiled_vla_speedups_subtimers_and_parity(self) -> None:
        doc = fst.load_bundled_receipt("sm8850-v81-tiled-vla-abc-calibrated")
        env = doc["hardware_envelope"]
        self.assertEqual(env["soc"], "SM8850")
        self.assertEqual(env["uid_tested"], 2000)
        self.assertEqual(env["selinux_enforce"], "1")
        self.assertEqual(env["transport_name"], "hap_mmap_arena_va")
        self.assertTrue(env["hvx_128b_vtcm_streaming"])
        self.assertTrue(env["l2fetch_prefetch"])
        self.assertTrue(env["hmx_used"])
        self.assertTrue(env["sync_fd_used"])

        r256 = env["ratios"]["m256"]
        r1024 = env["ratios"]["m1024"]
        self.assertGreater(r256["a_vs_b_speedup"], 2.4)
        self.assertGreater(r256["a_vs_c_speedup"], 2.6)
        self.assertGreater(r1024["a_vs_b_speedup"], 3.3)
        self.assertGreater(r1024["a_vs_c_speedup"], 3.7)
        self.assertGreater(r1024["a_vs_stage_c_baseline_speedup"], 11.0)

        pts = {p["name"]: p for p in doc["calibration_points"]}
        for pt in pts.values():
            self.assertEqual(pt["mismatches"], 0)
            self.assertLessEqual(pt["nmse"], 1e-5)

        a1024 = pts["sm8850_tiled_vla_zero_copy_shader_tiled_hmx_m1024_p50"]
        self.assertEqual(a1024["host_copy_bytes"], 0)
        self.assertLess(a1024["measured_hw_us"], 1700.0)
        self.assertGreater(a1024["fps"], 600.0)
        st = a1024["dsp_subtimers"]
        data_move_us = st["t_inv_us"] + st["t_a_load_us"] + st["t_c_store_us"] + st["t_flush_us"]
        self.assertLess(data_move_us, 200.0)

    def test_receipt_passes_public_clean_room_boundary(self) -> None:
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
        text = (TWIN_RECEIPTS_DIR / RECEIPT_NAME).read_text(encoding="utf-8")
        self.assertIsNone(forbidden.search(text))


if __name__ == "__main__":
    unittest.main()
