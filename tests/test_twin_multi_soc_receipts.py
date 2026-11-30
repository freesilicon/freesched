# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Clean-room unit tests for multi-SoC calibrated freesilicon-twin receipts."""

from __future__ import annotations

import copy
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

MULTI_SOC_RECEIPTS = {
    "qcs9075-hmx-fp16-calibrated.json": ("iq9075", 16),
    "qcs9075-vla-abc-calibrated.json": ("iq9075", 8),
    "iq8275-ventuno-q-calibrated.json": ("iq8275-ventuno-q", 24),
    "sm8850-v81-calibrated.json": ("sm8850-v81", 5),
}


class TestMultiSocTwinReceipts(unittest.TestCase):
    def test_bundled_receipt_listing_and_mirror_parity(self) -> None:
        listed = set(fst.list_bundled_receipts())
        for fname in MULTI_SOC_RECEIPTS:
            self.assertIn(fname, listed)
            twin_path = TWIN_RECEIPTS_DIR / fname
            pkg_path = PKG_RECEIPTS_DIR / fname
            self.assertTrue(twin_path.is_file(), f"missing {twin_path}")
            self.assertTrue(pkg_path.is_file(), f"missing {pkg_path}")
            self.assertTrue(
                filecmp.cmp(twin_path, pkg_path, shallow=False),
                f"{twin_path} and {pkg_path} must be byte-identical",
            )

    def test_all_four_receipts_validate_and_total_53_points(self) -> None:
        total_points = 0
        targets_seen = set()
        for fname, (expected_target, expected_count) in MULTI_SOC_RECEIPTS.items():
            doc = fst.load_bundled_receipt(fname)
            self.assertEqual(fst.validate_calibration_receipt(doc), [], fname)
            self.assertEqual(
                fst.validate_calibration_receipt(TWIN_RECEIPTS_DIR / fname),
                [],
                f"path validation failed for {fname}",
            )
            self.assertEqual(doc["target"], expected_target)
            pts = doc["calibration_points"]
            self.assertEqual(len(pts), expected_count, fname)
            total_points += len(pts)
            targets_seen.add(expected_target)
        self.assertEqual(total_points, 53)
        self.assertEqual(targets_seen, {"iq9075", "iq8275-ventuno-q", "sm8850-v81"})

    def test_qcs9075_hmx_and_vla_abc_envelope_facts(self) -> None:
        hmx = fst.load_bundled_receipt("qcs9075-hmx-fp16-calibrated")
        env = hmx["hardware_envelope"]
        self.assertEqual(env["htp_count_max"], 2)
        self.assertAlmostEqual(env["peak_tflops_fp16_dual"], 11.9533, places=3)
        self.assertTrue(env["hw_relu_verified"])

        vla = fst.load_bundled_receipt("qcs9075-vla-abc-calibrated")
        venv = vla["hardware_envelope"]
        self.assertTrue(venv["hmx_used"])
        self.assertTrue(venv["sync_fd_used"])
        m256 = venv["ratios_and_verdicts"]["m256"]
        m1024 = venv["ratios_and_verdicts"]["m1024"]
        # Heterogeneous split wins strongly against unsplit HTP-only and GPU-only.
        self.assertLess(m256["a_over_c1_p95"], 0.15)
        self.assertLess(m256["a_over_c2_p95"], 0.40)
        self.assertLess(m1024["a_over_c1_p95"], 0.15)
        self.assertLess(m1024["a_over_c2_p95"], 0.30)
        # Honest zero-copy vs CPU-staged gate recorded without spin.
        self.assertEqual(m256["win_verdict"], "KILL")
        self.assertEqual(m1024["win_verdict"], "KILL")
        for pt in vla["calibration_points"]:
            self.assertEqual(pt["mismatches"], 0)

    def test_ventuno_q_and_sm8850_envelope_facts(self) -> None:
        vq = fst.load_bundled_receipt("iq8275-ventuno-q-calibrated")
        vq_env = vq["hardware_envelope"]
        self.assertEqual(vq_env["soc"], "QCS8275")
        self.assertEqual(vq_env["htp_count_max"], 1)
        self.assertFalse(vq_env["has_cdsp1"])
        self.assertEqual(vq_env["non_root_uid_verified"], 1000)
        self.assertAlmostEqual(vq_env["peak_tflops_fp16_single"], 0.6799, places=4)
        self.assertTrue(vq_env["dmabuf_import_ok"])
        self.assertTrue(vq_env["sync_file_ok"])

        sm = fst.load_bundled_receipt("sm8850-v81-calibrated")
        sm_env = sm["hardware_envelope"]
        self.assertEqual(sm_env["soc"], "SM8850")
        self.assertEqual(sm_env["hvx_128b_units"], 8)
        self.assertTrue(sm_env["g1_direct_dev_eacces"])
        self.assertTrue(sm_env["g1_cdsprpc_unsigned_pd_ok"])
        self.assertTrue(sm_env["g2_3phdr_no_swiv_v73_v81_ok"])
        self.assertFalse(sm_env["g3_v73_hmx_forward_compat_on_v81"])
        self.assertTrue(sm_env["g4_ahb_vulkan_cdsp_zerocopy_ok"])
        self.assertLess(sm_env["g4_vk_sync_fd_p50_us"], 10.0)

    def test_loader_and_validator_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            fst.load_bundled_receipt("../evil.json")
        with self.assertRaises(FileNotFoundError):
            fst.load_bundled_receipt("nonexistent-receipt.json")

        base = fst.load_bundled_receipt("sm8850-v81-calibrated.json")

        bad_ver = copy.deepcopy(base)
        bad_ver["receipt_version"] = "wrong.v0"
        self.assertTrue(fst.validate_calibration_receipt(bad_ver))

        bad_meas = copy.deepcopy(base)
        bad_meas["calibration_points"][0]["measured_hw_us"] = -1.0
        self.assertTrue(fst.validate_calibration_receipt(bad_meas))

        dup_name = copy.deepcopy(base)
        dup_name["calibration_points"][1]["name"] = dup_name["calibration_points"][0]["name"]
        self.assertTrue(fst.validate_calibration_receipt(dup_name))

        bad_domain = copy.deepcopy(base)
        bad_domain["calibration_points"][0]["candidate"]["domain"] = "unknown"
        self.assertTrue(fst.validate_calibration_receipt(bad_domain))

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
                ]
            )
            + ")",
            re.IGNORECASE,
        )
        for fname in MULTI_SOC_RECEIPTS:
            text = (TWIN_RECEIPTS_DIR / fname).read_text(encoding="utf-8")
            self.assertIsNone(forbidden.search(text), f"boundary violation in {fname}")


if __name__ == "__main__":
    unittest.main()
