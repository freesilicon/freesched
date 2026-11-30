# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Calibrated QCS9075 (IQ-9075) 3-domain roofline accuracy and invariant tests."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import time
import unittest
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from freesilicon_twin import load_profile, score_kernel, validate_verdict, verify_sol_receipt  # noqa: E402
from freesilicon_twin.profiles import _validate_profile  # noqa: E402

CLI = REPO_ROOT / "twin" / "freesilicon-twin"
RECEIPT_TWIN = REPO_ROOT / "twin" / "receipts" / "qcs9075-iq9075-calibrated.json"
RECEIPT_PKG = PY_ROOT / "freesilicon_twin" / "data" / "receipts" / "qcs9075-iq9075-calibrated.json"


def _receipt_points():
    return json.loads(RECEIPT_TWIN.read_text(encoding="utf-8"))["calibration_points"]


def _htp_spec(**overrides):
    spec = {
        "op": "VLUT4_GEMV",
        "m": 1,
        "k": 1024,
        "n": 1024,
        "engine": "htp",
        "htp_count": 1,
        "dsp_threads": 1,
        "use_vtcm": True,
        "clock_mode": "turbo_plus",
        "include_rpc": False,
    }
    spec.update(overrides)
    return spec


class TestQCS9075CalibratedProfile(unittest.TestCase):
    def test_receipt_copies_identical_and_complete(self) -> None:
        self.assertEqual(
            RECEIPT_TWIN.read_text(encoding="utf-8"),
            RECEIPT_PKG.read_text(encoding="utf-8"),
        )
        doc = json.loads(RECEIPT_TWIN.read_text(encoding="utf-8"))
        self.assertEqual(doc["target"], "iq9075")
        self.assertEqual(doc["max_mape_pct"], 0.10)
        self.assertGreaterEqual(len(doc["calibration_points"]), 20)

    def test_profile_physical_envelope_and_legacy_fields(self) -> None:
        prof = load_profile("iq9075")
        self.assertEqual(prof["soc"], "iq9075")
        self.assertEqual(prof["schema_target"], "iq9075")
        self.assertEqual(prof["ram_bytes"], 36_000_000_000)
        self.assertTrue(prof["ecc"])
        self.assertEqual(prof["memory"], "LPDDR5")
        self.assertEqual(prof["gpu_name"], "Adreno 663")
        self.assertEqual(prof["htp_count"], 2)
        self.assertEqual(prof["htp_name"], "Hexagon HTP")
        self.assertEqual(prof["htp_tops_each"], 50.0)
        self.assertEqual(prof["tpu_tops"], 50.0)
        self.assertEqual(prof["gpu_gflops"], 1536.0)
        self.assertFalse(prof["sme2"])
        self.assertIsNone(prof["vendor_runtime"])
        self.assertEqual(prof["sram_limit_bytes"], 16777216)
        htp = prof["htp_calibration"]
        self.assertEqual(htp["vtcm_bytes_per_htp"], 8388608)
        self.assertEqual(htp["htp_count_max"], 2)
        self.assertEqual(htp["hvx_threads_per_htp_max"], 4)
        self.assertEqual(htp["clock_turbo_plus_mhz"], 1460.0)
        vk = prof["adreno_vulkan"]
        self.assertEqual(vk["subgroup_size"], 64)
        self.assertFalse(vk["has_storage_8bit"])
        self.assertTrue(vk["has_storage_16bit"])
        self.assertTrue(vk["has_int8_dot_product"])
        self.assertFalse(vk["has_coop_matrix"])
        self.assertIn("fastrpc_mem_map_us", prof["dmabuf_handoff"])
        self.assertEqual(prof["calibration"]["receipt"], "qcs9075-iq9075-calibrated.json")
        self.assertLess(prof["calibration"]["verified_error_pct"], 0.10)

    def test_profile_calibration_blocks_fail_closed(self) -> None:
        base = load_profile("iq9075")
        mutations = [
            lambda p: p["htp_calibration"].update({"lut4_gops_per_thread_vtcm": "fast"}),
            lambda p: p["htp_calibration"].update({"lut4_gops_per_thread_vtcm": -1.0}),
            lambda p: p["htp_calibration"].update({"lut4_gops_per_thread_vtcm": True}),
            lambda p: p["htp_calibration"].update({"clock_turbo_plus_mhz": float("inf")}),
            lambda p: p["htp_calibration"].update({"thread_contention_alpha": float("nan")}),
            lambda p: p["htp_calibration"].update({"vtcm_bytes_per_htp": 0}),
            lambda p: p["adreno_vulkan"].update({"has_storage_8bit": 1}),
            lambda p: p["adreno_vulkan"].update({"coalesced_bw_gbps": -1.0}),
            lambda p: p["adreno_vulkan"].update({"subgroup_size": "64"}),
            lambda p: p["dmabuf_handoff"].update({"fastrpc_mem_map_us": -5.0}),
            lambda p: p["dmabuf_handoff"].update({"reference_buffers": 0}),
            lambda p: p.update({"calibration": {"receipt": 123}}),
            lambda p: p.update({"htp_calibration": "tampered"}),
        ]
        for mutate in mutations:
            tampered = copy.deepcopy(base)
            mutate(tampered)
            with self.assertRaises(ValueError):
                _validate_profile(tampered, "iq9075")
        _validate_profile(base, "iq9075")

    def test_all_silicon_points_overall_and_per_domain_mape(self) -> None:
        points = _receipt_points()
        errors = []
        by_group = defaultdict(list)
        for point in points:
            receipt = score_kernel(point["candidate"], target="iq9075")
            self.assertTrue(receipt.valid, f"{point['name']}: {receipt.fault_reason}")
            self.assertGreater(receipt.reward, 0.0, point["name"])
            self.assertEqual(validate_verdict(receipt.to_verdict()), [], point["name"])
            self.assertIsNotNone(receipt.twin_error_pct, point["name"])
            err = abs(receipt.latency_us - point["measured_hw_us"]) / point["measured_hw_us"]
            self.assertAlmostEqual(err, receipt.twin_error_pct, delta=1e-3)
            errors.append(err)
            by_group[point["group"]].append(err)
        overall = sum(errors) / len(errors)
        self.assertLess(overall, 0.05, f"overall MAPE {overall:.4f}")
        for group in (
            "htp_vtcm",
            "htp_ddr_turbo",
            "htp_ddr_default",
            "htp_wall_rpc",
            "adreno_vulkan",
            "dmabuf_3way",
        ):
            group_errors = by_group[group]
            self.assertTrue(group_errors, group)
            mape = sum(group_errors) / len(group_errors)
            self.assertLess(mape, 0.10, f"{group} MAPE {mape:.4f}")

    def test_htp_physical_invariants(self) -> None:
        one_htp = score_kernel(_htp_spec(m=16, htp_count=1, dsp_threads=1), target="iq9075")
        two_htp = score_kernel(_htp_spec(m=16, htp_count=2, dsp_threads=1), target="iq9075")
        self.assertTrue(one_htp.valid and two_htp.valid)
        dual_speedup = one_htp.latency_us / two_htp.latency_us
        self.assertTrue(1.9 <= dual_speedup <= 2.1, dual_speedup)

        one_thread = score_kernel(_htp_spec(m=16, htp_count=1, dsp_threads=1), target="iq9075")
        four_threads = score_kernel(_htp_spec(m=16, htp_count=1, dsp_threads=4), target="iq9075")
        thread_speedup = one_thread.latency_us / four_threads.latency_us
        self.assertTrue(3.4 <= thread_speedup <= 3.7, thread_speedup)

        turbo = score_kernel(_htp_spec(use_vtcm=False, clock_mode="turbo_plus"), target="iq9075")
        default = score_kernel(_htp_spec(use_vtcm=False, clock_mode="default"), target="iq9075")
        self.assertLess(turbo.latency_us, default.latency_us)

        wall = score_kernel(_htp_spec(include_rpc=True), target="iq9075")
        dsp_only = score_kernel(_htp_spec(include_rpc=False), target="iq9075")
        self.assertGreater(wall.latency_us, dsp_only.latency_us)
        self.assertTrue(wall.checks["vtcm_resident"])
        self.assertEqual(wall.checks["decode_dev"], "HTP")

    def test_vtcm_overflow_crosses_to_ddr(self) -> None:
        single_overflow = score_kernel(
            _htp_spec(k=4096, n=4096, htp_count=1), target="iq9075"
        )
        self.assertTrue(single_overflow.valid)
        self.assertFalse(single_overflow.checks["vtcm_resident"])
        dual_resident = score_kernel(
            _htp_spec(k=4096, n=4096, htp_count=2), target="iq9075"
        )
        self.assertTrue(dual_resident.valid)
        self.assertTrue(dual_resident.checks["vtcm_resident"])
        dual_overflow = score_kernel(
            _htp_spec(k=8192, n=4096, htp_count=2), target="iq9075"
        )
        self.assertTrue(dual_overflow.valid)
        self.assertFalse(dual_overflow.checks["vtcm_resident"])
        for receipt in (single_overflow, dual_resident, dual_overflow):
            self.assertEqual(validate_verdict(receipt.to_verdict()), [])

    def test_fail_closed_invalid_calibrated_specs(self) -> None:
        bad_specs = [
            _htp_spec(htp_count=3),
            _htp_spec(htp_count=0),
            _htp_spec(dsp_threads=5),
            _htp_spec(dsp_threads=0),
            _htp_spec(engine="unknown_engine"),
            _htp_spec(clock_mode="overclocked"),
            _htp_spec(use_vtcm="yes"),
        ]
        for spec in bad_specs:
            receipt = score_kernel(spec, target="iq9075")
            self.assertFalse(receipt.valid, spec)
            self.assertLess(receipt.reward, 0.0, spec)
            self.assertEqual(validate_verdict(receipt.to_verdict()), [], spec)

    def test_adreno_rejects_storage_8bit_fail_closed(self) -> None:
        receipt = score_kernel(
            {
                "op": "GEMM",
                "m": 1,
                "k": 1024,
                "n": 1024,
                "dtype": "INT8",
                "engine": "adreno_vk",
                "require_storage_8bit": True,
            },
            target="iq9075",
        )
        self.assertFalse(receipt.valid)
        self.assertLess(receipt.reward, 0.0)
        self.assertEqual(validate_verdict(receipt.to_verdict()), [])
        self.assertTrue(
            any(d.get("code") == "UNSUPPORTED_FEATURE" for d in receipt.diagnostics)
        )

    def test_absurd_dimensions_stay_bounded_and_schema_valid(self) -> None:
        receipt = score_kernel(
            _htp_spec(m=10**400, k=10**400, n=10**400), target="iq9075"
        )
        self.assertEqual(validate_verdict(receipt.to_verdict()), [])
        self.assertTrue(math.isfinite(receipt.latency_us))
        self.assertFalse(receipt.checks["vtcm_resident"])

    def test_legacy_iq9075_decode_unchanged(self) -> None:
        receipt = score_kernel(
            {"op": "DECODE_GEMV", "m": 1, "k": 64, "n": 64}, target="iq9075"
        )
        self.assertTrue(receipt.valid)
        self.assertGreater(receipt.reward, 0.0)
        self.assertEqual(receipt.checks["decode_dev"], "HTP")
        self.assertEqual(validate_verdict(receipt.to_verdict()), [])

    def test_verify_sol_receipt_api_and_cli(self) -> None:
        res = verify_sol_receipt(target="iq9075")
        self.assertTrue(res["valid"], res.get("errors"))
        self.assertEqual(res["target"], "iq9075")
        self.assertGreaterEqual(res["num_points"], 20)
        self.assertLess(res["mape_pct"], 0.05)
        self.assertLess(res["max_mape_pct"], 0.11)
        for mape in res["per_domain_mape_pct"].values():
            self.assertLess(mape, 0.10)
        by_path = verify_sol_receipt(RECEIPT_TWIN)
        self.assertTrue(by_path["valid"])

        default_res = verify_sol_receipt()
        self.assertTrue(default_res["valid"])

        cli = subprocess.run(
            [sys.executable, str(CLI), "verify-receipt", "--target", "iq9075"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        cli_res = json.loads(cli.stdout.decode("utf-8"))
        self.assertTrue(cli_res["valid"])
        self.assertAlmostEqual(cli_res["mape_pct"], res["mape_pct"], places=6)

        cli_path = subprocess.run(
            [sys.executable, str(CLI), "verify-receipt", "--receipt", str(RECEIPT_TWIN)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        self.assertTrue(json.loads(cli_path.stdout.decode("utf-8"))["valid"])

    def test_determinism_and_throughput(self) -> None:
        spec = _htp_spec(m=16, htp_count=2, dsp_threads=4, include_rpc=True)
        first = score_kernel(spec, target="iq9075")
        second = score_kernel(dict(spec), target="iq9075")
        self.assertEqual(first.latency_us, second.latency_us)
        self.assertEqual(first.reward, second.reward)
        self.assertTrue(math.isfinite(first.latency_us))
        start = time.perf_counter()
        n = 200
        for _ in range(n):
            score_kernel(spec, target="iq9075")
        elapsed = time.perf_counter() - start
        evals_per_min = n / elapsed * 60.0
        self.assertGreaterEqual(evals_per_min, 1000.0)


if __name__ == "__main__":
    unittest.main()
