"""Integration tests for the unified freesilicon-twin CLI and REWARD-SCHEMA.json contract."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import freesilicon_twin as fst  # noqa: E402
TWIN_DIR = REPO_ROOT / "twin"
CLI = TWIN_DIR / "freesilicon-twin"
SCHEMA = TWIN_DIR / "REWARD-SCHEMA.json"


class TestFreeSiliconTwin(unittest.TestCase):
    def test_serial_fabric_and_opp_policy(self) -> None:
        self.assertEqual(fst.eval_serial_bus_bw_gbps(iter([54.0, 19.0, 21.0])), 19.0)
        for buses in ([], [20.0, 0], [-1.0, 30.0], [True], [math.inf], [math.nan]):
            with self.subTest(buses=buses):
                self.assertEqual(fst.eval_serial_bus_bw_gbps(buses), 0.0)
        ladder = [
            {"freq_mhz": 125, "fp16_gflops": 70, "watts": 0.8, "mem_bw_gbps": 5},
            {"freq_mhz": 250, "fp16_gflops": 200, "watts": 1.2, "fabric_watts": 0.2,
             "mem_bw_gbps": 48, "serial_bus_bw_gbps": [27, 20, 23]},
            {"freq_mhz": 375, "fp16_gflops": 300, "watts": 2.7, "mem_bw_gbps": 25},
            {"freq_mhz": 500, "fp16_gflops": 400, "watts": 4, "fabric_watts": 2,
             "mem_bw_gbps": 16},
        ]
        for policy, mhz in (("peak", 500), ("efficiency", 250), ("balanced", 375)):
            self.assertEqual(fst.select_opp_point(ladder, policy)["freq_mhz"], mhz)
        self.assertEqual(fst.select_opp_point(ladder, memory_bound=True)["freq_mhz"], 375)
        self.assertEqual(fst.select_opp_point(ladder, "efficiency")["mem_bw_gbps"], 20)
        self.assertIsNone(fst.select_opp_point([]))
        self.assertIsNone(fst.select_opp_point([{"freq_mhz": 25, "fp16_gflops": 80}], "efficiency"))

    def test_multi_overlay_composition_cli_and_environment(self) -> None:
        base = fst.load_profile("host-mock")
        first = {
            "schema_target": "host_mock",
            "gpu_gflops": 200,
            "gpu_gops_int8_dot4x8": 100,
            "mif_floor_characterization": {"serial_bus_bw_gbps": [40, 18, 26]},
        }
        second = {
            "gpu_gflops": 400,
            "gpu_opp_ladder": [
                {"freq_mhz": 100, "fp16_gflops": 200, "watts": 1.0},
                {"freq_mhz": 300, "fp16_gflops": 400, "watts": 4.0},
            ],
        }
        composed = fst.apply_profile_overlays(base, (first, second))
        self.assertEqual(composed, fst.apply_profile_overlay(fst.apply_profile_overlay(base, first), second))
        self.assertEqual(composed["gpu_gflops"], 400)
        self.assertEqual(composed["gpu_gops_int8_dot4x8"], 100)
        composed["gpu_opp_ladder"][0]["freq_mhz"] = 1
        self.assertEqual(second["gpu_opp_ladder"][0]["freq_mhz"], 100)
        self.assertNotIn("gpu_opp_ladder", base)

        bad_overlays = (
            {"schema_target": "laguna"},
            {"schema_target": 4},
            {"opp_policy": "fastest"},
            {"prefer_fp16_dequant": 1},
            {"gpu_gops_int8_dot4x8": math.nan},
            {"eff_bw_ratio_concurrent_gpu_cpu": 1.1},
            {"tpu_weight_stream_peak_gbps": -5},
            {"gpu_opp_ladder": [{"freq_mhz": 100, "serial_bus_bw_gbps": [10, 0]}]},
            {"tpu_opp_ladder": [{"tpu_freq_hz": 1000000, "tops": "invalid"}]},
            {"precision_summary": []},
            {"mif_floor_characterization": {"mif_tier_knee_300mhz": [{"gemv_gbps": "invalid"}]}},
            {"odpm": {"measurement": math.inf}},
        )
        for bad in bad_overlays:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fst.apply_profile_overlays(base, [first, bad, second])
        with self.assertRaises(ValueError):
            fst.apply_profile_overlays(base, [{"gpu_gflops": -1}, second])

        with tempfile.TemporaryDirectory() as td:
            paths = [Path(td) / name for name in ("first.json", "second.json", "invalid.json")]
            for path, overlay in zip(paths, (first, second, bad_overlays[2])):
                path.write_text(json.dumps(overlay), encoding="utf-8")
            expected = fst.apply_profile_overlays(base, (first, second))
            for separator in (",", os.pathsep):
                with patch.dict(os.environ, {"FREESILICON_TWIN_OVERLAY": separator.join(map(str, paths[:2]))}):
                    self.assertEqual(fst.load_profile("host-mock"), expected)
            command = [sys.executable, "-m", "freesilicon_twin.cli", "--profile-overlay", str(paths[0]),
                       "sched", "--target", "host-mock", "--profile-overlay", str(paths[1]),
                       "--opp-policy", "efficiency"]
            env = {**os.environ, "PYTHONPATH": str(PY_ROOT)}
            result = subprocess.run(command, capture_output=True, text=True, check=True, env=env)
            verdict = json.loads(result.stdout)
            self.assertEqual(verdict["checks"]["selected_opp_mhz"], 100)
            self.assertEqual(verdict["checks"]["precision_mode"], "fp16_dequant")
            self.assertEqual(fst.validate_verdict(verdict), [])
            result = subprocess.run([*command, "--profile-overlay", str(paths[2])],
                                    capture_output=True, text=True, env=env)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(result.stdout)["diagnostics"][0]["code"], "INVALID_PROFILE_OVERLAY")

    def test_quantized_gpu_opp_latency_energy_and_precision(self) -> None:
        spec = {"op": "PREFILL_GEMM", "m": 256, "k": 256, "n": 256, "dtype": "Q4_0"}
        overlay = {
            "gpu_gflops": 400.0,
            "gpu_gops_int8_dot4x8": 100.0,
            "gpu_opp_ladder": [
                {"gpu_freq_hz": 200000000, "kernels": {
                    "fp16": {"metric_value": 200, "gpu_watts": 1.0, "gmc_watts": 0.25},
                    "int8": {"metric_value": 50}, "gemv": {"metric_value": 20, "gpu_watts": 2},
                }},
                {"freq_mhz": 600, "fp16_gflops": 400, "int8_gops": 100, "watts": 4.0,
                 "fabric_watts": 0.5, "serial_bus_bw_gbps": [40, 25, 30]},
            ],
        }
        peak = fst.score_kernel(spec, target="host-mock", profile_overlay=overlay)
        knee = fst.score_kernel({**spec, "opp_policy": "efficiency"}, target="host-mock", profile_overlay=overlay)
        self.assertTrue(peak.valid and knee.valid)
        self.assertEqual(peak.checks["selected_opp_mhz"], 600)
        self.assertEqual(knee.checks["selected_opp_mhz"], 200)
        for receipt, watts in ((peak, 4.5), (knee, 1.25)):
            self.assertEqual(receipt.checks["precision_mode"], "fp16_dequant")
            self.assertEqual(receipt.checks["est_watts"], watts)
            self.assertAlmostEqual(receipt.checks["est_energy_mj"], receipt.latency_us * watts / 1000, places=5)
        self.assertLess(peak.latency_us, knee.latency_us)
        self.assertLess(knee.checks["est_energy_mj"], peak.checks["est_energy_mj"])

        fast_dot = {"gpu_gflops": 400.0, "gpu_gops_int8_dot4x8": 800.0}
        dot = fst.score_kernel(spec, target="host-mock", profile_overlay=fast_dot)
        forced = fst.score_kernel(spec, target="host-mock",
                                  profile_overlay={**fast_dot, "prefer_fp16_dequant": True})
        self.assertEqual(dot.checks["precision_mode"], "int8_dot")
        self.assertEqual(forced.checks["precision_mode"], "fp16_dequant")
        self.assertLess(dot.latency_us, forced.latency_us)
        bad_policy = fst.score_kernel({**spec, "opp_policy": "invalid"}, target="host-mock")
        self.assertEqual(bad_policy.diagnostics[0]["field"], "opp_policy")

    def test_tpu_sram_weight_streaming_threshold(self) -> None:
        spec = {"op": "DECODE_GEMV", "k": 128, "n": 256, "dtype": "I8"}
        overlay = {"sram_limit_bytes": 32768, "tpu_weight_stream_peak_gbps": 7.5}
        resident = fst.score_kernel(spec, target="host-mock", profile_overlay=overlay)
        spilled = fst.score_kernel({**spec, "n": 257}, target="host-mock", profile_overlay=overlay)
        self.assertTrue(resident.valid and spilled.valid)
        self.assertNotIn("sram_cliff_hit", resident.checks)
        self.assertTrue(spilled.checks["sram_cliff_hit"])
        self.assertEqual(spilled.checks["effective_bw_gbps"], 7.5)
        self.assertGreater(spilled.latency_us, resident.latency_us)
        overflow = fst.score_kernel({**spec, "n": 257, "sram_bytes": 32769},
                                    target="host-mock", profile_overlay=overlay)
        self.assertFalse(overflow.valid)
        self.assertTrue(overflow.fault_reason.startswith("SRAM_OVERFLOW"))

    def test_schema_file_valid_json(self) -> None:
        doc = json.loads(SCHEMA.read_text(encoding="utf-8"))
        self.assertEqual(doc["properties"]["schema_version"]["const"], "freesilicon.twin.v1")
        for req in (
            "schema_version",
            "domain",
            "target",
            "workload",
            "pass",
            "reward",
            "fault_reason",
            "eval_ms",
            "checks",
        ):
            self.assertIn(req, doc["required"])
        domains = set(doc["properties"]["domain"]["enum"])
        self.assertTrue({"freecs", "freeusc", "freetile", "dgc0", "freesched"}.issubset(domains))
        for sol_field in (
            "bytes_moved",
            "flops",
            "sol_floor_us",
            "twin_pred_us",
            "measured_hw_us",
            "pct_sol",
            "twin_error_pct",
        ):
            self.assertIn(sol_field, doc["properties"])

    def test_unified_self_test(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(CLI), "self-test"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        res = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(res["self_test"], "PASS")
        self.assertEqual(res["schema_version"], "freesilicon.twin.v1")
        self.assertEqual(res["schema_errors"], 0)
        self.assertTrue(res["engines_available"]["freesched"])
        self.assertGreaterEqual(res["mixed_batch_passed"], 3)
        self.assertGreaterEqual(res["mixed_batch_intentional_fails"], 2)

    def test_freesched_jsonl_rl_batch_and_schema_validation(self) -> None:
        batch = [
            {"domain": "freesched", "target": "laguna", "workload": "rl-laguna-ok", "m_prefill": 512, "m_decode": 1},
            {"domain": "freesched", "target": "malibu", "workload": "rl-malibu-ok", "m_prefill": 512, "m_decode": 1},
            {"domain": "freesched", "target": "laguna", "workload": "rl-degraded-no-tpu", "tpu_online": False},
            {"domain": "freesched", "target": "laguna", "workload": "rl-copy-violation", "fallback_copies": 3},
            {"domain": "freesched", "target": "malibu", "workload": "rl-ownership-race", "ownership_race": True},
            {"domain": "freesched", "target": "laguna", "workload": "rl-sram-overflow", "sram_bytes": 8 * 1024 * 1024},
        ]
        stdin_data = "\n".join(json.dumps(x) for x in batch) + "\n"
        proc = subprocess.run(
            [sys.executable, str(CLI), "eval", "--jsonl"],
            input=stdin_data.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), len(batch))

        val_proc = subprocess.run(
            [sys.executable, str(CLI), "validate-verdict", "-"],
            input=proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        val_res = json.loads(val_proc.stdout.decode("utf-8"))
        self.assertTrue(val_res["valid"])
        self.assertEqual(val_res["checked"], len(batch))

        verdicts = [json.loads(ln) for ln in lines]
        self.assertTrue(verdicts[0]["pass"])
        self.assertGreater(verdicts[0]["reward"], 0.0)
        self.assertEqual(verdicts[0]["checks"]["prefill_dev"], "GPU_VK")
        self.assertEqual(verdicts[0]["checks"]["attn_dev"], "CPU_NEON")
        self.assertEqual(verdicts[0]["checks"]["decode_dev"], "TPU")

        self.assertTrue(verdicts[1]["pass"])
        self.assertEqual(verdicts[1]["checks"]["attn_dev"], "CPU_SME2")

        self.assertTrue(verdicts[2]["pass"])
        self.assertTrue(verdicts[2]["checks"]["degraded"])

        self.assertFalse(verdicts[3]["pass"])
        self.assertLess(verdicts[3]["reward"], 0.0)
        self.assertIn("ZERO_COPY_VIOLATION", verdicts[3]["fault_reason"])

        self.assertFalse(verdicts[4]["pass"])
        self.assertLess(verdicts[4]["reward"], 0.0)
        self.assertIn("DMABUF_OWNERSHIP_RACE", verdicts[4]["fault_reason"])

        self.assertFalse(verdicts[5]["pass"])
        self.assertLess(verdicts[5]["reward"], 0.0)
        self.assertIn("SRAM_OVERFLOW", verdicts[5]["fault_reason"])

    def test_validate_verdict_multi_domain_and_rejection(self) -> None:
        valid_records = [
            {
                "schema_version": "freesilicon.twin.v1",
                "domain": "freecs",
                "target": "volcanic-dxt-48-1536",
                "workload": "cdm-smoke",
                "pass": True,
                "reward": 0.99,
                "fault_reason": None,
                "eval_ms": 0.02,
                "checks": {"cccb_header_bytes": 16},
            },
            {
                "schema_version": "freesilicon.twin.v1",
                "domain": "freeusc",
                "target": "volcanic-dxt-48-1536",
                "workload": "fma32",
                "pass": True,
                "reward": 0.997,
                "nmse": 0.0,
                "max_abs_err": 0.0,
                "fault_reason": None,
                "eval_ms": 3.1,
                "checks": {"lanes_matched": 128},
            },
            {
                "schema_version": "freesilicon.twin.v1",
                "domain": "freetile",
                "target": "buenos-a0",
                "workload": "swiglu",
                "pass": True,
                "reward": 0.94,
                "sram_bytes": 512000,
                "sram_limit_bytes": 786432,
                "fault_reason": None,
                "eval_ms": 1.2,
                "checks": {"chunks": 11},
            },
            {
                "schema_version": "freesilicon.twin.v1",
                "domain": "dgc0",
                "target": "malibu",
                "workload": "dgc0-integrity",
                "pass": False,
                "reward": -0.9,
                "fault_reason": "BAD_MAGIC",
                "eval_ms": 0.1,
                "checks": {"magic_ok": False},
            },
        ]
        proc = subprocess.run(
            [sys.executable, str(CLI), "validate-verdict", "-"],
            input=json.dumps(valid_records).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        res = json.loads(proc.stdout.decode("utf-8"))
        self.assertTrue(res["valid"])
        self.assertEqual(res["checked"], 4)

        bad_record = dict(valid_records[0])
        bad_record["reward"] = 2.5  # out of [-1.0, 1.0]
        bad_proc = subprocess.run(
            [sys.executable, str(CLI), "validate-verdict", "-"],
            input=json.dumps(bad_record).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertNotEqual(bad_proc.returncode, 0)
        bad_res = json.loads(bad_proc.stdout.decode("utf-8"))
        self.assertFalse(bad_res["valid"])

    def test_native_sched_if_built(self) -> None:
        bench_bin = REPO_ROOT / "build" / "bench_heterogeneous"
        if not bench_bin.is_file():
            bench_bin = REPO_ROOT / "build-cmake" / "bench_heterogeneous"
        if not bench_bin.is_file():
            self.skipTest("bench_heterogeneous not built")
        proc = subprocess.run(
            [sys.executable, str(CLI), "--freesched-bin", str(bench_bin), "sched", "--target", "malibu", "--native"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        verdict = json.loads(proc.stdout.decode("utf-8"))
        self.assertTrue(verdict["pass"])
        self.assertTrue(verdict["checks"]["native_binary_verified"])
        self.assertEqual(verdict["checks"]["fallback_copies"], 0)
        self.assertGreater(verdict["checks"]["zero_copy_handoffs"], 0)

    def test_sol_calibration_receipt_swiglu_b1(self) -> None:
        receipt = TWIN_DIR / "receipts" / "tensor-g5-swiglu-b1.json"
        self.assertTrue(receipt.is_file())
        proc = subprocess.run(
            [sys.executable, str(CLI), "verify-receipt", str(receipt)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        res = json.loads(proc.stdout.decode("utf-8"))
        self.assertTrue(res["valid"], f"receipt errors: {res['errors']}")
        a = res["schedule_a"]
        b = res["schedule_b"]
        self.assertEqual(b["flops"], 5314560)
        self.assertEqual(b["bytes_moved"], 2669952)
        self.assertAlmostEqual(b["sol_floor_us"], 55.624, places=2)
        self.assertEqual(b["measured_hw_us"], 114.0)
        self.assertGreater(b["pct_sol"], a["pct_sol"])
        self.assertLess(b["twin_pred_us"], a["twin_pred_us"])
        self.assertLess(b["twin_error_pct"], 0.05)
        self.assertGreater(res["ab_delta"]["twin_speedup"], 1.4)
        self.assertEqual(len(res["cross_shape_validation"]), 1)
        self.assertLess(res["cross_shape_validation"][0]["twin_error_pct"], 0.05)

    def test_sol_schema_rejects_out_of_range_pct_sol(self) -> None:
        bad = {
            "schema_version": "freesilicon.twin.v1",
            "domain": "freesched",
            "target": "laguna",
            "workload": "bad-sol",
            "pass": True,
            "reward": 0.9,
            "fault_reason": None,
            "eval_ms": 0.01,
            "pct_sol": 1.25,
            "checks": {},
        }
        proc = subprocess.run(
            [sys.executable, str(CLI), "validate-verdict", "-"],
            input=json.dumps(bad).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_bench_throughput_gate(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(CLI), "bench", "--freesched", "2000"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        res = json.loads(proc.stdout.decode("utf-8"))
        self.assertTrue(res["all_gates_pass"])
        self.assertGreaterEqual(res["engines"]["freesched-twin"]["evals_per_min"], 1000.0)

    def test_synthetic_thermal_rail_and_overlay_loader(self) -> None:
        # Generic synthetic linear & exponential models (no SoC-specific coefficients)
        lin_rail = {
            "sensor": "GPU_SYNTH",
            "model": "linear",
            "parameters": {"t0_c": 40.0, "p0_w": 2.0, "k_t_w_per_c": 0.01},
        }
        exp_rail = {
            "sensor": "TPU_SYNTH",
            "model": "exp",
            "parameters": {"t0_c": 50.0, "p_dyn_w": 0.5, "p_leak0_w": 0.25, "alpha_per_c": 0.04},
        }
        self.assertAlmostEqual(fst.eval_thermal_rail_watts(lin_rail, temp_c=60.0), 2.2, places=6)
        self.assertAlmostEqual(
            fst.eval_thermal_rail_watts(exp_rail, temp_c=70.0),
            0.5 + 0.25 * math.exp(0.04 * 20.0),
            places=6,
        )

        # Additive sub-rails without VSYS_ALL vs non-double-counted VSYS_ALL rail
        synth_overlay = {
            "schema_target": "laguna",
            "eff_bw_ratio": 0.75,
            "thermal_power_model": {
                "schema": "freesilicon.thermal_leakage.v1",
                "rails": {
                    "VDD_GPU": lin_rail,
                    "VDD_TPU": exp_rail,
                    "VSYS_ALL": {
                        "sensor": "SOC_SYNTH",
                        "model": "linearized",
                        "parameters": {"t_ref_c": 30.0, "p_dyn_w": 8.0, "p_leak0_w": 1.0, "slope_w_per_c": 0.05},
                    },
                },
            },
        }
        base_before = fst.load_profile("laguna")
        with tempfile.TemporaryDirectory() as td:
            ov_path = Path(td) / "synth_overlay.json"
            ov_path.write_text(json.dumps(synth_overlay), encoding="utf-8")

            overlaid = fst.load_profile("laguna", profile_overlay=ov_path)
            self.assertEqual(overlaid["eff_bw_ratio"], 0.75)
            # Bundled defaults remain completely untouched
            self.assertEqual(fst.load_profile("laguna")["eff_bw_ratio"], base_before["eff_bw_ratio"])
            self.assertNotIn("thermal_power_model", base_before)

            # CLI --profile-overlay + --temps-json
            temps_arg = json.dumps({"GPU_SYNTH": 60.0, "TPU_SYNTH": 70.0, "SOC_SYNTH": 50.0})
            proc = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--profile-overlay",
                    str(ov_path),
                    "sched",
                    "--target",
                    "laguna",
                    "--temps-json",
                    temps_arg,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            verdict = json.loads(proc.stdout.decode("utf-8"))
            self.assertTrue(verdict["pass"])
            self.assertEqual(fst.validate_verdict(verdict), [])
            # VSYS_ALL at 50C: (8+1) + 0.05*(50-30) = 10.0 W (not double-counted with VDD_GPU/TPU)
            self.assertAlmostEqual(verdict["est_watts"], 10.0, places=5)
            self.assertAlmostEqual(verdict["checks"]["rail_watts"]["VDD_GPU"], 2.2, places=5)
            self.assertAlmostEqual(
                verdict["checks"]["rail_watts"]["VDD_TPU"],
                0.5 + 0.25 * math.exp(0.8),
                places=5,
            )

            # Env var FREESILICON_TWIN_OVERLAY + --temp-c on eval --jsonl
            env = dict(os.environ)
            env["FREESILICON_TWIN_OVERLAY"] = str(ov_path)
            cand = json.dumps({"domain": "freesched", "target": "laguna", "workload": "env-overlay"}) + "\n"
            proc_env = subprocess.run(
                [sys.executable, str(CLI), "eval", "--jsonl", "--temp-c", "50.0"],
                input=cand.encode("utf-8"),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            env_verdict = json.loads(proc_env.stdout.decode("utf-8").splitlines()[0])
            self.assertTrue(env_verdict["pass"])
            self.assertAlmostEqual(env_verdict["checks"]["rail_watts"]["VDD_GPU"], 2.1, places=5)
            self.assertAlmostEqual(env_verdict["est_watts"], 10.0, places=5)

    def test_overlay_and_thermal_fail_closed_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_target_ov = Path(td) / "wrong_target.json"
            bad_target_ov.write_text(json.dumps({"schema_target": "malibu", "eff_bw_ratio": 0.5}), encoding="utf-8")
            with self.assertRaises(ValueError):
                fst.load_profile("laguna", profile_overlay=bad_target_ov)

            missing_ov = Path(td) / "does_not_exist.json"
            proc_bad = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--profile-overlay",
                    str(missing_ov),
                    "sched",
                    "--target",
                    "laguna",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.assertNotEqual(proc_bad.returncode, 0)
            bad_v = json.loads(proc_bad.stdout.decode("utf-8"))
            self.assertFalse(bad_v["pass"])
            self.assertLess(bad_v["reward"], 0.0)
            self.assertEqual(bad_v["diagnostics"][0]["code"], "INVALID_PROFILE_OVERLAY")

        # Invalid temperature & unsupported rail model fail closed
        with self.assertRaises(ValueError):
            fst.eval_thermal_rail_watts({"model": "cubic", "parameters": {"p0_w": 1.0}}, temp_c=50.0)
        bad_temp_v = fst.score_kernel({"op": "GEMM", "m": 64, "k": 64, "n": 64, "temp_c": float("nan")}, target="laguna")
        self.assertFalse(bad_temp_v.valid)
        self.assertLess(bad_temp_v.reward, 0.0)

    def test_directional_riif_handoff_asymmetry_and_kthread_quirk(self) -> None:
        dir_overlay = {
            "schema_target": "malibu",
            "handoff_us": 10.0,
            "directional_handoff_us": {
                "tpu->gpu": 6.0,
                "gpu->tpu": 14.0,
                "gpu->cpu": 9.0,
                "cpu->tpu": 11.0,
            },
            "iif_kthread_quirk": True,
            "iif_kthread_penalty_us": 18.0,
        }
        overlaid = fst.load_profile("malibu", profile_overlay=dir_overlay)

        tpu_to_gpu = fst.eval_directional_handoff_us(overlaid, "TPU", "GPU_VK")
        gpu_to_tpu = fst.eval_directional_handoff_us(overlaid, "GPU_VK", "TPU")
        gpu_to_tpu_fixed = fst.eval_directional_handoff_us(overlaid, "GPU_VK", "TPU", iif_kthread_quirk=False)

        self.assertEqual(tpu_to_gpu["base_us"], 6.0)
        self.assertEqual(tpu_to_gpu["kthread_penalty_us"], 0.0)
        self.assertEqual(tpu_to_gpu["total_us"], 6.0)

        self.assertEqual(gpu_to_tpu["base_us"], 14.0)
        self.assertEqual(gpu_to_tpu["kthread_penalty_us"], 18.0)
        self.assertEqual(gpu_to_tpu["total_us"], 32.0)
        self.assertEqual(gpu_to_tpu_fixed["total_us"], 14.0)

        # Evaluate via score_kernel with explicit handoff_edges + iif_kthread_quirk toggle
        res_quirk = fst.score_kernel(
            {
                "op": "GEMM",
                "m": 64,
                "k": 64,
                "n": 64,
                "handoff_edges": ["gpu->tpu", "tpu->gpu"],
                "iif_kthread_quirk": True,
            },
            target="malibu",
            profile_overlay=dir_overlay,
        )
        res_clean = fst.score_kernel(
            {
                "op": "GEMM",
                "m": 64,
                "k": 64,
                "n": 64,
                "handoff_edges": ["gpu->tpu", "tpu->gpu"],
                "iif_kthread_quirk": False,
            },
            target="malibu",
            profile_overlay=dir_overlay,
        )
        self.assertTrue(res_quirk.valid and res_clean.valid)
        self.assertAlmostEqual(res_quirk.checks["handoff_total_us"], 38.0, places=5)
        self.assertAlmostEqual(res_clean.checks["handoff_total_us"], 20.0, places=5)
        self.assertAlmostEqual(res_quirk.latency_us - res_clean.latency_us, 18.0, places=2)


if __name__ == "__main__":
    unittest.main()
