#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Schema, semantic, and redaction tests for freesched.bench.v1 receipts."""

import copy
import json
import re
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from test_android_wedge_schemas import validate_json_schema

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "freesched.bench.v1.schema.json"
VALID_EXAMPLE = REPO_ROOT / "schemas" / "examples" / "freesched.bench.v1.valid.json"
INVALID_DIAG_EXAMPLE = (
    REPO_ROOT / "schemas" / "examples" / "freesched.bench.v1.invalid_diagnostic.json"
)

FORBIDDEN_KEY_NAMES = {"android_id", "serial", "device_serial", "imei", "ro_serialno"}
FORBIDDEN_TEXT_PATTERNS = [
    re.compile(r"/" r"Users/"),
    re.compile(r"/" r"home/"),
    re.compile(r"/sdcard/"),
    re.compile(r"/storage/emulated/"),
    re.compile(r"/" r"data/local/tmp/"),
    re.compile(r"content://"),
]


def _walk_values(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in FORBIDDEN_KEY_NAMES:
                raise AssertionError(f"{path}: forbidden identifier key {k!r}")
            yield from _walk_values(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_values(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def validate_bench_receipt(instance, schema):
    """Validate structure (Draft 2020-12 subset), redaction, and semantic invariants."""
    validate_json_schema(instance, schema)

    for path, val in _walk_values(instance):
        for pat in FORBIDDEN_TEXT_PATTERNS:
            if pat.search(val):
                raise AssertionError(
                    f"{path}: forbidden path/URI pattern {pat.pattern!r} in {val!r}"
                )

    wl = instance["workload"]
    for idx, leg in enumerate(instance["legs"]):
        tel = leg["telemetry"]
        tim = leg["timing"]
        par = leg["parity"]
        if tel["energy_j_per_tok"] is not None and (
            tel["energy_measurement_source"] != "validated_power_rail"
            or tel["energy_unvalidated_reason"] is not None
            or tim["tokens_generated"] <= 0
        ):
            raise AssertionError(
                f"$.legs[{idx}].telemetry: energy_j_per_tok requires validated_power_rail, "
                "null energy_unvalidated_reason, and tokens_generated > 0"
            )
        if (
            par["matching_prefix_tokens"] is not None
            and par["total_compared_tokens"] is not None
            and par["matching_prefix_tokens"] > par["total_compared_tokens"]
        ):
            raise AssertionError(
                f"$.legs[{idx}].parity: matching_prefix_tokens exceeds total_compared_tokens"
            )

    if instance["validity"]["status"] == "valid":
        if instance["validity"]["is_diagnostic_only"]:
            raise AssertionError("$.validity: is_diagnostic_only must be false when status == valid")
        if instance["validity"]["reasons"]:
            raise AssertionError("$.validity: reasons must be empty when status == valid")
        if not instance["model"]["hash_verified"]:
            raise AssertionError("$.model: hash_verified must be true when validity.status == valid")
        if wl["profile"] == "proof" and (wl["warmup_reps"] < 1 or wl["reps"] < 5):
            raise AssertionError(
                "$.workload: proof profile valid receipt requires warmup_reps >= 1 and reps >= 5"
            )
        for idx, leg in enumerate(instance["legs"]):
            drv = leg["driver"]
            if leg["leg_id"] != "auto" and leg["actual_backend"] != leg["leg_id"]:
                raise AssertionError(
                    f"$.legs[{idx}]: actual_backend {leg['actual_backend']!r} != leg_id {leg['leg_id']!r}"
                )
            if len(leg["timing"]["ttft_ms_samples"]) != wl["reps"]:
                raise AssertionError(
                    f"$.legs[{idx}].timing: ttft_ms_samples length "
                    f"{len(leg['timing']['ttft_ms_samples'])} != workload.reps {wl['reps']}"
                )
            if leg["status"] != "ok":
                raise AssertionError(
                    f"$.legs[{idx}]: valid receipt cannot have leg status {leg['status']!r}"
                )
            if drv["vk_mock_fallbacks"] > 0:
                raise AssertionError(
                    f"$.legs[{idx}].driver: valid receipt cannot have vk_mock_fallbacks > 0"
                )
            if not drv["identity_verified"]:
                raise AssertionError(
                    f"$.legs[{idx}].driver: valid receipt requires identity_verified == true"
                )
            if leg["actual_backend"] in ("stock_vulkan", "freepvr"):
                if drv["vk_gpu_dispatches"] <= 0:
                    raise AssertionError(
                        f"$.legs[{idx}].driver: GPU leg requires vk_gpu_dispatches > 0"
                    )
            if leg["actual_backend"] == "freepvr" and not drv["vk_is_freepvr"]:
                raise AssertionError(
                    f"$.legs[{idx}].driver: freepvr leg requires vk_is_freepvr == true"
                )
            if leg["actual_backend"] == "stock_vulkan" and drv["vk_is_freepvr"]:
                raise AssertionError(
                    f"$.legs[{idx}].driver: stock_vulkan leg requires vk_is_freepvr == false"
                )


class TestFreeSchedBenchSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        cls.valid = json.loads(VALID_EXAMPLE.read_text(encoding="utf-8"))
        cls.invalid_diag = json.loads(INVALID_DIAG_EXAMPLE.read_text(encoding="utf-8"))

    def test_valid_example_passes(self):
        validate_bench_receipt(self.valid, self.schema)

    def test_invalid_diagnostic_example_is_exportable(self):
        self.assertEqual(self.invalid_diag["validity"]["status"], "invalid")
        self.assertTrue(self.invalid_diag["validity"]["is_diagnostic_only"])
        validate_bench_receipt(self.invalid_diag, self.schema)

    def test_rejects_mock_fallback_in_valid_receipt(self):
        bad = copy.deepcopy(self.valid)
        bad["legs"][1]["driver"]["vk_mock_fallbacks"] = 1
        with self.assertRaisesRegex(AssertionError, "vk_mock_fallbacks"):
            validate_bench_receipt(bad, self.schema)

    def test_rejects_unverified_identity_in_valid_receipt(self):
        bad = copy.deepcopy(self.valid)
        bad["legs"][1]["driver"]["identity_verified"] = False
        with self.assertRaisesRegex(AssertionError, "identity_verified"):
            validate_bench_receipt(bad, self.schema)

    def test_rejects_zero_dispatches_on_gpu_leg(self):
        bad = copy.deepcopy(self.valid)
        bad["legs"][1]["driver"]["vk_gpu_dispatches"] = 0
        with self.assertRaisesRegex(AssertionError, "vk_gpu_dispatches"):
            validate_bench_receipt(bad, self.schema)

    def test_rejects_unvalidated_non_null_energy(self):
        bad = copy.deepcopy(self.valid)
        bad["legs"][0]["telemetry"]["energy_j_per_tok"] = 0.42
        with self.assertRaisesRegex(AssertionError, "energy_j_per_tok"):
            validate_bench_receipt(bad, self.schema)

    def test_rejects_forbidden_paths_and_ids(self):
        for sample in (
            "/" "Users/alice/model.gguf",
            "/" "home/bob/model.gguf",
            "/sdcard/Download/model.gguf",
            "/storage/emulated/0/Download/m.gguf",
            "/" "data/local/tmp/m.gguf",
            "content://com.android.providers.downloads/1",
        ):
            bad = copy.deepcopy(self.valid)
            bad["legs"][0]["driver"]["driver_info"] = sample
            with self.assertRaisesRegex(AssertionError, "forbidden path/URI"):
                validate_bench_receipt(bad, self.schema)

        bad_key = copy.deepcopy(self.valid)
        bad_key["device"]["android_id"] = "deadbeef"
        with self.assertRaises(AssertionError):
            validate_bench_receipt(bad_key, self.schema)

    def test_rejects_additional_properties(self):
        bad = copy.deepcopy(self.valid)
        bad["extra_field"] = "nope"
        with self.assertRaisesRegex(AssertionError, "unexpected properties"):
            validate_bench_receipt(bad, self.schema)


if __name__ == "__main__":
    unittest.main()
