#!/usr/bin/env python3
"""Schema & ground-truth validation tests for Android Stock Proof Wedge JSON outputs.

Uses Python standard library only (zero third-party pip dependencies).
"""

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = REPO_ROOT / "schemas"


def resolve_binary(name: str) -> Path:
    env_dir = os.environ.get("FS_BUILD_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / name)
    candidates.extend([
        REPO_ROOT / "build" / name,
        REPO_ROOT / "build-cmake" / name,
    ])
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Could not find executable {name} in {candidates}")


def _check_type(val, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(val, dict)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "null":
        return val is None
    raise ValueError(f"Unsupported schema type: {expected_type}")


def validate_json_schema(instance, schema, root_schema=None, path="$"):
    """Minimal strict Draft 2020-12 validator using Python stdlib only."""
    if root_schema is None:
        root_schema = schema

    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"Unsupported $ref {ref} at {path}")
        target = root_schema
        for part in ref[2:].split("/"):
            target = target[part]
        validate_json_schema(instance, target, root_schema, path)
        return

    if "const" in schema:
        if instance != schema["const"] or type(instance) is not type(schema["const"]):
            raise AssertionError(
                f"{path}: expected const {schema['const']!r}, got {instance!r}"
            )

    if "type" in schema:
        allowed = schema["type"]
        if isinstance(allowed, str):
            allowed = [allowed]
        if not any(_check_type(instance, t) for t in allowed):
            raise AssertionError(
                f"{path}: value {instance!r} does not match types {allowed}"
            )

    if instance is None:
        return

    if "enum" in schema and instance not in schema["enum"]:
        raise AssertionError(
            f"{path}: value {instance!r} not in enum {schema['enum']}"
        )

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise AssertionError(f"{path}: len({instance!r}) < {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise AssertionError(f"{path}: len({instance!r}) > {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            raise AssertionError(
                f"{path}: {instance!r} does not match pattern {schema['pattern']!r}"
            )

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            raise AssertionError(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            raise AssertionError(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise AssertionError(f"{path}: len < minItems {schema['minItems']}")
        if "items" in schema:
            for idx, item in enumerate(instance):
                validate_json_schema(item, schema["items"], root_schema, f"{path}[{idx}]")

    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                raise AssertionError(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = set(instance.keys()) - set(props.keys())
            if extra:
                raise AssertionError(f"{path}: unexpected properties {sorted(extra)}")
        for key, sub_schema in props.items():
            if key in instance:
                validate_json_schema(instance[key], sub_schema, root_schema, f"{path}.{key}")


class TestAndroidWedgeSchemas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rr_schema = json.loads(
            (SCHEMAS_DIR / "route_replay_result.schema.json").read_text(encoding="utf-8")
        )
        cls.fb_schema = json.loads(
            (SCHEMAS_DIR / "fsbench_result_card.schema.json").read_text(encoding="utf-8")
        )
        try:
            cls.rr_bin = resolve_binary("fs_route_replay")
        except FileNotFoundError:
            cls.rr_bin = None
        try:
            cls.fb_bin = resolve_binary("fsbench")
        except FileNotFoundError:
            cls.fb_bin = None

    def _require_bin(self, bin_path, name):
        if bin_path is None:
            if os.environ.get("FS_REQUIRE_BINARIES") == "1":
                raise FileNotFoundError(
                    f"Could not find executable {name} and FS_REQUIRE_BINARIES=1"
                )
            self.skipTest("C++ binaries not built in Python-only environment")

    def test_schema_files_are_valid(self):
        rr_path = SCHEMAS_DIR / "route_replay_result.schema.json"
        fb_path = SCHEMAS_DIR / "fsbench_result_card.schema.json"
        self.assertTrue(rr_path.is_file(), f"missing {rr_path}")
        self.assertTrue(fb_path.is_file(), f"missing {fb_path}")
        rr = json.loads(rr_path.read_text(encoding="utf-8"))
        fb = json.loads(fb_path.read_text(encoding="utf-8"))
        for schema in (rr, fb):
            self.assertEqual(schema.get("type"), "object")
            self.assertIn("$schema", schema)
            self.assertIn("$id", schema)
            self.assertIn("title", schema)
            self.assertIn("required", schema)
        self.assertEqual(
            rr["properties"]["schema_id"]["const"], "freesched.route_replay_result.v1"
        )
        self.assertFalse(rr["properties"]["io_uring_probed"]["const"])
        self.assertEqual(
            fb["properties"]["schema_id"]["const"], "freesched.fsbench_result_card.v1"
        )
        self.assertFalse(fb["properties"]["workload"]["properties"]["io_uring_probed"]["const"])

    def test_route_replay_json_matches_schema_and_ground_truth(self):
        self._require_bin(self.rr_bin, "fs_route_replay")
        with tempfile.TemporaryDirectory(prefix="fs_rr_schema_") as tmp:
            fix_dir = Path(tmp) / "fixture"
            out_pread = Path(tmp) / "rr_pread.json"
            out_preadv = Path(tmp) / "rr_preadv.json"

            subprocess.run(
                [
                    str(self.rr_bin),
                    "--generate-fixture", str(fix_dir),
                    "--experts", "32",
                    "--expert-kib", "16",
                    "--tokens", "48",
                    "--top-k", "4",
                    "--slots", "12",
                    "--seed", "1337",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            truth = json.loads((fix_dir / "expected_ground_truth.json").read_text(encoding="utf-8"))

            subprocess.run(
                [
                    str(self.rr_bin),
                    "--fspack", str(fix_dir / "layer0.fspack"),
                    "--trace", str(fix_dir / "route_trace.txt"),
                    "--slots", "12",
                    "--io-threads", "4",
                    "--io-op", "pread",
                    "--lane", "host_cli",
                    "--storage-class", "host_path",
                    "--cache-state", "first_pass_unknown_residency",
                    "--out-json", str(out_pread),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            subprocess.run(
                [
                    str(self.rr_bin),
                    "--fspack", str(fix_dir / "layer0.fspack"),
                    "--trace", str(fix_dir / "route_trace.txt"),
                    "--slots", "12",
                    "--io-threads", "4",
                    "--io-op", "preadv",
                    "--lane", "host_cli",
                    "--storage-class", "host_path",
                    "--cache-state", "fadvise_dontneed",
                    "--out-json", str(out_preadv),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            r1 = json.loads(out_pread.read_text(encoding="utf-8"))
            r2 = json.loads(out_preadv.read_text(encoding="utf-8"))

            validate_json_schema(r1, self.rr_schema)
            validate_json_schema(r2, self.rr_schema)

            for r in (r1, r2):
                self.assertFalse(r["io_uring_probed"])
                self.assertEqual(r["drain_violations"], 0)
                self.assertEqual(r["fspack_sha256"], truth["fspack_sha256"])
                self.assertEqual(r["trace_sha256"], truth["trace_sha256"])
                self.assertEqual(r["cache_hits"], truth["cache_hits"])
                self.assertEqual(r["cache_misses"], truth["cache_misses"])
                self.assertEqual(r["useful_miss_bytes"], truth["useful_miss_bytes"])
                self.assertEqual(r["payload_checksum_hex"], truth["payload_checksum_hex"])
            self.assertNotEqual(r1["run_id"], r2["run_id"])

            # Negative test: schema must reject io_uring_probed == True
            bad = dict(r1)
            bad["io_uring_probed"] = True
            with self.assertRaises(AssertionError):
                validate_json_schema(bad, self.rr_schema)

    def test_fsbench_result_card_matches_schema(self):
        self._require_bin(self.fb_bin, "fsbench")
        with tempfile.TemporaryDirectory(prefix="fs_fb_schema_") as tmp:
            out_json = Path(tmp) / "card.json"
            out_md = Path(tmp) / "card.md"

            subprocess.run(
                [
                    str(self.fb_bin),
                    "--synthetic",
                    "--experts", "32",
                    "--expert-kib", "16",
                    "--top-k", "4",
                    "--slots", "12",
                    "--io-threads", "4",
                    "--io-op", "preadv",
                    "--cache-state", "fadvise_dontneed",
                    "--tokens", "24",
                    "--verify-restart",
                    "--out-json", str(out_json),
                    "--out-md", str(out_md),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            card = json.loads(out_json.read_text(encoding="utf-8"))
            md_text = out_md.read_text(encoding="utf-8")

            validate_json_schema(card, self.fb_schema)
            self.assertFalse(card["workload"]["io_uring_probed"])
            self.assertEqual(card["metrics"]["drain_violations"], 0)
            self.assertTrue(card["restart_verification"]["performed"])
            self.assertTrue(card["restart_verification"]["passed"])
            self.assertTrue(card["disclaimers"]["controlled_restart_not_lmkd"])
            self.assertTrue(card["disclaimers"]["termux_not_embedding_apk_proof"])
            self.assertTrue(card["disclaimers"]["no_kill_immunity_claimed"])
            self.assertIn("# fsbench Result Card", md_text)

            # Negative test: schema must reject clearing disclaimers
            bad = json.loads(out_json.read_text(encoding="utf-8"))
            bad["disclaimers"]["controlled_restart_not_lmkd"] = False
            with self.assertRaises(AssertionError):
                validate_json_schema(bad, self.fb_schema)


if __name__ == "__main__":
    unittest.main()
