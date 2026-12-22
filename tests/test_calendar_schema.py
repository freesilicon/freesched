#!/usr/bin/env python3
"""Keeps the schedule-table schema, the C parser and the shipped fixture in step.

Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
"""

import json
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((REPO_ROOT / "schemas" / "fs_thermal_calendar.schema.json").read_text(encoding="utf-8"))
FIXTURE = json.loads((REPO_ROOT / "tests" / "fixtures" / "malibu_thermal_calendar.json").read_text(encoding="utf-8"))
PARSER = (REPO_ROOT / "src" / "fs_thermal_calendar.cpp").read_text(encoding="utf-8")
ROW = SCHEMA["properties"]["entries"]["items"]


def resolve(spec):
    return SCHEMA["$defs"][spec["$ref"].rsplit("/", 1)[1]] if "$ref" in spec else spec


def parser_names(array):
    body = re.search(r"%s\[\]\s*=\s*\{([^}]*)\}" % array, PARSER)
    return re.findall(r'"([^"]*)"', body.group(1)) if body else None


class TestCalendarSchema(unittest.TestCase):
    def test_fixture_matches_schema(self):
        self.assertEqual(sorted(FIXTURE), sorted(SCHEMA["required"]))
        self.assertEqual(FIXTURE["schema"], SCHEMA["properties"]["schema"]["const"])
        self.assertIn(FIXTURE["target"], SCHEMA["properties"]["target"]["enum"])
        for engine in FIXTURE["exclude_engines"]:
            self.assertIn(engine, SCHEMA["$defs"]["engine"]["enum"])
        for row in FIXTURE["entries"]:
            self.assertEqual(sorted(row), sorted(ROW["required"]))
            for key, val in row.items():
                spec = resolve(ROW["properties"][key])
                if "enum" in spec:
                    self.assertIn(val, spec["enum"], key)
                else:
                    self.assertTrue(spec["minimum"] <= val <= spec["maximum"], key)
            self.assertEqual(row["ffn_engine"] != row["companion_engine"], row["chunk_tokens"] > 0)

    def test_parser_accepts_exactly_the_schema_names(self):
        self.assertEqual(parser_names("kNames"), SCHEMA["$defs"]["engine"]["enum"])
        for key, array in (("thermal_state", "kStates"), ("phase", "kPhases"), ("objective", "kObjectives"),
                           ("ffn_dtype", "kDtypes"), ("cpu_tier", "kTiers")):
            self.assertEqual(parser_names(array), ROW["properties"][key]["enum"], key)
        self.assertEqual(parser_names("kKeys"), ROW["required"])

    def test_every_state_and_phase_has_a_catch_all_row(self):
        for state in ROW["properties"]["thermal_state"]["enum"]:
            for phase in ROW["properties"]["phase"]["enum"]:
                floor = {r["objective"] for r in FIXTURE["entries"]
                         if (r["thermal_state"], r["phase"], r["min_tokens"], r["min_gmac_per_chunk"]) == (state, phase, 1, 0)}
                self.assertTrue("any" in floor or {"speed", "low_power"} <= floor, (state, phase))


if __name__ == "__main__":
    unittest.main()
