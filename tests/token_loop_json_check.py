#!/usr/bin/env python3
"""Validate token-loop JSON output with a strict JSON parser (CTest helper).

  token_loop_json_check.py nonfinite <test_token_loop_riif>
      The non-finite diagnostics document must parse, report null for
      inf/nan fields and keep pass=false.
  token_loop_json_check.py escape <test_token_loop_riif>
      The IIF probe JSON for a device path containing a quote, backslashes
      and control characters must parse and round-trip the exact path.
  token_loop_json_check.py probe <volcanic_tpu_token_loop_bench>
      `--iif-probe-only --iif-dev <hostile path>` must exit 0 and print strict
      JSON whose "dev" decodes to exactly that path.
  token_loop_json_check.py bench <volcanic_tpu_token_loop_bench> <args...>
      The bench must exit 0 and print one JSON object whose top-level pass is
      true and whose every number is finite.

Copyright 2026 FreeSilicon Contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import subprocess
import sys


# A valid path containing a quote and a backslash (never a real IIF node).
HOSTILE_IIF_DEV = '/tmp/iif"\\test'


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-JSON constant {name}")


def _load(text: str):
    return json.loads(text, parse_constant=_reject_constant)


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in ("nonfinite", "escape", "probe", "bench"):
        print(__doc__, file=sys.stderr)
        return 2
    mode, exe = argv[1], argv[2]
    if mode == "nonfinite":
        proc = subprocess.run([exe, "--emit-nonfinite-json"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"exit code {proc.returncode}", file=sys.stderr)
            return 1
        doc = _load(proc.stdout)
        assert doc["pass"] is False, doc
        for key in ("max_abs_err", "neg_inf", "cross_arm_max_abs_diff", "ms_per_tok_p50", "j_per_tok_vsys"):
            assert doc[key] is None, (key, doc[key])
        assert doc["cos"] == 0.0 and doc["tok_per_s"] == 12.5, doc
        print("nonfinite diagnostics: valid JSON, inf/nan -> null")
        return 0
    if mode == "escape":
        proc = subprocess.run([exe, "--emit-hostile-probe-json"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"exit code {proc.returncode}", file=sys.stderr)
            return 1
        doc = _load(proc.stdout)
        assert doc["dev"] == HOSTILE_IIF_DEV + "\n\x01\x1f", doc["dev"]
        assert doc["reason"] == 'say "hi"\\', doc["reason"]
        print("hostile IIF probe JSON: valid, dev and reason round-trip")
        return 0
    if mode == "probe":
        proc = subprocess.run([exe, "--iif-probe-only", "--iif-dev", HOSTILE_IIF_DEV], capture_output=True,
                              text=True, check=False)
        if proc.returncode != 0:
            print(f"exit code {proc.returncode}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 1
        doc = _load(proc.stdout)
        assert doc["dev"] == HOSTILE_IIF_DEV, doc["dev"]
        assert doc["usable"] is False and doc["abi"] == "google-iif-uapi", doc
        print("--iif-probe-only with a hostile --iif-dev: valid JSON, dev round-trips")
        return 0
    proc = subprocess.run([exe, *argv[3:]], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"exit code {proc.returncode}\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
        return 1
    doc = _load(proc.stdout)
    assert doc["pass"] is True, "top-level pass must be true"
    print(f"bench JSON valid; top-level pass={doc['pass']}, arms={[a['arm'] for a in doc['arms']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
