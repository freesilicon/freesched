# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""CLI for the host-runnable SOLAR hill-climb benchmark harness."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .harness import run_benchmark
from .levers import MAX_SAMPLES
from .report import render_json, render_markdown


def _write(path: str, text: str) -> int:
    """Write ``text`` to ``path`` (parent must exist). Returns 0 or 2."""
    p = Path(path)
    if not p.parent.exists():
        print(f"error: output directory does not exist: {p.parent}", file=sys.stderr)
        return 2
    try:
        p.write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot write {path}: {exc}", file=sys.stderr)
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="freesched-bench",
        description="Host-only SOLAR Control-Candidate-Control serving benchmark.",
    )
    parser.add_argument(
        "--profile",
        default="apple-silicon",
        choices=["apple-silicon", "tensor-g5"],
        help="Hardware profile (default: apple-silicon).",
    )
    parser.add_argument("--samples", type=int, default=6, help="Samples per A/B/A phase (>= 6 to accept).")
    parser.add_argument("--output-json", default=None, help="Write JSON report to this path.")
    parser.add_argument("--output-md", default=None, help="Write Markdown report to this path.")
    parser.add_argument("--context", type=int, default=32768, help="Context length for the run.")
    parser.add_argument("--seed", type=int, default=1337, help="Deterministic seed.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point. Returns process exit code."""
    args = build_parser().parse_args(argv)
    if args.samples < 1:
        print("error: --samples must be >= 1", file=sys.stderr)
        return 2
    if args.samples > MAX_SAMPLES:
        print(f"error: --samples must be <= {MAX_SAMPLES}", file=sys.stderr)
        return 2
    if args.context < 1:
        print("error: --context must be >= 1", file=sys.stderr)
        return 2
    try:
        report = run_benchmark(
            profile_key=args.profile,
            samples=args.samples,
            seed=args.seed,
            context_len=args.context,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.output_json:
        rc = _write(args.output_json, render_json(report))
        if rc != 0:
            return rc
    if args.output_md:
        rc = _write(args.output_md, render_markdown(report))
        if rc != 0:
            return rc
    if not args.output_json and not args.output_md:
        print(render_markdown(report))
    else:
        print(f"accepted={len(report['accepted'])} rejected={len(report['rejected'])} profile={report['profile']['key']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
