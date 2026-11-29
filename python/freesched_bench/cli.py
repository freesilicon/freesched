# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""CLI for the host-runnable SOLAR hill-climb benchmark harness."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .harness import run_benchmark
from .report import render_json, render_markdown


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
    report = run_benchmark(
        profile_key=args.profile,
        samples=args.samples,
        seed=args.seed,
        context_len=args.context,
    )
    if args.output_json:
        Path(args.output_json).write_text(render_json(report), encoding="utf-8")
    if args.output_md:
        Path(args.output_md).write_text(render_markdown(report), encoding="utf-8")
    if not args.output_json and not args.output_md:
        print(render_markdown(report))
    else:
        print(f"accepted={len(report['accepted'])} rejected={len(report['rejected'])} profile={report['profile']['key']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
