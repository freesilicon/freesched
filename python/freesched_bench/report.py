# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Markdown and JSON report emission for the benchmark harness."""

from __future__ import annotations

import json
from typing import Dict


def render_markdown(report: Dict[str, object]) -> str:
    """Render the SOLAR benchmark report as Markdown."""
    lines: list[str] = []
    lines.append("# SOLAR serving hill-climb benchmark (A/B/A)")
    lines.append("")
    lines.append(f"Profile: {report['profile']['key']} - {report['profile']['label']}")  # type: ignore[index]
    lines.append(f"Samples per phase: {report['samples_per_phase']} (seed {report['seed']})")
    lines.append("")
    lines.append("## Roofline ceilings")
    lines.append("")
    lines.append("| Metric | Baseline | Now | Ceiling | How measured |")
    lines.append("| --- | --- | --- | --- | --- |")
    for row in report["ceiling_rows"]:  # type: ignore[union-attr]
        lines.append(
            f"| {row['metric']} | {row['baseline']} | {row['now']} | {row['ceiling']} | {row['how']} |"  # type: ignore[index]
        )
    lines.append("")
    lines.append("## KV footprint vs context")
    lines.append("")
    lines.append("| Context | Full KV (bytes) | SWA KV (bytes) |")
    lines.append("| --- | ---: | ---: |")
    for row in report["kv_table"]:  # type: ignore[union-attr]
        lines.append(f"| {row['context_len']} | {row['full_kv_bytes']} | {row['swa_kv_bytes']} |")  # type: ignore[index]
    lines.append("")
    lines.append("## A/B/A lever gate")
    lines.append("")
    lines.append("| Lever | Candidate (tok/s) | Pre | Post | Accepted |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    for rec in report["levers"]:  # type: ignore[union-attr]
        lines.append(
            f"| {rec['lever']} | {rec['median_candidate_tok_s']:.2f} | "  # type: ignore[index]
            f"{rec['median_control_pre_tok_s']:.2f} | {rec['median_control_post_tok_s']:.2f} | "  # type: ignore[index]
            f"{'yes' if rec['accepted'] else 'no'} |"  # type: ignore[index]
        )
    lines.append("")
    lines.append(f"Accepted: {', '.join(report['accepted']) or 'none'}")  # type: ignore[arg-type]
    lines.append(f"Rejected: {', '.join(report['rejected']) or 'none'}")  # type: ignore[arg-type]
    for rec in report["levers"]:  # type: ignore[union-attr]
        if rec["reasons"]:  # type: ignore[index]
            for reason in rec["reasons"]:  # type: ignore[index]
                lines.append(f"- {rec['lever']}: {reason}")  # type: ignore[index]
    lines.append("")
    lines.append("## Quality, needle, and soak")
    lines.append("")
    quality = report["quality"]  # type: ignore[assignment]
    lines.append(f"Parity pass: {quality['pass']} (max_abs_err={quality['parity']['max_abs_err']:.6f})")  # type: ignore[index]
    lines.append(f"Soak full-KV pass: {report['soak']['full_kv']['pass']} | SWA pass: {report['soak']['swa']['pass']}")  # type: ignore[index]
    lines.append("")
    lines.append("Host-only synthetic run. No USB or device access.")
    lines.append("")
    return "\n".join(lines)


def render_json(report: Dict[str, object]) -> str:
    """Render the SOLAR benchmark report as indented JSON.

    Emits strict JSON (``allow_nan=False``): non-finite values
    raise ``ValueError`` instead of producing ``NaN``/``Infinity``
    tokens that strict JSON parsers reject.
    """
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
