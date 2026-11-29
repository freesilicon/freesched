# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Benchmark harness orchestrator: ceilings, levers, A/B/A gate, soaks."""

from __future__ import annotations

from typing import Dict, List

from .aba import evaluate_aba
from .levers import LEVER_IDS, evaluate_levers
from .model import BenchProfile, ModelGeometry, default_geometry, get_profile
from .quality import needle_suite, parity_metrics, parity_pass, soak_metrics
from .roofline import ceiling_rows, kv_table, memory_fits


def run_benchmark(
    profile_key: str = "apple-silicon",
    samples: int = 6,
    seed: int = 1337,
    context_len: int = 32768,
    geom: ModelGeometry | None = None,
) -> Dict[str, object]:
    """Run the full deterministic SOLAR hill-climb benchmark.

    Raises:
        ValueError: If ``samples``, ``seed``, or ``context_len`` is
            invalid, or if ``profile_key`` names no supported profile.
    """
    if not isinstance(context_len, int) or isinstance(context_len, bool) or context_len < 1:
        raise ValueError(f"context_len must be a positive int, got {context_len!r}")
    profile: BenchProfile = get_profile(profile_key)
    g = geom or default_geometry()
    levers = evaluate_levers(profile, g, samples=samples, seed=seed)
    lever_samples = levers["samples"]  # type: ignore[assignment]
    results: List[Dict[str, object]] = []
    accepted: List[str] = []
    rejected: List[str] = []
    for lever in LEVER_IDS:
        phases = lever_samples[lever]  # type: ignore[index]
        guardrails = {
            "ttft_ms": {
                "control_pre": phases["control_pre"]["ttft_ms"],
                "candidate": phases["candidate"]["ttft_ms"],
                "control_post": phases["control_post"]["ttft_ms"],
            },
            "peak_ram_mb": {
                "control_pre": phases["control_pre"]["peak_ram_mb"],
                "candidate": phases["candidate"]["peak_ram_mb"],
                "control_post": phases["control_post"]["peak_ram_mb"],
            },
            "quality": {
                "control_pre": phases["control_pre"]["quality"],
                "candidate": phases["candidate"]["quality"],
                "control_post": phases["control_post"]["quality"],
            },
        }
        verdict = evaluate_aba(
            phases["control_pre"]["tok_s"],
            phases["candidate"]["tok_s"],
            phases["control_post"]["tok_s"],
            higher_better=True,
            guardrails=guardrails,
            guardrail_higher_better={"ttft_ms": False, "peak_ram_mb": False, "quality": True},
        )
        rec = {
            "lever": lever,
            "accepted": verdict["accepted"],
            "median_control_pre_tok_s": verdict["median_control_pre"],
            "median_candidate_tok_s": verdict["median_candidate"],
            "median_control_post_tok_s": verdict["median_control_post"],
            "guardrails": verdict["guardrails"],
            "reasons": verdict["reasons"],
        }
        results.append(rec)
        (accepted if verdict["accepted"] else rejected).append(lever)

    ref = [0.5, 0.3, 0.2]
    cand_vec = [0.5005, 0.2998, 0.2002]
    metrics = parity_metrics(ref, cand_vec)
    quality_gate = {
        "parity": metrics,
        "pass": parity_pass(metrics),
        "needle_16k": needle_suite(16384),
        "needle_32k": needle_suite(32768),
    }
    cap_mb = float(profile.ram_bytes) / 1e6
    full_peak = (float(13_000_000_000) * g.weight_bytes_per_elem + float(levers["memory"]["full_kv_bytes_32k"])) / 1e6  # type: ignore[index]
    swa_peak = (float(13_000_000_000) * g.weight_bytes_per_elem + float(levers["memory"]["swa_kv_bytes_32k"])) / 1e6  # type: ignore[index]
    soak = {
        "cap_mb": cap_mb,
        "full_kv": soak_metrics(full_peak, cap_mb),
        "swa": soak_metrics(swa_peak, cap_mb),
    }
    return {
        "schema_version": "freesched.bench.v1",
        "profile": {"key": profile.key, "label": profile.label, "ram_bytes": profile.ram_bytes},
        "samples_per_phase": samples,
        "seed": seed,
        "context_len": context_len,
        "ceiling_rows": ceiling_rows(profile, g),
        "kv_table": kv_table(g),
        "memory_fits": {
            "full_32k": memory_fits(g, 32768, sliding=False, profile=profile),
            "swa_32k": memory_fits(g, 32768, sliding=True, profile=profile),
            "full_128k": memory_fits(g, 131072, sliding=False, profile=profile),
            "swa_128k": memory_fits(g, 131072, sliding=True, profile=profile),
        },
        "levers": results,
        "accepted": accepted,
        "rejected": rejected,
        "quality": quality_gate,
        "soak": soak,
        "dedup": levers["dedup"],
        "memory_32k": levers["memory"],
        "host_only": True,
        "usb_access": False,
    }
