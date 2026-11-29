# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Four independent candidate lever evaluators (one lever at a time)."""

from __future__ import annotations

import random
from typing import Dict, List

from .model import BenchProfile, ModelGeometry
from .roofline import bytes_per_token, decode_ceiling_tok_s, kv_footprint_bytes

LEVER_IDS = ("lever1_swa_kv", "lever2_moe_dedup", "lever3_dspark_verify", "lever4_fused_attn")
_PHASE_INDEX = {"control_pre": 0, "candidate": 1, "control_post": 2}
MAX_SAMPLES = 10000


def _jitter(rng: random.Random, base: float, spread: float = 0.01) -> float:
    """Deterministic jittered sample (no wall clock, no I/O)."""
    return float(base * (1.0 + rng.uniform(-spread, spread)))


def dedup_plan(geom: ModelGeometry) -> Dict[str, float]:
    """Deterministic DSpark dedup byte model (fixed seed).

    Raises:
        ValueError: If the geometry cannot drive a dedup plan.
    """
    if geom.num_experts < 1:
        raise ValueError(f"num_experts must be >= 1, got {geom.num_experts!r}")
    if geom.dspark_batch < 0 or geom.top_k < 0:
        raise ValueError(f"dspark_batch/top_k must be >= 0, got {geom.dspark_batch!r}/{geom.top_k!r}")
    rng = random.Random(0xD5A9)
    ids = [rng.randrange(geom.num_experts) for _ in range(geom.dspark_batch * geom.top_k)]
    unique = len(set(ids))
    naive = float(geom.dspark_batch * geom.top_k) * geom.expert_weight_bytes()
    dedup = float(unique) * geom.expert_weight_bytes()
    return {
        "naive_bytes": naive,
        "dedup_bytes": dedup,
        "saved_bytes": naive - dedup,
        "dedup_ratio": dedup / naive if naive else 1.0,
        "unique_experts": float(unique),
    }


def _lever_bases(profile: BenchProfile, geom: ModelGeometry) -> Dict[str, Dict[str, float]]:
    """Control/candidate base values per lever (primary + guardrails)."""
    ctx = 32768
    full = decode_ceiling_tok_s(profile, geom, ctx, sliding=False)
    swa = decode_ceiling_tok_s(profile, geom, ctx, sliding=True)
    ratio = dedup_plan(geom)["dedup_ratio"]
    weights = float(13_000_000_000) * geom.weight_bytes_per_elem
    full_ram = (weights + kv_footprint_bytes(geom, ctx, sliding=False)) / 1e6
    swa_ram = (weights + kv_footprint_bytes(geom, ctx, sliding=True)) / 1e6
    base = min(full, swa)
    # Synthetic launch-overhead model: 48 visits * 4 launches each
    # plus sync gaps cost ~6% at 32K on the unfused control path.
    fused_tok = base / 0.94
    return {
        "lever1_swa_kv": {"control_tok": full, "cand_tok": swa, "control_ram": full_ram, "cand_ram": swa_ram},
        "lever2_moe_dedup": {"control_tok": base * ratio, "cand_tok": base, "control_ram": 12000.0, "cand_ram": 12000.0},
        "lever3_dspark_verify": {"control_tok": base * 0.85, "cand_tok": base, "control_ram": 12000.0, "cand_ram": 11800.0},
        "lever4_fused_attn": {"control_tok": base, "cand_tok": fused_tok, "control_ram": 12000.0, "cand_ram": 12000.0},
    }


def evaluate_levers(
    profile: BenchProfile,
    geom: ModelGeometry,
    samples: int = 6,
    seed: int = 1337,
) -> Dict[str, object]:
    """Evaluate all four levers, returning per-lever phase samples.

    Raises:
        ValueError: If ``samples`` is not a positive int within the
            resource cap (:data:`MAX_SAMPLES`).
    """
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError(f"samples must be a positive int, got {samples!r}")
    if samples > MAX_SAMPLES:
        raise ValueError(f"samples must be <= {MAX_SAMPLES}, got {samples!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an int, got {seed!r}")
    bases = _lever_bases(profile, geom)
    out: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for lever in LEVER_IDS:
        spec = bases[lever]
        phases: Dict[str, Dict[str, List[float]]] = {}
        for phase, pidx in _PHASE_INDEX.items():
            rng = random.Random(seed + 1000 * LEVER_IDS.index(lever) + 100 * pidx)
            drift = 1.0 if phase != "control_post" else 1.01
            if phase == "candidate":
                tok_base = spec["cand_tok"]
                ram_base = spec["cand_ram"]
            else:
                tok_base = spec["control_tok"] * drift
                ram_base = spec["control_ram"] * drift
            tok = [_jitter(rng, tok_base) for _ in range(samples)]
            ttft = [_jitter(rng, 120.0 if phase == "candidate" else 125.0, 0.01) for _ in range(samples)]
            ram = [_jitter(rng, ram_base, 0.005) for _ in range(samples)]
            quality = [_jitter(rng, 0.99 if phase == "candidate" else 1.0, 0.002) for _ in range(samples)]
            phases[phase] = {"tok_s": tok, "ttft_ms": ttft, "peak_ram_mb": ram, "quality": quality}
        out[lever] = phases
    dedup = dedup_plan(geom)
    return {
        "samples": out,
        "context_len": 32768,
        "dedup": dedup,
        "memory": {
            "full_kv_bytes_32k": kv_footprint_bytes(geom, 32768, sliding=False),
            "swa_kv_bytes_32k": kv_footprint_bytes(geom, 32768, sliding=True),
            "bytes_per_token_full_32k": bytes_per_token(geom, 32768, sliding=False),
            "bytes_per_token_swa_32k": bytes_per_token(geom, 32768, sliding=True),
        },
    }
