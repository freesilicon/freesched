# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""SOLAR roofline ceiling calculator for looped MoE serving."""

from __future__ import annotations

from typing import Dict, List

from .model import BenchProfile, ModelGeometry

_CONTEXTS = (1024, 4096, 16384, 32768, 131072)


def kv_footprint_bytes(geom: ModelGeometry, context_len: int, *, sliding: bool) -> float:
    """Retained KV bytes at a context length (full-KV vs strict SWA ring)."""
    per_tok = geom.per_visit_kv_bytes_per_token
    if sliding:
        swa = float(geom.sliding_window_visits * geom.swa_window) * per_tok
        full = float(geom.full_context_visits * context_len) * per_tok
        return swa + full
    return float(geom.logical_visits * context_len) * per_tok


def kv_read_bytes_per_token(geom: ModelGeometry, context_len: int, *, sliding: bool) -> float:
    """KV bytes read to produce one decoded token at the given context."""
    return kv_footprint_bytes(geom, context_len, sliding=sliding)


def bytes_per_token(geom: ModelGeometry, context_len: int, *, sliding: bool) -> float:
    """Total DRAM bytes per decoded token (active weights + KV read)."""
    return geom.active_weight_bytes_per_token() + kv_read_bytes_per_token(
        geom, context_len, sliding=sliding
    )


def decode_ceiling_tok_s(profile: BenchProfile, geom: ModelGeometry, context_len: int, *, sliding: bool) -> float:
    """Bandwidth-bound decode tokens/sec (bytes/token roofline)."""
    return float(profile.eff_bw_bps / bytes_per_token(geom, context_len, sliding=sliding))


def prefill_ceiling_tok_s(profile: BenchProfile, geom: ModelGeometry) -> float:
    """Compute-bound prefill tokens/sec (FLOPs/token roofline)."""
    active_params = geom.active_weight_bytes_per_token() / geom.weight_bytes_per_elem
    flops_per_token = 2.0 * active_params
    return float(profile.compute_ops / flops_per_token)


def memory_fits(geom: ModelGeometry, context_len: int, *, sliding: bool, profile: BenchProfile) -> bool:
    """True when retained KV plus resident weights fit in profile RAM."""
    weights = float(13_000_000_000) * geom.weight_bytes_per_elem
    total = weights + kv_footprint_bytes(geom, context_len, sliding=sliding)
    return total <= float(profile.ram_bytes)


def ceiling_rows(profile: BenchProfile, geom: ModelGeometry) -> List[Dict[str, object]]:
    """Ceiling table rows: Metric, Baseline, Now, Ceiling, How measured."""
    bpt_swa = bytes_per_token(geom, 32768, sliding=True)
    bpt_full = bytes_per_token(geom, 32768, sliding=False)
    rows: List[Dict[str, object]] = [
        {
            "metric": "Decode bytes/token @32K (SWA)",
            "baseline": f"{bpt_full / 1e9:.3f} GB",
            "now": f"{bpt_swa / 1e9:.3f} GB",
            "ceiling": f"{decode_ceiling_tok_s(profile, geom, 32768, sliding=True):.1f} tok/s",
            "how": "eff_bw / bytes/token",
        },
        {
            "metric": "Prefill tok/s bound",
            "baseline": "-",
            "now": "-",
            "ceiling": f"{prefill_ceiling_tok_s(profile, geom):.0f} tok/s",
            "how": "compute / FLOPs-token",
        },
    ]
    return rows


def kv_table(geom: ModelGeometry) -> List[Dict[str, int]]:
    """KV footprint versus context length (bytes, full vs SWA)."""
    out: List[Dict[str, int]] = []
    for ctx in _CONTEXTS:
        out.append(
            {
                "context_len": int(ctx),
                "full_kv_bytes": int(round(kv_footprint_bytes(geom, ctx, sliding=False))),
                "swa_kv_bytes": int(round(kv_footprint_bytes(geom, ctx, sliding=True))),
            }
        )
    return out
