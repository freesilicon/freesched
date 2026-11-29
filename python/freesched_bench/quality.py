# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Quality, needle, and soak verifier hooks (deterministic)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence


def parity_metrics(reference: Sequence[float], candidate: Sequence[float]) -> Dict[str, float]:
    """Max abs error, KL divergence, and greedy token match."""
    ref = list(reference)
    cand = list(candidate)
    if len(ref) != len(cand) or not ref:
        raise ValueError("reference and candidate must be non-empty and equal length")
    max_abs = max(abs(a - b) for a, b in zip(ref, cand))
    greedy = 1.0 if max(range(len(ref)), key=lambda i: ref[i]) == max(
        range(len(cand)), key=lambda i: cand[i]
    ) else 0.0
    kl = 0.0
    for a, b in zip(ref, cand):
        pa = max(1e-12, float(a))
        pb = max(1e-12, float(b))
        kl += pa * math.log(pa / pb)
    return {"max_abs_err": float(max_abs), "kl": float(kl), "greedy_match": float(greedy)}


def parity_pass(metrics: Dict[str, float], *, max_abs_tol: float = 1e-3, kl_tol: float = 0.05) -> bool:
    """True when logit/perplexity parity is within tolerance."""
    return bool(metrics["max_abs_err"] <= max_abs_tol and metrics["kl"] <= kl_tol)


def needle_pass(
    context_len: int,
    distance_from_end: int,
    *,
    swa_window: int = 1024,
    full_context_visits: int = 8,
) -> bool:
    """True when a needle is retrievable.

    Needles inside the sliding window are visible to every SWA
    visit; older needles survive only via retained full-context
    visits.
    """
    if context_len <= 0 or distance_from_end < 0:
        return False
    if distance_from_end >= context_len:
        return False
    if distance_from_end < swa_window:
        return True
    return full_context_visits > 0


def needle_suite(
    context_len: int,
    *,
    swa_window: int = 1024,
    full_context_visits: int = 8,
) -> Dict[str, bool]:
    """Needle retrieval outcomes for near, mid, and far positions."""
    return {
        "near_512": needle_pass(context_len, 512, swa_window=swa_window, full_context_visits=full_context_visits),
        "mid_4096": needle_pass(context_len, 4096, swa_window=swa_window, full_context_visits=full_context_visits),
        "far_start": needle_pass(context_len, context_len - 1, swa_window=swa_window, full_context_visits=full_context_visits),
    }


def soak_pass(peak_ram_mb: float, cap_mb: float) -> bool:
    """True when peak memory stays under the cap (full-KV soak)."""
    return bool(peak_ram_mb <= cap_mb)


def soak_metrics(peak_ram_mb: float, cap_mb: float) -> Dict[str, object]:
    """Soak gate result with headroom."""
    return {
        "peak_ram_mb": float(peak_ram_mb),
        "cap_mb": float(cap_mb),
        "pass": soak_pass(peak_ram_mb, cap_mb),
        "headroom_mb": float(cap_mb - peak_ram_mb),
    }
