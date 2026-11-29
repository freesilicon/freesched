# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Quality, needle, and soak verifier hooks (deterministic)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence


def _finite_nonneg(name: str, values: Sequence[float]) -> list[float]:
    """Coerce ``values`` to finite, non-negative floats or raise."""
    out: list[float] = []
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must contain only finite numbers, got {v!r}") from None
        if not math.isfinite(f) or f < 0.0:
            raise ValueError(f"{name} must contain only finite, non-negative numbers, got {v!r}")
        out.append(f)
    return out


def parity_metrics(reference: Sequence[float], candidate: Sequence[float]) -> Dict[str, float]:
    """Max abs error, KL divergence, and greedy token match.

    Inputs must be equal-length, non-empty vectors of finite,
    non-negative numbers (KL is a distribution divergence);
    invalid input raises ``ValueError``. Returned metrics are
    always finite.
    """
    ref = _finite_nonneg("reference", list(reference))
    cand = _finite_nonneg("candidate", list(candidate))
    if len(ref) != len(cand) or not ref:
        raise ValueError("reference and candidate must be non-empty and equal length")
    max_abs = max(abs(a - b) for a, b in zip(ref, cand))
    greedy = 1.0 if max(range(len(ref)), key=lambda i: ref[i]) == max(
        range(len(cand)), key=lambda i: cand[i]
    ) else 0.0
    # Log-difference form avoids pa/pb overflowing to inf; the sum
    # is compared against a representability guard below since the
    # true KL of absurdly unnormalised weights is unrepresentable.
    terms = []
    for a, b in zip(ref, cand):
        pa = max(1e-12, float(a))
        pb = max(1e-12, float(b))
        terms.append(pa * (math.log(pa) - math.log(pb)))
    kl = math.fsum(terms)
    if not math.isfinite(kl):
        raise ValueError("KL is not representable for these unnormalised inputs; use probability vectors")
    return {"max_abs_err": float(max_abs), "kl": float(kl), "greedy_match": float(greedy)}


def parity_pass(metrics: Dict[str, float], *, max_abs_tol: float = 1e-3, kl_tol: float = 0.05) -> bool:
    """True when logit/perplexity parity is within tolerance.

    Non-finite tolerances or metric values fail closed (False).
    """
    try:
        max_abs = float(metrics["max_abs_err"])
        kl = float(metrics["kl"])
        tol_abs = float(max_abs_tol)
        tol_kl = float(kl_tol)
    except (TypeError, ValueError, KeyError):
        return False
    if not (math.isfinite(max_abs) and math.isfinite(kl) and math.isfinite(tol_abs) and math.isfinite(tol_kl)):
        return False
    return bool(max_abs <= tol_abs and kl <= tol_kl)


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
    visits. Non-finite geometry inputs fail closed (False).
    """
    try:
        ctx = float(context_len)
        dist = float(distance_from_end)
        swa = float(swa_window)
        full = float(full_context_visits)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(ctx) and math.isfinite(dist) and math.isfinite(swa) and math.isfinite(full)):
        return False
    if ctx <= 0 or dist < 0:
        return False
    if dist >= ctx:
        return False
    if dist < swa:
        return True
    return full > 0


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
    """True when peak memory stays under the cap (full-KV soak).

    Non-finite or negative sizes fail closed (False): negative
    RAM is corrupt data, and NaN must never compare equal to a cap.
    """
    try:
        peak = float(peak_ram_mb)
        cap = float(cap_mb)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(peak) and math.isfinite(cap)) or peak < 0.0 or cap < 0.0:
        return False
    return bool(peak <= cap)


def soak_metrics(peak_ram_mb: float, cap_mb: float) -> Dict[str, object]:
    """Soak gate result with headroom.

    Raises:
        ValueError: If either size is non-finite or negative.
    """
    peak = float(peak_ram_mb)
    cap = float(cap_mb)
    if not (math.isfinite(peak) and math.isfinite(cap)) or peak < 0.0 or cap < 0.0:
        raise ValueError(f"peak/cap must be finite and non-negative, got {peak_ram_mb!r}/{cap_mb!r}")
    return {
        "peak_ram_mb": peak,
        "cap_mb": cap,
        "pass": soak_pass(peak, cap),
        "headroom_mb": cap - peak,
    }
