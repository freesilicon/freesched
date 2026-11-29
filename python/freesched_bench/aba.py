# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Control-Candidate-Control (A/B/A) statistical gate."""

from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence

MIN_SAMPLES = 6
GUARDRAIL_TOL = 0.03


def median(values: Sequence[float]) -> float:
    """Return the median of a non-empty sequence.

    The even-count midpoint is computed as ``a / 2 + b / 2`` so
    huge finite inputs cannot overflow to ``inf`` (unlike
    ``(a + b) / 2``); reported medians stay finite for finite
    inputs and the A/B/A comparisons stay sound.

    Raises:
        ValueError: If the sequence is empty.
    """
    vals = sorted(list(values))
    if not vals:
        raise ValueError("median requires a non-empty sequence")
    n = len(vals)
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return float(vals[mid - 1] / 2.0 + vals[mid] / 2.0)


def _coerce_nonneg_finite(values: Sequence[object]) -> tuple[List[float], bool]:
    """Coerce a sequence to finite, non-negative floats.

    Returns ``(values, ok)`` where ``values`` holds the finite,
    non-negative coercions and ``ok`` is False when any element is
    non-numeric, non-finite (NaN/Inf), or negative. Invalid elements
    are excluded from ``values`` so downstream medians stay finite
    and JSON-safe; callers must fail closed when ``ok`` is False.
    """
    out: List[float] = []
    ok = True
    for v in values:
        try:
            f = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            ok = False
            continue
        if not math.isfinite(f) or f < 0.0:
            ok = False
            continue
        out.append(f)
    return out, ok


def evaluate_aba(
    control_pre: Sequence[float],
    candidate: Sequence[float],
    control_post: Sequence[float],
    *,
    higher_better: bool = True,
    guardrails: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    guardrail_higher_better: Mapping[str, bool] | None = None,
    min_samples: int = MIN_SAMPLES,
    tol: float = GUARDRAIL_TOL,
) -> Dict[str, object]:
    """Evaluate an A/B/A gate on medians.

    The candidate is accepted only when it strictly beats both
    neighbouring controls on the primary metric, each phase has at
    least ``min_samples`` observations, and no guardrail regresses
    by more than ``tol`` against either control.

    The gate is fail-closed: malformed, empty, non-finite, or
    negative samples (in any phase or guardrail) yield a rejected
    verdict with reasons, never an exception and never an accept.
    ``min_samples`` and ``tol`` are validated parameters instead:
    they must be a positive int and a finite value in ``[0, 1]``
    respectively, otherwise ``ValueError`` is raised (mirroring
    :func:`freesched_bench.quality.parity_metrics`). Guardrail
    baselines at exactly zero use the absolute-tolerance limit of
    the relative formula.
    """
    if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 1:
        raise ValueError(f"min_samples must be a positive int, got {min_samples!r}")
    try:
        tol_f = float(tol)
    except (TypeError, ValueError):
        raise ValueError(f"tol must be a finite number in [0, 1], got {tol!r}") from None
    if not math.isfinite(tol_f) or tol_f < 0.0 or tol_f > 1.0:
        raise ValueError(f"tol must be a finite number in [0, 1], got {tol!r}")

    pre = list(control_pre)
    cand = list(candidate)
    post = list(control_post)
    reasons: List[str] = []

    pre_finite, pre_ok = _coerce_nonneg_finite(pre)
    cand_finite, cand_ok = _coerce_nonneg_finite(cand)
    post_finite, post_ok = _coerce_nonneg_finite(post)
    if not pre_ok:
        reasons.append("control_pre contains non-finite, negative, or non-numeric samples")
    if not cand_ok:
        reasons.append("candidate contains non-finite, negative, or non-numeric samples")
    if not post_ok:
        reasons.append("control_post contains non-finite, negative, or non-numeric samples")
    data_ok = pre_ok and cand_ok and post_ok

    med_pre = median(pre_finite) if pre_finite else 0.0
    med_cand = median(cand_finite) if cand_finite else 0.0
    med_post = median(post_finite) if post_finite else 0.0

    enough = len(pre) >= min_samples and len(cand) >= min_samples and len(post) >= min_samples
    if not enough:
        reasons.append(
            f"insufficient samples (need >= {min_samples} per phase, "
            f"got {len(pre)}/{len(cand)}/{len(post)})"
        )

    if higher_better:
        beats_pre = med_cand > med_pre
        beats_post = med_cand > med_post
    else:
        beats_pre = med_cand < med_pre
        beats_post = med_cand < med_post
    if not beats_pre:
        reasons.append(f"candidate does not beat control_pre ({med_cand:.4g} vs {med_pre:.4g})")
    if not beats_post:
        reasons.append(f"candidate does not beat control_post ({med_cand:.4g} vs {med_post:.4g})")

    guardrail_results: Dict[str, bool] = {}
    guardrails_ok = True
    if guardrails is not None:
        try:
            guardrail_items = list(guardrails.items())
        except AttributeError:
            reasons.append("guardrails malformed: not a mapping")
            guardrails_ok = False
            guardrail_items = []
        try:
            higher_map = dict(guardrail_higher_better) if guardrail_higher_better else {}
        except (TypeError, ValueError):
            higher_map = {}
        for name, triple in guardrail_items:
            try:
                pre_vals = _coerce_nonneg_finite(list(triple["control_pre"]))
                cand_vals = _coerce_nonneg_finite(list(triple["candidate"]))
                post_vals = _coerce_nonneg_finite(list(triple["control_post"]))
            except (KeyError, TypeError, AttributeError):
                reasons.append(f"guardrail {name} malformed: expected control_pre/candidate/control_post lists")
                guardrail_results[str(name)] = False
                guardrails_ok = False
                continue
            g_pre_vals, g_pre_ok = pre_vals
            g_cand_vals, g_cand_ok = cand_vals
            g_post_vals, g_post_ok = post_vals
            if not (len(g_pre_vals) and len(g_cand_vals) and len(g_post_vals)):
                reasons.append(f"guardrail {name} malformed: empty samples")
                guardrail_results[str(name)] = False
                guardrails_ok = False
                continue
            if not (g_pre_ok and g_cand_ok and g_post_ok):
                reasons.append(f"guardrail {name} contains non-finite, negative, or non-numeric samples")
                guardrail_results[str(name)] = False
                guardrails_ok = False
                continue
            g_pre = median(g_pre_vals)
            g_cand = median(g_cand_vals)
            g_post = median(g_post_vals)
            g_higher = bool(higher_map.get(name, True))
            if g_higher:
                ok = g_cand >= g_pre * (1.0 - tol_f) and g_cand >= g_post * (1.0 - tol_f)
            else:
                ok = g_cand <= g_pre * (1.0 + tol_f) and g_cand <= g_post * (1.0 + tol_f)
            guardrail_results[str(name)] = bool(ok)
            if not ok:
                guardrails_ok = False
                reasons.append(
                    f"guardrail {name} regressed >{tol_f * 100:.0f}% "
                    f"({g_cand:.4g} vs pre {g_pre:.4g} post {g_post:.4g})"
                )

    accepted = bool(
        data_ok
        and enough
        and beats_pre
        and beats_post
        and guardrails_ok
        and all(guardrail_results.values())
    )
    return {
        "accepted": accepted,
        "median_control_pre": med_pre,
        "median_candidate": med_cand,
        "median_control_post": med_post,
        "beats_control_pre": bool(beats_pre),
        "beats_control_post": bool(beats_post),
        "guardrails": guardrail_results,
        "reasons": reasons,
    }
