# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Control-Candidate-Control (A/B/A) statistical gate."""

from __future__ import annotations

import statistics
from typing import Dict, List, Mapping, Sequence

MIN_SAMPLES = 6
GUARDRAIL_TOL = 0.03


def median(values: Sequence[float]) -> float:
    """Return the median of a non-empty sequence."""
    return float(statistics.median(list(values)))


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
    by more than ``tol`` (3%) against either control.
    """
    pre = list(control_pre)
    cand = list(candidate)
    post = list(control_post)
    reasons: List[str] = []
    med_pre = median(pre) if pre else 0.0
    med_cand = median(cand) if cand else 0.0
    med_post = median(post) if post else 0.0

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
    if guardrails:
        higher_map = dict(guardrail_higher_better or {})
        for name, triple in guardrails.items():
            g_pre = median(list(triple["control_pre"]))
            g_cand = median(list(triple["candidate"]))
            g_post = median(list(triple["control_post"]))
            g_higher = bool(higher_map.get(name, True))
            if g_higher:
                ok = g_cand >= g_pre * (1.0 - tol) and g_cand >= g_post * (1.0 - tol)
            else:
                ok = g_cand <= g_pre * (1.0 + tol) and g_cand <= g_post * (1.0 + tol)
            guardrail_results[name] = bool(ok)
            if not ok:
                reasons.append(
                    f"guardrail {name} regressed >{tol * 100:.0f}% "
                    f"({g_cand:.4g} vs pre {g_pre:.4g} post {g_post:.4g})"
                )

    accepted = bool(enough and beats_pre and beats_post and all(guardrail_results.values()))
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
