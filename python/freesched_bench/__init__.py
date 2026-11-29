# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""freesched-bench: host-runnable SOLAR hill-climb benchmark harness."""

from __future__ import annotations

from .aba import MIN_SAMPLES, evaluate_aba, median
from .harness import run_benchmark
from .model import BenchProfile, ModelGeometry, default_geometry, get_profile
from .quality import needle_pass, parity_metrics, parity_pass, soak_pass
from .roofline import (
    bytes_per_token,
    decode_ceiling_tok_s,
    kv_footprint_bytes,
    memory_fits,
    prefill_ceiling_tok_s,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MIN_SAMPLES",
    "evaluate_aba",
    "median",
    "run_benchmark",
    "BenchProfile",
    "ModelGeometry",
    "default_geometry",
    "get_profile",
    "needle_pass",
    "parity_metrics",
    "parity_pass",
    "soak_pass",
    "bytes_per_token",
    "decode_ceiling_tok_s",
    "kv_footprint_bytes",
    "memory_fits",
    "prefill_ceiling_tok_s",
]
