# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""freesilicon-twin: Pure-Python SOLAR Digital Twin SDK & GRPO RL reward oracle."""

from __future__ import annotations

from .adapters import discover_adapters, register_adapter
from .evolve_runner import (
    AlphaEvolveRunner,
    DpoTraceExporter,
    EnsembleMutator,
    OpenAICompatDiffMutator,
    SubprocessEvaluator,
    apply_diff_blocks,
)
from .map_elites import FeatureAxis, MapElitesArchive, StagnationSignal, default_axes
from .profiles import apply_profile_overlay, apply_profile_overlays, list_targets, load_profile, load_profile_overlay
from .receipt import (
    RECEIPT_VERSION,
    SolarReceipt,
    list_bundled_receipts,
    load_bundled_receipt,
    validate_calibration_receipt,
)
from .roofline import (
    eval_directional_handoff_us,
    eval_profile_thermal_watts,
    eval_serial_bus_bw_gbps,
    eval_thermal_rail_watts,
    score_completion,
    score_kernel,
    select_opp_point,
    verify_sol_receipt,
)
from .schema import SCHEMA_VERSION, validate_verdict

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "RECEIPT_VERSION",
    "SolarReceipt",
    "list_bundled_receipts",
    "load_bundled_receipt",
    "validate_calibration_receipt",
    "FeatureAxis",
    "MapElitesArchive",
    "StagnationSignal",
    "default_axes",
    "AlphaEvolveRunner",
    "DpoTraceExporter",
    "EnsembleMutator",
    "OpenAICompatDiffMutator",
    "SubprocessEvaluator",
    "apply_diff_blocks",
    "score_kernel",
    "score_completion",
    "eval_thermal_rail_watts",
    "eval_serial_bus_bw_gbps",
    "select_opp_point",
    "eval_profile_thermal_watts",
    "eval_directional_handoff_us",
    "list_targets",
    "load_profile",
    "load_profile_overlay",
    "apply_profile_overlay",
    "apply_profile_overlays",
    "validate_verdict",
    "verify_sol_receipt",
    "discover_adapters",
    "register_adapter",
]
