# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Bundled hardware roofline profiles and target discovery."""

from __future__ import annotations

import copy
import functools
import json
from pathlib import Path
from typing import Any, Dict, List

_PROFILES_DIR = Path(__file__).resolve().parent / "data" / "profiles"

CANONICAL_TARGETS = (
    "tensor_g5",
    "laguna",
    "malibu",
    "buenos-a0",
    "host-mock",
    "volcanic-dxt-48-1536",
    "volcanic-cxtp-48-1536",
    "iq9075",
)

_TARGET_FILES: Dict[str, str] = {
    "tensor_g5": "tensor_g5.json",
    "tensor-g5": "tensor_g5.json",
    "pixel10": "tensor_g5.json",
    "laguna": "laguna.json",
    "malibu": "malibu.json",
    "tensor_g6": "malibu.json",
    "tensor-g6": "malibu.json",
    "pixel11": "malibu.json",
    "buenos-a0": "buenos_a0.json",
    "buenos_a0": "buenos_a0.json",
    "host-mock": "host_mock.json",
    "host_mock": "host_mock.json",
    "volcanic-dxt-48-1536": "volcanic_dxt_48_1536.json",
    "volcanic-cxtp-48-1536": "volcanic_cxtp_48_1536.json",
    "iq9075": "iq9075.json",
    "iq-9075": "iq9075.json",
    "qcom_iq9075": "iq9075.json",
    "qcom-iq9075": "iq9075.json",
    "qcs9075": "iq9075.json",
}


_INT_FIELDS: Dict[str, int] = {
    "sram_limit_bytes": 1,
    "prefill_m_threshold": 1,
}

_FLOAT_FIELDS: Dict[str, tuple] = {
    "mem_bw_gbps": (True, False),
    "eff_bw_ratio": (True, True),
    "tpu_tops": (False, False),
    "tpu_launch_us": (False, False),
    "gpu_gflops": (False, False),
    "gpu_launch_us": (False, False),
    "cpu_gflops": (False, False),
    "cpu_launch_us": (False, False),
    "handoff_us": (False, False),
}


def _validate_profile(profile: Any, target: str) -> None:
    """Fail closed on malformed or tampered profile data (ValueError)."""
    if not isinstance(profile, dict):
        raise ValueError(f"Invalid profile for {target!r}: expected a JSON object")
    for key in ("schema_target", "sme2", *_INT_FIELDS, *_FLOAT_FIELDS):
        if key not in profile:
            raise ValueError(f"Invalid profile for {target!r}: missing field {key!r}")
    schema_target = profile["schema_target"]
    if not isinstance(schema_target, str) or not schema_target.strip():
        raise ValueError(f"Invalid profile for {target!r}: bad schema_target")
    if not isinstance(profile["sme2"], bool):
        raise ValueError(f"Invalid profile for {target!r}: sme2 must be a boolean")
    for key, minimum in _INT_FIELDS.items():
        value = profile[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Invalid profile for {target!r}: {key} must be an integer >= {minimum}")
    for key, (exclusive, is_ratio) in _FLOAT_FIELDS.items():
        value = profile[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid profile for {target!r}: {key} must be numeric")
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            raise ValueError(f"Invalid profile for {target!r}: {key} must be finite")
        if exclusive and number <= 0.0:
            raise ValueError(f"Invalid profile for {target!r}: {key} must be > 0")
        if not exclusive and number < 0.0:
            raise ValueError(f"Invalid profile for {target!r}: {key} must be >= 0")
        if is_ratio and number > 1.0:
            raise ValueError(f"Invalid profile for {target!r}: {key} must be <= 1")
    if "ram_bytes" in profile:
        ram = profile["ram_bytes"]
        if isinstance(ram, bool) or not isinstance(ram, int) or ram <= 0:
            raise ValueError(f"Invalid profile for {target!r}: ram_bytes must be a positive integer")


def list_targets() -> List[str]:
    """Return the supported hardware target profile names."""
    return list(CANONICAL_TARGETS)


@functools.lru_cache(maxsize=32)
def _load_profile_cached(target: str) -> Dict[str, Any]:
    key = target.strip().lower()
    filename = _TARGET_FILES.get(key)
    if filename is None:
        supported = ", ".join(CANONICAL_TARGETS)
        raise ValueError(f"Unsupported target {target!r}; supported targets: {supported}")
    path = _PROFILES_DIR / filename
    profile = json.loads(path.read_text(encoding="utf-8"))
    _validate_profile(profile, target)
    return profile


def resolve_profile_or_none(target: Any) -> Dict[str, Any] | None:
    """Fast cached profile lookup returning None if target is unsupported."""
    if not isinstance(target, str) or not target.strip():
        return None
    key = target.strip().lower()
    if key not in _TARGET_FILES:
        return None
    return _load_profile_cached(key)


def load_profile(target: str = "tensor_g5") -> Dict[str, Any]:
    """Load a bundled SOLAR hardware profile by target name (returns a deep copy)."""
    if not isinstance(target, str):
        raise ValueError(f"target must be a string, got {type(target).__name__}")
    return copy.deepcopy(_load_profile_cached(target))
