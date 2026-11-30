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

_DMABUF_STAGES = (
    "dma_heap_alloc",
    "dma_buf_sync",
    "vk_dmabuf_import",
    "sync_fd_fence",
    "fastrpc_mem_map",
    "fastrpc_mem_unmap",
    "cpu_readback_sync",
)


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and float(value) == float(value)
        and float(value) not in (float("inf"), float("-inf"))
    )


def _require_positive_number(block: Dict[str, Any], key: str, ctx: str, target: str) -> None:
    if key not in block:
        raise ValueError(f"Invalid profile for {target!r}: {ctx} missing field {key!r}")
    value = block[key]
    if not _finite_number(value) or float(value) <= 0.0:
        raise ValueError(f"Invalid profile for {target!r}: {ctx}.{key} must be a finite number > 0")


def _require_nonnegative_number(block: Dict[str, Any], key: str, ctx: str, target: str) -> None:
    if key not in block:
        raise ValueError(f"Invalid profile for {target!r}: {ctx} missing field {key!r}")
    value = block[key]
    if not _finite_number(value) or float(value) < 0.0:
        raise ValueError(f"Invalid profile for {target!r}: {ctx}.{key} must be a finite number >= 0")


def _require_positive_int(block: Dict[str, Any], key: str, ctx: str, target: str) -> None:
    if key not in block:
        raise ValueError(f"Invalid profile for {target!r}: {ctx} missing field {key!r}")
    value = block[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"Invalid profile for {target!r}: {ctx}.{key} must be an integer >= 1")


def _require_bool(block: Dict[str, Any], key: str, ctx: str, target: str) -> None:
    if key not in block:
        raise ValueError(f"Invalid profile for {target!r}: {ctx} missing field {key!r}")
    if not isinstance(block[key], bool):
        raise ValueError(f"Invalid profile for {target!r}: {ctx}.{key} must be a boolean")


def _validate_calibration_blocks(profile: Dict[str, Any], target: str) -> None:
    """Fail closed on malformed optional QCS9075 calibration blocks."""
    if "htp_calibration" in profile:
        block = profile["htp_calibration"]
        if not isinstance(block, dict):
            raise ValueError(f"Invalid profile for {target!r}: htp_calibration must be an object")
        for key in ("htp_count_max", "hvx_units_per_htp", "hvx_threads_per_htp_max", "hvx_vector_bytes", "vtcm_bytes_per_htp"):
            _require_positive_int(block, key, "htp_calibration", target)
        for key in (
            "clock_turbo_plus_mhz",
            "clock_default_mhz",
            "lut4_weight_bytes_per_elem",
            "lut4_gops_per_thread_vtcm",
            "lut4_gops_per_thread_ddr",
            "rpc_roundtrip_us_per_htp",
            "rpc_marshal_gbps",
            "rpc_marshal_bytes_per_elem",
        ):
            _require_positive_number(block, key, "htp_calibration", target)
        for key in ("lut_prologue_ops_per_weight_byte_vtcm", "lut_prologue_ops_per_weight_byte_ddr"):
            _require_nonnegative_number(block, key, "htp_calibration", target)
        _require_nonnegative_number(block, "thread_contention_alpha", "htp_calibration", target)
        if float(block["thread_contention_alpha"]) >= 1.0:
            raise ValueError(f"Invalid profile for {target!r}: htp_calibration.thread_contention_alpha must be < 1")
        if "arch" in block and (not isinstance(block["arch"], str) or not block["arch"].strip()):
            raise ValueError(f"Invalid profile for {target!r}: htp_calibration.arch must be a non-empty string")
    if "adreno_vulkan" in profile:
        block = profile["adreno_vulkan"]
        if not isinstance(block, dict):
            raise ValueError(f"Invalid profile for {target!r}: adreno_vulkan must be an object")
        _require_positive_int(block, "subgroup_size", "adreno_vulkan", target)
        for key in ("has_storage_8bit", "has_storage_16bit", "has_int8_dot_product", "has_shader_float16", "has_coop_matrix"):
            _require_bool(block, key, "adreno_vulkan", target)
        for key in (
            "coalesced_bw_gbps",
            "dp4a_sustained_gops",
            "fp16_sustained_gflops",
            "dp4a_weight_bytes_per_elem",
            "fp16_weight_bytes_per_elem",
            "dp4a_output_bytes_per_elem",
            "fp16_output_bytes_per_elem",
        ):
            _require_positive_number(block, key, "adreno_vulkan", target)
    if "dmabuf_handoff" in profile:
        block = profile["dmabuf_handoff"]
        if not isinstance(block, dict):
            raise ValueError(f"Invalid profile for {target!r}: dmabuf_handoff must be an object")
        _require_positive_int(block, "reference_buffers", "dmabuf_handoff", target)
        for stage in _DMABUF_STAGES:
            _require_nonnegative_number(block, f"{stage}_us", "dmabuf_handoff", target)
        if "per_buffer_stages" in block:
            stages = block["per_buffer_stages"]
            if not isinstance(stages, list) or any(not isinstance(s, str) or s not in _DMABUF_STAGES for s in stages):
                raise ValueError(f"Invalid profile for {target!r}: dmabuf_handoff.per_buffer_stages must list known stages")
    if "calibration" in profile:
        block = profile["calibration"]
        if not isinstance(block, dict):
            raise ValueError(f"Invalid profile for {target!r}: calibration must be an object")
        if "receipt" in block and (not isinstance(block["receipt"], str) or not block["receipt"].strip()):
            raise ValueError(f"Invalid profile for {target!r}: calibration.receipt must be a non-empty string")
        if "verified_error_pct" in block:
            value = block["verified_error_pct"]
            if not _finite_number(value) or not (0.0 <= float(value) <= 1.0):
                raise ValueError(f"Invalid profile for {target!r}: calibration.verified_error_pct must be finite in [0, 1]")
        if "max_mape_pct" in block:
            value = block["max_mape_pct"]
            if not _finite_number(value) or not (0.0 < float(value) <= 1.0):
                raise ValueError(f"Invalid profile for {target!r}: calibration.max_mape_pct must be finite in (0, 1]")
        if "points" in block:
            value = block["points"]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Invalid profile for {target!r}: calibration.points must be an integer >= 1")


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
    _validate_calibration_blocks(profile, target)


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
