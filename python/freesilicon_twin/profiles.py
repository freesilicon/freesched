# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Bundled hardware roofline profiles and target discovery."""

from __future__ import annotations

import copy
import functools
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROFILES_DIR = Path(__file__).resolve().parent / "data" / "profiles"
OVERLAY_ENV_VAR = "FREESILICON_TWIN_OVERLAY"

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


_OVERLAY_SCALAR_KEYS = (
    "eff_bw_ratio",
    "mem_bw_gbps",
    "handoff_us",
    "tpu_tops",
    "tpu_watts",
    "tpu_launch_us",
    "gpu_gflops",
    "gpu_watts",
    "gpu_launch_us",
    "cpu_gflops",
    "cpu_watts",
    "cpu_launch_us",
    "sram_limit_bytes",
    "prefill_m_threshold",
    "sme2",
    "iif_kthread_quirk",
    "iif_kthread_penalty_us",
)

_OVERLAY_BLOCK_KEYS = (
    "thermal_power_model",
    "directional_handoff_us",
    "iif_kthread_quirk_edges",
    "calibration",
    "htp_calibration",
    "adreno_vulkan",
    "dmabuf_handoff",
)


def _validate_thermal_power_model(block: Any, target: str) -> None:
    if not isinstance(block, dict):
        raise ValueError(f"Invalid profile for {target!r}: thermal_power_model must be an object")
    rails = block.get("rails")
    if not isinstance(rails, dict) or not rails:
        raise ValueError(f"Invalid profile for {target!r}: thermal_power_model.rails must be a non-empty object")
    for rail_name, rail_spec in rails.items():
        if not isinstance(rail_name, str) or not rail_name.strip():
            raise ValueError(f"Invalid profile for {target!r}: thermal_power_model.rails keys must be non-empty strings")
        if not isinstance(rail_spec, dict):
            raise ValueError(f"Invalid profile for {target!r}: rail {rail_name!r} must be an object")
        params = rail_spec.get("parameters") if isinstance(rail_spec.get("parameters"), dict) else rail_spec
        if "parameters" in rail_spec and not isinstance(rail_spec["parameters"], dict):
            raise ValueError(f"Invalid profile for {target!r}: rail {rail_name!r}.parameters must be an object")
        model = str(rail_spec.get("model") or params.get("model") or "linear").strip().lower()
        if model not in ("linear", "linearized", "exp", "exponential"):
            raise ValueError(f"Invalid profile for {target!r}: unsupported thermal rail model {model!r} on {rail_name!r}")
        for num_key in (
            "t0_c",
            "t_ref_c",
            "ref_temp_c",
            "k_t_w_per_c",
            "k_w_per_c",
            "slope_w_per_c",
            "k_t_mw_per_c",
            "alpha_per_c",
            "coeff",
        ):
            if num_key in params and not _finite_number(params[num_key]):
                raise ValueError(f"Invalid profile for {target!r}: {rail_name}.{num_key} must be a finite number")
        for nonneg_key in ("p0_w", "p_dyn_w", "p_leak0_w"):
            if nonneg_key in params:
                _require_nonnegative_number(params, nonneg_key, f"thermal_power_model.rails.{rail_name}", target)


def _validate_directional_handoff(profile: Dict[str, Any], target: str) -> None:
    if "directional_handoff_us" in profile:
        dmap = profile["directional_handoff_us"]
        if not isinstance(dmap, dict):
            raise ValueError(f"Invalid profile for {target!r}: directional_handoff_us must be an object")
        for edge_key, edge_val in dmap.items():
            if not isinstance(edge_key, str) or not edge_key.strip():
                raise ValueError(f"Invalid profile for {target!r}: directional_handoff_us keys must be strings")
            if not _finite_number(edge_val) or float(edge_val) < 0.0:
                raise ValueError(f"Invalid profile for {target!r}: directional_handoff_us[{edge_key!r}] must be >= 0")
    if "iif_kthread_quirk" in profile and not isinstance(profile["iif_kthread_quirk"], bool):
        raise ValueError(f"Invalid profile for {target!r}: iif_kthread_quirk must be a boolean")
    if "iif_kthread_penalty_us" in profile:
        _require_nonnegative_number(profile, "iif_kthread_penalty_us", "profile", target)
    if "iif_kthread_quirk_edges" in profile:
        edges = profile["iif_kthread_quirk_edges"]
        if not isinstance(edges, list) or any(not isinstance(e, str) or not e.strip() for e in edges):
            raise ValueError(f"Invalid profile for {target!r}: iif_kthread_quirk_edges must be a list of strings")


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
    if "thermal_power_model" in profile:
        _validate_thermal_power_model(profile["thermal_power_model"], target)
    _validate_directional_handoff(profile, target)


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


def load_profile_overlay(overlay_path: str | Path) -> Dict[str, Any]:
    """Load and validate an external JSON profile overlay without mutating bundled defaults."""
    path = Path(overlay_path).expanduser()
    if not path.is_file():
        raise ValueError(f"Profile overlay not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse profile overlay {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Profile overlay {path} must be a JSON object")
    return raw


def apply_profile_overlay(
    base_profile: Dict[str, Any],
    overlay: Dict[str, Any],
    *,
    target: str = "",
) -> Dict[str, Any]:
    """Merge an external profile overlay onto a deep copy of ``base_profile``."""
    if not isinstance(overlay, dict):
        raise ValueError("Profile overlay must be a JSON object")
    merged = copy.deepcopy(base_profile)
    base_target = str(merged.get("schema_target") or merged.get("soc") or target or "overlay")

    overlay_target = overlay.get("schema_target") or overlay.get("soc")
    if isinstance(overlay_target, str) and overlay_target.strip():
        norm_base = base_target.strip().lower()
        norm_over = overlay_target.strip().lower()
        base_file = _TARGET_FILES.get(norm_base)
        over_file = _TARGET_FILES.get(norm_over)
        if norm_over != norm_base and (base_file is None or over_file != base_file):
            raise ValueError(
                f"Profile overlay schema_target={overlay_target!r} does not match target {base_target!r}"
            )

    for key in _OVERLAY_SCALAR_KEYS:
        if key in overlay:
            merged[key] = copy.deepcopy(overlay[key])
    for key in _OVERLAY_BLOCK_KEYS:
        if key in overlay:
            merged[key] = copy.deepcopy(overlay[key])

    _validate_profile(merged, target or base_target)
    return merged


@functools.lru_cache(maxsize=32)
def _load_overlay_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    _ = mtime_ns
    return load_profile_overlay(path_str)


def _resolve_overlay_arg(profile_overlay: str | Path | Dict[str, Any] | None) -> Dict[str, Any] | None:
    if profile_overlay is None:
        env_path = os.environ.get(OVERLAY_ENV_VAR, "").strip()
        if not env_path:
            return None
        profile_overlay = env_path
    if isinstance(profile_overlay, dict):
        return profile_overlay
    path = Path(profile_overlay).expanduser()
    try:
        st = path.stat()
    except OSError as exc:
        raise ValueError(f"Profile overlay not found: {path}") from exc
    return _load_overlay_cached(str(path.resolve()), st.st_mtime_ns)


def resolve_profile_or_none(
    target: Any,
    *,
    profile_overlay: str | Path | Dict[str, Any] | None = None,
) -> Dict[str, Any] | None:
    """Fast cached profile lookup returning None if target is unsupported."""
    if not isinstance(target, str) or not target.strip():
        return None
    key = target.strip().lower()
    if key not in _TARGET_FILES:
        return None
    base = _load_profile_cached(key)
    overlay_dict = _resolve_overlay_arg(profile_overlay)
    if overlay_dict is None:
        return base
    return apply_profile_overlay(base, overlay_dict, target=target)


def load_profile(
    target: str = "tensor_g5",
    *,
    profile_overlay: str | Path | Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Load a bundled SOLAR hardware profile by target name (returns a deep copy)."""
    if not isinstance(target, str):
        raise ValueError(f"target must be a string, got {type(target).__name__}")
    base = copy.deepcopy(_load_profile_cached(target))
    overlay_dict = _resolve_overlay_arg(profile_overlay)
    if overlay_dict is None:
        return base
    return apply_profile_overlay(base, overlay_dict, target=target)
