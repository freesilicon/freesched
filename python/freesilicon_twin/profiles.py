# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Bundled hardware roofline profiles and target discovery."""

from __future__ import annotations

import copy
import functools
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

_PROFILES_DIR = Path(__file__).resolve().parent / "data" / "profiles"
OVERLAY_ENV_VAR = "FREESILICON_TWIN_OVERLAY"
OPP_POLICIES = ("peak", "efficiency", "balanced")
ProfileOverlay = str | Path | Dict[str, Any]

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
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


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
    "gpu_gflops_fp32",
    "gpu_gops_int8_dot4x8",
    "eff_bw_ratio_concurrent_gpu_cpu",
    "tpu_weight_stream_peak_gbps",
    "prefer_fp16_dequant",
    "opp_policy",
)

_OPP_LADDER_KEYS = ("gpu_opp_ladder", "tpu_opp_ladder")
_MEASUREMENT_BLOCK_KEYS = (
    "mif_floor_characterization",
    "precision_summary",
    "sram_residency_cliff",
    "systolic_characterization",
    "sustained_observed",
    "volcanic_ddx_chase_handoff",
    "stock_devfreq_bounds_hz",
    "mte_state",
    "odpm",
    "dmesg_hygiene",
    "pf_state_provenance",
)
_OVERLAY_BLOCK_KEYS = (
    "thermal_power_model",
    "directional_handoff_us",
    "iif_kthread_quirk_edges",
    "calibration",
    "htp_calibration",
    "adreno_vulkan",
    "dmabuf_handoff",
    *_OPP_LADDER_KEYS,
    *_MEASUREMENT_BLOCK_KEYS,
)


def _validate_measurements(value: Any, field: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{field} must have non-empty string keys")
            _validate_measurements(child, f"{field}.{key}")
    elif isinstance(value, list):
        for child in value:
            _validate_measurements(child, field)
    elif not isinstance(value, (str, bool)) and not _finite_number(value):
        raise ValueError(f"{field} must contain finite JSON measurements")


def _serial_bus_ceiling(buses: Any) -> float:
    if not isinstance(buses, (list, tuple)) or not buses:
        return 0.0
    if any(not _finite_number(bw) or bw <= 0 for bw in buses):
        return 0.0
    return float(min(buses))


def _normalize_opp_point(point: Any, memory_bound: bool) -> Dict[str, float]:
    """Normalize flat OPPs and per-kernel measurements to MHz, Gops/s, GB/s, and W."""
    if not isinstance(point, dict):
        raise ValueError("OPP point must be an object")
    _validate_measurements(point, "OPP point")

    def number(record: Dict[str, Any], key: str, scale: float = 1.0) -> float:
        value = record.get(key, 0.0)
        if not _finite_number(value) or value < 0 or not math.isfinite(float(value) * scale):
            raise ValueError(f"OPP {key} must resolve to a finite number >= 0")
        return float(value) * scale

    freq = 0.0
    for key in ("freq_mhz", "gpu_freq_mhz", "tpu_freq_mhz", "freq_hz", "gpu_freq_hz", "tpu_freq_hz"):
        if key in point:
            value = number(point, key, 1e-6 if key.endswith("_hz") else 1.0)
            if value <= 0:
                raise ValueError(f"OPP {key} must be > 0")
            freq = freq or value
    if not freq:
        raise ValueError("OPP point requires a positive frequency")

    kernels = point.get("kernels", {})
    if not isinstance(kernels, dict) or any(not isinstance(row, dict) for row in kernels.values()):
        raise ValueError("OPP kernels must map names to measurement objects")
    fp16, int8, gemv = (kernels.get(name, {}) for name in ("fp16", "int8", "gemv"))
    measured = gemv if memory_bound and gemv else fp16
    fp16_rate = number(point, "fp16_gflops")
    int8_rate = number(point, "int8_gops")
    tpu_rate = number(point, "tops", 1000.0)
    measured_fp16 = number(fp16, "metric_value")
    measured_int8 = number(int8, "metric_value")
    measured_bw = number(gemv, "metric_value")
    bw = number(point, "mem_bw_gbps") or measured_bw
    if "serial_bus_bw_gbps" in point:
        ceiling = _serial_bus_ceiling(point["serial_bus_bw_gbps"])
        if not ceiling:
            raise ValueError("OPP serial_bus_bw_gbps requires positive, finite ceilings")
        bw = min(bw, ceiling) if bw else ceiling
    gpu_watts = number(measured, "gpu_watts") or number(point, "gpu_watts")
    tpu_watts = number(point, "tpu_watts")
    watts = number(point, "watts") or gpu_watts or tpu_watts
    fabric = (number(point, "fabric_watts") if "fabric_watts" in point
              else number(measured if "gmc_watts" in measured else point, "gmc_watts"))
    if not math.isfinite(watts + fabric):
        raise ValueError("OPP total power must be finite")
    return {
        "freq_mhz": freq,
        "fp16_gflops": fp16_rate or measured_fp16 or tpu_rate,
        "int8_gops": int8_rate or measured_int8 or tpu_rate,
        "mem_bw_gbps": bw,
        "watts": watts,
        "fabric_watts": fabric,
        "measured_bw": measured_bw > 0 and not point.get("mem_bw_gbps"),
    }


def _mif_tier_points(mif: Dict[str, Any]) -> Iterable[Dict[str, float]]:
    """Decode measured memory-fabric configurations at a fixed core clock."""
    for key, rows in mif.items():
        match = re.fullmatch(r"mif_tier_knee_(\d+(?:\.\d+)?)mhz", key)
        if match is None:
            continue
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{key} must be a non-empty list")
        for row in rows:
            if not isinstance(row, dict) or "gemv_gbps" not in row:
                raise ValueError(f"{key} rows require gemv_gbps")
            point = _normalize_opp_point({
                "freq_mhz": float(match[1]),
                "kernels": {"gemv": {
                    "metric_value": row["gemv_gbps"],
                    "gpu_watts": row.get("gpu_watts", 0.0),
                    "gmc_watts": row.get("gmc_watts", 0.0),
                }},
            }, memory_bound=True)
            if point["mem_bw_gbps"] <= 0:
                raise ValueError(f"{key} gemv_gbps must be > 0")
            yield point


def _validate_opp_profile(profile: Dict[str, Any], target: str) -> None:
    for key in ("gpu_gflops_fp32", "gpu_gops_int8_dot4x8", "tpu_weight_stream_peak_gbps"):
        if key in profile:
            _require_nonnegative_number(profile, key, "profile", target)
    ratio = "eff_bw_ratio_concurrent_gpu_cpu"
    if ratio in profile:
        _require_positive_number(profile, ratio, "profile", target)
        if profile[ratio] > 1.0:
            raise ValueError(f"Invalid profile for {target!r}: {ratio} must be <= 1")
    if "prefer_fp16_dequant" in profile:
        _require_bool(profile, "prefer_fp16_dequant", "profile", target)
    if "opp_policy" in profile and profile["opp_policy"] not in OPP_POLICIES:
        raise ValueError(f"Invalid profile for {target!r}: opp_policy must be peak, efficiency, or balanced")
    for key in _OPP_LADDER_KEYS:
        if key in profile:
            ladder = profile[key]
            if not isinstance(ladder, list) or not ladder:
                raise ValueError(f"{key} must be a non-empty list of points")
            for point in ladder:
                _normalize_opp_point(point, memory_bound=False)
                _normalize_opp_point(point, memory_bound=True)
    for key in _MEASUREMENT_BLOCK_KEYS:
        if key in profile:
            if not isinstance(profile[key], dict):
                raise ValueError(f"{key} must be an object")
            _validate_measurements(profile[key], key)
    mif = profile.get("mif_floor_characterization", {})
    if "serial_bus_bw_gbps" in mif and not _serial_bus_ceiling(mif["serial_bus_bw_gbps"]):
        raise ValueError("mif_floor_characterization.serial_bus_bw_gbps requires positive, finite ceilings")
    for _ in _mif_tier_points(mif):
        pass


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
        if not _finite_number(value):
            raise ValueError(f"Invalid profile for {target!r}: {key} must be a finite number")
        number = float(value)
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
    _validate_opp_profile(profile, target)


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
    _validate_opp_profile(raw, path.name)
    return raw


def apply_profile_overlay(
    base_profile: Dict[str, Any],
    overlay: Dict[str, Any],
    *,
    target: str = "",
) -> Dict[str, Any]:
    """Merge an external profile overlay onto a deep copy of ``base_profile``."""
    return apply_profile_overlays(base_profile, (overlay,), target=target)


def apply_profile_overlays(
    base_profile: Dict[str, Any],
    overlays: Iterable[Dict[str, Any]],
    *,
    target: str = "",
) -> Dict[str, Any]:
    """Apply overlays in order. Each supplied field replaces the previous value."""
    merged = copy.deepcopy(base_profile)
    base_target = str(merged.get("schema_target") or merged.get("soc") or target or "overlay")
    norm_base = base_target.strip().lower()
    base_file = _TARGET_FILES.get(norm_base)
    validated = False
    for overlay in overlays:
        if not isinstance(overlay, dict):
            raise ValueError("Profile overlay must be a JSON object")
        target_key = "schema_target" if "schema_target" in overlay else "soc"
        if target_key in overlay:
            overlay_target = overlay[target_key]
            if not isinstance(overlay_target, str) or not overlay_target.strip():
                raise ValueError(f"Profile overlay {target_key} must be a non-empty string")
            norm_over = overlay_target.strip().lower()
            if norm_over != norm_base and (base_file is None or _TARGET_FILES.get(norm_over) != base_file):
                raise ValueError(
                    f"Profile overlay {target_key}={overlay_target!r} does not match target {base_target!r}"
                )
        for key in (*_OVERLAY_SCALAR_KEYS, *_OVERLAY_BLOCK_KEYS):
            if key in overlay:
                merged[key] = copy.deepcopy(overlay[key])
        _validate_profile(merged, target or base_target)
        validated = True
    if not validated:
        _validate_profile(merged, target or base_target)
    return merged


@functools.lru_cache(maxsize=32)
def _load_overlay_cached(path_str: str, mtime_ns: int) -> Dict[str, Any]:
    _ = mtime_ns
    return load_profile_overlay(path_str)


def _resolve_overlay_arg(
    profile_overlay: ProfileOverlay | Sequence[ProfileOverlay] | None,
) -> List[Dict[str, Any]]:
    if profile_overlay is None:
        env_paths = os.environ.get(OVERLAY_ENV_VAR, "").strip()
        if not env_paths:
            return []
        # An existing single path can contain a literal separator.
        profile_overlay = (
            env_paths if Path(env_paths).expanduser().is_file()
            else [path.strip() for path in re.split(f"[,{re.escape(os.pathsep)}]", env_paths)]
        )
    entries = profile_overlay if isinstance(profile_overlay, (list, tuple)) else (profile_overlay,)
    overlays: List[Dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry, dict):
            overlays.append(entry)
            continue
        if not isinstance(entry, (str, Path)) or entry == "":
            raise ValueError("Profile overlay must be a path or an object")
        path = Path(entry).expanduser()
        try:
            st = path.stat()
        except OSError as exc:
            raise ValueError(f"Profile overlay not found: {path}") from exc
        overlays.append(_load_overlay_cached(str(path.resolve()), st.st_mtime_ns))
    return overlays


def resolve_profile_or_none(
    target: Any,
    *,
    profile_overlay: ProfileOverlay | Sequence[ProfileOverlay] | None = None,
) -> Dict[str, Any] | None:
    """Fast cached profile lookup returning None if target is unsupported."""
    if not isinstance(target, str) or not target.strip():
        return None
    key = target.strip().lower()
    if key not in _TARGET_FILES:
        return None
    base = _load_profile_cached(key)
    overlays = _resolve_overlay_arg(profile_overlay)
    return apply_profile_overlays(base, overlays, target=target) if overlays else base


def load_profile(
    target: str = "tensor_g5",
    *,
    profile_overlay: ProfileOverlay | Sequence[ProfileOverlay] | None = None,
) -> Dict[str, Any]:
    """Load a bundled SOLAR hardware profile by target name (returns a deep copy)."""
    if not isinstance(target, str):
        raise ValueError(f"target must be a string, got {type(target).__name__}")
    base = _load_profile_cached(target)
    overlays = _resolve_overlay_arg(profile_overlay)
    return apply_profile_overlays(base, overlays, target=target) if overlays else copy.deepcopy(base)
