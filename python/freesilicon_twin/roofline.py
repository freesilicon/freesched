# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Pure-Python SOLAR roofline evaluator, fail-closed spec parser, and GRPO reward hook."""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .adapters import (
    engine_missing_verdict,
    eval_freepvr_item,
    eval_freetile_item,
    find_freepvr_dir,
    find_freetile_bin,
    get_registered_adapter,
)
from .profiles import (
    OPP_POLICIES,
    _mif_tier_points,
    _normalize_opp_point,
    _serial_bus_ceiling,
    resolve_profile_or_none,
)
from .receipt import SolarReceipt
from .schema import SCHEMA_VERSION, VALID_DOMAINS, validate_verdict

_DATA_RECEIPTS_DIR = Path(__file__).resolve().parent / "data" / "receipts"
DEFAULT_TENSOR_G5_RECEIPT = _DATA_RECEIPTS_DIR / "tensor-g5-swiglu-b1.json"
DEFAULT_QCS9075_RECEIPT = _DATA_RECEIPTS_DIR / "qcs9075-iq9075-calibrated.json"

_RECEIPT_TARGET_FILES = {
    "tensor_g5": DEFAULT_TENSOR_G5_RECEIPT,
    "tensor-g5": DEFAULT_TENSOR_G5_RECEIPT,
    "laguna": DEFAULT_TENSOR_G5_RECEIPT,
    "iq9075": DEFAULT_QCS9075_RECEIPT,
    "iq-9075": DEFAULT_QCS9075_RECEIPT,
    "qcs9075": DEFAULT_QCS9075_RECEIPT,
    "qcom_iq9075": DEFAULT_QCS9075_RECEIPT,
    "qcom-iq9075": DEFAULT_QCS9075_RECEIPT,
}

_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)
_TAG_BLOCK_RE = re.compile(r"<(?:kernel|spec|json)>\s*(.*?)\s*</(?:kernel|spec|json)>", re.DOTALL | re.IGNORECASE)

_KNOWN_SPEC_KEYS = frozenset(
    {
        "domain",
        "target",
        "workload",
        "name",
        "op",
        "m",
        "m_prefill",
        "m_decode",
        "k",
        "n",
        "h",
        "dtype",
        "chained_in_sram",
        "num_chunks",
        "sram_bytes",
        "gpu_online",
        "tpu_online",
        "fallback_copies",
        "ownership_race",
        "require_zero_copy",
        "nmse",
        "max_abs_err",
        "measured_hw_us",
        "prefill_m_threshold",
        "engine",
        "htp_count",
        "dsp_threads",
        "use_vtcm",
        "clock_mode",
        "include_rpc",
        "batch_dispatches",
        "handoff_buffers",
        "handoff_stage",
        "require_storage_8bit",
        "fixture",
        "hex",
        "bin",
        "payload",
        "input",
        "temp_c",
        "junction_temps_c",
        "iif_kthread_quirk",
        "iif_kthread_penalty_us",
        "prefill_dev",
        "attn_dev",
        "decode_dev",
        "handoff_edges",
        "profile_overlay",
        "opp_policy",
    }
)

_SINGLE_KERNEL_OPS = frozenset(
    {"GEMM", "PREFILL_GEMM", "DECODE_GEMV", "VISION_CONV", "ATTN_SOFTMAX", "ROPE", "RMS_NORM"}
)

_DTYPE_BYTES = {
    "F32": 4.0,
    "FP32": 4.0,
    "I32": 4.0,
    "F16": 2.0,
    "FP16": 2.0,
    "BF16": 2.0,
    "I8": 1.0,
    "INT8": 1.0,
    "INT8_EXT2_Q8_0": 1.0,
    "Q8_0": 34.0 / 32.0,
    "Q4_0": 18.0 / 32.0,
}
_QUANTIZED_DTYPES = {"I8", "INT8", "INT8_EXT2_Q8_0", "Q8_0", "Q4_0"}


def eval_serial_bus_bw_gbps(bus_bw_gbps: Iterable[float]) -> float:
    """Return the slowest bus ceiling, or zero for an invalid or empty chain."""
    try:
        return _serial_bus_ceiling(tuple(bus_bw_gbps))
    except TypeError:
        return 0.0


def select_opp_point(
    ladder: Iterable[Dict[str, Any]], policy: str = "peak", memory_bound: bool = False,
) -> Optional[Dict[str, float]]:
    """Return the best normalized point, or None when no point can be scored."""
    if policy not in OPP_POLICIES:
        raise ValueError("opp_policy must be peak, efficiency, or balanced")
    return _best_opp((_normalize_opp_point(point, memory_bound) for point in ladder), policy, memory_bound)


def _best_opp(
    points: Iterable[Dict[str, float]], policy: str, memory_bound: bool,
    *, bw_ceiling: float = math.inf, bw_ratio: float = 1.0,
) -> Optional[Dict[str, float]]:
    best = None
    best_score = 0.0
    for point in points:
        if memory_bound:
            ratio = 1.0 if point["measured_bw"] else bw_ratio
            rate = min(point["mem_bw_gbps"] * ratio, bw_ceiling)
        else:
            rate = point["fp16_gflops"]
        watts = point["watts"] + point["fabric_watts"]
        if rate <= 0 or (policy != "peak" and watts <= 0):
            continue
        score = rate
        if policy != "peak":
            score = rate / watts
            if policy == "balanced":
                score *= rate
        if score > best_score:
            best = point
            best_score = score
    return best


def _device_roofline(
    prof: Dict[str, Any], dev: str, policy: str, flops: float, traffic_bytes: float,
    weight_bytes: float, quantized: bool, thermal_watts: Dict[str, float],
) -> Tuple[float, float, float, Dict[str, Any]]:
    """Return the ideal time, effective time, device power, and model details."""
    role = _canonical_dev_role(dev)
    is_tpu = role == "tpu" and not dev.lower().startswith("htp")
    is_gpu = role == "gpu"
    device = role if role in ("gpu", "tpu") else "cpu"
    fp16 = (float(prof["tpu_tops"]) * 1000.0 if device == "tpu"
            else float(prof[f"{device}_gflops"]))
    int8 = float(prof.get("gpu_gops_int8_dot4x8", 0.0)) if is_gpu else 0.0
    watts = thermal_watts.get(device, float(prof[f"{device}_watts"]))
    bw = float(prof["mem_bw_gbps"])
    ratio = float(prof["eff_bw_ratio"])
    bw_ratio = ratio
    details: Dict[str, Any] = {}

    mif = prof.get("mif_floor_characterization", {})
    serial_ceiling = _serial_bus_ceiling(mif.get("serial_bus_bw_gbps")) if is_gpu else 0.0
    if serial_ceiling:
        bw = min(bw, serial_ceiling)
    spill = float(prof.get("tpu_weight_stream_peak_gbps", 0.0)) if is_tpu else 0.0
    cliff = spill > 0 and weight_bytes > prof["sram_limit_bytes"]
    ceiling = spill if cliff else math.inf

    dequant = is_gpu and bool(prof.get("prefer_fp16_dequant") or (0 < int8 < fp16))
    peak = int8 if quantized and int8 and not dequant else fp16
    ladder = prof.get(f"{role}_opp_ladder", ()) if is_gpu or is_tpu else ()
    if ladder:
        memory_bound = traffic_bytes / min(bw * ratio, ceiling) > flops / max(peak, 1e-9)
        points = [_normalize_opp_point(point, memory_bound) for point in ladder]
        if memory_bound and is_gpu:
            core_points = {point["freq_mhz"]: point for point in points}
            for tier in _mif_tier_points(mif):
                core = core_points.get(tier["freq_mhz"])
                if core:
                    tier["fp16_gflops"] = core["fp16_gflops"]
                    tier["int8_gops"] = core["int8_gops"]
                    points.append(tier)
        max_mhz = max(point["freq_mhz"] for point in points)
        for point in points:
            scale = point["freq_mhz"] / max_mhz
            point["fp16_gflops"] = point["fp16_gflops"] or fp16 * scale
            point["int8_gops"] = point["int8_gops"] or int8 * scale
            point["mem_bw_gbps"] = point["mem_bw_gbps"] or bw
            if serial_ceiling:
                point["mem_bw_gbps"] = min(point["mem_bw_gbps"], serial_ceiling)
            point["watts"] = point["watts"] or watts
        selected = _best_opp(points, policy, memory_bound, bw_ceiling=ceiling, bw_ratio=ratio)
        if selected:
            fp16, int8 = selected["fp16_gflops"], selected["int8_gops"]
            bw = selected["mem_bw_gbps"]
            if selected["measured_bw"]:
                bw_ratio = 1.0
            watts = selected["watts"] + selected["fabric_watts"]
            details.update(selected_opp_mhz=selected["freq_mhz"], opp_policy=policy)
            dequant = dequant or (is_gpu and 0 < int8 < fp16)
            peak = int8 if quantized and int8 and not dequant else fp16

    if is_gpu and quantized and (int8 or dequant):
        details.update(precision_mode="fp16_dequant" if dequant else "int8_dot",
                       peak_gops=peak, int8_gops=int8)
    if cliff:
        details["sram_cliff_hit"] = True
    eff_bw = min(bw * bw_ratio, ceiling)
    if details or serial_ceiling:
        details["effective_bw_gbps"] = eff_bw
    compute_us = (flops / max(peak * 1e9, 1.0)) * 1e6
    floor_us = max(compute_us, (traffic_bytes / (min(bw, ceiling) * 1e9)) * 1e6)
    active_us = max(compute_us, (traffic_bytes / (eff_bw * 1e9)) * 1e6)
    return floor_us, active_us, watts, details


def _extract_text_from_completion(completion: Any) -> Any:
    """Unwrap TRL conversational message lists into raw text when needed."""
    if isinstance(completion, list):
        if not completion:
            return ""
        # Handle TRL conversational format: [{"role": "assistant", "content": "..."}]
        if all(isinstance(msg, dict) and "content" in msg for msg in completion):
            for msg in reversed(completion):
                if msg.get("role") == "assistant":
                    return msg.get("content", "")
            return completion[-1].get("content", "")
        return completion
    return completion


def _try_parse_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from raw text, fenced markdown, or trailing object."""
    stripped = text.strip()
    if not stripped:
        return None

    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass

    for pattern in (_TAG_BLOCK_RE, _FENCED_BLOCK_RE):
        matches = pattern.findall(stripped)
        for candidate in reversed(matches):
            cand = candidate.strip()
            if cand.startswith("{"):
                try:
                    obj = json.loads(cand)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue

    # Scan for the last valid complete JSON dict in mixed reasoning + output text
    decoder = json.JSONDecoder()
    for idx in range(len(stripped) - 1, -1, -1):
        if stripped[idx] != "{":
            continue
        try:
            obj, end = decoder.raw_decode(stripped[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and not stripped[idx + end :].strip():
            return obj
    return None


def parse_spec(spec: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse and structurally validate a kernel/schedule spec; returns (dict, err_msg)."""
    unwrapped = _extract_text_from_completion(spec)
    parsed: Optional[Dict[str, Any]] = None

    if isinstance(unwrapped, dict):
        parsed = unwrapped
    elif isinstance(unwrapped, str):
        parsed = _try_parse_json_dict(unwrapped)
        if parsed is None:
            return None, "INVALID_SPEC: completion is not a valid JSON kernel/schedule object"
    else:
        return None, f"INVALID_SPEC: expected dict or JSON string, got {type(spec).__name__}"

    if not parsed:
        return None, "INVALID_SPEC: empty kernel/schedule specification"

    if not (_KNOWN_SPEC_KEYS & set(parsed.keys())):
        return None, "INVALID_SPEC: specification contains no recognized kernel or schedule fields"

    return parsed, None


def _parse_int_field(
    item: Dict[str, Any],
    key: str,
    default: int,
    *,
    min_value: int = 1,
) -> Tuple[Optional[int], Optional[str]]:
    if key not in item or item[key] is None:
        return default, None
    val = item[key]
    if isinstance(val, bool) or not isinstance(val, int):
        return None, f"INVALID_SPEC: field '{key}' must be an integer, got {val!r}"
    if val < min_value:
        return None, f"INVALID_SPEC: field '{key}' must be >= {min_value}, got {val}"
    return val, None


def _parse_bool_field(
    item: Dict[str, Any],
    key: str,
    default: bool,
) -> Tuple[Optional[bool], Optional[str]]:
    if key not in item or item[key] is None:
        return default, None
    val = item[key]
    if not isinstance(val, bool):
        return None, f"INVALID_SPEC: field '{key}' must be a boolean, got {val!r}"
    return val, None


def _parse_float_field(
    item: Dict[str, Any],
    key: str,
    default: Optional[float],
    *,
    allow_nan: bool = False,
    min_exclusive: Optional[float] = None,
    min_inclusive: Optional[float] = None,
) -> Tuple[Optional[float], Optional[str]]:
    if key not in item or item[key] is None:
        return default, None
    val = item[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None, f"INVALID_SPEC: field '{key}' must be numeric, got {val!r}"
    fval = float(val)
    if math.isnan(fval) or math.isinf(fval):
        if allow_nan:
            return fval, None
        return None, f"INVALID_SPEC: field '{key}' must be finite, got {val!r}"
    if min_exclusive is not None and fval <= min_exclusive:
        return None, f"INVALID_SPEC: field '{key}' must be > {min_exclusive}, got {val!r}"
    if min_inclusive is not None and fval < min_inclusive:
        return None, f"INVALID_SPEC: field '{key}' must be >= {min_inclusive}, got {val!r}"
    return fval, None


def _parse_junction_temps_field(
    item: Dict[str, Any],
    key: str = "junction_temps_c",
) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    if key not in item or item[key] is None:
        return None, None
    raw = item[key]
    if not isinstance(raw, dict):
        return None, f"INVALID_SPEC: field '{key}' must be an object mapping sensor/rail -> temp_c"
    parsed: Dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            return None, f"INVALID_SPEC: field '{key}' keys must be non-empty strings"
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, f"INVALID_SPEC: {key}[{k!r}] must be numeric"
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            return None, f"INVALID_SPEC: {key}[{k!r}] must be finite"
        parsed[k] = fv
    return parsed, None


def eval_thermal_rail_watts(
    rail_spec: Dict[str, Any],
    temp_c: Optional[float] = None,
) -> float:
    """Evaluate a generic temperature-compensated power rail model (linear or exp)."""
    if not isinstance(rail_spec, dict):
        raise ValueError("rail_spec must be a dict")
    params = rail_spec["parameters"] if isinstance(rail_spec.get("parameters"), dict) else rail_spec
    model = str(rail_spec.get("model") or params.get("model") or "linear").strip().lower()

    t_ref = 25.0
    for ref_key in ("t_ref_c", "ref_temp_c", "t0_c"):
        if ref_key in params and params[ref_key] is not None:
            rv = params[ref_key]
            if isinstance(rv, bool) or not isinstance(rv, (int, float)) or not math.isfinite(float(rv)):
                raise ValueError(f"Invalid {ref_key} in thermal rail spec")
            t_ref = float(rv)
            break

    if temp_c is None:
        t_eval = t_ref
    else:
        if isinstance(temp_c, bool) or not isinstance(temp_c, (int, float)) or not math.isfinite(float(temp_c)):
            raise ValueError(f"temp_c must be a finite number, got {temp_c!r}")
        t_eval = float(temp_c)

    delta_t = t_eval - t_ref

    if model in ("linear", "linearized"):
        if "p0_w" in params and params["p0_w"] is not None:
            base = float(params["p0_w"])
        else:
            base = float(params.get("p_dyn_w", 0.0)) + float(params.get("p_leak0_w", 0.0))
        slope = 0.0
        for s_key in ("slope_w_per_c", "k_w_per_c", "k_t_w_per_c", "coeff"):
            if s_key in params and params[s_key] is not None:
                slope = float(params[s_key])
                break
        else:
            if "k_t_mw_per_c" in params and params["k_t_mw_per_c"] is not None:
                slope = float(params["k_t_mw_per_c"]) / 1000.0
        if not (math.isfinite(base) and math.isfinite(slope)):
            raise ValueError("Non-finite linear thermal power parameters")
        return max(0.0, base + slope * delta_t)

    if model in ("exp", "exponential"):
        p_dyn = float(params.get("p_dyn_w", 0.0))
        p_leak0 = float(params.get("p_leak0_w", params.get("p0_w", 0.0)))
        alpha = float(params.get("alpha_per_c", params.get("coeff", 0.0)))
        if not (math.isfinite(p_dyn) and math.isfinite(p_leak0) and math.isfinite(alpha)):
            raise ValueError("Non-finite exponential thermal power parameters")
        arg = alpha * delta_t
        if arg > 50.0:
            raise ValueError(f"Thermal exponent alpha*delta_t={arg} exceeds safe bound (50.0)")
        return max(0.0, p_dyn + p_leak0 * math.exp(arg))

    raise ValueError(f"Unsupported thermal rail model {model!r}")


def eval_profile_thermal_watts(
    prof: Dict[str, Any],
    *,
    temp_c: Optional[float] = None,
    junction_temps_c: Optional[Dict[str, float]] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluate all configured rails in ``prof['thermal_power_model']``."""
    tpm = prof.get("thermal_power_model")
    if not isinstance(tpm, dict):
        return None
    rails = tpm.get("rails")
    if not isinstance(rails, dict) or not rails:
        return None

    jmap_lower: Dict[str, float] = {}
    if junction_temps_c:
        for k, v in junction_temps_c.items():
            jmap_lower[k.strip().lower()] = float(v)

    rail_watts: Dict[str, float] = {}
    temps_used: Dict[str, float] = {}
    vsys_key: Optional[str] = None

    for rail_name, rail_spec in rails.items():
        r_temp = temp_c
        if junction_temps_c:
            if rail_name in junction_temps_c:
                r_temp = float(junction_temps_c[rail_name])
            elif rail_name.strip().lower() in jmap_lower:
                r_temp = jmap_lower[rail_name.strip().lower()]
            else:
                sensor = rail_spec.get("sensor") if isinstance(rail_spec, dict) else None
                if isinstance(sensor, str):
                    if sensor in junction_temps_c:
                        r_temp = float(junction_temps_c[sensor])
                    elif sensor.strip().lower() in jmap_lower:
                        r_temp = jmap_lower[sensor.strip().lower()]
        watts = eval_thermal_rail_watts(rail_spec, temp_c=r_temp)
        rail_watts[rail_name] = watts
        if r_temp is not None:
            temps_used[rail_name] = float(r_temp)
        if rail_name.strip().upper() == "VSYS_ALL":
            vsys_key = rail_name

    est_watts = rail_watts[vsys_key] if vsys_key is not None else sum(rail_watts.values())
    return {
        "est_watts": est_watts,
        "rail_watts": rail_watts,
        "temps_c_used": temps_used,
    }


def _canonical_dev_role(dev: str) -> str:
    d = dev.strip().lower()
    if d.startswith("gpu"):
        return "gpu"
    if d in ("tpu", "htp") or d.startswith("tpu") or d.startswith("htp"):
        return "tpu"
    if d.startswith("cpu"):
        return "cpu"
    if d in ("dsp", "gxp") or d.startswith("dsp") or d.startswith("gxp"):
        return "dsp"
    return d


def _normalize_edge_key(edge_str: str) -> Optional[Tuple[str, str]]:
    s = edge_str.strip().lower()
    if "->" in s:
        parts = s.split("->", 1)
    elif "_to_" in s:
        parts = s.split("_to_", 1)
    else:
        return None
    src = _canonical_dev_role(parts[0])
    dst = _canonical_dev_role(parts[1])
    if not src or not dst:
        return None
    return src, dst


def eval_directional_handoff_us(
    prof: Dict[str, Any],
    src_dev: str,
    dst_dev: str,
    *,
    iif_kthread_quirk: Optional[bool] = None,
    iif_kthread_penalty_us: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute directional cross-IP handoff cost in microseconds, with optional R-IIF kthread quirk."""
    src_role = _canonical_dev_role(src_dev)
    dst_role = _canonical_dev_role(dst_dev)
    edge_label = f"{src_role}->{dst_role}"
    if src_role == dst_role:
        return {
            "edge": edge_label,
            "base_us": 0.0,
            "kthread_penalty_us": 0.0,
            "total_us": 0.0,
        }

    base_us = float(prof.get("handoff_us", 0.0))
    dir_map = prof.get("directional_handoff_us")
    if isinstance(dir_map, dict):
        for raw_k, raw_v in dir_map.items():
            if not isinstance(raw_k, str):
                continue
            parsed_edge = _normalize_edge_key(raw_k)
            if parsed_edge == (src_role, dst_role):
                base_us = float(raw_v)
                break

    quirk_active = bool(prof.get("iif_kthread_quirk", False)) if iif_kthread_quirk is None else bool(iif_kthread_quirk)
    penalty = 0.0
    if quirk_active:
        raw_edges = prof.get("iif_kthread_quirk_edges")
        if isinstance(raw_edges, list) and raw_edges:
            quirk_edges = {
                pe for pe in (_normalize_edge_key(e) for e in raw_edges if isinstance(e, str)) if pe is not None
            }
        else:
            quirk_edges = {("gpu", "tpu")}
        if (src_role, dst_role) in quirk_edges:
            raw_pen = (
                iif_kthread_penalty_us
                if iif_kthread_penalty_us is not None
                else prof.get("iif_kthread_penalty_us", 0.0)
            )
            penalty = max(0.0, float(raw_pen))

    return {
        "edge": edge_label,
        "base_us": base_us,
        "kthread_penalty_us": penalty,
        "total_us": base_us + penalty,
    }


def _fail_verdict(
    *,
    domain: str,
    target: str,
    workload: str,
    code: str,
    message: str,
    field: Optional[str],
    reward: float,
    t0: float,
    checks: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    safe_domain = domain if domain in VALID_DOMAINS else "freesched"
    prof = resolve_profile_or_none(target)
    schema_target = prof["schema_target"] if prof is not None else "laguna"
    eval_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {
        "schema_version": SCHEMA_VERSION,
        "domain": safe_domain,
        "target": schema_target,
        "sdk_target": target,
        "workload": workload or "invalid-spec",
        "pass": False,
        "reward": round(max(-1.0, min(-0.1, float(reward))), 6),
        "nmse": None,
        "max_abs_err": None,
        "sram_bytes": None,
        "sram_limit_bytes": prof["sram_limit_bytes"] if prof is not None else None,
        "est_hw_us": None,
        "bytes_moved": None,
        "flops": None,
        "sol_floor_us": None,
        "twin_pred_us": None,
        "measured_hw_us": None,
        "pct_sol": None,
        "twin_error_pct": None,
        "eval_ms": eval_ms,
        "fault_reason": message,
        "diagnostics": [
            {
                "code": code,
                "severity": "error",
                "offset": None,
                "field": field,
                "message": message,
            }
        ],
        "checks": checks if checks is not None else {"spec_valid": False},
        "reward_breakdown": {
            "gate_pass": 0.0,
            "accuracy_score": 0.0,
            "sram_efficiency": 0.0,
            "latency_score": 0.0,
        },
    }


_QCS9075_ENGINES = frozenset({"htp", "adreno_vk", "dmabuf_3way"})
_QCS9075_TRIGGER_KEYS = frozenset(
    {
        "htp_count",
        "dsp_threads",
        "use_vtcm",
        "clock_mode",
        "include_rpc",
        "batch_dispatches",
        "handoff_buffers",
        "handoff_stage",
        "require_storage_8bit",
    }
)
_QCS9075_TRIGGER_OPS = frozenset({"VLUT4_GEMV", "DMABUF_3WAY_HANDOFF"})
_DMABUF_STAGE_NAMES = (
    "dma_heap_alloc",
    "dma_buf_sync",
    "vk_dmabuf_import",
    "sync_fd_fence",
    "fastrpc_mem_map",
    "fastrpc_mem_unmap",
    "cpu_readback_sync",
)
_CLOCK_MODE_ALIASES = {
    "turbo_plus": "turbo_plus",
    "turbo": "turbo_plus",
    "default": "default",
    "default_clk": "default",
}


def _is_qcs9075_calibrated(item: Dict[str, Any], prof: Dict[str, Any], op_upper: str) -> bool:
    """Return True only for iq9075 specs that explicitly select a calibrated mode."""
    if prof.get("schema_target") != "iq9075":
        return False
    if item.get("engine") is not None:
        return True
    if op_upper in _QCS9075_TRIGGER_OPS:
        return True
    return any(key in item for key in _QCS9075_TRIGGER_KEYS)


def _finite_cap(value: float) -> float:
    return float(value) if math.isfinite(float(value)) else 1e12


def _float_or_inf(value: Any) -> float:
    try:
        return float(value)
    except (OverflowError, ValueError):
        return float("inf")


def _eval_qcs9075_item(
    item: Dict[str, Any],
    *,
    prof: Dict[str, Any],
    sdk_target: str,
    workload: str,
    op_upper: str,
    t0: float,
) -> Dict[str, Any]:
    """Physics-grounded calibrated QCS9075 model (HTP, Adreno Vulkan, DMA-BUF)."""

    def fail(code: str, message: str, field: Optional[str], reward: float = -1.0) -> Dict[str, Any]:
        return _fail_verdict(
            domain="freesched",
            target=sdk_target,
            workload=workload,
            code=code,
            message=message,
            field=field,
            reward=reward,
            t0=t0,
        )

    engine_raw = item.get("engine")
    if engine_raw is not None:
        if not isinstance(engine_raw, str) or engine_raw.strip().lower() not in _QCS9075_ENGINES:
            return fail("INVALID_SPEC", f"Unsupported QCS9075 engine {engine_raw!r}", "engine")
        engine = engine_raw.strip().lower()
    elif op_upper == "DMABUF_3WAY_HANDOFF" or "handoff_stage" in item or "handoff_buffers" in item:
        engine = "dmabuf_3way"
    elif "require_storage_8bit" in item:
        engine = "adreno_vk"
    else:
        engine = "htp"

    m_val, err = _parse_int_field(item, "m", 1, min_value=1)
    if err:
        return fail("INVALID_SPEC", err, "m")
    if "m" not in item and "m_decode" in item:
        m_val, err = _parse_int_field(item, "m_decode", 1, min_value=1)
        if err:
            return fail("INVALID_SPEC", err, "m_decode")
    k_dim, err = _parse_int_field(item, "k", 1024, min_value=1)
    if err:
        return fail("INVALID_SPEC", err, "k")
    n_dim, err = _parse_int_field(item, "n", 1024, min_value=1)
    if err:
        return fail("INVALID_SPEC", err, "n")

    htp_cal = prof.get("htp_calibration")
    vk_cal = prof.get("adreno_vulkan")
    dmabuf_cal = prof.get("dmabuf_handoff")
    if not isinstance(htp_cal, dict) or not isinstance(vk_cal, dict) or not isinstance(dmabuf_cal, dict):
        return fail(
            "UNSUPPORTED_FEATURE",
            "UNSUPPORTED_FEATURE: iq9075 profile lacks a QCS9075 calibration block",
            "engine",
            reward=-0.9,
        )

    n_htp, err = _parse_int_field(item, "htp_count", int(prof.get("htp_count", 2)), min_value=1)
    if err:
        return fail("INVALID_SPEC", err, "htp_count")
    assert n_htp is not None
    if n_htp > int(htp_cal["htp_count_max"]):
        return fail("INVALID_SPEC", f"INVALID_SPEC: htp_count must be in 1..{htp_cal['htp_count_max']}, got {n_htp}", "htp_count")
    dsp_threads, err = _parse_int_field(item, "dsp_threads", int(htp_cal["hvx_threads_per_htp_max"]), min_value=1)
    if err:
        return fail("INVALID_SPEC", err, "dsp_threads")
    assert dsp_threads is not None
    if dsp_threads > int(htp_cal["hvx_threads_per_htp_max"]):
        return fail(
            "INVALID_SPEC",
            f"INVALID_SPEC: dsp_threads must be in 1..{htp_cal['hvx_threads_per_htp_max']}, got {dsp_threads}",
            "dsp_threads",
        )
    use_vtcm, err = _parse_bool_field(item, "use_vtcm", True)
    if err:
        return fail("INVALID_SPEC", err, "use_vtcm")
    include_rpc, err = _parse_bool_field(item, "include_rpc", False)
    if err:
        return fail("INVALID_SPEC", err, "include_rpc")
    require_storage_8bit, err = _parse_bool_field(item, "require_storage_8bit", False)
    if err:
        return fail("INVALID_SPEC", err, "require_storage_8bit")
    batch_dispatches, err = _parse_int_field(item, "batch_dispatches", 1, min_value=1)
    if err:
        return fail("INVALID_SPEC", err, "batch_dispatches")
    handoff_buffers, err = _parse_int_field(item, "handoff_buffers", int(dmabuf_cal["reference_buffers"]), min_value=1)
    if err:
        return fail("INVALID_SPEC", err, "handoff_buffers")

    clock_raw = item.get("clock_mode", "turbo_plus")
    if not isinstance(clock_raw, str) or clock_raw.strip().lower() not in _CLOCK_MODE_ALIASES:
        return fail("INVALID_SPEC", f"Unsupported QCS9075 clock_mode {clock_raw!r}", "clock_mode")
    clock_mode = _CLOCK_MODE_ALIASES[clock_raw.strip().lower()]

    stage_raw = item.get("handoff_stage", "full")
    if not isinstance(stage_raw, str) or stage_raw.strip().lower() not in (*_DMABUF_STAGE_NAMES, "full"):
        return fail("INVALID_SPEC", f"Unsupported QCS9075 handoff_stage {stage_raw!r}", "handoff_stage")
    handoff_stage = stage_raw.strip().lower()

    fallback_copies, err = _parse_int_field(item, "fallback_copies", 0, min_value=0)
    if err:
        return fail("INVALID_SPEC", err, "fallback_copies")
    ownership_race, err = _parse_bool_field(item, "ownership_race", False)
    if err:
        return fail("INVALID_SPEC", err, "ownership_race")
    require_zero_copy, err = _parse_bool_field(item, "require_zero_copy", True)
    if err:
        return fail("INVALID_SPEC", err, "require_zero_copy")
    sram_override, err = _parse_int_field(item, "sram_bytes", 0, min_value=0)
    if err:
        return fail("INVALID_SPEC", err, "sram_bytes")
    nmse, err = _parse_float_field(item, "nmse", 0.0, allow_nan=True, min_inclusive=0.0)
    if err:
        return fail("INVALID_SPEC", err, "nmse")
    max_abs_err, err = _parse_float_field(item, "max_abs_err", 0.0, allow_nan=True, min_inclusive=0.0)
    if err:
        return fail("INVALID_SPEC", err, "max_abs_err")
    measured_hw_us, err = _parse_float_field(item, "measured_hw_us", None, allow_nan=False, min_exclusive=0.0)
    if err:
        return fail("INVALID_SPEC", err, "measured_hw_us")
    assert m_val is not None and k_dim is not None and n_dim is not None
    assert batch_dispatches is not None and handoff_buffers is not None
    assert fallback_copies is not None and sram_override is not None
    assert nmse is not None and max_abs_err is not None

    sram_limit = int(prof["sram_limit_bytes"])
    bw_bps = float(prof["mem_bw_gbps"]) * 1e9
    eff_bw_bps = bw_bps * float(prof["eff_bw_ratio"])
    flops_int = int(2 * m_val * k_dim * n_dim)
    checks_extra: Dict[str, Any] = {"engine": engine, "calibrated_qcs9075": True}

    if engine == "htp":
        assigned = "HTP"
        weight_bytes = _float_or_inf(k_dim) * _float_or_inf(n_dim) * float(htp_cal["lut4_weight_bytes_per_elem"])
        act_bytes = _float_or_inf(m_val) * _float_or_inf(k_dim + n_dim) * float(htp_cal["rpc_marshal_bytes_per_elem"])
        try:
            working_set = int(round(weight_bytes + act_bytes))
        except (OverflowError, ValueError):
            working_set = sram_limit + 1
        if sram_override > working_set:
            working_set = int(sram_override)
        vtcm_limit = int(htp_cal["vtcm_bytes_per_htp"]) * n_htp
        vtcm_resident = bool(use_vtcm) and working_set <= vtcm_limit
        peak_gops = float(htp_cal["lut4_gops_per_thread_vtcm" if vtcm_resident else "lut4_gops_per_thread_ddr"])
        prologue_ops = float(
            htp_cal["lut_prologue_ops_per_weight_byte_vtcm" if vtcm_resident else "lut_prologue_ops_per_weight_byte_ddr"]
        )
        alpha = float(htp_cal["thread_contention_alpha"])
        thread_speedup = float(dsp_threads) / (1.0 + alpha * float(dsp_threads - 1))
        turbo_mhz = float(htp_cal["clock_turbo_plus_mhz"])
        clock_mhz = turbo_mhz if clock_mode == "turbo_plus" else float(htp_cal["clock_default_mhz"])
        clock_factor = clock_mhz / turbo_mhz
        work_ops = _float_or_inf(flops_int) + prologue_ops * weight_bytes
        compute_us = _finite_cap(work_ops / (peak_gops * 1000.0 * thread_speedup * float(n_htp) * clock_factor))
        bytes_moved_int = int(round(weight_bytes + act_bytes)) if math.isfinite(weight_bytes + act_bytes) else working_set
        mem_us = _finite_cap((float(bytes_moved_int) / eff_bw_bps) * 1e6)
        dsp_us = max(compute_us, mem_us)
        rpc_us = 0.0
        if include_rpc:
            marshal_us = act_bytes / (float(htp_cal["rpc_marshal_gbps"]) * 1000.0) / float(n_htp)
            fixed_us = float(n_htp) * float(htp_cal["rpc_roundtrip_us_per_htp"]) + float(n_htp - 1) * float(
                dmabuf_cal["sync_fd_fence_us"]
            )
            rpc_us = _finite_cap(fixed_us / float(batch_dispatches) + marshal_us)
        twin_pred_us = _finite_cap(dsp_us + rpc_us)
        sol_compute = _finite_cap(_float_or_inf(flops_int) / (peak_gops * 1000.0 * float(dsp_threads) * float(n_htp)))
        sol_floor_us = max(sol_compute, _finite_cap((float(bytes_moved_int) / bw_bps) * 1e6))
        sram_bytes = working_set
        checks_extra.update(
            {
                "htp_count": n_htp,
                "dsp_threads": dsp_threads,
                "thread_speedup": round(thread_speedup, 6),
                "use_vtcm": bool(use_vtcm),
                "vtcm_resident": vtcm_resident,
                "vtcm_limit_bytes": vtcm_limit,
                "working_set_bytes": working_set,
                "memory_path": "VTCM" if vtcm_resident else "DDR",
                "clock_mode": clock_mode,
                "clock_mhz": clock_mhz,
                "include_rpc": bool(include_rpc),
                "batch_dispatches": batch_dispatches,
                "rpc_us": round(rpc_us, 3),
            }
        )
    elif engine == "adreno_vk":
        assigned = "GPU_VK"
        if require_storage_8bit and not bool(vk_cal["has_storage_8bit"]):
            return fail(
                "UNSUPPORTED_FEATURE",
                "UNSUPPORTED_FEATURE: Adreno 663 Vulkan profile has_storage_8bit=false; "
                "use packed 32-bit int8 DP4A or 16-bit FP16 storage",
                "require_storage_8bit",
                reward=-0.9,
            )
        dtype_str = str(item.get("dtype", "INT8")).strip().upper()
        if dtype_str in ("INT8", "I8", "Q8_0", "INT8_EXT2_Q8_0"):
            dtype_mode = "dp4a"
            peak_ops = float(vk_cal["dp4a_sustained_gops"])
            elem_bytes = float(vk_cal["dp4a_weight_bytes_per_elem"])
            out_bytes = float(vk_cal["dp4a_output_bytes_per_elem"])
        elif dtype_str in ("FP16", "F16"):
            dtype_mode = "fp16"
            peak_ops = float(vk_cal["fp16_sustained_gflops"])
            elem_bytes = float(vk_cal["fp16_weight_bytes_per_elem"])
            out_bytes = float(vk_cal["fp16_output_bytes_per_elem"])
        else:
            return fail("INVALID_SPEC", f"Unsupported Adreno Vulkan dtype {item.get('dtype')!r}", "dtype")
        weight_bytes_f = _float_or_inf(k_dim) * _float_or_inf(n_dim) * elem_bytes
        act_bytes_f = _float_or_inf(m_val) * _float_or_inf(k_dim) * elem_bytes + _float_or_inf(m_val) * _float_or_inf(n_dim) * out_bytes
        bytes_total = weight_bytes_f + act_bytes_f
        bytes_moved_int = int(round(bytes_total)) if math.isfinite(bytes_total) else sram_limit + 1
        compute_us = _finite_cap(_float_or_inf(flops_int) / (peak_ops * 1000.0))
        mem_us = _finite_cap(bytes_total / (float(vk_cal["coalesced_bw_gbps"]) * 1000.0))
        twin_pred_us = max(compute_us, mem_us)
        sol_floor_us = max(compute_us, _finite_cap((float(bytes_moved_int) / bw_bps) * 1e6))
        sram_bytes = int(round(act_bytes_f)) if math.isfinite(act_bytes_f) else sram_limit + 1
        if sram_override > sram_bytes:
            sram_bytes = int(sram_override)
        checks_extra.update(
            {
                "dtype_mode": dtype_mode,
                "subgroup_size": int(vk_cal["subgroup_size"]),
                "has_storage_8bit": bool(vk_cal["has_storage_8bit"]),
                "has_storage_16bit": bool(vk_cal["has_storage_16bit"]),
                "has_int8_dot_product": bool(vk_cal["has_int8_dot_product"]),
                "require_storage_8bit": bool(require_storage_8bit),
                "compute_us": round(compute_us, 3),
                "memory_us": round(mem_us, 3),
                "bottleneck": "compute" if compute_us >= mem_us else "memory",
            }
        )
    else:
        assigned = "DMA_BUF"
        flops_int = 0
        bytes_moved_int = 0
        sram_bytes = 0
        per_buffer = set(dmabuf_cal.get("per_buffer_stages") or [])
        ref = float(dmabuf_cal["reference_buffers"])

        def stage_us(stage: str) -> float:
            base = float(dmabuf_cal[f"{stage}_us"])
            return base * (float(handoff_buffers) / ref) if stage in per_buffer else base

        stage_breakdown = {stage: round(stage_us(stage), 3) for stage in _DMABUF_STAGE_NAMES}
        if handoff_stage == "full":
            twin_pred_us = _finite_cap(sum(stage_us(s) for s in _DMABUF_STAGE_NAMES))
            sol_floor_us = _finite_cap(stage_us("dma_buf_sync") + stage_us("sync_fd_fence") + stage_us("cpu_readback_sync"))
        else:
            twin_pred_us = _finite_cap(stage_us(handoff_stage))
            sol_floor_us = twin_pred_us
        checks_extra.update(
            {
                "handoff_buffers": handoff_buffers,
                "handoff_stage": handoff_stage,
                "stage_us": stage_breakdown,
                "host_copies": 0,
            }
        )

    est_hw_us = twin_pred_us
    effective_us = measured_hw_us if (measured_hw_us is not None and measured_hw_us > 0.0) else twin_pred_us
    pct_sol = min(1.0, max(0.0, sol_floor_us / effective_us)) if effective_us > 0.0 else 0.0
    twin_error_pct: Optional[float] = None
    if measured_hw_us is not None and measured_hw_us > 0.0:
        twin_error_pct = abs(twin_pred_us - measured_hw_us) / measured_hw_us

    numerical_ok = (
        (not math.isnan(nmse))
        and (not math.isinf(nmse))
        and (not math.isnan(max_abs_err))
        and (not math.isinf(max_abs_err))
        and nmse <= 1e-4
    )
    checks: Dict[str, Any] = {
        "zero_copy_dmabuf": fallback_copies == 0,
        "ownership_invariant": not ownership_race,
        "sram_fit": sram_bytes <= sram_limit,
        "numerical_parity": numerical_ok,
        "prefill_dev": assigned,
        "attn_dev": assigned,
        "decode_dev": assigned,
        "zero_copy_handoffs": 1 if (engine == "dmabuf_3way" and fallback_copies == 0) else 0,
        "fallback_copies": fallback_copies,
        "degraded": False,
    }
    checks.update(checks_extra)

    diagnostics: List[Dict[str, Any]] = []
    fault_reason: Optional[str] = None
    reward = 0.0
    if ownership_race:
        fault_reason = "DMABUF_OWNERSHIP_RACE: double-owner or use-after-handoff detected"
        reward = -0.95
        diagnostics.append({"code": "DMABUF_OWNERSHIP_RACE", "severity": "error", "offset": None, "field": "owner_dev", "message": fault_reason})
    elif require_zero_copy and fallback_copies > 0:
        fault_reason = f"ZERO_COPY_VIOLATION: {fallback_copies} host fallback copies"
        reward = -0.80
        diagnostics.append({"code": "ZERO_COPY_VIOLATION", "severity": "error", "offset": None, "field": "fallback_copies", "message": fault_reason})
    elif not numerical_ok:
        fault_reason = f"PARITY_FAIL: nmse={nmse} max_abs_err={max_abs_err}"
        reward = -0.85
        diagnostics.append({"code": "PARITY_FAIL", "severity": "error", "offset": None, "field": "nmse", "message": fault_reason})

    passed = fault_reason is None
    if passed:
        accuracy_score = max(0.0, min(1.0, 1.0 - nmse * 1e4))
        sram_ratio = min(1.0, sram_bytes / float(sram_limit)) if sram_limit > 0 else 0.0
        sram_eff = max(0.0, min(1.0, 1.0 - sram_ratio * 0.5))
        latency_score = max(0.0, min(1.0, 1.0 / (1.0 + est_hw_us / 500.0)))
        reward = round(min(1.0, max(0.05, 0.50 + 0.25 * accuracy_score + 0.15 * sram_eff + 0.10 * latency_score)), 6)
        breakdown = {
            "gate_pass": 1.0,
            "accuracy_score": round(accuracy_score, 6),
            "sram_efficiency": round(sram_eff, 6),
            "latency_score": round(latency_score, 6),
        }
    else:
        breakdown = {"gate_pass": 0.0, "accuracy_score": 0.0, "sram_efficiency": 0.0, "latency_score": 0.0}

    eval_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {
        "schema_version": SCHEMA_VERSION,
        "domain": "freesched",
        "target": prof["schema_target"],
        "sdk_target": sdk_target,
        "workload": workload,
        "pass": passed,
        "reward": reward,
        "nmse": 0.0 if (math.isnan(nmse) or math.isinf(nmse)) else nmse,
        "max_abs_err": 0.0 if (math.isnan(max_abs_err) or math.isinf(max_abs_err)) else max_abs_err,
        "sram_bytes": int(sram_bytes),
        "sram_limit_bytes": sram_limit,
        "est_hw_us": round(est_hw_us, 3),
        "bytes_moved": int(bytes_moved_int),
        "flops": int(flops_int),
        "sol_floor_us": round(sol_floor_us, 3),
        "twin_pred_us": round(twin_pred_us, 3),
        "measured_hw_us": round(measured_hw_us, 3) if measured_hw_us is not None else None,
        "pct_sol": round(pct_sol, 6),
        "twin_error_pct": round(twin_error_pct, 6) if twin_error_pct is not None else None,
        "eval_ms": eval_ms,
        "fault_reason": fault_reason,
        "diagnostics": diagnostics,
        "checks": checks,
        "reward_breakdown": breakdown,
    }


def eval_freesched_item(
    item: Dict[str, Any],
    *,
    default_target: str = "tensor_g5",
    profile_overlay: Any = None,
    opp_policy: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a Layer 2 freesched kernel or schedule candidate deterministically."""
    t0 = time.perf_counter()

    raw_target = item.get("target", default_target)
    if not isinstance(raw_target, str) or not raw_target.strip():
        return _fail_verdict(
            domain="freesched",
            target=default_target,
            workload=str(item.get("workload") or item.get("op") or "invalid-target"),
            code="INVALID_TARGET",
            message=f"Unsupported freesched target {raw_target!r}",
            field="target",
            reward=-1.0,
            t0=t0,
            checks={"target_valid": False},
        )

    effective_overlay = profile_overlay if profile_overlay is not None else item.get("profile_overlay")
    try:
        prof = resolve_profile_or_none(raw_target, profile_overlay=effective_overlay)
    except ValueError as exc:
        return _fail_verdict(
            domain="freesched",
            target=default_target,
            workload=str(item.get("workload") or item.get("op") or "invalid-overlay"),
            code="INVALID_PROFILE_OVERLAY",
            message=str(exc),
            field="profile_overlay",
            reward=-1.0,
            t0=t0,
            checks={"overlay_valid": False},
        )
    if prof is None:
        return _fail_verdict(
            domain="freesched",
            target=default_target,
            workload=str(item.get("workload") or item.get("op") or "invalid-target"),
            code="INVALID_TARGET",
            message=f"Unsupported freesched target {raw_target!r}",
            field="target",
            reward=-1.0,
            t0=t0,
            checks={"target_valid": False},
        )

    schema_target = prof["schema_target"]
    sdk_target = raw_target
    # Mirror the C router: IQ-9075 decodes on dual Hexagon HTP, not an EdgeTPU.
    decode_engine = "HTP" if prof.get("htp_count") else "TPU"

    raw_workload = item.get("workload") or item.get("name") or item.get("op") or "prefill-decode-attn"
    if not isinstance(raw_workload, str) or not raw_workload.strip():
        return _fail_verdict(
            domain="freesched",
            target=sdk_target,
            workload="invalid-workload",
            code="INVALID_SPEC",
            message="workload must be a non-empty string",
            field="workload",
            reward=-1.0,
            t0=t0,
        )
    workload = raw_workload.strip()

    op_raw = item.get("op", "")
    if not isinstance(op_raw, str):
        return _fail_verdict(
            domain="freesched",
            target=sdk_target,
            workload=workload,
            code="INVALID_SPEC",
            message=f"op must be a string, got {op_raw!r}",
            field="op",
            reward=-1.0,
            t0=t0,
        )
    op_upper = op_raw.strip().upper()

    policy = opp_policy if opp_policy is not None else item.get("opp_policy", prof.get("opp_policy", "peak"))
    if policy not in OPP_POLICIES:
        return _fail_verdict(
            domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC",
            message="opp_policy must be peak, efficiency, or balanced", field="opp_policy",
            reward=-1.0, t0=t0,
        )

    if _is_qcs9075_calibrated(item, prof, op_upper):
        return _eval_qcs9075_item(item, prof=prof, sdk_target=sdk_target, workload=workload, op_upper=op_upper, t0=t0)

    is_swiglu = (
        workload.lower().startswith("swiglu")
        or op_upper == "SWIGLU"
        or ("chained_in_sram" in item)
    )
    is_single_op = (not is_swiglu) and (op_upper in _SINGLE_KERNEL_OPS)

    # Validate dimensions & flags (fail closed on malformed/negative/bool inputs)
    m_generic, err = _parse_int_field(item, "m", 1, min_value=1)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="m", reward=-1.0, t0=t0)
    assert m_generic is not None

    default_m_prefill = m_generic if ("m" in item and not is_swiglu) else 512
    default_m_decode = m_generic if "m" in item else 1

    m_prefill, err = _parse_int_field(item, "m_prefill", default_m_prefill, min_value=1)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="m_prefill", reward=-1.0, t0=t0)
    m_decode, err = _parse_int_field(item, "m_decode", default_m_decode, min_value=1)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="m_decode", reward=-1.0, t0=t0)
    k_dim, err = _parse_int_field(item, "k", 64, min_value=1)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="k", reward=-1.0, t0=t0)
    n_dim, err = _parse_int_field(item, "n", 64, min_value=1)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="n", reward=-1.0, t0=t0)
    h_dim, err = _parse_int_field(item, "h", 128, min_value=1)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="h", reward=-1.0, t0=t0)
    threshold, err = _parse_int_field(item, "prefill_m_threshold", int(prof["prefill_m_threshold"]), min_value=1)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="prefill_m_threshold", reward=-1.0, t0=t0)
    num_chunks, err = _parse_int_field(item, "num_chunks", 1, min_value=1)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="num_chunks", reward=-1.0, t0=t0)
    fallback_copies, err = _parse_int_field(item, "fallback_copies", 0, min_value=0)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="fallback_copies", reward=-1.0, t0=t0)

    gpu_online, err = _parse_bool_field(item, "gpu_online", True)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="gpu_online", reward=-1.0, t0=t0)
    default_tpu_online = bool(prof.get("tpu_online_default", True))
    tpu_online, err = _parse_bool_field(item, "tpu_online", default_tpu_online)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="tpu_online", reward=-1.0, t0=t0)
    ownership_race, err = _parse_bool_field(item, "ownership_race", False)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="ownership_race", reward=-1.0, t0=t0)
    require_zero_copy, err = _parse_bool_field(item, "require_zero_copy", True)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="require_zero_copy", reward=-1.0, t0=t0)
    chained_in_sram, err = _parse_bool_field(item, "chained_in_sram", True)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="chained_in_sram", reward=-1.0, t0=t0)

    nmse, err = _parse_float_field(item, "nmse", 0.0, allow_nan=True, min_inclusive=0.0)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="nmse", reward=-1.0, t0=t0)
    max_abs_err, err = _parse_float_field(item, "max_abs_err", 0.0, allow_nan=True, min_inclusive=0.0)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="max_abs_err", reward=-1.0, t0=t0)
    measured_hw_us, err = _parse_float_field(item, "measured_hw_us", None, allow_nan=False, min_exclusive=0.0)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="measured_hw_us", reward=-1.0, t0=t0)
    temp_c, err = _parse_float_field(item, "temp_c", None, allow_nan=False)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="temp_c", reward=-1.0, t0=t0)
    junction_temps_c, err = _parse_junction_temps_field(item, "junction_temps_c")
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="junction_temps_c", reward=-1.0, t0=t0)
    iif_quirk_override: Optional[bool] = None
    if "iif_kthread_quirk" in item and item["iif_kthread_quirk"] is not None:
        iif_quirk_override, err = _parse_bool_field(item, "iif_kthread_quirk", False)
        if err:
            return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="iif_kthread_quirk", reward=-1.0, t0=t0)
    iif_penalty_override, err = _parse_float_field(item, "iif_kthread_penalty_us", None, allow_nan=False, min_inclusive=0.0)
    if err:
        return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="iif_kthread_penalty_us", reward=-1.0, t0=t0)

    assert (
        m_prefill is not None
        and m_decode is not None
        and k_dim is not None
        and n_dim is not None
        and h_dim is not None
        and threshold is not None
        and num_chunks is not None
        and fallback_copies is not None
        and gpu_online is not None
        and tpu_online is not None
        and ownership_race is not None
        and require_zero_copy is not None
        and chained_in_sram is not None
        and nmse is not None
        and max_abs_err is not None
    )

    dtype_str = str(item.get("dtype", "INT8_EXT2_Q8_0")).upper()
    if "dtype" in item and dtype_str not in _DTYPE_BYTES:
        return _fail_verdict(
            domain="freesched",
            target=sdk_target,
            workload=workload,
            code="INVALID_SPEC",
            message=f"Unsupported dtype {item['dtype']!r}",
            field="dtype",
            reward=-1.0,
            t0=t0,
        )
    weight_elem_bytes = _DTYPE_BYTES.get(dtype_str, 1.0)
    quantized = dtype_str in _QUANTIZED_DTYPES

    try:
        thermal_eval = eval_profile_thermal_watts(prof, temp_c=temp_c, junction_temps_c=junction_temps_c)
    except ValueError as exc:
        return _fail_verdict(
            domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC",
            message=str(exc), field="temp_c", reward=-1.0, t0=t0,
        )
    thermal_watts: Dict[str, float] = {}
    if thermal_eval is not None:
        for name, watts in thermal_eval["rail_watts"].items():
            for role in re.findall(r"[a-z0-9]+", name.lower()):
                if role in ("gpu", "tpu", "cpu"):
                    thermal_watts[role] = thermal_watts.get(role, 0.0) + watts

    sram_limit = int(prof["sram_limit_bytes"])
    stage_models: Dict[str, Dict[str, Any]] = {}
    active_us = 0.0
    energy_mj = 0.0

    def stage_roofline(
        stage: str, dev: str, flops: float, traffic: float, weights: float,
        launches: int = 1,
    ) -> Tuple[float, float]:
        nonlocal active_us, energy_mj
        floor, active, watts, details = _device_roofline(
            prof, dev, policy, flops, traffic, weights, quantized and weights > 0, thermal_watts,
        )
        role = _canonical_dev_role(dev)
        launch_key = f"{role}_launch_us" if role in ("gpu", "tpu") else "cpu_launch_us"
        elapsed = active + launches * float(prof[launch_key])
        active_us += elapsed
        energy_mj += elapsed * watts / 1000.0
        if details:
            stage_models[stage] = details
        return floor, elapsed

    if is_swiglu:
        m_val = max(1, m_decode)
        flops_int = int(2 * m_val * (2 * k_dim * h_dim + h_dim * n_dim) + 4 * m_val * h_dim)
        weight_bytes = int(round(((2 * h_dim * k_dim) + (n_dim * h_dim)) * weight_elem_bytes))
        bias_bytes = (2 * h_dim + n_dim) * 4
        io_bytes = m_val * (k_dim + n_dim)
        inter_dram_bytes = 0 if chained_in_sram else (6 * m_val * h_dim)
        bytes_moved_int = int(weight_bytes + bias_bytes + io_bytes + inter_dram_bytes)
        default_sram = (m_val * (k_dim + h_dim + n_dim) * 4) + ((h_dim // num_chunks) * k_dim // 4)
        sram_bytes, err = _parse_int_field(item, "sram_bytes", default_sram, min_value=0)
        if err:
            return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="sram_bytes", reward=-1.0, t0=t0)
        assert sram_bytes is not None

        prefill_dev = decode_engine if tpu_online else ("CPU_SME2" if prof["sme2"] else "CPU_NEON")
        attn_dev = prefill_dev
        decode_dev = prefill_dev
        handoffs = 0

        num_launches = num_chunks if chained_in_sram else (3 * num_chunks)
        sync_gap_us = 0.0 if chained_in_sram else (2.0 * num_chunks * 11.0)
        model_dev = prefill_dev if tpu_online and prof["tpu_tops"] > 0 else "CPU_NEON"
        sol_floor_us, elapsed = stage_roofline(
            "kernel", model_dev, flops_int, bytes_moved_int, weight_bytes, num_launches,
        )
        twin_pred_us = elapsed + sync_gap_us
        est_hw_us = twin_pred_us
    elif is_single_op:
        m_val = max(1, m_generic)
        if op_upper in ("ATTN_SOFTMAX", "ROPE", "RMS_NORM"):
            weight_bytes = 0
            weight_sram_bytes = 0
            flops_int = int(6 * m_val * n_dim)
            bytes_moved_int = int(2 * m_val * n_dim * 4)
            default_sram = m_val * n_dim * 4
            assigned = "CPU_SME2" if prof["sme2"] else "CPU_NEON"
        else:
            flops_int = int(2 * m_val * k_dim * n_dim)
            weight_bytes = n_dim * k_dim * weight_elem_bytes
            bytes_moved_int = int(round((m_val * (k_dim + n_dim)) * 2.0 + weight_bytes))
            weight_sram_bytes = k_dim * n_dim // 4
            default_sram = (m_val * (k_dim + n_dim) * 2) + weight_sram_bytes
            if op_upper == "VISION_CONV" or (op_upper in ("GEMM", "PREFILL_GEMM") and m_val >= threshold):
                if gpu_online:
                    assigned = "GPU_VK"
                elif tpu_online and prof["tpu_tops"] > 0:
                    assigned = decode_engine
                else:
                    assigned = "CPU_SME2" if prof["sme2"] else "CPU_NEON"
            else:
                if tpu_online and prof["tpu_tops"] > 0:
                    assigned = decode_engine
                elif gpu_online and m_val >= threshold:
                    assigned = "GPU_VK"
                else:
                    assigned = "CPU_SME2" if prof["sme2"] else "CPU_NEON"

        sram_bytes, err = _parse_int_field(item, "sram_bytes", default_sram, min_value=0)
        if err:
            return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="sram_bytes", reward=-1.0, t0=t0)
        assert sram_bytes is not None

        prefill_dev = assigned
        attn_dev = assigned
        decode_dev = assigned
        handoffs = 0

        sol_floor_us, twin_pred_us = stage_roofline(
            "kernel", assigned, flops_int, bytes_moved_int, weight_bytes,
        )
        if item.get("sram_bytes") is None and stage_models.get("kernel", {}).get("sram_cliff_hit"):
            sram_bytes -= weight_sram_bytes
        est_hw_us = twin_pred_us
    else:
        default_sram = (m_decode * (k_dim + h_dim + n_dim) * 4) + (h_dim * k_dim)
        sram_bytes, err = _parse_int_field(item, "sram_bytes", default_sram, min_value=0)
        if err:
            return _fail_verdict(domain="freesched", target=sdk_target, workload=workload, code="INVALID_SPEC", message=err, field="sram_bytes", reward=-1.0, t0=t0)
        assert sram_bytes is not None

        if m_prefill >= threshold and gpu_online:
            prefill_dev = "GPU_VK"
        elif tpu_online and prof["tpu_tops"] > 0:
            prefill_dev = decode_engine
        else:
            prefill_dev = "CPU_SME2" if prof["sme2"] else "CPU_NEON"

        attn_dev = "CPU_SME2" if prof["sme2"] else "CPU_NEON"

        if tpu_online and prof["tpu_tops"] > 0:
            decode_dev = decode_engine
        elif gpu_online and m_decode >= threshold:
            decode_dev = "GPU_VK"
        else:
            decode_dev = "CPU_SME2" if prof["sme2"] else "CPU_NEON"

        for stage_key, stage_default in (("prefill_dev", prefill_dev), ("attn_dev", attn_dev), ("decode_dev", decode_dev)):
            if stage_key in item and item[stage_key] is not None:
                if not isinstance(item[stage_key], str) or not item[stage_key].strip():
                    return _fail_verdict(
                        domain="freesched",
                        target=sdk_target,
                        workload=workload,
                        code="INVALID_SPEC",
                        message=f"INVALID_SPEC: field '{stage_key}' must be a non-empty string",
                        field=stage_key,
                        reward=-1.0,
                        t0=t0,
                    )
        if item.get("prefill_dev"):
            prefill_dev = str(item["prefill_dev"]).strip()
        if item.get("attn_dev"):
            attn_dev = str(item["attn_dev"]).strip()
        if item.get("decode_dev"):
            decode_dev = str(item["decode_dev"]).strip()

        prefill_flops = 2.0 * max(m_prefill, 1) * k_dim * n_dim
        attn_flops = 6.0 * max(m_prefill, 1) * n_dim
        decode_flops = 2.0 * max(m_decode, 1) * (k_dim * n_dim + 2.0 * k_dim * h_dim + h_dim * n_dim)
        flops_int = int(prefill_flops + attn_flops + decode_flops)

        prefill_bytes = (max(m_prefill, 1) * (k_dim + n_dim) + n_dim * k_dim) * 4
        attn_bytes = 2 * max(m_prefill, 1) * n_dim * 4
        decode_bytes = (max(m_decode, 1) * (k_dim + n_dim) * 4) + (n_dim * k_dim + 2 * h_dim * k_dim + n_dim * h_dim)
        bytes_moved_int = int(prefill_bytes + attn_bytes + decode_bytes)

        prefill_floor, prefill_active = stage_roofline(
            "prefill", prefill_dev, prefill_flops, prefill_bytes, k_dim * n_dim * weight_elem_bytes,
        )
        attn_floor, attn_active = stage_roofline("attn", attn_dev, attn_flops, attn_bytes, 0)
        decode_weights = (n_dim * k_dim + 2 * h_dim * k_dim + n_dim * h_dim) * weight_elem_bytes
        decode_floor, decode_active = stage_roofline(
            "decode", decode_dev, decode_flops, decode_bytes, decode_weights,
        )
        if item.get("sram_bytes") is None and stage_models.get("decode", {}).get("sram_cliff_hit"):
            sram_bytes -= h_dim * k_dim

        stage_pairs: List[Tuple[str, str]] = []
        if _canonical_dev_role(prefill_dev) != _canonical_dev_role(attn_dev):
            stage_pairs.append((prefill_dev, attn_dev))
        if _canonical_dev_role(attn_dev) != _canonical_dev_role(decode_dev):
            stage_pairs.append((attn_dev, decode_dev))
        handoffs = len(stage_pairs)

        dir_details: List[Dict[str, Any]] = []
        handoff_total_us = 0.0
        for s_dev, d_dev in stage_pairs:
            hd = eval_directional_handoff_us(
                prof,
                s_dev,
                d_dev,
                iif_kthread_quirk=iif_quirk_override,
                iif_kthread_penalty_us=iif_penalty_override,
            )
            dir_details.append(hd)
            handoff_total_us += hd["total_us"]

        sol_floor_us = prefill_floor + attn_floor + decode_floor
        twin_pred_us = prefill_active + attn_active + decode_active + handoff_total_us
        est_hw_us = twin_pred_us

    explicit_edges = item.get("handoff_edges")
    explicit_handoff_details: Optional[List[Dict[str, Any]]] = None
    explicit_handoff_total_us: Optional[float] = None
    if explicit_edges is not None:
        if not isinstance(explicit_edges, list):
            return _fail_verdict(
                domain="freesched",
                target=sdk_target,
                workload=workload,
                code="INVALID_SPEC",
                message="INVALID_SPEC: handoff_edges must be a list",
                field="handoff_edges",
                reward=-1.0,
                t0=t0,
            )
        explicit_handoff_details = []
        explicit_handoff_total_us = 0.0
        for edge in explicit_edges:
            if isinstance(edge, str):
                parsed_edge = _normalize_edge_key(edge)
                if parsed_edge is None:
                    return _fail_verdict(
                        domain="freesched",
                        target=sdk_target,
                        workload=workload,
                        code="INVALID_SPEC",
                        message=f"INVALID_SPEC: invalid handoff edge {edge!r}",
                        field="handoff_edges",
                        reward=-1.0,
                        t0=t0,
                    )
                s_d, d_d = parsed_edge
            elif isinstance(edge, (list, tuple)) and len(edge) == 2 and all(isinstance(x, str) and x.strip() for x in edge):
                s_d, d_d = edge[0], edge[1]
            else:
                return _fail_verdict(
                    domain="freesched",
                    target=sdk_target,
                    workload=workload,
                    code="INVALID_SPEC",
                    message=f"INVALID_SPEC: invalid handoff edge entry {edge!r}",
                    field="handoff_edges",
                    reward=-1.0,
                    t0=t0,
                )
            hd = eval_directional_handoff_us(
                prof,
                s_d,
                d_d,
                iif_kthread_quirk=iif_quirk_override,
                iif_kthread_penalty_us=iif_penalty_override,
            )
            explicit_handoff_details.append(hd)
            explicit_handoff_total_us += hd["total_us"]
        twin_pred_us += explicit_handoff_total_us
        est_hw_us = twin_pred_us
        handoffs += len(explicit_handoff_details)

    effective_us = measured_hw_us if (measured_hw_us is not None and measured_hw_us > 0.0) else twin_pred_us
    pct_sol = min(1.0, max(0.0, sol_floor_us / effective_us)) if effective_us > 0.0 else 0.0
    twin_error_pct: Optional[float] = None
    if measured_hw_us is not None and measured_hw_us > 0.0:
        twin_error_pct = abs(twin_pred_us - measured_hw_us) / measured_hw_us

    diagnostics: List[Dict[str, Any]] = []
    fault_reason: Optional[str] = None
    reward = 0.0

    numerical_ok = (
        (not math.isnan(nmse))
        and (not math.isinf(nmse))
        and (not math.isnan(max_abs_err))
        and (not math.isinf(max_abs_err))
        and nmse <= 1e-4
    )

    checks = {
        "zero_copy_dmabuf": fallback_copies == 0,
        "ownership_invariant": not ownership_race,
        "sram_fit": sram_bytes <= sram_limit,
        "numerical_parity": numerical_ok,
        "prefill_dev": prefill_dev,
        "attn_dev": attn_dev,
        "decode_dev": decode_dev,
        "zero_copy_handoffs": handoffs if fallback_copies == 0 else 0,
        "fallback_copies": fallback_copies,
        "degraded": (not gpu_online) or (not tpu_online),
    }

    if explicit_handoff_details is not None:
        checks["handoff_edges"] = explicit_handoff_details
        checks["handoff_total_us"] = round(explicit_handoff_total_us or 0.0, 6)
    elif not is_swiglu and not is_single_op and (
        isinstance(prof.get("directional_handoff_us"), dict)
        or iif_quirk_override is not None
        or prof.get("iif_kthread_quirk")
    ):
        checks["handoff_edges"] = dir_details
        checks["handoff_total_us"] = round(sum(d["total_us"] for d in dir_details), 6)

    if thermal_eval is not None:
        checks["est_watts"] = round(thermal_eval["est_watts"], 6)
        checks["rail_watts"] = {k: round(v, 6) for k, v in thermal_eval["rail_watts"].items()}
        if thermal_eval["temps_c_used"]:
            checks["temps_c_used"] = thermal_eval["temps_c_used"]
    elif temp_c is not None:
        checks["temp_c"] = temp_c
    if junction_temps_c is not None:
        checks["junction_temps_c"] = junction_temps_c

    if stage_models:
        if not is_swiglu and not is_single_op:
            checks["stage_models"] = stage_models
        for details in stage_models.values():
            for key, value in details.items():
                checks.setdefault(key, value)
        checks["est_watts"] = round(1000.0 * energy_mj / active_us, 6)
        checks["est_energy_mj"] = round(energy_mj, 6)

    if ownership_race:
        fault_reason = "DMABUF_OWNERSHIP_RACE: double-owner or use-after-handoff detected"
        reward = -0.95
        diagnostics.append(
            {
                "code": "DMABUF_OWNERSHIP_RACE",
                "severity": "error",
                "offset": None,
                "field": "owner_dev",
                "message": fault_reason,
            }
        )
    elif require_zero_copy and fallback_copies > 0:
        fault_reason = f"ZERO_COPY_VIOLATION: {fallback_copies} host fallback copies"
        reward = -0.80
        diagnostics.append(
            {
                "code": "ZERO_COPY_VIOLATION",
                "severity": "error",
                "offset": None,
                "field": "fallback_copies",
                "message": fault_reason,
            }
        )
    elif sram_bytes > sram_limit:
        fault_reason = f"SRAM_OVERFLOW: {sram_bytes} B > {sram_limit} B"
        reward = -0.75
        diagnostics.append(
            {
                "code": "SRAM_OVERFLOW",
                "severity": "error",
                "offset": None,
                "field": "sram_bytes",
                "message": fault_reason,
            }
        )
    elif not numerical_ok:
        fault_reason = f"PARITY_FAIL: nmse={nmse} max_abs_err={max_abs_err}"
        reward = -0.85
        diagnostics.append(
            {
                "code": "PARITY_FAIL",
                "severity": "error",
                "offset": None,
                "field": "nmse",
                "message": fault_reason,
            }
        )

    passed = fault_reason is None
    if passed:
        accuracy_score = max(0.0, min(1.0, 1.0 - nmse * 1e4))
        sram_eff = max(0.0, min(1.0, 1.0 - (sram_bytes / float(sram_limit)) * 0.5))
        latency_score = max(0.0, min(1.0, 1.0 / (1.0 + est_hw_us / 500.0)))
        reward = round(min(1.0, max(0.05, 0.50 + 0.25 * accuracy_score + 0.15 * sram_eff + 0.10 * latency_score)), 6)
        breakdown = {
            "gate_pass": 1.0,
            "accuracy_score": round(accuracy_score, 6),
            "sram_efficiency": round(sram_eff, 6),
            "latency_score": round(latency_score, 6),
        }
    else:
        breakdown = {
            "gate_pass": 0.0,
            "accuracy_score": 0.0,
            "sram_efficiency": 0.0,
            "latency_score": 0.0,
        }

    eval_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    verdict_out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "domain": "freesched",
        "target": schema_target,
        "sdk_target": sdk_target,
        "workload": workload,
        "pass": passed,
        "reward": reward,
        "nmse": 0.0 if (math.isnan(nmse) or math.isinf(nmse)) else nmse,
        "max_abs_err": 0.0 if (math.isnan(max_abs_err) or math.isinf(max_abs_err)) else max_abs_err,
        "sram_bytes": sram_bytes,
        "sram_limit_bytes": sram_limit,
        "est_hw_us": round(est_hw_us, 3),
        "bytes_moved": bytes_moved_int,
        "flops": flops_int,
        "sol_floor_us": round(sol_floor_us, 3),
        "twin_pred_us": round(twin_pred_us, 3),
        "measured_hw_us": round(measured_hw_us, 3) if measured_hw_us is not None else None,
        "pct_sol": round(pct_sol, 6),
        "twin_error_pct": round(twin_error_pct, 6) if twin_error_pct is not None else None,
        "eval_ms": eval_ms,
        "fault_reason": fault_reason,
        "diagnostics": diagnostics,
        "checks": checks,
        "reward_breakdown": breakdown,
    }
    if thermal_eval is not None:
        verdict_out["rail_watts"] = {k: round(v, 6) for k, v in thermal_eval["rail_watts"].items()}
    if "est_watts" in checks:
        verdict_out["est_watts"] = checks["est_watts"]
    if stage_models:
        verdict_out["est_energy_mj"] = checks["est_energy_mj"]
    return verdict_out


def _verdict_to_receipt(verdict: Dict[str, Any], requested_target: str) -> SolarReceipt:
    """Convert an internal freesilicon.twin.v1 verdict dict to a SolarReceipt."""
    raw_pct_sol = verdict.get("pct_sol")
    pct_sol = float(raw_pct_sol) if raw_pct_sol is not None else 0.0
    raw_lat = verdict.get("twin_pred_us")
    if raw_lat is None:
        raw_lat = verdict.get("est_hw_us")
    latency_us = float(raw_lat) if raw_lat is not None else 0.0
    raw_floor = verdict.get("sol_floor_us")
    sol_floor_us = float(raw_floor) if raw_floor is not None else 0.0

    return SolarReceipt(
        latency_us=latency_us,
        sol_pct=round(pct_sol * 100.0, 4),
        valid=bool(verdict["pass"]),
        reward=float(verdict["reward"]),
        diagnostics=list(verdict.get("diagnostics") or []),
        target=str(verdict.get("sdk_target", requested_target)),
        domain=str(verdict["domain"]),
        workload=str(verdict["workload"]),
        sol_floor_us=sol_floor_us,
        pct_sol=pct_sol,
        bytes_moved=verdict.get("bytes_moved"),
        flops=verdict.get("flops"),
        sram_bytes=verdict.get("sram_bytes"),
        sram_limit_bytes=verdict.get("sram_limit_bytes"),
        nmse=verdict.get("nmse"),
        max_abs_err=verdict.get("max_abs_err"),
        measured_hw_us=verdict.get("measured_hw_us"),
        twin_error_pct=verdict.get("twin_error_pct"),
        fault_reason=verdict.get("fault_reason"),
        checks=dict(verdict.get("checks") or {}),
        reward_breakdown=dict(verdict.get("reward_breakdown") or {}),
        eval_ms=float(verdict.get("eval_ms", 0.0)),
        schema_target=str(verdict["target"]),
    )


def score_kernel(
    spec: Any,
    target: str = "tensor_g5",
    *,
    profile_overlay: Any = None,
    opp_policy: Optional[str] = None,
) -> SolarReceipt:
    """Score a kernel or schedule specification against a calibrated SOLAR target profile.

    Never raises on malformed or invalid specs; fails closed with ``valid=False`` and a
    negative bounded reward in ``[-1.0, -0.1]``.
    """
    t0 = time.perf_counter()
    parsed, err = parse_spec(spec)
    if err is not None or parsed is None:
        verdict = _fail_verdict(
            domain="freesched",
            target=target if isinstance(target, str) else "tensor_g5",
            workload="malformed-spec",
            code="INVALID_SPEC",
            message=err or "INVALID_SPEC",
            field="spec",
            reward=-1.0,
            t0=t0,
        )
        return _verdict_to_receipt(verdict, target if isinstance(target, str) else "tensor_g5")

    domain = parsed.get("domain", "freesched")
    if not isinstance(domain, str) or domain not in VALID_DOMAINS:
        verdict = _fail_verdict(
            domain="freesched",
            target=target if isinstance(target, str) else "tensor_g5",
            workload=str(parsed.get("workload") or "invalid-domain"),
            code="INVALID_DOMAIN",
            message=f"Unsupported domain {domain!r}",
            field="domain",
            reward=-1.0,
            t0=t0,
            checks={"domain_valid": False},
        )
        return _verdict_to_receipt(verdict, target if isinstance(target, str) else "tensor_g5")

    effective_target = parsed.get("target", target)
    req_target_str = effective_target if isinstance(effective_target, str) else str(target)

    if domain == "freesched":
        verdict = eval_freesched_item(
            parsed, default_target=target, profile_overlay=profile_overlay, opp_policy=opp_policy,
        )
        return _verdict_to_receipt(verdict, req_target_str)

    if domain in ("freecs", "freeusc"):
        item = dict(parsed)
        item.setdefault("target", target)
        hook = get_registered_adapter(domain)
        if hook is not None:
            verdict = hook(item)
        else:
            freepvr_dir = find_freepvr_dir()
            if freepvr_dir is None:
                verdict = engine_missing_verdict(
                    domain,
                    str(item.get("target", "volcanic-dxt-48-1536")),
                    str(item.get("workload", "unknown")),
                    "FREEPVR_TWIN_UNAVAILABLE: set FREEPVR_TWIN_DIR or install freepvr-twin",
                )
            else:
                verdict = eval_freepvr_item(item, freepvr_dir=freepvr_dir)
        return _verdict_to_receipt(verdict, req_target_str)

    # domain in ("freetile", "dgc0")
    item = dict(parsed)
    item.setdefault("target", target)
    verdict = eval_freetile_item(item, freetile_bin=find_freetile_bin())
    return _verdict_to_receipt(verdict, req_target_str)


def score_completion(
    completions: Iterable[Any],
    target: str = "tensor_g5",
    **kwargs: Any,
) -> List[float]:
    """Drop-in GRPO / TRL / NeMo-RL reward function mapping completions -> list[float] in [-1.0, 1.0].

    Accepts raw JSON strings, markdown-fenced JSON, dict specs, or TRL conversational
    message lists. Extra keyword arguments (e.g., ``prompts``, ``completion_ids``) are
    accepted and ignored for seamless compatibility with ``trl.GRPOTrainer``.
    """
    _ = kwargs
    if isinstance(completions, (str, bytes, dict)):
        items: List[Any] = [completions]
    else:
        items = list(completions)
    return [score_kernel(item, target=target).reward for item in items]


def _verify_legacy_sol_receipt(doc: Dict[str, Any], resolved: Path) -> Dict[str, Any]:
    verdict_a = eval_freesched_item(doc["schedule_a_baseline"]["candidate"])
    verdict_b = eval_freesched_item(doc["schedule_b_chained"]["candidate"])
    errors: List[str] = []

    for label, v in (("schedule_a_baseline", verdict_a), ("schedule_b_chained", verdict_b)):
        errs = validate_verdict(v)
        if errs:
            errors.extend(f"{label}: {e}" for e in errs)
        if not v["pass"]:
            errors.append(f"{label}: expected pass=True")

    exp_a = doc["schedule_a_baseline"].get("expected", {})
    exp_b = doc["schedule_b_chained"].get("expected", {})
    if "max_twin_error_pct" in exp_a and verdict_a["twin_error_pct"] is not None:
        if verdict_a["twin_error_pct"] > exp_a["max_twin_error_pct"]:
            errors.append(f"schedule_a twin_error_pct {verdict_a['twin_error_pct']} > {exp_a['max_twin_error_pct']}")
    if "max_twin_error_pct" in exp_b and verdict_b["twin_error_pct"] is not None:
        if verdict_b["twin_error_pct"] > exp_b["max_twin_error_pct"]:
            errors.append(f"schedule_b twin_error_pct {verdict_b['twin_error_pct']} > {exp_b['max_twin_error_pct']}")
    if "min_pct_sol" in exp_b and verdict_b["pct_sol"] < exp_b["min_pct_sol"]:
        errors.append(f"schedule_b pct_sol {verdict_b['pct_sol']} < {exp_b['min_pct_sol']}")

    if not (verdict_b["twin_pred_us"] < verdict_a["twin_pred_us"] and verdict_b["pct_sol"] > verdict_a["pct_sol"]):
        errors.append("1-change A/B schedule_b did not improve latency and pct_sol over schedule_a")

    cross_results: List[Dict[str, Any]] = []
    for item in doc.get("cross_shape_validation", []):
        cv = eval_freesched_item(item["candidate"])
        cerrs = validate_verdict(cv)
        if cerrs:
            errors.extend(f"{item['name']}: {e}" for e in cerrs)
        cexp = item.get("expected", {})
        if "max_twin_error_pct" in cexp and cv["twin_error_pct"] is not None:
            if cv["twin_error_pct"] > cexp["max_twin_error_pct"]:
                errors.append(f"{item['name']} twin_error_pct {cv['twin_error_pct']} > {cexp['max_twin_error_pct']}")
        if "min_pct_sol" in cexp and cv["pct_sol"] < cexp["min_pct_sol"]:
            errors.append(f"{item['name']} pct_sol {cv['pct_sol']} < {cexp['min_pct_sol']}")
        cross_results.append(
            {
                "name": item["name"],
                "sol_floor_us": cv["sol_floor_us"],
                "twin_pred_us": cv["twin_pred_us"],
                "measured_hw_us": cv["measured_hw_us"],
                "pct_sol": cv["pct_sol"],
                "twin_error_pct": cv["twin_error_pct"],
            }
        )

    return {
        "receipt": resolved.name,
        "valid": len(errors) == 0,
        "errors": errors,
        "schedule_a": {
            "workload": verdict_a["workload"],
            "bytes_moved": verdict_a["bytes_moved"],
            "flops": verdict_a["flops"],
            "sol_floor_us": verdict_a["sol_floor_us"],
            "twin_pred_us": verdict_a["twin_pred_us"],
            "measured_hw_us": verdict_a["measured_hw_us"],
            "pct_sol": verdict_a["pct_sol"],
            "twin_error_pct": verdict_a["twin_error_pct"],
            "reward": verdict_a["reward"],
        },
        "schedule_b": {
            "workload": verdict_b["workload"],
            "bytes_moved": verdict_b["bytes_moved"],
            "flops": verdict_b["flops"],
            "sol_floor_us": verdict_b["sol_floor_us"],
            "twin_pred_us": verdict_b["twin_pred_us"],
            "measured_hw_us": verdict_b["measured_hw_us"],
            "pct_sol": verdict_b["pct_sol"],
            "twin_error_pct": verdict_b["twin_error_pct"],
            "reward": verdict_b["reward"],
        },
        "ab_delta": {
            "twin_speedup": round(verdict_a["twin_pred_us"] / verdict_b["twin_pred_us"], 3),
            "pct_sol_gain": round(verdict_b["pct_sol"] - verdict_a["pct_sol"], 4),
            "bytes_saved": verdict_a["bytes_moved"] - verdict_b["bytes_moved"],
        },
        "cross_shape_validation": cross_results,
    }


def _verify_calibrated_receipt(doc: Dict[str, Any], resolved: Path) -> Dict[str, Any]:
    errors: List[str] = []
    points_out: List[Dict[str, Any]] = []
    all_errors: List[float] = []
    per_domain: Dict[str, List[float]] = {}
    raw_max = doc.get("max_mape_pct", 0.10)
    if isinstance(raw_max, bool) or not isinstance(raw_max, (int, float)) or not math.isfinite(float(raw_max)):
        errors.append(f"invalid max_mape_pct {raw_max!r}")
        max_mape = 0.10
    else:
        max_mape = float(raw_max)
    points = doc.get("calibration_points")
    if not isinstance(points, list) or not points:
        errors.append("calibration_points must be a non-empty array")
        points = []
    for point in points:
        if not isinstance(point, dict):
            errors.append(f"calibration point must be an object: {point!r}")
            continue
        name = str(point.get("name", "unnamed"))
        group = str(point.get("group", "unknown"))
        candidate = point.get("candidate")
        measured = point.get("measured_hw_us")
        if not isinstance(candidate, dict):
            errors.append(f"{name}: candidate must be an object")
            continue
        if isinstance(measured, bool) or not isinstance(measured, (int, float)) or not math.isfinite(float(measured)) or float(measured) <= 0.0:
            errors.append(f"{name}: measured_hw_us must be a finite number > 0")
            continue
        verdict = eval_freesched_item(candidate)
        for schema_err in validate_verdict(verdict):
            errors.append(f"{name}: {schema_err}")
        if not verdict["pass"]:
            errors.append(f"{name}: expected pass=True, got {verdict.get('fault_reason')!r}")
        pred = verdict.get("twin_pred_us")
        if pred is None:
            errors.append(f"{name}: missing twin_pred_us")
            continue
        err_pct = abs(float(pred) - float(measured)) / float(measured)
        all_errors.append(err_pct)
        per_domain.setdefault(group, []).append(err_pct)
        expected = point.get("expected") or {}
        if isinstance(expected, dict) and "max_twin_error_pct" in expected:
            limit = expected["max_twin_error_pct"]
            if isinstance(limit, (int, float)) and not isinstance(limit, bool) and err_pct > float(limit):
                errors.append(f"{name} twin_error_pct {round(err_pct, 6)} > {limit}")
        points_out.append(
            {
                "name": name,
                "group": group,
                "measured_hw_us": float(measured),
                "twin_pred_us": verdict["twin_pred_us"],
                "twin_error_pct": round(err_pct, 6),
                "pct_sol": verdict["pct_sol"],
                "reward": verdict["reward"],
            }
        )
    mape = (sum(all_errors) / len(all_errors)) if all_errors else 1.0
    per_domain_mape = {g: round(sum(v) / len(v), 6) for g, v in sorted(per_domain.items()) if v}
    if mape > max_mape:
        errors.append(f"overall MAPE {round(mape, 6)} > max_mape_pct {max_mape}")
    for group, group_mape in per_domain_mape.items():
        if group_mape > max_mape:
            errors.append(f"{group} MAPE {group_mape} > max_mape_pct {max_mape}")
    return {
        "receipt": resolved.name,
        "valid": len(errors) == 0,
        "errors": errors,
        "target": str(doc.get("target", "iq9075")),
        "num_points": len(points_out),
        "mape_pct": round(mape, 6),
        "mape_percent": round(mape * 100.0, 4),
        "max_mape_pct": max_mape,
        "per_domain_mape_pct": per_domain_mape,
        "points": points_out,
    }


def verify_sol_receipt(
    receipt_path: Optional[Any] = None,
    target: Optional[str] = None,
) -> Dict[str, Any]:
    """Re-evaluate a SOL calibration receipt and verify SOL floor and silicon parity.

    With no arguments this verifies the bundled Tensor G5 receipt (unchanged).
    Pass ``target="iq9075"`` for the bundled QCS9075 calibrated receipt, or an
    explicit ``receipt_path`` for either receipt format.
    """
    if target is not None:
        if receipt_path is not None:
            raise ValueError("pass only one of receipt_path and target")
        if not isinstance(target, str) or target.strip().lower() not in _RECEIPT_TARGET_FILES:
            supported = ", ".join(("tensor_g5", "laguna", "iq9075", "qcs9075"))
            raise ValueError(f"Unsupported receipt target {target!r}; supported targets: {supported}")
        resolved = _RECEIPT_TARGET_FILES[target.strip().lower()]
    elif isinstance(receipt_path, str) and receipt_path.strip().lower() in _RECEIPT_TARGET_FILES and not Path(receipt_path).exists():
        resolved = _RECEIPT_TARGET_FILES[receipt_path.strip().lower()]
    else:
        resolved = Path(receipt_path) if receipt_path is not None else DEFAULT_TENSOR_G5_RECEIPT
    doc = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and "calibration_points" in doc:
        return _verify_calibrated_receipt(doc, resolved)
    return _verify_legacy_sol_receipt(doc, resolved)
