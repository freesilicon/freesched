# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Structured SOLAR evaluation receipt returned by score_kernel()."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .schema import SCHEMA_VERSION

_RECEIPTS_DIR = Path(__file__).resolve().parent / "data" / "receipts"
RECEIPT_VERSION = "freesilicon.sol-receipt.v1"


@dataclass(frozen=True)
class SolarReceipt:
    """Deterministic SOLAR roofline & DMA-BUF verification receipt.

    Attributes:
        latency_us: Twin-predicted hardware latency in microseconds.
        sol_pct: Speed-of-Light attainment percentage in [0.0, 100.0].
        valid: True when all hard correctness, SRAM, and zero-copy gates pass.
        reward: Deterministic bounded GRPO RL reward in [-1.0, 1.0].
        diagnostics: Machine-readable diagnostic dicts (code, severity, message, ...).
        target: Requested or resolved hardware target name.
        domain: Twin evaluator domain (freesched, freetile, dgc0, freecs, freeusc).
        workload: Workload or kernel identifier.
        sol_floor_us: Theoretical Speed-of-Light floor in microseconds.
        pct_sol: Speed-of-Light attainment ratio in [0.0, 1.0] (REWARD-SCHEMA.json).
        bytes_moved: Modeled DRAM/SRAM byte traffic.
        flops: Modeled arithmetic operations (FLOPs / INT8 OPs).
        sram_bytes: Estimated active SRAM footprint in bytes.
        sram_limit_bytes: Target SRAM capacity limit in bytes.
        measured_hw_us: Optional real-silicon latency measurement in microseconds.
        twin_error_pct: Relative twin error vs measured_hw_us when provided.
        fault_reason: Concise failure reason when valid is False, else None.
        checks: Gate check dictionary.
        reward_breakdown: Component scores contributing to reward.
        eval_ms: Host evaluation wall-clock time in milliseconds.
        schema_target: Canonical REWARD-SCHEMA.json target enum string.
    """

    latency_us: float
    sol_pct: float
    valid: bool
    reward: float
    diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    target: str = "tensor_g5"
    domain: str = "freesched"
    workload: str = "kernel"
    sol_floor_us: float = 0.0
    pct_sol: float = 0.0
    bytes_moved: Optional[int] = None
    flops: Optional[int] = None
    sram_bytes: Optional[int] = None
    sram_limit_bytes: Optional[int] = None
    nmse: Optional[float] = None
    max_abs_err: Optional[float] = None
    measured_hw_us: Optional[float] = None
    twin_error_pct: Optional[float] = None
    fault_reason: Optional[str] = None
    checks: Dict[str, Any] = field(default_factory=dict)
    reward_breakdown: Dict[str, float] = field(default_factory=dict)
    eval_ms: float = 0.0
    schema_target: str = "laguna"

    def to_verdict(self) -> Dict[str, Any]:
        """Convert to a REWARD-SCHEMA.json (freesilicon.twin.v1) compliant verdict dict."""
        verdict: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "domain": self.domain,
            "target": self.schema_target,
            "workload": self.workload,
            "pass": self.valid,
            "reward": self.reward,
            "nmse": self.nmse,
            "max_abs_err": self.max_abs_err,
            "sram_bytes": self.sram_bytes,
            "sram_limit_bytes": self.sram_limit_bytes,
            "est_hw_us": self.latency_us,
            "bytes_moved": self.bytes_moved,
            "flops": self.flops,
            "sol_floor_us": self.sol_floor_us,
            "twin_pred_us": self.latency_us,
            "measured_hw_us": self.measured_hw_us,
            "pct_sol": self.pct_sol,
            "twin_error_pct": self.twin_error_pct,
            "eval_ms": self.eval_ms,
            "fault_reason": self.fault_reason,
            "diagnostics": list(self.diagnostics),
            "checks": dict(self.checks),
        }
        if self.reward_breakdown:
            verdict["reward_breakdown"] = dict(self.reward_breakdown)
        return verdict

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary dict including SDK and schema fields."""
        data = self.to_verdict()
        data["sdk_target"] = self.target
        data["latency_us"] = self.latency_us
        data["sol_pct"] = self.sol_pct
        data["valid"] = self.valid
        return data


def list_bundled_receipts() -> List[str]:
    """Return sorted filenames of all bundled calibration receipts."""
    if not _RECEIPTS_DIR.is_dir():
        return []
    return sorted(p.name for p in _RECEIPTS_DIR.glob("*.json"))


def load_bundled_receipt(name: str) -> Dict[str, Any]:
    """Load a bundled calibration receipt JSON by filename or stem."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("receipt name must be a non-empty string")
    clean = name.strip()
    if "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"invalid receipt name {name!r}")
    fname = clean if clean.endswith(".json") else f"{clean}.json"
    path = _RECEIPTS_DIR / fname
    if not path.is_file():
        avail = ", ".join(list_bundled_receipts())
        raise FileNotFoundError(f"unknown bundled receipt {name!r}; available: {avail}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_calibration_receipt(doc: Union[Dict[str, Any], Path, str]) -> List[str]:
    """Validate a clean-room multi-SoC calibration receipt document.

    Returns a list of error strings (empty list means valid).
    """
    if isinstance(doc, (str, Path)):
        try:
            doc = json.loads(Path(doc).read_text(encoding="utf-8"))
        except Exception as exc:
            return [f"failed to load receipt JSON: {exc}"]
    if not isinstance(doc, dict):
        return ["receipt root must be a JSON object"]
    errors: List[str] = []
    if doc.get("receipt_version") != RECEIPT_VERSION:
        errors.append(f"receipt_version must be {RECEIPT_VERSION!r}, got {doc.get('receipt_version')!r}")
    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}, got {doc.get('schema_version')!r}")
    for field_name in ("title", "target", "accelerator"):
        val = doc.get(field_name)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{field_name} must be a non-empty string")
    max_mape = doc.get("max_mape_pct")
    if (
        isinstance(max_mape, bool)
        or not isinstance(max_mape, (int, float))
        or not math.isfinite(float(max_mape))
        or float(max_mape) <= 0.0
        or float(max_mape) > 1.0
    ):
        errors.append(f"max_mape_pct must be in (0, 1], got {max_mape!r}")
    env = doc.get("hardware_envelope")
    if not isinstance(env, dict) or not env:
        errors.append("hardware_envelope must be a non-empty object")
    points = doc.get("calibration_points")
    if not isinstance(points, list) or not points:
        errors.append("calibration_points must be a non-empty list")
        return errors
    seen_names = set()
    for idx, pt in enumerate(points):
        if not isinstance(pt, dict):
            errors.append(f"calibration_points[{idx}] must be an object")
            continue
        name = pt.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"calibration_points[{idx}].name must be a non-empty string")
        elif name in seen_names:
            errors.append(f"duplicate calibration point name {name!r}")
        else:
            seen_names.add(name)
        group = pt.get("group")
        if not isinstance(group, str) or not group.strip():
            errors.append(f"{name or idx}: group must be a non-empty string")
        meas = pt.get("measured_hw_us")
        if (
            isinstance(meas, bool)
            or not isinstance(meas, (int, float))
            or not math.isfinite(float(meas))
            or float(meas) <= 0.0
        ):
            errors.append(f"{name or idx}: measured_hw_us must be finite > 0, got {meas!r}")
        cand = pt.get("candidate")
        if not isinstance(cand, dict) or not cand.get("op") or not cand.get("target"):
            errors.append(f"{name or idx}: candidate must be an object with 'op' and 'target'")
        elif cand.get("domain") != "freesched":
            errors.append(f"{name or idx}: candidate.domain must be 'freesched'")
        exp = pt.get("expected")
        if not isinstance(exp, dict) or not isinstance(exp.get("pass"), bool):
            errors.append(f"{name or idx}: expected must be an object with boolean 'pass'")
    return errors
