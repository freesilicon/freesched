# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreeSilicon Contributors
"""Geometry and hardware profiles for the SOLAR serving benchmark harness.

Clean-room, host-runnable constants for the PocketCoder-13B-A3B /
Inkling-2 looped serving topology (24 physical blocks, loop 6..18 x3,
48 logical visits: 40 sliding-window + 8 full-context) and the two
supported host profiles. No device or USB access is required.
"""

from __future__ import annotations

from dataclasses import dataclass


def _num(name: str, value: object) -> float:
    """Coerce ``value`` to a finite float or raise ``ValueError``."""
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number, got {value!r}") from None
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return f


def _require_pos(name: str, value: object) -> None:
    if _num(name, value) <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")


def _require_nonneg(name: str, value: object) -> None:
    if _num(name, value) < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


@dataclass(frozen=True)
class ModelGeometry:
    """Looped MoE serving geometry (PocketCoder-13B-A3B / Inkling-2)."""

    physical_blocks: int = 24
    logical_visits: int = 48
    sliding_window_visits: int = 40
    full_context_visits: int = 8
    swa_window: int = 1024
    hidden_dim: int = 2304
    expert_ffn_dim: int = 1152
    num_experts: int = 64
    top_k: int = 8
    kv_dim: int = 2048
    kv_bytes_per_elem: float = 2.0
    weight_bytes_per_elem: float = 18.0 / 32.0
    vocab_size: int = 128256
    pruned_vocab_size: int = 8192
    dspark_batch: int = 4
    launch_overhead_us: float = 18.0

    def __post_init__(self) -> None:
        # Fail closed on degenerate geometry: the roofline ceilings
        # divide by byte counts derived from these fields, so any
        # field feeding ``active_weight_bytes_per_token`` (must be
        # positive) or any other dimension (must be non-negative)
        # is validated at construction.
        for name in ("physical_blocks", "hidden_dim", "expert_ffn_dim", "num_experts", "top_k"):
            _require_pos(name, getattr(self, name))
        for name in (
            "logical_visits",
            "sliding_window_visits",
            "full_context_visits",
            "swa_window",
            "kv_dim",
            "vocab_size",
            "pruned_vocab_size",
            "dspark_batch",
        ):
            _require_nonneg(name, getattr(self, name))
        _require_pos("kv_bytes_per_elem", self.kv_bytes_per_elem)
        _require_pos("weight_bytes_per_elem", self.weight_bytes_per_elem)
        _require_nonneg("launch_overhead_us", self.launch_overhead_us)

    @property
    def per_visit_kv_bytes_per_token(self) -> float:
        """KV bytes retained per token per visit (K and V)."""
        return float(2 * self.kv_dim * self.kv_bytes_per_elem)

    @property
    def tokens_kept_swa(self) -> int:
        """Total token slots retained under the strict SWA ring."""
        return self.sliding_window_visits * self.swa_window

    def expert_weight_bytes(self) -> float:
        """Bytes for one full MoE expert (gate+up+down)."""
        return float(3 * self.hidden_dim * self.expert_ffn_dim) * self.weight_bytes_per_elem

    def active_weight_bytes_per_token(self) -> float:
        """Dense + active-expert bytes touched per decoded token.

        Looped visits share physical expert/attention weights, so the
        per-token weight traffic is counted per physical block.
        """
        attn_per_block = float(4 * self.hidden_dim * self.hidden_dim) * self.weight_bytes_per_elem
        experts_per_block = self.top_k * self.expert_weight_bytes()
        return float(self.physical_blocks) * (attn_per_block + experts_per_block)


@dataclass(frozen=True)
class BenchProfile:
    """Host-runnable bandwidth/compute profile."""

    key: str
    label: str
    mem_bw_gbps: float
    eff_bw_ratio: float
    ram_bytes: int
    compute_tops: float
    launch_us: float

    def __post_init__(self) -> None:
        _require_pos("mem_bw_gbps", self.mem_bw_gbps)
        _require_pos("eff_bw_ratio", self.eff_bw_ratio)
        _require_nonneg("launch_us", self.launch_us)
        _require_pos("compute_tops", self.compute_tops)
        if _num("ram_bytes", self.ram_bytes) < 1.0:
            raise ValueError(f"ram_bytes must be >= 1, got {self.ram_bytes!r}")

    @property
    def eff_bw_bps(self) -> float:
        return self.mem_bw_gbps * 1e9 * self.eff_bw_ratio

    @property
    def compute_ops(self) -> float:
        return self.compute_tops * 1e12


def get_profile(key: str) -> BenchProfile:
    """Return a supported profile by key.

    Raises:
        ValueError: If ``key`` is not a string or names no profile.
    """
    if not isinstance(key, str):
        raise ValueError(f"Unsupported profile {key!r}; expected apple-silicon or tensor-g5")
    k = key.strip().lower()
    if k in ("tensor-g5", "tensor_g5", "tensor", "pixel10", "laguna"):
        return BenchProfile(
            key="tensor-g5",
            label="Pixel 10 (Tensor G5, 16 GB LPDDR5X)",
            mem_bw_gbps=48.0,
            eff_bw_ratio=0.56,
            ram_bytes=16 * 1024 * 1024 * 1024,
            compute_tops=12.0,
            launch_us=18.0,
        )
    if k in ("apple-silicon", "apple_silicon", "apple", "host", "host-mock"):
        return BenchProfile(
            key="apple-silicon",
            label="Apple Silicon host (unified memory)",
            mem_bw_gbps=68.0,
            eff_bw_ratio=0.60,
            ram_bytes=32 * 1024 * 1024 * 1024,
            compute_tops=24.0,
            launch_us=14.0,
        )
    raise ValueError(f"Unsupported profile {key!r}; expected apple-silicon or tensor-g5")


def default_geometry() -> ModelGeometry:
    """Return the PocketCoder-13B-A3B / Inkling-2 geometry."""
    return ModelGeometry()
