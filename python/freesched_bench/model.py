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

    @property
    def eff_bw_bps(self) -> float:
        return self.mem_bw_gbps * 1e9 * self.eff_bw_ratio

    @property
    def compute_ops(self) -> float:
        return self.compute_tops * 1e12


def get_profile(key: str) -> BenchProfile:
    """Return a supported profile by key."""
    k = (key or "").strip().lower()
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
