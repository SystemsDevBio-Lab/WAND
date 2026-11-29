"""Observed-count adjustment rule: r = 1 - E⁻(1 - S)."""

from __future__ import annotations

import torch

from ..config import AdjustmentConfig


def combine_niche_support(
    c_exist: torch.Tensor,
    c_local: torch.Tensor,
    c_meso: torch.Tensor,
    *,
    config: AdjustmentConfig | None = None,
) -> torch.Tensor:
    """Combine existence and spatial support with configurable weights."""
    config = config or AdjustmentConfig()
    return (
        config.exist_weight * c_exist
        + config.local_weight * c_local
        + config.meso_weight * c_meso
    ).clamp(0.0, 1.0)


def adjust_counts(
    *,
    raw_counts: torch.Tensor,
    c_exist: torch.Tensor,
    c_local: torch.Tensor,
    c_meso: torch.Tensor,
    p_hard_negative: torch.Tensor,
    p_negative: torch.Tensor,
    config: AdjustmentConfig | None = None,
) -> torch.Tensor:
    """Adjust nonnegative observed counts using bounded negative evidence and niche support."""
    raw = raw_counts.clamp_min(0.0)
    support = combine_niche_support(c_exist, c_local, c_meso, config=config)
    neg = (
        p_hard_negative.clamp(0.0, 1.0) + p_negative.clamp(0.0, 1.0)
    ).clamp(0.0, 1.0)
    removal = raw * (neg * (1.0 - support))
    return (raw - removal).clamp_min(0.0)
