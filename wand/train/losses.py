"""Multi-task weak-supervision loss for WAND."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import LossConfig
from ..constants import LABEL_TO_CLASS


_PROB_EPS = 1e-6


def _safe_prob(prob: torch.Tensor) -> torch.Tensor:
    return prob.float().clamp(_PROB_EPS, 1.0 - _PROB_EPS)


def compute_multitask_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    config: LossConfig | None = None,
    hard_supervision_all_labeled: bool | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the weighted class, binary, uncertainty, and support losses."""
    config = config or LossConfig()
    if hard_supervision_all_labeled is None:
        hard_supervision_all_labeled = config.hard_supervision_all_labeled
    label = batch["label_class"]
    weight = batch["sample_weight"].float()

    ce_weight = torch.as_tensor(
        config.class_weights,
        dtype=out["class_logits"].dtype,
        device=out["class_logits"].device,
    )
    ce = F.cross_entropy(out["class_logits"], label, weight=ce_weight, reduction="none")
    class_mask = batch.get("class_mask", torch.ones_like(weight)).float()
    ce = (ce * weight * class_mask).sum() / class_mask.sum().clamp_min(1.0)

    binary_mask = batch["binary_mask"].float()
    exist_mask = batch.get("exist_mask", binary_mask).float()
    exist = F.binary_cross_entropy(
        _safe_prob(out["C_exist"]), batch["exist_target"].float(), reduction="none"
    )
    exist_loss = (exist * exist_mask * weight).sum() / exist_mask.sum().clamp_min(1.0)

    if hard_supervision_all_labeled:
        hard_mask = (
            (label != LABEL_TO_CLASS["uncertain"]).float()
            * batch.get("hard_supervision_mask", torch.ones_like(weight)).float()
        )
    else:
        hard_mask = batch.get("hard_mask", binary_mask).float()
    hard_loss = _class_balanced_binary_loss(
        out["P_hard_negative"], batch["hard_target"], hard_mask, weight
    )

    uncertain_target = (label == LABEL_TO_CLASS["uncertain"]).float()
    uncertainty_mask = batch.get("uncertainty_mask", torch.ones_like(weight)).float()
    uncertainty_valid = uncertainty_mask > 0
    uncertain_count = (uncertain_target * uncertainty_valid).sum()
    certain_count = ((1.0 - uncertain_target) * uncertainty_valid).sum()
    if bool((uncertain_count > 0).item()) and bool((certain_count > 0).item()):
        unc_bce = F.binary_cross_entropy(
            _safe_prob(out["uncertainty"]), uncertain_target, reduction="none"
        )
        unc_loss = (unc_bce * uncertainty_mask).sum() / uncertainty_mask.sum().clamp_min(1.0)
    else:
        unc_loss = out["uncertainty"].sum() * 0.0

    support_mask = batch["support_mask"].float()
    support_denom = support_mask.sum().clamp_min(1.0)
    local_bce = F.binary_cross_entropy(
        _safe_prob(out["C_local"]), batch["local_support_target"].float(), reduction="none"
    )
    meso_bce = F.binary_cross_entropy(
        _safe_prob(out["C_meso"]), batch["meso_support_target"].float(), reduction="none"
    )
    local_loss = (local_bce * support_mask * weight).sum() / support_denom
    meso_loss = (meso_bce * support_mask * weight).sum() / support_denom
    if config.local_weight == config.meso_weight:
        local_meso_loss = config.local_weight * (local_loss + meso_loss)
    else:
        local_meso_loss = config.local_weight * local_loss + config.meso_weight * meso_loss

    total = (
        ce
        + config.exist_weight * exist_loss
        + config.hard_weight * hard_loss
        + config.uncertainty_weight * unc_loss
        + config.local_meso_weight * local_meso_loss
    )
    pred = out["class_logits"].argmax(dim=1)
    components = {
        "class_ce": ce,
        "exist_bce": exist_loss,
        "hard_bce": hard_loss,
        "uncertainty_bce": unc_loss,
        "local_bce": local_loss,
        "meso_bce": meso_loss,
        "local_meso_bce": local_meso_loss,
        "accuracy": ((pred == label).float() * class_mask).sum() / class_mask.sum().clamp_min(1.0),
    }
    return total, components


def _class_balanced_binary_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    target = target.float()
    mask = mask.float()
    weight = weight.float()
    bce = F.binary_cross_entropy(_safe_prob(pred), target, reduction="none")
    valid = mask > 0
    pos = ((target > 0.5) & valid).float().sum()
    neg = ((target <= 0.5) & valid).float().sum()
    if float(pos.detach().cpu()) > 0.0 and float(neg.detach().cpu()) > 0.0:
        total = pos + neg
        balance = torch.where(target > 0.5, total / (2.0 * pos), total / (2.0 * neg))
    else:
        balance = torch.ones_like(target)
    effective_weight = mask * weight * balance
    return (bce * effective_weight).sum() / effective_weight.sum().clamp_min(1.0)
