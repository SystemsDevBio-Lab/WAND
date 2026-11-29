"""Model construction and checkpoint serialization."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ..config import ModelConfig
from .encoder import WANDModel


def resolve_device(device: str | torch.device) -> torch.device:
    """Resolve 'auto' to available CUDA or CPU, preserving explicit device choices."""
    if isinstance(device, str) and device.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_model(
    config: ModelConfig | Mapping[str, Any], device: str | torch.device = "cpu"
) -> WANDModel:
    """Build a WANDModel from model settings or checkpoint configuration fields."""
    settings = config if isinstance(config, ModelConfig) else ModelConfig.from_dict(config)
    model = WANDModel(**settings.to_dict())
    return model.to(resolve_device(device))


def save_model_checkpoint(
    path: str | Path,
    model: WANDModel,
    config: ModelConfig | Mapping[str, Any],
    *,
    completed_epoch: int | None = None,
) -> Path:
    """Save a portable checkpoint containing `config` and `model_state`."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "config": config.to_dict() if isinstance(config, ModelConfig) else dict(config),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if completed_epoch is not None:
        payload["completed_epoch"] = int(completed_epoch)
    torch.save(payload, output)
    return output


def load_model_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[WANDModel, dict[str, Any]]:
    """Load a checkpoint containing `config` and `model_state` with strict key matching."""
    target_device = resolve_device(device)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(payload["config"], device=target_device)
    model.load_state_dict(payload["model_state"], strict=True)
    return model, dict(payload)
