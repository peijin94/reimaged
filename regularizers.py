from __future__ import annotations

import torch


def soft_threshold(image_real: torch.Tensor, threshold: float) -> torch.Tensor:
    threshold_value = float(max(threshold, 0.0))
    return torch.sign(image_real) * torch.clamp(torch.abs(image_real) - threshold_value, min=0.0)


def positivity_soft_threshold(image_real: torch.Tensor, threshold: float) -> torch.Tensor:
    threshold_value = float(max(threshold, 0.0))
    return torch.clamp(image_real - threshold_value, min=0.0)


def l1_penalty(image_real: torch.Tensor) -> torch.Tensor:
    return torch.sum(torch.abs(image_real))
