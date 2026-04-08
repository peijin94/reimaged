from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def soft_threshold(image_real: torch.Tensor, threshold: float) -> torch.Tensor:
    threshold_value = float(max(threshold, 0.0))
    return torch.sign(image_real) * torch.clamp(torch.abs(image_real) - threshold_value, min=0.0)


def positivity_soft_threshold(image_real: torch.Tensor, threshold: float) -> torch.Tensor:
    threshold_value = float(max(threshold, 0.0))
    return torch.clamp(image_real - threshold_value, min=0.0)


def l1_penalty(image_real: torch.Tensor) -> torch.Tensor:
    return torch.sum(torch.abs(image_real))


@dataclass
class HaarLevel:
    detail_horizontal: torch.Tensor
    detail_vertical: torch.Tensor
    detail_diagonal: torch.Tensor
    original_shape: tuple[int, int]


def _pad_to_even(image_2d: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    ny, nx = image_2d.shape
    pad_bottom = ny % 2
    pad_right = nx % 2
    if pad_bottom == 0 and pad_right == 0:
        return image_2d, (ny, nx)
    padded = F.pad(
        image_2d[None, None, :, :],
        (0, pad_right, 0, pad_bottom),
        mode="replicate",
    )[0, 0]
    return padded, (ny, nx)


def haar_wavelet_decompose(image_2d: torch.Tensor, levels: int) -> tuple[torch.Tensor, list[HaarLevel]]:
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}.")

    approx = image_2d
    details: list[HaarLevel] = []

    for _ in range(levels):
        padded, original_shape = _pad_to_even(approx)
        x00 = padded[0::2, 0::2]
        x01 = padded[0::2, 1::2]
        x10 = padded[1::2, 0::2]
        x11 = padded[1::2, 1::2]

        approx = (x00 + x01 + x10 + x11) / 2.0
        detail_horizontal = (x00 - x01 + x10 - x11) / 2.0
        detail_vertical = (x00 + x01 - x10 - x11) / 2.0
        detail_diagonal = (x00 - x01 - x10 + x11) / 2.0
        details.append(
            HaarLevel(
                detail_horizontal=detail_horizontal,
                detail_vertical=detail_vertical,
                detail_diagonal=detail_diagonal,
                original_shape=original_shape,
            )
        )

    return approx, details


def haar_wavelet_reconstruct(approx: torch.Tensor, details: list[HaarLevel]) -> torch.Tensor:
    current = approx

    for level in reversed(details):
        dh = level.detail_horizontal
        dv = level.detail_vertical
        dd = level.detail_diagonal
        if current.shape != dh.shape or current.shape != dv.shape or current.shape != dd.shape:
            raise ValueError("Inconsistent Haar level shapes during reconstruction.")

        x00 = (current + dh + dv + dd) / 2.0
        x01 = (current - dh + dv - dd) / 2.0
        x10 = (current + dh - dv - dd) / 2.0
        x11 = (current - dh - dv + dd) / 2.0

        padded = torch.empty(
            (current.shape[0] * 2, current.shape[1] * 2),
            dtype=current.dtype,
            device=current.device,
        )
        padded[0::2, 0::2] = x00
        padded[0::2, 1::2] = x01
        padded[1::2, 0::2] = x10
        padded[1::2, 1::2] = x11

        ny, nx = level.original_shape
        current = padded[:ny, :nx]

    return current


def wavelet_detail_l1_penalty(image_real: torch.Tensor, wavelet: str = "haar", levels: int = 1) -> torch.Tensor:
    if wavelet != "haar":
        raise ValueError(f"Unsupported built-in wavelet: {wavelet}")
    approx, details = haar_wavelet_decompose(image_real[0, 0], levels=levels)
    del approx
    penalty = torch.zeros((), dtype=image_real.dtype, device=image_real.device)
    for level in details:
        penalty = penalty + torch.sum(torch.abs(level.detail_horizontal))
        penalty = penalty + torch.sum(torch.abs(level.detail_vertical))
        penalty = penalty + torch.sum(torch.abs(level.detail_diagonal))
    return penalty


def wavelet_soft_threshold(
    image_real: torch.Tensor,
    threshold: float,
    wavelet: str = "haar",
    levels: int = 1,
    positivity: bool = False,
) -> torch.Tensor:
    if wavelet != "haar":
        raise ValueError(f"Unsupported built-in wavelet: {wavelet}")

    approx, details = haar_wavelet_decompose(image_real[0, 0], levels=levels)
    threshold_value = float(max(threshold, 0.0))
    thresholded_details: list[HaarLevel] = []

    for level in details:
        thresholded_details.append(
            HaarLevel(
                detail_horizontal=soft_threshold(level.detail_horizontal, threshold_value),
                detail_vertical=soft_threshold(level.detail_vertical, threshold_value),
                detail_diagonal=soft_threshold(level.detail_diagonal, threshold_value),
                original_shape=level.original_shape,
            )
        )

    reconstructed = haar_wavelet_reconstruct(approx, thresholded_details)[None, None, :, :]
    if positivity:
        reconstructed = torch.clamp(reconstructed, min=0.0)
    return reconstructed
