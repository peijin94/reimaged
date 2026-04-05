#!/usr/bin/env python
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchkbnufft as tkbn

from radio_utils import (
    hermitian_augment_uv_vis,
    load_fits_plane,
    load_visibility_npz,
    parse_index_list,
    resolve_torch_device,
    visibility_ktraj_from_uv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Optimize a free image parameter from visibility NPZ data by matching forward-NUFFT "
            "visibilities and penalizing multi-scale off-limb relative local RMS."
        )
    )
    parser.add_argument("vis_npz", help="NPZ file produced by image_to_visibility_tkb.py.")
    parser.add_argument(
        "template_image",
        help=(
            "FITS image used only for image-grid geometry and WCS/header information. "
            "Its pixel values are not used in the optimization."
        ),
    )
    parser.add_argument("--hdu", type=int, default=0, help="FITS HDU index to read.")
    parser.add_argument(
        "--indices",
        default=None,
        help="Comma-separated indices for leading FITS dimensions before the final 2 image axes.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=8,
        help="Number of optimizer steps. Default: 8",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
        help="Adam learning rate. Default: 0.05",
    )
    parser.add_argument(
        "--rms-weights",
        default="0.3,0.1,0.05",
        help="Comma-separated weights for multi-scale relative local-RMS regularizers. Default: 0.3,0.1,0.05",
    )
    parser.add_argument(
        "--local-rms-kernels",
        default="5,15,63",
        help="Comma-separated odd sliding-window sizes for local RMS. Default: 5,15,63",
    )
    parser.add_argument(
        "--rms-mask-ratio-radius",
        type=float,
        default=0.36,
        help="Center disk radius ratio for masking out RMS penalty. Default: 0.36",
    )
    parser.add_argument(
        "--no-hermitian",
        action="store_true",
        help="Do not augment the visibility set with mirrored conjugate UV samples.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device for NUFFT evaluation. Default: auto (cuda if available, else cpu)",
    )
    parser.add_argument(
        "--dtype",
        default="complex64",
        choices=["complex64", "complex128"],
        help="Torch complex dtype. Default: complex64",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Output prefix for plot and NPZ. Default: <vis_npz stem>_reimaged",
    )
    return parser


def parse_int_list(text: str, name: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be a comma-separated list of integers.") from exc
    if not values:
        raise ValueError(f"{name} must not be empty.")
    return values


def parse_float_list(text: str, name: str) -> list[float]:
    try:
        values = [float(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be a comma-separated list of floats.") from exc
    if not values:
        raise ValueError(f"{name} must not be empty.")
    return values


def local_rms_map(image_2d: torch.Tensor, kernel_size: int, eps: torch.Tensor | float) -> torch.Tensor:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"local RMS kernel must be a positive odd integer, got {kernel_size}.")

    image_4d = image_2d[None, None, :, :]
    local_mean = F.avg_pool2d(
        image_4d,
        kernel_size=kernel_size,
        stride=1,
        padding=kernel_size // 2,
        count_include_pad=False,
    )
    local_mean_sq = F.avg_pool2d(
        image_4d.square(),
        kernel_size=kernel_size,
        stride=1,
        padding=kernel_size // 2,
        count_include_pad=False,
    )
    local_var = torch.clamp(local_mean_sq - local_mean.square(), min=0.0)
    return torch.sqrt(local_var + eps)[0, 0]


def off_limb_rms_mask(
    image_shape: tuple[int, int],
    ratio_radius: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if ratio_radius < 0:
        raise ValueError(f"rms mask ratio radius must be nonnegative, got {ratio_radius}.")

    ny, nx = image_shape
    image_size = min(ny, nx)
    radius = ratio_radius * image_size
    cy = (ny - 1) / 2.0
    cx = (nx - 1) / 2.0

    y = torch.arange(ny, device=device, dtype=dtype)
    x = torch.arange(nx, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    rr = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    return (rr > radius).to(dtype)


def main() -> None:
    args = build_parser().parse_args()
    local_rms_kernels = parse_int_list(args.local_rms_kernels, "--local-rms-kernels")
    rms_weights = parse_float_list(args.rms_weights, "--rms-weights")
    if len(local_rms_kernels) != len(rms_weights):
        raise ValueError(
            "The number of --local-rms-kernels values must match the number of --rms-weights values."
        )

    # Only use the FITS file to define the padded image geometry and header.
    geometry_plane, header, _wcs, selection = load_fits_plane(
        args.template_image,
        hdu_index=args.hdu,
        leading_indices=parse_index_list(args.indices),
    )
    image_shape = tuple(int(v) for v in geometry_plane.shape)

    u_lambda, v_lambda, vis_input = load_visibility_npz(args.vis_npz)
    if not args.no_hermitian:
        u_lambda, v_lambda, vis_input = hermitian_augment_uv_vis(u_lambda, v_lambda, vis_input)

    ktraj = visibility_ktraj_from_uv(u_lambda, v_lambda, header)

    device = resolve_torch_device(args.device)
    image_dtype = getattr(torch, args.dtype)
    module_dtype = torch.float32 if image_dtype == torch.complex64 else torch.float64
    real_dtype = torch.float32 if image_dtype == torch.complex64 else torch.float64

    ktraj_tensor = torch.as_tensor(ktraj, dtype=torch.float32, device=device)
    vis_input_tensor = torch.as_tensor(vis_input, dtype=image_dtype, device=device)[None, None, :]

    nufft = tkbn.KbNufft(im_size=image_shape, device=device, dtype=module_dtype)
    adjoint = tkbn.KbNufftAdjoint(im_size=image_shape, device=device, dtype=module_dtype)

    dirty_tensor = adjoint(vis_input_tensor, ktraj_tensor, norm="ortho")
    dirty_real = torch.real(dirty_tensor[0, 0]).to(real_dtype)

    image_param = torch.nn.Parameter(dirty_real.clone())
    optimizer = torch.optim.Adam([image_param], lr=args.lr)

    eps = torch.finfo(real_dtype).eps
    rms_mask = off_limb_rms_mask(image_shape, args.rms_mask_ratio_radius, device=device, dtype=real_dtype)
    rms_mask_norm = torch.sum(rms_mask) + eps
    dirty_local_rms_maps = [local_rms_map(dirty_real, kernel, eps) for kernel in local_rms_kernels]

    total_losses: list[float] = []
    data_losses: list[float] = []
    rms_losses: list[float] = []
    rms_component_losses: list[list[float]] = []
    iteration_times_s: list[float] = []

    run_start = time.perf_counter()

    for _ in range(args.iterations):
        iter_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        image_complex = image_param[None, None, :, :].to(image_dtype)
        vis_tmp = nufft(image_complex, ktraj_tensor, norm="ortho")
        vis_residual = vis_tmp - vis_input_tensor

        data_loss = torch.mean(torch.abs(vis_residual)) / (torch.mean(torch.abs(vis_input_tensor)) + eps)
        rms_component_tensors: list[torch.Tensor] = []
        for kernel, weight, dirty_local_rms in zip(local_rms_kernels, rms_weights, dirty_local_rms_maps):
            image_local_rms = local_rms_map(image_param, kernel, eps)
            local_rms_residual = torch.abs(image_local_rms - dirty_local_rms) / (dirty_local_rms + eps)
            component_loss = torch.sum(local_rms_residual * rms_mask) / rms_mask_norm
            rms_component_tensors.append(weight * component_loss)
        relative_local_rms = torch.sum(torch.stack(rms_component_tensors))
        total_loss = data_loss + relative_local_rms

        total_loss.backward()
        optimizer.step()

        total_losses.append(float(total_loss.detach().cpu().item()))
        data_losses.append(float(data_loss.detach().cpu().item()))
        rms_losses.append(float(relative_local_rms.detach().cpu().item()))
        rms_component_losses.append([float(component.detach().cpu().item()) for component in rms_component_tensors])
        iteration_times_s.append(time.perf_counter() - iter_start)

    total_runtime_s = time.perf_counter() - run_start

    with torch.no_grad():
        image_final = image_param.detach().cpu().numpy()
        image_complex = image_param[None, None, :, :].to(image_dtype)
        vis_final = nufft(image_complex, ktraj_tensor, norm="ortho").detach().cpu().numpy().reshape(-1)
        image_final_local_rms_maps = [
            local_rms_map(image_param.detach(), kernel, eps).cpu().numpy() for kernel in local_rms_kernels
        ]
        dirty_local_rms_maps_np = [dirty_map.detach().cpu().numpy() for dirty_map in dirty_local_rms_maps]

    vis_final_residual = vis_final - vis_input

    prefix = Path(args.output_prefix) if args.output_prefix else Path(args.vis_npz).with_suffix("")
    if args.output_prefix is None:
        prefix = prefix.parent / f"{prefix.name}_reimaged"
    npz_path = prefix.parent / f"{prefix.name}.npz"
    png_path = prefix.parent / f"{prefix.name}.png"

    total_losses_array = np.array(total_losses, dtype=float)
    data_losses_array = np.array(data_losses, dtype=float)
    rms_losses_array = np.array(rms_losses, dtype=float)
    rms_component_losses_array = np.array(rms_component_losses, dtype=float)
    iteration_times_array = np.array(iteration_times_s, dtype=float)
    cumulative_times_s = np.cumsum(iteration_times_array)

    np.savez(
        npz_path,
        image_final=image_final,
        image_dirty=dirty_real.detach().cpu().numpy(),
        image_dirty_local_rms=np.stack(dirty_local_rms_maps_np, axis=0),
        image_final_local_rms=np.stack(image_final_local_rms_maps, axis=0),
        rms_mask=rms_mask.detach().cpu().numpy(),
        vis_final_real=np.real(vis_final),
        vis_final_imag=np.imag(vis_final),
        vis_residual_real=np.real(vis_final_residual),
        vis_residual_imag=np.imag(vis_final_residual),
        total_losses=total_losses_array,
        data_losses=data_losses_array,
        relative_local_rms_losses=rms_losses_array,
        relative_local_rms_component_losses=rms_component_losses_array,
        iteration_times_s=iteration_times_array,
        cumulative_times_s=cumulative_times_s,
        total_runtime_s=total_runtime_s,
        plane_selection=np.array(selection, dtype=int),
        image_shape=np.array(image_shape, dtype=int),
        local_rms_kernels=np.array(local_rms_kernels, dtype=int),
        rms_weights=np.array(rms_weights, dtype=float),
        rms_mask_ratio_radius=args.rms_mask_ratio_radius,
        hermitian_augmented=not args.no_hermitian,
    )

    vis_residual_abs = np.abs(vis_final_residual)
    dirty_np = dirty_real.detach().cpu().numpy()
    finite_final = np.isfinite(image_final)
    finite_dirty = np.isfinite(dirty_np)
    vmax_final = float(np.nanpercentile(image_final[finite_final], 99.5))
    vmin_final = float(np.nanpercentile(image_final[finite_final], 1.0))
    vmax_dirty = float(np.nanpercentile(dirty_np[finite_dirty], 99.5))
    vmin_dirty = float(np.nanpercentile(dirty_np[finite_dirty], 1.0))

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    im0 = axes[0, 0].imshow(dirty_np, origin="lower", cmap="inferno", vmin=vmin_dirty, vmax=vmax_dirty)
    axes[0, 0].set_title("Dirty Image Initialization")
    fig.colorbar(im0, ax=axes[0, 0], pad=0.02)

    im1 = axes[0, 1].imshow(image_final, origin="lower", cmap="inferno", vmin=vmin_final, vmax=vmax_final)
    axes[0, 1].set_title("Optimized Image")
    fig.colorbar(im1, ax=axes[0, 1], pad=0.02)

    axes[1, 0].plot(np.arange(1, len(total_losses_array) + 1), data_losses_array, marker="o", label="Relative |vis diff|")
    axes[1, 0].plot(np.arange(1, len(total_losses_array) + 1), rms_losses_array, marker="o", label="Multi-scale local RMS")
    for idx, (kernel, weight) in enumerate(zip(local_rms_kernels, rms_weights)):
        axes[1, 0].plot(
            np.arange(1, len(total_losses_array) + 1),
            rms_component_losses_array[:, idx],
            marker="o",
            label=f"RMS k={kernel} w={weight:g}",
        )
    axes[1, 0].plot(np.arange(1, len(total_losses_array) + 1), total_losses_array, marker="o", label="Total")
    axes[1, 0].set_title("Loss Terms")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(True, alpha=0.25)
    axes[1, 0].legend()

    axes[1, 1].semilogy(np.arange(1, len(total_losses_array) + 1), np.maximum(vis_residual_abs.mean(), 1e-12) * np.ones_like(total_losses_array), alpha=0.0)
    axes[1, 1].semilogy(np.arange(1, len(total_losses_array) + 1), np.maximum(total_losses_array, 1e-12), marker="o", label="Total loss")
    axes[1, 1].semilogy(np.arange(1, len(total_losses_array) + 1), np.maximum(data_losses_array, 1e-12), marker="o", label="Relative |vis diff|")
    axes[1, 1].semilogy(np.arange(1, len(total_losses_array) + 1), np.maximum(rms_losses_array, 1e-12), marker="o", label="Multi-scale local RMS")
    for idx, (kernel, weight) in enumerate(zip(local_rms_kernels, rms_weights)):
        axes[1, 1].semilogy(
            np.arange(1, len(total_losses_array) + 1),
            np.maximum(rms_component_losses_array[:, idx], 1e-12),
            marker="o",
            label=f"RMS k={kernel} w={weight:g}",
        )
    axes[1, 1].set_title("Log-Loss Benchmark")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("Loss (log)")
    axes[1, 1].grid(True, which="both", alpha=0.25)
    axes[1, 1].legend()
    top_axis = axes[1, 1].twiny()
    top_axis.set_xlim(axes[1, 1].get_xlim())
    tick_iterations = np.arange(1, len(total_losses_array) + 1)
    top_axis.set_xticks(tick_iterations)
    top_axis.set_xticklabels([f"{cumulative_times_s[idx - 1]:.2f}" for idx in tick_iterations], rotation=45)
    top_axis.set_xlabel("Cumulative time [s]")

    for ax in axes[0, :]:
        ax.set_xlabel("Pixel X")
        ax.set_ylabel("Pixel Y")

    fig.suptitle(
        (
            f"reimaged autograd solve | iters={args.iterations} | lr={args.lr:.3g} | "
            f"kernels={local_rms_kernels} | weights={rms_weights} | "
            f"mask_r={args.rms_mask_ratio_radius:.2f} | total={total_runtime_s:.2f}s"
        ),
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)

    print(f"Saved optimized image data to {npz_path}")
    print(f"Saved optimization plot to {png_path}")
    print(f"Image shape: {image_shape}")
    print(f"Leading-dimension selection: {selection if selection else '(none)'}")
    print(f"Resolved device: {device}")
    print(f"Hermitian augmentation: {not args.no_hermitian}")
    print(f"Iterations: {args.iterations}")
    print(f"Learning rate: {args.lr:.6g}")
    print(f"Local RMS kernels: {local_rms_kernels}")
    print(f"RMS weights: {rms_weights}")
    print(f"RMS mask ratio radius: {args.rms_mask_ratio_radius:.6g}")
    print(f"Total runtime [s]: {total_runtime_s:.6g}")
    print(f"Average iteration time [s]: {iteration_times_array.mean():.6g}")
    print(f"Initial total loss: {total_losses_array[0]:.6g}")
    print(f"Final total loss: {total_losses_array[-1]:.6g}")
    print(f"Initial relative |vis diff|: {data_losses_array[0]:.6g}")
    print(f"Final relative |vis diff|: {data_losses_array[-1]:.6g}")
    print(f"Initial multi-scale local RMS: {rms_losses_array[0]:.6g}")
    print(f"Final multi-scale local RMS: {rms_losses_array[-1]:.6g}")
    print(f"Final mean |vis residual|: {vis_residual_abs.mean():.6g}")


if __name__ == "__main__":
    main()
