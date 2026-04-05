#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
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
        description="Iterative image reconstruction using the torchkbnufft forward and adjoint pair."
    )
    parser.add_argument("vis_npz", help="NPZ file produced by image_to_visibility_tkb.py.")
    parser.add_argument("image", help="Original FITS image used to define image geometry.")
    parser.add_argument("--hdu", type=int, default=0, help="FITS HDU index to read.")
    parser.add_argument(
        "--indices",
        default=None,
        help="Comma-separated indices for leading FITS dimensions before the final 2 image axes.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=12,
        help="Number of gradient steps. Default: 12",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=None,
        help="Gradient step size. Default: estimated from power iteration.",
    )
    parser.add_argument(
        "--power-iters",
        type=int,
        default=4,
        help="Power iterations used to estimate the normal-operator norm when step size is omitted.",
    )
    parser.add_argument(
        "--step-scale",
        type=float,
        default=0.9,
        help="Multiplier applied to the estimated stable step size. Default: 0.9",
    )
    parser.add_argument(
        "--init",
        choices=["zeros", "adjoint"],
        default="adjoint",
        help="Initialization. Default: adjoint",
    )
    parser.add_argument(
        "--no-enforce-real",
        action="store_true",
        help="Allow a complex-valued image estimate instead of projecting to the real part each step.",
    )
    parser.add_argument(
        "--no-hermitian",
        action="store_true",
        help="Do not augment the sampling with mirrored conjugate UV points.",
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
        help="Output prefix for plot and NPZ. Default: <vis_npz stem>_iterative",
    )
    return parser


def estimate_lipschitz(
    forward_op,
    adjoint_op,
    image_shape: tuple[int, int],
    dtype: torch.dtype,
    device: torch.device,
    power_iters: int,
) -> float:
    x = torch.randn((1, 1) + image_shape, dtype=dtype, device=device)
    x = x / torch.linalg.norm(x)

    for _ in range(max(1, power_iters)):
        y = forward_op(x)
        x = adjoint_op(y)
        norm_x = torch.linalg.norm(x)
        norm_x_value = float(torch.abs(norm_x).detach().cpu().item())
        if norm_x_value == 0.0:
            return 1.0
        x = x / norm_x

    y = forward_op(x)
    ax = adjoint_op(y)
    numerator = torch.real(torch.sum(torch.conj(x) * ax))
    denominator = torch.real(torch.sum(torch.conj(x) * x))
    lipschitz = float((numerator / denominator).detach().cpu().item())
    return max(lipschitz, 1e-12)


def main() -> None:
    args = build_parser().parse_args()

    plane, header, _wcs, selection = load_fits_plane(
        args.image,
        hdu_index=args.hdu,
        leading_indices=parse_index_list(args.indices),
    )
    u_lambda, v_lambda, vis = load_visibility_npz(args.vis_npz)

    if not args.no_hermitian:
        u_lambda, v_lambda, vis = hermitian_augment_uv_vis(u_lambda, v_lambda, vis)

    ktraj = visibility_ktraj_from_uv(u_lambda, v_lambda, header)

    device = resolve_torch_device(args.device)
    image_dtype = getattr(torch, args.dtype)
    module_dtype = torch.float32 if image_dtype == torch.complex64 else torch.float64
    plane_real_dtype = np.float32 if module_dtype == torch.float32 else np.float64

    ktraj_tensor = torch.as_tensor(ktraj, dtype=torch.float32, device=device)
    vis_tensor = torch.as_tensor(vis, dtype=image_dtype, device=device)[None, None, :]

    nufft = tkbn.KbNufft(im_size=plane.shape, device=device, dtype=module_dtype)
    adjoint = tkbn.KbNufftAdjoint(im_size=plane.shape, device=device, dtype=module_dtype)

    def forward_op(x: torch.Tensor) -> torch.Tensor:
        return nufft(x, ktraj_tensor, norm="ortho")

    def adjoint_op(y: torch.Tensor) -> torch.Tensor:
        return adjoint(y, ktraj_tensor, norm="ortho")

    if args.init == "adjoint":
        x = adjoint_op(vis_tensor)
    else:
        x = torch.zeros((1, 1) + plane.shape, dtype=image_dtype, device=device)

    if not args.no_enforce_real:
        x = torch.real(x).to(image_dtype)

    if args.step_size is None:
        lipschitz = estimate_lipschitz(
            forward_op=forward_op,
            adjoint_op=adjoint_op,
            image_shape=plane.shape,
            dtype=image_dtype,
            device=device,
            power_iters=args.power_iters,
        )
        step_size = args.step_scale / lipschitz
    else:
        lipschitz = np.nan
        step_size = args.step_size

    losses: list[float] = []
    iteration_times_s: list[float] = []
    run_start = time.perf_counter()

    for _ in range(args.iterations):
        iter_start = time.perf_counter()
        residual = forward_op(x) - vis_tensor
        loss = 0.5 * torch.mean(torch.abs(residual) ** 2)
        grad = adjoint_op(residual)
        x = x - step_size * grad
        if not args.no_enforce_real:
            x = torch.real(x).to(image_dtype)
        losses.append(float(loss.detach().cpu().item()))
        iteration_times_s.append(time.perf_counter() - iter_start)

    total_runtime_s = time.perf_counter() - run_start

    recon = x.detach().cpu().numpy()[0, 0]
    recon_real = np.real(recon)
    recon_abs = np.abs(recon)
    plane_native = np.array(plane, dtype=plane_real_dtype, copy=True)

    denom = np.vdot(recon_real.ravel(), recon_real.ravel()).real
    scale = 1.0 if denom == 0.0 else float(np.vdot(recon_real.ravel(), plane_native.ravel()).real / denom)
    recon_scaled = recon_real * scale
    residual_image = plane_native - recon_scaled
    rmse = float(np.sqrt(np.mean(np.square(residual_image))))

    prefix = Path(args.output_prefix) if args.output_prefix else Path(args.vis_npz).with_suffix("")
    if args.output_prefix is None:
        prefix = prefix.parent / f"{prefix.name}_iterative"
    npz_path = prefix.parent / f"{prefix.name}.npz"
    png_path = prefix.parent / f"{prefix.name}.png"

    losses_array = np.array(losses, dtype=float)
    loss_changes = np.abs(np.diff(losses_array))
    iteration_times_array = np.array(iteration_times_s, dtype=float)
    cumulative_times_s = np.cumsum(iteration_times_array)

    np.savez(
        npz_path,
        recon_real=recon_real,
        recon_abs=recon_abs,
        recon_scaled=recon_scaled,
        residual=residual_image,
        losses=losses_array,
        loss_changes=loss_changes,
        iteration_times_s=iteration_times_array,
        cumulative_times_s=cumulative_times_s,
        total_runtime_s=total_runtime_s,
        step_size=step_size,
        estimated_lipschitz=lipschitz,
        scale=scale,
        plane_selection=np.array(selection, dtype=int),
        hermitian_augmented=not args.no_hermitian,
    )

    vmin = float(np.nanpercentile(plane_native, 1.0))
    vmax = float(np.nanpercentile(plane_native, 99.5))
    diff_lim = float(np.nanpercentile(np.abs(residual_image), 99.5))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    im0 = axes[0, 0].imshow(plane_native, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title("Original Image")
    fig.colorbar(im0, ax=axes[0, 0], pad=0.02)

    im1 = axes[0, 1].imshow(recon_scaled, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title("Iterative Reconstruction")
    fig.colorbar(im1, ax=axes[0, 1], pad=0.02)

    im2 = axes[1, 0].imshow(
        residual_image,
        origin="lower",
        cmap="coolwarm",
        vmin=-diff_lim,
        vmax=diff_lim,
    )
    axes[1, 0].set_title("Residual: original - scaled iterative")
    fig.colorbar(im2, ax=axes[1, 0], pad=0.02)

    if len(loss_changes) > 0:
        axes[1, 1].semilogy(
            np.arange(2, len(losses) + 1),
            loss_changes,
            marker="o",
            markersize=3,
        )
    axes[1, 1].set_title("Data Fidelity Loss Change")
    axes[1, 1].set_xlabel("Iteration")
    axes[1, 1].set_ylabel("|loss_k - loss_{k-1}|")
    axes[1, 1].grid(True, which="both", alpha=0.25)
    if len(cumulative_times_s) > 1:
        top_axis = axes[1, 1].twiny()
        top_axis.set_xlim(axes[1, 1].get_xlim())
        tick_iterations = np.arange(2, len(losses) + 1)
        top_axis.set_xticks(tick_iterations)
        top_axis.set_xticklabels([f"{cumulative_times_s[idx - 1]:.2f}" for idx in tick_iterations], rotation=45)
        top_axis.set_xlabel("Cumulative time [s]")

    for ax in axes[:,:2].ravel()[:3]:
        ax.set_xlabel("Pixel X")
        ax.set_ylabel("Pixel Y")

    fig.suptitle(
        (
            f"Iterative NUFFT inversion | iters={args.iterations} | "
            f"step={step_size:.6g} | hermitian={not args.no_hermitian} | "
            f"total={total_runtime_s:.2f}s"
        ),
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)

    print(f"Saved iterative reconstruction data to {npz_path}")
    print(f"Saved iterative reconstruction plot to {png_path}")
    print(f"Selected plane shape: {plane.shape}")
    print(f"Leading-dimension selection: {selection if selection else '(none)'}")
    print(f"Resolved device: {device}")
    print(f"ktraj shape: {ktraj.shape}")
    print(f"Hermitian augmentation: {not args.no_hermitian}")
    print(f"Initialization: {args.init}")
    print(f"Iterations: {args.iterations}")
    print(f"Step size: {step_size:.6g}")
    if args.step_size is None:
        print(f"Estimated Lipschitz constant: {lipschitz:.6g}")
    print(f"Total runtime [s]: {total_runtime_s:.6g}")
    print(f"Average iteration time [s]: {iteration_times_array.mean():.6g}")
    print(f"Scale factor applied to real reconstruction: {scale:.6g}")
    print(f"Residual RMSE: {rmse:.6g}")
    print(f"Initial loss: {losses[0]:.6g}")
    print(f"Final loss: {losses[-1]:.6g}")
    if len(loss_changes) > 0:
        print(f"Initial loss change: {loss_changes[0]:.6g}")
        print(f"Final loss change: {loss_changes[-1]:.6g}")


if __name__ == "__main__":
    main()
