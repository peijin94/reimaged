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
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from operators import SnapshotNufftOperator
from radio_utils import load_fits_plane, load_visibility_npz, parse_index_list, resolve_torch_device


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


def main() -> None:
    args = build_parser().parse_args()

    plane, header, _wcs, selection = load_fits_plane(
        args.image,
        hdu_index=args.hdu,
        leading_indices=parse_index_list(args.indices),
    )
    u_lambda, v_lambda, vis = load_visibility_npz(args.vis_npz)

    device = resolve_torch_device(args.device)
    operator = SnapshotNufftOperator.from_uv(
        image_shape=plane.shape,
        u_lambda=u_lambda,
        v_lambda=v_lambda,
        header=header,
        device=device,
        dtype=args.dtype,
        hermitian=not args.no_hermitian,
    )
    vis_tensor = operator.as_visibility_tensor(vis)
    plane_real_dtype = np.float32 if operator.real_dtype == torch.float32 else np.float64

    if args.init == "adjoint":
        x = operator.adjoint(vis_tensor) if args.no_enforce_real else torch.real(operator.adjoint(vis_tensor))
    else:
        init_dtype = operator.complex_dtype if args.no_enforce_real else operator.real_dtype
        x = torch.zeros((1, 1) + plane.shape, dtype=init_dtype, device=device)

    if args.step_size is None:
        x_probe = torch.randn((1, 1) + plane.shape, dtype=operator.real_dtype, device=device)
        x_probe = x_probe / torch.linalg.norm(x_probe)
        for _ in range(max(1, args.power_iters)):
            x_probe = torch.real(operator.normal(x_probe))
            norm_x = torch.linalg.norm(x_probe)
            norm_x_value = float(norm_x.detach().cpu().item())
            if norm_x_value == 0.0:
                lipschitz = 1.0
                break
            x_probe = x_probe / norm_x
        else:
            ax = torch.real(operator.normal(x_probe))
            numerator = torch.sum(x_probe * ax)
            denominator = torch.sum(x_probe.square())
            lipschitz = max(float((numerator / denominator).detach().cpu().item()), 1e-12)
        step_size = args.step_scale / lipschitz
    else:
        lipschitz = np.nan
        step_size = args.step_size

    losses: list[float] = []
    iteration_times_s: list[float] = []
    run_start = time.perf_counter()

    for _ in range(args.iterations):
        iter_start = time.perf_counter()
        residual = operator.data_residual(x, vis_tensor, weighted=False)
        loss = 0.5 * torch.mean(torch.abs(residual) ** 2)
        grad = operator.adjoint(residual) if args.no_enforce_real else torch.real(operator.adjoint(residual))
        x = x - step_size * grad
        if not args.no_enforce_real:
            x = torch.real(x).to(operator.real_dtype)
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
    print(f"ktraj shape: {tuple(operator.ktraj_tensor.shape)}")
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
