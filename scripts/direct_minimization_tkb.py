#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from operators import SnapshotNufftOperator
from solvers import solve_weighted_least_squares
from scripts.radio_utils import (
    load_fits_plane,
    load_visibility_npz,
    parse_index_list,
    resolve_torch_device,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Direct snapshot imaging by minimizing weighted least squares with the "
            "torchkbnufft forward and adjoint pair."
        )
    )
    parser.add_argument("vis_npz", help="NPZ file produced by image_to_visibility_tkb.py.")
    parser.add_argument(
        "template_image",
        help="FITS image used to define the padded image grid and header geometry.",
    )
    parser.add_argument("--hdu", type=int, default=0, help="FITS HDU index to read.")
    parser.add_argument(
        "--indices",
        default=None,
        help="Comma-separated indices for leading FITS dimensions before the final 2 image axes.",
    )
    parser.add_argument(
        "--solver",
        choices=["gd", "cg", "adam"],
        default="cg",
        help="Optimization method. Default: cg",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=12,
        help="Maximum number of solver iterations. Default: 12",
    )
    parser.add_argument(
        "--init",
        choices=["zeros", "adjoint"],
        default="adjoint",
        help="Image initialization. Default: adjoint",
    )
    parser.add_argument(
        "--lambda-l2",
        type=float,
        default=0.0,
        help="L2 regularization strength. Default: 0",
    )
    parser.add_argument(
        "--positivity",
        action="store_true",
        help="Clamp the image to nonnegative values after each GD/Adam step.",
    )
    parser.add_argument(
        "--weights",
        choices=["none", "uniform", "natural", "file"],
        default="none",
        help=(
            "Residual-weight mode. 'none', 'uniform', and 'natural' currently all map to unity "
            "weights unless --weight-file is supplied. Default: none"
        ),
    )
    parser.add_argument(
        "--weight-file",
        default=None,
        help="Optional .npy or .npz file containing a 'weights' array or a single stored array.",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=None,
        help="Explicit GD step size. Default: estimated from power iteration.",
    )
    parser.add_argument(
        "--power-iters",
        type=int,
        default=4,
        help="Power iterations for GD step-size estimation. Default: 4",
    )
    parser.add_argument(
        "--step-scale",
        type=float,
        default=0.9,
        help="Scale factor on the estimated GD step size. Default: 0.9",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
        help="Adam learning rate. Default: 0.05",
    )
    parser.add_argument(
        "--cg-tolerance",
        type=float,
        default=1e-6,
        help="Relative residual stopping tolerance for CG. Default: 1e-6",
    )
    parser.add_argument(
        "--use-toeplitz",
        action="store_true",
        help="Use torchkbnufft Toeplitz embedding for normal-operator evaluations when available.",
    )
    parser.add_argument(
        "--no-hermitian",
        action="store_true",
        help="Do not mirror the UV sampling and visibilities with Hermitian augmentation.",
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
        help="Output prefix for plot and NPZ. Default: <vis_npz stem>_direct",
    )
    return parser


def load_weight_array(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as payload:
            if "weights" in payload:
                return np.asarray(payload["weights"])
            if len(payload.files) == 1:
                return np.asarray(payload[payload.files[0]])
            raise ValueError(
                f"{path} must contain a 'weights' array or exactly one array, found {payload.files}."
            )
    return np.asarray(np.load(path))


def main() -> None:
    args = build_parser().parse_args()

    plane, header, _wcs, selection = load_fits_plane(
        args.template_image,
        hdu_index=args.hdu,
        leading_indices=parse_index_list(args.indices),
    )
    u_lambda, v_lambda, vis = load_visibility_npz(args.vis_npz)

    weights = load_weight_array(args.weight_file) if args.weight_file else None
    if args.weights == "file" and weights is None:
        raise ValueError("--weights file requires --weight-file.")
    if args.weights != "file" and args.weight_file is None:
        weights = None

    device = resolve_torch_device(args.device)
    operator = SnapshotNufftOperator.from_uv(
        image_shape=plane.shape,
        u_lambda=u_lambda,
        v_lambda=v_lambda,
        header=header,
        device=device,
        dtype=args.dtype,
        weights=weights,
        hermitian=not args.no_hermitian,
        use_toeplitz=args.use_toeplitz,
    )

    result = solve_weighted_least_squares(
        operator=operator,
        target_vis=vis,
        solver=args.solver,
        init=args.init,
        iterations=args.iterations,
        l2_lambda=args.lambda_l2,
        positivity=args.positivity,
        step_size=args.step_size,
        learning_rate=args.lr,
        power_iters=args.power_iters,
        step_scale=args.step_scale,
        cg_tolerance=args.cg_tolerance,
    )

    recon_real = result.image.detach().cpu().numpy()[0, 0]
    recon_abs = np.abs(recon_real)
    dirty_init = result.dirty_init.detach().cpu().numpy()[0, 0]
    plane_native = np.array(plane, copy=True)
    denom = np.vdot(recon_real.ravel(), recon_real.ravel()).real
    scale = 1.0 if denom == 0.0 else float(np.vdot(recon_real.ravel(), plane_native.ravel()).real / denom)
    recon_scaled = recon_real * scale
    residual_image = plane_native - recon_scaled
    pred_vis = result.pred_vis.detach().cpu().numpy().reshape(-1)
    if operator.hermitian:
        vis_for_output = operator.as_visibility_tensor(vis).detach().cpu().numpy().reshape(-1)
    else:
        vis_for_output = np.asarray(vis).reshape(-1)
    vis_residual = pred_vis - vis_for_output

    prefix = Path(args.output_prefix) if args.output_prefix else Path(args.vis_npz).with_suffix("")
    if args.output_prefix is None:
        prefix = prefix.parent / f"{prefix.name}_direct"
    npz_path = prefix.parent / f"{prefix.name}.npz"
    png_path = prefix.parent / f"{prefix.name}.png"

    np.savez(
        npz_path,
        recon_real=recon_real,
        recon_abs=recon_abs,
        recon_scaled=recon_scaled,
        dirty_init=dirty_init,
        residual_image=residual_image,
        scale=scale,
        pred_vis_real=np.real(pred_vis),
        pred_vis_imag=np.imag(pred_vis),
        vis_target_real=np.real(vis_for_output),
        vis_target_imag=np.imag(vis_for_output),
        vis_residual_real=np.real(vis_residual),
        vis_residual_imag=np.imag(vis_residual),
        losses=result.losses,
        data_fidelity=result.data_fidelity,
        l2_penalty=result.l2_penalty,
        weighted_chi_square=result.weighted_chi_square,
        iteration_times_s=result.iteration_times_s,
        cumulative_times_s=result.cumulative_times_s,
        total_runtime_s=result.total_runtime_s,
        plane_selection=np.array(selection, dtype=int),
        image_shape=np.array(plane.shape, dtype=int),
        solver=result.solver,
        iterations_requested=args.iterations,
        iterations_run=result.iterations_run,
        step_size=np.nan if result.step_size is None else result.step_size,
        estimated_lipschitz=np.nan if result.estimated_lipschitz is None else result.estimated_lipschitz,
        lambda_l2=args.lambda_l2,
        init=args.init,
        positivity=args.positivity,
        hermitian_augmented=not args.no_hermitian,
        weight_mode=args.weights,
        used_weight_file=args.weight_file if args.weight_file else "",
        use_toeplitz=args.use_toeplitz,
    )

    vmin_dirty = float(np.nanpercentile(dirty_init, 1.0))
    vmax_dirty = float(np.nanpercentile(dirty_init, 99.5))
    vmin_recon = float(np.nanpercentile(recon_scaled, 1.0))
    vmax_recon = float(np.nanpercentile(recon_scaled, 99.5))
    diff_lim = float(np.nanpercentile(np.abs(residual_image), 99.5))
    residual_order = np.argsort(np.abs(vis_residual))[::-1]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    im0 = axes[0, 0].imshow(dirty_init, origin="lower", cmap="inferno", vmin=vmin_dirty, vmax=vmax_dirty)
    axes[0, 0].set_title("Adjoint Initialization")
    axes[0, 0].set_xlabel("Pixel X")
    axes[0, 0].set_ylabel("Pixel Y")
    fig.colorbar(im0, ax=axes[0, 0], pad=0.02)

    im1 = axes[0, 1].imshow(recon_scaled, origin="lower", cmap="inferno", vmin=vmin_recon, vmax=vmax_recon)
    axes[0, 1].set_title("Direct-Minimization Image")
    axes[0, 1].set_xlabel("Pixel X")
    axes[0, 1].set_ylabel("Pixel Y")
    fig.colorbar(im1, ax=axes[0, 1], pad=0.02)

    im2 = axes[1, 0].imshow(
        residual_image,
        origin="lower",
        cmap="coolwarm",
        vmin=-diff_lim,
        vmax=diff_lim,
    )
    axes[1, 0].set_title("Residual: template - scaled direct")
    axes[1, 0].set_xlabel("Pixel X")
    axes[1, 0].set_ylabel("Pixel Y")
    fig.colorbar(im2, ax=axes[1, 0], pad=0.02)

    iterations_axis = np.arange(len(result.losses))
    axes[1, 1].semilogy(iterations_axis, np.maximum(result.losses, 1e-12), marker="o", label="Total")
    axes[1, 1].semilogy(iterations_axis, np.maximum(result.data_fidelity, 1e-12), marker="o", label="Data fidelity")
    axes[1, 1].semilogy(iterations_axis, np.maximum(result.weighted_chi_square, 1e-12), marker="o", label="Weighted chi^2")
    if np.any(result.l2_penalty > 0.0):
        axes[1, 1].semilogy(iterations_axis, np.maximum(result.l2_penalty, 1e-12), marker="o", label="L2 penalty")
    axes[1, 1].set_title("Objective History")
    axes[1, 1].set_xlabel("Recorded state")
    axes[1, 1].set_ylabel("Objective (log)")
    axes[1, 1].grid(True, which="both", alpha=0.25)
    axes[1, 1].legend()
    if len(result.cumulative_times_s) > 0:
        top_axis = axes[1, 1].twiny()
        top_axis.set_xlim(axes[1, 1].get_xlim())
        top_axis.set_xticks(np.arange(1, len(result.cumulative_times_s) + 1))
        top_axis.set_xticklabels([f"{value:.2f}" for value in result.cumulative_times_s], rotation=45)
        top_axis.set_xlabel("Cumulative time [s]")

    fig.suptitle(
        (
            f"Direct minimization | solver={args.solver} | init={args.init} | "
            f"lambda2={args.lambda_l2:.3g} | hermitian={not args.no_hermitian} | "
            f"total={result.total_runtime_s:.2f}s"
        ),
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)

    print(f"Saved direct minimization data to {npz_path}")
    print(f"Saved direct minimization plot to {png_path}")
    print(f"Image shape: {plane.shape}")
    print(f"Leading-dimension selection: {selection if selection else '(none)'}")
    print(f"Resolved device: {device}")
    print(f"Solver: {args.solver}")
    print(f"Iterations requested: {args.iterations}")
    print(f"Iterations run: {result.iterations_run}")
    print(f"Initialization: {args.init}")
    print(f"Hermitian augmentation: {not args.no_hermitian}")
    print(f"Weight mode: {args.weights}")
    print(f"Use Toeplitz acceleration: {args.use_toeplitz}")
    if args.weight_file:
        print(f"Weight file: {args.weight_file}")
    print(f"L2 lambda: {args.lambda_l2:.6g}")
    if result.step_size is not None:
        print(f"Step size: {result.step_size:.6g}")
    if result.estimated_lipschitz is not None:
        print(f"Estimated Lipschitz constant: {result.estimated_lipschitz:.6g}")
    print(f"Total runtime [s]: {result.total_runtime_s:.6g}")
    if result.iteration_times_s.size > 0:
        print(f"Average iteration time [s]: {result.iteration_times_s.mean():.6g}")
    print(f"Initial total loss: {result.losses[0]:.6g}")
    print(f"Final total loss: {result.losses[-1]:.6g}")
    print(f"Initial weighted chi^2: {result.weighted_chi_square[0]:.6g}")
    print(f"Final weighted chi^2: {result.weighted_chi_square[-1]:.6g}")
    print(f"Final mean |vis residual|: {np.mean(np.abs(vis_residual)):.6g}")
    print(f"Scale factor applied to direct image: {scale:.6g}")
    print(f"Residual RMSE: {np.sqrt(np.mean(np.square(residual_image))):.6g}")


if __name__ == "__main__":
    main()
