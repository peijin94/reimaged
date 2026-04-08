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
from solvers import solve_l1_sparse_imaging, solve_wavelet_sparse_imaging
from scripts.radio_utils import (
    load_fits_plane,
    load_visibility_npz,
    parse_index_list,
    resolve_torch_device,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compressed-sensing snapshot imaging with torchkbnufft using image-domain L1 "
            "regularization and ISTA/FISTA."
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
        "--prior",
        choices=["l1", "wavelet"],
        default="l1",
        help="Compressed-sensing prior. Current implementations: l1, wavelet. Default: l1",
    )
    parser.add_argument(
        "--solver",
        choices=["ista", "fista"],
        default="fista",
        help="Proximal solver. Default: fista",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=20,
        help="Number of proximal iterations. Default: 20",
    )
    parser.add_argument(
        "--init",
        choices=["zeros", "adjoint"],
        default="adjoint",
        help="Image initialization. Default: adjoint",
    )
    parser.add_argument(
        "--lambda-l1",
        type=float,
        default=1e-2,
        help="Image-domain L1 regularization strength. Default: 1e-2",
    )
    parser.add_argument(
        "--lambda-wavelet",
        type=float,
        default=1e-2,
        help="Wavelet-detail sparsity strength. Default: 1e-2",
    )
    parser.add_argument(
        "--wavelet",
        choices=["haar"],
        default="haar",
        help="Built-in wavelet family. Current implementation: haar. Default: haar",
    )
    parser.add_argument(
        "--wavelet-levels",
        type=int,
        default=1,
        help="Number of Haar decomposition levels. Default: 1",
    )
    parser.add_argument(
        "--positivity",
        action="store_true",
        help="Project onto the nonnegative orthant through the proximal step.",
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
        help="Explicit proximal-gradient step size. Default: estimated from power iteration.",
    )
    parser.add_argument(
        "--power-iters",
        type=int,
        default=4,
        help="Power iterations for step-size estimation. Default: 4",
    )
    parser.add_argument(
        "--step-scale",
        type=float,
        default=0.9,
        help="Scale factor on the estimated stable step size. Default: 0.9",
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
        help="Output prefix for plot and NPZ. Default: <vis_npz stem>_cs",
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

    if args.prior == "wavelet":
        result = solve_wavelet_sparse_imaging(
            operator=operator,
            target_vis=vis,
            solver=args.solver,
            init=args.init,
            iterations=args.iterations,
            lambda_wavelet=args.lambda_wavelet,
            wavelet=args.wavelet,
            levels=args.wavelet_levels,
            positivity=args.positivity,
            step_size=args.step_size,
            power_iters=args.power_iters,
            step_scale=args.step_scale,
        )
        regularizer_name = "Wavelet penalty"
        regularizer_values = result.wavelet_penalty
        regularizer_key = "wavelet_penalty"
        lambda_label = f"lambda_w={result.lambda_wavelet:.3g}"
    else:
        result = solve_l1_sparse_imaging(
            operator=operator,
            target_vis=vis,
            solver=args.solver,
            init=args.init,
            iterations=args.iterations,
            lambda_l1=args.lambda_l1,
            positivity=args.positivity,
            step_size=args.step_size,
            power_iters=args.power_iters,
            step_scale=args.step_scale,
        )
        regularizer_name = "L1 penalty"
        regularizer_values = result.l1_penalty
        regularizer_key = "l1_penalty"
        lambda_label = f"lambda1={result.lambda_l1:.3g}"

    recon_real = result.image.detach().cpu().numpy()[0, 0]
    dirty_init = result.dirty_init.detach().cpu().numpy()[0, 0]
    pred_vis = result.pred_vis.detach().cpu().numpy().reshape(-1)
    if operator.hermitian:
        vis_for_output = operator.as_visibility_tensor(vis).detach().cpu().numpy().reshape(-1)
    else:
        vis_for_output = np.asarray(vis).reshape(-1)
    vis_residual = pred_vis - vis_for_output

    prefix = Path(args.output_prefix) if args.output_prefix else Path(args.vis_npz).with_suffix("")
    if args.output_prefix is None:
        prefix = prefix.parent / f"{prefix.name}_cs"
    npz_path = prefix.parent / f"{prefix.name}.npz"
    png_path = prefix.parent / f"{prefix.name}.png"

    np.savez(
        npz_path,
        recon_real=recon_real,
        dirty_init=dirty_init,
        pred_vis_real=np.real(pred_vis),
        pred_vis_imag=np.imag(pred_vis),
        vis_target_real=np.real(vis_for_output),
        vis_target_imag=np.imag(vis_for_output),
        vis_residual_real=np.real(vis_residual),
        vis_residual_imag=np.imag(vis_residual),
        losses=result.losses,
        data_fidelity=result.data_fidelity,
        **{regularizer_key: regularizer_values},
        weighted_chi_square=result.weighted_chi_square,
        iteration_times_s=result.iteration_times_s,
        cumulative_times_s=result.cumulative_times_s,
        total_runtime_s=result.total_runtime_s,
        plane_selection=np.array(selection, dtype=int),
        image_shape=np.array(plane.shape, dtype=int),
        prior=args.prior,
        solver=result.solver,
        iterations_requested=args.iterations,
        iterations_run=result.iterations_run,
        step_size=result.step_size,
        estimated_lipschitz=result.estimated_lipschitz,
        lambda_l1=getattr(result, "lambda_l1", np.nan),
        lambda_wavelet=getattr(result, "lambda_wavelet", np.nan),
        wavelet=getattr(result, "wavelet", ""),
        wavelet_levels=getattr(result, "levels", 0),
        positivity=result.positivity,
        hermitian_augmented=not args.no_hermitian,
        weight_mode=args.weights,
        used_weight_file=args.weight_file if args.weight_file else "",
        use_toeplitz=args.use_toeplitz,
    )

    vmin_dirty = float(np.nanpercentile(dirty_init, 1.0))
    vmax_dirty = float(np.nanpercentile(dirty_init, 99.5))
    vmin_recon = float(np.nanpercentile(recon_real, 1.0))
    vmax_recon = float(np.nanpercentile(recon_real, 99.5))
    residual_order = np.argsort(np.abs(vis_residual))[::-1]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    im0 = axes[0, 0].imshow(dirty_init, origin="lower", cmap="inferno", vmin=vmin_dirty, vmax=vmax_dirty)
    axes[0, 0].set_title("Adjoint Initialization")
    axes[0, 0].set_xlabel("Pixel X")
    axes[0, 0].set_ylabel("Pixel Y")
    fig.colorbar(im0, ax=axes[0, 0], pad=0.02)

    im1 = axes[0, 1].imshow(recon_real, origin="lower", cmap="inferno", vmin=vmin_recon, vmax=vmax_recon)
    axes[0, 1].set_title("CS Reconstruction")
    axes[0, 1].set_xlabel("Pixel X")
    axes[0, 1].set_ylabel("Pixel Y")
    fig.colorbar(im1, ax=axes[0, 1], pad=0.02)

    axes[1, 0].plot(np.abs(vis_residual[residual_order]), linewidth=1.0)
    axes[1, 0].set_title("|Visibility Residual| (sorted)")
    axes[1, 0].set_xlabel("Sorted sample index")
    axes[1, 0].set_ylabel("|pred - target|")
    axes[1, 0].grid(True, alpha=0.25)

    iterations_axis = np.arange(len(result.losses))
    axes[1, 1].semilogy(iterations_axis, np.maximum(result.losses, 1e-12), marker="o", label="Total")
    axes[1, 1].semilogy(iterations_axis, np.maximum(result.data_fidelity, 1e-12), marker="o", label="Data fidelity")
    axes[1, 1].semilogy(iterations_axis, np.maximum(regularizer_values, 1e-12), marker="o", label=regularizer_name)
    axes[1, 1].semilogy(iterations_axis, np.maximum(result.weighted_chi_square, 1e-12), marker="o", label="Weighted chi^2")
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
            f"CS imaging | prior={args.prior} | solver={args.solver} | "
            f"{lambda_label} | positivity={args.positivity} | "
            f"total={result.total_runtime_s:.2f}s"
        ),
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)

    print(f"Saved compressed-sensing data to {npz_path}")
    print(f"Saved compressed-sensing plot to {png_path}")
    print(f"Image shape: {plane.shape}")
    print(f"Leading-dimension selection: {selection if selection else '(none)'}")
    print(f"Resolved device: {device}")
    print(f"Prior: {args.prior}")
    print(f"Solver: {args.solver}")
    print(f"Iterations requested: {args.iterations}")
    print(f"Iterations run: {result.iterations_run}")
    print(f"Initialization: {args.init}")
    print(f"Positivity: {args.positivity}")
    print(f"Hermitian augmentation: {not args.no_hermitian}")
    print(f"Weight mode: {args.weights}")
    print(f"Use Toeplitz acceleration: {args.use_toeplitz}")
    if args.weight_file:
        print(f"Weight file: {args.weight_file}")
    if args.prior == "wavelet":
        print(f"Wavelet family: {result.wavelet}")
        print(f"Wavelet levels: {result.levels}")
        print(f"Lambda wavelet: {result.lambda_wavelet:.6g}")
    else:
        print(f"Lambda L1: {result.lambda_l1:.6g}")
    print(f"Step size: {result.step_size:.6g}")
    print(f"Estimated Lipschitz constant: {result.estimated_lipschitz:.6g}")
    print(f"Total runtime [s]: {result.total_runtime_s:.6g}")
    if result.iteration_times_s.size > 0:
        print(f"Average iteration time [s]: {result.iteration_times_s.mean():.6g}")
    print(f"Initial total loss: {result.losses[0]:.6g}")
    print(f"Final total loss: {result.losses[-1]:.6g}")
    print(f"Initial weighted chi^2: {result.weighted_chi_square[0]:.6g}")
    print(f"Final weighted chi^2: {result.weighted_chi_square[-1]:.6g}")
    print(f"Final mean |vis residual|: {np.mean(np.abs(vis_residual)):.6g}")


if __name__ == "__main__":
    main()
