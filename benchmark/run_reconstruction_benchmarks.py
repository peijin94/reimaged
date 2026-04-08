#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from operators import SnapshotNufftOperator
from solvers import (
    solve_l1_sparse_imaging,
    solve_smoothed_tv_imaging,
    solve_wavelet_sparse_imaging,
    solve_weighted_least_squares,
)
from scripts.radio_utils import load_fits_plane, load_visibility_npz, parse_index_list, resolve_torch_device


def parse_list(text: str, caster, name: str) -> list:
    try:
        values = [caster(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be a comma-separated list.") from exc
    if not values:
        raise ValueError(f"{name} must not be empty.")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark snapshot deconvolution methods by runtime and fidelity."
    )
    parser.add_argument("vis_npz", help="NPZ file produced by image_to_visibility_tkb.py.")
    parser.add_argument("template_image", help="FITS image used for padded reconstruction geometry and fidelity metrics.")
    parser.add_argument("--hdu", type=int, default=0, help="FITS HDU index to read.")
    parser.add_argument(
        "--indices",
        default=None,
        help="Comma-separated indices for leading FITS dimensions before the final 2 image axes.",
    )
    parser.add_argument(
        "--methods",
        default="adjoint,direct_cg,cs_l1,wavelet,tv",
        help="Comma-separated methods from adjoint,direct_cg,cs_l1,wavelet,tv. Default: all",
    )
    parser.add_argument(
        "--iteration-sweep",
        default=None,
        help=(
            "Comma-separated iteration counts applied to iterative methods. "
            "Example: 4,8,16,32,64,128,256. If omitted, uses the per-method iteration options."
        ),
    )
    parser.add_argument(
        "--direct-iterations",
        type=int,
        default=6,
        help="Iterations for direct CG/GD methods. Default: 6",
    )
    parser.add_argument(
        "--direct-lambda-l2",
        default="0.0",
        help="Comma-separated L2 values for direct minimization. Default: 0.0",
    )
    parser.add_argument(
        "--cs-iterations",
        type=int,
        default=6,
        help="Iterations for L1 sparse imaging. Default: 6",
    )
    parser.add_argument(
        "--lambda-l1",
        default="1e-2",
        help="Comma-separated lambda values for image-domain L1 sparse imaging. Default: 1e-2",
    )
    parser.add_argument(
        "--wavelet-iterations",
        type=int,
        default=6,
        help="Iterations for wavelet sparse imaging. Default: 6",
    )
    parser.add_argument(
        "--lambda-wavelet",
        default="1e-2",
        help="Comma-separated lambda values for wavelet sparse imaging. Default: 1e-2",
    )
    parser.add_argument(
        "--wavelet-levels",
        default="1,2",
        help="Comma-separated Haar wavelet levels to benchmark. Default: 1,2",
    )
    parser.add_argument(
        "--tv-iterations",
        type=int,
        default=6,
        help="Iterations for TV imaging. Default: 6",
    )
    parser.add_argument(
        "--lambda-tv",
        default="1e-3,5e-3",
        help="Comma-separated lambda values for TV imaging. Default: 1e-3,5e-3",
    )
    parser.add_argument(
        "--tv-epsilon",
        type=float,
        default=1e-6,
        help="Smoothed-TV epsilon. Default: 1e-6",
    )
    parser.add_argument(
        "--positivity",
        action="store_true",
        help="Enable positivity projection for regularized methods.",
    )
    parser.add_argument(
        "--use-toeplitz",
        action="store_true",
        help="Use Toeplitz acceleration for supported methods.",
    )
    parser.add_argument(
        "--no-hermitian",
        action="store_true",
        help="Disable Hermitian augmentation in the operator.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device for operator evaluation. Default: auto",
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
        help="Output prefix for benchmark JSON/CSV/plots. Default: benchmark/results/<vis stem>_benchmark",
    )
    return parser


def compute_metrics(
    recon_real: np.ndarray,
    target_image: np.ndarray,
    pred_vis: np.ndarray,
    target_vis: np.ndarray,
) -> dict[str, float | np.ndarray]:
    denom = np.vdot(recon_real.ravel(), recon_real.ravel()).real
    scale = 1.0 if denom == 0.0 else float(np.vdot(recon_real.ravel(), target_image.ravel()).real / denom)
    recon_scaled = recon_real * scale
    residual_image = target_image - recon_scaled
    rmse = float(np.sqrt(np.mean(np.square(residual_image))))
    target_rms = float(np.sqrt(np.mean(np.square(target_image))))
    nrmse = rmse / target_rms if target_rms > 0.0 else np.nan
    vis_residual = pred_vis - target_vis
    return {
        "scale": scale,
        "rmse": rmse,
        "nrmse": nrmse,
        "mean_abs_vis_residual": float(np.mean(np.abs(vis_residual))),
        "recon_scaled": recon_scaled,
        "residual_image": residual_image,
    }


def ensure_output_prefix(vis_npz: str, output_prefix: str | None) -> Path:
    if output_prefix:
        prefix = Path(output_prefix)
    else:
        out_dir = REPO_ROOT / "benchmark" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = out_dir / f"{Path(vis_npz).with_suffix('').name}_benchmark"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    return prefix


def main() -> None:
    args = build_parser().parse_args()

    methods = parse_list(args.methods, str, "--methods")
    lambda_l2_values = parse_list(args.direct_lambda_l2, float, "--direct-lambda-l2")
    lambda_l1_values = parse_list(args.lambda_l1, float, "--lambda-l1")
    lambda_wavelet_values = parse_list(args.lambda_wavelet, float, "--lambda-wavelet")
    wavelet_levels = parse_list(args.wavelet_levels, int, "--wavelet-levels")
    lambda_tv_values = parse_list(args.lambda_tv, float, "--lambda-tv")
    iteration_sweep = (
        parse_list(args.iteration_sweep, int, "--iteration-sweep") if args.iteration_sweep else None
    )

    plane, header, _wcs, selection = load_fits_plane(
        args.template_image,
        hdu_index=args.hdu,
        leading_indices=parse_index_list(args.indices),
    )
    target_image = np.array(plane, dtype=float, copy=True)
    u_lambda, v_lambda, vis = load_visibility_npz(args.vis_npz)
    device = resolve_torch_device(args.device)

    operator_cache: dict[tuple[bool, bool], SnapshotNufftOperator] = {}

    def get_operator(use_toeplitz: bool) -> SnapshotNufftOperator:
        key = (not args.no_hermitian, use_toeplitz)
        if key not in operator_cache:
            operator_cache[key] = SnapshotNufftOperator.from_uv(
                image_shape=plane.shape,
                u_lambda=u_lambda,
                v_lambda=v_lambda,
                header=header,
                device=device,
                dtype=args.dtype,
                hermitian=not args.no_hermitian,
                use_toeplitz=use_toeplitz,
            )
        return operator_cache[key]

    rows: list[dict[str, object]] = []

    if "adjoint" in methods:
        operator = get_operator(use_toeplitz=False)
        start = time.perf_counter()
        recon = torch.real(operator.adjoint(vis)).detach().cpu().numpy()[0, 0]
        runtime_s = time.perf_counter() - start
        pred_vis = operator.forward(recon).detach().cpu().numpy().reshape(-1)
        target_vis = operator.as_visibility_tensor(vis).detach().cpu().numpy().reshape(-1)
        metrics = compute_metrics(recon, target_image, pred_vis, target_vis)
        rows.append(
            {
                "method": "adjoint",
                "label": "adjoint",
                "runtime_s": runtime_s,
                "rmse": metrics["rmse"],
                "nrmse": metrics["nrmse"],
                "mean_abs_vis_residual": metrics["mean_abs_vis_residual"],
                "final_objective": np.nan,
                "iterations": 0,
                "use_toeplitz": False,
            }
        )

    if "direct_cg" in methods:
        operator = get_operator(use_toeplitz=args.use_toeplitz)
        target_vis = operator.as_visibility_tensor(vis).detach().cpu().numpy().reshape(-1)
        direct_iterations = iteration_sweep if iteration_sweep is not None else [args.direct_iterations]
        for lambda_l2 in lambda_l2_values:
            for iterations in direct_iterations:
                result = solve_weighted_least_squares(
                    operator=operator,
                    target_vis=vis,
                    solver="cg",
                    init="adjoint",
                    iterations=iterations,
                    l2_lambda=lambda_l2,
                    positivity=False,
                )
                recon = result.image.detach().cpu().numpy()[0, 0]
                pred_vis = result.pred_vis.detach().cpu().numpy().reshape(-1)
                metrics = compute_metrics(recon, target_image, pred_vis, target_vis)
                rows.append(
                    {
                        "method": "direct_cg",
                        "label": f"direct_cg_l2={lambda_l2:g}_iter={result.iterations_run}",
                        "runtime_s": result.total_runtime_s,
                        "rmse": metrics["rmse"],
                        "nrmse": metrics["nrmse"],
                        "mean_abs_vis_residual": metrics["mean_abs_vis_residual"],
                        "final_objective": float(result.losses[-1]),
                        "iterations": result.iterations_run,
                        "use_toeplitz": args.use_toeplitz,
                    }
                )

    if "cs_l1" in methods:
        operator = get_operator(use_toeplitz=args.use_toeplitz)
        target_vis = operator.as_visibility_tensor(vis).detach().cpu().numpy().reshape(-1)
        cs_iterations = iteration_sweep if iteration_sweep is not None else [args.cs_iterations]
        for lambda_l1 in lambda_l1_values:
            for iterations in cs_iterations:
                result = solve_l1_sparse_imaging(
                    operator=operator,
                    target_vis=vis,
                    solver="fista",
                    init="adjoint",
                    iterations=iterations,
                    lambda_l1=lambda_l1,
                    positivity=args.positivity,
                )
                recon = result.image.detach().cpu().numpy()[0, 0]
                pred_vis = result.pred_vis.detach().cpu().numpy().reshape(-1)
                metrics = compute_metrics(recon, target_image, pred_vis, target_vis)
                rows.append(
                    {
                        "method": "cs_l1",
                        "label": f"cs_l1_lambda={lambda_l1:g}_iter={result.iterations_run}",
                        "runtime_s": result.total_runtime_s,
                        "rmse": metrics["rmse"],
                        "nrmse": metrics["nrmse"],
                        "mean_abs_vis_residual": metrics["mean_abs_vis_residual"],
                        "final_objective": float(result.losses[-1]),
                        "iterations": result.iterations_run,
                        "use_toeplitz": args.use_toeplitz,
                    }
                )

    if "wavelet" in methods:
        operator = get_operator(use_toeplitz=args.use_toeplitz)
        target_vis = operator.as_visibility_tensor(vis).detach().cpu().numpy().reshape(-1)
        wavelet_iterations = iteration_sweep if iteration_sweep is not None else [args.wavelet_iterations]
        for lambda_wavelet in lambda_wavelet_values:
            for levels in wavelet_levels:
                for iterations in wavelet_iterations:
                    result = solve_wavelet_sparse_imaging(
                        operator=operator,
                        target_vis=vis,
                        solver="fista",
                        init="adjoint",
                        iterations=iterations,
                        lambda_wavelet=lambda_wavelet,
                        wavelet="haar",
                        levels=levels,
                        positivity=args.positivity,
                    )
                    recon = result.image.detach().cpu().numpy()[0, 0]
                    pred_vis = result.pred_vis.detach().cpu().numpy().reshape(-1)
                    metrics = compute_metrics(recon, target_image, pred_vis, target_vis)
                    rows.append(
                        {
                            "method": "wavelet",
                            "label": (
                                f"wavelet_haar_l={levels}_lambda={lambda_wavelet:g}"
                                f"_iter={result.iterations_run}"
                            ),
                            "runtime_s": result.total_runtime_s,
                            "rmse": metrics["rmse"],
                            "nrmse": metrics["nrmse"],
                            "mean_abs_vis_residual": metrics["mean_abs_vis_residual"],
                            "final_objective": float(result.losses[-1]),
                            "iterations": result.iterations_run,
                            "use_toeplitz": args.use_toeplitz,
                        }
                    )

    if "tv" in methods:
        operator = get_operator(use_toeplitz=args.use_toeplitz)
        target_vis = operator.as_visibility_tensor(vis).detach().cpu().numpy().reshape(-1)
        tv_iterations = iteration_sweep if iteration_sweep is not None else [args.tv_iterations]
        for lambda_tv in lambda_tv_values:
            for iterations in tv_iterations:
                result = solve_smoothed_tv_imaging(
                    operator=operator,
                    target_vis=vis,
                    solver="gd",
                    init="adjoint",
                    iterations=iterations,
                    lambda_tv=lambda_tv,
                    positivity=args.positivity,
                    tv_epsilon=args.tv_epsilon,
                )
                recon = result.image.detach().cpu().numpy()[0, 0]
                pred_vis = result.pred_vis.detach().cpu().numpy().reshape(-1)
                metrics = compute_metrics(recon, target_image, pred_vis, target_vis)
                rows.append(
                    {
                        "method": "tv",
                        "label": f"tv_lambda={lambda_tv:g}_iter={result.iterations_run}",
                        "runtime_s": result.total_runtime_s,
                        "rmse": metrics["rmse"],
                        "nrmse": metrics["nrmse"],
                        "mean_abs_vis_residual": metrics["mean_abs_vis_residual"],
                        "final_objective": float(result.losses[-1]),
                        "iterations": result.iterations_run,
                        "use_toeplitz": args.use_toeplitz,
                    }
                )

    if not rows:
        raise ValueError("No benchmark rows were produced. Check --methods.")

    rows.sort(key=lambda row: (str(row["method"]), float(row["iterations"]), float(row["runtime_s"])))
    top_rows = sorted(rows, key=lambda row: (float(row["rmse"]), float(row["runtime_s"])))
    prefix = ensure_output_prefix(args.vis_npz, args.output_prefix)
    csv_path = prefix.with_suffix(".csv")
    json_path = prefix.with_suffix(".json")
    scatter_path = prefix.parent / f"{prefix.name}_runtime_vs_rmse.png"
    residual_path = prefix.parent / f"{prefix.name}_runtime_vs_vis.png"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "method",
            "label",
            "runtime_s",
            "rmse",
            "nrmse",
            "mean_abs_vis_residual",
            "final_objective",
            "iterations",
            "use_toeplitz",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = {
        "input": {
            "vis_npz": args.vis_npz,
            "template_image": args.template_image,
            "plane_selection": selection,
            "image_shape": list(plane.shape),
            "device": str(device),
            "dtype": args.dtype,
            "use_toeplitz": args.use_toeplitz,
            "positivity": args.positivity,
        },
        "results": rows,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_methods = ["direct_cg", "cs_l1", "wavelet", "tv"]
    method_labels = {
        "direct_cg": "Direct CG",
        "cs_l1": "CS L1",
        "wavelet": "Wavelet",
        "tv": "TV",
    }
    method_colors = {
        "direct_cg": "#005f73",
        "cs_l1": "#ca6702",
        "wavelet": "#0a9396",
        "tv": "#ae2012",
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    for method in plot_methods:
        method_rows = [row for row in rows if str(row["method"]) == method]
        if not method_rows:
            continue
        method_rows.sort(key=lambda row: float(row["runtime_s"]))
        runtimes = np.array([float(row["runtime_s"]) for row in method_rows], dtype=float)
        rmses = np.array([float(row["rmse"]) for row in method_rows], dtype=float)
        iterations = [int(row["iterations"]) for row in method_rows]
        color = method_colors[method]
        ax.plot(runtimes, rmses, marker="o", linewidth=1.8, color=color, label=method_labels[method])
        for x, y, iteration in zip(runtimes, rmses, iterations):
            ax.annotate(str(iteration), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Runtime [s]")
    ax.set_ylabel("Image RMSE")
    ax.set_title("Runtime vs Image Fidelity")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(scatter_path, dpi=180)

    fig, ax = plt.subplots(figsize=(10, 6))
    for method in plot_methods:
        method_rows = [row for row in rows if str(row["method"]) == method]
        if not method_rows:
            continue
        method_rows.sort(key=lambda row: float(row["runtime_s"]))
        runtimes = np.array([float(row["runtime_s"]) for row in method_rows], dtype=float)
        vis_residuals = np.array([float(row["mean_abs_vis_residual"]) for row in method_rows], dtype=float)
        iterations = [int(row["iterations"]) for row in method_rows]
        color = method_colors[method]
        ax.plot(runtimes, vis_residuals, marker="o", linewidth=1.8, color=color, label=method_labels[method])
        for x, y, iteration in zip(runtimes, vis_residuals, iterations):
            ax.annotate(str(iteration), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Runtime [s]")
    ax.set_ylabel("Mean |vis residual|")
    ax.set_yscale("log")
    ax.set_title("Runtime vs Visibility Loss")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(residual_path, dpi=180)

    print(f"Saved benchmark CSV to {csv_path}")
    print(f"Saved benchmark JSON to {json_path}")
    print(f"Saved benchmark plot to {scatter_path}")
    print(f"Saved benchmark plot to {residual_path}")
    print("Top rows by RMSE:")
    for row in top_rows[: min(5, len(top_rows))]:
        print(
            f"  {row['label']}: rmse={float(row['rmse']):.6g}, "
            f"runtime={float(row['runtime_s']):.6g}s, "
            f"mean|vis_res|={float(row['mean_abs_vis_residual']):.6g}"
        )


if __name__ == "__main__":
    main()
