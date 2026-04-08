#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from operators import SnapshotNufftOperator
from radio_utils import load_fits_plane, load_visibility_npz, parse_index_list, resolve_torch_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Use torchkbnufft adjoint to convert snapshot visibilities back to image space."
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
        help="Output prefix for plot and NPZ. Default: <vis_npz stem>_adjoint",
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
    )
    recon_tensor = operator.adjoint(vis)
    recon = recon_tensor.detach().cpu().numpy()[0, 0]

    recon_real = np.real(recon)
    recon_abs = np.abs(recon)
    denom = np.vdot(recon_real.ravel(), recon_real.ravel()).real
    scale = 1.0 if denom == 0.0 else float(np.vdot(recon_real.ravel(), plane.ravel()).real / denom)
    recon_scaled = recon_real * scale
    residual = plane - recon_scaled

    prefix = Path(args.output_prefix) if args.output_prefix else Path(args.vis_npz).with_suffix("")
    if args.output_prefix is None:
        prefix = prefix.parent / f"{prefix.name}_adjoint"
    npz_path = prefix.parent / f"{prefix.name}.npz"
    png_path = prefix.parent / f"{prefix.name}.png"

    np.savez(
        npz_path,
        recon_real=recon_real,
        recon_abs=recon_abs,
        recon_scaled=recon_scaled,
        residual=residual,
        scale=scale,
        plane_selection=np.array(selection, dtype=int),
        u_lambda=u_lambda,
        v_lambda=v_lambda,
    )

    vmin = float(np.nanpercentile(plane, 1.0))
    vmax = float(np.nanpercentile(plane, 99.5))
    diff_lim = float(np.nanpercentile(np.abs(residual), 99.5))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    im0 = axes[0, 0].imshow(plane, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title("Original Image")
    fig.colorbar(im0, ax=axes[0, 0], pad=0.02)

    im1 = axes[0, 1].imshow(recon_scaled, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title("Adjoint Reconstruction")
    fig.colorbar(im1, ax=axes[0, 1], pad=0.02)

    im2 = axes[1, 0].imshow(recon_abs, origin="lower", cmap="viridis")
    axes[1, 0].set_title("|Adjoint Reconstruction|")
    fig.colorbar(im2, ax=axes[1, 0], pad=0.02)

    im3 = axes[1, 1].imshow(
        residual,
        origin="lower",
        cmap="coolwarm",
        vmin=-diff_lim,
        vmax=diff_lim,
    )
    axes[1, 1].set_title("Residual: original - scaled adjoint")
    fig.colorbar(im3, ax=axes[1, 1], pad=0.02)

    for ax in axes.ravel():
        ax.set_xlabel("Pixel X")
        ax.set_ylabel("Pixel Y")

    fig.suptitle(
        f"torchkbnufft adjoint reconstruction | scale={scale:.6g} | vis={len(vis)}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)

    mse = float(np.mean(np.square(residual)))
    print(f"Saved adjoint reconstruction data to {npz_path}")
    print(f"Saved adjoint reconstruction plot to {png_path}")
    print(f"Selected plane shape: {plane.shape}")
    print(f"Leading-dimension selection: {selection if selection else '(none)'}")
    print(f"Resolved device: {device}")
    print(f"ktraj shape: {tuple(operator.ktraj_tensor.shape)}")
    print(f"Scale factor applied to real adjoint image: {scale:.6g}")
    print(f"Residual RMSE: {np.sqrt(mse):.6g}")


if __name__ == "__main__":
    main()
