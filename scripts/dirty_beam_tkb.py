#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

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
        description="Plot the dirty beam / PSF implied by the sampled snapshot UV coverage."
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
        "--no-hermitian",
        action="store_true",
        help="Do not augment the sampling with mirrored conjugate UV points.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Output prefix for plot and NPZ. Default: <vis_npz stem>_dirty_beam",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    plane, header, _wcs, selection = load_fits_plane(
        args.image,
        hdu_index=args.hdu,
        leading_indices=parse_index_list(args.indices),
    )
    u_lambda, v_lambda, _vis = load_visibility_npz(args.vis_npz)

    if not args.no_hermitian:
        u_lambda, v_lambda, _ = hermitian_augment_uv_vis(u_lambda, v_lambda)

    ktraj = visibility_ktraj_from_uv(u_lambda, v_lambda, header)

    device = resolve_torch_device(args.device)
    image_dtype = getattr(torch, args.dtype)
    module_dtype = torch.float32 if image_dtype == torch.complex64 else torch.float64

    unit_vis = torch.ones((1, 1, len(u_lambda)), dtype=image_dtype, device=device)
    ktraj_tensor = torch.as_tensor(ktraj, dtype=torch.float32, device=device)

    adjoint = tkbn.KbNufftAdjoint(im_size=plane.shape, device=device, dtype=module_dtype)
    psf_tensor = adjoint(unit_vis, ktraj_tensor, norm="ortho")
    psf = psf_tensor.detach().cpu().numpy()[0, 0]
    psf_real = np.real(psf)
    psf_abs = np.abs(psf)

    peak_index = tuple(int(v) for v in np.unravel_index(np.argmax(psf_abs), psf_abs.shape))
    peak_value = float(psf_abs[peak_index])
    psf_real_norm = psf_real if peak_value == 0.0 else psf_real / peak_value
    psf_abs_norm = psf_abs if peak_value == 0.0 else psf_abs / peak_value

    center_y, center_x = psf_abs.shape[0] // 2, psf_abs.shape[1] // 2
    center_line_x = psf_real_norm[center_y, :]
    center_line_y = psf_real_norm[:, center_x]

    prefix = Path(args.output_prefix) if args.output_prefix else Path(args.vis_npz).with_suffix("")
    if args.output_prefix is None:
        prefix = prefix.parent / f"{prefix.name}_dirty_beam"
    npz_path = prefix.parent / f"{prefix.name}.npz"
    png_path = prefix.parent / f"{prefix.name}.png"

    np.savez(
        npz_path,
        psf_real=psf_real,
        psf_abs=psf_abs,
        psf_real_norm=psf_real_norm,
        psf_abs_norm=psf_abs_norm,
        center_line_x=center_line_x,
        center_line_y=center_line_y,
        peak_index=np.array(peak_index, dtype=int),
        plane_selection=np.array(selection, dtype=int),
        hermitian_augmented=not args.no_hermitian,
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    im0 = axes[0, 0].imshow(psf_real_norm, origin="lower", cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[0, 0].set_title("Dirty Beam / PSF (Real, normalized)")
    fig.colorbar(im0, ax=axes[0, 0], pad=0.02)

    im1 = axes[0, 1].imshow(psf_abs_norm, origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0, 1].set_title("|Dirty Beam / PSF| (normalized)")
    fig.colorbar(im1, ax=axes[0, 1], pad=0.02)

    axes[1, 0].plot(center_line_x)
    axes[1, 0].set_title("Central East-West Cut")
    axes[1, 0].set_xlabel("Pixel X")
    axes[1, 0].set_ylabel("Normalized response")
    axes[1, 0].grid(True, alpha=0.25)

    axes[1, 1].plot(center_line_y)
    axes[1, 1].set_title("Central North-South Cut")
    axes[1, 1].set_xlabel("Pixel Y")
    axes[1, 1].set_ylabel("Normalized response")
    axes[1, 1].grid(True, alpha=0.25)

    fig.suptitle(
        f"Dirty beam / PSF | vis={len(u_lambda)} | hermitian={not args.no_hermitian}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)

    print(f"Saved dirty beam data to {npz_path}")
    print(f"Saved dirty beam plot to {png_path}")
    print(f"Selected plane shape: {plane.shape}")
    print(f"Leading-dimension selection: {selection if selection else '(none)'}")
    print(f"Resolved device: {device}")
    print(f"ktraj shape: {ktraj.shape}")
    print(f"Hermitian augmentation: {not args.no_hermitian}")
    print(f"Peak index: {peak_index}")
    print(f"Peak magnitude: {peak_value:.6g}")


if __name__ == "__main__":
    main()
