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
    SPEED_OF_LIGHT_M_S,
    build_baselines,
    ecef_to_enu,
    enu_to_uvw_lambda,
    load_fits_plane,
    parse_array_config,
    parse_index_list,
    resolve_torch_device,
    visibility_ktraj_from_uv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sample a FITS image at baseline-derived UV coordinates with torchkbnufft."
    )
    parser.add_argument("image", help="Path to the FITS image.")
    parser.add_argument("config", help="Path to the array configuration file.")
    parser.add_argument("--hdu", type=int, default=0, help="FITS HDU index to read.")
    parser.add_argument(
        "--indices",
        default=None,
        help="Comma-separated indices for leading FITS dimensions before the final 2 image axes.",
    )
    parser.add_argument(
        "--freq-hz",
        type=float,
        default=4.0e9,
        help="Observing frequency in Hz. Default: 4e9",
    )
    parser.add_argument(
        "--dec-deg",
        type=float,
        default=None,
        help="Source declination in degrees. Default: CRVAL2 from the FITS header when present.",
    )
    parser.add_argument(
        "--hour-angle-hour",
        type=float,
        default=0.0,
        help="Snapshot hour angle in hours. Default: 0",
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
        help="Output prefix for plot and NPZ. Default: <image stem>_<config stem>_tkb",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    plane, header, _wcs, selection = load_fits_plane(
        args.image,
        hdu_index=args.hdu,
        leading_indices=parse_index_list(args.indices),
    )
    cfg = parse_array_config(args.config)
    lon_deg, lat_deg = cfg.cofa_lon_lat_deg

    if cfg.coordsys is not None and cfg.coordsys.upper() != "XYZ":
        raise ValueError(f"Expected #coordsys=XYZ, got {cfg.coordsys!r}.")

    dec_deg = args.dec_deg
    if dec_deg is None:
        if "CRVAL2" not in header:
            raise ValueError("Missing --dec-deg and FITS header has no CRVAL2.")
        dec_deg = float(header["CRVAL2"])

    enu_m = ecef_to_enu(cfg.xyz_m, lon_deg=lon_deg, lat_deg=lat_deg)
    baselines_m, pairs = build_baselines(enu_m)
    wavelength_m = SPEED_OF_LIGHT_M_S / args.freq_hz
    hour_angles_rad = np.array([np.deg2rad(args.hour_angle_hour * 15.0)])
    u_lambda, v_lambda, w_lambda = enu_to_uvw_lambda(
        baselines_m,
        hour_angles_rad=hour_angles_rad,
        dec_deg=dec_deg,
        wavelength_m=wavelength_m,
    )

    ktraj = visibility_ktraj_from_uv(u_lambda.ravel(), v_lambda.ravel(), header)

    device = resolve_torch_device(args.device)
    image_dtype = getattr(torch, args.dtype)
    module_dtype = torch.float32 if image_dtype == torch.complex64 else torch.float64
    plane_native = np.array(plane, dtype=np.float32 if module_dtype == torch.float32 else np.float64, copy=True)
    image_tensor = (
        torch.as_tensor(plane_native, dtype=module_dtype, device=device)
        .to(image_dtype)[None, None, :, :]
    )
    ktraj_tensor = torch.as_tensor(ktraj, dtype=torch.float32, device=device)
    nufft = tkbn.KbNufft(im_size=plane.shape, device=device, dtype=module_dtype)
    vis_tensor = nufft(image_tensor, ktraj_tensor, norm="ortho")
    vis = vis_tensor.detach().cpu().numpy().reshape(-1)

    prefix = Path(args.output_prefix) if args.output_prefix else (
        Path(args.image).with_suffix("").parent
        / f"{Path(args.image).with_suffix('').name}_{Path(args.config).with_suffix('').name}_tkb"
    )
    npz_path = prefix.parent / f"{prefix.name}.npz"
    png_path = prefix.parent / f"{prefix.name}.png"

    np.savez(
        npz_path,
        u_lambda=u_lambda.ravel(),
        v_lambda=v_lambda.ravel(),
        w_lambda=w_lambda.ravel(),
        vis_real=np.real(vis),
        vis_imag=np.imag(vis),
        vis_abs=np.abs(vis),
        hour_angles_rad=np.full(len(baselines_m), hour_angles_rad[0]),
        antenna_pairs=pairs,
        plane_selection=np.array(selection, dtype=int),
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(plane, origin="lower", cmap="inferno")
    axes[0].set_title("Input Image Plane")
    axes[0].set_xlabel("Pixel X")
    axes[0].set_ylabel("Pixel Y")

    scatter = axes[1].scatter(
        u_lambda.ravel(),
        v_lambda.ravel(),
        c=np.abs(vis),
        s=3.0,
        cmap="viridis",
        alpha=0.8,
    )
    axes[1].set_title("Sampled Visibilities")
    axes[1].set_xlabel("u [wavelengths]")
    axes[1].set_ylabel("v [wavelengths]")
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].grid(True, alpha=0.25)
    colorbar = fig.colorbar(scatter, ax=axes[1], pad=0.02)
    colorbar.set_label("|V(u, v)|")

    fig.suptitle(
        (
            f"torchkbnufft | f={args.freq_hz / 1e9:.3f} GHz | "
            f"dec={dec_deg:.3f} deg | snapshot HA={args.hour_angle_hour:.3f} hr | "
            f"samples={len(vis)}"
        ),
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)

    print(f"Saved visibility data to {npz_path}")
    print(f"Saved diagnostic plot to {png_path}")
    print(f"Selected plane shape: {plane.shape}")
    print(f"Leading-dimension selection: {selection if selection else '(none)'}")
    print(f"Antennas: {len(cfg.pad_names)}")
    print(f"Baselines: {len(baselines_m)}")
    print(f"Snapshot hour angle: {args.hour_angle_hour:.6f} hr")
    print(f"Declination used: {dec_deg:.6f} deg")
    print(f"Latitude from COFA: {lat_deg:.6f} deg")
    print(f"Resolved device: {device}")
    print(f"ktraj shape: {ktraj.shape}")
    print(
        f"omega range: [{ktraj.min():.6f}, {ktraj.max():.6f}] rad/voxel "
        "(torchkbnufft expects roughly [-pi, pi])"
    )


if __name__ == "__main__":
    main()
