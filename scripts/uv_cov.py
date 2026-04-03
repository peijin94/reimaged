#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radio_utils import (
    SPEED_OF_LIGHT_M_S,
    build_baselines,
    ecef_to_enu,
    enu_to_uvw_lambda,
    parse_array_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot antenna distribution and UV coverage from a CASA-style array config."
    )
    parser.add_argument("config", help="Path to the array configuration file.")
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
        help="Source declination in degrees. Default: observatory latitude from #COFA",
    )
    parser.add_argument(
        "--hour-angle-hour",
        type=float,
        default=0.0,
        help="Snapshot hour angle in hours. Default: 0",
    )
    parser.add_argument(
        "--label-pads",
        action="store_true",
        help="Annotate antenna positions with pad names.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output PNG path. Default: <config stem>_uv_coverage.png",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = parse_array_config(args.config)

    if cfg.coordsys is not None and cfg.coordsys.upper() != "XYZ":
        raise ValueError(f"Expected #coordsys=XYZ, got {cfg.coordsys!r}.")

    lon_deg, lat_deg = cfg.cofa_lon_lat_deg
    enu_m = ecef_to_enu(cfg.xyz_m, lon_deg=lon_deg, lat_deg=lat_deg)
    baselines_m, _pairs = build_baselines(enu_m)

    dec_deg = lat_deg if args.dec_deg is None else args.dec_deg
    wavelength_m = SPEED_OF_LIGHT_M_S / args.freq_hz
    hour_angles_rad = np.array([np.deg2rad(args.hour_angle_hour * 15.0)])
    u_lambda, v_lambda, _w_lambda = enu_to_uvw_lambda(
        baselines_m,
        hour_angles_rad=hour_angles_rad,
        dec_deg=dec_deg,
        wavelength_m=wavelength_m,
    )

    antenna_output = Path(args.output) if args.output else Path(args.config).with_suffix("")
    if args.output is None:
        antenna_output = antenna_output.parent / f"{antenna_output.name}_uv_coverage.png"

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].scatter(enu_m[:, 0], enu_m[:, 1], s=24, color="tab:blue")
    axes[0].set_title("Antenna Distribution")
    axes[0].set_xlabel("East [m]")
    axes[0].set_ylabel("North [m]")
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].grid(True, alpha=0.25)

    if args.label_pads:
        for pad_name, east_m, north_m in zip(cfg.pad_names, enu_m[:, 0], enu_m[:, 1]):
            axes[0].text(east_m, north_m, pad_name, fontsize=6, alpha=0.8)

    axes[1].scatter(u_lambda[:, 0], v_lambda[:, 0], s=5.0, alpha=0.5, color="tab:red")
    axes[1].scatter(-u_lambda[:, 0], -v_lambda[:, 0], s=5.0, alpha=0.5, color="tab:red")
    axes[1].set_title("Snapshot UV Coverage")
    axes[1].set_xlabel("u [wavelengths]")
    axes[1].set_ylabel("v [wavelengths]")
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].grid(True, alpha=0.25)

    observatory = cfg.observatory or "array"
    fig.suptitle(
        (
            f"{observatory} | N={len(cfg.pad_names)} antennas | "
            f"{len(baselines_m)} baselines | f={args.freq_hz / 1e9:.3f} GHz | "
            f"dec={dec_deg:.3f} deg"
        ),
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(antenna_output, dpi=180)

    print(f"Saved plot to {antenna_output}")
    print(f"Observatory: {observatory}")
    print(f"Antennas: {len(cfg.pad_names)}")
    print(f"Baselines: {len(baselines_m)}")
    print(f"Latitude from COFA: {lat_deg:.6f} deg")
    print(f"Declination used: {dec_deg:.6f} deg")
    print(f"Snapshot hour angle: {args.hour_angle_hour:.6f} hr")
    print(f"Wavelength: {wavelength_m:.6f} m")
    print(
        "UV extent [wavelengths]: "
        f"u=[{u_lambda.min():.3f}, {u_lambda.max():.3f}], "
        f"v=[{v_lambda.min():.3f}, {v_lambda.max():.3f}]"
    )


if __name__ == "__main__":
    main()
