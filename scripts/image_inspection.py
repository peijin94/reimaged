#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radio_utils import load_fits_plane, parse_index_list


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open a FITS image and save a 2D plot.")
    parser.add_argument("image", help="Path to the FITS image.")
    parser.add_argument("--hdu", type=int, default=0, help="FITS HDU index to read.")
    parser.add_argument(
        "--indices",
        default=None,
        help="Comma-separated indices for leading dimensions before the final 2 image axes.",
    )
    parser.add_argument("--cmap", default="inferno", help="Matplotlib colormap.")
    parser.add_argument(
        "--percentile",
        type=float,
        default=99.5,
        help="Upper percentile for display scaling. Default: 99.5",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output PNG path. Default: <image stem>_inspection.png",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    plane, header, wcs, selection = load_fits_plane(
        args.image,
        hdu_index=args.hdu,
        leading_indices=parse_index_list(args.indices),
    )

    finite = np.isfinite(plane)
    if not np.any(finite):
        raise ValueError("Selected image plane has no finite values.")

    vmin = float(np.nanmin(plane))
    vmax = float(np.nanpercentile(plane, args.percentile))
    output_path = Path(args.output) if args.output else Path(args.image).with_suffix("")
    if args.output is None:
        output_path = output_path.parent / f"{output_path.name}_inspection.png"

    if wcs is not None:
        fig, ax = plt.subplots(figsize=(8, 7), subplot_kw={"projection": wcs})
        ax.set_xlabel("Right Ascension")
        ax.set_ylabel("Declination")
    else:
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.set_xlabel("Pixel X")
        ax.set_ylabel("Pixel Y")

    image = ax.imshow(
        plane,
        origin="lower",
        cmap=args.cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label(header.get("BUNIT", "Intensity"))

    title_bits = [Path(args.image).name, f"shape={plane.shape}"]
    if selection:
        title_bits.append(f"indices={selection}")
    ax.set_title(" | ".join(title_bits))

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)

    print(f"Saved plot to {output_path}")
    print(f"Selected plane shape: {plane.shape}")
    print(f"Leading-dimension selection: {selection if selection else '(none)'}")
    print(f"Data range: min={np.nanmin(plane):.6g}, max={np.nanmax(plane):.6g}")


if __name__ == "__main__":
    main()
