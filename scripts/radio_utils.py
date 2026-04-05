from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


SPEED_OF_LIGHT_M_S = 299_792_458.0
DEFAULT_IMAGE_PAD_FACTOR = 1.6


@dataclass
class ArrayConfig:
    metadata: dict[str, str]
    xyz_m: np.ndarray
    diam_m: np.ndarray
    pad_names: list[str]

    @property
    def observatory(self) -> str | None:
        return self.metadata.get("observatory")

    @property
    def coordsys(self) -> str | None:
        return self.metadata.get("coordsys")

    @property
    def cofa_lon_lat_deg(self) -> tuple[float, float]:
        value = self.metadata.get("COFA")
        if value is None:
            raise ValueError("Missing #COFA metadata in config file.")
        lon_deg, lat_deg = (float(part.strip()) for part in value.split(",")[:2])
        return lon_deg, lat_deg


def parse_array_config(path: str | Path) -> ArrayConfig:
    metadata: dict[str, str] = {}
    rows: list[tuple[float, float, float, float, str]] = []

    with Path(path).open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                key_value = line[1:].split("=", maxsplit=1)
                if len(key_value) == 2:
                    key, value = key_value
                    metadata[key.strip()] = value.strip()
                continue

            parts = line.split()
            if len(parts) < 5:
                raise ValueError(f"Expected at least 5 columns in config row: {line}")

            x_m, y_m, z_m = (float(part) for part in parts[:3])
            diam_m = float(parts[3])
            pad_name = parts[4]
            rows.append((x_m, y_m, z_m, diam_m, pad_name))

    if not rows:
        raise ValueError(f"No antenna rows found in {path}.")

    xyz_m = np.array([[row[0], row[1], row[2]] for row in rows], dtype=float)
    diam_m = np.array([row[3] for row in rows], dtype=float)
    pad_names = [row[4] for row in rows]
    return ArrayConfig(metadata=metadata, xyz_m=xyz_m, diam_m=diam_m, pad_names=pad_names)


def ecef_to_enu(
    xyz_m: np.ndarray,
    lon_deg: float,
    lat_deg: float,
    origin_xyz_m: np.ndarray | None = None,
) -> np.ndarray:
    if xyz_m.ndim != 2 or xyz_m.shape[1] != 3:
        raise ValueError("xyz_m must have shape (nant, 3).")

    lon_rad = np.deg2rad(lon_deg)
    lat_rad = np.deg2rad(lat_deg)

    sin_lon, cos_lon = np.sin(lon_rad), np.cos(lon_rad)
    sin_lat, cos_lat = np.sin(lat_rad), np.cos(lat_rad)

    rotation = np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=float,
    )

    if origin_xyz_m is None:
        origin_xyz_m = np.mean(xyz_m, axis=0)

    centered_xyz_m = xyz_m - origin_xyz_m[None, :]
    return centered_xyz_m @ rotation.T


def build_baselines(positions_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nant = positions_m.shape[0]
    first, second = np.triu_indices(nant, k=1)
    baselines_m = positions_m[second] - positions_m[first]
    pairs = np.stack([first, second], axis=1)
    return baselines_m, pairs


def enu_to_uvw_lambda(
    baselines_enu_m: np.ndarray,
    hour_angles_rad: np.ndarray,
    dec_deg: float,
    wavelength_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if wavelength_m <= 0:
        raise ValueError("wavelength_m must be positive.")

    hour_angles_rad = np.atleast_1d(np.asarray(hour_angles_rad, dtype=float))
    dec_rad = np.deg2rad(dec_deg)

    east = baselines_enu_m[:, 0][:, None]
    north = baselines_enu_m[:, 1][:, None]
    up = baselines_enu_m[:, 2][:, None]

    sin_h = np.sin(hour_angles_rad)[None, :]
    cos_h = np.cos(hour_angles_rad)[None, :]
    sin_dec = np.sin(dec_rad)
    cos_dec = np.cos(dec_rad)

    u_m = sin_h * east + cos_h * north
    v_m = -sin_dec * cos_h * east + sin_dec * sin_h * north + cos_dec * up
    w_m = cos_dec * cos_h * east - cos_dec * sin_h * north + sin_dec * up

    return u_m / wavelength_m, v_m / wavelength_m, w_m / wavelength_m


def load_fits_plane(
    path: str | Path,
    hdu_index: int = 0,
    leading_indices: Iterable[int] | None = None,
    pad_factor: float = DEFAULT_IMAGE_PAD_FACTOR,
) -> tuple[np.ndarray, fits.Header, WCS | None, tuple[int, ...]]:
    with fits.open(path) as hdul:
        hdu = hdul[hdu_index]
        if hdu.data is None:
            raise ValueError(f"HDU {hdu_index} in {path} has no image data.")

        data = np.asarray(hdu.data)
        header = hdu.header.copy()

    if data.ndim < 2:
        raise ValueError(f"Expected at least 2 dimensions in FITS image, got {data.ndim}.")

    n_leading = data.ndim - 2
    if leading_indices is None:
        selection = (0,) * n_leading
    else:
        selection = tuple(int(index) for index in leading_indices)
        if len(selection) != n_leading:
            raise ValueError(
                f"Expected {n_leading} leading indices for data shape {data.shape}, got {selection}."
            )

    plane = data[selection] if selection else data
    if plane.ndim != 2:
        raise ValueError(f"Selected plane must be 2D, got shape {plane.shape}.")

    plane, header = zero_pad_plane_and_header(plane, header, pad_factor=pad_factor)
    plane = sanitize_image_plane(plane)

    try:
        wcs = WCS(header).celestial
    except Exception:
        wcs = None

    return np.asarray(plane), header, wcs, selection


def zero_pad_plane_and_header(
    plane: np.ndarray,
    header: fits.Header,
    pad_factor: float = DEFAULT_IMAGE_PAD_FACTOR,
) -> tuple[np.ndarray, fits.Header]:
    if pad_factor < 1.0:
        raise ValueError(f"pad_factor must be >= 1.0, got {pad_factor}.")

    ny, nx = plane.shape
    target_ny = max(ny, int(round(ny * pad_factor)))
    target_nx = max(nx, int(round(nx * pad_factor)))

    pad_y_total = target_ny - ny
    pad_x_total = target_nx - nx

    pad_y_before = pad_y_total // 2
    pad_y_after = pad_y_total - pad_y_before
    pad_x_before = pad_x_total // 2
    pad_x_after = pad_x_total - pad_x_before

    if pad_y_total == 0 and pad_x_total == 0:
        return np.asarray(plane), header

    padded_plane = np.pad(
        np.asarray(plane),
        ((pad_y_before, pad_y_after), (pad_x_before, pad_x_after)),
        mode="constant",
        constant_values=0.0,
    )

    padded_header = header.copy()
    padded_header["NAXIS1"] = padded_plane.shape[1]
    padded_header["NAXIS2"] = padded_plane.shape[0]
    if "CRPIX1" in padded_header:
        padded_header["CRPIX1"] = float(padded_header["CRPIX1"]) + pad_x_before
    if "CRPIX2" in padded_header:
        padded_header["CRPIX2"] = float(padded_header["CRPIX2"]) + pad_y_before

    return padded_plane, padded_header


def sanitize_image_plane(plane: np.ndarray) -> np.ndarray:
    sanitized = np.array(plane, copy=True)
    bad_mask = ~np.isfinite(sanitized)
    bad_mask |= sanitized < 0
    sanitized[bad_mask] = 0.0
    return sanitized


def parse_index_list(text: str | None) -> tuple[int, ...] | None:
    if text is None or text.strip() == "":
        return None
    return tuple(int(part.strip()) for part in text.split(","))


def signed_pixel_scales_rad(header: fits.Header) -> tuple[float, float]:
    if "CDELT1" not in header or "CDELT2" not in header:
        raise ValueError("FITS header must contain CDELT1/CDELT2 for pixel scale conversion.")
    dx_rad = np.deg2rad(float(header["CDELT1"]))
    dy_rad = np.deg2rad(float(header["CDELT2"]))
    return dx_rad, dy_rad


def visibility_ktraj_from_uv(
    u_lambda: np.ndarray,
    v_lambda: np.ndarray,
    header: fits.Header,
) -> np.ndarray:
    dx_rad, dy_rad = signed_pixel_scales_rad(header)
    omega_y = 2.0 * np.pi * v_lambda * dy_rad
    omega_x = 2.0 * np.pi * u_lambda * dx_rad
    return np.vstack([omega_y, omega_x]).astype(np.float32, copy=False)


def load_visibility_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as vis_npz:
        u_lambda = np.asarray(vis_npz["u_lambda"])
        v_lambda = np.asarray(vis_npz["v_lambda"])
        vis = np.asarray(vis_npz["vis_real"]) + 1j * np.asarray(vis_npz["vis_imag"])
    return u_lambda, v_lambda, vis


def hermitian_augment_uv_vis(
    u_lambda: np.ndarray,
    v_lambda: np.ndarray,
    vis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    u_aug = np.concatenate([u_lambda, -u_lambda])
    v_aug = np.concatenate([v_lambda, -v_lambda])
    if vis is None:
        return u_aug, v_aug, None
    vis_aug = np.concatenate([vis, np.conjugate(vis)])
    return u_aug, v_aug, vis_aug


def resolve_torch_device(device_arg: str):
    import torch

    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)
