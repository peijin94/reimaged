# Reimaged Snapshot NUFFT Workflow

This repository contains a compact snapshot radio-imaging workflow built around:

- a CASA-style array configuration file in Earth-centered Earth-fixed `XYZ` coordinates
- a FITS image cube used as the sky brightness model
- `torchkbnufft` for forward sampling and adjoint / iterative image reconstruction

The current implementation assumes **snapshot imaging everywhere**. There is **no time synthesis** in the UV coverage, visibility generation, PSF, or reconstruction scripts.

The FITS image plane is also **zero-padded by default before downstream processing**:

- default pad factor: `1.6`
- example: `1000 x 1000 -> 1600 x 1600`
- for the provided file: `2048 x 2048 -> 3277 x 3277`

## Repository Contents

- `fasr-a_random_spiral_hybrid_120.cfg`
  - Array configuration file.
  - Header metadata includes `#COFA` and `#coordsys=XYZ`.
  - Antenna rows are interpreted as `x y z diam pad`.
- `solar_disk_model_20201126.4GHz.fits`
  - Input FITS image cube.
  - The provided file contains a `(1, 1, 2048, 2048)` image with celestial WCS.
- `scripts/radio_utils.py`
  - Shared parsing, coordinate conversion, baseline generation, FITS-plane extraction, UV-to-`ktraj` conversion, and visibility file helpers.
- `scripts/image_inspection.py`
  - FITS inspection and plotting.
- `scripts/uv_cov.py`
  - Antenna layout and snapshot UV coverage plotting.
- `scripts/image_to_visibility_tkb.py`
  - Forward NUFFT: image to snapshot visibilities.
- `scripts/visibility_to_image_tkb.py`
  - Adjoint NUFFT: visibilities to dirty-image style reconstruction.
- `scripts/dirty_beam_tkb.py`
  - Dirty beam / PSF visualization from the sampled UV coverage.
- `scripts/iterative_inversion_tkb.py`
  - Iterative inversion using the forward and adjoint NUFFT pair.

## Environment

All testing and plotting have been run in:

```bash
conda activate lwa
```

Expected Python packages:

- `numpy`
- `matplotlib`
- `astropy`
- `torch`
- `torchkbnufft`

If you prefer not to activate the shell environment manually, every command below can be run as:

```bash
conda run -n lwa python ...
```

## Core Assumptions

- Snapshot only.
  - A single hour angle is used via `--hour-angle-hour`.
  - No Earth-rotation synthesis is performed.
- The array config is ECEF `XYZ`.
  - The scripts require `#coordsys=XYZ`.
- The array reference longitude and latitude come from `#COFA`.
- The input FITS plane is treated as the image on which the NUFFT acts.
- After FITS-plane extraction, the image is zero-padded by a factor of `1.6` in each axis before all downstream processing.
- Padding is centered.
  - zeros are added symmetrically, up to one-pixel imbalance when needed by odd target sizes
- The FITS header is updated after padding.
  - `NAXIS1` and `NAXIS2` are changed to the padded shape
  - `CRPIX1` and `CRPIX2` are shifted so celestial WCS stays aligned with the original image content
- Pixel-to-trajectory mapping is derived from the FITS angular pixel size:
  - `omega_x = 2 * pi * u * CDELT1_rad`
  - `omega_y = 2 * pi * v * CDELT2_rad`
- `torchkbnufft` expects trajectory coordinates in radians per voxel, typically in a range roughly comparable to `[-pi, pi]`.
- The forward and adjoint operators are used with `norm="ortho"`.

## Coordinate Flow

The geometric path used by the scripts is:

1. Read ECEF antenna coordinates from the `.cfg` file.
2. Convert ECEF to local ENU using `#COFA`.
3. Form all unique baselines from the antenna locations.
4. Convert ENU baselines to snapshot `u,v,w` coordinates in wavelengths for the requested declination and hour angle.
5. Convert `u,v` in wavelengths into `torchkbnufft` `ktraj` coordinates using the FITS image pixel scale.

The helper functions for this live in `scripts/radio_utils.py`.

The padding is applied in `load_fits_plane(...)`, so every FITS-driven script inherits the same padded geometry automatically.

## Data Products and File Formats

### Forward visibility NPZ

Produced by `scripts/image_to_visibility_tkb.py`.

Stored fields:

- `u_lambda`
- `v_lambda`
- `w_lambda`
- `vis_real`
- `vis_imag`
- `vis_abs`
- `hour_angles_rad`
- `antenna_pairs`
- `plane_selection`

### Adjoint reconstruction NPZ

Produced by `scripts/visibility_to_image_tkb.py`.

Stored fields:

- `recon_real`
- `recon_abs`
- `recon_scaled`
- `residual`
- `scale`
- `plane_selection`
- `u_lambda`
- `v_lambda`

### Dirty beam / PSF NPZ

Produced by `scripts/dirty_beam_tkb.py`.

Stored fields:

- `psf_real`
- `psf_abs`
- `psf_real_norm`
- `psf_abs_norm`
- `center_line_x`
- `center_line_y`
- `peak_index`
- `plane_selection`
- `hermitian_augmented`

### Iterative reconstruction NPZ

Produced by `scripts/iterative_inversion_tkb.py`.

Stored fields:

- `recon_real`
- `recon_abs`
- `recon_scaled`
- `residual`
- `losses`
- `loss_changes`
- `iteration_times_s`
- `cumulative_times_s`
- `total_runtime_s`
- `step_size`
- `estimated_lipschitz`
- `scale`
- `plane_selection`
- `hermitian_augmented`

## Scripts

### 1. Inspect the FITS image

```bash
python scripts/image_inspection.py solar_disk_model_20201126.4GHz.fits
```

Purpose:

- loads one 2D plane from the FITS image
- applies the default zero-padding step
- uses celestial WCS axes when available
- writes a PNG inspection image

Key options:

- `--hdu`
- `--indices`
- `--cmap`
- `--percentile`
- `--output`

Default output:

- `solar_disk_model_20201126.4GHz_inspection.png`

### 2. Plot antenna layout and snapshot UV coverage

```bash
python scripts/uv_cov.py fasr-a_random_spiral_hybrid_120.cfg
```

Purpose:

- parses the array config
- converts antenna positions to local ENU
- plots antenna distribution
- plots snapshot UV coverage for one hour angle

Key options:

- `--freq-hz`
- `--dec-deg`
- `--hour-angle-hour`
- `--label-pads`
- `--output`

Default output:

- `fasr-a_random_spiral_hybrid_120_uv_coverage.png`

Important note:

- the UV panel includes both sampled points and their mirrored `(-u, -v)` counterparts for visualization

### 3. Forward NUFFT: image to snapshot visibilities

```bash
python scripts/image_to_visibility_tkb.py \
  solar_disk_model_20201126.4GHz.fits \
  fasr-a_random_spiral_hybrid_120.cfg
```

Purpose:

- reads a FITS image plane
- zero-pads the image plane before NUFFT evaluation
- computes snapshot baselines and UV coordinates
- converts UV points to `torchkbnufft` trajectory coordinates
- samples the image with `KbNufft`

Key options:

- `--hdu`
- `--indices`
- `--freq-hz`
- `--dec-deg`
- `--hour-angle-hour`
- `--device`
- `--dtype`
- `--output-prefix`

Default outputs:

- `solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.npz`
- `solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.png`

### 4. Adjoint NUFFT: visibilities back to image space

```bash
python scripts/visibility_to_image_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.npz \
  solar_disk_model_20201126.4GHz.fits
```

Purpose:

- reads saved visibilities
- reloads the same padded FITS image geometry
- rebuilds `ktraj`
- applies `KbNufftAdjoint`
- plots the original image, the adjoint image, its magnitude, and the residual

Key options:

- `--hdu`
- `--indices`
- `--device`
- `--dtype`
- `--output-prefix`

Default outputs:

- `solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_adjoint.npz`
- `solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_adjoint.png`

Important note:

- this is an adjoint reconstruction, not a true inverse and not a deconvolved image

### 5. Plot the dirty beam / PSF

```bash
python scripts/dirty_beam_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.npz \
  solar_disk_model_20201126.4GHz.fits
```

Purpose:

- uses unit visibilities on the sampled UV coordinates
- reloads the same padded FITS image geometry
- applies `KbNufftAdjoint`
- plots the normalized real PSF, normalized magnitude PSF, and central cuts

Key options:

- `--hdu`
- `--indices`
- `--device`
- `--dtype`
- `--no-hermitian`
- `--output-prefix`

Default outputs:

- `solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_dirty_beam.npz`
- `solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_dirty_beam.png`

Important note:

- Hermitian augmentation is enabled by default for the PSF script
- this mirrors UV samples and uses conjugate symmetry appropriate for a real image model

### 6. Iterative inversion using the forward + adjoint pair

```bash
python scripts/iterative_inversion_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.npz \
  solar_disk_model_20201126.4GHz.fits
```

Purpose:

- solves a basic least-squares imaging problem with repeated forward and adjoint evaluations
- runs on the padded FITS image grid
- uses Landweber-style gradient descent
- estimates a stable step size from a power iteration when `--step-size` is not provided
- tracks benchmark timing and per-iteration loss change

Key options:

- `--hdu`
- `--indices`
- `--iterations`
- `--step-size`
- `--power-iters`
- `--step-scale`
- `--init`
- `--no-enforce-real`
- `--no-hermitian`
- `--device`
- `--dtype`
- `--output-prefix`

Default outputs:

- `solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_iterative.npz`
- `solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_iterative.png`

Plot contents:

- original image
- iterative reconstruction
- residual image
- log-scale plot of `|loss_k - loss_{k-1}|`

Benchmark fields:

- `iteration_times_s`
- `cumulative_times_s`
- `total_runtime_s`

Plot timing annotation:

- the lower-right panel uses iteration number on the bottom axis
- the top axis shows cumulative elapsed time in seconds

## Example End-to-End Run

```bash
conda activate lwa

python scripts/image_inspection.py solar_disk_model_20201126.4GHz.fits

python scripts/uv_cov.py fasr-a_random_spiral_hybrid_120.cfg

python scripts/image_to_visibility_tkb.py \
  solar_disk_model_20201126.4GHz.fits \
  fasr-a_random_spiral_hybrid_120.cfg

python scripts/visibility_to_image_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.npz \
  solar_disk_model_20201126.4GHz.fits

python scripts/dirty_beam_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.npz \
  solar_disk_model_20201126.4GHz.fits

python scripts/iterative_inversion_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.npz \
  solar_disk_model_20201126.4GHz.fits \
  --iterations 6 --power-iters 3
```

## Tested Results in This Workspace

These values were obtained from the provided data files in the `lwa` environment.

FITS inspection:

- selected plane shape after padding: `(3277, 3277)`
- leading-dimension selection: `(0, 0)`
- data range: `min=-0.154187`, `max=43.0118`

Snapshot UV coverage at default settings:

- observatory: `FASR`
- antennas: `120`
- baselines: `7140`
- declination used: `39.584610 deg`
- snapshot hour angle: `0.0 hr`
- wavelength at `4 GHz`: `0.074948 m`

Forward NUFFT:

- antennas: `120`
- baselines: `7140`
- `ktraj` shape: `(2, 7140)`
- omega range: `[-2.192246, 1.799731] rad/voxel`
- padded image shape: `(3277, 3277)`

Adjoint reconstruction:

- scale factor: `0.317317`
- residual RMSE: `0.122572`

Dirty beam / PSF:

- Hermitian augmentation: `True`
- `ktraj` shape: `(2, 14280)`
- peak index: `(1638, 1638)`
- peak magnitude: `2.17882`

Iterative inversion example with `--iterations 6 --power-iters 3`:

- Hermitian augmentation: `True`
- initialization: `adjoint`
- step size: `0.128068`
- estimated Lipschitz constant: `7.0275`
- total runtime: `9.90679 s`
- average iteration time: `1.65113 s`
- residual RMSE: `0.0961051`
- initial loss: `1200.04`
- final loss: `0.251053`
- initial loss change: `1168.76`
- final loss change: `0.168164`

## Known Limitations

- Snapshot imaging only.
- No time synthesis.
- No density compensation.
- No primary beam model.
- No `w`-term correction in the imaging operator.
- No deconvolution such as CLEAN.
- No regularization beyond simple real-valued projection in the iterative solver.
- The current iterative method is a basic gradient method, not a production-grade imaging solver.

## External References

- `torchkbnufft` basic documentation:
  - <https://torchkbnufft.readthedocs.io/en/stable/basic.html>
- `KbNufftAdjoint` documentation:
  - <https://torchkbnufft.readthedocs.io/en/stable/generated/torchkbnufft.KbNufftAdjoint.html>
- Referenced configuration-related repository:
  - <https://github.com/ovro-eovsa/fasr-array-config-simul>

## Next Extensions

- add density compensation for better dirty-image behavior
- add PSF-aware deconvolution
- add regularized iterative solvers
- add `w`-term handling
- add export to a more standard visibility table format
