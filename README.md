# Reimaged

This repository is a snapshot radio-imaging sandbox built around `torchkbnufft`.

Current implemented scope:

- snapshot-only forward imaging from a FITS sky image to irregular visibilities
- adjoint dirty-image reconstruction
- dirty beam / PSF generation
- least-squares direct minimization
- image-domain $L_1$ sparse imaging
- Haar-wavelet sparse imaging
- smoothed-TV imaging
- optional Toeplitz-accelerated normal-operator evaluations
- benchmarking scripts for runtime and fidelity comparisons

This is still a **2D snapshot imaging** framework. It does **not** yet include:

- time synthesis
- wide-field $w$-term correction
- primary beam modeling
- multi-frequency imaging
- full ADMM / primal-dual mixed-prior solvers

## 1. Repository Layout

- `fasr-a_random_spiral_hybrid_120.cfg`
  - CASA-style array configuration in ECEF `XYZ`.
- `solar_disk_model_20201126.4GHz.fits`
  - source FITS model image
  - ignored by git
- `scripts/radio_utils.py`
  - FITS-plane loading, padding, sanitization, array parsing, baseline geometry, UV conversion, device resolution
- `operators.py`
  - shared snapshot NUFFT operator class
- `regularizers.py`
  - soft thresholding, positivity thresholding, Haar-wavelet transforms, wavelet penalties
- `solvers.py`
  - direct minimization, $L_1$ CS, wavelet CS, smoothed-TV solvers
- `scripts/image_to_visibility_tkb.py`
  - image $\to$ visibilities
- `scripts/visibility_to_image_tkb.py`
  - visibilities $\to$ adjoint image
- `scripts/dirty_beam_tkb.py`
  - dirty beam / PSF
- `scripts/iterative_inversion_tkb.py`
  - baseline iterative least-squares inversion
- `scripts/direct_minimization_tkb.py`
  - weighted direct minimization
- `scripts/cs_imaging_tkb.py`
  - compressed-sensing imaging with image-domain $L_1$ or Haar-wavelet sparsity
- `scripts/tv_imaging_tkb.py`
  - smoothed-TV imaging
- `scripts/reimaged.py`
  - experimental autograd image optimization path
- `benchmark/run_reconstruction_benchmarks.py`
  - method/runtime/fidelity comparison harness
- `docs/iter.md`
  - details on the earlier iterative least-squares solver
- `docs/reimaged.md`
  - details on the experimental autograd reconstruction path
- `docs/compress_sensing.md`
  - current compressed-sensing and regularized-imaging details

## 2. Environment

Testing has been done in:

```bash
conda activate lwa
```

Equivalent command form:

```bash
conda run -n lwa python ...
```

Required packages in the current code path:

- `numpy`
- `matplotlib`
- `astropy`
- `torch`
- `torchkbnufft`

No external wavelet package is required. The repo currently uses an internal orthonormal Haar implementation.

## 3. Geometry and Data Conventions

### 3.1 Snapshot-only convention

All scripts assume a single hour angle. There is no time synthesis.

### 3.2 FITS preprocessing

After loading the selected FITS plane:

- the image is zero-padded by a factor of `1.6`
- the padding is centered
- `CRPIX1/2` are shifted consistently
- all non-finite and negative pixels are set to zero

For the provided file:

$$
2048 \times 2048 \;\rightarrow\; 3277 \times 3277
$$

### 3.3 Coordinate flow

The geometric path is:

1. read antenna ECEF coordinates from the `.cfg`
2. convert ECEF $\to$ ENU using `#COFA`
3. form all baselines
4. convert baselines to snapshot $u,v,w$ in wavelengths
5. map $u,v$ to NUFFT trajectory coordinates

The UV-to-trajectory mapping is:

$$
\omega_x = 2\pi u \,\Delta x
$$

$$
\omega_y = 2\pi v \,\Delta y
$$

with:

- $\Delta x =$ FITS `CDELT1` in radians per pixel
- $\Delta y =$ FITS `CDELT2` in radians per pixel

The stored `ktraj` convention is:

$$
\mathrm{ktraj} =
\begin{bmatrix}
\omega_y \\
\omega_x
\end{bmatrix}
$$

## 4. Implemented Operator Layer

The central abstraction is [operators.py](./operators.py).

The shared operator class is:

$$
A : x \mapsto y
$$

with:

- `forward(x)` for $Ax$
- `adjoint(y)` for $A^H y$
- `normal(x)` for $A^H W^H W A x$
- `rhs(y)` for $A^H W^H W y$
- `data_residual(x, y)` for $Ax - y$

### 4.1 Hermitian augmentation

When enabled:

$$
(u, v, y) \mapsto \left[(u, v, y),\, (-u, -v, \overline{y})\right]
$$

This is handled centrally by the operator constructor, not reimplemented in each solver.

### 4.2 Weights

The operator accepts a real diagonal residual-weight vector.

The weighted data-fidelity term is:

$$
f(x) = \frac12 \left\| W(Ax-y) \right\|_2^2
$$

and the corresponding gradient term is:

$$
\nabla f(x) = A^H W^H W (Ax-y)
$$

### 4.3 Toeplitz acceleration

When `use_toeplitz=True`, the operator precomputes a Toeplitz kernel using `torchkbnufft.calc_toeplitz_kernel` and evaluates:

$$
A^H W^H W A x \approx T x
$$

with `torchkbnufft.ToepNufft`.

The canonical forward and adjoint definitions remain explicit. Toeplitz is only an acceleration path for repeated normal-operator evaluations.

## 5. Implemented Solvers

### 5.1 Adjoint image

Implemented in [visibility_to_image_tkb.py](./scripts/visibility_to_image_tkb.py).

This computes:

$$
x_{\mathrm{dirty}} = \Re(A^H y)
$$

It is a dirty image, not a deconvolved inverse.

### 5.2 Direct minimization

Implemented in [direct_minimization_tkb.py](./scripts/direct_minimization_tkb.py).

Current objective:

$$
\min_x \frac12 \left\| W(Ax-y) \right\|_2^2 + \frac{\lambda_2}{2}\|x\|_2^2
$$

Implemented modes:

- gradient descent
- conjugate gradient on the normal equations
- Adam

The CG path is currently the strongest least-squares baseline.

### 5.3 Image-domain $L_1$ sparse imaging

Implemented in [cs_imaging_tkb.py](./scripts/cs_imaging_tkb.py) with `--prior l1`.

Objective:

$$
\min_x \frac12 \left\| W(Ax-y) \right\|_2^2 + \lambda_1 \|x\|_1
$$

with optional positivity:

$$
x \ge 0
$$

Implemented modes:

- ISTA
- FISTA

### 5.4 Haar-wavelet sparse imaging

Implemented in [cs_imaging_tkb.py](./scripts/cs_imaging_tkb.py) with `--prior wavelet`.

Current internal wavelet:

- orthonormal Haar
- built in to `regularizers.py`
- multi-level support

Current objective:

$$
\min_x \frac12 \left\| W(Ax-y) \right\|_2^2 + \lambda_w \|\Psi_{\mathrm{detail}} x\|_1
$$

where:

- $\Psi_{\mathrm{detail}}$ means Haar-detail coefficients only
- the approximation band is left unthresholded in the proximal step

This gives a practical first wavelet path without adding an external dependency.

### 5.5 Smoothed-TV imaging

Implemented in [tv_imaging_tkb.py](./scripts/tv_imaging_tkb.py).

Current objective:

$$
\min_{x \ge 0}
\frac12 \left\| W(Ax-y) \right\|_2^2
+
\lambda_{\mathrm{TV}} \,\mathrm{TV}_{\varepsilon}(x)
$$

with smoothed isotropic TV:

$$
\mathrm{TV}_{\varepsilon}(x)
=
\sum_{i,j} \sqrt{(D_x x)^2 + (D_y x)^2 + \varepsilon}
$$

The current solver is a first practical stage:

- gradient descent or Adam
- positivity option
- Toeplitz-accelerated data-term gradients when requested

It is not yet the full primal-dual TV solver from the longer roadmap.

## 6. Main CLI Entry Points

### Forward model

```bash
python scripts/image_to_visibility_tkb.py \
  solar_disk_model_20201126.4GHz.fits \
  fasr-a_random_spiral_hybrid_120.cfg \
  --hour-angle-hour 7
```

### Adjoint

```bash
python scripts/visibility_to_image_tkb.py VIS_NPZ TEMPLATE_FITS
```

### Direct least squares

```bash
python scripts/direct_minimization_tkb.py VIS_NPZ TEMPLATE_FITS \
  --solver cg \
  --iterations 8 \
  --use-toeplitz
```

### Image-domain $L_1$

```bash
python scripts/cs_imaging_tkb.py VIS_NPZ TEMPLATE_FITS \
  --prior l1 \
  --solver fista \
  --lambda-l1 1e-2 \
  --positivity \
  --use-toeplitz
```

### Haar-wavelet sparsity

```bash
python scripts/cs_imaging_tkb.py VIS_NPZ TEMPLATE_FITS \
  --prior wavelet \
  --solver fista \
  --wavelet haar \
  --wavelet-levels 2 \
  --lambda-wavelet 1e-2 \
  --positivity \
  --use-toeplitz
```

### TV imaging

```bash
python scripts/tv_imaging_tkb.py VIS_NPZ TEMPLATE_FITS \
  --solver gd \
  --lambda-tv 1e-3 \
  --positivity \
  --use-toeplitz
```

## 7. Benchmarking

The benchmark harness is [run_reconstruction_benchmarks.py](./benchmark/run_reconstruction_benchmarks.py).

It compares:

- adjoint
- direct CG
- image-domain $L_1$ FISTA
- Haar-wavelet FISTA
- TV gradient descent

Current benchmark metrics:

- runtime
- image RMSE after optimal linear scaling to the padded template image
- normalized RMSE
- mean absolute visibility residual
- final objective value

Example:

```bash
python benchmark/run_reconstruction_benchmarks.py \
  VIS_NPZ \
  TEMPLATE_FITS \
  --use-toeplitz \
  --positivity
```

Outputs go to:

- `benchmark/results/*.csv`
- `benchmark/results/*.json`
- `benchmark/results/*_runtime_vs_rmse.png`
- `benchmark/results/*_runtime_vs_vis.png`

That directory is ignored by git.

## 8. Current Implemented Progress vs Roadmap

### Step 1. Shared operator abstraction

Implemented.

What exists:

- central `SnapshotNufftOperator`
- centralized Hermitian handling
- centralized weighting
- centralized explicit and Toeplitz normal-operator paths
- older adjoint / PSF / iterative scripts moved onto the shared operator

### Step 2. Weighted direct minimization

Implemented in first useful form.

What exists:

- `gd`
- `cg`
- `adam`
- optional residual weights
- optional positivity in projected methods
- L2 stabilization
- timing and fidelity outputs

### Step 3. Toeplitz acceleration

Implemented in first useful form.

What exists:

- Toeplitz kernel precompute in the operator
- Toeplitz `normal()` path
- Toeplitz support in direct, $L_1$, wavelet, and TV solvers

Current caution:

- Toeplitz runs are GPU-memory heavier
- sequential execution is safer than launching multiple Toeplitz-heavy jobs in parallel on this GPU

### Step 4. Positivity + TV

Implemented in first useful form.

What exists:

- positivity projection
- smoothed isotropic TV penalty
- TV CLI and saved diagnostics

What does not exist yet:

- Chambolle-Pock / PDHG / ADMM TV solver

### Step 5. Wavelet sparsity

Implemented in first useful form.

What exists:

- built-in Haar transform
- multi-level Haar-detail sparsity
- wavelet FISTA/ISTA path

What does not exist yet:

- external wavelet families such as `db4`
- mixed wavelet + TV solver

## 9. Current Limitations

The main remaining gaps are:

- real natural / uniform weighting rules
- more sophisticated density compensation
- primal-dual TV
- mixed wavelet + TV priors
- broader wavelet families
- wide-field and beam physics

So the repository is now beyond a minimal demo, but it is still not a full production radio-imaging package.

## 10. Related Notes

- [compress_sensing.md](./docs/compress_sensing.md)
  - regularized and sparse imaging details
- [iter.md](./docs/iter.md)
  - iterative least-squares derivation
- [reimaged.md](./docs/reimaged.md)
  - legacy experimental autograd image-parameter optimization path
