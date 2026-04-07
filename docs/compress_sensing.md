# Compressed-Sensing Imaging

This document explains the first compressed-sensing imaging path in this repository.

Current implementation:

- reusable snapshot NUFFT operator in [operators.py](../operators.py)
- proximal sparse-imaging solver in [solvers.py](../solvers.py)
- simple thresholding regularizers in [regularizers.py](../regularizers.py)
- command-line entry point in [cs_imaging_tkb.py](../scripts/cs_imaging_tkb.py)

The current compressed-sensing mode is intentionally narrow:

- 2D snapshot imaging only
- image-domain $L_1$ sparsity only
- ISTA or FISTA only
- optional positivity projection
- no $w$-term
- no primary beam
- no time synthesis
- no wavelets or TV yet

That is deliberate. This is the first clean CS checkpoint built on top of the new operator layer, not the final imaging framework.

## 1. Goal

The script solves a sparse inverse problem starting from irregular visibility samples.

Given:

- image $x$
- visibility data $y$
- snapshot NUFFT forward operator $A$
- optional diagonal residual-weight operator $W$

the reconstruction problem is:

$$
\min_x \;
\frac12 \left\| W(Ax-y) \right\|_2^2
+
\lambda_1 \|x\|_1
$$

and optionally:

$$
x \ge 0
$$

This is the standard first compressed-sensing extension of weighted least squares:

- the quadratic term enforces consistency with measured visibilities
- the $L_1$ term promotes sparsity
- the positivity option enforces nonnegative image pixels

## 2. Why This Is the First CS Milestone

The repository already had:

- forward NUFFT evaluation
- adjoint NUFFT evaluation
- least-squares iterative inversion

The next mathematically clean step is a proximal sparse solver. Image-domain $L_1$ is the smallest practical version of that.

It is not the final preferred prior for extended solar structure, but it is the right first checkpoint because it validates:

- operator abstraction
- gradient step logic
- proximal thresholding
- positivity handling
- regularized objective tracking

## 3. Input Data Flow

The script is:

```bash
python scripts/cs_imaging_tkb.py VIS_NPZ TEMPLATE_FITS [options]
```

### 3.1 Visibility Input

`VIS_NPZ` must come from [image_to_visibility_tkb.py](../scripts/image_to_visibility_tkb.py).

The script reads:

- `u_lambda`
- `v_lambda`
- `vis_real`
- `vis_imag`

These define the irregular Fourier samples.

### 3.2 Template FITS

`TEMPLATE_FITS` is used only to define the reconstruction grid and image geometry.

It is processed through [radio_utils.py](../scripts/radio_utils.py), which means:

- a 2D plane is selected from the FITS cube
- the plane is zero-padded by the default factor `1.6`
- `CRPIX1/2` are shifted consistently with the padding
- bad pixels are sanitized to zero:
  - `NaN`
  - non-finite values
  - negative values

So the reconstruction lives on the same padded image grid used by the forward model.

## 4. Measurement Operator

The shared operator class is [SnapshotNufftOperator](../operators.py).

It owns:

- image shape
- `ktraj`
- `KbNufft`
- `KbNufftAdjoint`
- optional Hermitian augmentation state
- optional diagonal residual weights

### 4.1 Forward Model

For image $x$, the model visibilities are:

$$
\hat{y} = A x
$$

### 4.2 Adjoint Initialization

When `--init adjoint` is used, the initial image is:

$$
x_0 = \Re(A^H y)
$$

This is a dirty-image style backprojection.

### 4.3 Hermitian Augmentation

Unless `--no-hermitian` is passed, the script augments the visibility set with conjugate-symmetric samples:

$$
(u, v, y) \mapsto \left[(u, v, y),\; (-u, -v, \overline{y})\right]
$$

This is useful when the reconstruction is intended to be real-valued.

### 4.4 UV to `ktraj`

The NPZ provides $u$ and $v$ in wavelengths. They are converted to `torchkbnufft` trajectory coordinates through the FITS pixel scales:

$$
\omega_x = 2\pi u \Delta x
$$

$$
\omega_y = 2\pi v \Delta y
$$

where:

- $\Delta x$ is `CDELT1` in radians per pixel
- $\Delta y$ is `CDELT2` in radians per pixel

The operator stores:

$$
\mathrm{ktraj} =
\begin{bmatrix}
\omega_y \\
\omega_x
\end{bmatrix}
$$

## 5. Weighted Data-Fidelity Term

The smooth part of the objective is:

$$
f(x) = \frac12 \left\| W(Ax-y) \right\|_2^2
$$

If $W$ is diagonal with entries $w_i$, then:

$$
f(x) =
\frac12 \sum_i \left| w_i \big((Ax)_i - y_i\big) \right|^2
$$

In the current code, the weight interface already exists in the operator, but the default practical mode is still unity weighting unless a weight file is provided.

The script options expose:

- `--weights none|uniform|natural|file`
- `--weight-file`

At the moment:

- `none`
- `uniform`
- `natural`

all reduce to unity weights unless `--weight-file` is supplied. The interface is there so weighting logic can be upgraded later without changing the solver API.

## 6. Sparse Regularizer

The nonsmooth term is image-domain $L_1$:

$$
g(x) = \lambda_1 \|x\|_1
$$

with:

$$
\|x\|_1 = \sum_p |x_p|
$$

where $p$ indexes image pixels.

This regularizer prefers images with many exact or near-exact zeros.

For compact-source toy problems this can work well. For extended solar structure, image-domain sparsity is often too crude, which is why later stages should move toward wavelets and TV. But image-domain $L_1$ is still the correct first proximal benchmark.

## 7. Gradient of the Smooth Part

The solver splits the objective into:

$$
f(x) = \frac12 \left\| W(Ax-y) \right\|_2^2
$$

and

$$
g(x) = \lambda_1 \|x\|_1
$$

The gradient of the smooth part is:

$$
\nabla f(x) = A^H W^H W (Ax-y)
$$

For real diagonal weights:

$$
\nabla f(x) = A^H \left( w^2 \odot (Ax-y) \right)
$$

The implementation computes this through the operator’s weighted normal-action path and then takes the real part for the image update.

## 8. Proximal Step

The basic proximal-gradient update is:

$$
v_k = z_k - \tau \nabla f(z_k)
$$

$$
x_{k+1} = \mathrm{prox}_{\tau g}(v_k)
$$

where $\tau$ is the step size.

### 8.1 Plain Soft Thresholding

For image-domain $L_1$ without positivity:

$$
\mathrm{prox}_{\tau \lambda_1 \|\cdot\|_1}(v)
=
\mathrm{sign}(v)\,\max(|v|-\tau\lambda_1, 0)
$$

This is standard soft thresholding.

### 8.2 Positivity + $L_1$

If positivity is enabled, the problem becomes:

$$
\min_{x \ge 0}
\frac12 \left\| W(Ax-y) \right\|_2^2
+
\lambda_1 \|x\|_1
$$

The proximal operator simplifies to:

$$
\mathrm{prox}_{\tau(\lambda_1\|\cdot\|_1 + \iota_{x \ge 0})}(v)
=
\max(v - \tau \lambda_1, 0)
$$

So in the positive case, soft thresholding and nonnegative projection collapse into a single operation.

## 9. ISTA and FISTA

The script supports:

- `--solver ista`
- `--solver fista`

### 9.1 ISTA

ISTA uses:

$$
z_k = x_k
$$

$$
x_{k+1} = \mathrm{prox}_{\tau g}\big(x_k - \tau \nabla f(x_k)\big)
$$

It is simple and robust but can be slow.

### 9.2 FISTA

FISTA adds momentum:

$$
x_{k+1} = \mathrm{prox}_{\tau g}\big(z_k - \tau \nabla f(z_k)\big)
$$

$$
t_{k+1} = \frac{1 + \sqrt{1 + 4 t_k^2}}{2}
$$

$$
z_{k+1} = x_{k+1} + \frac{t_k - 1}{t_{k+1}} (x_{k+1} - x_k)
$$

with:

$$
t_0 = 1
$$

FISTA is usually the better default for this kind of convex problem, so the script defaults to `fista`.

## 10. Step Size and Lipschitz Constant

If `--step-size` is not supplied, the solver estimates the spectral norm of the weighted normal operator:

$$
L \approx \|A^H W^H W A\|_2
$$

using power iteration.

Then it chooses:

$$
\tau = \frac{\text{step\_scale}}{L}
$$

where `--step-scale` defaults to `0.9`.

This follows the same logic as the direct least-squares solver:

- estimate a stable Lipschitz constant numerically
- stay slightly below the nominal stability boundary

## 11. Initialization

The solver supports:

- `--init zeros`
- `--init adjoint`

### 11.1 Zero Initialization

$$
x_0 = 0
$$

This is the cleanest sparse prior baseline.

### 11.2 Adjoint Initialization

$$
x_0 = \Re(A^H y)
$$

This usually gives faster early progress because it starts from the dirty image.

## 12. Saved Outputs

The script writes:

- reconstruction `.npz`
- diagnostic plot `.png`

The `.npz` contains:

- `recon_real`
- `dirty_init`
- `pred_vis_real`
- `pred_vis_imag`
- `vis_target_real`
- `vis_target_imag`
- `vis_residual_real`
- `vis_residual_imag`
- `losses`
- `data_fidelity`
- `l1_penalty`
- `weighted_chi_square`
- `iteration_times_s`
- `cumulative_times_s`
- `total_runtime_s`
- `plane_selection`
- `image_shape`
- `prior`
- `solver`
- `iterations_requested`
- `iterations_run`
- `step_size`
- `estimated_lipschitz`
- `lambda_l1`
- `positivity`
- `hermitian_augmented`
- `weight_mode`
- `used_weight_file`

## 13. Diagnostic Plot

The default figure has four panels:

1. adjoint dirty-image initialization
2. final CS reconstruction
3. sorted visibility residual magnitude
4. semilog objective history

The objective-history panel includes:

- total objective
- data-fidelity term
- $L_1$ penalty
- weighted $\chi^2$

and a top time axis for benchmarking.

## 14. Example Commands

### 14.1 Basic FISTA

```bash
conda run -n lwa python scripts/cs_imaging_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_ha7.npz \
  solar_disk_model_20201126.4GHz.fits \
  --solver fista \
  --lambda-l1 1e-2 \
  --iterations 8
```

### 14.2 Positive Sparse Reconstruction

```bash
conda run -n lwa python scripts/cs_imaging_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_ha7.npz \
  solar_disk_model_20201126.4GHz.fits \
  --solver fista \
  --lambda-l1 1e-2 \
  --positivity \
  --iterations 8
```

### 14.3 ISTA With Explicit Step Size

```bash
conda run -n lwa python scripts/cs_imaging_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_ha7.npz \
  solar_disk_model_20201126.4GHz.fits \
  --solver ista \
  --step-size 0.1 \
  --lambda-l1 5e-3 \
  --iterations 10
```

## 15. Practical Tuning Notes

### 15.1 `lambda_l1`

This controls sparsity pressure.

- larger values:
  - stronger shrinkage
  - sparser images
  - higher data residual
- smaller values:
  - weaker shrinkage
  - better visibility fit
  - less aggressive denoising/sparsification

Because the objective uses sums rather than per-pixel averages, the best value is data-scale dependent. Treat the default as a starting point, not a universal optimum.

### 15.2 Positivity

For brightness imaging, `--positivity` is often physically meaningful. It is especially useful when thresholding would otherwise preserve small negative sidelobe structure.

### 15.3 Initialization

`adjoint` usually converges faster in early iterations. `zeros` is a cleaner sparse baseline if you want to measure how much structure the solver builds from scratch.

### 15.4 FISTA vs ISTA

Use `fista` unless you have a specific reason to prefer the simpler fixed-point behavior of `ista`.

## 16. Limitations

The current CS implementation is intentionally limited.

It does **not** yet include:

- wavelet sparsity
- total variation
- mixed priors
- adaptive or physics-based weighting
- Toeplitz acceleration
- wide-field $w$-term correction
- primary-beam modeling
- multi-frequency or time-synthesis imaging

So this should be described accurately as:

> image-domain $L_1$ sparse imaging for the current 2D snapshot NUFFT model

not as a full radio-imaging package.

## 17. Recommended Next Extensions

The most useful next steps are:

1. add wavelet-domain sparsity
2. add TV regularization
3. add a cleaner weighting API with real natural/uniform weighting behavior
4. add Toeplitz-accelerated normal-operator support
5. benchmark adjoint, least-squares, and CS reconstructions side by side

Among those, TV or wavelets will likely matter more than image-domain $L_1$ for extended solar structure.
