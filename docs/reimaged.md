# Reimaged Autograd Reconstruction

This document explains [reimaged.py](../scripts/reimaged.py), which is the repository's experimental autograd-based image-parameter optimization path.

Important status note:

- this script is no longer the main reconstruction path in the repo
- the primary maintained operator / solver framework is now documented in [README.md](../README.md) and [compress_sensing.md](./compress_sensing.md)
- `reimaged.py` remains useful as an experimental free-image optimization sandbox

The script is different from the earlier iterative solver in one important way:

- it does **not** use the original model image as the optimization target
- it starts from the input visibility data
- it builds a dirty image from those visibilities
- it then treats the image itself as a free parameter and optimizes that image so that its forward-NUFFT visibilities match the input visibilities

The FITS image is still read, but only to define the image grid geometry, WCS header, and padded image size. Its pixel values are **not** used as a truth image in the optimization.

## 1. High-Level Goal

The script solves this practical problem:

1. read a visibility `.npz`
2. build the dirty image from those visibilities
3. use the dirty image as the initial guess
4. optimize the image directly with autograd
5. enforce that the reconstructed image:
   - reproduces the input visibilities
   - stays locally similar in RMS structure to the dirty image
   - avoids significantly negative flux

The output is an optimized image `I_tmp` and diagnostic curves showing how the loss terms evolve.

## 2. Inputs

The script takes two required positional arguments:

```bash
python scripts/reimaged.py VIS_NPZ TEMPLATE_FITS [options]
```

### 2.1 Visibility NPZ

`VIS_NPZ` must be produced by [image_to_visibility_tkb.py](../scripts/image_to_visibility_tkb.py).

It provides:

- `u_lambda`
- `v_lambda`
- `vis_real`
- `vis_imag`

These define the sampled interferometric data.

### 2.2 Template FITS

`TEMPLATE_FITS` is used only for geometry:

- padded image size
- WCS/header
- pixel scale used to convert `u,v` to `ktraj`

It is **not** used as the target image for optimization.

## 3. Image Geometry Used by the Solver

The template FITS is processed through the shared loader in [radio_utils.py](../scripts/radio_utils.py).

That means the image grid used by `reimaged.py` inherits the same preprocessing as the other imaging scripts:

- select one 2D plane from the FITS cube
- zero-pad by the default factor `1.6`
- update `NAXIS1`, `NAXIS2`, `CRPIX1`, `CRPIX2`
- replace all bad pixels with zero:
  - `NaN`
  - any non-finite value
  - any negative value

So the image variable optimized by `reimaged.py` lives on the padded and sanitized image grid.

## 4. Measurement Model

Let:

- $I$ be the current image estimate
- $V$ be the input visibilities
- $A$ be the forward NUFFT operator
- $A^H$ be the adjoint NUFFT operator

Then the visibility model is:

$$
V_{\mathrm{tmp}} = A(I)
$$

The dirty-image initialization is:

$$
I_{\mathrm{dirty}} = A^H(V)
$$

This dirty image is computed directly from the visibility data and is used as the starting point of the optimization.

## 5. Initialization

The script initializes the free image parameter as:

$$
I_0 = I_{\mathrm{dirty}}
$$

In code, this is:

- compute `dirty_tensor = adjoint(vis_input_tensor, ktraj_tensor)`
- take the real part
- clone it into a `torch.nn.Parameter`

So the optimization variable is literally the image pixel grid itself.

## 6. UV and Trajectory Construction

The visibility NPZ provides `u_lambda` and `v_lambda`, in wavelengths.

These are converted into NUFFT trajectory coordinates using the FITS header:

$$
\omega_x = 2\pi u \Delta x
$$

$$
\omega_y = 2\pi v \Delta y
$$

where:

- $\Delta x$ is the FITS `CDELT1` in radians per pixel
- $\Delta y$ is the FITS `CDELT2` in radians per pixel

The trajectory passed to `torchkbnufft` is:

$$
\mathrm{ktraj} =
\begin{bmatrix}
\omega_y \\
\omega_x
\end{bmatrix}
$$

This is the same convention used by the other scripts in the repository.

## 7. Hermitian Augmentation

By default, the visibility set is Hermitian-augmented:

$$
(u, v, V) \mapsto \left[(u, v, V),\; (-u, -v, \overline{V})\right]
$$

This is enabled unless `--no-hermitian` is passed.

The motivation is:

- a real-valued sky image implies conjugate-symmetric Fourier samples
- augmenting the UV coverage can improve consistency with a real image model

When enabled:

- the visibility vector doubles in length
- the `ktraj` array doubles in length

## 8. Optimization Variable

The optimization variable is:

$$
I \in \mathbb{R}^{N_y \times N_x}
$$

stored as a `torch.nn.Parameter`.

Even though the forward NUFFT operates with complex tensors, the free parameter is real-valued. Before the NUFFT call, the image is cast to the selected complex dtype.

## 9. Loss Function Overview

The total loss is:

$$
\mathcal{L}
=
\mathcal{L}_{\mathrm{vis}}
+
\lambda_{\mathrm{rms}} \mathcal{L}_{\mathrm{local\_rms}}
+
\lambda_{\mathrm{flux}} \mathcal{L}_{\mathrm{flux}}
$$

where:

- $\mathcal{L}_{\mathrm{vis}}$ is the relative visibility mismatch
- $\mathcal{L}_{\mathrm{local\_rms}}$ is the relative local-RMS penalty
- $\mathcal{L}_{\mathrm{flux}}$ is the thresholded negativity penalty
- $\lambda_{\mathrm{rms}}$ is `--rms-weight`
- $\lambda_{\mathrm{flux}}$ is `--flux-meaningful-weight`

The optimizer is Adam.

## 10. Visibility Data-Fidelity Term

The forward image estimate produces model visibilities:

$$
V_{\mathrm{tmp}} = A(I)
$$

The relative visibility mismatch term is:

$$
\mathcal{L}_{\mathrm{vis}}
=
\frac{\mathrm{mean}\left(\left|V_{\mathrm{tmp}} - V_{\mathrm{in}}\right|\right)}
{\mathrm{mean}\left(\left|V_{\mathrm{in}}\right|\right) + \varepsilon}
$$

This term drives the optimized image to reproduce the input visibilities.

Why this formulation is useful:

- it is scale-normalized by the average magnitude of the input visibilities
- it is easy to compare across different datasets
- it penalizes both amplitude and phase mismatch through complex residual magnitude

## 11. Local Relative RMS Term

The script does not use a global RMS penalty anymore. It uses a **masked local relative RMS** penalty. Also, the local RMS is not computed as root-mean-square about zero. It is computed from the local variance around the local mean.

### 11.1 Local mean map

For an image $I$, define the local mean:

$$
\mu_{\mathrm{local}}(I) = \mathrm{AvgPool}(I)
$$

where:

- `AvgPool` is a 2D average pooling operation
- the kernel size is `--local-rms-kernel`
- padding keeps the output on the same image grid
- `count_include_pad=False` is used

### 11.2 Local RMS map

The local variance is:

$$
\sigma_{\mathrm{local}}^2(I)
=
\mathrm{AvgPool}(I^2) - \mu_{\mathrm{local}}(I)^2
$$

and the local RMS map is:

$$
\mathrm{RMS}_{\mathrm{local}}(I)
=
\sqrt{\max\left(\sigma_{\mathrm{local}}^2(I), 0\right) + \varepsilon}
$$

So this is effectively a local standard deviation. In words, it corresponds to a local version of:

$$
\sum (I - \overline{I})^2
$$

rather than a local version of:

$$
\sum I^2
$$

### 11.3 Reference local RMS map

The local RMS reference is computed from the dirty image:

$$
R_{\mathrm{dirty}} = \mathrm{RMS}_{\mathrm{local}}(I_{\mathrm{dirty}})
$$

### 11.4 Current image local RMS map

For the current image estimate:

$$
R_{\mathrm{tmp}} = \mathrm{RMS}_{\mathrm{local}}(I)
$$

### 11.5 Off-limb disk mask

The local-RMS penalty is not evaluated everywhere. The inner image-center disk is masked out so the RMS regularizer only acts in the off-limb region.

Let:

$$
N_{\mathrm{img}} = \min(N_y, N_x)
$$

and let the radius ratio be:

$$
\rho = \texttt{--rms-mask-ratio-radius}
$$

Then the central masked radius is:

$$
r = \rho\, N_{\mathrm{img}}
$$

The mask is a disk centered at the image center:

- mask value `0` inside the disk
- mask value `1` outside the disk

With the current default:

$$
\rho = 0.36
$$

the central disk with radius `0.36 * image_size` is excluded from the RMS penalty.

### 11.6 Relative masked local RMS penalty

Define the pointwise relative local-RMS mismatch:

$$
E_{\mathrm{rms}}
=
\frac{|R_{\mathrm{tmp}} - R_{\mathrm{dirty}}|}
{R_{\mathrm{dirty}} + \varepsilon}
$$

Let $M$ be the off-limb disk mask. Then the actual penalty is:

$$
\mathcal{L}_{\mathrm{local\_rms}}
=
\frac{\sum (M \cdot E_{\mathrm{rms}})}
{\sum M + \varepsilon}
$$

Interpretation:

- if the current image has local fluctuation structure similar to the dirty image in the off-limb region, this term is small
- if the off-limb region becomes locally too noisy or too flat, this term grows
- the central disk is ignored by this regularizer

This is a structural off-limb regularizer. It does not try to match the original model image. It only tries to keep the off-limb local fluctuation level of the optimized image close to the dirty-image initialization.

## 12. Positivity / Flux-Meaningful Term

The script now includes a dedicated negativity penalty named:

$$
\mathcal{L}_{\mathrm{flux}}
$$

The idea is not to punish every small negative fluctuation. Instead, it punishes pixels that are **more negative than a threshold proportional to the current image maximum**.

### 12.1 Threshold

Let:

$$
I_{\max} = \max(I)
$$

Then define the negativity threshold:

$$
T_{\mathrm{flux}} = -0.05 I_{\max}
$$

### 12.2 Penalty

The flux-meaningful loss is:

$$
\mathcal{L}_{\mathrm{flux}}
=
\frac{
\mathrm{mean}\left(\mathrm{ReLU}(T_{\mathrm{flux}} - I)\right)
}
{
\mathrm{mean}\left(|I_{\mathrm{dirty}}|\right) + \varepsilon
}
$$

Interpretation:

- pixels above $T_{\mathrm{flux}}$ are not penalized
- only pixels below $-0.05 \max(I)$ contribute
- the deeper below the threshold a pixel is, the larger the penalty

This makes the regularizer more tolerant than “punish all negative pixels,” while still discouraging physically suspicious negative flux.

## 13. Full Loss in Final Form

With all active terms, the script optimizes:

$$
\mathcal{L}(I)
=
\frac{\mathrm{mean}\left(\left|A(I) - V_{\mathrm{in}}\right|\right)}
{\mathrm{mean}\left(\left|V_{\mathrm{in}}\right|\right) + \varepsilon}

+
\lambda_{\mathrm{rms}}
\,
\frac{
\sum \left(
M \cdot
\frac{
\left|
\mathrm{RMS}_{\mathrm{local}}(I) - \mathrm{RMS}_{\mathrm{local}}(I_{\mathrm{dirty}})
\right|
}
{
\mathrm{RMS}_{\mathrm{local}}(I_{\mathrm{dirty}}) + \varepsilon
}
\right)
}
{\sum M + \varepsilon}

+
\lambda_{\mathrm{flux}}
\,
\frac{
\mathrm{mean}\left(\mathrm{ReLU}(-0.05\max(I) - I)\right)
}
{
\mathrm{mean}\left(|I_{\mathrm{dirty}}|\right) + \varepsilon
}
$$

where:

- $\lambda_{\mathrm{rms}} =$ `--rms-weight`
- $\lambda_{\mathrm{flux}} =$ `--flux-meaningful-weight`

## 14. Optimizer

The script uses Adam:

$$
I \leftarrow \mathrm{Adam}(I, \nabla \mathcal{L})
$$

with learning rate:

$$
\eta = \texttt{--lr}
$$

There is no explicit learning-rate scheduler and no line search.

## 15. Per-Iteration Flow

Each iteration does the following:

1. build `image_complex` from the current real parameter image
2. evaluate forward NUFFT to get `vis_tmp`
3. compute the relative visibility loss
4. compute the local RMS map of the current image
5. compute the relative local-RMS penalty
6. compute the thresholded negativity penalty
7. sum the weighted loss terms
8. backpropagate with autograd
9. update the image using Adam

This makes the method fully differentiable end to end.

## 16. What Gets Saved

The output `.npz` contains:

- `image_final`
- `image_dirty`
- `image_dirty_local_rms`
- `image_final_local_rms`
- `rms_mask`
- `vis_final_real`
- `vis_final_imag`
- `vis_residual_real`
- `vis_residual_imag`
- `total_losses`
- `data_losses`
- `relative_local_rms_losses`
- `flux_meaningful_losses`
- `iteration_times_s`
- `cumulative_times_s`
- `total_runtime_s`
- `plane_selection`
- `image_shape`
- `local_rms_kernel`
- `rms_mask_ratio_radius`
- `flux_meaningful_weight`
- `hermitian_augmented`

This is enough to analyze:

- the final image
- the initial dirty image
- how the three loss terms evolved
- runtime behavior
- the local RMS maps themselves

## 17. What the PNG Shows

The diagnostic `.png` contains four panels:

### Top-left

- dirty-image initialization

### Top-right

- optimized image

### Bottom-left

- linear-scale loss curves:
  - relative `|vis diff|`
  - relative local RMS
  - `flux_meaningful_loss`
  - total loss

### Bottom-right

- log-scale benchmark plot of the same loss terms
- top x-axis shows cumulative time in seconds

## 18. CLI Arguments

### Required

- `vis_npz`
- `template_image`

### Geometry

- `--hdu`
- `--indices`

### Optimization

- `--iterations`
- `--lr`
- `--rms-weight`
- `--local-rms-kernel`
- `--rms-mask-ratio-radius`
- `--flux-meaningful-weight`

### Visibility symmetry

- `--no-hermitian`

### Device and dtype

- `--device`
  - default: `auto`
  - resolves to `cuda` if available, otherwise `cpu`
- `--dtype`
  - `complex64`
  - `complex128`

### Output

- `--output-prefix`

## 19. GPU Behavior

The script now defaults to:

```text
--device auto
```

which resolves to:

- `cuda` when available
- `cpu` otherwise

This matters because `reimaged.py` is one of the more GPU-intensive scripts in the repository:

- forward NUFFT is evaluated every iteration
- local RMS maps are recomputed every iteration
- autograd must retain enough information for backpropagation

When several GPU-heavy scripts are run in parallel, GPU memory can become the limiting factor.

## 20. Why the Initial Local-RMS Term Can Be Zero

The optimization starts from:

$$
I_0 = I_{\mathrm{dirty}}
$$

Therefore:

$$
\mathrm{RMS}_{\mathrm{local}}(I_0)
=
\mathrm{RMS}_{\mathrm{local}}(I_{\mathrm{dirty}})
$$

which means the initial local-RMS penalty is often exactly:

$$
\mathcal{L}_{\mathrm{local\_rms}} = 0
$$

This is expected and not a bug.

The term becomes informative after the optimizer moves away from the initial dirty image.

## 21. Why the Initial Flux Penalty Can Be Nonzero

Even though the optimization starts from the dirty image, the initial `flux_meaningful_loss` may be nonzero because:

- the dirty image can contain negative sidelobes
- the threshold depends on the current image maximum
- sufficiently negative pixels below $-0.05\max(I)$ are penalized immediately

So a nonzero initial positivity penalty is expected.

## 22. Practical Tuning Guidance

### Learning rate

Start with:

```bash
--lr 0.05
```

If the image changes too aggressively or becomes unstable, reduce it.

If progress is too slow, increase it cautiously.

### Local RMS weight

Use:

```bash
--rms-weight
```

to decide how strongly the image should preserve the dirty-image local RMS structure.

Larger values:

- suppress local structure changes
- can stabilize optimization
- may also prevent useful image corrections

### Local RMS kernel

Use:

```bash
--local-rms-kernel
```

to set the neighborhood size for local RMS.

Smaller kernels:

- respond to finer-scale local texture

Larger kernels:

- emphasize broader envelope structure

The kernel must be odd.

### RMS mask radius

Use:

```bash
--rms-mask-ratio-radius
```

to control the central disk that is excluded from the local-RMS penalty.

Smaller values:

- apply the RMS penalty closer to the image center

Larger values:

- exclude more of the central image
- focus the RMS punishment more strongly in the off-limb region

### Flux-meaningful weight

Use:

```bash
--flux-meaningful-weight
```

to control how strongly the optimizer avoids strongly negative pixels.

Larger values:

- push the image toward a more nonnegative solution
- can fight against visibility fit if set too high

### Hermitian augmentation

Disable only if you specifically want to reconstruct from the raw sampled UV points without mirrored conjugates:

```bash
--no-hermitian
```

## 23. Example Command

```bash
conda run -n lwa python scripts/reimaged.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_ha7.npz \
  solar_disk_model_20201126.4GHz.fits \
  --iterations 3 \
  --lr 0.05 \
  --rms-weight 1.0 \
  --local-rms-kernel 63 \
  --rms-mask-ratio-radius 0.36 \
  --flux-meaningful-weight 1.0 \
  --output-prefix solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb_ha7_reimaged
```

## 24. Interpretation of the Current Method

This is not a classical CLEAN deconvolution and not a direct least-squares inversion like the other iterative solver.

It is better understood as:

- a differentiable image parameterization
- initialized by the dirty image
- constrained by visibility agreement
- regularized by local structure preservation and positivity preference

So the image can move away from the dirty image, but not arbitrarily.

## 25. Limitations

- no explicit PSF deconvolution model beyond the forward fit
- no explicit sparsity regularizer
- no positivity hard constraint, only a soft penalty
- no `w`-term correction inside the NUFFT imaging model
- no primary beam model
- no density-compensation weighting
- local RMS reference is tied to the dirty image, which may preserve some dirty-image artifacts

## 26. Relationship to the Other Solvers

Compared to [iter.md](./iter.md):

- `iterative_inversion_tkb.py` is a more standard gradient-based least-squares inversion using the forward and adjoint pair directly
- `reimaged.py` is an autograd-driven image optimization with custom regularizers

Compared to [visibility_to_image_tkb.py](../scripts/visibility_to_image_tkb.py):

- `visibility_to_image_tkb.py` gives the adjoint dirty image only
- `reimaged.py` starts from that dirty image and optimizes it further

## 27. Summary

`reimaged.py` implements a visibility-driven image optimization workflow:

1. read visibilities
2. compute dirty image
3. treat the image as a trainable parameter
4. forward-NUFFT the image to model visibilities
5. minimize a loss made of:
   - relative visibility mismatch
   - relative local RMS difference
   - thresholded negative-flux penalty
6. output the optimized image and diagnostics

It is a flexible autograd reconstruction baseline for experimenting with image-domain priors while still fitting the measured visibility data.
