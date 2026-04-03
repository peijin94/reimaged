# Iterative NUFFT Inversion

This note explains the iterative reconstruction implemented in [scripts/iterative_inversion_tkb.py](../scripts/iterative_inversion_tkb.py).

The solver is intentionally simple. It is a snapshot, least-squares imaging method built from:

- a forward nonuniform FFT operator $A$
- its adjoint $A^H$
- a gradient-descent update on the data-fidelity objective

It is not CLEAN, not a full inverse, and not a production deconvolution pipeline. It is a mathematically clean baseline for testing and benchmarking the current sampling model.

## 1. Forward Model

The reconstruction starts from the standard linear measurement model

$$
y = A x
$$

where:

- $x$ is the discretized sky image on the FITS pixel grid
- $y$ is the vector of sampled complex visibilities
- $A$ is the snapshot NUFFT sampling operator

In this repository:

- $x$ is a 2D image plane extracted from the FITS cube and then zero-padded
- $y$ is a vector of visibilities at the baseline-derived snapshot UV coordinates
- $A$ is implemented by `torchkbnufft.KbNufft`

The current default padding factor is $1.6$ per image axis. For example:

$$
1000 \times 1000 \;\rightarrow\; 1600 \times 1600
$$

For the provided FITS file:

$$
2048 \times 2048 \;\rightarrow\; 3277 \times 3277
$$

## 2. How the Operator A Is Built

The operator is not arbitrary. It is determined by the array geometry and the FITS image geometry.

The FITS image geometry used by the iterative solver is the **padded** geometry, not the original raw image size.

### 2.1 Antennas to baselines

The array config file provides antenna coordinates in ECEF `XYZ` meters:

$$
(x_i, y_i, z_i)
$$

These are converted to local ENU coordinates using the `#COFA` longitude and latitude. Then all unique baselines are formed:

$$
\mathbf{b}_{ij} = \mathbf{r}_j - \mathbf{r}_i
$$

where $\mathbf{r}_i$ and $\mathbf{r}_j$ are antenna positions in ENU.

### 2.2 Baselines to snapshot UVW

For a single hour angle $H$, declination $\delta$, and wavelength $\lambda$, each ENU baseline is mapped to UVW coordinates by the standard snapshot geometry:

$$
u = \frac{\sin H \, E + \cos H \, N}{\lambda}
$$

$$
v = \frac{-\sin\delta \cos H \, E + \sin\delta \sin H \, N + \cos\delta \, U}{\lambda}
$$

$$
w = \frac{\cos\delta \cos H \, E - \cos\delta \sin H \, N + \sin\delta \, U}{\lambda}
$$

The current workflow uses **one hour angle only**:

$$
H = \mathrm{hour\_angle\_hour} \times 15^\circ
$$

There is no time synthesis.

### 2.3 UV coordinates to NUFFT trajectory

`torchkbnufft` expects trajectory coordinates in radians per voxel. The code maps UV coordinates in wavelengths to `ktraj` using the FITS pixel scale:

$$
\omega_x = 2\pi u \, \Delta x
$$

$$
\omega_y = 2\pi v \, \Delta y
$$

where:

- $\Delta x = \mathrm{CDELT1}$ in radians per pixel
- $\Delta y = \mathrm{CDELT2}$ in radians per pixel

This produces the 2-row trajectory array:

$$
\mathrm{ktraj} =
\begin{bmatrix}
\omega_y \\
\omega_x
\end{bmatrix}
$$

That trajectory is passed directly to `KbNufft` and `KbNufftAdjoint`.

Important detail:

- padding changes the image size on which the NUFFT operates
- padding does **not** change the FITS angular pixel size
- padding does shift the reference pixel in the header so the celestial coordinates of the original image content remain consistent

So the iterative solve is done on a larger zero-padded image domain while preserving the same angular pixel spacing.

## 3. Objective Function

The iterative script solves the unregularized least-squares problem

$$
\min_x \; \frac{1}{2}\lVert A x - y\rVert_2^2
$$

This objective contains only the data-fidelity term. There is no explicit regularizer such as:

- total variation
- L1 sparsity
- wavelet sparsity
- smoothness penalties
- positivity constraints

So the method is the simplest possible inverse fit to the sampled visibilities under the current operator.

## 4. Gradient of the Objective

Define

$$
f(x) = \frac{1}{2}\lVert A x - y\rVert_2^2
$$

Then the gradient is

$$
\nabla f(x) = A^H (A x - y)
$$

where $A^H$ is the adjoint of the forward operator.

In the code:

- $A$ is `KbNufft`
- $A^H$ is `KbNufftAdjoint`
- the residual is $A x - y$
- the gradient is $A^H \mathrm{residual}$

This is exactly what the script computes in each iteration.

## 5. Iteration Rule

The update is standard Landweber / gradient descent:

$$
x_{k+1} = x_k - \alpha A^H (A x_k - y)
$$

where $\alpha$ is the step size.

In the script:

1. evaluate forward model on current image
2. subtract measured visibilities
3. apply adjoint to that residual
4. step in the negative gradient direction

## 6. Real-Image Projection

By default, the script assumes the reconstructed sky image should be real-valued.

After every gradient step it applies:

$$
x \leftarrow \Re(x)
$$

This is implemented as:

```text
x = torch.real(x).to(image_dtype)
```

Why this is done:

- the original FITS sky model is real
- it suppresses nonphysical imaginary components that can appear numerically
- it keeps the solver behavior easier to interpret

This is not a full physical constraint set. It is only a real-valued projection.

You can disable it with:

```bash
--no-enforce-real
```

## 7. Initialization

The script supports two initial guesses:

### 7.1 Adjoint initialization

Default:

$$
x_0 = A^H y
$$

This is the dirty-image style initialization.

Why it helps:

- it is usually much closer to the solution than zeros
- it often reduces the number of gradient steps needed
- with zero-padding, it also starts from a dirty image defined on the enlarged padded grid

### 7.2 Zero initialization

Optional:

$$
x_0 = 0
$$

Use:

```bash
--init zeros
```

This is useful if you want to benchmark convergence from a cold start.

## 8. Step-Size Selection

Gradient descent is stable if the step size is small enough.

For

$$
f(x) = \frac{1}{2}\lVert A x - y\rVert_2^2
$$

the gradient Lipschitz constant is

$$
L = \lVert A^H A\rVert_2
$$

and a safe fixed step is typically

$$
0 < \alpha < \frac{2}{L}
$$

The script estimates $L$ numerically by a short power iteration on the normal operator $A^H A$.

### 8.1 Power iteration used in the code

Start from a random image $x$ and repeat:

$$
x \leftarrow A^H A x
$$

$$
x \leftarrow \frac{x}{\lVert x\rVert}
$$

After a few iterations, estimate:

$$
L \approx \frac{x^H (A^H A x)}{x^H x}
$$

This is a Rayleigh quotient estimate of the dominant eigenvalue of $A^H A$.

### 8.2 Step size in the script

If you do not pass `--step-size`, the script uses:

$$
\alpha = \frac{\mathrm{step\_scale}}{L_{\mathrm{est}}}
$$

with default:

```text
step_scale = 0.9
```

This is conservative and intended to avoid divergence.

You can override the step size manually:

```bash
--step-size VALUE
```

## 9. Hermitian Augmentation

The iterative script can optionally augment the visibility set with mirrored UV samples:

$$
(u, v, V) \mapsto \left[(u, v, V),\, (-u, -v, \overline{V})\right]
$$

This is enabled by default.

Why it matters:

- for a real image, Fourier samples should satisfy Hermitian symmetry
- augmentation makes the sampled system more consistent with that expectation
- it often improves the visual behavior of the dirty beam and iterative reconstruction

You can disable it with:

```bash
--no-hermitian
```

When enabled:

- the number of effective visibility samples doubles
- the `ktraj` used in the iterative solver doubles in length

## 10. What the Solver Is Actually Minimizing

The script tracks the scalar loss

$$
\mathrm{loss}_k = \frac{1}{2}\,\mathrm{mean}\!\left(\lvert A x_k - y\rvert^2\right)
$$

Important detail:

- the code uses `mean`, not `sum`
- so the loss is normalized by the number of visibility samples

This makes the loss easier to compare across runs with different numbers of visibilities.

## 11. Logged Convergence Quantity

The current plot does not show raw loss directly in the lower-right panel. It shows the per-iteration change in data-fidelity loss:

$$
\Delta_k = \lvert \mathrm{loss}_k - \mathrm{loss}_{k-1}\rvert
$$

This is plotted on a log scale.

Why this is useful:

- it shows whether the solver is still making meaningful progress
- it compresses the dynamic range when the loss changes rapidly early on
- it is a better convergence diagnostic for benchmarking than a linear-scale loss curve

In the saved `.npz`, this quantity is stored as:

```text
loss_changes
```

## 12. Timing and Benchmarking

The iterative script records timing explicitly.

Per iteration:

$$
t_k = \text{wall-clock time for one forward + adjoint + update step}
$$

Saved fields:

- `iteration_times_s`
- `cumulative_times_s`
- `total_runtime_s`

The plot includes:

- bottom x-axis: iteration number
- top x-axis: cumulative time in seconds

This makes the convergence plot directly useful for runtime benchmarking.

Because the current workflow uses zero-padding, timing should always be interpreted together with the padded image size. A larger padded grid increases the cost of both the forward and adjoint NUFFT calls.

## 13. Output Scaling

After reconstruction, the script computes a scalar best-fit rescaling against the reference image:

$$
\mathrm{scale} = \frac{x_{\mathrm{recon}}^T x_{\mathrm{true}}}{x_{\mathrm{recon}}^T x_{\mathrm{recon}}}
$$

and reports:

$$
x_{\mathrm{scaled}} = \mathrm{scale}\, x_{\mathrm{recon}}
$$

This is done only for comparison against the known input image.

It is useful because:

- the adjoint and iterative reconstructions can differ from the reference image by an overall scale
- this scale factor lets the residual image reflect shape mismatch more than trivial amplitude mismatch

The residual used in the plot is:

$$
\mathrm{residual} = x_{\mathrm{true}} - x_{\mathrm{scaled}}
$$

## 14. Mathematical Interpretation of the Outputs

### 14.1 Adjoint image

The adjoint reconstruction

$$
A^H y
$$

is a dirty image. It is the true image blurred by the effective sampling operator and PSF.

### 14.2 Iterative reconstruction

The iterative solver tries to reduce the mismatch:

$$
A x - y
$$

so it moves beyond the simple dirty image and toward a least-squares fit under the current sampling model.

If the method converges, the data-fidelity loss decreases and the reconstructed visibilities become closer to the measured visibilities.

### 14.3 Dirty beam / PSF

The PSF is the adjoint response to unit visibility samples on the measured UV support. It describes how a point source is smeared by the sampling pattern.

This is why the PSF and iterative inversion are tightly connected:

- $A^H$ produces the dirty image
- $A^H A$ governs the blur and conditioning
- the iterative solver repeatedly applies $A^H A$

## 15. Why This Method Is Still Limited

Even though the method is mathematically correct for the chosen objective, it still has important limitations.

### 15.1 No regularization

The solve is:

$$
\min_x \; \frac{1}{2}\lVert A x - y\rVert^2
$$

and nothing else.

That means:

- no prior favoring sparsity
- no prior favoring smoothness
- no positivity
- no beam correction

### 15.2 No w-term correction

The current imaging operator uses only the snapshot UV coordinates in the 2D NUFFT sense. The `w` coordinate is computed and saved by the forward script, but it is not used inside the imaging operator.

### 15.3 No deconvolution

This is not CLEAN and not a PSF-subtraction method.

### 15.4 No density compensation

Uneven UV sampling can bias dirty images and iterative behavior. The current method does not include density-compensation weights.

## 16. Mapping to the Actual Script

In [scripts/iterative_inversion_tkb.py](../scripts/iterative_inversion_tkb.py):

- `forward_op(x)` implements $A x$
- `adjoint_op(y)` implements $A^H y$
- `estimate_lipschitz(...)` estimates $\lVert A^H A\rVert_2$
- `losses` stores $\frac{1}{2}\,\mathrm{mean}(\lvert A x - y\rvert^2)$ at each iteration
- `loss_changes` stores $\lvert \mathrm{loss}_k - \mathrm{loss}_{k-1}\rvert$
- `iteration_times_s` stores per-iteration wall-clock time
- `total_runtime_s` stores total solver time

The core update in math:

$$
\mathrm{residual}_k = A x_k - y
$$

$$
\mathrm{grad}_k = A^H \mathrm{residual}_k
$$

$$
x_{k+1} = x_k - \alpha \,\mathrm{grad}_k
$$

with optional projection:

$$
x_{k+1} \leftarrow \Re(x_{k+1})
$$

## 17. Practical Reading of the Benchmark Plot

When you read the lower-right panel:

- a steep drop means large early progress
- a flattening curve means the method is approaching a fixed point for the chosen step size and model
- oscillation or increase would suggest an unstable or too-large step size

When you compare runs:

- compare `loss_changes` against cumulative time
- compare `total_runtime_s`
- compare final residual RMSE
- compare whether the reconstruction visually improves or starts to overfit artifacts

## 18. Recommended Experiments

To study the solver behavior, vary one setting at a time.

### Fewer or more iterations

```bash
python scripts/iterative_inversion_tkb.py ... --iterations 3
python scripts/iterative_inversion_tkb.py ... --iterations 20
```

### Manual step size

```bash
python scripts/iterative_inversion_tkb.py ... --step-size 0.02
python scripts/iterative_inversion_tkb.py ... --step-size 0.08
```

### Zero initialization

```bash
python scripts/iterative_inversion_tkb.py ... --init zeros
```

### Disable Hermitian augmentation

```bash
python scripts/iterative_inversion_tkb.py ... --no-hermitian
```

### Allow complex-valued image estimates

```bash
python scripts/iterative_inversion_tkb.py ... --no-enforce-real
```

## 19. Summary

The iterative method in this repository is:

$$
\min_x \; \frac{1}{2}\lVert A x - y\rVert^2
$$

solved by:

$$
x_{k+1} = x_k - \alpha A^H(A x_k - y)
$$

with:

- snapshot NUFFT forward model
- adjoint NUFFT backprojection
- optional Hermitian augmentation
- optional real-image projection
- step size estimated from the normal operator
- loss-change and runtime logging for benchmarking

This makes it a good baseline reconstruction method and a good benchmark target, even though it is not yet a full interferometric imaging pipeline.

## 20. Effect of Zero-Padding on the Iteration

Zero-padding changes the iterative solve in several practical ways.

### 20.1 Larger reconstruction domain

The unknown image $x$ now lives on a larger grid:

$$
x \in \mathbb{C}^{N_y^{\mathrm{pad}} \times N_x^{\mathrm{pad}}}
$$

instead of the original FITS image grid.

### 20.2 Same angular pixel spacing

The padded image keeps the same $\Delta x$ and $\Delta y$ angular spacing as the original image. So padding expands the field of view represented by the discrete image domain rather than changing the per-pixel angular scale.

### 20.3 Better interpolation margin

In practice, padding often helps NUFFT-based imaging because it reduces wraparound-style edge effects and gives the transform/interpolation machinery more empty support around the nonzero source structure.

### 20.4 Higher computational cost

Padding also increases memory and runtime. If each image axis is scaled by a factor $p$, then the total number of image pixels grows approximately like:

$$
N_{\mathrm{pix,pad}} \approx p^2 N_{\mathrm{pix,orig}}
$$

For $p = 1.6$ this is:

$$
1.6^2 = 2.56
$$

So the padded image contains about $2.56 \times$ as many pixels as the unpadded image.

### 20.5 Current benchmark after padding

For the provided FITS image and the run

```bash
python scripts/iterative_inversion_tkb.py \
  solar_disk_model_20201126.4GHz_fasr-a_random_spiral_hybrid_120_tkb.npz \
  solar_disk_model_20201126.4GHz.fits \
  --iterations 6 --power-iters 3
```

the padded-grid benchmark is:

- padded image shape: `3277 x 3277`
- Hermitian augmentation: `True`
- step size: `0.128068`
- estimated Lipschitz constant: `7.0275`
- total runtime: `9.90679 s`
- average iteration time: `1.65113 s`
- residual RMSE: `0.0961051`
- initial loss: `1200.04`
- final loss: `0.251053`
- initial loss change: `1168.76`
- final loss change: `0.168164`
