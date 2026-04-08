# Compressed Sensing And Regularized Imaging

This note describes what the repository currently implements for sparse and regularized imaging.

It covers:

- the shared NUFFT operator
- Toeplitz acceleration
- image-domain $L_1$ sparse imaging
- Haar-wavelet sparse imaging
- smoothed-TV imaging
- the benchmark harness used to compare speed and fidelity

## 1. Current State

The regularized imaging stack now consists of:

- [operators.py](../operators.py)
  - shared `SnapshotNufftOperator`
- [regularizers.py](../regularizers.py)
  - scalar soft thresholding
  - positivity thresholding
  - built-in orthonormal Haar transform
- [solvers.py](../solvers.py)
  - direct least squares
  - image-domain $L_1$
  - Haar-wavelet sparsity
  - smoothed-TV imaging
- [cs_imaging_tkb.py](../scripts/cs_imaging_tkb.py)
  - `--prior l1`
  - `--prior wavelet`
- [tv_imaging_tkb.py](../scripts/tv_imaging_tkb.py)
  - TV-specific entry point
- [run_reconstruction_benchmarks.py](../benchmark/run_reconstruction_benchmarks.py)
  - speed/fidelity comparison

This is a significant expansion over the earlier state, where the repo only had:

- forward NUFFT
- adjoint NUFFT
- dirty beam
- a basic least-squares iterative inversion

## 2. Imaging Model

Let:

- $x$ be the image
- $y$ be the measured visibilities
- $A$ be the snapshot NUFFT operator
- $W$ be an optional diagonal residual-weight operator

The core smooth data term is:

$$
f(x) = \frac12 \left\| W(Ax-y) \right\|_2^2
$$

The gradient of the smooth term is:

$$
\nabla f(x) = A^H W^H W (Ax-y)
$$

For real diagonal weights:

$$
\nabla f(x) = A^H \left( w^2 \odot (Ax-y) \right)
$$

In the code, this is exposed through:

- `forward`
- `adjoint`
- `normal`
- `rhs`

so the solvers do not need to know about FITS headers, `ktraj`, or Hermitian duplication.

## 3. Shared Operator Layer

The shared operator is [SnapshotNufftOperator](../operators.py).

It centralizes:

- `ktraj`
- `KbNufft`
- `KbNufftAdjoint`
- residual weights
- Hermitian augmentation
- normal-operator evaluation
- Toeplitz normal-operator approximation

### 3.1 Hermitian augmentation

When enabled:

$$
(u, v, y) \mapsto \left[(u, v, y),\; (-u, -v, \overline{y})\right]
$$

This is applied once during operator construction, so it is not accidentally duplicated by different scripts.

### 3.2 Toeplitz path

When `use_toeplitz=True`, the operator precomputes a Toeplitz kernel using:

$$
T \approx A^H W^H W A
$$

and evaluates the normal operator through `torchkbnufft.ToepNufft`.

The canonical mathematical definition is still:

$$
A^H W^H W A x
$$

Toeplitz is an acceleration path, not a redefinition of the model.

## 4. Image-Domain $L_1$ Sparse Imaging

The first compressed-sensing path is implemented in [cs_imaging_tkb.py](../scripts/cs_imaging_tkb.py) with:

```bash
--prior l1
```

The objective is:

$$
\min_x \frac12 \left\| W(Ax-y) \right\|_2^2 + \lambda_1 \|x\|_1
$$

and with positivity:

$$
\min_{x \ge 0}
\frac12 \left\| W(Ax-y) \right\|_2^2 + \lambda_1 \|x\|_1
$$

### 4.1 Proximal operator without positivity

$$
\mathrm{prox}_{\tau \lambda_1 \|\cdot\|_1}(v)
=
\mathrm{sign}(v)\,\max(|v|-\tau\lambda_1, 0)
$$

### 4.2 Proximal operator with positivity

$$
\mathrm{prox}_{\tau(\lambda_1\|\cdot\|_1 + \iota_{x \ge 0})}(v)
=
\max(v-\tau\lambda_1, 0)
$$

### 4.3 Implemented solver modes

- ISTA
- FISTA

The gradient step uses:

$$
v_k = z_k - \tau \nabla f(z_k)
$$

followed by the soft-thresholding proximal step.

## 5. Haar-Wavelet Sparse Imaging

The second sparse path is implemented in [cs_imaging_tkb.py](../scripts/cs_imaging_tkb.py) with:

```bash
--prior wavelet
--wavelet haar
```

Because `PyWavelets` is not installed in the current `lwa` environment, the repo implements an internal orthonormal Haar transform in [regularizers.py](../regularizers.py).

### 5.1 Current wavelet choice

Current built-in wavelet family:

- Haar only

Current decomposition support:

- multi-level

Current wavelet solver support:

- ISTA
- FISTA

### 5.2 Current objective

The wavelet objective is:

$$
\min_x \frac12 \left\| W(Ax-y) \right\|_2^2 + \lambda_w \|\Psi_{\mathrm{detail}} x\|_1
$$

where:

- $\Psi_{\mathrm{detail}} x$ means the stacked Haar detail coefficients
- the low-frequency approximation band is not thresholded in the proximal step

This is a practical first wavelet model:

- it promotes multiscale sparsity in the oscillatory/detail content
- it does not force the coarse approximation band toward zero

### 5.3 Haar transform structure

At each level, the image is split into:

- approximation coefficients
- horizontal detail
- vertical detail
- diagonal detail

The internal transform is orthonormal on each padded-even block. If a dimension is odd, the current implementation pads by replicating the last row or column before the local Haar step, then crops back during inverse reconstruction.

### 5.4 Wavelet proximal step

The wavelet FISTA/ISTA path applies:

1. a gradient step on the data term
2. a Haar transform
3. soft thresholding on detail coefficients only
4. inverse Haar reconstruction
5. optional positivity projection

So the proximal step is:

$$
x_{k+1} =
\Psi^{-1}\!\left(
\mathrm{soft}\!\left(\Psi_{\mathrm{detail}}(v_k), \tau \lambda_w\right),
\Psi_{\mathrm{approx}}(v_k)
\right)
$$

with optional:

$$
x_{k+1} \leftarrow \max(x_{k+1}, 0)
$$

## 6. Smoothed-TV Imaging

TV imaging is now implemented in [tv_imaging_tkb.py](../scripts/tv_imaging_tkb.py).

This is the first regularized solver aimed more directly at extended structure.

### 6.1 Current TV objective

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

This is not yet the exact nonsmooth TV problem from a Chambolle-Pock or ADMM solver. It is a differentiable approximation:

- easier to implement
- compatible with the current explicit-gradient code path
- suitable as a first serious TV milestone

### 6.2 TV gradient

The implementation computes forward differences:

$$
D_x x,\quad D_y x
$$

then forms:

$$
\sqrt{(D_x x)^2 + (D_y x)^2 + \varepsilon}
$$

and uses the divergence of the normalized gradient field as the TV gradient contribution.

### 6.3 Current TV solver modes

- gradient descent
- Adam

Current positivity handling:

$$
x \leftarrow \max(x, 0)
$$

after each update.

## 7. Toeplitz Acceleration In The Solvers

The direct least-squares, image-domain $L_1$, Haar-wavelet, and TV solvers all now use:

$$
\mathrm{normal}(x)
$$

from the shared operator.

That means:

- if Toeplitz is disabled, the solver uses explicit $A^H W^H W A$
- if Toeplitz is enabled, the same solver API transparently switches to the fast Toeplitz normal path

This is the main Step 3 milestone from the roadmap:

- solver APIs did not change
- acceleration is centralized in the operator

## 8. Current Solver Interfaces

### 8.1 Direct least squares

Entry point:

- [direct_minimization_tkb.py](../scripts/direct_minimization_tkb.py)

Current implemented options include:

- `--solver gd|cg|adam`
- `--lambda-l2`
- `--weights`
- `--positivity`
- `--use-toeplitz`

### 8.2 Sparse imaging

Entry point:

- [cs_imaging_tkb.py](../scripts/cs_imaging_tkb.py)

Current implemented options include:

- `--prior l1|wavelet`
- `--solver ista|fista`
- `--lambda-l1`
- `--lambda-wavelet`
- `--wavelet haar`
- `--wavelet-levels`
- `--positivity`
- `--use-toeplitz`

### 8.3 TV imaging

Entry point:

- [tv_imaging_tkb.py](../scripts/tv_imaging_tkb.py)

Current implemented options include:

- `--solver gd|adam`
- `--lambda-tv`
- `--tv-epsilon`
- `--positivity`
- `--use-toeplitz`

## 9. Benchmark Harness

The benchmark script is:

- [run_reconstruction_benchmarks.py](../benchmark/run_reconstruction_benchmarks.py)

It benchmarks:

- adjoint
- direct CG
- image-domain $L_1$ FISTA
- Haar-wavelet FISTA
- TV gradient descent

It evaluates:

- runtime
- image RMSE after optimal linear scaling to the padded template image
- normalized RMSE
- mean absolute visibility residual
- final objective value

Current outputs:

- CSV summary
- JSON summary
- runtime vs image RMSE plot
- runtime vs visibility-residual plot

These are written to:

- `benchmark/results/`

and are ignored by git.

## 10. What Has Been Done Relative To The Roadmap

### Step 1. One shared operator class

Done in first strong form.

Implemented:

- shared forward model
- shared adjoint
- shared weighting path
- shared Hermitian handling
- shared normal-operator evaluation
- older scripts refactored to use the shared operator

### Step 2. Weighted direct minimization

Done in first strong form.

Implemented:

- least-squares direct minimization
- L2 stabilization
- projected positivity for gradient-based methods
- timing and residual diagnostics

### Step 3. Toeplitz acceleration

Done in first strong form.

Implemented:

- Toeplitz kernel construction
- Toeplitz `normal()` path
- use from direct, sparse, wavelet, and TV solvers

Operational caution:

- Toeplitz jobs are memory heavier on this GPU
- sequential benchmarking is safer than parallel benchmarking

### Step 4. Positivity + TV

Done in first practical form.

Implemented:

- positivity projection
- smoothed isotropic TV objective
- TV CLI

Still missing:

- Chambolle-Pock / PDHG / ADMM-style nonsmooth TV solver

### Step 5. Wavelet sparsity

Done in first practical form.

Implemented:

- built-in Haar wavelet transform
- multi-level Haar detail shrinkage
- wavelet ISTA/FISTA path

Still missing:

- broader wavelet families such as `db4`
- wavelet + TV mixed-prior solver

## 11. Remaining Gaps

The most important next gaps are:

- true natural / uniform weighting rules
- primal-dual or ADMM TV
- wavelet + TV mixed priors
- more wavelet families
- better benchmark suites and larger parameter sweeps

So the repo now contains a real inverse-problem framework skeleton, not just a forward/adjoint demo, but the more research-grade regularization methods are still ahead.
