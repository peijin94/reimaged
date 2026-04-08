from __future__ import annotations

from astropy.io import fits
import numpy as np
import torch
import torchkbnufft as tkbn

from scripts.radio_utils import hermitian_augment_uv_vis, visibility_ktraj_from_uv


def _complex_dtype_from_arg(dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    if dtype not in (torch.complex64, torch.complex128):
        raise ValueError(f"Expected a complex torch dtype, got {dtype}.")
    return dtype


def _real_dtype_from_complex(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype == torch.complex64 else torch.float64


class SnapshotNufftOperator:
    def __init__(
        self,
        image_shape: tuple[int, int],
        ktraj: np.ndarray,
        device: torch.device | str,
        dtype: torch.dtype | str = torch.complex64,
        weights: np.ndarray | torch.Tensor | None = None,
        hermitian: bool = False,
        base_sample_count: int | None = None,
        use_toeplitz: bool = False,
        toeplitz_kernel: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        self.image_shape = tuple(int(v) for v in image_shape)
        self.device = torch.device(device)
        self.complex_dtype = _complex_dtype_from_arg(dtype)
        self.real_dtype = _real_dtype_from_complex(self.complex_dtype)
        self.module_dtype = self.real_dtype
        self.hermitian = bool(hermitian)
        self.use_toeplitz = bool(use_toeplitz)
        self.toeplitz_kernel = toeplitz_kernel

        ktraj_array = np.asarray(ktraj, dtype=np.float32)
        if ktraj_array.ndim != 2 or ktraj_array.shape[0] != 2:
            raise ValueError(f"ktraj must have shape (2, nsamp), got {ktraj_array.shape}.")
        self.ktraj_tensor = torch.as_tensor(ktraj_array, dtype=torch.float32, device=self.device)
        self.num_samples = int(self.ktraj_tensor.shape[1])
        self.base_sample_count = int(base_sample_count or self.num_samples)

        self.nufft = tkbn.KbNufft(im_size=self.image_shape, device=self.device, dtype=self.module_dtype)
        self.adjoint_nufft = tkbn.KbNufftAdjoint(
            im_size=self.image_shape,
            device=self.device,
            dtype=self.module_dtype,
        )
        self.residual_weights = self._prepare_weights(weights)
        self.toep_nufft = tkbn.ToepNufft() if self.use_toeplitz else None
        self.toeplitz_kernel = self._prepare_toeplitz_kernel(toeplitz_kernel)

    @classmethod
    def from_uv(
        cls,
        image_shape: tuple[int, int],
        u_lambda: np.ndarray,
        v_lambda: np.ndarray,
        header: fits.Header,
        device: torch.device | str,
        dtype: torch.dtype | str = torch.complex64,
        weights: np.ndarray | torch.Tensor | None = None,
        hermitian: bool = False,
        use_toeplitz: bool = False,
        toeplitz_kernel: torch.Tensor | np.ndarray | None = None,
    ) -> "SnapshotNufftOperator":
        u_array = np.asarray(u_lambda, dtype=float).reshape(-1)
        v_array = np.asarray(v_lambda, dtype=float).reshape(-1)
        if u_array.shape != v_array.shape:
            raise ValueError("u_lambda and v_lambda must have the same shape.")

        base_sample_count = int(u_array.size)
        if hermitian:
            u_array, v_array, _ = hermitian_augment_uv_vis(u_array, v_array)

        ktraj = visibility_ktraj_from_uv(u_array, v_array, header)
        return cls(
            image_shape=image_shape,
            ktraj=ktraj,
            device=device,
            dtype=dtype,
            weights=weights,
            hermitian=hermitian,
            base_sample_count=base_sample_count,
            use_toeplitz=use_toeplitz,
            toeplitz_kernel=toeplitz_kernel,
        )

    def _prepare_weights(self, weights: np.ndarray | torch.Tensor | None) -> torch.Tensor:
        if weights is None:
            return torch.ones((1, 1, self.num_samples), dtype=self.real_dtype, device=self.device)

        weight_tensor = torch.as_tensor(weights, dtype=self.real_dtype, device=self.device).reshape(-1)
        if self.hermitian and weight_tensor.numel() == self.base_sample_count:
            weight_tensor = torch.cat([weight_tensor, weight_tensor], dim=0)
        if weight_tensor.numel() != self.num_samples:
            raise ValueError(
                f"Expected {self.num_samples} residual weights, got {weight_tensor.numel()}."
            )
        return weight_tensor.reshape(1, 1, self.num_samples)

    def _prepare_toeplitz_kernel(
        self,
        toeplitz_kernel: torch.Tensor | np.ndarray | None,
    ) -> torch.Tensor | None:
        if not self.use_toeplitz:
            return None

        if toeplitz_kernel is not None:
            return torch.as_tensor(
                toeplitz_kernel,
                dtype=self.complex_dtype,
                device=self.device,
            )

        kernel_weights = self.residual_weights.reshape(1, -1).square().to(self.real_dtype)
        return tkbn.calc_toeplitz_kernel(
            self.ktraj_tensor,
            im_size=self.image_shape,
            weights=kernel_weights,
            norm="ortho",
        ).to(device=self.device, dtype=self.complex_dtype)

    def as_image_tensor(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        tensor = torch.as_tensor(image, device=self.device)
        if tensor.ndim == 2:
            tensor = tensor[None, None, :, :]
        if tensor.ndim != 4 or tensor.shape[:2] != (1, 1):
            raise ValueError(
                f"Image tensor must have shape (ny, nx) or (1, 1, ny, nx), got {tuple(tensor.shape)}."
            )
        if tuple(int(v) for v in tensor.shape[-2:]) != self.image_shape:
            raise ValueError(
                f"Expected image shape {self.image_shape}, got {tuple(int(v) for v in tensor.shape[-2:])}."
            )
        if tensor.dtype in (torch.float32, torch.float64):
            tensor = tensor.to(self.real_dtype).to(self.complex_dtype)
        else:
            tensor = tensor.to(self.complex_dtype)
        return tensor

    def as_visibility_tensor(self, vis: np.ndarray | torch.Tensor) -> torch.Tensor:
        tensor = torch.as_tensor(vis, dtype=self.complex_dtype, device=self.device)
        if tensor.ndim == 1:
            if self.hermitian and tensor.numel() == self.base_sample_count:
                tensor = torch.cat([tensor, torch.conj(tensor)], dim=0)
            tensor = tensor.reshape(1, 1, -1)
        if tensor.ndim != 3 or tensor.shape[:2] != (1, 1):
            raise ValueError(
                f"Visibility tensor must have shape (nsamp,) or (1, 1, nsamp), got {tuple(tensor.shape)}."
            )
        if int(tensor.shape[-1]) != self.num_samples:
            raise ValueError(
                f"Expected {self.num_samples} visibility samples, got {int(tensor.shape[-1])}."
            )
        return tensor

    def forward(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        return self.nufft(self.as_image_tensor(image), self.ktraj_tensor, norm="ortho")

    def adjoint(self, vis: np.ndarray | torch.Tensor) -> torch.Tensor:
        return self.adjoint_nufft(self.as_visibility_tensor(vis), self.ktraj_tensor, norm="ortho")

    def apply_residual_weights(self, vis: torch.Tensor) -> torch.Tensor:
        vis_tensor = self.as_visibility_tensor(vis)
        return vis_tensor * self.residual_weights.to(self.complex_dtype)

    def apply_weights(self, vis: torch.Tensor) -> torch.Tensor:
        return self.apply_residual_weights(vis)

    def apply_normal_weights(self, vis: torch.Tensor) -> torch.Tensor:
        vis_tensor = self.as_visibility_tensor(vis)
        return vis_tensor * self.residual_weights.square().to(self.complex_dtype)

    def data_residual(
        self,
        image: np.ndarray | torch.Tensor,
        target_vis: np.ndarray | torch.Tensor,
        weighted: bool = False,
    ) -> torch.Tensor:
        residual = self.forward(image) - self.as_visibility_tensor(target_vis)
        if weighted:
            return self.apply_residual_weights(residual)
        return residual

    def weighted_data_fidelity(
        self,
        pred_vis: np.ndarray | torch.Tensor,
        target_vis: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        residual = self.as_visibility_tensor(pred_vis) - self.as_visibility_tensor(target_vis)
        weighted_residual = self.apply_residual_weights(residual)
        return 0.5 * torch.sum(torch.abs(weighted_residual) ** 2)

    def normal(self, image: np.ndarray | torch.Tensor, l2_lambda: float = 0.0) -> torch.Tensor:
        image_tensor = self.as_image_tensor(image)
        if self.toeplitz_kernel is not None and self.toep_nufft is not None:
            normal_term = self.toep_nufft(image_tensor, self.toeplitz_kernel, norm="ortho")
        else:
            normal_term = self.adjoint(self.apply_normal_weights(self.forward(image_tensor)))
        if l2_lambda:
            normal_term = normal_term + float(l2_lambda) * image_tensor
        return normal_term

    def rhs(self, target_vis: np.ndarray | torch.Tensor) -> torch.Tensor:
        return self.adjoint(self.apply_normal_weights(target_vis))
