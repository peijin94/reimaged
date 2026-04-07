from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch

from operators import SnapshotNufftOperator
from regularizers import l1_penalty, positivity_soft_threshold, soft_threshold


@dataclass
class DirectMinimizationResult:
    image: torch.Tensor
    pred_vis: torch.Tensor
    dirty_init: torch.Tensor
    losses: np.ndarray
    data_fidelity: np.ndarray
    l2_penalty: np.ndarray
    weighted_chi_square: np.ndarray
    iteration_times_s: np.ndarray
    cumulative_times_s: np.ndarray
    total_runtime_s: float
    iterations_run: int
    solver: str
    step_size: float | None
    estimated_lipschitz: float | None


@dataclass
class CompressedSensingResult:
    image: torch.Tensor
    pred_vis: torch.Tensor
    dirty_init: torch.Tensor
    losses: np.ndarray
    data_fidelity: np.ndarray
    l1_penalty: np.ndarray
    weighted_chi_square: np.ndarray
    iteration_times_s: np.ndarray
    cumulative_times_s: np.ndarray
    total_runtime_s: float
    iterations_run: int
    solver: str
    step_size: float
    estimated_lipschitz: float
    lambda_l1: float
    positivity: bool


def _image_l2_penalty(image_real: torch.Tensor, l2_lambda: float) -> torch.Tensor:
    if l2_lambda == 0.0:
        return torch.zeros((), dtype=image_real.dtype, device=image_real.device)
    return 0.5 * float(l2_lambda) * torch.sum(image_real.square())


def _project_real_image(image_real: torch.Tensor, positivity: bool) -> torch.Tensor:
    if positivity:
        return torch.clamp(image_real, min=0.0)
    return image_real


def build_initial_image(
    operator: SnapshotNufftOperator,
    target_vis: np.ndarray | torch.Tensor,
    init: str,
    positivity: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if init == "adjoint":
        dirty_init = torch.real(operator.adjoint(target_vis))
    elif init == "zeros":
        dirty_init = torch.zeros((1, 1) + operator.image_shape, dtype=operator.real_dtype, device=operator.device)
    else:
        raise ValueError(f"Unsupported init mode: {init}")
    image_init = _project_real_image(dirty_init.clone(), positivity=positivity)
    return image_init, dirty_init


def evaluate_weighted_least_squares(
    operator: SnapshotNufftOperator,
    image_real: torch.Tensor,
    target_vis: np.ndarray | torch.Tensor,
    l2_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_vis = operator.forward(image_real)
    data_fidelity = operator.weighted_data_fidelity(pred_vis, target_vis)
    l2_penalty = _image_l2_penalty(image_real, l2_lambda=l2_lambda)
    total_loss = data_fidelity + l2_penalty
    return pred_vis, data_fidelity, l2_penalty, total_loss


def estimate_normal_operator_norm(
    operator: SnapshotNufftOperator,
    power_iters: int = 4,
    l2_lambda: float = 0.0,
) -> float:
    x = torch.randn((1, 1) + operator.image_shape, dtype=operator.real_dtype, device=operator.device)
    x = x / torch.linalg.norm(x)

    for _ in range(max(1, power_iters)):
        x = torch.real(operator.normal(x, l2_lambda=l2_lambda))
        norm_x = torch.linalg.norm(x)
        norm_x_value = float(norm_x.detach().cpu().item())
        if norm_x_value == 0.0:
            return 1.0
        x = x / norm_x

    ax = torch.real(operator.normal(x, l2_lambda=l2_lambda))
    numerator = torch.sum(x * ax)
    denominator = torch.sum(x.square())
    lipschitz = float((numerator / denominator).detach().cpu().item())
    return max(lipschitz, 1e-12)


def _record_state(
    operator: SnapshotNufftOperator,
    image_real: torch.Tensor,
    target_vis: np.ndarray | torch.Tensor,
    l2_lambda: float,
    losses: list[float],
    data_terms: list[float],
    l2_terms: list[float],
    chi_squares: list[float],
) -> torch.Tensor:
    with torch.no_grad():
        pred_vis, data_fidelity, l2_penalty, total_loss = evaluate_weighted_least_squares(
            operator=operator,
            image_real=image_real,
            target_vis=target_vis,
            l2_lambda=l2_lambda,
        )
    losses.append(float(total_loss.detach().cpu().item()))
    data_terms.append(float(data_fidelity.detach().cpu().item()))
    l2_terms.append(float(l2_penalty.detach().cpu().item()))
    chi_squares.append(float((2.0 * data_fidelity).detach().cpu().item()))
    return pred_vis


def solve_weighted_least_squares(
    operator: SnapshotNufftOperator,
    target_vis: np.ndarray | torch.Tensor,
    solver: str = "gd",
    init: str = "adjoint",
    iterations: int = 12,
    l2_lambda: float = 0.0,
    positivity: bool = False,
    step_size: float | None = None,
    learning_rate: float = 0.05,
    power_iters: int = 4,
    step_scale: float = 0.9,
    cg_tolerance: float = 1e-6,
) -> DirectMinimizationResult:
    solver = solver.lower()
    if solver not in {"gd", "cg", "adam"}:
        raise ValueError(f"Unsupported solver: {solver}")
    if positivity and solver == "cg":
        raise ValueError("Projected positivity is not supported with conjugate gradient.")

    target_vis_tensor = operator.as_visibility_tensor(target_vis)
    image_real, dirty_init = build_initial_image(
        operator=operator,
        target_vis=target_vis_tensor,
        init=init,
        positivity=positivity,
    )

    losses: list[float] = []
    data_terms: list[float] = []
    l2_terms: list[float] = []
    chi_squares: list[float] = []
    iteration_times_s: list[float] = []

    pred_vis = _record_state(
        operator=operator,
        image_real=image_real,
        target_vis=target_vis_tensor,
        l2_lambda=l2_lambda,
        losses=losses,
        data_terms=data_terms,
        l2_terms=l2_terms,
        chi_squares=chi_squares,
    )

    estimated_lipschitz: float | None = None
    resolved_step_size = step_size
    run_start = time.perf_counter()

    if solver == "gd":
        if resolved_step_size is None:
            estimated_lipschitz = estimate_normal_operator_norm(
                operator=operator,
                power_iters=power_iters,
                l2_lambda=l2_lambda,
            )
            resolved_step_size = step_scale / estimated_lipschitz

        for _ in range(iterations):
            iter_start = time.perf_counter()
            residual = operator.forward(image_real) - target_vis_tensor
            grad = torch.real(operator.adjoint(operator.apply_normal_weights(residual))) + float(l2_lambda) * image_real
            image_real = image_real - float(resolved_step_size) * grad
            image_real = _project_real_image(image_real, positivity=positivity)
            pred_vis = _record_state(
                operator=operator,
                image_real=image_real,
                target_vis=target_vis_tensor,
                l2_lambda=l2_lambda,
                losses=losses,
                data_terms=data_terms,
                l2_terms=l2_terms,
                chi_squares=chi_squares,
            )
            iteration_times_s.append(time.perf_counter() - iter_start)

    elif solver == "adam":
        image_param = torch.nn.Parameter(image_real.clone())
        optimizer = torch.optim.Adam([image_param], lr=learning_rate)

        for _ in range(iterations):
            iter_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            _pred_vis, _data_fidelity, _l2_penalty, total_loss = evaluate_weighted_least_squares(
                operator=operator,
                image_real=image_param,
                target_vis=target_vis_tensor,
                l2_lambda=l2_lambda,
            )
            total_loss.backward()
            optimizer.step()
            with torch.no_grad():
                image_param.copy_(_project_real_image(image_param, positivity=positivity))
            pred_vis = _record_state(
                operator=operator,
                image_real=image_param.detach(),
                target_vis=target_vis_tensor,
                l2_lambda=l2_lambda,
                losses=losses,
                data_terms=data_terms,
                l2_terms=l2_terms,
                chi_squares=chi_squares,
            )
            iteration_times_s.append(time.perf_counter() - iter_start)
        image_real = image_param.detach()

    else:
        def normal_real(x_real: torch.Tensor) -> torch.Tensor:
            return torch.real(operator.normal(x_real, l2_lambda=l2_lambda))

        b = torch.real(operator.rhs(target_vis_tensor))
        x = image_real.clone()
        r = b - normal_real(x)
        p = r.clone()
        rs_old = torch.sum(r * r)
        rs0_value = float(rs_old.detach().cpu().item())

        iterations_run = 0
        for _ in range(iterations):
            iter_start = time.perf_counter()
            mp = normal_real(p)
            denom = torch.sum(p * mp)
            denom_value = float(denom.detach().cpu().item())
            if abs(denom_value) < 1e-20:
                break

            alpha = rs_old / denom
            x = x + alpha * p
            r = r - alpha * mp
            rs_new = torch.sum(r * r)
            image_real = x
            pred_vis = _record_state(
                operator=operator,
                image_real=image_real,
                target_vis=target_vis_tensor,
                l2_lambda=l2_lambda,
                losses=losses,
                data_terms=data_terms,
                l2_terms=l2_terms,
                chi_squares=chi_squares,
            )
            iteration_times_s.append(time.perf_counter() - iter_start)
            iterations_run += 1

            if rs0_value > 0.0 and float(torch.sqrt(rs_new).detach().cpu().item()) <= cg_tolerance * np.sqrt(rs0_value):
                rs_old = rs_new
                break

            beta = rs_new / rs_old
            p = r + beta * p
            rs_old = rs_new

        iterations = iterations_run

    total_runtime_s = time.perf_counter() - run_start
    iteration_times_array = np.array(iteration_times_s, dtype=float)
    cumulative_times_s = np.cumsum(iteration_times_array)

    return DirectMinimizationResult(
        image=image_real.detach(),
        pred_vis=pred_vis.detach(),
        dirty_init=dirty_init.detach(),
        losses=np.array(losses, dtype=float),
        data_fidelity=np.array(data_terms, dtype=float),
        l2_penalty=np.array(l2_terms, dtype=float),
        weighted_chi_square=np.array(chi_squares, dtype=float),
        iteration_times_s=iteration_times_array,
        cumulative_times_s=cumulative_times_s,
        total_runtime_s=total_runtime_s,
        iterations_run=iterations,
        solver=solver,
        step_size=resolved_step_size,
        estimated_lipschitz=estimated_lipschitz,
    )


def solve_l1_sparse_imaging(
    operator: SnapshotNufftOperator,
    target_vis: np.ndarray | torch.Tensor,
    solver: str = "fista",
    init: str = "adjoint",
    iterations: int = 20,
    lambda_l1: float = 1e-2,
    positivity: bool = False,
    step_size: float | None = None,
    power_iters: int = 4,
    step_scale: float = 0.9,
) -> CompressedSensingResult:
    solver = solver.lower()
    if solver not in {"ista", "fista"}:
        raise ValueError(f"Unsupported CS solver: {solver}")
    if lambda_l1 < 0.0:
        raise ValueError(f"lambda_l1 must be nonnegative, got {lambda_l1}.")

    target_vis_tensor = operator.as_visibility_tensor(target_vis)
    image_real, dirty_init = build_initial_image(
        operator=operator,
        target_vis=target_vis_tensor,
        init=init,
        positivity=positivity,
    )

    estimated_lipschitz = estimate_normal_operator_norm(
        operator=operator,
        power_iters=power_iters,
        l2_lambda=0.0,
    )
    resolved_step_size = float(step_size) if step_size is not None else step_scale / estimated_lipschitz

    if positivity:
        prox = positivity_soft_threshold
    else:
        prox = soft_threshold

    losses: list[float] = []
    data_terms: list[float] = []
    l1_terms: list[float] = []
    chi_squares: list[float] = []
    iteration_times_s: list[float] = []

    def record_state(current_image: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            pred_vis = operator.forward(current_image)
            data_fidelity = operator.weighted_data_fidelity(pred_vis, target_vis_tensor)
            l1_term = float(lambda_l1) * l1_penalty(current_image)
            total_loss = data_fidelity + l1_term
        losses.append(float(total_loss.detach().cpu().item()))
        data_terms.append(float(data_fidelity.detach().cpu().item()))
        l1_terms.append(float(l1_term.detach().cpu().item()))
        chi_squares.append(float((2.0 * data_fidelity).detach().cpu().item()))
        return pred_vis

    pred_vis = record_state(image_real)
    run_start = time.perf_counter()

    y = image_real.clone()
    t_value = 1.0

    for _ in range(iterations):
        iter_start = time.perf_counter()
        residual = operator.forward(y) - target_vis_tensor
        grad = torch.real(operator.adjoint(operator.apply_normal_weights(residual)))
        x_next = prox(y - resolved_step_size * grad, resolved_step_size * float(lambda_l1))

        if solver == "fista":
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_value * t_value))
            y = x_next + ((t_value - 1.0) / t_next) * (x_next - image_real)
            t_value = t_next
        else:
            y = x_next

        image_real = x_next
        pred_vis = record_state(image_real)
        iteration_times_s.append(time.perf_counter() - iter_start)

    total_runtime_s = time.perf_counter() - run_start
    iteration_times_array = np.array(iteration_times_s, dtype=float)
    cumulative_times_s = np.cumsum(iteration_times_array)

    return CompressedSensingResult(
        image=image_real.detach(),
        pred_vis=pred_vis.detach(),
        dirty_init=dirty_init.detach(),
        losses=np.array(losses, dtype=float),
        data_fidelity=np.array(data_terms, dtype=float),
        l1_penalty=np.array(l1_terms, dtype=float),
        weighted_chi_square=np.array(chi_squares, dtype=float),
        iteration_times_s=iteration_times_array,
        cumulative_times_s=cumulative_times_s,
        total_runtime_s=total_runtime_s,
        iterations_run=iterations,
        solver=solver,
        step_size=resolved_step_size,
        estimated_lipschitz=estimated_lipschitz,
        lambda_l1=float(lambda_l1),
        positivity=positivity,
    )
