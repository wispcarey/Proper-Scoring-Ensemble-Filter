"""PyTorch implementation of the stochastic-map ensemble filter.

Algorithm reference: Baptista, Spantini, and Marzouk, *Adaptive Nonlinear
Ensemble Filtering Using Monotone Transport Maps* (arXiv:1907.00389).  The
implementation is numerically cross-checked against the authors' GPL-3.0
MATLAB reference at https://github.com/map-filters/stochasticMaps.

The filter learns a lower-triangular monotone transport from samples of the
joint forecast/observation law to a standard Gaussian reference.  A posterior
sample is obtained by keeping the reference coordinates of each forecast
member, replacing the (identity) observation coordinate by the realized
observation, and inverting the triangular map.

The implementation is deliberately self contained.  It supports the sparse
map used for hard localization: states farther than ``localization_radius``
from the scalar observation have identity map components, while off-diagonal
state dependencies beyond the same radius are removed exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, List, Optional, Sequence, Tuple

import torch


Tensor = torch.Tensor
_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _as_batched_ensemble(x: Tensor) -> Tuple[Tensor, bool]:
    if x.ndim == 2:
        return x.unsqueeze(0), True
    if x.ndim != 3:
        raise ValueError(
            "forecast_ensemble must have shape [N, D] or [B, N, D], "
            f"but received {tuple(x.shape)}."
        )
    return x, False


def _as_batched_observation(y: Tensor, batch_size: int) -> Tensor:
    y = torch.as_tensor(y)
    if y.ndim == 0:
        y = y.reshape(1, 1)
    elif y.ndim == 1:
        if batch_size == 1:
            y = y.unsqueeze(0)
        elif y.numel() == batch_size:
            y = y.unsqueeze(-1)
        else:
            raise ValueError(
                "A one-dimensional observation must have one value per batch "
                "or be used with a single batch."
            )
    elif y.ndim != 2:
        raise ValueError(
            "observation_y must have shape [O] or [B, O], "
            f"but received {tuple(y.shape)}."
        )
    if y.shape[0] != batch_size:
        raise ValueError(
            f"Observation batch size {y.shape[0]} does not match ensemble batch size {batch_size}."
        )
    return y


def _noise_scale(
    sigma_y: float | Tensor,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    scale = torch.as_tensor(sigma_y, device=device, dtype=dtype)
    if scale.ndim == 0 or scale.numel() == 1:
        scale = scale.reshape(1, 1, 1).expand(batch_size, 1, 1)
    elif scale.ndim == 1 and scale.numel() == batch_size:
        scale = scale.reshape(batch_size, 1, 1)
    elif scale.shape == (batch_size, 1, 1):
        pass
    else:
        raise ValueError(
            "sigma_y must be scalar, [B], or [B, 1, 1], "
            f"but received {tuple(scale.shape)}."
        )
    if not torch.isfinite(scale).all() or (scale < 0).any():
        raise ValueError("sigma_y must be finite and non-negative.")
    return scale


def _randn_like(x: Tensor, generator: Optional[torch.Generator]) -> Tensor:
    if generator is None:
        return torch.randn_like(x)
    return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)


def _reference_quantiles(x: Tensor, probabilities: Tensor) -> Tensor:
    """Match the reference code's type-5 empirical quantiles for [B, N] data."""

    if x.ndim != 2:
        raise ValueError("x must have shape [B, N].")
    probabilities = torch.as_tensor(
        probabilities, device=x.device, dtype=x.dtype
    ).reshape(-1)
    if probabilities.numel() == 0 or (
        (probabilities < 0.0) | (probabilities > 1.0)
    ).any():
        raise ValueError("probabilities must be a non-empty vector in [0, 1].")

    # The MATLAB implementation bundled with stochasticMaps uses
    # h = N*p + 1/2 (Hyndman--Fan type 5), whereas torch.quantile defaults to
    # h = (N-1)*p + 1 (type 7).  The distinction matters at the small ensemble
    # sizes used by the benchmark, so reproduce the original interpolation.
    sorted_x = torch.sort(x, dim=1).values
    sample_count = int(x.shape[1])
    scaled = probabilities * float(sample_count)
    lower_one_based = torch.floor(scaled + 0.5).to(dtype=torch.long)
    fraction = scaled - lower_one_based.to(dtype=x.dtype)
    lower_index = (lower_one_based - 1).clamp(min=0, max=sample_count - 1)
    upper_index = lower_one_based.clamp(min=0, max=sample_count - 1)
    lower = sorted_x.index_select(1, lower_index)
    upper = sorted_x.index_select(1, upper_index)
    return (
        (0.5 - fraction).unsqueeze(0) * lower
        + (0.5 + fraction).unsqueeze(0) * upper
    )


def _equally_spaced_quantiles(x: Tensor, count: int) -> Tensor:
    """Return ``count`` reference-compatible interior quantiles for [B, N]."""

    if count < 1:
        raise ValueError("count must be positive.")
    probabilities = torch.arange(
        1, count + 1, device=x.device, dtype=x.dtype
    ) / float(count + 1)
    return _reference_quantiles(x, probabilities)


def _centers_and_widths(
    x: Tensor,
    count: int,
    *,
    width_scale: float,
    numerical_floor: float,
) -> Tuple[Tensor, Tensor]:
    """Construct empirical-quantile RBF centers and widths for [B, N] data."""

    if count == 1:
        probabilities = torch.tensor([0.25, 0.5, 0.75], device=x.device, dtype=x.dtype)
        quartiles = _reference_quantiles(x, probabilities)
        centers = quartiles[:, 1:2]
        widths = 0.5 * (quartiles[:, 2:3] - quartiles[:, 0:1])
    else:
        centers = _equally_spaced_quantiles(x, count)
        if count == 2:
            spacing = centers[:, 1:2] - centers[:, 0:1]
            widths = spacing.expand(-1, 2).clone()
        else:
            widths = torch.empty_like(centers)
            widths[:, 1:-1] = 0.5 * (centers[:, 2:] - centers[:, :-2])
            widths[:, 0] = centers[:, 1] - centers[:, 0]
            widths[:, -1] = centers[:, -1] - centers[:, -2]

    widths = widths * float(width_scale)
    # Repeated ensemble values can collapse empirical quantiles.  The original
    # parameterization is unchanged away from this numerical edge case.
    fallback = x.std(dim=1, unbiased=False, keepdim=True).clamp_min(numerical_floor)
    widths = torch.where(widths > numerical_floor, widths, fallback)
    return centers, widths


def _normal_pdf_rbf(x: Tensor, centers: Tensor, widths: Tensor) -> Tensor:
    z = (x.unsqueeze(-1) - centers.unsqueeze(1)) / widths.unsqueeze(1)
    return torch.exp(-0.5 * z.square()) / (widths.unsqueeze(1) * _SQRT_2PI)


def _monotone_basis(x: Tensor, centers: Tensor, widths: Tensor) -> Tensor:
    """Integrated-Gaussian monotone basis used by nonlinear diagonals."""

    delta = (
        x.unsqueeze(-1) - centers.unsqueeze(1)
    ) / (widths.unsqueeze(1) * _SQRT_2)
    exp_term = torch.exp(-delta.square())
    displacement = x.unsqueeze(-1) - centers.unsqueeze(1)

    left = 0.5 * (
        displacement[..., :1] * (1.0 - torch.erf(delta[..., :1]))
        - widths[:, None, :1] * math.sqrt(2.0 / math.pi) * exp_term[..., :1]
    )
    middle = 0.5 * (1.0 + torch.erf(delta[..., 1:-1]))
    right = 0.5 * (
        displacement[..., -1:] * (1.0 + torch.erf(delta[..., -1:]))
        + widths[:, None, -1:] * math.sqrt(2.0 / math.pi) * exp_term[..., -1:]
    )
    return torch.cat((left, middle, right), dim=-1)


def _monotone_basis_derivative(x: Tensor, centers: Tensor, widths: Tensor) -> Tensor:
    delta = (
        x.unsqueeze(-1) - centers.unsqueeze(1)
    ) / (widths.unsqueeze(1) * _SQRT_2)
    left = 0.5 * (1.0 - torch.erf(delta[..., :1]))
    middle = torch.exp(-delta[..., 1:-1].square()) / (
        widths[:, None, 1:-1] * _SQRT_2PI
    )
    right = 0.5 * (1.0 + torch.erf(delta[..., -1:]))
    return torch.cat((left, middle, right), dim=-1)


def _safe_column_scale(values: Tensor, floor: float) -> Tuple[Tensor, Tensor]:
    mean = values.mean(dim=1)
    scale = values.std(dim=1, unbiased=False).clamp_min(floor)
    return mean, scale


def _quadratic_objective(
    x: Tensor,
    quadratic: Tensor,
    linear: Tensor,
    derivative_basis: Tensor,
    delta: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    derivative = torch.einsum("bnq,bq->bn", derivative_basis, x)
    derivative = derivative + float(delta) * derivative_basis.sum(dim=-1)
    derivative = derivative.clamp_min(torch.finfo(x.dtype).tiny)

    qx = torch.einsum("bqr,br->bq", quadratic, x)
    objective = (
        0.5 * torch.einsum("bq,bq->b", x, qx)
        + torch.einsum("bq,bq->b", x, linear)
        - torch.log(derivative).mean(dim=1)
    )
    ratio = derivative_basis / derivative.unsqueeze(-1)
    gradient = qx + linear - ratio.mean(dim=1)
    hessian = quadratic + torch.einsum("bnq,bnr->bqr", ratio, ratio) / float(
        derivative_basis.shape[1]
    )
    return objective, gradient, hessian


def _projected_newton(
    quadratic: Tensor,
    derivative_basis: Tensor,
    *,
    regularization: float,
    delta: float,
    max_iterations: int,
    tolerance: float,
) -> Tensor:
    """Batched active-set projected Newton solve on the positive orthant.

    This follows ``tools/projectedNewton.m`` from the reference implementation:
    variables close to an active non-negativity constraint are removed from
    the coupled Newton system, and each batch member gets an independent
    Armijo backtracking search.  A fit that exhausts the iteration budget is
    rejected rather than returning coefficients that need not satisfy the KKT
    conditions.
    """

    max_iterations = int(max_iterations)
    tolerance = float(tolerance)
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and positive.")

    batch_size, basis_count, _ = quadratic.shape
    sample_count = derivative_basis.shape[1]
    eye = torch.eye(
        basis_count, device=quadratic.device, dtype=quadratic.dtype
    ).expand(batch_size, -1, -1)
    quadratic = 0.5 * (quadratic + quadratic.transpose(-1, -2))
    quadratic = quadratic + (float(regularization) / float(sample_count)) * eye
    linear = float(delta) * quadratic.sum(dim=-1)
    coefficients = torch.ones(
        (batch_size, basis_count), device=quadratic.device, dtype=quadratic.dtype
    )

    def _projected_gradient_norm(values: Tensor, gradient: Tensor) -> Tensor:
        projected = torch.where(
            (values == 0.0) & (gradient >= 0.0),
            torch.zeros_like(gradient),
            gradient,
        )
        return torch.linalg.vector_norm(projected, dim=-1)

    objective, gradient, hessian = _quadratic_objective(
        coefficients, quadratic, linear, derivative_basis, delta
    )
    if not (
        torch.isfinite(objective).all()
        and torch.isfinite(gradient).all()
        and torch.isfinite(hessian).all()
    ):
        raise RuntimeError(
            "The stochastic-map diagonal optimization has a non-finite initial objective."
        )

    projected_norm = _projected_gradient_norm(coefficients, gradient)
    gradient_tolerance = projected_norm * tolerance
    relative_objective_change = torch.full_like(objective, tolerance + 1.0)
    converged = projected_norm <= gradient_tolerance

    for _ in range(max_iterations):
        working = ~converged
        if not bool(working.any()):
            break

        projected_step_norm = torch.linalg.vector_norm(
            coefficients - torch.clamp(coefficients - gradient, min=0.0),
            dim=-1,
        )
        epsilon = torch.minimum(
            projected_step_norm,
            projected_step_norm.new_full(projected_step_norm.shape, 0.01),
        )
        active = (
            (coefficients <= epsilon.unsqueeze(-1))
            & (gradient > 0.0)
            & working.unsqueeze(-1)
        )

        # Zero couplings to active variables while retaining their diagonal
        # Hessian entries, exactly as in the reference active-set system.
        free = (~active).to(dtype=hessian.dtype)
        modified_hessian = hessian * free.unsqueeze(-1) * free.unsqueeze(-2)
        modified_hessian = modified_hessian + torch.diag_embed(
            hessian.diagonal(dim1=-2, dim2=-1) * active.to(hessian.dtype)
        )

        direction, solve_info = torch.linalg.solve_ex(
            modified_hessian, gradient.unsqueeze(-1)
        )
        direction = direction.squeeze(-1)
        solve_failed = (solve_info != 0) | (~torch.isfinite(direction)).any(dim=-1)
        if bool(solve_failed.any()):
            fallback = torch.linalg.lstsq(
                modified_hessian[solve_failed],
                gradient[solve_failed].unsqueeze(-1),
            ).solution.squeeze(-1)
            direction = direction.clone()
            direction[solve_failed] = fallback
        direction = torch.where(working.unsqueeze(-1), direction, torch.zeros_like(direction))

        # Independent Armijo searches preserve batching without forcing a
        # difficult member to shorten every other member's Newton step.
        accepted = ~working
        candidate = coefficients
        alpha = torch.ones(batch_size, device=quadratic.device, dtype=quadratic.dtype)
        for _ in range(15):
            trial = torch.clamp(
                coefficients - alpha.unsqueeze(-1) * direction, min=0.0
            )
            trial_objective, _, _ = _quadratic_objective(
                trial, quadratic, linear, derivative_basis, delta
            )
            alpha_direction = alpha.unsqueeze(-1) * direction
            alpha_direction = torch.where(
                active, coefficients - trial, alpha_direction
            )
            armijo_term = 1e-4 * torch.einsum(
                "bq,bq->b", gradient, alpha_direction
            )
            newly_accepted = (
                (~accepted)
                & torch.isfinite(trial_objective)
                & (trial_objective + armijo_term <= objective)
            )
            candidate = torch.where(newly_accepted.unsqueeze(-1), trial, candidate)
            accepted = accepted | newly_accepted
            if bool(accepted.all()):
                break
            alpha = torch.where(accepted, alpha, 0.5 * alpha)

        line_search_failed = working & (~accepted)
        if bool(line_search_failed.any()):
            eligible = (
                (torch.where(active, torch.zeros_like(coefficients), coefficients) > 0.0)
                & (direction > 0.0)
            )
            ratios = torch.where(
                eligible,
                coefficients / direction.clamp_min(torch.finfo(direction.dtype).tiny),
                torch.full_like(coefficients, float("inf")),
            )
            fallback_alpha = ratios.min(dim=-1).values
            fallback_alpha = torch.where(
                torch.isfinite(fallback_alpha),
                fallback_alpha,
                torch.ones_like(fallback_alpha),
            )
            fallback_candidate = torch.clamp(
                coefficients - fallback_alpha.unsqueeze(-1) * direction, min=0.0
            )
            candidate = torch.where(
                line_search_failed.unsqueeze(-1), fallback_candidate, candidate
            )

        old_objective = objective
        coefficients = torch.where(working.unsqueeze(-1), candidate, coefficients)
        objective, gradient, hessian = _quadratic_objective(
            coefficients, quadratic, linear, derivative_basis, delta
        )
        finite_state = (
            torch.isfinite(objective)
            & torch.isfinite(gradient).all(dim=-1)
            & torch.isfinite(hessian).all(dim=(-2, -1))
        )
        if not bool(finite_state.all()):
            failed = torch.nonzero(~finite_state, as_tuple=False).reshape(-1).tolist()
            raise RuntimeError(
                "The stochastic-map diagonal optimization produced non-finite "
                f"state for batch indices {failed}."
            )

        denominator = old_objective.abs().clamp_min(torch.finfo(objective.dtype).tiny)
        relative_objective_change = (objective - old_objective).abs() / denominator
        projected_norm = _projected_gradient_norm(coefficients, gradient)
        converged = converged | (
            (relative_objective_change <= tolerance)
            | (projected_norm <= gradient_tolerance)
        )

    if not bool(converged.all()):
        failed = torch.nonzero(~converged, as_tuple=False).reshape(-1)
        failed_indices = failed.detach().cpu().tolist()
        failed_norms = projected_norm.index_select(0, failed).detach().cpu().tolist()
        failed_changes = (
            relative_objective_change.index_select(0, failed).detach().cpu().tolist()
        )
        raise RuntimeError(
            "The stochastic-map diagonal optimization did not converge within "
            f"{max_iterations} iterations for batch indices {failed_indices}; "
            f"projected-gradient norms={failed_norms}, relative objective "
            f"changes={failed_changes}."
        )

    # The small positive shift is part of the monotonicity parameterization.
    return coefficients + float(delta)


@dataclass
class _FittedMapComponent:
    orders: Tuple[int, ...]
    constant: Tensor
    off_coefficients: Tensor
    off_centers: Tuple[Optional[Tensor], ...]
    off_widths: Tuple[Optional[Tensor], ...]
    diagonal_coefficients: Tensor
    diagonal_centers: Optional[Tensor]
    diagonal_widths: Optional[Tensor]
    identity: bool = False

    def _off_basis(self, previous: Tensor) -> Tensor:
        columns: List[Tensor] = []
        for variable_index, order in enumerate(self.orders[:-1]):
            if order <= 0:
                continue
            values = previous[..., variable_index]
            columns.append(values.unsqueeze(-1))
            if order >= 2:
                centers = self.off_centers[variable_index]
                widths = self.off_widths[variable_index]
                if centers is None or widths is None:
                    raise RuntimeError("Missing RBF parameters for an active off-diagonal basis.")
                columns.append(_normal_pdf_rbf(values, centers, widths))
        if not columns:
            shape = (*previous.shape[:-1], 0)
            return previous.new_empty(shape)
        return torch.cat(columns, dim=-1)

    def _diagonal_basis(self, values: Tensor) -> Tensor:
        if self.orders[-1] == 1:
            return values.unsqueeze(-1)
        if self.diagonal_centers is None or self.diagonal_widths is None:
            raise RuntimeError("Missing nonlinear diagonal basis parameters.")
        return _monotone_basis(values, self.diagonal_centers, self.diagonal_widths)

    def _diagonal_derivative(self, values: Tensor) -> Tensor:
        if self.orders[-1] == 1:
            return torch.ones_like(values).unsqueeze(-1)
        if self.diagonal_centers is None or self.diagonal_widths is None:
            raise RuntimeError("Missing nonlinear diagonal basis parameters.")
        return _monotone_basis_derivative(
            values, self.diagonal_centers, self.diagonal_widths
        )

    def evaluate(self, values: Tensor) -> Tensor:
        if self.identity:
            return values[..., -1]
        off = self._off_basis(values[..., :-1])
        diagonal = self._diagonal_basis(values[..., -1])
        result = self.constant.unsqueeze(-1).expand(-1, values.shape[1])
        if off.shape[-1] > 0:
            result = result + torch.einsum("bnp,bp->bn", off, self.off_coefficients)
        return result + torch.einsum(
            "bnq,bq->bn", diagonal, self.diagonal_coefficients
        )

    def inverse_diagonal(
        self,
        target: Tensor,
        *,
        initial: Optional[Tensor],
        kappa: float,
        bisection_iterations: int,
    ) -> Tensor:
        if self.identity:
            return target
        if self.orders[-1] == 1:
            return target / self.diagonal_coefficients[:, :1]

        assert self.diagonal_centers is not None
        assert self.diagonal_widths is not None
        lower = self.diagonal_centers[:, :1] - float(kappa) * self.diagonal_widths[:, :1]
        upper = self.diagonal_centers[:, -1:] + float(kappa) * self.diagonal_widths[:, -1:]
        lower = lower.expand_as(target).clone()
        upper = upper.expand_as(target).clone()

        # Expand the empirical bracket when conditioning pushes a member into a
        # tail.  This retains monotone inversion instead of clipping the update.
        below = torch.ones_like(target, dtype=torch.bool)
        above = torch.ones_like(target, dtype=torch.bool)
        for _ in range(32):
            lower_value = torch.einsum(
                "bnq,bq->bn", self._diagonal_basis(lower), self.diagonal_coefficients
            )
            upper_value = torch.einsum(
                "bnq,bq->bn", self._diagonal_basis(upper), self.diagonal_coefficients
            )
            below = target < lower_value
            above = target > upper_value
            if not bool((below | above).any()):
                break
            span = (upper - lower).clamp_min(torch.finfo(target.dtype).eps)
            lower = torch.where(below, lower - span, lower)
            upper = torch.where(above, upper + span, upper)

        lower_value = torch.einsum(
            "bnq,bq->bn", self._diagonal_basis(lower), self.diagonal_coefficients
        )
        upper_value = torch.einsum(
            "bnq,bq->bn", self._diagonal_basis(upper), self.diagonal_coefficients
        )
        if bool(((target < lower_value) | (target > upper_value)).any()):
            raise RuntimeError(
                "Could not bracket the nonlinear stochastic-map inverse; "
                "the conditioned target lies outside the numerically reachable tails."
            )

        if initial is not None:
            initial = initial.clamp(min=lower, max=upper)
            initial_value = torch.einsum(
                "bnq,bq->bn",
                self._diagonal_basis(initial),
                self.diagonal_coefficients,
            )
            lower = torch.where(initial_value <= target, initial, lower)
            upper = torch.where(initial_value > target, initial, upper)

        for _ in range(bisection_iterations):
            midpoint = 0.5 * (lower + upper)
            midpoint_value = torch.einsum(
                "bnq,bq->bn",
                self._diagonal_basis(midpoint),
                self.diagonal_coefficients,
            )
            move_lower = midpoint_value <= target
            lower = torch.where(move_lower, midpoint, lower)
            upper = torch.where(move_lower, upper, midpoint)
        return 0.5 * (lower + upper)


def _make_off_basis(
    samples: Tensor,
    orders: Sequence[int],
    *,
    width_scale: float,
    numerical_floor: float,
) -> Tuple[Tensor, Tuple[Optional[Tensor], ...], Tuple[Optional[Tensor], ...]]:
    columns: List[Tensor] = []
    centers_by_variable: List[Optional[Tensor]] = []
    widths_by_variable: List[Optional[Tensor]] = []
    for variable_index, order in enumerate(orders):
        values = samples[..., variable_index]
        if order <= 0:
            centers_by_variable.append(None)
            widths_by_variable.append(None)
            continue
        columns.append(values.unsqueeze(-1))
        if order >= 2:
            centers, widths = _centers_and_widths(
                values,
                order - 1,
                width_scale=width_scale,
                numerical_floor=numerical_floor,
            )
            columns.append(_normal_pdf_rbf(values, centers, widths))
            centers_by_variable.append(centers)
            widths_by_variable.append(widths)
        else:
            centers_by_variable.append(None)
            widths_by_variable.append(None)
    if columns:
        design = torch.cat(columns, dim=-1)
    else:
        design = samples.new_empty((*samples.shape[:2], 0))
    return design, tuple(centers_by_variable), tuple(widths_by_variable)


def _fit_map_component(
    samples: Tensor,
    orders: Sequence[int],
    *,
    width_scale: float,
    regularization: float,
    monotonicity_delta: float,
    numerical_floor: float,
    newton_iterations: int,
    newton_tolerance: float,
) -> _FittedMapComponent:
    orders = tuple(int(order) for order in orders)
    diagonal_order = orders[-1]
    if diagonal_order < 1:
        raise ValueError("Every non-identity component needs a positive diagonal order.")
    batch_size, sample_count, _ = samples.shape

    # With no ridge penalty, the centered empirical regression must have
    # strictly more samples than fitted basis coefficients.  Otherwise the
    # off-diagonal basis can interpolate the diagonal basis exactly, leaving a
    # singular conditional covariance and an arbitrarily large transport.
    # A positive ridge penalty deliberately relaxes this rank requirement.
    off_basis_count = sum(order for order in orders[:-1] if order > 0)
    diagonal_basis_count = 1 if diagonal_order == 1 else diagonal_order + 1
    total_basis_count = off_basis_count + diagonal_basis_count
    if regularization == 0.0 and sample_count <= total_basis_count:
        raise RuntimeError(
            "Unidentifiable stochastic-map component without regularization: "
            f"N={sample_count} must be greater than active off-diagonal basis count "
            f"({off_basis_count}) plus diagonal basis count ({diagonal_basis_count}), "
            f"so this component requires N>={total_basis_count + 1}. "
            f"Component orders are {orders}. Increase the ensemble size, reduce "
            "the localization radius, or use positive regularization."
        )

    off_raw, off_centers, off_widths = _make_off_basis(
        samples[..., :-1],
        orders[:-1],
        width_scale=width_scale,
        numerical_floor=numerical_floor,
    )
    if diagonal_order == 1:
        diagonal_centers = None
        diagonal_widths = None
        diagonal_raw = samples[..., -1:].clone()
        diagonal_derivative_raw = torch.ones_like(diagonal_raw)
    else:
        diagonal_centers, diagonal_widths = _centers_and_widths(
            samples[..., -1],
            diagonal_order + 1,
            width_scale=width_scale,
            numerical_floor=numerical_floor,
        )
        diagonal_raw = _monotone_basis(
            samples[..., -1], diagonal_centers, diagonal_widths
        )
        diagonal_derivative_raw = _monotone_basis_derivative(
            samples[..., -1], diagonal_centers, diagonal_widths
        )

    diagonal_mean, diagonal_scale = _safe_column_scale(diagonal_raw, numerical_floor)
    diagonal_design = (diagonal_raw - diagonal_mean.unsqueeze(1)) / diagonal_scale.unsqueeze(1)
    derivative_design = diagonal_derivative_raw / diagonal_scale.unsqueeze(1)

    off_count = off_raw.shape[-1]
    if off_count:
        off_mean, off_scale = _safe_column_scale(off_raw, numerical_floor)
        off_design = (off_raw - off_mean.unsqueeze(1)) / off_scale.unsqueeze(1)

        # Match the reference implementation's reduced QR exactly, including
        # lambda=0.  Using an SVD pseudoinverse in the unregularized case is
        # algebraically equivalent for a full-rank design but is dramatically
        # slower for the many small float64 systems used by this filter.
        if regularization > 0.0:
            identity = torch.eye(
                off_count, device=samples.device, dtype=samples.dtype
            ).expand(batch_size, -1, -1)
            augmented_off = torch.cat(
                (off_design, math.sqrt(float(regularization)) * identity), dim=1
            )
        else:
            augmented_off = off_design
        q_augmented, r_augmented = torch.linalg.qr(
            augmented_off, mode="reduced"
        )
        q_data = q_augmented[:, :sample_count, :]
        q_data_cross = torch.matmul(q_data.transpose(-1, -2), diagonal_design)
        profile = torch.linalg.solve_triangular(
            r_augmented, q_data_cross, upper=True
        )
        residual = diagonal_design - torch.matmul(off_design, profile)
        quadratic = torch.einsum(
            "bnq,bnr->bqr", residual, residual
        ) / float(sample_count)
    else:
        off_mean = samples.new_empty((batch_size, 0))
        off_scale = samples.new_empty((batch_size, 0))
        profile = samples.new_empty((batch_size, 0, diagonal_design.shape[-1]))
        quadratic = torch.einsum(
            "bnq,bnr->bqr", diagonal_design, diagonal_design
        ) / float(sample_count)

    quadratic = 0.5 * (quadratic + quadratic.transpose(-1, -2))
    if diagonal_order == 1:
        variance = quadratic[:, 0, 0]
        if (variance <= numerical_floor).any() or not torch.isfinite(variance).all():
            raise RuntimeError(
                "Cannot fit a linear stochastic-map component: conditional variance is singular."
            )
        diagonal_normalized_coefficients = variance.rsqrt().unsqueeze(-1)
    else:
        diagonal_normalized_coefficients = _projected_newton(
            quadratic,
            derivative_design,
            regularization=regularization,
            delta=monotonicity_delta,
            max_iterations=newton_iterations,
            tolerance=newton_tolerance,
        )

    off_normalized_coefficients = -torch.einsum(
        "bpq,bq->bp", profile, diagonal_normalized_coefficients
    )
    diagonal_coefficients = diagonal_normalized_coefficients / diagonal_scale
    if off_count:
        off_coefficients = off_normalized_coefficients / off_scale
    else:
        off_coefficients = off_normalized_coefficients
    constant = -torch.einsum(
        "bq,bq->b", diagonal_mean, diagonal_coefficients
    )
    if off_count:
        constant = constant - torch.einsum(
            "bp,bp->b", off_mean, off_coefficients
        )

    tensors_to_check = (constant, off_coefficients, diagonal_coefficients)
    if not all(torch.isfinite(value).all() for value in tensors_to_check):
        raise RuntimeError("Stochastic-map fitting produced non-finite coefficients.")
    return _FittedMapComponent(
        orders=orders,
        constant=constant,
        off_coefficients=off_coefficients,
        off_centers=off_centers,
        off_widths=off_widths,
        diagonal_coefficients=diagonal_coefficients,
        diagonal_centers=diagonal_centers,
        diagonal_widths=diagonal_widths,
    )


@dataclass
class _FittedTriangularMap:
    components: List[_FittedMapComponent]
    kappa: float = 4.0
    bisection_iterations: int = 36

    def forward(self, samples: Tensor) -> Tensor:
        outputs = [
            component.evaluate(samples[..., : component_index + 1])
            for component_index, component in enumerate(self.components)
        ]
        return torch.stack(outputs, dim=-1)

    def inverse(self, reference: Tensor, *, initial: Optional[Tensor] = None) -> Tensor:
        result = torch.empty_like(reference)
        for component_index, component in enumerate(self.components):
            if component.identity:
                result[..., component_index] = reference[..., component_index]
                continue
            previous = result[..., :component_index]
            off_basis = component._off_basis(previous)
            target = reference[..., component_index] - component.constant.unsqueeze(-1)
            if off_basis.shape[-1] > 0:
                target = target - torch.einsum(
                    "bnp,bp->bn", off_basis, component.off_coefficients
                )
            initial_component = None
            if initial is not None:
                initial_component = initial[..., component_index]
            result[..., component_index] = component.inverse_diagonal(
                target,
                initial=initial_component,
                kappa=self.kappa,
                bisection_iterations=self.bisection_iterations,
            )
        return result


def build_stochastic_map_structure(
    state_distances: Tensor,
    state_pairwise_distances: Tensor,
    map_order: int,
    localization_radius: Optional[float],
) -> Tuple[Tuple[Tuple[int, ...], ...], Tensor, Tensor]:
    """Build the sparse triangular structure for one scalar observation.

    Returns ``(orders, permutation, active_state_mask)``.  ``orders[0]`` is
    the identity observation component.  State coordinates are sorted by
    distance to the observed node, with stable index-order tie breaking.
    """

    state_distances = torch.as_tensor(state_distances)
    state_pairwise_distances = torch.as_tensor(
        state_pairwise_distances,
        device=state_distances.device,
        dtype=state_distances.dtype,
    )
    if state_distances.ndim != 1:
        raise ValueError("state_distances must be one-dimensional.")
    state_dimension = state_distances.numel()
    if state_pairwise_distances.shape != (state_dimension, state_dimension):
        raise ValueError(
            "state_pairwise_distances must have shape [D, D], "
            f"but received {tuple(state_pairwise_distances.shape)}."
        )
    map_order = int(map_order)
    if map_order != 2:
        raise ValueError("The paper stochastic-map filter uses map_order=2.")
    if localization_radius is not None:
        localization_radius = float(localization_radius)
        if not math.isfinite(localization_radius) or localization_radius < 0.0:
            raise ValueError("localization_radius must be finite and non-negative, or None.")

    permutation = torch.argsort(state_distances, stable=True)
    sorted_distances = state_distances.index_select(0, permutation)
    if localization_radius is None:
        active_mask = torch.ones(
            state_dimension, dtype=torch.bool, device=state_distances.device
        )
    else:
        active_mask = sorted_distances <= localization_radius

    orders: List[Tuple[int, ...]] = [(1,)]  # data coordinate is exactly identity
    for sorted_index in range(state_dimension):
        if not bool(active_mask[sorted_index]):
            orders.append(tuple([0] * (sorted_index + 1) + [1]))
            continue

        node_i = int(permutation[sorted_index].item())
        component_orders = [map_order if sorted_index == 0 else 0]
        for previous_index in range(sorted_index):
            node_j = int(permutation[previous_index].item())
            within_offdiag_radius = (
                localization_radius is None
                or float(state_pairwise_distances[node_i, node_j].item())
                <= localization_radius
            )
            component_orders.append(map_order if within_offdiag_radius else 0)
        component_orders.append(map_order if sorted_index == 0 else 1)
        orders.append(tuple(component_orders))
    return tuple(orders), permutation, active_mask


@dataclass(frozen=True)
class StochasticMapStructurePlan:
    """Static sparse-map structures shared by repeated analysis steps."""

    structures: Tuple[Tuple[Tuple[int, ...], ...], ...]
    permutations: Tuple[Tensor, ...]
    active_state_masks: Tuple[Tensor, ...]
    state_dimension: int
    observation_dimension: int
    map_order: int
    localization_radius: Optional[float]


def build_stochastic_map_structure_plan(
    state_observation_distances: Tensor,
    state_state_distances: Tensor,
    map_order: int,
    localization_radius: Optional[float],
) -> StochasticMapStructurePlan:
    """Precompute observation-wise structures for static localization geometry."""

    state_observation_distances = torch.as_tensor(state_observation_distances)
    if state_observation_distances.ndim != 2:
        raise ValueError("state_observation_distances must have shape [D, O].")
    state_dimension, observation_dimension = state_observation_distances.shape
    state_state_distances = torch.as_tensor(
        state_state_distances,
        device=state_observation_distances.device,
        dtype=state_observation_distances.dtype,
    )
    if state_state_distances.shape != (state_dimension, state_dimension):
        raise ValueError(
            "state_state_distances must have shape [D, D], "
            f"but received {tuple(state_state_distances.shape)}."
        )

    map_order = int(map_order)
    if map_order != 2:
        raise ValueError("The paper stochastic-map filter uses map_order=2.")
    if localization_radius is not None:
        localization_radius = float(localization_radius)
        if not math.isfinite(localization_radius) or localization_radius < 0.0:
            raise ValueError("localization_radius must be finite and non-negative, or None.")

    structures: List[Tuple[Tuple[int, ...], ...]] = []
    permutations: List[Tensor] = []
    active_state_masks: List[Tensor] = []
    for observation_index in range(observation_dimension):
        structure, permutation, active_mask = build_stochastic_map_structure(
            state_observation_distances[:, observation_index],
            state_state_distances,
            map_order,
            localization_radius,
        )
        structures.append(structure)
        permutations.append(permutation)
        active_state_masks.append(active_mask)

    return StochasticMapStructurePlan(
        structures=tuple(structures),
        permutations=tuple(permutations),
        active_state_masks=tuple(active_state_masks),
        state_dimension=int(state_dimension),
        observation_dimension=int(observation_dimension),
        map_order=map_order,
        localization_radius=localization_radius,
    )


def _fit_triangular_map(
    samples: Tensor,
    structure: Sequence[Sequence[int]],
    *,
    width_scale: float,
    regularization: float,
    monotonicity_delta: float,
    numerical_floor: float,
    newton_iterations: int,
    newton_tolerance: float,
    kappa: float,
    bisection_iterations: int,
) -> _FittedTriangularMap:
    if len(structure) != samples.shape[-1]:
        raise ValueError("Map structure dimension does not match the joint samples.")
    components: List[_FittedMapComponent] = []
    batch_size = samples.shape[0]
    for component_index, raw_orders in enumerate(structure):
        orders = tuple(int(order) for order in raw_orders)
        if len(orders) != component_index + 1:
            raise ValueError("Each triangular component needs one order per input coordinate.")
        identity = component_index == 0 or (
            orders[-1] == 1 and all(order == 0 for order in orders[:-1])
        )
        if identity:
            components.append(
                _FittedMapComponent(
                    orders=orders,
                    constant=samples.new_zeros(batch_size),
                    off_coefficients=samples.new_empty((batch_size, 0)),
                    off_centers=tuple([None] * component_index),
                    off_widths=tuple([None] * component_index),
                    diagonal_coefficients=samples.new_ones((batch_size, 1)),
                    diagonal_centers=None,
                    diagonal_widths=None,
                    identity=True,
                )
            )
            continue
        components.append(
            _fit_map_component(
                samples[..., : component_index + 1],
                orders,
                width_scale=width_scale,
                regularization=regularization,
                monotonicity_delta=monotonicity_delta,
                numerical_floor=numerical_floor,
                newton_iterations=newton_iterations,
                newton_tolerance=newton_tolerance,
            )
        )
    return _FittedTriangularMap(
        components=components,
        kappa=float(kappa),
        bisection_iterations=int(bisection_iterations),
    )


def _unwrap_circle_ensemble(x: Tensor, period: float) -> Tensor:
    """Place each one-dimensional circular ensemble in its largest-gap chart."""

    if x.shape[-1] != 1:
        raise ValueError("Circular stochastic-map geometry currently requires state dimension one.")
    angles = torch.remainder(x[..., 0], period)
    sorted_angles, _ = torch.sort(angles, dim=1)
    wrapped_first = sorted_angles[:, :1] + period
    gaps = torch.cat((sorted_angles[:, 1:], wrapped_first), dim=1) - sorted_angles
    largest_gap = torch.argmax(gaps, dim=1)
    start_index = torch.remainder(largest_gap + 1, angles.shape[1])
    chart_start = sorted_angles.gather(1, start_index.unsqueeze(1))
    unwrapped = torch.remainder(angles - chart_start, period) + chart_start
    return unwrapped.unsqueeze(-1)


def stochastic_map_filter_analysis(
    forecast_ensemble: Tensor,
    observation_y: Tensor,
    observation_operator_ens: Callable[[Tensor], Tensor],
    sigma_y: float | Tensor,
    *,
    map_order: int = 2,
    inflation_factor: float = 1.0,
    localization_radius: Optional[float] = None,
    state_observation_distances: Optional[Tensor] = None,
    state_state_distances: Optional[Tensor] = None,
    observation_state_indices: Optional[Tensor] = None,
    structure_plan: Optional[StochasticMapStructurePlan] = None,
    geometry: str = "euclidean",
    circle_period: float = 1.0,
    generator: Optional[torch.Generator] = None,
    width_scale: float = 2.0,
    regularization: float = 0.0,
    monotonicity_delta: float = 1e-8,
    numerical_floor: float = 1e-10,
    newton_iterations: int = 30,
    newton_tolerance: float = 1e-8,
    inverse_kappa: float = 4.0,
    bisection_iterations: int = 36,
) -> Tuple[Tensor, dict]:
    """Apply a stochastic-map analysis to a batched forecast ensemble.

    Independent scalar observation likelihoods are assimilated sequentially.
    ``inflation_factor`` is a multiplicative anomaly factor used only for the
    samples that fit each map; the uninflated ensemble is transported.  A
    finite localization radius is a strict distance cutoff, never a taper.
    """

    ensemble, squeeze_batch = _as_batched_ensemble(forecast_ensemble)
    if not ensemble.is_floating_point():
        raise TypeError("forecast_ensemble must use a floating-point dtype.")
    if not torch.isfinite(ensemble).all():
        raise ValueError("forecast_ensemble contains non-finite values.")
    original_device = ensemble.device
    original_dtype = ensemble.dtype
    batch_size, ensemble_size, state_dimension = ensemble.shape
    if ensemble_size < 3:
        raise ValueError("Stochastic-map fitting requires at least three ensemble members.")

    observations = _as_batched_observation(observation_y, batch_size).to(
        device=original_device, dtype=original_dtype
    )
    observation_dimension = observations.shape[-1]
    map_order = int(map_order)
    if map_order != 2:
        raise ValueError("The paper stochastic-map filter uses map_order=2.")
    if localization_radius is not None:
        localization_radius = float(localization_radius)
        if not math.isfinite(localization_radius) or localization_radius < 0.0:
            raise ValueError("localization_radius must be finite and non-negative, or None.")
    inflation_factor = float(inflation_factor)
    if not math.isfinite(inflation_factor) or inflation_factor <= 0.0:
        raise ValueError("inflation_factor must be finite and positive.")
    regularization = float(regularization)
    if not math.isfinite(regularization) or regularization < 0.0:
        raise ValueError("regularization must be finite and non-negative.")

    geometry = str(geometry).lower()
    if geometry not in {"euclidean", "circle"}:
        raise ValueError("geometry must be 'euclidean' or 'circle'.")
    if geometry == "circle" and (not math.isfinite(circle_period) or circle_period <= 0.0):
        raise ValueError("circle_period must be finite and positive.")

    if observation_state_indices is None:
        if state_dimension == observation_dimension:
            observation_state_indices = torch.arange(
                observation_dimension, device=original_device
            )
        elif observation_dimension == 1:
            observation_state_indices = torch.zeros(1, dtype=torch.long, device=original_device)
        else:
            raise ValueError(
                "observation_state_indices are required for partial multi-coordinate observations."
            )
    observation_state_indices = torch.as_tensor(
        observation_state_indices, dtype=torch.long, device=original_device
    ).reshape(-1)
    if observation_state_indices.numel() != observation_dimension:
        raise ValueError("observation_state_indices must contain one state index per observation.")
    if ((observation_state_indices < 0) | (observation_state_indices >= state_dimension)).any():
        raise ValueError("observation_state_indices contain an out-of-range state coordinate.")

    if state_state_distances is None:
        coordinates = torch.arange(
            state_dimension, device=original_device, dtype=original_dtype
        )
        state_state_distances = (coordinates[:, None] - coordinates[None, :]).abs()
    else:
        state_state_distances = torch.as_tensor(
            state_state_distances, device=original_device, dtype=original_dtype
        )
    if state_observation_distances is None:
        state_observation_distances = state_state_distances.index_select(
            1, observation_state_indices
        )
    else:
        state_observation_distances = torch.as_tensor(
            state_observation_distances, device=original_device, dtype=original_dtype
        )
    if state_observation_distances.shape != (state_dimension, observation_dimension):
        raise ValueError(
            "state_observation_distances must have shape [D, O], "
            f"but received {tuple(state_observation_distances.shape)}."
        )

    if structure_plan is None:
        structure_plan = build_stochastic_map_structure_plan(
            state_observation_distances,
            state_state_distances,
            map_order,
            localization_radius,
        )
    else:
        if not isinstance(structure_plan, StochasticMapStructurePlan):
            raise TypeError("structure_plan must be a StochasticMapStructurePlan or None.")
        if structure_plan.state_dimension != state_dimension:
            raise ValueError(
                "structure_plan state dimension does not match forecast_ensemble."
            )
        if structure_plan.observation_dimension != observation_dimension:
            raise ValueError(
                "structure_plan observation dimension does not match observation_y."
            )
        if structure_plan.map_order != map_order:
            raise ValueError("structure_plan map_order does not match map_order.")
        if structure_plan.localization_radius != localization_radius:
            raise ValueError(
                "structure_plan localization radius does not match localization_radius."
            )

    fit_dtype = torch.float64 if original_dtype in {torch.float16, torch.bfloat16, torch.float32} else original_dtype
    sigma = _noise_scale(
        sigma_y,
        batch_size,
        device=original_device,
        dtype=original_dtype,
    )
    current = ensemble
    structures: List[Tuple[Tuple[int, ...], ...]] = []
    permutations: List[Tensor] = []
    active_masks: List[Tensor] = []

    for observation_index in range(observation_dimension):
        if geometry == "circle":
            work = _unwrap_circle_ensemble(current, float(circle_period))
        else:
            work = current
        mean = work.mean(dim=1, keepdim=True)
        inflated = mean + inflation_factor * (work - mean)

        # The main project observation operators capture float32 projection
        # matrices, so evaluate H before promoting the regression to float64.
        synthetic_fit_all = observation_operator_ens(inflated)
        synthetic_action_all = observation_operator_ens(work)
        if synthetic_fit_all.shape[:2] != (batch_size, ensemble_size):
            raise ValueError("observation_operator_ens returned an incompatible leading shape.")
        if synthetic_fit_all.shape[-1] != observation_dimension:
            raise ValueError(
                "observation_operator_ens output dimension does not match observation_y."
            )
        fit_scalar = synthetic_fit_all[..., observation_index : observation_index + 1]
        action_scalar = synthetic_action_all[..., observation_index : observation_index + 1]
        fit_scalar = fit_scalar + sigma * _randn_like(fit_scalar, generator)
        action_scalar = action_scalar + sigma * _randn_like(action_scalar, generator)

        structure = structure_plan.structures[observation_index]
        permutation = structure_plan.permutations[observation_index].to(
            device=original_device
        )
        active_mask = structure_plan.active_state_masks[observation_index].to(
            device=original_device
        )
        inflated_permuted = inflated.index_select(-1, permutation)
        work_permuted = work.index_select(-1, permutation)
        fit_joint = torch.cat((fit_scalar, inflated_permuted), dim=-1).to(fit_dtype)
        action_joint = torch.cat((action_scalar, work_permuted), dim=-1).to(fit_dtype)

        fitted_map = _fit_triangular_map(
            fit_joint,
            structure,
            width_scale=width_scale,
            regularization=regularization,
            monotonicity_delta=monotonicity_delta,
            numerical_floor=numerical_floor,
            newton_iterations=newton_iterations,
            newton_tolerance=newton_tolerance,
            kappa=inverse_kappa,
            bisection_iterations=bisection_iterations,
        )
        reference = fitted_map.forward(action_joint)
        # The first map component is exactly the identity, as in the stochastic
        # coupling construction, so conditioning replaces it by the raw datum.
        reference[..., 0] = observations[:, observation_index].to(fit_dtype).unsqueeze(-1)
        posterior_joint = fitted_map.inverse(reference, initial=action_joint)
        posterior_permuted = posterior_joint[..., 1:]
        posterior = torch.empty_like(posterior_permuted)
        posterior[..., permutation] = posterior_permuted
        current = posterior.to(dtype=original_dtype)
        if geometry == "circle":
            current = torch.remainder(current, float(circle_period))

        structures.append(structure)
        permutations.append(permutation.detach().cpu())
        active_masks.append(active_mask.detach().cpu())

    if not torch.isfinite(current).all():
        raise RuntimeError("The stochastic-map analysis produced non-finite ensemble members.")
    diagnostics = {
        "map_order": map_order,
        "inflation_factor": inflation_factor,
        "regularization": regularization,
        "localization_radius": localization_radius,
        "localization_type": "hard-cutoff" if localization_radius is not None else None,
        "structures": structures,
        "permutations": permutations,
        "active_state_masks": active_masks,
        "fit_dtype": str(fit_dtype),
    }
    result = current.detach()
    if squeeze_batch:
        result = result.squeeze(0)
    return result, diagnostics


__all__ = [
    "build_stochastic_map_structure",
    "build_stochastic_map_structure_plan",
    "StochasticMapStructurePlan",
    "stochastic_map_filter_analysis",
]
