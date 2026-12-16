"""One-evaluation ALM state measurement for API consumers.

:func:`measure_alm_state` joins the measurements the loop and the history
recorder already make: the iterate measurement, the augmented, surrogate and
strict routing norms, the complementarity gap, the PHR terms and dual
projection, conditioning, and the per-constraint block diagnostics. It adds no
numerics; every field is the result of the existing helper. The public facade
is :mod:`simsopt_alm.measurement`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..alm_math import (
    _augmented_stationarity_norm,
    _complementarity_gap,
    _conditioning_metrics,
    _constraint_routing_state,
    _penalty_values,
    _positive_shift_and_augmented_terms,
    _project_nonnegative_multipliers_with_diagnostics,
    _surrogate_kkt_stationarity_norm,
    alm_penalty_schedule_tolerances as _schedule_tolerances,
    alm_raw_dual_estimates,
    validate_initial_multipliers as _validate_initial_multipliers,
)
from ..policy.default import _kkt_point
from ..problem.evaluation import (
    _measure_iterate,
    _owned_evaluation_snapshot,
    _require_finite_evaluation,
)
from ..public_api import set_module
from ..settings.settings import ALMSettings
from ..state import ALMIterateMeasurement
from ..state_views import _read_only_array_copy
from .history import (
    _constraint_label_history_diagnostics,
    _multiplier_interpretation,
    _optional_array_to_float_list,
    _optional_float_array,
    _optional_string_list,
)

@set_module("simsopt_alm.measurement")
@dataclass(frozen=True)
class ALMConditioningMetrics:
    """The conditioning summary of one evaluation.

    ``base_objective`` is the objective without penalty terms, and
    ``penalty_objective`` its difference from the augmented total;
    ``penalty_objective_ratio`` is that difference over ``base_objective``
    (None when the base objective is zero). ``total_grad_norm``,
    ``base_grad_norm`` and ``penalty_grad_norm`` are the norms of the
    augmented gradient, the base gradient (None without it) and their
    difference; ``penalty_grad_ratio`` divides the last by
    ``max(base_grad_norm, 1)``. ``penalty_gradient_norm`` repeats
    ``penalty_grad_norm`` under the history entry's key.
    """

    base_objective: Optional[float]
    penalty_objective: Optional[float]
    penalty_objective_ratio: Optional[float]
    total_grad_norm: Optional[float]
    base_grad_norm: Optional[float]
    penalty_grad_norm: Optional[float]
    penalty_grad_ratio: Optional[float]
    penalty_gradient_norm: Optional[float]

    def as_dict(self) -> Dict[str, Optional[float]]:
        """The conditioning keys ``_conditioning_metrics`` returns, in order."""
        return {
            "conditioning_base_objective": self.base_objective,
            "conditioning_penalty_objective": self.penalty_objective,
            "conditioning_penalty_objective_ratio": self.penalty_objective_ratio,
            "conditioning_total_grad_norm": self.total_grad_norm,
            "conditioning_base_grad_norm": self.base_grad_norm,
            "conditioning_penalty_grad_norm": self.penalty_grad_norm,
            "conditioning_penalty_grad_ratio": self.penalty_grad_ratio,
            "penalty_gradient_norm": self.penalty_gradient_norm,
        }


@set_module("simsopt_alm.measurement")
@dataclass(frozen=True)
class ALMStateMeasurement:
    """Everything one :func:`measure_alm_state` call measures at one iterate.

    ``iterate`` is the loop's :class:`~simsopt_alm.ALMIterateMeasurement` at
    ``x``, with its arrays as read-only copies.
    ``augmented_gradient_norm`` is the evaluator's ``stationarity_norm`` else
    ``||grad||``, before bound reduction. ``surrogate_kkt_stationarity_norm``
    is the active-set residual on the surrogate channel (None when its
    gradients or base grad are unavailable). ``complementarity_gap`` is
    ``sum_i max(0, lambda + rho g_i) max(0, -g_i)`` on the routing state at
    ``settings.feasibility_tol``, and ``kkt_point`` is the default policy's
    approximate-KKT test at this iterate.

    ``penalty_values`` repeats the scalar penalty, or the per-row values;
    ``positive_shift_values`` and ``augmented_terms`` are the PHR shift
    ``max(0, lambda + rho g)`` and term per row. ``raw_dual_estimates`` is
    ``multipliers / constraint_scales`` when the evaluation carries scales,
    else None. ``dual_update_multipliers`` is the undamped PHR projection
    ``min(max(0, λ + ρ g), multiplier_max)``; the loop applies
    ``multiplier_decay_damping`` afterwards. ``multiplier_cap_binding`` and
    ``multiplier_cap_binding_indices`` report the rows the cap clamped.

    ``conditioning`` is :class:`ALMConditioningMetrics`,
    ``multiplier_interpretation`` is the history recorder's reading of the
    gradient and dual-update kinds, and ``block_diagnostics`` is the history
    recorder's per-block summary when ``constraint_names`` was given (else
    None).
    """

    iterate: ALMIterateMeasurement
    augmented_gradient_norm: float
    surrogate_kkt_stationarity_norm: Optional[float]
    complementarity_gap: float
    kkt_point: bool
    penalty_values: np.ndarray
    positive_shift_values: np.ndarray
    augmented_terms: np.ndarray
    raw_dual_estimates: Optional[Tuple[float, ...]]
    dual_update_multipliers: np.ndarray
    multiplier_cap_binding: bool
    multiplier_cap_binding_indices: Tuple[int, ...]
    conditioning: ALMConditioningMetrics
    multiplier_interpretation: str
    block_diagnostics: Optional[Mapping[str, object]]


def _finite_positive_float(name: str, value) -> float:
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be finite and positive")
    if not np.isfinite(value_f) or value_f <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return value_f


def _read_only_iterate_copy(value):
    """An owned copy of ``value`` with every array it reaches read-only.

    Mappings, lists and tuples stay their own type (a measurement value is
    plain data, unlike an outer-step event's mapping proxies), and the
    solver's carriers are rebuilt field by field.
    """
    if isinstance(value, np.ndarray):
        return _read_only_array_copy(value)
    if isinstance(value, Mapping):
        return {key: _read_only_iterate_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_read_only_iterate_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_read_only_iterate_copy(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                field.name: _read_only_iterate_copy(getattr(value, field.name))
                for field in fields(value)
            },
        )
    return value


def _checked_constraint_metadata(
    constraint_names: Optional[Sequence[str]],
    constraint_blocks: Optional[Sequence[str]],
    n_constraints: int,
) -> None:
    if constraint_blocks is not None and constraint_names is None:
        raise ValueError("constraint_blocks requires constraint_names")
    if constraint_names is not None and len(constraint_names) != n_constraints:
        raise ValueError(
            "constraint_names length must match the evaluation's constraint count"
        )
    if constraint_blocks is not None and len(constraint_blocks) != n_constraints:
        raise ValueError(
            "constraint_blocks length must match the evaluation's constraint count"
        )


def _block_diagnostics(
    evaluation: dict,
    constraint_names: Optional[Sequence[str]],
    constraint_blocks: Optional[Sequence[str]],
    feasibility_values: np.ndarray,
    positive_shift_values: np.ndarray,
    augmented_terms: np.ndarray,
) -> Optional[Mapping[str, object]]:
    if constraint_names is None:
        return None
    names = [str(name) for name in constraint_names]
    blocks = (
        [str(block) for block in constraint_blocks]
        if constraint_blocks is not None
        else _optional_string_list(evaluation, "constraint_blocks")
    )
    raw_hard_violation_values = _optional_array_to_float_list(
        _optional_float_array(evaluation, "raw_hard_violation_values", None)
    )
    return _constraint_label_history_diagnostics(
        names,
        blocks,
        feasibility_values,
        raw_hard_violation_values,
        positive_shift_values,
        augmented_terms,
    )


@set_module("simsopt_alm.measurement")
def measure_alm_state(
    evaluation: Mapping[str, object],
    *,
    multipliers,
    penalty,
    settings: ALMSettings,
    effective_feasibility_tol: Optional[float] = None,
    x=None,
    base_bounds: Optional[Sequence[Tuple[float, float]]] = None,
    constraint_names: Optional[Sequence[str]] = None,
    constraint_blocks: Optional[Sequence[str]] = None,
) -> ALMStateMeasurement:
    """Measure the ALM state of one evaluation at these multipliers and penalty.

    ``evaluation`` is the evaluator's dict (an
    :class:`~simsopt_alm.ALMEvaluation`) at ``x``; it must be finite and is
    copied before use, so later writes cannot change the result. ``x`` is
    needed only with ``base_bounds``, for the bound-reduced stationarity
    norm. ``penalty`` may be a scalar or one
    positive value per constraint. ``effective_feasibility_tol`` defaults to
    ``settings.feasibility_tol``; the routing gate uses it, while
    ``kkt_point`` and the complementarity gap use ``settings.feasibility_tol``
    as the default policy does.

    ``constraint_names`` (and optional ``constraint_blocks``) enable the
    history recorder's per-block diagnostics. Every returned array is an
    owned read-only copy, and the inputs are never mutated. Raises
    ``ValueError`` for a non-``ALMSettings`` ``settings``, a non-finite
    evaluation, invalid multipliers or penalty, a non-positive effective
    tolerance, ``base_bounds`` without ``x`` or of another size, or
    constraint metadata whose length does not match the constraint count.
    """
    if not isinstance(settings, ALMSettings):
        raise ValueError("measure_alm_state settings must be an ALMSettings")
    _require_finite_evaluation(evaluation, context="measure_alm_state")
    owned_evaluation = _owned_evaluation_snapshot(evaluation)
    n_constraints = int(np.asarray(owned_evaluation["constraint_values"]).size)

    multiplier_array = _validate_initial_multipliers(multipliers, n_constraints)
    penalty_values = _penalty_values(penalty, n_constraints)
    gate = settings.feasibility_tol
    if effective_feasibility_tol is not None:
        gate = _finite_positive_float(
            "effective_feasibility_tol", effective_feasibility_tol
        )
    x_array = None if x is None else np.asarray(x, dtype=float)
    if base_bounds is not None:
        if x_array is None:
            raise ValueError("measure_alm_state needs x with base_bounds")
        if len(base_bounds) != x_array.size:
            raise ValueError("base_bounds length must match x")
    _checked_constraint_metadata(constraint_names, constraint_blocks, n_constraints)

    update_feasibility_tol, update_stationarity_tol = _schedule_tolerances(
        settings, penalty
    )
    raw_iterate = _measure_iterate(
        owned_evaluation,
        x=x_array,
        base_bounds=base_bounds,
        multipliers=multiplier_array,
        penalty=penalty,
        update_feasibility_tol=update_feasibility_tol,
        update_stationarity_tol=update_stationarity_tol,
        effective_feasibility_tol=gate,
    )
    strict_routing = _constraint_routing_state(
        owned_evaluation, multiplier_array, penalty, settings.feasibility_tol
    )
    positive_shift_values, augmented_terms = _positive_shift_and_augmented_terms(
        owned_evaluation,
        multiplier_array,
        penalty_values,
        raw_iterate.solver_constraint_values,
    )
    raw_dual_estimates = alm_raw_dual_estimates(multiplier_array, owned_evaluation)
    (
        dual_update_multipliers,
        multiplier_cap_binding,
        multiplier_cap_binding_indices,
    ) = _project_nonnegative_multipliers_with_diagnostics(
        multiplier_array,
        raw_iterate.routing_state.signal_state.preferred_dual_update_values,
        penalty,
        settings.multiplier_max,
    )
    conditioning = _conditioning_metrics(owned_evaluation)
    block_diagnostics = _block_diagnostics(
        owned_evaluation,
        constraint_names,
        constraint_blocks,
        raw_iterate.feasibility_values,
        positive_shift_values,
        augmented_terms,
    )
    return ALMStateMeasurement(
        iterate=_read_only_iterate_copy(raw_iterate),
        augmented_gradient_norm=_augmented_stationarity_norm(owned_evaluation),
        surrogate_kkt_stationarity_norm=_surrogate_kkt_stationarity_norm(
            owned_evaluation, raw_iterate.routing_state, gate
        ),
        complementarity_gap=_complementarity_gap(strict_routing),
        kkt_point=_kkt_point(raw_iterate, settings),
        penalty_values=_read_only_array_copy(penalty_values),
        positive_shift_values=_read_only_array_copy(positive_shift_values),
        augmented_terms=_read_only_array_copy(augmented_terms),
        raw_dual_estimates=(
            None if raw_dual_estimates is None else tuple(raw_dual_estimates)
        ),
        dual_update_multipliers=_read_only_array_copy(dual_update_multipliers),
        multiplier_cap_binding=bool(multiplier_cap_binding),
        multiplier_cap_binding_indices=tuple(
            int(index) for index in multiplier_cap_binding_indices
        ),
        conditioning=ALMConditioningMetrics(
            base_objective=conditioning["conditioning_base_objective"],
            penalty_objective=conditioning["conditioning_penalty_objective"],
            penalty_objective_ratio=conditioning["conditioning_penalty_objective_ratio"],
            total_grad_norm=conditioning["conditioning_total_grad_norm"],
            base_grad_norm=conditioning["conditioning_base_grad_norm"],
            penalty_grad_norm=conditioning["conditioning_penalty_grad_norm"],
            penalty_grad_ratio=conditioning["conditioning_penalty_grad_ratio"],
            penalty_gradient_norm=conditioning["penalty_gradient_norm"],
        ),
        multiplier_interpretation=_multiplier_interpretation(owned_evaluation),
        block_diagnostics=block_diagnostics,
    )


@set_module("simsopt_alm.measurement")
def alm_penalty_schedule_tolerances(
    settings: ALMSettings,
    penalty,
) -> Tuple[float, float]:
    """The feasibility and stationarity tolerances for one ALM penalty.

    A public wrapper of the solver's schedule (the same values the loop
    judges its iterates with); ``penalty`` may be a scalar or one value per
    constraint.
    """
    return _schedule_tolerances(settings, penalty)


@set_module("simsopt_alm.measurement")
def validate_initial_multipliers(multipliers, n_constraints: int) -> np.ndarray:
    """Validate initial ALM multipliers and return an owned copy.

    The result is finite, nonnegative and shaped ``(n_constraints,)``; raises
    ``ValueError`` otherwise (see the solver's initial-multiplier validation).
    """
    return _validate_initial_multipliers(multipliers, n_constraints)
