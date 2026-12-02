"""Opt-in adaptive dynamic-scale PHR ALM and Fourier Sobolev scaling.

This module is self-contained and does not change :func:`simsopt_alm.minimize_alm`.
It solves

    minimize f(x)  subject to  g_i(x) <= 0

with a Powell-Hestenes-Rockafellar (PHR) augmented Lagrangian whose
multipliers live in physical units while the inner L-BFGS-B subproblem is
solved in dimensionless units ``f / reference``, ``lambda / reference`` and
``rho / reference``.  With ``dynamic_reference=True`` the reference is the
absolute objective of the current outer iterate (floored at
``reference_floor``), so an objective that drops several decades does not
inflate the penalty Hessian against it.  With ``adaptive_penalty=True`` the
physical penalty is ``relative_penalty * reference``, so it tracks the
objective downward.  Both switches default to on; set them to off (and use
``relative_penalty_init`` / ``relative_penalty_max``) for the fixed-scale
behaviour.

``evaluate_physics(x_phys)`` must return :class:`simsopt_alm.ALMPhysics` in
physical coordinates.  With ``variable_scales`` the solver optimizes
``z = x_phys / scale``; this keeps a box ``base_bounds`` as the clean scaled
box ``(lo / scale, hi / scale)``.  :class:`AdaptiveALMCheckpoint` serializes
the continuation state to JSON-safe dictionaries and resumes it.

Only the most recent physics evaluation is cached (keyed by
``(shape, tobytes())``), so an outer boundary point and L-BFGS-B's first
evaluation of it cost one physics call, not two.  ``max_physics_evals`` is a
hard cap on the total number of ``evaluate_physics`` calls, including calls
carried in a resumed checkpoint.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from . import ALMPhysics, ALMSettings
from ._src.alm_math import (
    _augmented_terms,
    _bound_projected_gradient,
    _max_value,
    alm_penalty_schedule_tolerances,
    validate_initial_multipliers,
)
from ._src.policy.default import _dual_update_gate_satisfied
from ._src.public_api import set_module

__all__ = [
    "AdaptiveALMCheckpoint",
    "AdaptiveALMOuterRecord",
    "AdaptiveALMResult",
    "AdaptiveALMSettings",
    "fourier_sobolev_scales",
    "minimize_adaptive_alm",
]

_FOURIER_DOF = re.compile(r"^(?:.*:)?([xyz][cs])\((\d+)\)$", re.IGNORECASE)


def _finite(name: str, value) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value) -> float:
    number = _finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _integer(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    _finite(name, value)
    return int(value)


def _positive_integer(name: str, value) -> int:
    number = _integer(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _strict_bool(name: str, value) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be bool")
    return value


def _readonly(array) -> np.ndarray:
    owned = np.array(array, dtype=float, copy=True)
    owned.setflags(write=False)
    return owned


def _optional_readonly(array) -> Optional[np.ndarray]:
    return None if array is None else _readonly(array)


@set_module("simsopt_alm.adaptive")
def fourier_sobolev_scales(
    dof_names: Sequence[str],
    power: float = 2.0,
    *,
    min_scale: float = 1e-6,
    non_fourier_scale: float = 1.0,
) -> np.ndarray:
    """Coordinate scales ``m ** (-power)`` for Fourier curve DOF names.

    A name matches ``[prefix:]x|y|z c|s (m)`` (case-insensitive), e.g.
    ``CurveXYZFourier1:xc(3)``.  Mode zero gets ``1.0``; a non-Fourier DOF
    (a coil current, say) gets ``non_fourier_scale``.  The result is a new
    writable ``float64`` array.
    """
    power_value = _finite("power", power)
    if power_value < 0.0:
        raise ValueError("power must be nonnegative")
    min_scale_value = _positive("min_scale", min_scale)
    non_fourier_value = _positive("non_fourier_scale", non_fourier_scale)
    if isinstance(dof_names, (str, bytes)):
        raise ValueError("dof_names must be a sequence of strings")
    try:
        names = list(dof_names)
    except TypeError as exc:
        raise ValueError("dof_names must be a sequence of strings") from exc

    scales = np.empty(len(names), dtype=float)
    for index, name in enumerate(names):
        if not isinstance(name, str):
            raise ValueError(f"dof_names[{index}] must be a string")
        match = _FOURIER_DOF.match(name)
        if match is None:
            scales[index] = non_fourier_value
            continue
        mode = int(match.group(2))
        if mode == 0:
            scales[index] = 1.0
        else:
            scales[index] = max(
                min_scale_value, float(mode) ** (-power_value)
            )
    return scales


@set_module("simsopt_alm.adaptive")
@dataclass(frozen=True)
class AdaptiveALMSettings:
    """Finite, range-checked controls for :func:`minimize_adaptive_alm`."""

    max_outer_iterations: int = 30
    inner_maxiter_per_outer: int = 50
    max_physics_evals: Optional[int] = None
    maxcor: int = 100
    ftol: float = 1e-15
    maxls: int = 60
    feasibility_tol: float = 1e-6
    stationarity_tol: float = 1e-6
    relative_stationarity_tol: float = 1e-10
    relative_penalty_init: float = 1.0
    penalty_scale: float = 4.0
    penalty_relax: float = 0.5
    relative_penalty_min: float = 1.0
    relative_penalty_max: float = 1.0e6
    sufficient_decrease_tau: float = 0.5
    relax_feasibility_tol: float = 1e-4
    reference_floor: float = 1e-12
    multiplier_max: Optional[float] = 1.0e6
    dynamic_reference: bool = True
    adaptive_penalty: bool = True
    use_dual_update_gate: bool = False

    def __post_init__(self) -> None:
        parsed = {
            "max_outer_iterations": _positive_integer(
                "AdaptiveALMSettings.max_outer_iterations",
                self.max_outer_iterations,
            ),
            "inner_maxiter_per_outer": _positive_integer(
                "AdaptiveALMSettings.inner_maxiter_per_outer",
                self.inner_maxiter_per_outer,
            ),
            "maxcor": _positive_integer(
                "AdaptiveALMSettings.maxcor", self.maxcor
            ),
            "maxls": _positive_integer(
                "AdaptiveALMSettings.maxls", self.maxls
            ),
            "ftol": _positive("AdaptiveALMSettings.ftol", self.ftol),
            "feasibility_tol": _positive(
                "AdaptiveALMSettings.feasibility_tol", self.feasibility_tol
            ),
            "stationarity_tol": _positive(
                "AdaptiveALMSettings.stationarity_tol", self.stationarity_tol
            ),
            "relative_stationarity_tol": _positive(
                "AdaptiveALMSettings.relative_stationarity_tol",
                self.relative_stationarity_tol,
            ),
            "relative_penalty_init": _positive(
                "AdaptiveALMSettings.relative_penalty_init",
                self.relative_penalty_init,
            ),
            "penalty_scale": _positive(
                "AdaptiveALMSettings.penalty_scale", self.penalty_scale
            ),
            "penalty_relax": _positive(
                "AdaptiveALMSettings.penalty_relax", self.penalty_relax
            ),
            "relative_penalty_min": _positive(
                "AdaptiveALMSettings.relative_penalty_min",
                self.relative_penalty_min,
            ),
            "relative_penalty_max": _positive(
                "AdaptiveALMSettings.relative_penalty_max",
                self.relative_penalty_max,
            ),
            "sufficient_decrease_tau": _positive(
                "AdaptiveALMSettings.sufficient_decrease_tau",
                self.sufficient_decrease_tau,
            ),
            "relax_feasibility_tol": _positive(
                "AdaptiveALMSettings.relax_feasibility_tol",
                self.relax_feasibility_tol,
            ),
            "reference_floor": _positive(
                "AdaptiveALMSettings.reference_floor", self.reference_floor
            ),
        }
        if parsed["penalty_scale"] <= 1.0:
            raise ValueError(
                "AdaptiveALMSettings.penalty_scale must be greater than 1"
            )
        if not (0.0 < parsed["penalty_relax"] <= 1.0):
            raise ValueError(
                "AdaptiveALMSettings.penalty_relax must be in (0, 1]"
            )
        if not (0.0 < parsed["sufficient_decrease_tau"] < 1.0):
            raise ValueError(
                "AdaptiveALMSettings.sufficient_decrease_tau must be in (0, 1)"
            )
        if parsed["relative_penalty_min"] > parsed["relative_penalty_max"]:
            raise ValueError(
                "AdaptiveALMSettings.relative_penalty_min must be <= "
                "relative_penalty_max"
            )
        if not (
            parsed["relative_penalty_min"]
            <= parsed["relative_penalty_init"]
            <= parsed["relative_penalty_max"]
        ):
            raise ValueError(
                "AdaptiveALMSettings.relative_penalty_init must lie in "
                "[relative_penalty_min, relative_penalty_max]"
            )
        max_physics_evals = self.max_physics_evals
        if max_physics_evals is not None:
            max_physics_evals = _positive_integer(
                "AdaptiveALMSettings.max_physics_evals", max_physics_evals
            )
        multiplier_max = self.multiplier_max
        if multiplier_max is not None:
            multiplier_max = _positive(
                "AdaptiveALMSettings.multiplier_max", multiplier_max
            )
        for name in (
            "dynamic_reference",
            "adaptive_penalty",
            "use_dual_update_gate",
        ):
            parsed[name] = _strict_bool(
                "AdaptiveALMSettings." + name, getattr(self, name)
            )
        parsed["max_physics_evals"] = max_physics_evals
        parsed["multiplier_max"] = multiplier_max
        for name, value in parsed.items():
            object.__setattr__(self, name, value)


@set_module("simsopt_alm.adaptive")
@dataclass(frozen=True)
class AdaptiveALMOuterRecord:
    """Telemetry for one completed outer iteration."""

    outer_iteration: int
    reference: float
    penalty_physical: float
    penalty_scaled: float
    relative_penalty: float
    inner_nit: int
    inner_nfev: int
    physics_evals_total: int
    objective: float
    smooth_max_violation: float
    hard_max_violation: float
    shifted_violation: float
    stationarity_physical: float
    complementarity_gap: float
    dual_updated: bool
    effective_maxcor: int
    inner_status: str
    inner_message: str


@set_module("simsopt_alm.adaptive")
@dataclass(frozen=True)
class AdaptiveALMCheckpoint:
    """JSON-safe continuation state for :func:`minimize_adaptive_alm`."""

    x: np.ndarray
    multipliers_physical: np.ndarray
    penalty_physical: float
    relative_penalty: float
    fixed_reference: float
    previous_shifted_violation: float
    completed_outer_iterations: int
    total_inner_iterations: int
    total_physics_evals: int
    best_feasible_x: Optional[np.ndarray]
    best_feasible_objective: Optional[float]

    def __post_init__(self) -> None:
        x = _readonly(self.x)
        multipliers = _readonly(self.multipliers_physical)
        if x.ndim != 1 or x.size == 0:
            raise ValueError("AdaptiveALMCheckpoint.x must be a nonempty vector")
        if not np.all(np.isfinite(x)):
            raise ValueError("AdaptiveALMCheckpoint.x must be finite")
        if multipliers.ndim != 1 or not np.all(np.isfinite(multipliers)):
            raise ValueError(
                "AdaptiveALMCheckpoint.multipliers_physical must be a finite vector"
            )
        if np.any(multipliers < 0.0):
            raise ValueError(
                "AdaptiveALMCheckpoint.multipliers_physical must be nonnegative"
            )
        for name in ("penalty_physical", "relative_penalty", "fixed_reference"):
            _positive("AdaptiveALMCheckpoint." + name, getattr(self, name))
        if _finite(
            "AdaptiveALMCheckpoint.previous_shifted_violation",
            self.previous_shifted_violation,
        ) < 0.0:
            raise ValueError(
                "AdaptiveALMCheckpoint.previous_shifted_violation must be nonnegative"
            )
        for name in (
            "completed_outer_iterations",
            "total_inner_iterations",
            "total_physics_evals",
        ):
            if _integer("AdaptiveALMCheckpoint." + name, getattr(self, name)) < 0:
                raise ValueError("AdaptiveALMCheckpoint." + name + " must be nonnegative")
        best_x = _optional_readonly(self.best_feasible_x)
        if best_x is not None:
            if best_x.shape != x.shape or not np.all(np.isfinite(best_x)):
                raise ValueError(
                    "AdaptiveALMCheckpoint.best_feasible_x must be a finite "
                    "vector with the shape of x"
                )
        best_objective = self.best_feasible_objective
        if best_objective is not None:
            best_objective = _finite(
                "AdaptiveALMCheckpoint.best_feasible_objective", best_objective
            )
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "multipliers_physical", multipliers)
        object.__setattr__(self, "best_feasible_x", best_x)
        object.__setattr__(self, "best_feasible_objective", best_objective)
        object.__setattr__(self, "penalty_physical", float(self.penalty_physical))
        object.__setattr__(self, "relative_penalty", float(self.relative_penalty))
        object.__setattr__(self, "fixed_reference", float(self.fixed_reference))
        object.__setattr__(
            self,
            "previous_shifted_violation",
            float(self.previous_shifted_violation),
        )
        object.__setattr__(
            self,
            "completed_outer_iterations",
            int(self.completed_outer_iterations),
        )
        object.__setattr__(
            self, "total_inner_iterations", int(self.total_inner_iterations)
        )
        object.__setattr__(
            self, "total_physics_evals", int(self.total_physics_evals)
        )

    def to_dict(self) -> Dict[str, object]:
        """A JSON-safe dictionary (arrays become lists, missing best is None)."""
        return {
            "x": [float(value) for value in self.x],
            "multipliers_physical": [
                float(value) for value in self.multipliers_physical
            ],
            "penalty_physical": float(self.penalty_physical),
            "relative_penalty": float(self.relative_penalty),
            "fixed_reference": float(self.fixed_reference),
            "previous_shifted_violation": float(
                self.previous_shifted_violation
            ),
            "completed_outer_iterations": int(self.completed_outer_iterations),
            "total_inner_iterations": int(self.total_inner_iterations),
            "total_physics_evals": int(self.total_physics_evals),
            "best_feasible_x": (
                None
                if self.best_feasible_x is None
                else [float(value) for value in self.best_feasible_x]
            ),
            "best_feasible_objective": (
                None
                if self.best_feasible_objective is None
                else float(self.best_feasible_objective)
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "AdaptiveALMCheckpoint":
        """Rebuild a checkpoint from :meth:`to_dict` output."""
        if not isinstance(data, Mapping):
            raise ValueError(
                "AdaptiveALMCheckpoint.from_dict expects a mapping"
            )
        try:
            x = data["x"]
            multipliers = data["multipliers_physical"]
            penalty = data["penalty_physical"]
            relative = data["relative_penalty"]
            reference = data["fixed_reference"]
            previous = data["previous_shifted_violation"]
            completed = data["completed_outer_iterations"]
            inner = data["total_inner_iterations"]
            physics = data["total_physics_evals"]
            best_x = data.get("best_feasible_x")
            best_objective = data.get("best_feasible_objective")
        except KeyError as exc:
            raise ValueError(
                "AdaptiveALMCheckpoint.from_dict missing key " + str(exc)
            ) from exc
        return cls(
            x=np.asarray(x, dtype=float),
            multipliers_physical=np.asarray(multipliers, dtype=float),
            penalty_physical=float(penalty),
            relative_penalty=float(relative),
            fixed_reference=float(reference),
            previous_shifted_violation=float(previous),
            completed_outer_iterations=int(completed),
            total_inner_iterations=int(inner),
            total_physics_evals=int(physics),
            best_feasible_x=(
                None if best_x is None else np.asarray(best_x, dtype=float)
            ),
            best_feasible_objective=(
                None if best_objective is None else float(best_objective)
            ),
        )


@set_module("simsopt_alm.adaptive")
@dataclass(frozen=True)
class AdaptiveALMResult:
    """The final adaptive ALM state, telemetry and resumable checkpoint."""

    x: np.ndarray
    success: bool
    termination_reason: str
    message: str
    objective: float
    constraint_names: Tuple[str, ...]
    constraint_values: np.ndarray
    hard_constraint_values: np.ndarray
    max_violation: float
    hard_max_violation: float
    multipliers: np.ndarray
    penalty: float
    relative_penalty: float
    stationarity_norm: float
    complementarity_gap: float
    nit: int
    outer_iterations: int
    n_physics_evals: int
    accepted_steps: int
    restored_best_feasible: bool
    restored_best_feasible_reason: Optional[str]
    history: Tuple[AdaptiveALMOuterRecord, ...]
    checkpoint: AdaptiveALMCheckpoint
    last_x: np.ndarray
    last_objective: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _readonly(self.x))
        object.__setattr__(self, "last_x", _readonly(self.last_x))
        object.__setattr__(
            self, "constraint_names", tuple(str(name) for name in self.constraint_names)
        )
        object.__setattr__(
            self, "constraint_values", _readonly(self.constraint_values)
        )
        object.__setattr__(
            self,
            "hard_constraint_values",
            _readonly(self.hard_constraint_values),
        )
        object.__setattr__(self, "multipliers", _readonly(self.multipliers))
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "objective", float(self.objective))
        object.__setattr__(self, "penalty", float(self.penalty))
        object.__setattr__(self, "relative_penalty", float(self.relative_penalty))
        object.__setattr__(
            self, "stationarity_norm", float(self.stationarity_norm)
        )
        object.__setattr__(
            self, "complementarity_gap", float(self.complementarity_gap)
        )
        object.__setattr__(self, "max_violation", float(self.max_violation))
        object.__setattr__(
            self, "hard_max_violation", float(self.hard_max_violation)
        )
        for name in (
            "nit",
            "outer_iterations",
            "n_physics_evals",
            "accepted_steps",
        ):
            object.__setattr__(self, name, int(getattr(self, name)))
        object.__setattr__(self, "success", bool(self.success))
        object.__setattr__(
            self, "restored_best_feasible", bool(self.restored_best_feasible)
        )


class _BudgetExhausted(Exception):
    """Raised inside an inner solve when ``max_physics_evals`` is spent."""


class _PhysicsCache:
    """Most-recent-physics cache with a hard call budget."""

    def __init__(
        self,
        evaluate_physics: Callable[[np.ndarray], ALMPhysics],
        n_dof: int,
        n_constraints: int,
        max_evals: Optional[int],
        initial_evals: int,
    ) -> None:
        self._evaluate_physics = evaluate_physics
        self._n_dof = n_dof
        self._n_constraints = n_constraints
        self._max_evals = max_evals
        self._count = int(initial_evals)
        self._key = None
        self._physics = None

    @property
    def count(self) -> int:
        return self._count

    @property
    def last_key(self):
        return self._key

    @property
    def last_physics(self) -> Optional[ALMPhysics]:
        return self._physics

    def evaluate(self, x_phys: np.ndarray) -> ALMPhysics:
        x_array = np.asarray(x_phys, dtype=float)
        key = (x_array.shape, x_array.tobytes())
        if self._physics is not None and key == self._key:
            return self._physics
        if self._max_evals is not None and self._count >= self._max_evals:
            raise _BudgetExhausted()
        self._count += 1
        physics = self._evaluate_physics(np.array(x_array, copy=True))
        self._physics = _validate_physics(
            physics, self._n_dof, self._n_constraints
        )
        self._key = key
        return self._physics


def _validate_physics(
    physics: ALMPhysics, n_dof: int, n_constraints: int
) -> ALMPhysics:
    if not isinstance(physics, ALMPhysics):
        raise ValueError("evaluate_physics must return an ALMPhysics instance")
    base_value = float(physics.base_value)
    if not np.isfinite(base_value):
        raise ValueError("evaluate_physics returned a non-finite objective")
    base_grad = np.asarray(physics.base_grad, dtype=float)
    constraint_values = np.asarray(physics.constraint_values, dtype=float)
    if base_grad.shape != (n_dof,):
        raise ValueError(
            "evaluate_physics base_grad shape "
            f"{base_grad.shape} != ({n_dof},)"
        )
    if not np.all(np.isfinite(base_grad)):
        raise ValueError("evaluate_physics returned a non-finite base gradient")
    if constraint_values.shape != (n_constraints,):
        raise ValueError(
            "evaluate_physics constraint_values shape "
            f"{constraint_values.shape} != ({n_constraints},)"
        )
    if not np.all(np.isfinite(constraint_values)):
        raise ValueError(
            "evaluate_physics returned non-finite constraint values"
        )
    if len(physics.constraint_grads) != n_constraints:
        raise ValueError(
            "evaluate_physics constraint_grads length "
            f"{len(physics.constraint_grads)} != {n_constraints}"
        )
    for index, grad in enumerate(physics.constraint_grads):
        grad_array = np.asarray(grad, dtype=float)
        if grad_array.shape != (n_dof,):
            raise ValueError(
                f"evaluate_physics constraint_grads[{index}] shape "
                f"{grad_array.shape} != ({n_dof},)"
            )
        if not np.all(np.isfinite(grad_array)):
            raise ValueError(
                "evaluate_physics returned a non-finite constraint gradient "
                f"at row {index}"
            )
    extras = physics.extras
    for key in (
        "hard_signed_constraint_values",
        "hard_violation_values",
        "hard_dual_update_values",
        "surrogate_signed_constraint_values",
    ):
        if key in extras:
            values = np.asarray(extras[key], dtype=float)
            if values.shape != (n_constraints,):
                raise ValueError(
                    f"evaluate_physics extras[{key!r}] shape "
                    f"{values.shape} != ({n_constraints},)"
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"evaluate_physics extras[{key!r}] must be finite"
                )
    return physics


def _hard_channels(physics: ALMPhysics) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    extras = physics.extras
    hard_signed = np.asarray(
        extras.get("hard_signed_constraint_values", physics.constraint_values),
        dtype=float,
    )
    hard_violation = np.asarray(
        extras.get("hard_violation_values", np.maximum(hard_signed, 0.0)),
        dtype=float,
    )
    dual_values = np.asarray(
        extras.get("hard_dual_update_values", hard_signed), dtype=float
    )
    return hard_signed, hard_violation, dual_values


def _measure(
    physics: ALMPhysics,
    x_phys: np.ndarray,
    multipliers: np.ndarray,
    penalty: float,
    base_bounds,
) -> Dict[str, float]:
    smooth_values = np.asarray(physics.constraint_values, dtype=float)
    hard_signed, hard_violation, _dual_values = _hard_channels(physics)
    smooth_max = _max_value(np.maximum(smooth_values, 0.0))
    hard_max = _max_value(hard_violation)
    shift = np.maximum(0.0, multipliers + float(penalty) * smooth_values)
    grad = np.asarray(physics.base_grad, dtype=float).copy()
    if smooth_values.size > 0:
        grads = np.stack(
            [np.asarray(row, dtype=float) for row in physics.constraint_grads],
            axis=0,
        )
        grad += np.tensordot(shift, grads, axes=(0, 0))
    projected = _bound_projected_gradient(grad, x_phys, base_bounds)
    complementarity = float(
        np.sum(shift * np.maximum(0.0, -smooth_values))
    )
    return {
        "objective": float(physics.base_value),
        "smooth_max_violation": float(smooth_max),
        "hard_max_violation": float(hard_max),
        "stationarity_physical": float(np.linalg.norm(projected)),
        "augmented_grad": grad,
        "complementarity_gap": complementarity,
        "shift": shift,
        "hard_signed": hard_signed,
        "hard_violation": hard_violation,
    }


def _scaled_bounds(base_bounds, scale: np.ndarray, n_dof: int):
    if base_bounds is None:
        return None
    try:
        count = len(base_bounds)
    except TypeError as exc:
        raise ValueError("base_bounds must be a sequence of (lower, upper) pairs") from exc
    if count != n_dof:
        raise ValueError(
            f"base_bounds length {count} != {n_dof}"
        )
    scaled = []
    for index, pair in enumerate(base_bounds):
        try:
            lower, upper = pair
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"base_bounds[{index}] must be a (lower, upper) pair"
            ) from exc
        lower = -np.inf if lower is None else float(lower)
        upper = np.inf if upper is None else float(upper)
        if np.isnan(lower) or np.isnan(upper):
            raise ValueError(f"base_bounds[{index}] must not contain NaN")
        if lower > upper:
            raise ValueError(
                f"base_bounds[{index}] lower {lower} > upper {upper}"
            )
        coordinate_scale = float(scale[index])
        lower_scaled = lower / coordinate_scale
        upper_scaled = upper / coordinate_scale
        if lower_scaled > upper_scaled:
            raise ValueError(
                f"base_bounds[{index}] is invalid after coordinate scaling"
            )
        scaled.append((lower_scaled, upper_scaled))
    return scaled


def _clip_to_bounds(z: np.ndarray, bounds) -> np.ndarray:
    clipped = np.array(z, dtype=float, copy=True)
    if bounds is None:
        return clipped
    for index, (lower, upper) in enumerate(bounds):
        clipped[index] = min(max(clipped[index], lower), upper)
    return clipped


def _check_resume_bounds(x_phys: np.ndarray, base_bounds) -> None:
    if base_bounds is None:
        return
    for index, (lower, upper) in enumerate(base_bounds):
        lower = -np.inf if lower is None else float(lower)
        upper = np.inf if upper is None else float(upper)
        if x_phys[index] < lower or x_phys[index] > upper:
            raise ValueError(
                "resume_from x is outside base_bounds at coordinate "
                f"{index}: {x_phys[index]} not in [{lower}, {upper}]"
            )


@set_module("simsopt_alm.adaptive")
def minimize_adaptive_alm(
    x0,
    constraint_names: Sequence[str],
    evaluate_physics: Callable[[np.ndarray], ALMPhysics],
    settings: Optional[AdaptiveALMSettings] = None,
    *,
    variable_scales=None,
    base_bounds=None,
    initial_multipliers=None,
    initial_penalty: Optional[float] = None,
    resume_from: Optional[Union[AdaptiveALMCheckpoint, Mapping[str, object]]] = None,
    on_outer_step: Optional[Callable[[AdaptiveALMOuterRecord], None]] = None,
    accepted_callback: Optional[Callable[[np.ndarray], None]] = None,
) -> AdaptiveALMResult:
    """Minimize ``f(x)`` subject to ``g(x) <= 0`` with an adaptive PHR ALM.

    The inner L-BFGS-B problem runs in coordinates ``z`` with
    ``x_phys = variable_scales * z`` (ones when omitted), on the scaled box
    ``base_bounds / variable_scales``.  Physics is evaluated only at
    ``x_phys``; the most recent result is reused across the outer boundary and
    the first inner evaluation.

    ``max_physics_evals`` caps unique physics calls, including those recorded
    in ``resume_from``.  A budget stop returns the best certified hard-feasible
    incumbent (when one exists) rather than the last trial point.
    """
    settings = AdaptiveALMSettings() if settings is None else settings
    if not isinstance(settings, AdaptiveALMSettings):
        raise ValueError("settings must be an AdaptiveALMSettings instance")
    if not callable(evaluate_physics):
        raise ValueError("evaluate_physics must be callable")

    x0_array = np.asarray(x0, dtype=float)
    if x0_array.ndim != 1 or x0_array.size == 0:
        raise ValueError("x0 must be a nonempty one-dimensional array")
    if x0_array.size > 10000:
        raise ValueError("x0 must have at most 10000 coordinates")
    if not np.all(np.isfinite(x0_array)):
        raise ValueError("x0 must be finite")
    n_dof = int(x0_array.size)

    if isinstance(constraint_names, (str, bytes)):
        raise ValueError("constraint_names must be a sequence of strings")
    try:
        names = tuple(str(name) for name in constraint_names)
    except TypeError as exc:
        raise ValueError(
            "constraint_names must be a sequence of strings"
        ) from exc
    n_constraints = len(names)
    if n_constraints > 500:
        raise ValueError("constraint_names must contain at most 500 names")

    if variable_scales is None:
        scale = np.ones(n_dof, dtype=float)
    else:
        try:
            scale = np.array(variable_scales, dtype=float, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("variable_scales must be a numeric vector") from exc
        if scale.shape != (n_dof,):
            raise ValueError(
                f"variable_scales shape {scale.shape} != ({n_dof},)"
            )
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError("variable_scales must be finite and positive")
    scale.setflags(write=False)

    bounds = _scaled_bounds(base_bounds, scale, n_dof)
    physical_bounds = (
        None
        if base_bounds is None
        else [
            (
                -np.inf if lower is None else float(lower),
                np.inf if upper is None else float(upper),
            )
            for lower, upper in base_bounds
        ]
    )

    def _to_physical(z_value: np.ndarray) -> np.ndarray:
        x_val = scale * np.asarray(z_value, dtype=float)
        if physical_bounds is not None:
            x_val = _clip_to_bounds(x_val, physical_bounds)
        return x_val

    z = _clip_to_bounds(x0_array / scale, bounds)
    x_phys = _to_physical(z)

    if resume_from is not None:
        if isinstance(resume_from, AdaptiveALMCheckpoint):
            checkpoint = resume_from
        elif isinstance(resume_from, Mapping):
            checkpoint = AdaptiveALMCheckpoint.from_dict(resume_from)
        else:
            raise ValueError(
                "resume_from must be an AdaptiveALMCheckpoint or a mapping"
            )
        if checkpoint.x.shape != (n_dof,):
            raise ValueError(
                "resume_from x shape "
                f"{checkpoint.x.shape} != ({n_dof},)"
            )
        if checkpoint.multipliers_physical.shape != (n_constraints,):
            raise ValueError(
                "resume_from multipliers shape "
                f"{checkpoint.multipliers_physical.shape} != ({n_constraints},)"
            )
        _check_resume_bounds(np.asarray(checkpoint.x, dtype=float), physical_bounds)
        z = _clip_to_bounds(np.asarray(checkpoint.x, dtype=float) / scale, bounds)
        x_phys = np.asarray(checkpoint.x, dtype=float).copy()
        multipliers = np.asarray(checkpoint.multipliers_physical, dtype=float).copy()
        penalty_physical = float(checkpoint.penalty_physical)
        relative_penalty = float(checkpoint.relative_penalty)
        fixed_reference = float(checkpoint.fixed_reference)
        previous_shifted_violation = float(
            checkpoint.previous_shifted_violation
        )
        completed = int(checkpoint.completed_outer_iterations)
        total_inner_iterations = int(checkpoint.total_inner_iterations)
        initial_evals = int(checkpoint.total_physics_evals)
        best_feasible_x = (
            None
            if checkpoint.best_feasible_x is None
            else np.array(checkpoint.best_feasible_x, dtype=float, copy=True)
        )
        best_feasible_objective = checkpoint.best_feasible_objective
    else:
        checkpoint = None
        if initial_multipliers is None:
            multipliers = np.zeros(n_constraints, dtype=float)
        else:
            multipliers = validate_initial_multipliers(
                initial_multipliers, n_constraints
            )
        if initial_penalty is not None:
            penalty_physical = _positive("initial_penalty", initial_penalty)
        else:
            penalty_physical = settings.relative_penalty_init
        relative_penalty = settings.relative_penalty_init
        fixed_reference = None
        previous_shifted_violation = 0.0
        completed = 0
        total_inner_iterations = 0
        initial_evals = 0
        best_feasible_x = None
        best_feasible_objective = None

    cache = _PhysicsCache(
        evaluate_physics,
        n_dof,
        n_constraints,
        settings.max_physics_evals,
        initial_evals,
    )
    if (
        settings.max_physics_evals is not None
        and cache.count >= settings.max_physics_evals
    ):
        raise ValueError(
            "resume_from has already spent max_physics_evals; raise the "
            "budget to certify and continue the resumed run"
        )

    # The first physics call is always in physical coordinates and is allowed
    # to fail loudly: invalid x0/physics is a configuration error.
    first_physics = cache.evaluate(x_phys)
    first_objective = float(first_physics.base_value)
    if fixed_reference is None:
        fixed_reference = max(abs(first_objective), settings.reference_floor)
    if checkpoint is None:
        if initial_penalty is None:
            penalty_physical = relative_penalty * fixed_reference
        else:
            relative_penalty = penalty_physical / fixed_reference
    hard_signed, hard_violation, _ = _hard_channels(first_physics)
    best_feasible_physics = None  # type: Optional[ALMPhysics]
    if _max_value(hard_violation) <= settings.feasibility_tol and (
        best_feasible_objective is None or first_objective < best_feasible_objective
    ):
        best_feasible_x = np.array(x_phys, dtype=float, copy=True)
        best_feasible_objective = first_objective
        best_feasible_physics = first_physics

    history = []  # type: List[AdaptiveALMOuterRecord]
    total_inner_iterations = int(total_inner_iterations)
    accepted_steps = 0
    termination_reason = "max_outer_iterations"
    message = "reached max_outer_iterations"
    last_physics = first_physics
    last_x = np.array(x_phys, dtype=float, copy=True)
    last_objective = first_objective
    last_reference = max(abs(first_objective), settings.reference_floor)
    penalty_cap_blocked = False
    budget_exhausted = False
    nonfinite_iterate = False

    def current_reference(physics: ALMPhysics) -> float:
        if settings.dynamic_reference:
            return max(
                abs(float(physics.base_value)), settings.reference_floor
            )
        return float(fixed_reference)

    def consider_best(
        x_value: np.ndarray,
        physics: ALMPhysics,
        best_x: Optional[np.ndarray],
        best_objective: Optional[float],
        best_physics: Optional[ALMPhysics],
    ):
        hard_vals = _hard_channels(physics)[1]
        if _max_value(hard_vals) > settings.feasibility_tol:
            return best_x, best_objective, best_physics
        objective = float(physics.base_value)
        if best_objective is None or objective < best_objective:
            return np.array(x_value, dtype=float, copy=True), objective, physics
        return best_x, best_objective, best_physics

    use_scale_relative_tol = bool(
        settings.dynamic_reference or settings.adaptive_penalty
    )

    def _is_kkt_converged(measure_dict: dict, ref_value: float) -> bool:
        if (
            max(
                measure_dict["smooth_max_violation"],
                measure_dict["hard_max_violation"],
            )
            > settings.feasibility_tol
        ):
            return False
        eff_mult_max = (
            None
            if settings.multiplier_max is None
            else float(settings.multiplier_max) * max(1.0, ref_value)
        )
        if eff_mult_max is not None and np.any(measure_dict["shift"] > eff_mult_max):
            return False
        if use_scale_relative_tol:
            norm_grad = measure_dict["augmented_grad"] / fixed_reference
            if physical_bounds is not None:
                stat_scaled = float(
                    np.linalg.norm(
                        _bound_projected_gradient(
                            norm_grad, measure_dict["x_phys"], physical_bounds
                        )
                    )
                )
            else:
                stat_scaled = float(np.linalg.norm(norm_grad))
            comp_scaled = measure_dict["complementarity_gap"] / fixed_reference
            return (
                stat_scaled <= settings.stationarity_tol
                and comp_scaled <= settings.feasibility_tol
            )
        return (
            measure_dict["stationarity_physical"] <= settings.stationarity_tol
            and measure_dict["complementarity_gap"] <= settings.feasibility_tol
        )

    gate_alm_settings = ALMSettings(
        feasibility_tol=settings.feasibility_tol,
        stationarity_tol=settings.stationarity_tol,
    )

    outer_iteration = completed
    while outer_iteration < settings.max_outer_iterations:
        outer_iteration += 1
        outer_physics = cache.evaluate(x_phys)
        last_physics = outer_physics
        last_x = np.array(x_phys, dtype=float, copy=True)
        last_objective = float(outer_physics.base_value)
        reference = current_reference(outer_physics)
        last_reference = reference
        if settings.adaptive_penalty:
            penalty_physical = relative_penalty * reference
        elif checkpoint is not None:
            penalty_physical = min(
                penalty_physical,
                settings.relative_penalty_max * fixed_reference,
            )
            relative_penalty = penalty_physical / fixed_reference
        best_feasible_x, best_feasible_objective, best_feasible_physics = consider_best(
            x_phys, outer_physics, best_feasible_x, best_feasible_objective, best_feasible_physics
        )

        eff_multiplier_max = (
            None
            if settings.multiplier_max is None
            else float(settings.multiplier_max) * max(1.0, reference)
        )
        start_measure = _measure(
            outer_physics, x_phys, multipliers, penalty_physical, physical_bounds
        )
        start_measure["x_phys"] = x_phys
        if _is_kkt_converged(start_measure, reference):
            termination_reason = "converged"
            message = "KKT tolerances met at the outer iterate"
            break

        gtol_physical = min(
            settings.stationarity_tol * (fixed_reference if use_scale_relative_tol else 1.0),
            settings.relative_stationarity_tol * fixed_reference,
        )
        inner_gtol = max(
            1e-14, min(1e-4, gtol_physical / reference)
        )
        effective_maxcor = int(
            min(
                settings.maxcor,
                max(1, n_dof),
                settings.inner_maxiter_per_outer,
            )
        )

        inner_best = [best_feasible_x, best_feasible_objective, best_feasible_physics]
        inner_cb_iters = [0]

        def on_inner_accept(z_accepted):
            inner_cb_iters[0] += 1
            x_acc = _to_physical(z_accepted)
            if (
                cache.last_key == (x_acc.shape, x_acc.tobytes())
                and cache.last_physics is not None
            ):
                inner_best[0], inner_best[1], inner_best[2] = consider_best(
                    x_acc, cache.last_physics, inner_best[0], inner_best[1], inner_best[2]
                )

        def objective_and_gradient(z_value):
            try:
                physics = cache.evaluate(_to_physical(z_value))
            except _BudgetExhausted:
                raise
            except Exception:
                return 1e30, np.zeros(n_dof, dtype=float)
            values = np.asarray(physics.constraint_values, dtype=float)
            reference_value = float(reference)
            penalty_scaled = float(penalty_physical) / reference_value
            multipliers_scaled = multipliers / reference_value
            shift_scaled = np.maximum(
                0.0, multipliers_scaled + penalty_scaled * values
            )
            terms = _augmented_terms(
                shift_scaled,
                multipliers_scaled,
                np.full(values.size, penalty_scaled, dtype=float),
                values,
            )
            total = float(physics.base_value) / reference_value
            if values.size > 0:
                total += float(np.sum(terms))
            gradient_x = np.asarray(physics.base_grad, dtype=float).copy()
            if values.size > 0:
                shift_physical = shift_scaled * reference_value
                grads = np.stack(
                    [np.asarray(row, dtype=float) for row in physics.constraint_grads],
                    axis=0,
                )
                gradient_x += np.tensordot(
                    shift_physical, grads, axes=(0, 0)
                )
            gradient_z = gradient_x * scale / reference_value
            if not (
                np.isfinite(total)
                and np.all(np.isfinite(gradient_z))
            ):
                return 1e30, np.zeros(n_dof, dtype=float)
            return total, gradient_z

        inner_status = "0"
        inner_message = ""
        inner_nit = 0
        inner_nfev = 0
        inner_failed = False
        try:
            inner_result = minimize(
                objective_and_gradient,
                np.array(z, dtype=float, copy=True),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                callback=on_inner_accept,
                options={
                    "maxiter": int(settings.inner_maxiter_per_outer),
                    "maxcor": effective_maxcor,
                    "ftol": float(settings.ftol),
                    "maxls": int(settings.maxls),
                    "gtol": float(inner_gtol),
                },
            )
        except _BudgetExhausted:
            best_feasible_x, best_feasible_objective, best_feasible_physics = (
                inner_best[0], inner_best[1], inner_best[2]
            )
            total_inner_iterations += int(inner_cb_iters[0])
            budget_exhausted = True
            termination_reason = "physics_budget_exhausted"
            message = (
                "physics budget exhausted during the inner solve; returning "
                "the best certified hard-feasible incumbent"
            )
            break
        best_feasible_x, best_feasible_objective, best_feasible_physics = (
            inner_best[0], inner_best[1], inner_best[2]
        )
        inner_status = str(getattr(inner_result, "status", 0))
        inner_message = str(getattr(inner_result, "message", ""))
        inner_nit = int(getattr(inner_result, "nit", 0) or 0)
        inner_nfev = int(getattr(inner_result, "nfev", 0) or 0)
        total_inner_iterations += inner_nit

        z_trial = np.asarray(inner_result.x, dtype=float)
        if z_trial.shape != (n_dof,) or not np.all(np.isfinite(z_trial)):
            inner_failed = True
            inner_status = "nonfinite"
            inner_message = "L-BFGS-B returned a non-finite iterate"
        else:
            x_trial = _to_physical(z_trial)
            try:
                trial_physics = cache.evaluate(x_trial)
            except _BudgetExhausted:
                budget_exhausted = True
                termination_reason = "physics_budget_exhausted"
                message = (
                    "physics budget exhausted certifying the inner iterate; "
                    "returning the best certified hard-feasible incumbent"
                )
                break
            except Exception:
                inner_failed = True
                inner_status = "nonfinite"
                inner_message = "non-finite physics at the inner iterate"

        if inner_failed:
            nonfinite_iterate = True
            termination_reason = "nonfinite_inner_iterate"
            message = (
                "the inner solve produced an unusable iterate; the previous "
                "certified state is retained"
            )
            break

        measure = _measure(
            trial_physics, x_trial, multipliers, penalty_physical, physical_bounds
        )
        measure["x_phys"] = x_trial
        converged = _is_kkt_converged(measure, reference)

        dual_updated = False
        _, _, dual_values = _hard_channels(trial_physics)
        shifted_violation = float(
            _max_value(
                np.abs(np.maximum(dual_values, -multipliers / penalty_physical))
            )
        )
        if not converged and n_constraints > 0:
            if settings.use_dual_update_gate:
                stationarity_scaled = (
                    measure["stationarity_physical"] / fixed_reference
                )
                penalty_in_fixed = max(1e-12, penalty_physical / fixed_reference)
                gate_feas_tol, gate_stat_tol = alm_penalty_schedule_tolerances(
                    gate_alm_settings, penalty_in_fixed
                )
                gate = _dual_update_gate_satisfied(
                    max_feasibility_violation=measure[
                        "smooth_max_violation"
                    ],
                    hard_max_violation=measure["hard_max_violation"],
                    stationarity_norm=stationarity_scaled,
                    update_feasibility_tol=gate_feas_tol,
                    update_stationarity_tol=gate_stat_tol,
                )
            else:
                gate = True
            if gate:
                updated = np.maximum(
                    0.0, multipliers + penalty_physical * dual_values
                )
                if eff_multiplier_max is not None:
                    updated = np.minimum(updated, eff_multiplier_max)
                dual_updated = bool(np.any(updated != multipliers))
                multipliers = updated

        record = AdaptiveALMOuterRecord(
            outer_iteration=outer_iteration,
            reference=float(reference),
            penalty_physical=float(penalty_physical),
            penalty_scaled=float(penalty_physical / reference),
            relative_penalty=float(
                relative_penalty
                if settings.adaptive_penalty
                else penalty_physical / fixed_reference
            ),
            inner_nit=int(inner_nit),
            inner_nfev=int(inner_nfev),
            physics_evals_total=int(cache.count),
            objective=float(measure["objective"]),
            smooth_max_violation=float(measure["smooth_max_violation"]),
            hard_max_violation=float(measure["hard_max_violation"]),
            shifted_violation=float(shifted_violation),
            stationarity_physical=float(measure["stationarity_physical"]),
            complementarity_gap=float(measure["complementarity_gap"]),
            dual_updated=bool(dual_updated),
            effective_maxcor=int(effective_maxcor),
            inner_status=inner_status,
            inner_message=inner_message,
        )
        history.append(record)
        completed = outer_iteration
        accepted_steps += 1

        x_phys = np.array(x_trial, dtype=float, copy=True)
        z = np.array(z_trial, dtype=float, copy=True)
        last_physics = trial_physics
        last_x = np.array(x_phys, dtype=float, copy=True)
        last_objective = float(trial_physics.base_value)
        last_reference = float(reference)
        best_feasible_x, best_feasible_objective, best_feasible_physics = consider_best(
            x_phys, trial_physics, best_feasible_x, best_feasible_objective, best_feasible_physics
        )

        if on_outer_step is not None:
            on_outer_step(record)
        if accepted_callback is not None:
            accepted_callback(np.array(x_phys, dtype=float, copy=True))

        if converged:
            termination_reason = "converged"
            message = (
                "KKT tolerances met after the inner solve"
            )
            break

        if shifted_violation <= settings.relax_feasibility_tol:
            if settings.adaptive_penalty:
                relative_penalty = max(
                    settings.relative_penalty_min,
                    relative_penalty * settings.penalty_relax,
                )
            previous_shifted_violation = shifted_violation
        elif shifted_violation <= (
            settings.sufficient_decrease_tau * previous_shifted_violation
        ):
            previous_shifted_violation = shifted_violation
        else:
            previous_shifted_violation = shifted_violation
            if settings.adaptive_penalty:
                requested = relative_penalty * settings.penalty_scale
                capped = min(requested, settings.relative_penalty_max)
                penalty_cap_blocked = (
                    relative_penalty >= settings.relative_penalty_max
                    and requested > settings.relative_penalty_max
                    and shifted_violation > settings.feasibility_tol
                )
                relative_penalty = capped
            else:
                penalty_cap = (
                    settings.relative_penalty_max * fixed_reference
                )
                requested = penalty_physical * settings.penalty_scale
                capped = min(requested, penalty_cap)
                penalty_cap_blocked = (
                    penalty_physical >= penalty_cap
                    and requested > penalty_cap
                    and shifted_violation > settings.feasibility_tol
                )
                penalty_physical = capped
                relative_penalty = penalty_physical / fixed_reference
            if penalty_cap_blocked:
                termination_reason = "penalty_cap_reached"
                message = (
                    "the physical penalty reached relative_penalty_max before "
                    "convergence"
                )
                break

    # A resumed run can start at or beyond max_outer_iterations: evaluate the
    # terminal state once and check KKT there using the same scale-adjusted
    # predicate as the main loop.
    if not history and termination_reason == "max_outer_iterations":
        terminal_physics = cache.evaluate(x_phys)
        last_physics = terminal_physics
        last_x = np.array(x_phys, dtype=float, copy=True)
        last_objective = float(terminal_physics.base_value)
        reference = current_reference(terminal_physics)
        last_reference = reference
        if settings.adaptive_penalty:
            penalty_physical = relative_penalty * reference
        measure = _measure(
            terminal_physics, x_phys, multipliers, penalty_physical, physical_bounds
        )
        measure["x_phys"] = x_phys
        if _is_kkt_converged(measure, reference):
            termination_reason = "converged"
            message = "KKT tolerances met at the resumed iterate"

    # Restore a certified hard-feasible incumbent when the last iterate is
    # infeasible or strictly worse than an incumbent seen earlier.
    restored = False
    restore_reason = None
    result_physics = last_physics
    result_x = last_x
    if best_feasible_x is not None:
        final_hard = _hard_channels(last_physics)[1]
        final_feasible = (
            _max_value(final_hard) <= settings.feasibility_tol
        )
        if not final_feasible:
            restored = True
            restore_reason = "final_iterate_hard_infeasible"
        elif best_feasible_objective is not None and (
            best_feasible_objective < last_objective
        ):
            restored = True
            restore_reason = "better_hard_feasible_objective"
        if restored:
            result_x = np.array(best_feasible_x, dtype=float, copy=True)
            if np.array_equal(result_x, last_x):
                result_physics = last_physics
            elif best_feasible_physics is not None:
                result_physics = best_feasible_physics
            else:
                try:
                    result_physics = cache.evaluate(result_x)
                except _BudgetExhausted:
                    # Never pair an un-evaluated resumed best_feasible_x with
                    # stale last_physics from a different coordinate.
                    result_x = last_x
                    result_physics = last_physics
                    restored = False
                    restore_reason = None

    final_measure = _measure(
        result_physics, result_x, multipliers, penalty_physical, physical_bounds
    )
    final_hard_signed, _, _ = _hard_channels(result_physics)
    success = (
        termination_reason == "converged"
        and not restored
        and not budget_exhausted
        and not nonfinite_iterate
    )
    result_relative_penalty = float(relative_penalty)
    checkpoint_result = AdaptiveALMCheckpoint(
        x=last_x,
        multipliers_physical=multipliers,
        penalty_physical=penalty_physical,
        relative_penalty=result_relative_penalty,
        fixed_reference=fixed_reference,
        previous_shifted_violation=previous_shifted_violation,
        completed_outer_iterations=completed,
        total_inner_iterations=total_inner_iterations,
        total_physics_evals=cache.count,
        best_feasible_x=best_feasible_x,
        best_feasible_objective=best_feasible_objective,
    )
    return AdaptiveALMResult(
        x=result_x,
        success=bool(success),
        termination_reason=termination_reason,
        message=message,
        objective=float(final_measure["objective"]),
        constraint_names=names,
        constraint_values=np.asarray(
            result_physics.constraint_values, dtype=float
        ),
        hard_constraint_values=np.asarray(final_hard_signed, dtype=float),
        max_violation=float(final_measure["smooth_max_violation"]),
        hard_max_violation=float(final_measure["hard_max_violation"]),
        multipliers=multipliers,
        penalty=float(penalty_physical),
        relative_penalty=result_relative_penalty,
        stationarity_norm=float(final_measure["stationarity_physical"]),
        complementarity_gap=float(final_measure["complementarity_gap"]),
        nit=int(total_inner_iterations),
        outer_iterations=int(completed),
        n_physics_evals=int(cache.count),
        accepted_steps=int(accepted_steps),
        restored_best_feasible=bool(restored),
        restored_best_feasible_reason=restore_reason,
        history=tuple(history),
        checkpoint=checkpoint_result,
        last_x=last_x,
        last_objective=float(last_objective),
    )
