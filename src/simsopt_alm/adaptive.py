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

When the objective starts at or can reach zero, set ``reference_floor`` to
the objective's natural scale so the physical penalty can enforce constraints.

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
import sys
import warnings
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import Bounds, minimize

from . import ALMPhysics, ALMSettings
from .errors import UnusableEvaluation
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

_FOURIER_DOF = re.compile(r"^(?:.*:)?([xyz][cs])\(([0-9]+)\)$", re.IGNORECASE)
_MAX_FINITE_SCALE = 1.0e300
_MAX_SAFE_INT = (1 << 31) - 1


def _warn_if_reference_at_floor(
    objective: float, floor: float, default_floor: float, setting: str
) -> None:
    magnitude = abs(objective)
    if floor != default_floor or magnitude > floor:
        return
    # Attribute both direct solves and hybrid phase calls to the public caller.
    frame = sys._getframe(1)
    stacklevel = 2
    while frame is not None and frame.f_globals.get("__package__") == __package__:
        frame = frame.f_back
        stacklevel += 1
    warnings.warn(
        f"Starting objective magnitude {magnitude!r} is at or below the default {setting}={floor!r}. "
        "The penalty is scaled by this reference, so constraints may go unenforced. "
        "Set the floor to the objective's natural scale.",
        UserWarning,
        stacklevel=stacklevel,
    )


def _is_real_dtype(dt) -> bool:
    try:
        dtype = np.dtype(dt)
    except (TypeError, ValueError):
        return False
    if dtype.kind in ("f", "i", "u"):
        return True
    if (
        dtype.kind == "V"
        and dtype.fields is None
        and np.can_cast(dtype, np.float64, casting="safe")
    ):
        return True
    return False


def _is_real_scalar(item) -> bool:
    if isinstance(item, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return False
    if isinstance(item, (Real, np.floating, np.integer)):
        return True
    if hasattr(item, "ndim") and hasattr(item, "dtype"):
        try:
            if item.ndim == 0:
                return _is_real_dtype(item.dtype)
        except (TypeError, ValueError):
            return False
    return False


def _is_strict_int(item) -> bool:
    if isinstance(item, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return False
    if isinstance(item, (Integral, np.integer)):
        return True
    if hasattr(item, "ndim") and hasattr(item, "dtype"):
        try:
            if item.ndim == 0:
                return np.dtype(item.dtype).kind in ("i", "u")
        except (TypeError, ValueError):
            return False
    return False


def _finite(name: str, value) -> float:
    if not _is_real_scalar(value):
        raise ValueError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _positive(name: str, value) -> float:
    number = _finite(name, value)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive")
    return number


def _integer(name: str, value) -> int:
    if not _is_strict_int(value):
        raise ValueError(f"{name} must be an integer")
    number = int(value)
    if number < -_MAX_SAFE_INT or number > _MAX_SAFE_INT:
        raise ValueError(f"{name} must lie in [{-_MAX_SAFE_INT}, {_MAX_SAFE_INT}]")
    return number


def _positive_integer(name: str, value) -> int:
    number = _integer(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _strict_bool(name: str, value) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be bool")
    return value


def _real_array(
    name: str, values, *, expected_ndim: Optional[int] = None, allow_nonfinite: bool = False
) -> np.ndarray:
    if isinstance(values, (str, bytes, bool, np.bool_, Mapping, set, frozenset)):
        raise ValueError(f"{name} must be a real numeric array")
    raw_dtype = getattr(values, "dtype", None)
    if raw_dtype is not None:
        try:
            np_dt = np.dtype(raw_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a real numeric array") from exc
        if _is_real_dtype(np_dt):
            try:
                arr = np.array(values, dtype=float, copy=True)
            except Exception as exc:
                raise ValueError(f"{name} must be a real numeric array") from exc
        elif np_dt.kind == "O":
            try:
                raw = np.asarray(values, dtype=object)
            except Exception as exc:
                raise ValueError(f"{name} must be a real numeric array") from exc
            flat = [item for item in raw.reshape(-1)]
            for item in flat:
                if not _is_real_scalar(item):
                    raise ValueError(f"{name} must contain real numbers")
            try:
                arr = np.array([float(item) for item in flat], dtype=float).reshape(raw.shape)
            except OverflowError as exc:
                raise ValueError(f"{name} must be finite") from exc
        else:
            raise ValueError(f"{name} must be a real numeric array")
    else:
        try:
            raw = np.asarray(values, dtype=object)
        except Exception as exc:
            raise ValueError(f"{name} must be a real numeric array") from exc
        flat = [item for item in raw.reshape(-1)]
        for item in flat:
            if not _is_real_scalar(item):
                raise ValueError(f"{name} must contain real numbers")
        try:
            arr = np.array([float(item) for item in flat], dtype=float).reshape(raw.shape)
        except OverflowError as exc:
            raise ValueError(f"{name} must be finite") from exc
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}-dimensional")
    if not allow_nonfinite and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _readonly(array) -> np.ndarray:
    owned = np.array(array, dtype=float, copy=True)
    owned.setflags(write=False)
    return owned


def _result_surrogate_values(constraint_values, surrogate_values):
    """Return the incumbent's read-only surrogate rows, defaulting to its signed rows."""
    if surrogate_values is None:
        return constraint_values
    values = _real_array("surrogate_constraint_values", surrogate_values, expected_ndim=1)
    if values.shape != constraint_values.shape:
        raise ValueError("surrogate_constraint_values must match constraint_names")
    return _readonly(values)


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
    if isinstance(dof_names, (str, bytes, Mapping, set, frozenset)):
        raise ValueError("dof_names must be a sequence of strings")
    raw_d_dtype = getattr(dof_names, "dtype", None)
    if raw_d_dtype is not None:
        try:
            np_d_dt = np.dtype(raw_d_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError("dof_names must be a sequence of strings") from exc
        if getattr(dof_names, "ndim", None) != 1 or np_d_dt.kind not in ("U", "O"):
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
        digits = match.group(2).lstrip("0")
        if not digits:
            scales[index] = 1.0
        elif power_value == 0.0:
            scales[index] = max(min_scale_value, 1.0)
        elif len(digits) <= 18:
            with np.errstate(over="ignore", under="ignore"):
                raw_scale = float(int(digits)) ** (-power_value)
            scales[index] = max(
                min_scale_value,
                raw_scale if np.isfinite(raw_scale) else 0.0,
            )
        else:
            log_mode = float(np.log(float(digits[:18]))) + (
                len(digits) - 18
            ) * float(np.log(10.0))
            neg_log = -power_value * log_mode
            if not np.isfinite(neg_log) or neg_log < -750.0:
                raw_scale = 0.0
            else:
                raw_scale = float(np.exp(neg_log))
            scales[index] = max(min_scale_value, raw_scale)
    return scales


@set_module("simsopt_alm.adaptive")
@dataclass(frozen=True)
class AdaptiveALMSettings:
    """Finite, range-checked controls for :func:`minimize_adaptive_alm`.

    ``reference_floor`` is the minimum objective magnitude used to scale the
    penalty. Set it to the objective's natural scale when the objective starts
    at or can reach zero. A fixed-reference restart reuses the saved reference.
    """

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

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "outer_iteration",
            _positive_integer(
                "AdaptiveALMOuterRecord.outer_iteration", self.outer_iteration
            ),
        )
        object.__setattr__(
            self,
            "reference",
            _positive("AdaptiveALMOuterRecord.reference", self.reference),
        )
        object.__setattr__(
            self,
            "penalty_physical",
            _positive(
                "AdaptiveALMOuterRecord.penalty_physical", self.penalty_physical
            ),
        )
        for name in (
            "penalty_scaled",
            "relative_penalty",
            "smooth_max_violation",
            "hard_max_violation",
            "shifted_violation",
            "stationarity_physical",
            "complementarity_gap",
        ):
            val = _finite(f"AdaptiveALMOuterRecord.{name}", getattr(self, name))
            if val < 0.0:
                raise ValueError(
                    f"AdaptiveALMOuterRecord.{name} must be nonnegative"
                )
            object.__setattr__(self, name, val)
        object.__setattr__(
            self,
            "objective",
            _finite("AdaptiveALMOuterRecord.objective", self.objective),
        )
        for name in ("inner_nit", "inner_nfev", "physics_evals_total"):
            val_i = _integer(f"AdaptiveALMOuterRecord.{name}", getattr(self, name))
            if val_i < 0:
                raise ValueError(
                    f"AdaptiveALMOuterRecord.{name} must be nonnegative"
                )
            object.__setattr__(self, name, val_i)
        object.__setattr__(
            self,
            "effective_maxcor",
            _positive_integer(
                "AdaptiveALMOuterRecord.effective_maxcor", self.effective_maxcor
            ),
        )
        if not isinstance(self.dual_updated, (bool, np.bool_)):
            raise ValueError("AdaptiveALMOuterRecord.dual_updated must be bool")
        object.__setattr__(self, "dual_updated", bool(self.dual_updated))
        for name in ("inner_status", "inner_message"):
            val_s = getattr(self, name)
            if not isinstance(val_s, str):
                raise ValueError(f"AdaptiveALMOuterRecord.{name} must be str")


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
    best_feasible_is_margined: Optional[bool] = None

    def __post_init__(self) -> None:
        x_arr = _real_array("AdaptiveALMCheckpoint.x", self.x)
        mult_arr = _real_array(
            "AdaptiveALMCheckpoint.multipliers_physical", self.multipliers_physical
        )
        x = _readonly(x_arr)
        multipliers = _readonly(mult_arr)
        if x.ndim != 1 or x.size == 0:
            raise ValueError("AdaptiveALMCheckpoint.x must be a nonempty vector")
        if multipliers.ndim != 1:
            raise ValueError(
                "AdaptiveALMCheckpoint.multipliers_physical must be a finite vector"
            )
        if np.any(multipliers < 0.0):
            raise ValueError(
                "AdaptiveALMCheckpoint.multipliers_physical must be nonnegative"
            )
        penalty_physical = _positive(
            "AdaptiveALMCheckpoint.penalty_physical", self.penalty_physical
        )
        relative_penalty = _positive(
            "AdaptiveALMCheckpoint.relative_penalty", self.relative_penalty
        )
        fixed_reference = _positive(
            "AdaptiveALMCheckpoint.fixed_reference", self.fixed_reference
        )
        previous_shifted = _finite(
            "AdaptiveALMCheckpoint.previous_shifted_violation",
            self.previous_shifted_violation,
        )
        if previous_shifted < 0.0:
            raise ValueError(
                "AdaptiveALMCheckpoint.previous_shifted_violation must be nonnegative"
            )
        completed_val = _integer(
            "AdaptiveALMCheckpoint.completed_outer_iterations",
            self.completed_outer_iterations,
        )
        inner_val = _integer(
            "AdaptiveALMCheckpoint.total_inner_iterations",
            self.total_inner_iterations,
        )
        physics_val = _integer(
            "AdaptiveALMCheckpoint.total_physics_evals",
            self.total_physics_evals,
        )
        for name, val in (
            ("completed_outer_iterations", completed_val),
            ("total_inner_iterations", inner_val),
            ("total_physics_evals", physics_val),
        ):
            if val < 0:
                raise ValueError("AdaptiveALMCheckpoint." + name + " must be nonnegative")
        if self.best_feasible_x is None:
            best_x = None
        else:
            best_x_arr = _real_array(
                "AdaptiveALMCheckpoint.best_feasible_x", self.best_feasible_x
            )
            if best_x_arr.shape != x.shape:
                raise ValueError(
                    "AdaptiveALMCheckpoint.best_feasible_x must be a finite "
                    "vector with the shape of x"
                )
            best_x = _readonly(best_x_arr)
        best_objective = self.best_feasible_objective
        if best_objective is not None:
            best_objective = _finite(
                "AdaptiveALMCheckpoint.best_feasible_objective", best_objective
            )
        if (best_x is None) != (best_objective is None):
            raise ValueError(
                "AdaptiveALMCheckpoint.best_feasible_x and "
                "best_feasible_objective must both be None or both be set"
            )
        best_is_margined = self.best_feasible_is_margined
        if best_is_margined is not None and type(best_is_margined) is not bool:
            raise ValueError(
                "AdaptiveALMCheckpoint.best_feasible_is_margined must be bool or None"
            )
        if best_x is None and best_is_margined is not None:
            raise ValueError(
                "AdaptiveALMCheckpoint.best_feasible_is_margined must be None "
                "when best_feasible_x is None"
            )
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "multipliers_physical", multipliers)
        object.__setattr__(self, "best_feasible_x", best_x)
        object.__setattr__(self, "best_feasible_objective", best_objective)
        object.__setattr__(self, "best_feasible_is_margined", best_is_margined)
        object.__setattr__(self, "penalty_physical", penalty_physical)
        object.__setattr__(self, "relative_penalty", relative_penalty)
        object.__setattr__(self, "fixed_reference", fixed_reference)
        object.__setattr__(
            self,
            "previous_shifted_violation",
            previous_shifted,
        )
        object.__setattr__(
            self,
            "completed_outer_iterations",
            completed_val,
        )
        object.__setattr__(
            self, "total_inner_iterations", inner_val
        )
        object.__setattr__(
            self, "total_physics_evals", physics_val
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
            "best_feasible_is_margined": self.best_feasible_is_margined,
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
            best_is_margined = data.get("best_feasible_is_margined")
        except KeyError as exc:
            raise ValueError(
                "AdaptiveALMCheckpoint.from_dict missing key " + str(exc)
            ) from exc
        if best_is_margined is not None and type(best_is_margined) is not bool:
            raise ValueError(
                "AdaptiveALMCheckpoint.best_feasible_is_margined must be bool or None"
            )
        completed_val = _integer(
            "AdaptiveALMCheckpoint.completed_outer_iterations", completed
        )
        inner_val = _integer(
            "AdaptiveALMCheckpoint.total_inner_iterations", inner
        )
        physics_val = _integer(
            "AdaptiveALMCheckpoint.total_physics_evals", physics
        )
        return cls(
            x=_real_array("AdaptiveALMCheckpoint.x", x),
            multipliers_physical=_real_array(
                "AdaptiveALMCheckpoint.multipliers_physical", multipliers
            ),
            penalty_physical=_positive(
                "AdaptiveALMCheckpoint.penalty_physical", penalty
            ),
            relative_penalty=_positive(
                "AdaptiveALMCheckpoint.relative_penalty", relative
            ),
            fixed_reference=_positive(
                "AdaptiveALMCheckpoint.fixed_reference", reference
            ),
            previous_shifted_violation=_finite(
                "AdaptiveALMCheckpoint.previous_shifted_violation", previous
            ),
            completed_outer_iterations=completed_val,
            total_inner_iterations=inner_val,
            total_physics_evals=physics_val,
            best_feasible_x=(
                None
                if best_x is None
                else _real_array("AdaptiveALMCheckpoint.best_feasible_x", best_x)
            ),
            best_feasible_objective=(
                None
                if best_objective is None
                else _finite(
                    "AdaptiveALMCheckpoint.best_feasible_objective",
                    best_objective,
                )
            ),
            best_feasible_is_margined=best_is_margined,
        )


@set_module("simsopt_alm.adaptive")
@dataclass(frozen=True)
class AdaptiveALMResult:
    """The returned state, its surrogate constraint rows, and a resumable checkpoint.

    As in ``ALMResult.max_violation``, ``max_violation`` reports the maximum
    hard violation before margins and equals ``hard_max_violation``. For
    ``success``, this maximum must be at most ``feasibility_tol``. On each
    non-topological row, the smooth, surrogate and hard signed values plus the
    row's margin must each meet that tolerance in the evaluator's constraint
    units. When the channels differ, the raw smooth violation
    ``max(constraint_values[i], 0)`` can exceed ``max_violation`` within that
    tolerance. It can exceed the tolerance on an unsuccessful solve or on a
    topological row, where the solver requires a nonpositive hard signed value.

    ``rejected_evaluations`` counts unusable physics calls in this invocation;
    ``last_rejection_message`` gives the most recent diagnostic.
    ``termination_reason`` is ``"all_trials_rejected"`` when every trial of an
    inner solve is rejected or no trial in the run was usable.
    """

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
    rejected_evaluations: int = 0
    last_rejection_message: Optional[str] = None
    surrogate_constraint_values: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        x_arr = _real_array("AdaptiveALMResult.x", self.x, expected_ndim=1)
        if x_arr.size == 0:
            raise ValueError("AdaptiveALMResult.x must be nonempty")
        last_x_arr = _real_array(
            "AdaptiveALMResult.last_x", self.last_x, expected_ndim=1
        )
        if last_x_arr.shape != x_arr.shape:
            raise ValueError(
                f"AdaptiveALMResult.last_x shape {last_x_arr.shape} != {x_arr.shape}"
            )
        names = _validate_constraint_names(self.constraint_names)
        count = len(names)
        c_vals = _real_array(
            "AdaptiveALMResult.constraint_values",
            self.constraint_values,
            expected_ndim=1,
        )
        h_vals = _real_array(
            "AdaptiveALMResult.hard_constraint_values",
            self.hard_constraint_values,
            expected_ndim=1,
        )
        mults = _real_array(
            "AdaptiveALMResult.multipliers", self.multipliers, expected_ndim=1
        )
        if c_vals.shape != (count,):
            raise ValueError(
                f"AdaptiveALMResult.constraint_values shape {c_vals.shape} != ({count},)"
            )
        if h_vals.shape != (count,):
            raise ValueError(
                f"AdaptiveALMResult.hard_constraint_values shape {h_vals.shape} != ({count},)"
            )
        if mults.shape != (count,):
            raise ValueError(
                f"AdaptiveALMResult.multipliers shape {mults.shape} != ({count},)"
            )
        if np.any(mults < 0.0):
            raise ValueError("AdaptiveALMResult.multipliers must be nonnegative")
        if isinstance(self.history, (str, bytes, Mapping, set, frozenset)):
            raise ValueError(
                "AdaptiveALMResult.history must be an ordered sequence of AdaptiveALMOuterRecord"
            )
        raw_h_dtype = getattr(self.history, "dtype", None)
        if raw_h_dtype is not None:
            try:
                np_h_dt = np.dtype(raw_h_dtype)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "AdaptiveALMResult.history must be an ordered sequence of AdaptiveALMOuterRecord"
                ) from exc
            if getattr(self.history, "ndim", None) != 1 or np_h_dt.kind != "O":
                raise ValueError(
                    "AdaptiveALMResult.history must be an ordered sequence of AdaptiveALMOuterRecord"
                )
        try:
            history_tuple = tuple(self.history)
        except TypeError as exc:
            raise ValueError(
                "AdaptiveALMResult.history must be an ordered sequence of AdaptiveALMOuterRecord"
            ) from exc
        for index, rec in enumerate(history_tuple):
            if not isinstance(rec, AdaptiveALMOuterRecord):
                raise ValueError(
                    f"AdaptiveALMResult.history[{index}] must be an AdaptiveALMOuterRecord"
                )
        if not isinstance(self.checkpoint, AdaptiveALMCheckpoint):
            raise ValueError(
                "AdaptiveALMResult.checkpoint must be an AdaptiveALMCheckpoint"
            )
        for name in ("termination_reason", "message"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"AdaptiveALMResult.{name} must be str")
        if self.restored_best_feasible_reason is not None and not isinstance(
            self.restored_best_feasible_reason, str
        ):
            raise ValueError(
                "AdaptiveALMResult.restored_best_feasible_reason must be str or None"
            )
        for name in ("success", "restored_best_feasible"):
            val_b = getattr(self, name)
            if not isinstance(val_b, (bool, np.bool_)):
                raise ValueError(f"AdaptiveALMResult.{name} must be bool")
            object.__setattr__(self, name, bool(val_b))
        object.__setattr__(self, "x", _readonly(x_arr))
        object.__setattr__(self, "last_x", _readonly(last_x_arr))
        object.__setattr__(self, "constraint_names", names)
        object.__setattr__(self, "constraint_values", _readonly(c_vals))
        object.__setattr__(self, "hard_constraint_values", _readonly(h_vals))
        object.__setattr__(self, "surrogate_constraint_values", _result_surrogate_values(
            self.constraint_values, self.surrogate_constraint_values
        ))
        object.__setattr__(self, "multipliers", _readonly(mults))
        object.__setattr__(self, "history", history_tuple)
        object.__setattr__(
            self, "objective", _finite("AdaptiveALMResult.objective", self.objective)
        )
        object.__setattr__(
            self,
            "last_objective",
            _finite("AdaptiveALMResult.last_objective", self.last_objective),
        )
        object.__setattr__(
            self, "penalty", _positive("AdaptiveALMResult.penalty", self.penalty)
        )
        for name in (
            "relative_penalty",
            "stationarity_norm",
            "complementarity_gap",
            "max_violation",
            "hard_max_violation",
        ):
            val_f = _finite(f"AdaptiveALMResult.{name}", getattr(self, name))
            if val_f < 0.0:
                raise ValueError(f"AdaptiveALMResult.{name} must be nonnegative")
            object.__setattr__(self, name, val_f)
        for name in (
            "nit",
            "outer_iterations",
            "n_physics_evals",
            "accepted_steps",
        ):
            val_i = _integer(f"AdaptiveALMResult.{name}", getattr(self, name))
            if val_i < 0:
                raise ValueError(f"AdaptiveALMResult.{name} must be nonnegative")
            object.__setattr__(self, name, val_i)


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
        self.rejected_evaluations = 0
        self.had_successful_trial_evaluation = False
        self.last_rejection_message = None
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

    def restore_last(self, key, physics: ALMPhysics) -> None:
        self._key = key
        self._physics = physics

    def _reject(self, exc: Exception) -> UnusableEvaluation:
        self.rejected_evaluations += 1
        self.last_rejection_message = f"{type(exc).__name__}: {exc}"
        return UnusableEvaluation(self.last_rejection_message)

    def evaluate(self, x_phys: np.ndarray, *, trial: bool = False) -> ALMPhysics:
        x_array = np.asarray(x_phys, dtype=float)
        key = (x_array.shape, x_array.tobytes())
        if self._physics is not None and key == self._key:
            return self._physics
        if self._max_evals is not None and self._count >= self._max_evals:
            raise _BudgetExhausted()
        self._count += 1
        try:
            physics = self._evaluate_physics(np.array(x_array, copy=True))
        except (UnusableEvaluation, RuntimeError, FloatingPointError) as exc:
            if not trial:
                raise
            raise self._reject(exc) from exc
        try:
            validated = _validate_physics(physics, self._n_dof, self._n_constraints)
        except UnusableEvaluation as exc:
            if not trial:
                raise
            raise self._reject(exc) from exc
        self._physics = validated
        self._key = key
        if trial:
            self.had_successful_trial_evaluation = True
        return self._physics


def _validate_physics(
    physics: ALMPhysics, n_dof: int, n_constraints: int
) -> ALMPhysics:
    if not isinstance(physics, ALMPhysics):
        raise ValueError("evaluate_physics must return an ALMPhysics instance")
    if not _is_real_scalar(physics.base_value):
        raise ValueError("evaluate_physics base_value must be a real scalar")
    base_value = float(physics.base_value)
    base_grad = _real_array(
        "evaluate_physics base_grad", physics.base_grad, allow_nonfinite=True
    )
    constraint_values = _real_array(
        "evaluate_physics constraint_values",
        physics.constraint_values,
        allow_nonfinite=True,
    )
    if base_grad.shape != (n_dof,):
        raise ValueError(
            "evaluate_physics base_grad shape "
            f"{base_grad.shape} != ({n_dof},)"
        )
    if constraint_values.shape != (n_constraints,):
        raise ValueError(
            "evaluate_physics constraint_values shape "
            f"{constraint_values.shape} != ({n_constraints},)"
        )
    if len(physics.constraint_grads) != n_constraints:
        raise ValueError(
            "evaluate_physics constraint_grads length "
            f"{len(physics.constraint_grads)} != {n_constraints}"
        )
    grad_arrays = []
    for index, grad in enumerate(physics.constraint_grads):
        grad_array = _real_array(
            f"evaluate_physics constraint_grads[{index}]",
            grad,
            allow_nonfinite=True,
        )
        if grad_array.shape != (n_dof,):
            raise ValueError(
                f"evaluate_physics constraint_grads[{index}] shape "
                f"{grad_array.shape} != ({n_dof},)"
            )
        grad_arrays.append(grad_array)
    extras = physics.extras
    if "nonfinite_evaluation" in extras:
        nf_flag = extras["nonfinite_evaluation"]
        if not isinstance(nf_flag, (bool, np.bool_)):
            raise ValueError(
                "evaluate_physics extras['nonfinite_evaluation'] must be a bool"
            )
    else:
        nf_flag = False
    if "search_step_success" in extras:
        step_ok = extras["search_step_success"]
        if not isinstance(step_ok, (bool, np.bool_)):
            raise ValueError(
                "evaluate_physics extras['search_step_success'] must be a bool"
            )
    else:
        step_ok = True
    extra_arrays = []
    for key in (
        "hard_signed_constraint_values",
        "hard_violation_values",
        "hard_dual_update_values",
        "surrogate_signed_constraint_values",
        "feasibility_values",
        "dual_update_values",
    ):
        if key in extras:
            values = _real_array(
                f"evaluate_physics extras[{key!r}]",
                extras[key],
                allow_nonfinite=True,
            )
            if values.shape != (n_constraints,):
                raise ValueError(
                    f"evaluate_physics extras[{key!r}] shape "
                    f"{values.shape} != ({n_constraints},)"
                )
            extra_arrays.append((key, values))

    # Schema is valid; now reject unusable/non-finite physics evaluations.
    if not np.isfinite(base_value):
        raise UnusableEvaluation("evaluate_physics returned a non-finite objective")
    if not np.all(np.isfinite(base_grad)):
        raise UnusableEvaluation(
            "evaluate_physics returned a non-finite base gradient"
        )
    if not np.all(np.isfinite(constraint_values)):
        raise UnusableEvaluation(
            "evaluate_physics returned non-finite constraint values"
        )
    for index, grad_array in enumerate(grad_arrays):
        if not np.all(np.isfinite(grad_array)):
            raise UnusableEvaluation(
                "evaluate_physics returned a non-finite constraint gradient "
                f"at row {index}"
            )
    if bool(nf_flag):
        raise UnusableEvaluation("evaluate_physics flagged a non-finite evaluation")
    if not bool(step_ok):
        raise UnusableEvaluation("evaluate_physics flagged a failed search step")
    for key, values in extra_arrays:
        if not np.all(np.isfinite(values)):
            raise UnusableEvaluation(
                f"evaluate_physics extras[{key!r}] must be finite"
            )
    return physics


def _hard_channels(physics: ALMPhysics) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    extras = physics.extras
    hard_signed = np.asarray(
        extras.get(
            "hard_signed_constraint_values",
            extras.get("dual_update_values", physics.constraint_values),
        ),
        dtype=float,
    )
    raw_hard_violation = np.asarray(
        extras.get(
            "hard_violation_values",
            extras.get("feasibility_values", np.maximum(hard_signed, 0.0)),
        ),
        dtype=float,
    )
    hard_violation = np.maximum(0.0, np.maximum(raw_hard_violation, hard_signed))
    dual_values = np.asarray(
        extras.get(
            "hard_dual_update_values",
            extras.get("dual_update_values", hard_signed),
        ),
        dtype=float,
    )
    return hard_signed, hard_violation, dual_values


def _validate_constraint_names(constraint_names) -> Tuple[str, ...]:
    """Validate a sequence of at most 500 constraint-name strings."""
    if isinstance(constraint_names, (str, bytes, Mapping, set, frozenset)):
        raise ValueError("constraint_names must be a sequence of strings")
    raw_n_dtype = getattr(constraint_names, "dtype", None)
    if raw_n_dtype is not None:
        try:
            np_n_dt = np.dtype(raw_n_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError("constraint_names must be a sequence of strings") from exc
        if getattr(constraint_names, "ndim", None) != 1 or np_n_dt.kind not in ("U", "O"):
            raise ValueError("constraint_names must be a sequence of strings")
    try:
        raw_names = list(constraint_names)
    except TypeError as exc:
        raise ValueError(
            "constraint_names must be a sequence of strings"
        ) from exc
    if len(raw_names) > 500:
        raise ValueError("constraint_names must contain at most 500 names")
    names = []
    for index, name in enumerate(raw_names):
        if not isinstance(name, str):
            raise ValueError(f"constraint_names[{index}] must be a string")
        names.append(name)
    return tuple(names)


def _validate_constraint_margins(
    constraint_margins, n_constraints: int
) -> np.ndarray:
    """Validate optional scalar or length-m nonnegative finite constraint margins."""
    if constraint_margins is None:
        margins = np.zeros(n_constraints, dtype=float)
        margins.setflags(write=False)
        return margins
    if isinstance(constraint_margins, (str, bytes, bool, np.bool_, Mapping, set, frozenset)):
        raise ValueError("constraint_margins must be scalar or a numeric vector")
    raw_m_dtype = getattr(constraint_margins, "dtype", None)
    if raw_m_dtype is not None:
        try:
            np_m_dt = np.dtype(raw_m_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "constraint_margins must be scalar or a real numeric vector"
            ) from exc
        if not (_is_real_dtype(np_m_dt) or np_m_dt.kind == "O"):
            raise ValueError(
                "constraint_margins must be scalar or a real numeric vector"
            )
    try:
        raw = np.asarray(constraint_margins, dtype=object)
    except Exception as exc:
        raise ValueError(
            "constraint_margins must be scalar or a numeric vector"
        ) from exc
    if raw.ndim == 0:
        item = raw.item()
        if not _is_real_scalar(item):
            raise ValueError(
                "constraint_margins must be a real number, not bool/string/complex"
            )
        try:
            scalar = float(item)
        except OverflowError as exc:
            raise ValueError("constraint_margins must be finite") from exc
        if not np.isfinite(scalar):
            raise ValueError("constraint_margins must be finite")
        if scalar < 0.0:
            raise ValueError("constraint_margins must be nonnegative")
        margins = np.full(n_constraints, scalar, dtype=float)
        margins.setflags(write=False)
        return margins
    if raw.ndim != 1 or raw.shape != (n_constraints,):
        raise ValueError(
            f"constraint_margins shape {raw.shape} != ({n_constraints},)"
        )
    for item in raw:
        if not _is_real_scalar(item):
            raise ValueError(
                "constraint_margins must contain real numbers, not bool/string/complex"
            )
    try:
        margins = np.array([float(item) for item in raw], dtype=float)
    except OverflowError as exc:
        raise ValueError("constraint_margins must be finite") from exc
    if not np.all(np.isfinite(margins)):
        raise ValueError("constraint_margins must be finite")
    if np.any(margins < 0.0):
        raise ValueError("constraint_margins must be nonnegative")
    margins.setflags(write=False)
    return margins


def _validate_topological_constraint_indices(
    topological_constraint_indices, n_constraints: int
) -> Tuple[int, ...]:
    """Validate a sequence of distinct integer indices in ``[0, n_constraints)``."""
    if isinstance(topological_constraint_indices, (str, bytes, Mapping, set, frozenset)):
        raise ValueError(
            "topological_constraint_indices must be a sequence of integers"
        )
    raw_t_dtype = getattr(topological_constraint_indices, "dtype", None)
    if raw_t_dtype is not None:
        try:
            np_t_dt = np.dtype(raw_t_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "topological_constraint_indices must contain integers"
            ) from exc
        if getattr(topological_constraint_indices, "ndim", None) != 1:
            raise ValueError(
                "topological_constraint_indices must be one-dimensional"
            )
        if np_t_dt.kind not in ("i", "u", "O"):
            raise ValueError(
                "topological_constraint_indices must contain integers"
            )
    try:
        raw = list(topological_constraint_indices)
    except TypeError as exc:
        raise ValueError(
            "topological_constraint_indices must be a sequence of integers"
        ) from exc
    seen = set()
    indices = []
    for index in raw:
        if not _is_strict_int(index):
            raise ValueError(
                "topological_constraint_indices must contain integers"
            )
        index_value = int(index)
        if index_value < 0 or index_value >= n_constraints:
            raise ValueError(
                "topological_constraint_indices entry "
                f"{index_value} is outside [0, {n_constraints})"
            )
        if index_value in seen:
            raise ValueError(
                "topological_constraint_indices must be distinct"
            )
        seen.add(index_value)
        indices.append(index_value)
    return tuple(sorted(indices))


def _run_topological_check(
    topological_check_fn, x_phys: np.ndarray
) -> Tuple[bool, str]:
    """Invoke ``topological_check_fn`` and validate its ``(bool, str)`` return."""
    if topological_check_fn is None:
        return True, ""
    checked = topological_check_fn(np.array(x_phys, dtype=float, copy=True))
    if not isinstance(checked, tuple) or len(checked) != 2:
        raise ValueError("topological_check_fn must return (bool, str)")
    ok, reason = checked
    if not isinstance(ok, (bool, np.bool_)):
        raise ValueError(
            "topological_check_fn must return a bool as its first item"
        )
    if not isinstance(reason, str):
        raise ValueError(
            "topological_check_fn must return a str as its second item"
        )
    return bool(ok), reason


def _float_to_int_exp(x: float) -> Tuple[int, int]:
    """Return ``(mantissa_int, exp2)`` such that ``x == mantissa_int * 2**exp2``."""
    num, den = x.as_integer_ratio()
    return num, -(den.bit_length() - 1)


def _round_int_pow2_to_float(total: int, exp2: int) -> float:
    """Round exact dyadic ``total * 2**exp2`` to IEEE-754 nearest-even float64."""
    if total == 0:
        return 0.0
    neg = total < 0
    mag = -total if neg else total
    bits = mag.bit_length()
    shift = max(bits - 53, -1074 - exp2)
    if shift > 0:
        q = mag >> shift
        rem = mag & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
        out_exp = exp2 + shift
        if q == (1 << 53):
            q >>= 1
            out_exp += 1
    else:
        q = mag
        out_exp = exp2
    if q == 0:
        return -0.0 if neg else 0.0
    if q.bit_length() + out_exp - 1 > 1023:
        return -np.inf if neg else np.inf
    val = float(np.ldexp(float(q), out_exp))
    return -val if neg else val


def _exact_dot(a: np.ndarray, b: np.ndarray, extra: float = 0.0) -> float:
    """Bit-exact column-order-invariant ``extra + dot(a, b)``."""
    a_arr = np.asarray(a, dtype=float).reshape(-1)
    b_arr = np.asarray(b, dtype=float).reshape(-1)
    terms: List[Tuple[int, int]] = []
    pos_inf = False
    neg_inf = False
    g_val = float(extra)
    if g_val != g_val:
        return float("nan")
    if g_val == np.inf:
        pos_inf = True
    elif g_val == -np.inf:
        neg_inf = True
    elif g_val != 0.0:
        terms.append(_float_to_int_exp(g_val))
    for ai_raw, bi_raw in zip(a_arr.tolist(), b_arr.tolist()):
        ai = float(ai_raw)
        bi = float(bi_raw)
        if ai != ai or bi != bi:
            return float("nan")
        if ai == np.inf or ai == -np.inf or bi == np.inf or bi == -np.inf:
            prod = ai * bi
            if prod != prod:
                return float("nan")
            if prod > 0.0:
                pos_inf = True
            else:
                neg_inf = True
            continue
        if ai == 0.0 or bi == 0.0:
            continue
        ma, ea = _float_to_int_exp(ai)
        mb, eb = _float_to_int_exp(bi)
        terms.append((ma * mb, ea + eb))
    if pos_inf and neg_inf:
        return float("nan")
    if pos_inf:
        return float("inf")
    if neg_inf:
        return float("-inf")
    if not terms:
        return 0.0
    e_min = min(e for _, e in terms)
    total = 0
    for m_i, e_i in terms:
        total += m_i << (e_i - e_min)
    return _round_int_pow2_to_float(total, e_min)


def _exact_linear_residual(
    g_f: np.ndarray, a_f: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """Compute ``g_f + a_f @ u`` with exact integer-mantissa arithmetic."""
    out = np.empty(g_f.size, dtype=float)
    for i in range(g_f.size):
        out[i] = _exact_dot(a_f[i], u, float(g_f[i]))
    return out


def _complementarity_dot(shift_vec: np.ndarray, slack_vec: np.ndarray) -> float:
    """Exact complementarity ``sum(shift_i * slack_i)`` skipping zero-slack rows.

    Structurally inactive rows (``slack_i <= 0``) contribute identically zero
    even when ``shift_i`` overflows float64, avoiding ``inf * 0 -> NaN``.
    """
    s_arr = np.asarray(shift_vec, dtype=float).reshape(-1)
    k_arr = np.asarray(slack_vec, dtype=float).reshape(-1)
    pos = k_arr > 0.0
    if not np.any(pos):
        return 0.0
    return _exact_dot(s_arr[pos], k_arr[pos], 0.0)


def _safe_bound_projected_gradient(
    gradient,
    x,
    bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]],
) -> np.ndarray:
    """Overflow-safe wrapper around ``_bound_projected_gradient``."""
    with np.errstate(over="ignore", under="ignore"):
        return _bound_projected_gradient(gradient, x, bounds)


def _safe_l2_norm(vec: np.ndarray) -> float:
    """Overflow- and underflow-safe Euclidean norm of a 1D real vector."""
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        return float(np.nan) if np.any(np.isnan(arr)) else float(np.inf)
    peak = float(np.max(np.abs(arr)))
    if peak == 0.0:
        return 0.0
    scaled = arr / peak
    with np.errstate(over="ignore", under="ignore"):
        return float(peak * np.sqrt(float(np.dot(scaled, scaled))))


def _safe_col_norms(mat: np.ndarray) -> np.ndarray:
    """Overflow- and underflow-safe column Euclidean norms of a 2D matrix."""
    arr = np.asarray(mat, dtype=float)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return np.zeros(arr.shape[1] if arr.ndim == 2 else 0, dtype=float)
    if arr.shape[0] == 0:
        return np.zeros(arr.shape[1], dtype=float)
    peaks = np.max(np.abs(arr), axis=0)
    finite_pos = np.isfinite(peaks) & (peaks > 0.0)
    out = np.zeros(arr.shape[1], dtype=float)
    if np.any(finite_pos):
        sub = arr[:, finite_pos] / peaks[finite_pos][np.newaxis, :]
        with np.errstate(over="ignore", under="ignore"):
            out[finite_pos] = peaks[finite_pos] * np.sqrt(
                np.sum(sub * sub, axis=0)
            )
    nonfinite = ~np.isfinite(peaks)
    if np.any(nonfinite):
        sub_nf = arr[:, nonfinite]
        out[nonfinite] = np.where(
            np.any(np.isnan(sub_nf), axis=0), np.nan, np.inf
        )
    return out


def _finite_vec_mag(vec: np.ndarray) -> float:
    """Guaranteed-finite scale magnitude for a finite 1D vector (L2, L-inf fallback)."""
    arr = np.asarray(vec, dtype=float).reshape(-1)
    if arr.size == 0:
        return 0.0
    nrm = _safe_l2_norm(arr)
    if np.isfinite(nrm):
        return nrm
    peak = float(np.max(np.abs(arr)))
    return peak if np.isfinite(peak) else 0.0


def _finite_col_scales(mat: np.ndarray) -> np.ndarray:
    """Guaranteed-finite positive column scales for a 2D matrix (L2, L-inf fallback)."""
    arr = np.asarray(mat, dtype=float)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return np.zeros(arr.shape[1] if arr.ndim == 2 else 0, dtype=float)
    if arr.shape[0] == 0:
        return np.ones(arr.shape[1], dtype=float)
    norms = _safe_col_norms(arr)
    peaks = np.max(np.abs(arr), axis=0)
    raw = np.where(np.isfinite(norms), norms, peaks)
    return np.where(np.isfinite(raw) & (raw > 0.0), raw, 1.0)


def _bad_trial_barrier(
    z_value: np.ndarray,
    z_anchor: np.ndarray,
    f_anchor: float,
    grad_anchor: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Return a finite barrier with a positive slope along a rejected step.

    L-BFGS-B's More-Thuente line search relies on a nonzero directional
    derivative.  Returning a huge constant with a zero gradient makes the
    search collapse to ``alpha=0``; this barrier instead grows along the
    rejected direction so the line search backtracks toward ``z_anchor``.
    """
    anchor = np.asarray(z_anchor, dtype=float)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        delta = np.asarray(z_value, dtype=float) - anchor
    dist = _safe_l2_norm(delta)
    grad_anchor = np.asarray(grad_anchor, dtype=float)
    f_base = float(f_anchor) if np.isfinite(f_anchor) else 0.0
    grad_norm = _safe_l2_norm(grad_anchor)
    if not np.isfinite(grad_norm):
        grad_norm = 0.0
    with np.errstate(over="ignore", under="ignore"):
        slope = max(
            1.0e2,
            10.0 * grad_norm,
            10.0 * max(1.0, abs(f_base)),
        )
    if not np.isfinite(slope):
        slope = 1.0e100
    if np.isfinite(dist) and dist > 1e-15:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            barrier_val = f_base + slope * (dist + 0.1)
            barrier_grad = (slope / dist) * delta
        if np.isfinite(barrier_val) and np.all(np.isfinite(barrier_grad)):
            return barrier_val, barrier_grad
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        fallback_val = f_base + slope
    if not np.isfinite(fallback_val):
        fallback_val = f_base
    return fallback_val, np.zeros_like(anchor)


def _measure(
    physics: ALMPhysics,
    x_phys: np.ndarray,
    multipliers: np.ndarray,
    penalty: float,
    base_bounds,
    constraint_margins=None,
    topological_indices=(),
) -> Dict[str, object]:
    smooth_values = np.asarray(physics.constraint_values, dtype=float)
    extras = physics.extras
    has_explicit_surrogate = "surrogate_signed_constraint_values" in extras
    surrogate_signed = np.asarray(
        extras.get("surrogate_signed_constraint_values", smooth_values),
        dtype=float,
    )
    hard_signed, hard_violation, _dual_values = _hard_channels(physics)
    count = int(smooth_values.size)
    if constraint_margins is None:
        margins = np.zeros(count, dtype=float)
    else:
        margins = np.asarray(constraint_margins, dtype=float)
    topological = np.asarray(topological_indices, dtype=int)
    active_mask = np.ones(count, dtype=bool)
    if topological.size > 0:
        active_mask[topological] = False
    active = np.nonzero(active_mask)[0]
    solver_smooth = np.array(smooth_values, dtype=float, copy=True)
    solver_surrogate = np.array(surrogate_signed, dtype=float, copy=True)
    solver_hard = np.array(hard_signed, dtype=float, copy=True)
    if active.size > 0:
        with np.errstate(over="ignore", under="ignore"):
            solver_smooth[active] += margins[active]
            solver_surrogate[active] += margins[active]
            solver_hard[active] += margins[active]
    smooth_max = _max_value(np.maximum(smooth_values[active], 0.0))
    hard_max = _max_value(hard_violation)
    solver_smooth_max = _max_value(np.maximum(solver_smooth[active], 0.0))
    solver_surrogate_max = _max_value(np.maximum(solver_surrogate[active], 0.0))
    solver_hard_max = _max_value(np.maximum(solver_hard[active], 0.0))
    topological_max = _max_value(hard_signed[topological])
    shift = np.zeros(count, dtype=float)
    surrogate_shift = np.zeros(count, dtype=float)
    grad = np.asarray(physics.base_grad, dtype=float).copy()
    if active.size > 0:
        pen_f = float(penalty)
        for idx in active:
            shift[idx] = max(
                0.0,
                _exact_dot(
                    np.array([pen_f]),
                    np.array([float(solver_smooth[idx])]),
                    float(multipliers[idx]),
                ),
            )
            surrogate_shift[idx] = max(
                0.0,
                _exact_dot(
                    np.array([pen_f]),
                    np.array([float(solver_surrogate[idx])]),
                    float(multipliers[idx]),
                ),
            )
        grads = np.stack(
            [np.asarray(physics.constraint_grads[index], dtype=float)
             for index in active],
            axis=0,
        )
        grad = _exact_linear_residual(grad, grads.T, shift[active])
    projected = _safe_bound_projected_gradient(grad, x_phys, base_bounds)
    complementarity = _complementarity_dot(
        shift[active], np.maximum(0.0, -solver_smooth[active])
    )
    solver_hard_complementarity = _complementarity_dot(
        shift[active], np.maximum(0.0, -solver_hard[active])
    )
    hard_complementarity = _complementarity_dot(
        shift[active], np.maximum(0.0, -hard_signed[active])
    )
    solver_surrogate_complementarity = _complementarity_dot(
        shift[active], np.maximum(0.0, -solver_surrogate[active])
    )
    surrogate_complementarity = _complementarity_dot(
        shift[active], np.maximum(0.0, -surrogate_signed[active])
    )
    return {
        "objective": float(physics.base_value),
        "smooth_max_violation": float(smooth_max),
        "hard_max_violation": float(hard_max),
        "solver_smooth_max_violation": float(solver_smooth_max),
        "solver_surrogate_max_violation": float(solver_surrogate_max),
        "solver_hard_max_violation": float(solver_hard_max),
        "topological_max_violation": float(topological_max),
        "stationarity_physical": _safe_l2_norm(projected),
        "augmented_grad": grad,
        "complementarity_gap": complementarity,
        "solver_hard_complementarity_gap": solver_hard_complementarity,
        "hard_complementarity_gap": hard_complementarity,
        "solver_surrogate_complementarity_gap": solver_surrogate_complementarity,
        "surrogate_complementarity_gap": surrogate_complementarity,
        "shift": shift,
        "surrogate_shift": surrogate_shift,
        "smooth_signed": smooth_values,
        "surrogate_signed": surrogate_signed,
        "has_explicit_surrogate": bool(has_explicit_surrogate),
        "hard_signed": hard_signed,
        "hard_violation": hard_violation,
    }


def _bound_endpoint(name: str, value, default: float) -> float:
    if value is None:
        return default
    if not _is_real_scalar(value):
        raise ValueError(f"{name} must be a real number or None")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite or +/-inf") from exc
    if np.isnan(number):
        raise ValueError(f"{name} must not contain NaN")
    return number


def _normalize_base_bounds(base_bounds, n_dof: int):
    if base_bounds is None:
        return None
    if isinstance(base_bounds, Bounds) or (
        hasattr(base_bounds, "lb") and hasattr(base_bounds, "ub")
    ):
        def _extract_bound_vec(raw_side, side_name: str) -> List[object]:
            if isinstance(
                raw_side, (str, bytes, bool, np.bool_, Mapping, set, frozenset)
            ):
                raise ValueError(f"{side_name} must be a real numeric bound")
            raw_s_dtype = getattr(raw_side, "dtype", None)
            if raw_s_dtype is not None:
                try:
                    np_s_dt = np.dtype(raw_s_dtype)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{side_name} must be a real numeric bound") from exc
                if not (_is_real_dtype(np_s_dt) or np_s_dt.kind == "O"):
                    raise ValueError(f"{side_name} must be a real numeric bound")
            if isinstance(raw_side, np.ndarray):
                arr = raw_side
            else:
                try:
                    arr = np.asarray(raw_side, dtype=object)
                except Exception as exc:
                    raise ValueError(
                        f"{side_name} must be a real numeric bound"
                    ) from exc
            if not (_is_real_dtype(arr.dtype) or arr.dtype.kind == "O"):
                raise ValueError(f"{side_name} must be a real numeric bound")
            if arr.ndim == 0:
                return [arr.item()] * n_dof
            if arr.ndim != 1:
                raise ValueError(f"{side_name} must be 1-dimensional")
            if arr.shape == (1,):
                return [arr[0]] * n_dof
            if arr.shape != (n_dof,):
                raise ValueError(
                    f"{side_name} shape {arr.shape} != ({n_dof},)"
                )
            return list(arr)

        lb_list = _extract_bound_vec(base_bounds.lb, "base_bounds.lb")
        ub_list = _extract_bound_vec(base_bounds.ub, "base_bounds.ub")
        raw_pairs = list(zip(lb_list, ub_list))
    else:
        if isinstance(base_bounds, (str, bytes, Mapping, set, frozenset)):
            raise ValueError(
                "base_bounds must be a sequence of (lower, upper) pairs"
            )
        raw_b_dtype = getattr(base_bounds, "dtype", None)
        if raw_b_dtype is not None:
            try:
                np_b_dt = np.dtype(raw_b_dtype)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "base_bounds must be a sequence of (lower, upper) pairs"
                ) from exc
            if not (_is_real_dtype(np_b_dt) or np_b_dt.kind == "O"):
                raise ValueError(
                    "base_bounds must contain real numeric bounds"
                )
        try:
            raw_pairs = list(base_bounds)
        except TypeError as exc:
            raise ValueError(
                "base_bounds must be a sequence of (lower, upper) pairs"
            ) from exc
        if len(raw_pairs) != n_dof:
            raise ValueError(f"base_bounds length {len(raw_pairs)} != {n_dof}")
    normalized = []
    for index, pair in enumerate(raw_pairs):
        if isinstance(pair, (str, bytes, Mapping, set, frozenset)):
            raise ValueError(
                f"base_bounds[{index}] must be a (lower, upper) pair"
            )
        try:
            lower_raw, upper_raw = pair
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"base_bounds[{index}] must be a (lower, upper) pair"
            ) from exc
        lower = _bound_endpoint(f"base_bounds[{index}][0]", lower_raw, -np.inf)
        upper = _bound_endpoint(f"base_bounds[{index}][1]", upper_raw, np.inf)
        if lower > upper:
            raise ValueError(
                f"base_bounds[{index}] lower {lower} > upper {upper}"
            )
        if lower == upper and not np.isfinite(lower):
            raise ValueError(
                f"base_bounds[{index}] must not fix a coordinate at infinity"
            )
        normalized.append((lower, upper))
    return normalized


def _scaled_bounds(physical_bounds, scale: np.ndarray, n_dof: int):
    if physical_bounds is None:
        return None
    scaled = []
    for index, (lower, upper) in enumerate(physical_bounds):
        coordinate_scale = float(scale[index])
        with np.errstate(over="ignore"):
            lower_scaled = lower / coordinate_scale
            upper_scaled = upper / coordinate_scale
        if (np.isfinite(lower) and not np.isfinite(lower_scaled)) or (
            np.isfinite(upper) and not np.isfinite(upper_scaled)
        ):
            raise ValueError(
                f"base_bounds[{index}] overflowed after coordinate scaling"
            )
        if np.isnan(lower_scaled) or np.isnan(upper_scaled) or lower_scaled > upper_scaled:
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


def _within_bounds(x_phys: np.ndarray, base_bounds) -> bool:
    if base_bounds is None:
        return True
    for index, (lower, upper) in enumerate(base_bounds):
        lower = -np.inf if lower is None else float(lower)
        upper = np.inf if upper is None else float(upper)
        if x_phys[index] < lower or x_phys[index] > upper:
            return False
    return True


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
    constraint_margins: Optional[Sequence[float]] = None,
    topological_constraint_indices: Sequence[int] = (),
    topological_check_fn: Optional[Callable[[np.ndarray], Tuple[bool, str]]] = None,
    inner_callback: Optional[Callable[[np.ndarray], None]] = None,
) -> AdaptiveALMResult:
    """Minimize ``f(x)`` subject to ``g(x) <= 0`` with an adaptive PHR ALM.

    The inner L-BFGS-B problem runs in coordinates ``z`` with
    ``x_phys = variable_scales * z`` (ones when omitted), on the scaled box
    ``base_bounds / variable_scales``.  Physics is evaluated only at
    ``x_phys``; the most recent result is reused across the outer boundary and
    the first inner evaluation.

    On a resumed incumbent, an inner trial or its certification, evaluator
    ``UnusableEvaluation``, ``RuntimeError`` and ``FloatingPointError`` reject
    the point. A plain evaluator ``ValueError`` and errors in the schema of
    returned physics propagate.

    ``max_physics_evals`` caps unique physics calls, including those recorded
    in ``resume_from``.  A budget stop returns the best certified hard-feasible
    incumbent (when one exists) rather than the last trial point.
    """
    settings = AdaptiveALMSettings() if settings is None else settings
    if not isinstance(settings, AdaptiveALMSettings):
        raise ValueError("settings must be an AdaptiveALMSettings instance")
    if not callable(evaluate_physics):
        raise TypeError("evaluate_physics must be callable")
    if on_outer_step is not None and not callable(on_outer_step):
        raise TypeError("on_outer_step must be callable or None")
    if accepted_callback is not None and not callable(accepted_callback):
        raise TypeError("accepted_callback must be callable or None")
    if inner_callback is not None and not callable(inner_callback):
        raise TypeError("inner_callback must be callable or None")
    if topological_check_fn is not None and not callable(topological_check_fn):
        raise TypeError("topological_check_fn must be callable or None")

    x0_array = _real_array("x0", x0)
    if x0_array.ndim != 1 or x0_array.size == 0:
        raise ValueError("x0 must be a nonempty one-dimensional array")
    if x0_array.size > 10000:
        raise ValueError("x0 must have at most 10000 coordinates")
    n_dof = int(x0_array.size)

    names = _validate_constraint_names(constraint_names)
    n_constraints = len(names)

    margins = _validate_constraint_margins(constraint_margins, n_constraints)
    topological_tuple = _validate_topological_constraint_indices(
        topological_constraint_indices, n_constraints
    )
    topological_indices = np.asarray(topological_tuple, dtype=int)
    non_topological_mask = np.ones(n_constraints, dtype=bool)
    if topological_indices.size > 0:
        non_topological_mask[topological_indices] = False
    non_topological_indices = np.nonzero(non_topological_mask)[0]
    active_margins = margins[non_topological_indices]

    if variable_scales is None:
        scale = np.ones(n_dof, dtype=float)
    else:
        scale = _real_array("variable_scales", variable_scales)
        if scale.shape != (n_dof,):
            raise ValueError(
                f"variable_scales shape {scale.shape} != ({n_dof},)"
            )
        if np.any(scale <= 0.0):
            raise ValueError("variable_scales must be finite and positive")
    scale.setflags(write=False)

    physical_bounds = _normalize_base_bounds(base_bounds, n_dof)
    bounds = _scaled_bounds(physical_bounds, scale, n_dof)

    def _to_physical(z_value: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            x_val = scale * np.asarray(z_value, dtype=float)
        if physical_bounds is not None:
            x_val = _clip_to_bounds(x_val, physical_bounds)
        return x_val

    def _scale_to_z(x_value: np.ndarray, label: str) -> np.ndarray:
        clipped = _clip_to_bounds(x_value, physical_bounds)
        with np.errstate(over="ignore"):
            z_raw = clipped / scale
        if not np.all(np.isfinite(z_raw)):
            raise ValueError(
                f"{label} overflowed to a non-finite value after coordinate scaling"
            )
        return _clip_to_bounds(z_raw, bounds)

    z = _scale_to_z(x0_array, "x0")
    x_phys = _to_physical(z)

    # Validate optional initial values even when resume_from is supplied so bad
    # arguments fail loudly rather than being silently ignored.
    validated_initial_multipliers = None
    if initial_multipliers is not None:
        _real_array("initial_multipliers", initial_multipliers)
        validated_initial_multipliers = validate_initial_multipliers(
            initial_multipliers, n_constraints
        )
    validated_initial_penalty = (
        None
        if initial_penalty is None
        else _positive("initial_penalty", initial_penalty)
    )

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
        z = _scale_to_z(np.asarray(checkpoint.x, dtype=float), "resume_from.x")
        x_phys = _to_physical(z)
        multipliers = np.asarray(checkpoint.multipliers_physical, dtype=float).copy()
        penalty_physical = float(checkpoint.penalty_physical)
        relative_penalty = float(checkpoint.relative_penalty)
        fixed_reference = float(checkpoint.fixed_reference)
        previous_shifted_violation = float(
            checkpoint.previous_shifted_violation
        )
        completed = int(checkpoint.completed_outer_iterations)
        has_violation_history = bool(completed > 0)
        total_inner_iterations = int(checkpoint.total_inner_iterations)
        initial_evals = int(checkpoint.total_physics_evals)
        # Treat a checkpoint incumbent as unverified until re-certified against
        # the current bounds, physics, margins, and topology rules.
        resumed_candidate_x = (
            None
            if checkpoint.best_feasible_x is None
            else np.array(checkpoint.best_feasible_x, dtype=float, copy=True)
        )
        best_margined_x = None
        best_margined_objective = None
        best_margined_physics = None
        best_physical_x = None
        best_physical_objective = None
        best_physical_physics = None
    else:
        checkpoint = None
        if validated_initial_multipliers is None:
            multipliers = np.zeros(n_constraints, dtype=float)
        else:
            multipliers = validated_initial_multipliers.copy()
        if validated_initial_penalty is not None:
            penalty_physical = validated_initial_penalty
        else:
            penalty_physical = settings.relative_penalty_init
        relative_penalty = settings.relative_penalty_init
        fixed_reference = None
        previous_shifted_violation = 0.0
        completed = 0
        has_violation_history = False
        total_inner_iterations = 0
        initial_evals = 0
        resumed_candidate_x = None
        best_margined_x = None
        best_margined_objective = None
        best_margined_physics = None
        best_physical_x = None
        best_physical_objective = None
        best_physical_physics = None

    if topological_indices.size > 0:
        multipliers = np.array(multipliers, dtype=float, copy=True)
        multipliers[topological_indices] = 0.0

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
    first_cache_key = cache.last_key
    first_objective = float(first_physics.base_value)
    if fixed_reference is None or settings.dynamic_reference:
        _warn_if_reference_at_floor(
            first_objective, settings.reference_floor, AdaptiveALMSettings.reference_floor,
            "AdaptiveALMSettings.reference_floor",
        )
    if fixed_reference is None:
        fixed_reference = max(abs(first_objective), settings.reference_floor)

    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        penalty_cap_raw = settings.relative_penalty_max * fixed_reference
    if not np.isfinite(penalty_cap_raw):
        fixed_penalty_cap = _MAX_FINITE_SCALE
    elif penalty_cap_raw <= 0.0:
        fixed_penalty_cap = float(np.finfo(float).tiny)
    else:
        fixed_penalty_cap = min(penalty_cap_raw, _MAX_FINITE_SCALE)
    if checkpoint is None:
        if validated_initial_penalty is None:
            with np.errstate(over="ignore", under="ignore"):
                raw_init_penalty = relative_penalty * fixed_reference
            penalty_physical = (
                min(raw_init_penalty, _MAX_FINITE_SCALE)
                if np.isfinite(raw_init_penalty)
                else _MAX_FINITE_SCALE
            )
            if not np.isfinite(penalty_physical) or penalty_physical <= 0.0:
                raise ValueError(
                    "initial physical penalty overflowed or underflowed"
                )
        else:
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                raw_rel = penalty_physical / fixed_reference
            if not np.isfinite(raw_rel) or raw_rel <= 0.0:
                raise ValueError(
                    "initial_penalty / fixed_reference overflowed or underflowed"
                )
            relative_penalty = raw_rel

    if settings.adaptive_penalty:
        relative_penalty = min(relative_penalty, settings.relative_penalty_max)
    else:
        penalty_physical = min(penalty_physical, fixed_penalty_cap)
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            raw_rel = penalty_physical / fixed_reference
        if not np.isfinite(raw_rel) or raw_rel <= 0.0:
            raise ValueError(
                "penalty_physical / fixed_reference overflowed or underflowed"
            )
        relative_penalty = min(raw_rel, settings.relative_penalty_max)

    def _passes_topological(
        x_value: np.ndarray, physics_value: ALMPhysics
    ) -> bool:
        if topological_indices.size > 0:
            hard_signed_value = _hard_channels(physics_value)[0]
            if not bool(np.all(hard_signed_value[topological_indices] <= 0.0)):
                return False
        if topological_check_fn is not None:
            return _run_topological_check(topological_check_fn, x_value)[0]
        return True

    def _passes_margined(
        x_value: np.ndarray, physics_value: ALMPhysics
    ) -> bool:
        if not _passes_topological(x_value, physics_value):
            return False
        smooth_values = np.asarray(physics_value.constraint_values, dtype=float)
        surrogate_values = np.asarray(
            physics_value.extras.get(
                "surrogate_signed_constraint_values", smooth_values
            ),
            dtype=float,
        )
        hard_signed_value, hard_violation_value, _ = _hard_channels(
            physics_value
        )
        if non_topological_indices.size > 0:
            with np.errstate(over="ignore", under="ignore"):
                hard_m = (
                    hard_signed_value[non_topological_indices]
                    + margins[non_topological_indices]
                )
                smooth_m = (
                    smooth_values[non_topological_indices]
                    + margins[non_topological_indices]
                )
                surr_m = (
                    surrogate_values[non_topological_indices]
                    + margins[non_topological_indices]
                )
            if (
                np.any(hard_m > settings.feasibility_tol)
                or np.any(smooth_m > settings.feasibility_tol)
                or np.any(surr_m > settings.feasibility_tol)
            ):
                return False
        return _max_value(hard_violation_value) <= settings.feasibility_tol

    def _passes_physical(
        x_value: np.ndarray, physics_value: ALMPhysics
    ) -> bool:
        if not _passes_topological(x_value, physics_value):
            return False
        hard_violation_value = _hard_channels(physics_value)[1]
        return _max_value(hard_violation_value) <= settings.feasibility_tol

    # Validate topological_check_fn return shape/types loudly on x0.
    _run_topological_check(topological_check_fn, x_phys)

    if _passes_margined(x_phys, first_physics) and (
        best_margined_objective is None
        or first_objective < best_margined_objective
    ):
        best_margined_x = np.array(x_phys, dtype=float, copy=True)
        best_margined_objective = first_objective
        best_margined_physics = first_physics
    if _passes_physical(x_phys, first_physics) and (
        best_physical_objective is None
        or first_objective < best_physical_objective
    ):
        best_physical_x = np.array(x_phys, dtype=float, copy=True)
        best_physical_objective = first_objective
        best_physical_physics = first_physics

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
    topological_iterate = False

    def current_reference(physics: ALMPhysics) -> float:
        if settings.dynamic_reference:
            return max(
                abs(float(physics.base_value)), settings.reference_floor
            )
        return float(fixed_reference)

    def consider_best(
        x_value: np.ndarray,
        physics: ALMPhysics,
        margined_x: Optional[np.ndarray],
        margined_objective: Optional[float],
        margined_physics: Optional[ALMPhysics],
        physical_x: Optional[np.ndarray],
        physical_objective: Optional[float],
        physical_physics: Optional[ALMPhysics],
    ):
        objective = float(physics.base_value)
        if _passes_margined(x_value, physics) and (
            margined_objective is None or objective < margined_objective
        ):
            margined_x = np.array(x_value, dtype=float, copy=True)
            margined_objective = objective
            margined_physics = physics
        if _passes_physical(x_value, physics) and (
            physical_objective is None or objective < physical_objective
        ):
            physical_x = np.array(x_value, dtype=float, copy=True)
            physical_objective = objective
            physical_physics = physics
        return (
            margined_x,
            margined_objective,
            margined_physics,
            physical_x,
            physical_objective,
            physical_physics,
        )

    use_scale_relative_tol = bool(
        settings.dynamic_reference or settings.adaptive_penalty
    )

    def _is_kkt_converged(measure_dict: dict, ref_value: float) -> bool:
        if measure_dict["topological_max_violation"] > 0.0:
            return False
        if not measure_dict.get("topological_fn_ok", True):
            return False
        if (
            max(
                measure_dict["solver_smooth_max_violation"],
                measure_dict["solver_surrogate_max_violation"],
                measure_dict["solver_hard_max_violation"],
                measure_dict["hard_max_violation"],
            )
            > settings.feasibility_tol
        ):
            return False
        if non_topological_indices.size > 0:
            smooth_active = measure_dict["smooth_signed"][non_topological_indices]
            surr_active = measure_dict["surrogate_signed"][non_topological_indices]
            hard_active = measure_dict["hard_signed"][non_topological_indices]
            if np.any((smooth_active != hard_active) | (surr_active != hard_active)):
                active_shift = np.maximum(
                    measure_dict["shift"][non_topological_indices],
                    measure_dict["surrogate_shift"][non_topological_indices],
                )
                with np.errstate(over="ignore", under="ignore"):
                    diff_sh = np.abs(smooth_active - hard_active)
                    diff_uh = np.abs(surr_active - hard_active)
                if np.any(
                    (active_shift > 0.0)
                    & (np.maximum(diff_sh, diff_uh) > settings.feasibility_tol)
                ):
                    return False
                channel_solver_comp = max(
                    measure_dict["solver_hard_complementarity_gap"],
                    measure_dict["solver_surrogate_complementarity_gap"],
                )
                with np.errstate(over="ignore", under="ignore", divide="ignore"):
                    hard_comp_eff = (
                        channel_solver_comp / fixed_reference
                        if use_scale_relative_tol
                        else channel_solver_comp
                    )
                if (
                    hard_comp_eff > settings.feasibility_tol
                    or channel_solver_comp > settings.feasibility_tol
                ):
                    return False
                if (
                    not bool(np.any(active_margins > 0.0))
                    and max(
                        measure_dict["hard_complementarity_gap"],
                        measure_dict["surrogate_complementarity_gap"],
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
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                norm_grad = measure_dict["augmented_grad"] / fixed_reference
                comp_scaled = (
                    measure_dict["complementarity_gap"] / fixed_reference
                )
            if physical_bounds is not None:
                stat_scaled = _safe_l2_norm(
                    _safe_bound_projected_gradient(
                        norm_grad, measure_dict["x_phys"], physical_bounds
                    )
                )
            else:
                stat_scaled = _safe_l2_norm(norm_grad)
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

    def _refresh_adaptive_penalty(reference_value: float) -> None:
        nonlocal penalty_physical
        with np.errstate(over="ignore", under="ignore"):
            scaled = relative_penalty * reference_value
        if not np.isfinite(scaled) or scaled > _MAX_FINITE_SCALE:
            penalty_physical = _MAX_FINITE_SCALE
        elif scaled <= 0.0:
            penalty_physical = float(np.finfo(float).tiny)
        else:
            penalty_physical = float(scaled)

    def _measure_is_finite(m_dict: Dict[str, object]) -> bool:
        return bool(
            np.isfinite(m_dict["stationarity_physical"])
            and np.isfinite(m_dict["complementarity_gap"])
            and np.isfinite(m_dict["smooth_max_violation"])
            and np.isfinite(m_dict["hard_max_violation"])
            and np.isfinite(m_dict["solver_smooth_max_violation"])
            and np.isfinite(m_dict["solver_surrogate_max_violation"])
            and np.isfinite(m_dict["solver_hard_max_violation"])
        )

    # Re-certify any resumed checkpoint incumbent up front (before the outer
    # loop can consume the remaining budget) unless the starting iterate is
    # already KKT-converged.
    first_ref = current_reference(first_physics)
    if settings.adaptive_penalty:
        _refresh_adaptive_penalty(first_ref)
    first_topo_fn_ok = _run_topological_check(topological_check_fn, x_phys)[0]
    first_measure = _measure(
        first_physics,
        x_phys,
        multipliers,
        penalty_physical,
        physical_bounds,
        margins,
        topological_indices,
    )
    if not _measure_is_finite(first_measure):
        raise ValueError(
            "augmented Lagrangian diagnostics overflowed float64 at the initial iterate"
        )
    first_measure["x_phys"] = x_phys
    first_measure["topological_fn_ok"] = first_topo_fn_ok
    first_already_converged = _is_kkt_converged(first_measure, first_ref)
    if (
        resumed_candidate_x is not None
        and not first_already_converged
        and _within_bounds(resumed_candidate_x, physical_bounds)
        and not np.array_equal(resumed_candidate_x, x_phys)
    ):
        try:
            resumed_candidate_physics = cache.evaluate(resumed_candidate_x, trial=True)
        except (_BudgetExhausted, UnusableEvaluation):
            resumed_candidate_physics = None
        if resumed_candidate_physics is not None:
            (
                best_margined_x,
                best_margined_objective,
                best_margined_physics,
                best_physical_x,
                best_physical_objective,
                best_physical_physics,
            ) = consider_best(
                resumed_candidate_x,
                resumed_candidate_physics,
                best_margined_x,
                best_margined_objective,
                best_margined_physics,
                best_physical_x,
                best_physical_objective,
                best_physical_physics,
            )
            cache.restore_last(first_cache_key, first_physics)

    outer_iteration = completed
    while outer_iteration < settings.max_outer_iterations:
        outer_iteration += 1
        outer_physics = cache.evaluate(x_phys)
        last_physics = outer_physics
        last_x = np.array(x_phys, dtype=float, copy=True)
        last_objective = float(outer_physics.base_value)
        reference = current_reference(outer_physics)
        last_reference = reference
        outer_hard_signed = _hard_channels(outer_physics)[0]
        outer_topo_cap = np.full(n_constraints, np.inf, dtype=float)
        if topological_indices.size > 0:
            outer_topo_cap[topological_indices] = np.maximum(
                0.0,
                outer_hard_signed[topological_indices],
            )
        outer_topo_fn_ok = _run_topological_check(
            topological_check_fn, x_phys
        )[0]
        prev_start_penalty = (penalty_physical, relative_penalty)
        if settings.adaptive_penalty:
            _refresh_adaptive_penalty(reference)
        else:
            penalty_physical = min(penalty_physical, fixed_penalty_cap)
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                rel_raw = float(penalty_physical) / float(fixed_reference)
            if not np.isfinite(rel_raw):
                relative_penalty = settings.relative_penalty_max
            elif rel_raw <= 0.0:
                relative_penalty = float(np.finfo(float).tiny)
            else:
                relative_penalty = min(rel_raw, settings.relative_penalty_max)
        (
            best_margined_x,
            best_margined_objective,
            best_margined_physics,
            best_physical_x,
            best_physical_objective,
            best_physical_physics,
        ) = consider_best(
            x_phys,
            outer_physics,
            best_margined_x,
            best_margined_objective,
            best_margined_physics,
            best_physical_x,
            best_physical_objective,
            best_physical_physics,
        )

        eff_multiplier_max = (
            None
            if settings.multiplier_max is None
            else float(settings.multiplier_max) * max(1.0, reference)
        )
        start_measure = _measure(
            outer_physics,
            x_phys,
            multipliers,
            penalty_physical,
            physical_bounds,
            margins,
            topological_indices,
        )
        if not _measure_is_finite(start_measure):
            penalty_physical, relative_penalty = prev_start_penalty
            termination_reason = "penalty_cap_reached"
            message = (
                "penalty refresh would overflow float64 augmented "
                "Lagrangian diagnostics; retaining the last finite state"
            )
            break
        start_measure["x_phys"] = x_phys
        start_measure["topological_fn_ok"] = outer_topo_fn_ok
        if _is_kkt_converged(start_measure, reference):
            termination_reason = "converged"
            message = "KKT tolerances met at the outer iterate"
            break

        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            gtol_physical = min(
                settings.stationarity_tol * (fixed_reference if use_scale_relative_tol else 1.0),
                settings.relative_stationarity_tol * fixed_reference,
            )
            scale_min = float(np.min(scale)) if scale.size > 0 else 1.0
            inner_gtol = max(
                1e-30, min(1e-4, gtol_physical * min(1.0, scale_min) / reference)
            )
        effective_maxcor = int(
            min(
                settings.maxcor,
                max(1, n_dof),
                settings.inner_maxiter_per_outer,
            )
        )

        inner_best = [
            best_margined_x,
            best_margined_objective,
            best_margined_physics,
            best_physical_x,
            best_physical_objective,
            best_physical_physics,
        ]
        inner_cb_iters = [0]

        def _augmented_from_physics(physics: ALMPhysics) -> Tuple[float, np.ndarray]:
            values = np.asarray(physics.constraint_values, dtype=float)
            reference_value = float(reference)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                penalty_scaled = float(penalty_physical) / reference_value
                active_values = values[non_topological_indices] + active_margins
                active_multipliers_scaled = (
                    multipliers[non_topological_indices] / reference_value
                )
                shift_scaled = np.maximum(
                    0.0,
                    active_multipliers_scaled
                    + penalty_scaled * active_values,
                )
                terms = _augmented_terms(
                    shift_scaled,
                    active_multipliers_scaled,
                    np.full(active_values.size, penalty_scaled, dtype=float),
                    active_values,
                )
                total = float(physics.base_value) / reference_value
                if active_values.size > 0:
                    total += float(np.sum(terms))
                gradient_scaled = (
                    np.asarray(physics.base_grad, dtype=float) / reference_value
                )
                if active_values.size > 0:
                    grads = np.stack(
                        [
                            np.asarray(
                                physics.constraint_grads[index], dtype=float
                            )
                            for index in non_topological_indices
                        ],
                        axis=0,
                    )
                    gradient_scaled = gradient_scaled + np.tensordot(
                        shift_scaled, grads, axes=(0, 0)
                    )
                gradient_z = gradient_scaled * scale
            return float(total), gradient_z

        # Seed the good-trial anchor directly from the already-evaluated outer
        # iterate (no extra physics call or cache miss).
        z_anchor = np.array(z, dtype=float, copy=True)
        f_anchor, grad_anchor = _augmented_from_physics(outer_physics)
        if not (np.isfinite(f_anchor) and np.all(np.isfinite(grad_anchor))):
            with np.errstate(over="ignore"):
                f_anchor = float(start_measure["objective"]) / reference
                grad_anchor = np.array(
                    start_measure["augmented_grad"] * scale / reference,
                    dtype=float,
                    copy=True,
                )
        if not np.isfinite(f_anchor):
            f_anchor = 0.0
        if not np.all(np.isfinite(grad_anchor)):
            grad_anchor = np.zeros(n_dof, dtype=float)
        last_valid_key = (z_anchor.shape, z_anchor.tobytes())
        last_valid_eval = (z_anchor, f_anchor, grad_anchor)

        def on_inner_accept(z_accepted):
            nonlocal z_anchor, f_anchor, grad_anchor
            inner_cb_iters[0] += 1
            z_acc = np.asarray(z_accepted, dtype=float)
            acc_z_key = (z_acc.shape, z_acc.tobytes())
            if acc_z_key == last_valid_key:
                z_anchor, f_anchor, grad_anchor = last_valid_eval
            x_acc = _to_physical(z_acc)
            if inner_callback is not None:
                inner_callback(np.array(x_acc, dtype=float, copy=True))
            if (
                cache.last_key == (x_acc.shape, x_acc.tobytes())
                and cache.last_physics is not None
            ):
                if acc_z_key != last_valid_key:
                    acc_f, acc_g = _augmented_from_physics(cache.last_physics)
                    if np.isfinite(acc_f) and np.all(np.isfinite(acc_g)):
                        z_anchor = np.array(z_acc, dtype=float, copy=True)
                        f_anchor = float(acc_f)
                        grad_anchor = np.array(acc_g, dtype=float, copy=True)
                (
                    inner_best[0],
                    inner_best[1],
                    inner_best[2],
                    inner_best[3],
                    inner_best[4],
                    inner_best[5],
                ) = consider_best(
                    x_acc,
                    cache.last_physics,
                    inner_best[0],
                    inner_best[1],
                    inner_best[2],
                    inner_best[3],
                    inner_best[4],
                    inner_best[5],
                )

        rejections_at_start = cache.rejected_evaluations
        had_usable_trial = False

        def objective_and_gradient(z_value):
            nonlocal last_valid_key, last_valid_eval, had_usable_trial
            x_trial_phys = _to_physical(z_value)
            if not np.all(np.isfinite(x_trial_phys)):
                return _bad_trial_barrier(
                    z_value, z_anchor, f_anchor, grad_anchor
                )
            if outer_topo_fn_ok and topological_check_fn is not None:
                if not _run_topological_check(
                    topological_check_fn, x_trial_phys
                )[0]:
                    return _bad_trial_barrier(
                        z_value, z_anchor, f_anchor, grad_anchor
                    )
            try:
                physics = cache.evaluate(x_trial_phys, trial=True)
            except UnusableEvaluation:
                return _bad_trial_barrier(
                    z_value, z_anchor, f_anchor, grad_anchor
                )
            hard_signed_value = _hard_channels(physics)[0]
            if topological_indices.size > 0 and np.any(
                hard_signed_value[topological_indices]
                > outer_topo_cap[topological_indices]
            ):
                return _bad_trial_barrier(
                    z_value, z_anchor, f_anchor, grad_anchor
                )
            total, gradient_z = _augmented_from_physics(physics)
            if not (
                np.isfinite(total)
                and np.all(np.isfinite(gradient_z))
            ):
                return _bad_trial_barrier(
                    z_value, z_anchor, f_anchor, grad_anchor
                )
            if not np.array_equal(x_trial_phys, x_phys):
                had_usable_trial = True
            z_copy = np.array(z_value, dtype=float, copy=True)
            last_valid_key = (z_copy.shape, z_copy.tobytes())
            last_valid_eval = (
                z_copy,
                float(total),
                np.array(gradient_z, dtype=float, copy=True),
            )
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
            (
                best_margined_x,
                best_margined_objective,
                best_margined_physics,
                best_physical_x,
                best_physical_objective,
                best_physical_physics,
            ) = (
                inner_best[0],
                inner_best[1],
                inner_best[2],
                inner_best[3],
                inner_best[4],
                inner_best[5],
            )
            total_inner_iterations += int(inner_cb_iters[0])
            if cache.rejected_evaluations > rejections_at_start and not had_usable_trial:
                termination_reason = "all_trials_rejected"
                message = cache.last_rejection_message
                break
            budget_exhausted = True
            termination_reason = "physics_budget_exhausted"
            message = (
                "physics budget exhausted during the inner solve; returning "
                "the best certified hard-feasible incumbent"
            )
            break
        (
            best_margined_x,
            best_margined_objective,
            best_margined_physics,
            best_physical_x,
            best_physical_objective,
            best_physical_physics,
        ) = (
            inner_best[0],
            inner_best[1],
            inner_best[2],
            inner_best[3],
            inner_best[4],
            inner_best[5],
        )
        inner_status = str(getattr(inner_result, "status", 0))
        inner_message = str(getattr(inner_result, "message", ""))
        inner_nit = int(getattr(inner_result, "nit", 0) or 0)
        inner_nfev = int(getattr(inner_result, "nfev", 0) or 0)
        total_inner_iterations += inner_nit

        if cache.rejected_evaluations > rejections_at_start and not had_usable_trial:
            termination_reason = "all_trials_rejected"
            message = cache.last_rejection_message
            break
        z_trial = np.asarray(inner_result.x, dtype=float)
        if z_trial.shape != (n_dof,) or not np.all(np.isfinite(z_trial)):
            inner_failed = True
            inner_status = "nonfinite"
            inner_message = "L-BFGS-B returned a non-finite iterate"
        else:
            x_trial = _to_physical(z_trial)
            if not np.all(np.isfinite(x_trial)):
                inner_failed = True
                inner_status = "nonfinite"
                inner_message = "L-BFGS-B iterate overflowed physical coordinates"
            else:
                try:
                    trial_physics = cache.evaluate(x_trial, trial=True)
                except _BudgetExhausted:
                    budget_exhausted = True
                    termination_reason = "physics_budget_exhausted"
                    message = (
                        "physics budget exhausted certifying the inner iterate; "
                        "returning the best certified hard-feasible incumbent"
                    )
                    break
                except UnusableEvaluation:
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

        trial_hard_signed = _hard_channels(trial_physics)[0]
        trial_topo_fn_ok = _run_topological_check(
            topological_check_fn, x_trial
        )[0]
        if (
            topological_indices.size > 0
            and np.any(
                trial_hard_signed[topological_indices]
                > outer_topo_cap[topological_indices]
            )
        ) or (outer_topo_fn_ok and not trial_topo_fn_ok):
            topological_iterate = True
            termination_reason = "topological_inner_iterate"
            message = (
                "the inner solve crossed a topological constraint; the "
                "previous certified state is retained"
            )
            break

        measure = _measure(
            trial_physics,
            x_trial,
            multipliers,
            penalty_physical,
            physical_bounds,
            margins,
            topological_indices,
        )
        if not _measure_is_finite(measure):
            nonfinite_iterate = True
            termination_reason = "nonfinite_inner_iterate"
            message = (
                "augmented Lagrangian diagnostics overflowed float64 at the "
                "inner iterate; the previous certified state is retained"
            )
            break
        measure["x_phys"] = x_trial
        measure["topological_fn_ok"] = trial_topo_fn_ok
        converged = _is_kkt_converged(measure, reference)

        dual_updated = False
        _, _, dual_values = _hard_channels(trial_physics)
        solver_dual = np.array(dual_values, dtype=float, copy=True)
        if non_topological_indices.size > 0:
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                solver_dual[non_topological_indices] += active_margins
                shifted_violation = float(
                    _max_value(
                        np.abs(
                            np.maximum(
                                solver_dual[non_topological_indices],
                                -multipliers[non_topological_indices]
                                / penalty_physical,
                            )
                        )
                    )
                )
        else:
            shifted_violation = 0.0
        if not np.isfinite(shifted_violation):
            nonfinite_iterate = True
            termination_reason = "nonfinite_inner_iterate"
            message = (
                "shifted violation overflowed float64 at the inner iterate; "
                "the previous certified state is retained"
            )
            break
        if not converged and non_topological_indices.size > 0:
            if settings.use_dual_update_gate:
                if use_scale_relative_tol:
                    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                        norm_grad = measure["augmented_grad"] / fixed_reference
                        penalty_ratio = (
                            float(penalty_physical) / float(fixed_reference)
                        )
                    if physical_bounds is not None:
                        stationarity_for_gate = _safe_l2_norm(
                            _safe_bound_projected_gradient(
                                norm_grad, x_trial, physical_bounds
                            )
                        )
                    else:
                        stationarity_for_gate = _safe_l2_norm(norm_grad)
                    penalty_for_gate = max(
                        1e-12,
                        min(penalty_ratio, _MAX_FINITE_SCALE)
                        if np.isfinite(penalty_ratio)
                        else _MAX_FINITE_SCALE,
                    )
                else:
                    stationarity_for_gate = float(
                        measure["stationarity_physical"]
                    )
                    penalty_for_gate = max(1e-12, float(penalty_physical))
                gate_feas_tol, gate_stat_tol = alm_penalty_schedule_tolerances(
                    gate_alm_settings, penalty_for_gate
                )
                gate = _dual_update_gate_satisfied(
                    max_feasibility_violation=max(
                        measure["solver_smooth_max_violation"],
                        measure["solver_surrogate_max_violation"],
                    ),
                    hard_max_violation=max(
                        measure["solver_hard_max_violation"],
                        measure["hard_max_violation"],
                    ),
                    stationarity_norm=stationarity_for_gate,
                    update_feasibility_tol=gate_feas_tol,
                    update_stationarity_tol=gate_stat_tol,
                )
            else:
                gate = True
            prev_multipliers = np.array(multipliers, dtype=float, copy=True)
            if gate:
                updated = np.array(multipliers, dtype=float, copy=True)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    raw_updated = (
                        multipliers[non_topological_indices]
                        + penalty_physical
                        * solver_dual[non_topological_indices]
                    )
                mult_cap = (
                    min(eff_multiplier_max, _MAX_FINITE_SCALE)
                    if (
                        eff_multiplier_max is not None
                        and np.isfinite(eff_multiplier_max)
                    )
                    else _MAX_FINITE_SCALE
                )
                clipped_updated = np.where(
                    np.isfinite(raw_updated),
                    np.minimum(np.maximum(0.0, raw_updated), mult_cap),
                    np.where(raw_updated > 0.0, mult_cap, 0.0),
                )
                updated[non_topological_indices] = clipped_updated
                if topological_indices.size > 0:
                    updated[topological_indices] = 0.0
                dual_check = _measure(
                    trial_physics,
                    x_trial,
                    updated,
                    penalty_physical,
                    physical_bounds,
                    margins,
                    topological_indices,
                )
                if _measure_is_finite(dual_check):
                    dual_updated = bool(np.any(updated != multipliers))
                    multipliers = updated
        else:
            prev_multipliers = np.array(multipliers, dtype=float, copy=True)

        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            rec_pen_scaled = float(penalty_physical / reference)
            rec_rel_pen = float(
                relative_penalty
                if settings.adaptive_penalty
                else penalty_physical / fixed_reference
            )
        if not np.isfinite(rec_pen_scaled):
            rec_pen_scaled = _MAX_FINITE_SCALE
        elif rec_pen_scaled <= 0.0:
            rec_pen_scaled = float(np.finfo(float).tiny)
        if not np.isfinite(rec_rel_pen):
            rec_rel_pen = _MAX_FINITE_SCALE
        elif rec_rel_pen <= 0.0:
            rec_rel_pen = float(np.finfo(float).tiny)
        record = AdaptiveALMOuterRecord(
            outer_iteration=outer_iteration,
            reference=float(reference),
            penalty_physical=float(penalty_physical),
            penalty_scaled=rec_pen_scaled,
            relative_penalty=rec_rel_pen,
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
        (
            best_margined_x,
            best_margined_objective,
            best_margined_physics,
            best_physical_x,
            best_physical_objective,
            best_physical_physics,
        ) = consider_best(
            x_phys,
            trial_physics,
            best_margined_x,
            best_margined_objective,
            best_margined_physics,
            best_physical_x,
            best_physical_objective,
            best_physical_physics,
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

        prev_penalty_state = (penalty_physical, relative_penalty)
        penalty_cap_blocked = False
        if shifted_violation <= settings.relax_feasibility_tol:
            if settings.adaptive_penalty:
                with np.errstate(over="ignore", under="ignore"):
                    relative_penalty = max(
                        settings.relative_penalty_min,
                        float(relative_penalty) * float(settings.penalty_relax),
                    )
                _refresh_adaptive_penalty(current_reference(trial_physics))
            previous_shifted_violation = shifted_violation
            has_violation_history = True
        elif has_violation_history and shifted_violation <= (
            settings.sufficient_decrease_tau * previous_shifted_violation
        ):
            previous_shifted_violation = shifted_violation
            has_violation_history = True
        else:
            previous_shifted_violation = shifted_violation
            has_violation_history = True
            if settings.adaptive_penalty:
                with np.errstate(over="ignore", under="ignore"):
                    requested = float(relative_penalty) * float(settings.penalty_scale)
                capped = (
                    min(requested, settings.relative_penalty_max)
                    if np.isfinite(requested)
                    else settings.relative_penalty_max
                )
                penalty_cap_blocked = (
                    relative_penalty >= settings.relative_penalty_max
                    and requested > settings.relative_penalty_max
                    and shifted_violation > settings.feasibility_tol
                )
                relative_penalty = capped
                _refresh_adaptive_penalty(current_reference(trial_physics))
            else:
                with np.errstate(over="ignore", under="ignore", divide="ignore"):
                    requested = float(penalty_physical) * float(settings.penalty_scale)
                capped = (
                    min(requested, fixed_penalty_cap)
                    if np.isfinite(requested)
                    else fixed_penalty_cap
                )
                penalty_cap_blocked = (
                    penalty_physical >= fixed_penalty_cap
                    and requested > fixed_penalty_cap
                    and shifted_violation > settings.feasibility_tol
                )
                penalty_physical = capped
                with np.errstate(over="ignore", under="ignore", divide="ignore"):
                    rel_raw = float(penalty_physical) / float(fixed_reference)
                if not np.isfinite(rel_raw):
                    relative_penalty = settings.relative_penalty_max
                elif rel_raw <= 0.0:
                    relative_penalty = float(np.finfo(float).tiny)
                else:
                    relative_penalty = min(rel_raw, settings.relative_penalty_max)
        next_state_measure = _measure(
            trial_physics,
            x_trial,
            multipliers,
            penalty_physical,
            physical_bounds,
            margins,
            topological_indices,
        )
        if not _measure_is_finite(next_state_measure):
            penalty_physical, relative_penalty = prev_penalty_state
            rollback_measure = _measure(
                trial_physics,
                x_trial,
                multipliers,
                penalty_physical,
                physical_bounds,
                margins,
                topological_indices,
            )
            if not _measure_is_finite(rollback_measure):
                multipliers = prev_multipliers
            termination_reason = "penalty_cap_reached"
            message = (
                "penalty or dual update would overflow float64 augmented "
                "Lagrangian diagnostics; retaining the last finite state"
            )
            break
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
        terminal_physics = first_physics
        last_physics = terminal_physics
        last_x = np.array(x_phys, dtype=float, copy=True)
        last_objective = float(terminal_physics.base_value)
        reference = first_ref
        last_reference = reference
        if first_already_converged:
            termination_reason = "converged"
            message = "KKT tolerances met at the resumed iterate"

    # Incumbent and final-iterate certification can be the only trial calls.
    if cache.rejected_evaluations and not cache.had_successful_trial_evaluation:
        termination_reason = "all_trials_rejected"
        message = cache.last_rejection_message

    # Restore a certified hard-feasible incumbent when the last iterate is
    # infeasible or strictly worse than an incumbent seen earlier.
    restored = False
    restore_reason = None
    result_physics = last_physics
    result_x = last_x
    if best_margined_x is not None:
        selected_best_x = best_margined_x
        selected_best_objective = best_margined_objective
        selected_best_physics = best_margined_physics
        selected_is_margined = True
    else:
        selected_best_x = best_physical_x
        selected_best_objective = best_physical_objective
        selected_best_physics = best_physical_physics
        selected_is_margined = False
    if selected_best_x is not None and termination_reason != "converged":
        final_physical_feasible = _passes_physical(last_x, last_physics)
        final_feasible = (
            _passes_margined(last_x, last_physics)
            if selected_is_margined
            else final_physical_feasible
        )
        if not final_feasible:
            restored = True
            if selected_is_margined and final_physical_feasible:
                restore_reason = (
                    "final_iterate_margin_infeasible"
                    if bool(np.any(active_margins > 0.0))
                    else "final_iterate_smooth_infeasible"
                )
            else:
                restore_reason = "final_iterate_hard_infeasible"
        elif selected_best_objective is not None and (
            selected_best_objective < last_objective
        ):
            restored = True
            restore_reason = "better_hard_feasible_objective"
        if restored:
            result_x = np.array(selected_best_x, dtype=float, copy=True)
            if np.array_equal(result_x, last_x):
                result_physics = last_physics
            else:
                result_physics = selected_best_physics

    final_measure = _measure(
        result_physics,
        result_x,
        multipliers,
        penalty_physical,
        physical_bounds,
        margins,
        topological_indices,
    )
    if restored and not _measure_is_finite(final_measure):
        restored = False
        restore_reason = None
        result_x = last_x
        result_physics = last_physics
        final_measure = _measure(
            result_physics,
            result_x,
            multipliers,
            penalty_physical,
            physical_bounds,
            margins,
            topological_indices,
        )
    final_hard_signed, _, _ = _hard_channels(result_physics)
    success = (
        termination_reason == "converged"
        and not restored
        and not budget_exhausted
        and not nonfinite_iterate
        and not topological_iterate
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
        best_feasible_x=selected_best_x,
        best_feasible_objective=selected_best_objective,
        best_feasible_is_margined=(
            None if selected_best_x is None else bool(selected_is_margined)
        ),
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
        max_violation=float(final_measure["hard_max_violation"]),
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
        surrogate_constraint_values=result_physics.extras.get("surrogate_signed_constraint_values"),
        rejected_evaluations=cache.rejected_evaluations,
        last_rejection_message=cache.last_rejection_message,
    )
