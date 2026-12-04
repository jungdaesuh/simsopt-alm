"""Safeguarded trust-boxed SQP engine for :class:`ALMPhysics` evaluations.

This module is deliberately independent of the ALM continuation loop.  It
solves ``min f(x)`` subject to ``g(x) <= 0`` with a sequence of bounded SLSQP
subproblems.  Four mechanical safeguards make the engine robust on
force-limited stellarator benchmarks:

* a sequential trust box intersected with a global safety box (no unbounded
  QP fallback can shoot a coil to ``10**7`` metres),
* topological / zero-gradient rows kept out of the smooth QP and enforced as
  hard acceptance and incumbent gates,
* optional continuous safety margins on the smooth rows, while certification
  always uses the true unshifted values,
* one physics evaluation per unique point, a hard evaluation budget, a
  certified incumbent, and a nonnegative KKT witness in physical units.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Real
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import (
    Bounds,
    LinearConstraint,
    linprog,
    lsq_linear,
    milp,
    minimize,
    nnls,
)
from scipy.sparse import csc_matrix

from ._src.problem.physics import ALMPhysics
from ._src.public_api import set_module
from .adaptive import (
    AdaptiveALMResult,
    AdaptiveALMSettings,
    _complementarity_dot,
    _exact_dot,
    _exact_linear_residual,
    _finite_col_scales,
    _finite_vec_mag,
    _is_real_dtype,
    _hard_channels,
    _is_real_scalar,
    _is_strict_int,
    _normalize_base_bounds,
    _real_array,
    _run_topological_check,
    _safe_bound_projected_gradient,
    _safe_col_norms,
    _safe_l2_norm,
    _validate_constraint_margins as _validate_margins,
    _validate_constraint_names,
    _validate_topological_constraint_indices,
    minimize_adaptive_alm,
)

__all__ = [
    "HybridALMSQPResult",
    "KKTWitness",
    "SQPOuterRecord",
    "SQPResult",
    "SQPSettings",
    "minimize_alm_sqp_hybrid",
    "minimize_boxed_sqp",
    "nonnegative_kkt_witness",
]

_TINY = 1e-14


def _finite_float(name: str, value) -> float:
    if not _is_real_scalar(value):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value_f = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(value_f):
        raise ValueError(f"{name} must be finite")
    return value_f


_MAX_SAFE_INT = (1 << 31) - 1


def _finite_int(name: str, value, minimum: Optional[int] = None) -> int:
    if not _is_strict_int(value):
        raise ValueError(f"{name} must be an integer")
    value_i = int(value)
    if value_i < -_MAX_SAFE_INT or value_i > _MAX_SAFE_INT:
        raise ValueError(f"{name} must lie in [{-_MAX_SAFE_INT}, {_MAX_SAFE_INT}]")
    if minimum is not None and value_i < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value_i


def _positive_float(name: str, value) -> float:
    value_f = _finite_float(name, value)
    if value_f <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value_f


def _nonnegative_float(name: str, value) -> float:
    value_f = _finite_float(name, value)
    if value_f < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return value_f


def _optional_nonnegative_tol(name: str, value) -> Optional[float]:
    if value is None:
        return None
    if not _is_real_scalar(value):
        raise ValueError(f"{name} must be a nonnegative finite float")
    return _nonnegative_float(name, value)


def _max_violation(values: np.ndarray) -> float:
    return float(max(0.0, np.max(values))) if values.size else 0.0


def _safe_nextafter(value: float, direction: float) -> float:
    """Return ``np.nextafter`` without raising RuntimeWarning on overflow/underflow."""
    with np.errstate(over="ignore", under="ignore"):
        return float(np.nextafter(float(value), float(direction)))


@set_module("simsopt_alm.sqp")
@dataclass(frozen=True)
class KKTWitness:
    """A nonnegative multiplier fit and the physical-units KKT diagnostics."""

    multipliers: np.ndarray
    stationarity_norm: float
    complementarity_gap: float
    max_violation: float
    active_indices: Tuple[int, ...]

    def __post_init__(self) -> None:
        multipliers = _real_array("KKTWitness.multipliers", self.multipliers)
        if multipliers.ndim != 1:
            raise ValueError("KKTWitness.multipliers must be one-dimensional")
        if np.any(multipliers < 0.0):
            raise ValueError("KKTWitness.multipliers must be nonnegative")
        multipliers.setflags(write=False)
        object.__setattr__(self, "multipliers", multipliers)
        object.__setattr__(self, "stationarity_norm", _nonnegative_float(
            "KKTWitness.stationarity_norm", self.stationarity_norm
        ))
        object.__setattr__(self, "complementarity_gap", _nonnegative_float(
            "KKTWitness.complementarity_gap", self.complementarity_gap
        ))
        object.__setattr__(self, "max_violation", _nonnegative_float(
            "KKTWitness.max_violation", self.max_violation
        ))
        if isinstance(self.active_indices, (str, bytes, Mapping, set, frozenset)):
            raise ValueError(
                "KKTWitness.active_indices must be an ordered sequence of integers"
            )
        try:
            raw_active = list(self.active_indices)
        except TypeError as exc:
            raise ValueError(
                "KKTWitness.active_indices must be an ordered sequence of integers"
            ) from exc
        parsed_active = [
            _finite_int("KKTWitness.active_indices", idx, 0)
            for idx in raw_active
        ]
        object.__setattr__(self, "active_indices", tuple(parsed_active))


@dataclass(frozen=True)
class _InternalWitness:
    """Internal KKT witness allowing non-finite scaled stationarity norms."""

    multipliers: np.ndarray
    stationarity_norm: float
    complementarity_gap: float
    max_violation: float
    active_indices: Tuple[int, ...]


@set_module("simsopt_alm.sqp")
@dataclass(frozen=True)
class SQPSettings:
    """Trust-box, SLSQP, merit, budget and certification controls."""

    max_outer_steps: int = 20
    slsqp_maxiter_per_step: int = 25
    max_physics_evals: Optional[int] = None
    trust_radius_init: float = 0.5
    trust_radius_min: float = 1e-4
    trust_radius_max: float = 2.0
    trust_radius_shrink: float = 0.5
    trust_radius_grow: float = 1.5
    global_step_box: Optional[float] = 2.0
    feasibility_tol: float = 1e-6
    stationarity_tol: float = 1e-6
    slsqp_ftol: float = 1e-10
    objective_scale_floor: float = 1e-12
    dynamic_objective_scale: bool = True
    merit_penalty: float = 10.0
    max_objective_drift: Optional[float] = None

    def __post_init__(self) -> None:
        max_outer_steps = _finite_int(
            "SQPSettings.max_outer_steps", self.max_outer_steps, 1
        )
        slsqp_maxiter_per_step = _finite_int(
            "SQPSettings.slsqp_maxiter_per_step",
            self.slsqp_maxiter_per_step,
            1,
        )
        max_physics_evals = (
            None
            if self.max_physics_evals is None
            else _finite_int(
                "SQPSettings.max_physics_evals", self.max_physics_evals, 1
            )
        )
        radius_init = _positive_float(
            "SQPSettings.trust_radius_init", self.trust_radius_init
        )
        radius_min = _positive_float(
            "SQPSettings.trust_radius_min", self.trust_radius_min
        )
        radius_max = _positive_float(
            "SQPSettings.trust_radius_max", self.trust_radius_max
        )
        if radius_min > radius_init:
            raise ValueError(
                "SQPSettings.trust_radius_min must be <= trust_radius_init"
            )
        if radius_max < radius_init:
            raise ValueError(
                "SQPSettings.trust_radius_max must be >= trust_radius_init"
            )
        shrink = _finite_float(
            "SQPSettings.trust_radius_shrink", self.trust_radius_shrink
        )
        if not 0.0 < shrink < 1.0:
            raise ValueError("SQPSettings.trust_radius_shrink must be in (0, 1)")
        grow = _finite_float(
            "SQPSettings.trust_radius_grow", self.trust_radius_grow
        )
        if grow <= 1.0:
            raise ValueError("SQPSettings.trust_radius_grow must be > 1")
        global_step_box = (
            None
            if self.global_step_box is None
            else _positive_float(
                "SQPSettings.global_step_box", self.global_step_box
            )
        )
        feasibility_tol = _positive_float(
            "SQPSettings.feasibility_tol", self.feasibility_tol
        )
        stationarity_tol = _positive_float(
            "SQPSettings.stationarity_tol", self.stationarity_tol
        )
        slsqp_ftol = _positive_float(
            "SQPSettings.slsqp_ftol", self.slsqp_ftol
        )
        objective_scale_floor = _positive_float(
            "SQPSettings.objective_scale_floor", self.objective_scale_floor
        )
        if type(self.dynamic_objective_scale) is not bool:
            raise ValueError("SQPSettings.dynamic_objective_scale must be bool")
        merit_penalty = _nonnegative_float(
            "SQPSettings.merit_penalty", self.merit_penalty
        )
        max_objective_drift = (
            None
            if self.max_objective_drift is None
            else _nonnegative_float(
                "SQPSettings.max_objective_drift", self.max_objective_drift
            )
        )
        object.__setattr__(self, "max_outer_steps", max_outer_steps)
        object.__setattr__(
            self, "slsqp_maxiter_per_step", slsqp_maxiter_per_step
        )
        object.__setattr__(self, "max_physics_evals", max_physics_evals)
        object.__setattr__(self, "trust_radius_init", radius_init)
        object.__setattr__(self, "trust_radius_min", radius_min)
        object.__setattr__(self, "trust_radius_max", radius_max)
        object.__setattr__(self, "trust_radius_shrink", shrink)
        object.__setattr__(self, "trust_radius_grow", grow)
        object.__setattr__(self, "global_step_box", global_step_box)
        object.__setattr__(self, "feasibility_tol", feasibility_tol)
        object.__setattr__(self, "stationarity_tol", stationarity_tol)
        object.__setattr__(self, "slsqp_ftol", slsqp_ftol)
        object.__setattr__(
            self, "objective_scale_floor", objective_scale_floor
        )
        object.__setattr__(self, "merit_penalty", merit_penalty)
        object.__setattr__(self, "max_objective_drift", max_objective_drift)


@set_module("simsopt_alm.sqp")
@dataclass(frozen=True)
class SQPOuterRecord:
    """One trust-box round, accepted or rejected."""

    outer_step: int
    trust_radius: float
    objective: float
    smooth_max_violation: float
    hard_max_violation: float
    topological_ok: bool
    accepted: bool
    slsqp_status: int
    slsqp_nit: int
    physics_evals_total: int
    step_norm_scaled: float
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "outer_step",
            _finite_int("SQPOuterRecord.outer_step", self.outer_step, 0),
        )
        object.__setattr__(
            self,
            "trust_radius",
            _positive_float("SQPOuterRecord.trust_radius", self.trust_radius),
        )
        object.__setattr__(
            self,
            "objective",
            _finite_float("SQPOuterRecord.objective", self.objective),
        )
        for name in (
            "smooth_max_violation",
            "hard_max_violation",
            "step_norm_scaled",
        ):
            object.__setattr__(
                self,
                name,
                _nonnegative_float(
                    f"SQPOuterRecord.{name}", getattr(self, name)
                ),
            )
        for name in ("topological_ok", "accepted"):
            val_b = getattr(self, name)
            if not isinstance(val_b, (bool, np.bool_)):
                raise ValueError(f"SQPOuterRecord.{name} must be bool")
            object.__setattr__(self, name, bool(val_b))
        object.__setattr__(
            self,
            "slsqp_status",
            _finite_int("SQPOuterRecord.slsqp_status", self.slsqp_status),
        )
        for name in ("slsqp_nit", "physics_evals_total"):
            object.__setattr__(
                self,
                name,
                _finite_int(f"SQPOuterRecord.{name}", getattr(self, name), 0),
            )
        if not isinstance(self.reason, str):
            raise ValueError("SQPOuterRecord.reason must be str")


@set_module("simsopt_alm.sqp")
@dataclass(frozen=True)
class SQPResult:
    """Outcome of :func:`minimize_boxed_sqp`."""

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
    topological_ok: bool
    kkt_witness: KKTWitness
    nit: int
    outer_steps: int
    n_physics_evals: int
    accepted_steps: int
    rejected_steps: int
    restored_best_feasible: bool
    restored_best_feasible_reason: Optional[str]
    history: Tuple[SQPOuterRecord, ...]
    last_x: np.ndarray
    last_objective: float

    def __post_init__(self) -> None:
        x_arr = _real_array("SQPResult.x", self.x, expected_ndim=1)
        if x_arr.size == 0:
            raise ValueError("SQPResult.x must be nonempty")
        last_x_arr = _real_array("SQPResult.last_x", self.last_x, expected_ndim=1)
        if last_x_arr.shape != x_arr.shape:
            raise ValueError(
                f"SQPResult.last_x shape {last_x_arr.shape} != {x_arr.shape}"
            )
        names = _validate_constraint_names(self.constraint_names)
        count = len(names)
        c_vals = _real_array(
            "SQPResult.constraint_values",
            self.constraint_values,
            expected_ndim=1,
        )
        h_vals = _real_array(
            "SQPResult.hard_constraint_values",
            self.hard_constraint_values,
            expected_ndim=1,
        )
        if c_vals.shape != (count,):
            raise ValueError(
                f"SQPResult.constraint_values shape {c_vals.shape} != ({count},)"
            )
        if h_vals.shape != (count,):
            raise ValueError(
                f"SQPResult.hard_constraint_values shape {h_vals.shape} != ({count},)"
            )
        if isinstance(self.history, (str, bytes, Mapping, set, frozenset)):
            raise ValueError(
                "SQPResult.history must be an ordered sequence of SQPOuterRecord"
            )
        try:
            history_tuple = tuple(self.history)
        except TypeError as exc:
            raise ValueError(
                "SQPResult.history must be an ordered sequence of SQPOuterRecord"
            ) from exc
        for index, rec in enumerate(history_tuple):
            if not isinstance(rec, SQPOuterRecord):
                raise ValueError(
                    f"SQPResult.history[{index}] must be an SQPOuterRecord"
                )
        if not isinstance(self.kkt_witness, KKTWitness):
            raise ValueError("SQPResult.kkt_witness must be a KKTWitness")
        for name in ("termination_reason", "message"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"SQPResult.{name} must be str")
        if self.restored_best_feasible_reason is not None and not isinstance(
            self.restored_best_feasible_reason, str
        ):
            raise ValueError(
                "SQPResult.restored_best_feasible_reason must be str or None"
            )
        for name in ("success", "topological_ok", "restored_best_feasible"):
            val_b = getattr(self, name)
            if not isinstance(val_b, (bool, np.bool_)):
                raise ValueError(f"SQPResult.{name} must be bool")
            object.__setattr__(self, name, bool(val_b))
        for name, arr in (
            ("x", x_arr),
            ("constraint_values", c_vals),
            ("hard_constraint_values", h_vals),
            ("last_x", last_x_arr),
        ):
            owned = np.array(arr, dtype=float, copy=True)
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)
        object.__setattr__(self, "constraint_names", names)
        object.__setattr__(self, "history", history_tuple)
        object.__setattr__(
            self, "objective", _finite_float("SQPResult.objective", self.objective)
        )
        object.__setattr__(
            self,
            "last_objective",
            _finite_float("SQPResult.last_objective", self.last_objective),
        )
        object.__setattr__(
            self,
            "max_violation",
            _nonnegative_float("SQPResult.max_violation", self.max_violation),
        )
        object.__setattr__(
            self,
            "hard_max_violation",
            _nonnegative_float(
                "SQPResult.hard_max_violation", self.hard_max_violation
            ),
        )
        for name in (
            "nit",
            "outer_steps",
            "n_physics_evals",
            "accepted_steps",
            "rejected_steps",
        ):
            object.__setattr__(
                self,
                name,
                _finite_int(f"SQPResult.{name}", getattr(self, name), 0),
            )


def _validate_witness_inputs(base_grad, constraint_values, constraint_grads):
    grad = _real_array("base_grad", base_grad).reshape(-1)
    values = _real_array("constraint_values", constraint_values).reshape(-1)
    if isinstance(constraint_grads, (str, bytes, Mapping, set, frozenset)):
        raise ValueError("constraint_grads must be a sequence of gradient vectors")
    raw_cg_dtype = getattr(constraint_grads, "dtype", None)
    if raw_cg_dtype is not None:
        try:
            np_cg_dt = np.dtype(raw_cg_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "constraint_grads must be a sequence of gradient vectors"
            ) from exc
        if not (_is_real_dtype(np_cg_dt) or np_cg_dt.kind == "O"):
            raise ValueError("constraint_grads must contain real numeric gradients")
    try:
        raw_grads = iter(constraint_grads)
    except TypeError as exc:
        raise ValueError(
            "constraint_grads must be a sequence of gradient vectors"
        ) from exc
    rows = []
    for index, raw_grad in enumerate(raw_grads):
        row = _real_array("constraint_grads[%d]" % index, raw_grad).reshape(-1)
        if row.size != grad.size:
            raise ValueError(
                "constraint_grads[%d] has length %d, expected %d"
                % (index, row.size, grad.size)
            )
        rows.append(row)
    if len(rows) != values.size:
        raise ValueError(
            "constraint_grads length %d does not match constraint count %d"
            % (len(rows), values.size)
        )
    return grad, values, rows


def _validate_witness_bounds(base_bounds, dimension: int, x):
    if x is not None:
        x_array = _real_array("x", x).reshape(-1)
        if x_array.size != dimension:
            raise ValueError("x length must match base_grad")
    else:
        x_array = None
    if base_bounds is None:
        return None
    if x_array is None:
        raise ValueError("x is required when base_bounds is given")
    normalized = _normalize_base_bounds(base_bounds, dimension)
    bounds = [
        (
            None if lower_f == -np.inf else lower_f,
            None if upper_f == np.inf else upper_f,
        )
        for lower_f, upper_f in normalized
    ]
    return x_array, bounds


def _ruiz_equilibrate(
    mat: np.ndarray, n_iters: int = 4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided infinity-norm Ruiz equilibration: ``a_eq[i,j] = mat[i,j]/(r_s[i]*c_s[j])``.

    Uses L-infinity norms so finite entries up to ``1e308`` never overflow, and
    only applies scaling steps whose accumulated factors remain finite and
    positive.
    """
    n_rows, n_cols = mat.shape
    a_eq = np.array(mat, dtype=float, copy=True)
    r_scale = np.ones(n_rows, dtype=float)
    c_scale = np.ones(n_cols, dtype=float)
    if n_rows == 0 or n_cols == 0:
        return a_eq, r_scale, c_scale
    for _ in range(n_iters):
        r_inf = np.max(np.abs(a_eq), axis=1)
        r_ok = np.isfinite(r_inf) & (r_inf > 1e-300)
        if np.any(r_ok):
            with np.errstate(over="ignore", under="ignore"):
                r_next = r_scale[r_ok] * r_inf[r_ok]
            r_fin = np.isfinite(r_next) & (r_next > 1e-300)
            if np.any(r_fin):
                idx_r = np.flatnonzero(r_ok)[r_fin]
                a_eq[idx_r] /= r_inf[idx_r, np.newaxis]
                r_scale[idx_r] = r_next[r_fin]
        c_inf = np.max(np.abs(a_eq), axis=0)
        c_ok = np.isfinite(c_inf) & (c_inf > 1e-300)
        if np.any(c_ok):
            with np.errstate(over="ignore", under="ignore"):
                c_next = c_scale[c_ok] * c_inf[c_ok]
            c_fin = np.isfinite(c_next) & (c_next > 1e-300)
            if np.any(c_fin):
                idx_c = np.flatnonzero(c_ok)[c_fin]
                a_eq[:, idx_c] /= c_inf[np.newaxis, idx_c]
                c_scale[idx_c] = c_next[c_fin]
    return a_eq, r_scale, c_scale


def _iterative_refine_free_rows(
    grad: np.ndarray,
    active_constraint_matrix: np.ndarray,
    constraint_slack: np.ndarray,
    lo_raw: np.ndarray,
    hi_raw: np.ndarray,
    free_rows: np.ndarray,
    u_init: np.ndarray,
    complementarity_tol: Optional[float],
    residual_scale: float = 1.0,
    preserve_stationarity: bool = False,
) -> np.ndarray:
    """Apply exact-residual SVD iterative refinement + 1-ULP polish on interior rows.

    Eliminates last-ULP float64 cancellation and column-order dependence in
    ``A_free @ u + g_free`` when ``||A|| >> stationarity_tol``.
    """
    a_f = active_constraint_matrix[free_rows]
    g_f = grad[free_rows]
    m = active_constraint_matrix.shape[1]
    scale_r = float(residual_scale)

    def _score_stat(u_vec: np.ndarray) -> float:
        r_phys = _exact_linear_residual(grad, active_constraint_matrix, u_vec)
        if scale_r == 1.0:
            r_sc = r_phys
        else:
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                r_sc = r_phys / scale_r
        return _safe_l2_norm(np.clip(r_sc, lo_raw, hi_raw))

    best_u = u_init.copy()
    best_comp = _exact_dot(constraint_slack, best_u, 0.0)
    best_ok = complementarity_tol is None or best_comp <= complementarity_tol
    best_s = _score_stat(best_u)
    col_scale = _finite_col_scales(a_f)

    def _consider(u_try: np.ndarray) -> None:
        nonlocal best_u, best_comp, best_ok, best_s
        if not np.all(np.isfinite(u_try)):
            return
        comp_try = _exact_dot(constraint_slack, u_try, 0.0)
        ok_try = complementarity_tol is None or comp_try <= complementarity_tol
        s_try = _score_stat(u_try)
        fin_try = bool(np.isfinite(s_try) and np.isfinite(comp_try))
        fin_best = bool(np.isfinite(best_s) and np.isfinite(best_comp))
        if fin_try != fin_best:
            improved = fin_try
        elif not fin_try:
            improved = False
        elif preserve_stationarity:
            improved = (s_try < best_s) or (
                s_try == best_s
                and (
                    (ok_try and not best_ok)
                    or (ok_try == best_ok and comp_try < best_comp)
                )
            )
        else:
            improved = (ok_try and not best_ok) or (
                ok_try == best_ok and (s_try, comp_try) < (best_s, best_comp)
            )
        if improved:
            best_u = u_try.copy()
            best_comp = comp_try
            best_ok = ok_try
            best_s = s_try

    pos_slack = constraint_slack > 0.0

    def _run_refine_loop(
        idx: np.ndarray,
        a_sys: np.ndarray,
        r_div: Optional[np.ndarray],
        row_mask: Optional[np.ndarray],
        c_div: np.ndarray,
    ) -> None:
        uk = u_init.copy()
        for _ in range(5):
            r = _exact_linear_residual(g_f, a_f, uk)
            if row_mask is not None and r_div is not None:
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    r_use = r[row_mask] / r_div
                if not np.all(np.isfinite(r_use)):
                    break
            else:
                r_use = r
            r_norm = _finite_vec_mag(r_use)
            if r_norm == 0.0 or not np.isfinite(r_norm):
                break
            try:
                du_s, _, _, _ = np.linalg.lstsq(
                    a_sys, -r_use / r_norm, rcond=None
                )
            except np.linalg.LinAlgError:
                break
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                du = (du_s * r_norm) / c_div
            if not np.all(np.isfinite(du)):
                break
            uk_next = uk.copy()
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                uk_next[idx] = np.maximum(0.0, uk_next[idx] + du)
            if not np.all(np.isfinite(uk_next)):
                break
            _consider(uk_next)
            if np.array_equal(uk_next, uk):
                if row_mask is None:
                    # When coarse coordinates are already on their nearest
                    # float64 lattice point (|du_j| < 0.5 ulp), test symmetric
                    # 1D exact coordinate shifts so finer coordinates can still
                    # cancel residual.
                    for j_col in idx:
                        col_vec = a_f[:, j_col]
                        denom = _exact_dot(col_vec, col_vec, 0.0)
                        if denom > 0.0 and np.isfinite(denom):
                            with np.errstate(
                                over="ignore", under="ignore", divide="ignore", invalid="ignore"
                            ):
                                step_j = -_exact_dot(col_vec, r, 0.0) / denom
                            if np.isfinite(step_j) and step_j != 0.0:
                                with np.errstate(over="ignore", invalid="ignore"):
                                    new_j = float(uk[j_col] + step_j)
                                if np.isfinite(new_j):
                                    u_1d = uk.copy()
                                    u_1d[j_col] = max(0.0, new_j)
                                    _consider(u_1d)
                break
            if (
                complementarity_tol is not None
                and not (preserve_stationarity and not best_ok)
                and _exact_dot(constraint_slack, uk_next, 0.0)
                > complementarity_tol
            ):
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    s_sub = constraint_slack[idx] / c_div
                s_norm = _finite_vec_mag(s_sub)
                uk_c_best = None
                if s_norm > 1e-300 and np.all(np.isfinite(s_sub)):
                    s_hat = s_sub / s_norm
                    comp_uk = _exact_dot(constraint_slack, uk, 0.0)
                    with np.errstate(
                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                    ):
                        alpha = (complementarity_tol - comp_uk) / s_norm
                    a_s = a_sys @ s_hat
                    a_proj = a_sys - np.outer(a_s, s_hat)
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        rhs = -(r_use + alpha * a_s)
                    rhs_norm = (
                        _finite_vec_mag(rhs) if np.all(np.isfinite(rhs)) else np.inf
                    )
                    if rhs_norm > 0.0 and np.isfinite(rhs_norm):
                        try:
                            dw, _, _, _ = np.linalg.lstsq(
                                a_proj, rhs / rhs_norm, rcond=None
                            )
                            with np.errstate(
                                over="ignore", under="ignore", divide="ignore", invalid="ignore"
                            ):
                                dw_full = dw * rhs_norm
                                dw_perp = (
                                    dw_full - float(np.dot(s_hat, dw_full)) * s_hat
                                )
                                du_c = (alpha * s_hat + dw_perp) / c_div
                                uk_c = uk.copy()
                                uk_c[idx] = np.maximum(0.0, uk_c[idx] + du_c)
                            if np.all(np.isfinite(du_c)) and np.all(np.isfinite(uk_c)):
                                _consider(uk_c)
                                uk_c_best = uk_c
                                comp_c = _exact_dot(
                                    constraint_slack, uk_c, 0.0
                                )
                                if comp_c > complementarity_tol and comp_c > 0.0:
                                    uk_safe = uk_c.copy()
                                    with np.errstate(
                                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                                    ):
                                        sc = _safe_nextafter(
                                            complementarity_tol / comp_c, 0.0
                                        )
                                    if np.isfinite(sc):
                                        uk_safe[pos_slack] *= max(0.0, float(sc))
                                        if (
                                            _exact_dot(
                                                constraint_slack, uk_safe, 0.0
                                            )
                                            > complementarity_tol
                                        ):
                                            uk_safe[pos_slack] *= 1.0 - 1e-14
                                        _consider(uk_safe)
                        except np.linalg.LinAlgError:
                            pass
                if uk_c_best is not None and np.all(np.isfinite(uk_c_best)):
                    uk = uk_c_best
                else:
                    uk = uk_next
            else:
                uk = uk_next

    for mask in (np.ones(m, dtype=bool), u_init > 0.0):
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            a_sub = a_f[:, idx] / col_scale[idx][np.newaxis, :]
        if np.all(np.isfinite(a_sub)):
            _run_refine_loop(idx, a_sub, None, None, col_scale[idx])
        if best_s > 0.0 and a_f.shape[0] > 1:
            nz_f = np.max(np.abs(a_f[:, idx]), axis=1) > 0.0
            if np.any(nz_f):
                a_eq, r_sc_eq, c_sc_eq = _ruiz_equilibrate(
                    a_f[np.ix_(nz_f, idx)]
                )
                _run_refine_loop(idx, a_eq, r_sc_eq, nz_f, c_sc_eq)

    # Bounded multi-coordinate ULP lattice polish around best_u using exact residuals.
    if best_s > 0.0:
        nz = np.flatnonzero(best_u > 0.0)
        if 1 <= nz.size <= 3:
            u_center = best_u.copy()
            k = int(nz.size)
            for code in range(3 ** k):
                u_try = u_center.copy()
                rem = code
                changed = False
                valid_try = True
                for pos in range(k):
                    digit = (rem % 3) - 1
                    rem //= 3
                    if digit == -1:
                        nxt = _safe_nextafter(u_center[nz[pos]], -np.inf)
                        if not np.isfinite(nxt):
                            valid_try = False
                            break
                        u_try[nz[pos]] = max(0.0, nxt)
                        changed = True
                    elif digit == 1:
                        nxt = _safe_nextafter(u_center[nz[pos]], np.inf)
                        if not np.isfinite(nxt):
                            valid_try = False
                            break
                        u_try[nz[pos]] = nxt
                        changed = True
                if changed and valid_try:
                    _consider(u_try)
        elif 4 <= nz.size <= 16:
            for _ in range(2):
                prev_s = best_s
                for j in nz:
                    val_j = best_u[j]
                    if val_j <= 0.0:
                        continue
                    for nxt in (
                        max(0.0, _safe_nextafter(val_j, -np.inf)),
                        _safe_nextafter(val_j, np.inf),
                    ):
                        if not np.isfinite(nxt):
                            continue
                        u_try = best_u.copy()
                        u_try[j] = nxt
                        _consider(u_try)
                if best_s >= prev_s:
                    break

        # Joint coarse-ULP MILP + fine-continuous LP refinement resolves
        # sub-ULP Diophantine cancellation on coarse active multipliers and
        # lets zero or tiny-ULP columns absorb remaining exact residuals.
        def _solve_fine_lp(
            r_free: np.ndarray,
            fine_idx: np.ndarray,
            z_scales: np.ndarray,
            az_mat: np.ndarray,
        ) -> bool:
            k_f = int(fine_idx.size)
            n_f = int(a_f.shape[0])
            if k_f == 0 or n_f == 0:
                return False
            e_off_f = 2 * k_f
            n_vars_f = e_off_f + 2 * n_f
            c_f = np.zeros(n_vars_f, dtype=float)
            c_f[:e_off_f] = 1e-9
            lb_f = np.zeros(n_vars_f, dtype=float)
            ub_f = np.full(n_vars_f, np.inf, dtype=float)
            ub_f[:k_f] = 1e6
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                dn_cap = best_u[fine_idx] / z_scales
            dn_cap = np.where(np.isfinite(dn_cap) & (dn_cap > 0.0), np.minimum(1e6, dn_cap), 0.0)
            ub_f[k_f:e_off_f] = dn_cap
            rsc_f = np.maximum(np.abs(r_free), np.max(np.abs(az_mat), axis=1))
            rsc_f = np.where(rsc_f > 1e-300, rsc_f, 1.0)
            rsc_f_peak = float(np.max(rsc_f))
            rows_f: List[int] = []
            cols_f: List[int] = []
            vals_f: List[float] = []
            clb_f: List[float] = []
            cub_f: List[float] = []
            r_fid = 0
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                for i in range(n_f):
                    rsc_i = float(rsc_f[i])
                    for q in range(k_f):
                        v_z = float(az_mat[i, q] / rsc_i)
                        if v_z != 0.0:
                            rows_f.append(r_fid)
                            cols_f.append(q)
                            vals_f.append(v_z)
                            if ub_f[k_f + q] > 0.0:
                                rows_f.append(r_fid)
                                cols_f.append(k_f + q)
                                vals_f.append(-v_z)
                    rows_f.append(r_fid)
                    cols_f.append(e_off_f + i)
                    vals_f.append(-1.0)
                    rows_f.append(r_fid)
                    cols_f.append(e_off_f + n_f + i)
                    vals_f.append(1.0)
                    rhs_i = float(-r_free[i] / rsc_i)
                    clb_f.append(rhs_i)
                    cub_f.append(rhs_i)
                    w_i = rsc_i / rsc_f_peak if rsc_f_peak > 0.0 else 1.0
                    c_f[e_off_f + i] = w_i
                    c_f[e_off_f + n_f + i] = w_i
                    r_fid += 1
            if (
                complementarity_tol is not None
                and best_ok
                and np.any(constraint_slack[fine_idx] > 0.0)
            ):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    s_ff = constraint_slack[fine_idx] * z_scales
                comp_rem = float(complementarity_tol) - float(best_comp)
                if np.all(np.isfinite(s_ff)):
                    c_sc_f = max(abs(comp_rem), _finite_vec_mag(s_ff), 1e-300)
                else:
                    c_sc_f = np.inf
                if np.isfinite(c_sc_f):
                    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                        for q in range(k_f):
                            if s_ff[q] != 0.0:
                                rows_f.append(r_fid)
                                cols_f.append(q)
                                vals_f.append(float(s_ff[q] / c_sc_f))
                                if ub_f[k_f + q] > 0.0:
                                    rows_f.append(r_fid)
                                    cols_f.append(k_f + q)
                                    vals_f.append(float(-s_ff[q] / c_sc_f))
                        clb_f.append(-np.inf)
                        cub_f.append(float(comp_rem / c_sc_f))
                    r_fid += 1
            if (
                not np.all(np.isfinite(vals_f))
                or not np.all(np.isfinite(cub_f))
                or np.any(np.isnan(clb_f))
                or not np.all(np.isfinite(c_f))
            ):
                return False
            try:
                f_res = milp(
                    c=c_f,
                    integrality=np.zeros(n_vars_f, dtype=int),
                    bounds=Bounds(lb_f, ub_f),
                    constraints=LinearConstraint(
                        csc_matrix((vals_f, (rows_f, cols_f)), shape=(r_fid, n_vars_f)),
                        clb_f,
                        cub_f,
                    ),
                    options={"time_limit": 0.05},
                )
            except (RuntimeError, ValueError):
                return False
            if not (f_res.success and f_res.x is not None):
                return False
            w_p = np.maximum(0.0, np.asarray(f_res.x[:k_f], dtype=float))
            w_n = np.maximum(0.0, np.asarray(f_res.x[k_f:e_off_f], dtype=float))
            w_net = w_p - w_n
            if not np.any(w_net != 0.0):
                return False
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                du_f = w_net * z_scales
            if not np.all(np.isfinite(du_f)):
                return False
            u_try = best_u.copy()
            for q, j in enumerate(fine_idx):
                if du_f[q] != 0.0:
                    val_j = float(u_try[j]) + float(du_f[q])
                    if not np.isfinite(val_j):
                        return False
                    u_try[j] = max(0.0, val_j)
            prev_s_f = best_s
            _consider(u_try)
            return best_s < prev_s_f

        k_lat_cap = 4096.0

        def _run_lattice_milp(
            u_anchor: np.ndarray,
            r_anchor: np.ndarray,
            nz_idx: np.ndarray,
            u_up: np.ndarray,
            u_dn: np.ndarray,
            zz_idx: np.ndarray,
            z_sc_vec: np.ndarray,
            az_m: np.ndarray,
            *,
            fine_integral: bool,
        ) -> bool:
            kn_cnt = int(nz_idx.size)
            kz_cnt = int(zz_idx.size)
            nf_cnt = int(a_f.shape[0])
            if kn_cnt == 0 or nf_cnt == 0:
                return False
            u_max_v = np.maximum(u_up, u_dn)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                ap_m = a_f[:, nz_idx] * u_up[np.newaxis, :]
                an_m = -a_f[:, nz_idx] * u_dn[np.newaxis, :]
                max_d = k_lat_cap * (np.abs(a_f[:, nz_idx]) @ u_max_v)
            if not (
                np.all(np.isfinite(ap_m))
                and np.all(np.isfinite(an_m))
                and np.all(np.isfinite(max_d))
            ):
                return False
            if kz_cnt == 0 and not np.any(
                (np.abs(r_anchor) > 0.0) & (max_d >= 0.05 * np.abs(r_anchor))
            ):
                return False
            z_off = 2 * kn_cnt
            e_off = z_off + 2 * kz_cnt
            n_vars = e_off + 2 * nf_cnt
            c_lat = np.zeros(n_vars, dtype=float)
            int_lat = np.zeros(n_vars, dtype=int)
            int_lat[: 2 * kn_cnt] = 1
            if fine_integral and kz_cnt > 0:
                int_lat[z_off:e_off] = 1
            lb_lat = np.zeros(n_vars, dtype=float)
            ub_lat = np.full(n_vars, np.inf, dtype=float)
            ub_lat[:kn_cnt] = k_lat_cap
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                kn_cap = np.floor(u_anchor[nz_idx] / np.where(u_dn > 0.0, u_dn, np.inf))
            kn_cap = np.where(
                np.isfinite(kn_cap) & (kn_cap > 0.0),
                np.minimum(k_lat_cap, kn_cap),
                0.0,
            )
            ub_lat[kn_cnt : 2 * kn_cnt] = kn_cap
            if kz_cnt > 0:
                fine_cap = k_lat_cap if fine_integral else 1e6
                ub_lat[z_off : z_off + kz_cnt] = fine_cap
                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                    z_dn_raw = u_anchor[zz_idx] / z_sc_vec
                    if fine_integral:
                        z_dn_raw = np.floor(z_dn_raw)
                z_dn_cap = np.where(
                    np.isfinite(z_dn_raw) & (z_dn_raw > 0.0),
                    np.minimum(fine_cap, z_dn_raw),
                    0.0,
                )
                ub_lat[z_off + kz_cnt : e_off] = z_dn_cap
            c_lat[:e_off] = 1e-9
            rsc_vec = np.maximum(
                np.abs(r_anchor),
                np.maximum(
                    np.max(np.abs(ap_m), axis=1),
                    np.max(np.abs(an_m), axis=1),
                ),
            )
            if kz_cnt > 0:
                rsc_vec = np.maximum(rsc_vec, np.max(np.abs(az_m), axis=1))
            rsc_vec = np.where(rsc_vec > 1e-300, rsc_vec, 1.0)
            rsc_peak = float(np.max(rsc_vec))
            rows_l: List[int] = []
            cols_l: List[int] = []
            vals_l: List[float] = []
            clb_l: List[float] = []
            cub_l: List[float] = []
            r_lid = 0
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                for i in range(nf_cnt):
                    rsc_i = float(rsc_vec[i])
                    for j in range(kn_cnt):
                        v_p = float(ap_m[i, j] / rsc_i)
                        if v_p != 0.0:
                            rows_l.append(r_lid)
                            cols_l.append(j)
                            vals_l.append(v_p)
                        v_n = float(an_m[i, j] / rsc_i)
                        if v_n != 0.0 and ub_lat[kn_cnt + j] > 0.0:
                            rows_l.append(r_lid)
                            cols_l.append(kn_cnt + j)
                            vals_l.append(v_n)
                    for q in range(kz_cnt):
                        v_z = float(az_m[i, q] / rsc_i)
                        if v_z != 0.0:
                            rows_l.append(r_lid)
                            cols_l.append(z_off + q)
                            vals_l.append(v_z)
                            if ub_lat[z_off + kz_cnt + q] > 0.0:
                                rows_l.append(r_lid)
                                cols_l.append(z_off + kz_cnt + q)
                                vals_l.append(-v_z)
                    rows_l.append(r_lid)
                    cols_l.append(e_off + i)
                    vals_l.append(-1.0)
                    rows_l.append(r_lid)
                    cols_l.append(e_off + nf_cnt + i)
                    vals_l.append(1.0)
                    rhs_i = float(-r_anchor[i] / rsc_i)
                    clb_l.append(rhs_i)
                    cub_l.append(rhs_i)
                    w_i = rsc_i / rsc_peak if rsc_peak > 0.0 else 1.0
                    c_lat[e_off + i] = w_i
                    c_lat[e_off + nf_cnt + i] = w_i
                    r_lid += 1
            if (
                complementarity_tol is not None
                and best_ok
                and (
                    np.any(constraint_slack[nz_idx] > 0.0)
                    or (kz_cnt > 0 and np.any(constraint_slack[zz_idx] > 0.0))
                )
            ):
                s_nz = constraint_slack[nz_idx]
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    s_up = s_nz * u_up
                    s_dn = -s_nz * u_dn
                    s_zz = (
                        constraint_slack[zz_idx] * z_sc_vec
                        if kz_cnt > 0
                        else np.zeros(0, dtype=float)
                    )
                    comp_anchor = float(np.sum(constraint_slack * u_anchor))
                comp_rem = float(complementarity_tol) - comp_anchor
                if (
                    np.isfinite(comp_rem)
                    and np.all(np.isfinite(s_up))
                    and np.all(np.isfinite(s_dn))
                    and np.all(np.isfinite(s_zz))
                ):
                    c_sc_l = max(
                        abs(comp_rem),
                        _finite_vec_mag(s_up),
                        _finite_vec_mag(s_dn),
                        _finite_vec_mag(s_zz),
                        1e-300,
                    )
                else:
                    c_sc_l = np.inf
                if np.isfinite(c_sc_l):
                    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                        for j in range(kn_cnt):
                            if s_up[j] != 0.0:
                                rows_l.append(r_lid)
                                cols_l.append(j)
                                vals_l.append(float(s_up[j] / c_sc_l))
                            if s_dn[j] != 0.0 and ub_lat[kn_cnt + j] > 0.0:
                                rows_l.append(r_lid)
                                cols_l.append(kn_cnt + j)
                                vals_l.append(float(s_dn[j] / c_sc_l))
                        for q in range(kz_cnt):
                            if s_zz[q] != 0.0:
                                rows_l.append(r_lid)
                                cols_l.append(z_off + q)
                                vals_l.append(float(s_zz[q] / c_sc_l))
                                if ub_lat[z_off + kz_cnt + q] > 0.0:
                                    rows_l.append(r_lid)
                                    cols_l.append(z_off + kz_cnt + q)
                                    vals_l.append(float(-s_zz[q] / c_sc_l))
                        clb_l.append(-np.inf)
                        cub_l.append(float(comp_rem / c_sc_l))
                    r_lid += 1
            if (
                not np.all(np.isfinite(vals_l))
                or not np.all(np.isfinite(cub_l))
                or np.any(np.isnan(clb_l))
                or not np.all(np.isfinite(c_lat))
            ):
                return False
            try:
                lat_res = milp(
                    c=c_lat,
                    integrality=int_lat,
                    bounds=Bounds(lb_lat, ub_lat),
                    constraints=LinearConstraint(
                        csc_matrix((vals_l, (rows_l, cols_l)), shape=(r_lid, n_vars)),
                        clb_l,
                        cub_l,
                    ),
                    options={"time_limit": 0.1, "mip_rel_gap": 1e-9},
                )
            except (RuntimeError, ValueError):
                return False
            if not (lat_res.success and lat_res.x is not None):
                return False
            k_p_sol = np.maximum(0, np.round(lat_res.x[:kn_cnt]).astype(int))
            k_n_sol = np.maximum(0, np.round(lat_res.x[kn_cnt : 2 * kn_cnt]).astype(int))
            if kz_cnt > 0:
                if fine_integral:
                    w_z_net = (
                        np.maximum(0, np.round(lat_res.x[z_off : z_off + kz_cnt]).astype(int))
                        - np.maximum(0, np.round(lat_res.x[z_off + kz_cnt : e_off]).astype(int))
                    ).astype(float)
                else:
                    w_z_net = (
                        np.maximum(0.0, np.asarray(lat_res.x[z_off : z_off + kz_cnt], dtype=float))
                        - np.maximum(0.0, np.asarray(lat_res.x[z_off + kz_cnt : e_off], dtype=float))
                    )
            else:
                w_z_net = np.zeros(0, dtype=float)
            if not np.any(k_p_sol != 0) and not np.any(k_n_sol != 0) and not np.any(w_z_net != 0.0):
                return False
            u_lat = u_anchor.copy()
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                for pos, j in enumerate(nz_idx):
                    kp = int(k_p_sol[pos])
                    kn = int(k_n_sol[pos])
                    if kp == 0 and kn == 0:
                        continue
                    val_j = float(u_lat[j]) + float(kp) * float(u_up[pos]) - float(kn) * float(u_dn[pos])
                    if not np.isfinite(val_j):
                        return False
                    u_lat[j] = max(0.0, val_j)
                if kz_cnt > 0:
                    du_z = w_z_net * z_sc_vec
                    if not np.all(np.isfinite(du_z)):
                        return False
                    for q, j in enumerate(zz_idx):
                        if du_z[q] != 0.0:
                            val_j = float(u_lat[j]) + float(du_z[q])
                            if not np.isfinite(val_j):
                                return False
                            u_lat[j] = max(0.0, val_j)
            prev_s_lat = best_s
            _consider(u_lat)
            return best_s < prev_s_lat

        for _ in range(6):
            if best_s == 0.0 or a_f.shape[0] == 0:
                break
            r_free = _exact_linear_residual(g_f, a_f, best_u)
            if not np.all(np.isfinite(r_free)) or np.all(r_free == 0.0):
                break
            r_peak_abs = float(np.max(np.abs(r_free)))
            if not (np.isfinite(r_peak_abs) and r_peak_abs > 0.0):
                break
            col_ulp_up = np.zeros(m, dtype=float)
            col_ulp_dn = np.zeros(m, dtype=float)
            col_u_contrib = np.zeros(m, dtype=float)
            max_u_contrib = 0.0
            for j in range(m):
                uj = float(best_u[j])
                c_j = float(col_scale[j])
                if uj > 0.0 and np.isfinite(c_j) and c_j > 1e-300 and np.any(a_f[:, j] != 0.0):
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        u_up = _safe_nextafter(uj, np.inf) - uj
                        u_dn = uj - _safe_nextafter(uj, -np.inf)
                        u_c = max(u_up, u_dn) * c_j
                    if np.isfinite(u_up) and np.isfinite(u_dn) and np.isfinite(u_c):
                        col_ulp_up[j] = float(u_up)
                        col_ulp_dn[j] = float(u_dn)
                        col_u_contrib[j] = float(u_c)
                        if u_c > max_u_contrib:
                            max_u_contrib = float(u_c)
            coarse_thresh = 1e-6 * max(r_peak_abs, max_u_contrib)
            coarse_list: List[int] = []
            ulp_up_list: List[float] = []
            ulp_dn_list: List[float] = []
            fine_list: List[int] = []
            z_scales_list: List[float] = []
            comp_tight = (
                complementarity_tol is not None
                and best_ok
                and (complementarity_tol - best_comp) <= 0.0
            )
            for j in range(m):
                col_j = a_f[:, j]
                if not np.any(col_j != 0.0):
                    continue
                c_j = float(col_scale[j])
                if not (np.isfinite(c_j) and c_j > 1e-300):
                    continue
                uj = float(best_u[j])
                if uj > 0.0 and col_u_contrib[j] > coarse_thresh:
                    coarse_list.append(j)
                    ulp_up_list.append(float(col_ulp_up[j]))
                    ulp_dn_list.append(float(col_ulp_dn[j]))
                    continue
                if uj == 0.0 and comp_tight and constraint_slack[j] > 0.0:
                    continue
                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                    z_sc = r_peak_abs / c_j
                    az_col = col_j * z_sc
                if np.isfinite(z_sc) and z_sc > 0.0 and np.all(np.isfinite(az_col)):
                    fine_list.append(j)
                    z_scales_list.append(float(z_sc))
            nz = np.asarray(coarse_list, dtype=int)
            k_n = int(nz.size)
            zz = np.asarray(fine_list, dtype=int)
            z_scales = np.asarray(z_scales_list, dtype=float)
            k_z = int(zz.size)
            if k_n + k_z > 32:
                if k_n > 32:
                    break
                zz = zz[: max(0, 32 - k_n)]
                z_scales = z_scales[: zz.size]
                k_z = int(zz.size)
            if k_z > 0:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    az_mat = a_f[:, zz] * z_scales[np.newaxis, :]
                if not np.all(np.isfinite(az_mat)):
                    zz = np.zeros(0, dtype=int)
                    z_scales = np.zeros(0, dtype=float)
                    az_mat = np.zeros((a_f.shape[0], 0), dtype=float)
                    k_z = 0
            else:
                az_mat = np.zeros((a_f.shape[0], 0), dtype=float)
            ulp_up = np.asarray(ulp_up_list, dtype=float)
            ulp_dn = np.asarray(ulp_dn_list, dtype=float)

            improved_iter = False
            # Stage 1: Exact power-of-2 dyadic-integer MILP so entering fine
            # columns land on exact float64 values without rounding tails at
            # huge scales (e.g. 2**100..1e300).
            if k_n > 0 and k_z > 0:
                u_dyad = best_u.copy()
                zeroed_any = False
                for j in zz:
                    uj = float(u_dyad[j])
                    if uj > 0.0:
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            contrib_j = uj * float(col_scale[j])
                        if np.isfinite(contrib_j) and contrib_j <= 1024.0 * max_u_contrib:
                            u_dyad[j] = 0.0
                            zeroed_any = True
                if zeroed_any:
                    prev_s_z = best_s
                    _consider(u_dyad)
                    if best_s == 0.0:
                        break
                    if best_s < prev_s_z:
                        improved_iter = True
                r_dyad = _exact_linear_residual(g_f, a_f, u_dyad) if zeroed_any else r_free
                if np.all(np.isfinite(r_dyad)):
                    r_dyad_peak = float(np.max(np.abs(r_dyad)))
                    if np.isfinite(r_dyad_peak) and r_dyad_peak > 0.0:
                        z_steps = np.zeros(k_z, dtype=float)
                        dyad_ok = True
                        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                            for q, j in enumerate(zz):
                                z_sc_q = r_dyad_peak / float(col_scale[j])
                                if not (np.isfinite(z_sc_q) and z_sc_q > 0.0):
                                    dyad_ok = False
                                    break
                                _, exp_q = np.frexp(z_sc_q)
                                exp_step = min(1023, max(-1022, int(exp_q) - 2))
                                z_steps[q] = float(np.ldexp(1.0, exp_step))
                            az_dyad = a_f[:, zz] * z_steps[np.newaxis, :] if dyad_ok else np.zeros((a_f.shape[0], 0), dtype=float)
                        if dyad_ok and np.all(np.isfinite(az_dyad)):
                            if _run_lattice_milp(
                                u_dyad,
                                r_dyad,
                                nz,
                                ulp_up,
                                ulp_dn,
                                zz,
                                z_steps,
                                az_dyad,
                                fine_integral=True,
                            ):
                                improved_iter = True
                                if best_s == 0.0:
                                    break
                                continue

            # Stage 2: Continuous fine LP + mixed coarse-integer/fine-continuous MILP.
            if k_z > 0 and _solve_fine_lp(r_free, zz, z_scales, az_mat):
                improved_iter = True
                if best_s == 0.0:
                    break
                continue
            if k_n > 0 and _run_lattice_milp(
                best_u,
                r_free,
                nz,
                ulp_up,
                ulp_dn,
                zz,
                z_scales,
                az_mat,
                fine_integral=False,
            ):
                improved_iter = True
                if best_s == 0.0:
                    break
                continue
            if not improved_iter:
                break

        # Exact arbitrary-precision rational RREF + Extended-Euclid / CRT ray
        # solver over bipartite connected components of nonzero rows & columns.
        # Handles arbitrary zero-padding, disjoint blocks (e.g. kron(I_k, A)),
        # prime pairs, multi-column coprime tuples, and coupled back-substitution
        # without any integer step cap.
        if best_s > 0.0 and a_f.shape[0] > 0 and m > 0:
            def _igcd(a_val: int, b_val: int) -> int:
                a_cur = abs(a_val)
                b_cur = abs(b_val)
                while b_cur:
                    a_cur, b_cur = b_cur, a_cur % b_cur
                return a_cur

            def _iegcd(a_val: int, b_val: int) -> Tuple[int, int, int]:
                sa = -1 if a_val < 0 else 1
                sb = -1 if b_val < 0 else 1
                r0, r1 = abs(a_val), abs(b_val)
                x0, x1 = 1, 0
                y0, y1 = 0, 1
                while r1:
                    q_div = r0 // r1
                    r0, r1 = r1, r0 - q_div * r1
                    x0, x1 = x1, x0 - q_div * x1
                    y0, y1 = y1, y0 - q_div * y1
                return r0, sa * x0, sb * y0

            def _ceil_div(num: int, den: int) -> int:
                return -((-num) // den)

            def _split_odd(n_val: int) -> Tuple[int, int]:
                tz = (n_val & -n_val).bit_length() - 1
                return tz, n_val >> tz

            def _ratio_to_float(num: int, den: int) -> float:
                if num == 0:
                    return 0.0
                if den <= 0:
                    return np.inf
                try:
                    val = float(num / den)
                except OverflowError:
                    return np.inf
                return val if np.isfinite(val) else np.inf

            def _q_norm(num: int, den: int) -> Tuple[int, int]:
                if num == 0:
                    return 0, 1
                if den < 0:
                    num = -num
                    den = -den
                g_d = _igcd(num, den)
                return num // g_d, den // g_d

            def _q_sub(q1: Tuple[int, int], q2: Tuple[int, int]) -> Tuple[int, int]:
                return _q_norm(q1[0] * q2[1] - q2[0] * q1[1], q1[1] * q2[1])

            def _q_mul(q1: Tuple[int, int], q2: Tuple[int, int]) -> Tuple[int, int]:
                return _q_norm(q1[0] * q2[0], q1[1] * q2[1])

            def _q_div(q1: Tuple[int, int], q2: Tuple[int, int]) -> Tuple[int, int]:
                return _q_norm(q1[0] * q2[1], q1[1] * q2[0])

            def _crt_merge(
                r1: int, m1: int, r2: int, m2: int
            ) -> Optional[Tuple[int, int]]:
                g_m, x_m, _ = _iegcd(m1, m2)
                diff = r2 - r1
                if diff % g_m != 0:
                    return None
                m2_red = m2 // g_m
                step = ((diff // g_m) * x_m) % m2_red
                lcm = (m1 // g_m) * m2
                return (r1 + m1 * step) % lcm, lcm

            def _solve_1d_int_nonneg(
                row_int: List[int], rhs_int: int
            ) -> Optional[Tuple[List[int], int]]:
                """Solve sum_q row_int[q] * (x[q] / 2^k) == rhs_int with x[q] >= 0."""
                mc_1 = len(row_int)
                if rhs_int == 0:
                    return [0] * mc_1, 0
                nz_c = [q for q, av in enumerate(row_int) if av != 0]
                if not nz_c:
                    return None
                pos_c = [q for q in nz_c if row_int[q] > 0]
                neg_c = [q for q in nz_c if row_int[q] < 0]
                if not pos_c or not neg_c:
                    # Single-sign equation: only solvable if one column divides rhs cleanly.
                    for q in nz_c:
                        av = row_int[q]
                        if (av > 0 and rhs_int > 0) or (av < 0 and rhs_int < 0):
                            g_1 = _igcd(av, rhs_int)
                            den_1 = abs(av) // g_1
                            v2_d, odd_d = _split_odd(den_1)
                            if odd_d == 1:
                                x_out = [0] * mc_1
                                x_out[q] = abs(rhs_int) // g_1
                                return x_out, v2_d
                    return None
                g_acc = abs(row_int[nz_c[0]])
                coeffs_acc = [0] * mc_1
                coeffs_acc[nz_c[0]] = 1 if row_int[nz_c[0]] > 0 else -1
                for q in nz_c[1:]:
                    if g_acc == 1:
                        break
                    g_new, x_g, y_g = _iegcd(g_acc, row_int[q])
                    coeffs_acc = [c_v * x_g for c_v in coeffs_acc]
                    coeffs_acc[q] += y_g
                    g_acc = g_new
                v2_g, odd_g = _split_odd(g_acc)
                if rhs_int % odd_g != 0:
                    return None
                v2_rhs = (rhs_int & -rhs_int).bit_length() - 1
                k_pow = max(0, v2_g - v2_rhs)
                mult0 = (rhs_int << k_pow) // g_acc
                x_sol = [c_v * mult0 for c_v in coeffs_acc]
                p0 = pos_c[0]
                n0 = neg_c[0]
                ap0 = row_int[p0]
                an0 = -row_int[n0]
                for q in nz_c:
                    if x_sol[q] < 0:
                        if row_int[q] > 0:
                            step_l = _ceil_div(-x_sol[q], an0)
                            x_sol[q] += step_l * an0
                            x_sol[n0] += step_l * row_int[q]
                        else:
                            step_l = _ceil_div(-x_sol[q], ap0)
                            x_sol[q] += step_l * ap0
                            x_sol[p0] += step_l * (-row_int[q])
                if not all(xv >= 0 for xv in x_sol):
                    return None
                # Pairwise nonnegative reduction on active nonzero support
                # shrinks coordinates well below 53 bits in O(support^2).
                for _ in range(3):
                    reduced = False
                    act_pos = [pq for pq in pos_c if x_sol[pq] > 0]
                    act_neg = [nq for nq in neg_c if x_sol[nq] > 0]
                    for pq in act_pos:
                        if x_sol[pq] <= 0:
                            continue
                        ap = row_int[pq]
                        for nq in act_neg:
                            if x_sol[nq] <= 0 or x_sol[pq] <= 0:
                                continue
                            an = -row_int[nq]
                            g_pn = _igcd(ap, an)
                            dp = an // g_pn
                            dn = ap // g_pn
                            t_red = min(x_sol[pq] // dp, x_sol[nq] // dn)
                            if t_red > 0:
                                x_sol[pq] -= t_red * dp
                                x_sol[nq] -= t_red * dn
                                reduced = True
                    if not reduced:
                        break
                return x_sol, k_pow

            def _find_components(
                cols_elig: List[int],
            ) -> List[Tuple[List[int], List[int]]]:
                """Decompose nonzero rows and cols_elig into bipartite connected components."""
                if not cols_elig:
                    return []
                a_sub_c = a_f[:, cols_elig]
                nz_r = [int(i) for i in np.flatnonzero(np.any(a_sub_c != 0.0, axis=1))]
                if not nz_r:
                    return []
                r_to_cols: Dict[int, List[int]] = {}
                c_to_rows: Dict[int, List[int]] = {j: [] for j in cols_elig}
                for ri in nz_r:
                    row_nz = [j for j in cols_elig if a_f[ri, j] != 0.0]
                    r_to_cols[ri] = row_nz
                    for j in row_nz:
                        c_to_rows[j].append(ri)
                vis_r: set = set()
                vis_c: set = set()
                comps: List[Tuple[List[int], List[int]]] = []
                for ri in nz_r:
                    if ri in vis_r:
                        continue
                    q_r = [ri]
                    vis_r.add(ri)
                    comp_r: List[int] = []
                    comp_c: List[int] = []
                    while q_r:
                        cur_r = q_r.pop()
                        comp_r.append(cur_r)
                        for cj in r_to_cols[cur_r]:
                            if cj not in vis_c:
                                vis_c.add(cj)
                                comp_c.append(cj)
                                for nr in c_to_rows[cj]:
                                    if nr not in vis_r:
                                        vis_r.add(nr)
                                        q_r.append(nr)
                    comp_r.sort()
                    # Keep active-positive columns before zero columns as pivots.
                    comp_c.sort(key=lambda j: (0 if best_u[j] > 0.0 else 1, j))
                    comps.append((comp_r, comp_c))
                return comps

            def _dedup_component(
                comp_rows: List[int], comp_cols: List[int]
            ) -> Optional[Tuple[List[int], List[int]]]:
                """Collapse duplicate/2-adic-equivalent columns and collinear rows."""
                if not comp_rows or not comp_cols:
                    return None
                # 1. Deduplicate columns that are identical up to a positive
                # power-of-2 factor, keeping the lowest-slack representative.
                col_reps: Dict[Tuple[Tuple[int, int, int], ...], int] = {}
                for j in comp_cols:
                    entries: List[Tuple[int, int, int]] = []
                    base_e2: Optional[int] = None
                    for ri in comp_rows:
                        v = float(a_f[ri, j])
                        if v == 0.0:
                            continue
                        vn, vd = v.as_integer_ratio()
                        tz = (vn & -vn).bit_length() - 1
                        odd_v = vn >> tz
                        e2 = tz - (vd.bit_length() - 1)
                        if base_e2 is None:
                            base_e2 = e2
                        entries.append((ri, odd_v, e2 - base_e2))
                    if not entries:
                        continue
                    key_c = tuple(entries)
                    prev_j = col_reps.get(key_c)
                    if prev_j is None or (
                        float(constraint_slack[j]),
                        0 if best_u[j] > 0.0 else 1,
                        j,
                    ) < (
                        float(constraint_slack[prev_j]),
                        0 if best_u[prev_j] > 0.0 else 1,
                        prev_j,
                    ):
                        col_reps[key_c] = j
                dedup_cols = sorted(
                    col_reps.values(),
                    key=lambda j: (0 if best_u[j] > 0.0 else 1, j),
                )
                if not dedup_cols:
                    return None
                # 2. Deduplicate collinear rows (exact scalar multiples of A_row)
                # via exact integer-ratio GCD normalization.
                row_seen: Dict[Tuple[Tuple[int, int], ...], Tuple[int, int, int]] = {}
                dedup_rows: List[int] = []
                for ri in comp_rows:
                    e_r_min: Optional[int] = None
                    e_r_max: Optional[int] = None
                    r_ratios: List[Tuple[int, int, int]] = []
                    for pos_c_i, j in enumerate(dedup_cols):
                        v = float(a_f[ri, j])
                        if v == 0.0:
                            continue
                        vn, vd = v.as_integer_ratio()
                        tz = (vn & -vn).bit_length() - 1
                        e2 = tz - (vd.bit_length() - 1)
                        e_r_min = e2 if e_r_min is None else min(e_r_min, e2)
                        e_r_max = e2 if e_r_max is None else max(e_r_max, e2)
                        r_ratios.append((pos_c_i, vn, vd))
                    if not r_ratios or e_r_min is None or e_r_max is None:
                        continue
                    bn, bd = float(-g_f[ri]).as_integer_ratio()
                    if bn != 0:
                        tz = (bn & -bn).bit_length() - 1
                        e2 = tz - (bd.bit_length() - 1)
                        e_r_min = min(e_r_min, e2)
                        e_r_max = max(e_r_max, e2)
                    if (e_r_max - e_r_min) > 2200:
                        dedup_rows.append(ri)
                        continue
                    a_r_int: List[Tuple[int, int]] = []
                    g_a = 0
                    sign_a = 1
                    for pos_c_i, vn, vd in r_ratios:
                        sh = -(vd.bit_length() - 1) - e_r_min
                        iv = vn << sh if sh >= 0 else vn >> (-sh)
                        if not a_r_int and iv < 0:
                            sign_a = -1
                        iv_s = sign_a * iv
                        a_r_int.append((pos_c_i, iv_s))
                        g_a = _igcd(g_a, iv_s)
                    if g_a == 0:
                        continue
                    key_a = tuple((pos_c_i, iv_s // g_a) for pos_c_i, iv_s in a_r_int)
                    if bn == 0:
                        b_norm = (0, 1)
                    else:
                        sh_b = -(bd.bit_length() - 1) - e_r_min
                        ib = sign_a * (bn << sh_b if sh_b >= 0 else bn >> (-sh_b))
                        b_norm = _q_norm(ib, g_a)
                    prev_r = row_seen.get(key_a)
                    if prev_r is None:
                        row_seen[key_a] = (ri, b_norm[0], b_norm[1])
                        dedup_rows.append(ri)
                    elif prev_r[1] != b_norm[0] or prev_r[2] != b_norm[1]:
                        return None
                if not dedup_rows:
                    return None
                return dedup_rows, dedup_cols

            def _solve_exact_component(
                comp_rows: List[int], comp_cols: List[int]
            ) -> Optional[np.ndarray]:
                """Return best exact-candidate local vector u_loc (len comp_cols) for one component."""
                dedup = _dedup_component(comp_rows, comp_cols)
                if dedup is None:
                    return None
                red_rows, red_cols = dedup
                nf_s = len(red_rows)
                mc_s = len(red_cols)
                if nf_s == 0 or mc_s == 0:
                    return None
                if nf_s > 128 or mc_s > 2048:
                    return None
                col_pos_map = {j: idx for idx, j in enumerate(comp_cols)}
                red_to_comp = [col_pos_map[j] for j in red_cols]
                a_loc = a_f[np.ix_(red_rows, red_cols)]
                g_loc = g_f[red_rows]
                s_loc = constraint_slack[red_cols]
                r_init_loc = _exact_linear_residual(
                    g_loc, a_f[np.ix_(red_rows, comp_cols)], best_u[comp_cols]
                )
                best_loc_s = (
                    float(np.max(np.abs(r_init_loc)))
                    if np.all(np.isfinite(r_init_loc))
                    else np.inf
                )
                if best_loc_s == 0.0:
                    return best_u[comp_cols].copy()
                best_loc_u: Optional[np.ndarray] = None
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    best_loc_c = float(np.sum(constraint_slack[comp_cols] * best_u[comp_cols]))
                if not np.isfinite(best_loc_c):
                    best_loc_c = np.inf

                def _scatter_red(u_red: Optional[np.ndarray]) -> Optional[np.ndarray]:
                    if u_red is None:
                        return None
                    u_full = np.zeros(len(comp_cols), dtype=float)
                    for q_r, pos_c_i in enumerate(red_to_comp):
                        u_full[pos_c_i] = float(u_red[q_r])
                    return u_full

                def _consider_loc(u_cand: np.ndarray) -> None:
                    nonlocal best_loc_u, best_loc_s, best_loc_c
                    if not (np.all(np.isfinite(u_cand)) and np.all(u_cand >= 0.0)):
                        return
                    r_c = _exact_linear_residual(g_loc, a_loc, u_cand)
                    if not np.all(np.isfinite(r_c)):
                        return
                    sc_val = float(np.max(np.abs(r_c)))
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        cc_val = float(np.sum(s_loc * u_cand))
                    if not np.isfinite(cc_val):
                        return
                    if complementarity_tol is not None and cc_val > complementarity_tol:
                        return
                    if best_loc_u is None or (sc_val, cc_val) < (best_loc_s, best_loc_c):
                        best_loc_u = u_cand.copy()
                        best_loc_s = sc_val
                        best_loc_c = cc_val

                # Per-row then per-column exact power-of-2 normalization strips
                # independent row and column 2-adic scaling without changing the
                # representability of IEEE-754 float64 multipliers:
                #   A_int @ v == b_int  <=>  A_loc @ (v * 2**u_shift) == -g_loc
                a_int: List[List[int]] = []
                b_int: List[int] = []
                for i in range(nf_s):
                    r_e_min: Optional[int] = None
                    r_e_max: Optional[int] = None
                    bn, bd = float(-g_loc[i]).as_integer_ratio()
                    if bn != 0:
                        tz = (bn & -bn).bit_length() - 1
                        e2 = tz - (bd.bit_length() - 1)
                        r_e_min = e2
                        r_e_max = e2
                    row_r: List[Tuple[int, int]] = []
                    for q in range(mc_s):
                        an, ad = float(a_loc[i, q]).as_integer_ratio()
                        row_r.append((an, ad))
                        if an != 0:
                            tz = (an & -an).bit_length() - 1
                            e2 = tz - (ad.bit_length() - 1)
                            r_e_min = e2 if r_e_min is None else min(r_e_min, e2)
                            r_e_max = e2 if r_e_max is None else max(r_e_max, e2)
                    if r_e_min is None or r_e_max is None or (r_e_max - r_e_min) > 2200:
                        return None
                    row_i_ints: List[int] = []
                    for an, ad in row_r:
                        if an == 0:
                            row_i_ints.append(0)
                        else:
                            sh = -(ad.bit_length() - 1) - r_e_min
                            row_i_ints.append(an << sh if sh >= 0 else an >> (-sh))
                    if bn == 0:
                        b_i_int = 0
                    else:
                        sh_b = -(bd.bit_length() - 1) - r_e_min
                        b_i_int = bn << sh_b if sh_b >= 0 else bn >> (-sh_b)
                    a_int.append(row_i_ints)
                    b_int.append(b_i_int)

                col_e_min: List[int] = [0] * mc_s
                for q in range(mc_s):
                    c_tz: Optional[int] = None
                    for i in range(nf_s):
                        av = a_int[i][q]
                        if av != 0:
                            tz = (av & -av).bit_length() - 1
                            c_tz = tz if c_tz is None else min(c_tz, tz)
                    if c_tz is not None and c_tz > 0:
                        col_e_min[q] = c_tz
                        for i in range(nf_s):
                            if a_int[i][q] != 0:
                                a_int[i][q] >>= c_tz

                b_e_min: Optional[int] = None
                for bv in b_int:
                    if bv != 0:
                        tz = (bv & -bv).bit_length() - 1
                        b_e_min = tz if b_e_min is None else min(b_e_min, tz)
                b_shift = b_e_min if (b_e_min is not None and b_e_min > 0) else 0
                if b_shift > 0:
                    b_int = [bv >> b_shift if bv != 0 else 0 for bv in b_int]
                u_shift = [b_shift - col_e_min[q] for q in range(mc_s)]

                def _v_to_u_float(num: int, den: int, shift_e: int) -> float:
                    if num == 0:
                        return 0.0
                    if den <= 0:
                        return np.inf
                    approx_exp = num.bit_length() - den.bit_length() + shift_e
                    if approx_exp > 1025:
                        return np.inf
                    if approx_exp < -1076:
                        return 0.0
                    if shift_e >= 0:
                        return _ratio_to_float(num << shift_e, den)
                    return _ratio_to_float(num, den << (-shift_e))

                # 1D exact multi-column Extended-Euclid (handles coprime tuples).
                if nf_s == 1:
                    sol_1d = _solve_1d_int_nonneg(a_int[0], b_int[0])
                    if sol_1d is not None:
                        x_sol, k_pow = sol_1d
                        u_mc = np.zeros(mc_s, dtype=float)
                        mc_ok = True
                        for q in range(mc_s):
                            if x_sol[q] > 0:
                                fv = _v_to_u_float(x_sol[q], 1, u_shift[q] - k_pow)
                                if not np.isfinite(fv):
                                    mc_ok = False
                                    break
                                u_mc[q] = fv
                        if mc_ok:
                            _consider_loc(u_mc)
                            if best_loc_s == 0.0:
                                return _scatter_red(best_loc_u)

                # Exact rational Gauss-Jordan RREF on [A_int | b_int] (for small
                # components; larger components proceed directly to early face
                # reduction + HNF + LLL + Babai below).
                if nf_s <= 16 and mc_s <= 32:
                    mat_q: List[List[Tuple[int, int]]] = [
                        [(a_int[i][q], 1) for q in range(mc_s)] + [(b_int[i], 1)]
                        for i in range(nf_s)
                    ]
                    piv_cols: List[int] = []
                    r_cur = 0
                    rref_ok = True
                    for col_q in range(mc_s):
                        if r_cur >= nf_s or not rref_ok:
                            break
                        piv_r = None
                        for r_try in range(r_cur, nf_s):
                            if mat_q[r_try][col_q][0] != 0:
                                piv_r = r_try
                                break
                        if piv_r is None:
                            continue
                        if piv_r != r_cur:
                            mat_q[r_cur], mat_q[piv_r] = mat_q[piv_r], mat_q[r_cur]
                        piv_v = mat_q[r_cur][col_q]
                        mat_q[r_cur] = [_q_div(cell, piv_v) for cell in mat_q[r_cur]]
                        for r_other in range(nf_s):
                            if r_other == r_cur:
                                continue
                            fac = mat_q[r_other][col_q]
                            if fac[0] == 0:
                                continue
                            new_row = [
                                _q_sub(mat_q[r_other][c_k], _q_mul(fac, mat_q[r_cur][c_k]))
                                for c_k in range(mc_s + 1)
                            ]
                            if any(
                                max(abs(cn).bit_length(), cd.bit_length()) > 4096
                                for cn, cd in new_row
                            ):
                                rref_ok = False
                                break
                            mat_q[r_other] = new_row
                        if not rref_ok:
                            break
                        piv_cols.append(col_q)
                        r_cur += 1
                else:
                    rref_ok = False
                    piv_cols = []
                    r_cur = 0
                    mat_q = []

                if rref_ok:
                    for r_rem in range(r_cur, nf_s):
                        if mat_q[r_rem][mc_s][0] != 0:
                            return _scatter_red(best_loc_u)
                if not rref_ok or not piv_cols:
                    piv_set: set = set()
                    free_cols: List[int] = []
                    rank_r = 0
                else:
                    piv_set = set(piv_cols)
                    free_cols = [q for q in range(mc_s) if q not in piv_set]
                    rank_r = len(piv_cols)

                # Candidate 0: exact rational basic vertex (v_free = 0).
                if rref_ok and rank_r > 0 and all(mat_q[i][mc_s][0] >= 0 for i in range(rank_r)):
                    u_bas = np.zeros(mc_s, dtype=float)
                    bas_ok = True
                    for i, pq in enumerate(piv_cols):
                        fv = _v_to_u_float(mat_q[i][mc_s][0], mat_q[i][mc_s][1], u_shift[pq])
                        if not np.isfinite(fv):
                            bas_ok = False
                            break
                        u_bas[pq] = fv
                    if bas_ok:
                        _consider_loc(u_bas)
                        if best_loc_s == 0.0:
                            return _scatter_red(best_loc_u)

                # 1-free-variable exact rational ray + CRT dyadic congruence.
                for fq in free_cols:
                    if best_loc_s == 0.0:
                        return _scatter_red(best_loc_u)
                    c_vec = [mat_q[i][mc_s] for i in range(rank_r)]
                    d_vec = [(-mat_q[i][fq][0], mat_q[i][fq][1]) for i in range(rank_r)]
                    t_lo: Tuple[int, int] = (0, 1)
                    t_hi: Optional[Tuple[int, int]] = None
                    ray_feas = True
                    for i in range(rank_r):
                        cn, cd = c_vec[i]
                        dn, dd = d_vec[i]
                        if dn == 0:
                            if cn < 0:
                                ray_feas = False
                                break
                            continue
                        bound_q = _q_norm(-cn * dd, cd * dn)
                        if dn > 0:
                            if bound_q[0] * t_lo[1] > t_lo[0] * bound_q[1]:
                                t_lo = bound_q
                        else:
                            if t_hi is None or bound_q[0] * t_hi[1] < t_hi[0] * bound_q[1]:
                                t_hi = bound_q
                    if not ray_feas:
                        continue
                    if t_hi is not None and t_lo[0] * t_hi[1] > t_hi[0] * t_lo[1]:
                        continue

                    def _eval_ray_t(t_num: int, t_den: int) -> None:
                        u_ry = np.zeros(mc_s, dtype=float)
                        ft = _v_to_u_float(t_num, t_den, u_shift[fq])
                        if not (np.isfinite(ft) and ft >= 0.0):
                            return
                        u_ry[fq] = ft
                        for i, pq in enumerate(piv_cols):
                            cn, cd = c_vec[i]
                            dn, dd = d_vec[i]
                            pn = cn * dd * t_den + dn * cd * t_num
                            pd = cd * dd * t_den
                            if pn < 0:
                                return
                            fp = _v_to_u_float(pn, pd, u_shift[pq])
                            if not np.isfinite(fp):
                                return
                            u_ry[pq] = fp
                        _consider_loc(u_ry)

                    _eval_ray_t(t_lo[0], t_lo[1])
                    if best_loc_s == 0.0:
                        return _scatter_red(best_loc_u)
                    if t_hi is not None and (t_hi[0] * t_lo[1] != t_lo[0] * t_hi[1]):
                        _eval_ray_t(t_hi[0], t_hi[1])
                        if best_loc_s == 0.0:
                            return _scatter_red(best_loc_u)

                    e_candidates: List[int] = [0]
                    c_max_f = 0.0
                    for cn, cd in c_vec:
                        cf = abs(_ratio_to_float(cn, cd))
                        if np.isfinite(cf) and cf > c_max_f:
                            c_max_f = cf
                    if c_max_f > 0.0:
                        _, c_exp = np.frexp(c_max_f)
                        e_ulp = max(-1022, min(0, int(c_exp) - 52))
                        if e_ulp not in e_candidates:
                            e_candidates.append(e_ulp)
                    t_lo_f = _ratio_to_float(t_lo[0], t_lo[1])
                    if np.isfinite(t_lo_f) and t_lo_f > 0.0:
                        _, tl_exp = np.frexp(t_lo_f)
                        e_tl = max(-1022, min(0, int(tl_exp) - 2))
                        if e_tl not in e_candidates:
                            e_candidates.append(e_tl)

                    for e_t in e_candidates:
                        if best_loc_s == 0.0:
                            return _scatter_red(best_loc_u)
                        shift_neg = -e_t
                        t_scale_den = 1 << shift_neg
                        k_lo_i = _ceil_div(t_lo[0] << shift_neg, t_lo[1])
                        if k_lo_i < 0:
                            k_lo_i = 0
                        k_hi_i: Optional[int] = (
                            None
                            if t_hi is None
                            else ((t_hi[0] << shift_neg) // t_hi[1])
                        )
                        if k_hi_i is not None and k_lo_i > k_hi_i:
                            continue
                        crt_r = 0
                        crt_m = 1
                        crt_ok = True
                        for i in range(rank_r):
                            cn, cd = c_vec[i]
                            dn, dd = d_vec[i]
                            n_i = (cn * dd) << shift_neg
                            m_i = dn * cd
                            d_i = cd * dd
                            _, d_odd = _split_odd(d_i)
                            if d_odd == 1:
                                continue
                            g_c, x_c, _ = _iegcd(m_i % d_odd, d_odd)
                            rhs_c = (-n_i) % d_odd
                            if rhs_c % g_c != 0:
                                crt_ok = False
                                break
                            mod_i = d_odd // g_c
                            rem_i = ((rhs_c // g_c) * x_c) % mod_i
                            merged = _crt_merge(crt_r, crt_m, rem_i, mod_i)
                            if merged is None:
                                crt_ok = False
                                break
                            crt_r, crt_m = merged
                            if crt_m.bit_length() > 2048:
                                crt_ok = False
                                break
                        if not crt_ok:
                            continue
                        step_k = _ceil_div(k_lo_i - crt_r, crt_m)
                        k_star = crt_r + step_k * crt_m
                        if k_hi_i is None or k_star <= k_hi_i:
                            _eval_ray_t(k_star, t_scale_den)
                            if best_loc_s == 0.0:
                                return _scatter_red(best_loc_u)

                # Multi-free-variable sequential row substitution (handles
                # coupled triangular/multi-free components where >= 2 free
                # columns must be simultaneously nonzero).
                if best_loc_s > 0.0 and len(free_cols) >= 2 and rank_r >= 1:
                    known_f: Dict[int, Tuple[int, int]] = {}
                    rem_rows = list(range(rank_r))
                    seq_ok = True
                    while rem_rows and seq_ok:
                        # Pick unresolved pivot row with fewest unknown free cols.
                        best_ri = min(
                            rem_rows,
                            key=lambda ri: sum(
                                1
                                for fq_k in free_cols
                                if fq_k not in known_f and mat_q[ri][fq_k][0] != 0
                            ),
                        )
                        rem_rows.remove(best_ri)
                        # Compute residual RHS after substituting known_f.
                        rhs_q = mat_q[best_ri][mc_s]
                        for fq_k, fv_q in known_f.items():
                            if mat_q[best_ri][fq_k][0] != 0:
                                rhs_q = _q_sub(rhs_q, _q_mul(mat_q[best_ri][fq_k], fv_q))
                        unk_f = [
                            fq_k
                            for fq_k in free_cols
                            if fq_k not in known_f and mat_q[best_ri][fq_k][0] != 0
                        ]
                        if not unk_f:
                            if rhs_q[0] < 0:
                                seq_ok = False
                            continue
                        # Clear denominators for equation: u_piv + sum c_q u_fq == rhs_q
                        l_den = rhs_q[1]
                        for fq_k in unk_f:
                            d_f = mat_q[best_ri][fq_k][1]
                            l_den = (l_den // _igcd(l_den, d_f)) * d_f
                        if l_den.bit_length() > 2048:
                            seq_ok = False
                            break
                        eq_int = [l_den] + [
                            (mat_q[best_ri][fq_k][0] * (l_den // mat_q[best_ri][fq_k][1]))
                            for fq_k in unk_f
                        ]
                        rhs_eq = rhs_q[0] * (l_den // rhs_q[1])
                        sol_eq = _solve_1d_int_nonneg(eq_int, rhs_eq)
                        if sol_eq is None:
                            seq_ok = False
                            break
                        x_eq, k_eq = sol_eq
                        den_eq = 1 << k_eq
                        for idx_u, fq_k in enumerate(unk_f):
                            known_f[fq_k] = _q_norm(x_eq[idx_u + 1], den_eq)
                    if seq_ok:
                        u_seq = np.zeros(mc_s, dtype=float)
                        for fq_k, (fn_q, fd_q) in known_f.items():
                            fv = _v_to_u_float(fn_q, fd_q, u_shift[fq_k])
                            if not (np.isfinite(fv) and fv >= 0.0):
                                seq_ok = False
                                break
                            u_seq[fq_k] = fv
                        if seq_ok:
                            for i, pq in enumerate(piv_cols):
                                val_q = mat_q[i][mc_s]
                                for fq_k, fv_q in known_f.items():
                                    if mat_q[i][fq_k][0] != 0:
                                        val_q = _q_sub(val_q, _q_mul(mat_q[i][fq_k], fv_q))
                                if val_q[0] < 0:
                                    seq_ok = False
                                    break
                                fv = _v_to_u_float(val_q[0], val_q[1], u_shift[pq])
                                if not np.isfinite(fv):
                                    seq_ok = False
                                    break
                                u_seq[pq] = fv
                        if seq_ok:
                            _consider_loc(u_seq)
                            if best_loc_s == 0.0:
                                return _scatter_red(best_loc_u)

                # Exact Column-HNF + Incremental Exact-Rational LLL + Chebyshev LP
                # + Babai Nearest-Plane dyadic solver, with early relative-interior
                # face extraction so forced-zero columns are pruned BEFORE size gates.
                if best_loc_s > 0.0 and nf_s <= 128 and mc_s <= 2048:
                    def _q_add_loc(
                        q1: Tuple[int, int], q2: Tuple[int, int]
                    ) -> Tuple[int, int]:
                        return _q_norm(q1[0] * q2[1] + q2[0] * q1[1], q1[1] * q2[1])

                    def _q_round_loc(q1: Tuple[int, int]) -> int:
                        qn, qd = q1
                        if qn >= 0:
                            return (2 * qn + qd) // (2 * qd)
                        return -((-2 * qn + qd) // (2 * qd))

                    def _col_hnf(
                        mat_i: List[List[int]],
                    ) -> Optional[Tuple[List[List[int]], List[List[int]], int]]:
                        r_h = len(mat_i)
                        m_h = len(mat_i[0])
                        h_m = [row[:] for row in mat_i]
                        u_m = [
                            [1 if i_u == j_u else 0 for j_u in range(m_h)]
                            for i_u in range(m_h)
                        ]
                        piv_h = 0
                        for i_h in range(r_h):
                            if piv_h >= m_h:
                                break
                            nz_h = [j_h for j_h in range(piv_h, m_h) if h_m[i_h][j_h] != 0]
                            if not nz_h:
                                continue
                            best_jh = min(nz_h, key=lambda j_h: abs(h_m[i_h][j_h]))
                            if best_jh != piv_h:
                                for row in h_m:
                                    row[piv_h], row[best_jh] = row[best_jh], row[piv_h]
                                for row in u_m:
                                    row[piv_h], row[best_jh] = row[best_jh], row[piv_h]
                            for j_h in range(piv_h + 1, m_h):
                                if h_m[i_h][j_h] == 0:
                                    continue
                                a_v, b_v = h_m[i_h][piv_h], h_m[i_h][j_h]
                                g_v, x_v, y_v = _iegcd(a_v, b_v)
                                pc_v, qc_v = -b_v // g_v, a_v // g_v
                                for row in h_m:
                                    v0, v1 = row[piv_h], row[j_h]
                                    row[piv_h] = x_v * v0 + y_v * v1
                                    row[j_h] = pc_v * v0 + qc_v * v1
                                for row in u_m:
                                    v0, v1 = row[piv_h], row[j_h]
                                    row[piv_h] = x_v * v0 + y_v * v1
                                    row[j_h] = pc_v * v0 + qc_v * v1
                            if h_m[i_h][piv_h] < 0:
                                for row in h_m:
                                    row[piv_h] = -row[piv_h]
                                for row in u_m:
                                    row[piv_h] = -row[piv_h]
                            diag_h = h_m[i_h][piv_h]
                            for j_h in range(piv_h):
                                if h_m[i_h][j_h] != 0:
                                    q_h = h_m[i_h][j_h] // diag_h
                                    if q_h != 0:
                                        for row in h_m:
                                            row[j_h] -= q_h * row[piv_h]
                                        for row in u_m:
                                            row[j_h] -= q_h * row[piv_h]
                            if any(
                                abs(val).bit_length() > 16384
                                for row in h_m
                                for val in row
                            ) or any(
                                abs(val).bit_length() > 16384
                                for row in u_m
                                for val in row
                            ):
                                return None
                            piv_h += 1
                        return h_m, u_m, piv_h

                    def _gs_exact(
                        cols_k: List[List[int]],
                    ) -> Optional[
                        Tuple[
                            List[List[Tuple[int, int]]],
                            List[List[Tuple[int, int]]],
                            List[Tuple[int, int]],
                        ]
                    ]:
                        k_c = len(cols_k)
                        n_c = len(cols_k[0])
                        b_star: List[List[Tuple[int, int]]] = []
                        mu_m: List[List[Tuple[int, int]]] = [
                            [(0, 1)] * k_c for _ in range(k_c)
                        ]
                        norm2_v: List[Tuple[int, int]] = [(0, 1)] * k_c
                        for i_c in range(k_c):
                            vec = [(cols_k[i_c][t], 1) for t in range(n_c)]
                            for j_c in range(i_c):
                                if norm2_v[j_c][0] > 0:
                                    dot_q = (0, 1)
                                    for t in range(n_c):
                                        dot_q = _q_add_loc(
                                            dot_q,
                                            _q_mul((cols_k[i_c][t], 1), b_star[j_c][t]),
                                        )
                                    mu_ij = _q_div(dot_q, norm2_v[j_c])
                                    mu_m[i_c][j_c] = mu_ij
                                    if mu_ij[0] != 0:
                                        vec = [
                                            _q_sub(vec[t], _q_mul(mu_ij, b_star[j_c][t]))
                                            for t in range(n_c)
                                        ]
                            if any(
                                max(abs(vn).bit_length(), vd.bit_length()) > 16384
                                for vn, vd in vec
                            ):
                                return None
                            b_star.append(vec)
                            n2_q = (0, 1)
                            for t in range(n_c):
                                n2_q = _q_add_loc(n2_q, _q_mul(vec[t], vec[t]))
                            norm2_v[i_c] = n2_q
                        return b_star, mu_m, norm2_v

                    def _lll_exact(cols_k: List[List[int]]) -> Optional[List[List[int]]]:
                        """Textbook O(k) incremental exact-rational LLL (no full GS recompute)."""
                        k_c = len(cols_k)
                        if k_c <= 1:
                            return [col[:] for col in cols_k]
                        b_cols = [col[:] for col in cols_k]
                        n_c = len(b_cols[0])
                        gs_res = _gs_exact(b_cols)
                        if gs_res is None:
                            return None
                        _, mu_m, norm2_v = gs_res
                        idx_l = 1
                        iters_l = 0
                        while idx_l < k_c and iters_l < 20000:
                            iters_l += 1
                            for j_l in range(idx_l - 1, -1, -1):
                                mn, md = mu_m[idx_l][j_l]
                                if 2 * abs(mn) > md:
                                    q_r = _q_round_loc((mn, md))
                                    if q_r != 0:
                                        b_cols[idx_l] = [
                                            b_cols[idx_l][t] - q_r * b_cols[j_l][t]
                                            for t in range(n_c)
                                        ]
                                        q_rat = (q_r, 1)
                                        mu_m[idx_l][j_l] = _q_sub(mu_m[idx_l][j_l], q_rat)
                                        for t_j in range(j_l):
                                            if mu_m[j_l][t_j][0] != 0:
                                                mu_m[idx_l][t_j] = _q_sub(
                                                    mu_m[idx_l][t_j],
                                                    _q_mul(q_rat, mu_m[j_l][t_j]),
                                                )
                            mu0 = mu_m[idx_l][idx_l - 1]
                            mu2 = _q_mul(mu0, mu0)
                            rhs_lov = _q_mul(_q_sub((3, 4), mu2), norm2_v[idx_l - 1])
                            if (
                                norm2_v[idx_l][0] * rhs_lov[1]
                                >= rhs_lov[0] * norm2_v[idx_l][1]
                            ):
                                idx_l += 1
                            else:
                                k_i = idx_l
                                b_cols[k_i], b_cols[k_i - 1] = (
                                    b_cols[k_i - 1],
                                    b_cols[k_i],
                                )
                                n2_prev = norm2_v[k_i - 1]
                                n2_cur = norm2_v[k_i]
                                new_n2_prev = _q_add_loc(n2_cur, _q_mul(mu2, n2_prev))
                                if new_n2_prev[0] <= 0:
                                    return None
                                new_mu0 = _q_div(_q_mul(mu0, n2_prev), new_n2_prev)
                                new_n2_cur = _q_div(_q_mul(n2_cur, n2_prev), new_n2_prev)
                                mu_m[k_i][k_i - 1] = new_mu0
                                norm2_v[k_i - 1] = new_n2_prev
                                norm2_v[k_i] = new_n2_cur
                                for j_s in range(k_i - 1):
                                    mu_m[k_i - 1][j_s], mu_m[k_i][j_s] = (
                                        mu_m[k_i][j_s],
                                        mu_m[k_i - 1][j_s],
                                    )
                                for i_s in range(k_i + 1, k_c):
                                    t_old = mu_m[i_s][k_i]
                                    new_ik = _q_sub(
                                        mu_m[i_s][k_i - 1], _q_mul(mu0, t_old)
                                    )
                                    mu_m[i_s][k_i] = new_ik
                                    mu_m[i_s][k_i - 1] = _q_add_loc(
                                        t_old, _q_mul(new_mu0, new_ik)
                                    )
                                idx_l = max(1, k_i - 1)
                        return b_cols

                    def _solve_hnf_on_cols(
                        sub_q: List[int],
                        v_hint_all: Optional[np.ndarray] = None,
                    ) -> None:
                        if best_loc_s == 0.0 or not sub_q:
                            return
                        # Drop rows that are identically zero on sub_q (verifying
                        # their RHS is also 0 so sub_q remains feasible).
                        sub_rows: List[int] = []
                        for i in range(nf_s):
                            if any(a_int[i][q] != 0 for q in sub_q):
                                sub_rows.append(i)
                            elif b_int[i] != 0:
                                return
                        nr_s = len(sub_rows)
                        ms = len(sub_q)
                        if nr_s == 0 or ms == 0 or nr_s > 48 or ms > 64:
                            return
                        a_sub_i = [[a_int[i][q] for q in sub_q] for i in sub_rows]
                        b_sub_i = [b_int[i] for i in sub_rows]
                        hnf_res = _col_hnf(a_sub_i)
                        if hnf_res is None:
                            return
                        h_m, u_m, rk_h = hnf_res
                        # Forward solve H[:, :rk_h] @ y == b_sub_i over dyadic rationals.
                        y_n = [0] * rk_h
                        y_p = [0] * rk_h
                        piv_r_list: List[Tuple[int, int]] = []
                        c_cur = 0
                        for i in range(nr_s):
                            if c_cur < rk_h and h_m[i][c_cur] != 0:
                                piv_r_list.append((i, c_cur))
                                c_cur += 1
                        if len(piv_r_list) != rk_h:
                            return
                        for ri_p, ci_p in piv_r_list:
                            max_p = max([0] + [y_p[j] for j in range(ci_p)])
                            rhs_n = b_sub_i[ri_p] << max_p
                            for j in range(ci_p):
                                rhs_n -= h_m[ri_p][j] * (y_n[j] << (max_p - y_p[j]))
                            diag_h = h_m[ri_p][ci_p]
                            tz_d, odd_d = _split_odd(diag_h)
                            if rhs_n % odd_d != 0:
                                return
                            yn_v = rhs_n // odd_d
                            yp_v = max_p + tz_d
                            if yn_v == 0:
                                yp_v = 0
                            else:
                                tz_y = (yn_v & -yn_v).bit_length() - 1
                                cut_y = min(tz_y, yp_v)
                                yn_v >>= cut_y
                                yp_v -= cut_y
                            y_n[ci_p] = yn_v
                            y_p[ci_p] = yp_v
                        p0_h = max(y_p) if y_p else 0
                        if p0_h > 60:
                            return
                        v0_n = [0] * ms
                        for j in range(rk_h):
                            yj = y_n[j] << (p0_h - y_p[j])
                            for rm in range(ms):
                                v0_n[rm] += u_m[rm][j] * yj
                        for i in range(nr_s):
                            if sum(a_sub_i[i][j] * v0_n[j] for j in range(ms)) != (
                                b_sub_i[i] << p0_h
                            ):
                                return
                        k_null = ms - rk_h
                        if k_null == 0:
                            if all(vn >= 0 for vn in v0_n):
                                u_h = np.zeros(mc_s, dtype=float)
                                h_ok = True
                                for idx_s, q_orig in enumerate(sub_q):
                                    if v0_n[idx_s] > 0:
                                        fv = _v_to_u_float(
                                            v0_n[idx_s], 1, u_shift[q_orig] - p0_h
                                        )
                                        if not np.isfinite(fv):
                                            h_ok = False
                                            break
                                        u_h[q_orig] = fv
                                if h_ok:
                                    _consider_loc(u_h)
                            return
                        k_cols_raw = [
                            [u_m[rm][rk_h + c] for rm in range(ms)]
                            for c in range(k_null)
                        ]
                        k_cols = _lll_exact(k_cols_raw)
                        if k_cols is None:
                            return
                        gs_k = _gs_exact(k_cols)
                        if gs_k is None:
                            return
                        b_star_k, _, norm2_k = gs_k
                        max_k_abs = max(abs(x) for col in k_cols for x in col)
                        # Build float64 equality system for Chebyshev interior LP,
                        # bit-shifting any ultra-wide row so _ratio_to_float never overflows.
                        a_lp = np.zeros((nr_s, ms), dtype=float)
                        b_lp = np.zeros(nr_s, dtype=float)
                        for i in range(nr_s):
                            max_bl_i = max(
                                [abs(b_sub_i[i]).bit_length()]
                                + [abs(a_sub_i[i][idx_s]).bit_length() for idx_s in range(ms)]
                            )
                            sh_row_i = max(0, max_bl_i - 200)
                            den_row_i = 1 << sh_row_i
                            b_lp[i] = _ratio_to_float(b_sub_i[i], den_row_i)
                            for idx_s in range(ms):
                                a_lp[i, idx_s] = _ratio_to_float(a_sub_i[i][idx_s], den_row_i)
                        if not (np.all(np.isfinite(a_lp)) and np.all(np.isfinite(b_lp))):
                            return
                        # Scale LP variables to w = v / v_guess so both A and b are O(1)
                        # even when ||v|| ~ 10^12..10^15 (avoids A_eq ~ 1e-12 underflow).
                        a_row_max = np.max(np.abs(a_lp), axis=1)
                        a_row_max = np.where(a_row_max > 1e-300, a_row_max, 1.0)
                        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                            a_eq_lp = a_lp / a_row_max[:, np.newaxis]
                            b_over_a = b_lp / a_row_max
                            v_guess = max(1.0, float(np.max(np.abs(b_over_a))))
                            b_eq_lp = b_over_a / v_guess
                        if not (
                            np.isfinite(v_guess)
                            and v_guess > 0.0
                            and np.all(np.isfinite(a_eq_lp))
                            and np.all(np.isfinite(b_eq_lp))
                        ):
                            return
                        # Optional complementarity budget constraint in w-coordinates.
                        comp_row_lp: Optional[np.ndarray] = None
                        comp_rhs_lp = 0.0
                        ub_v_base = np.full(ms, np.inf, dtype=float)
                        if complementarity_tol is not None and any(
                            s_loc[q] > 0.0 for q in sub_q
                        ):
                            s_v_lp = np.zeros(ms, dtype=float)
                            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                for idx_s, q_orig in enumerate(sub_q):
                                    if s_loc[q_orig] > 0.0:
                                        sh_q = u_shift[q_orig]
                                        if sh_q > 1023:
                                            ub_v_base[idx_s] = 0.0
                                        elif sh_q >= -1022:
                                            sv = float(s_loc[q_orig]) * float(np.ldexp(1.0, sh_q))
                                            if np.isfinite(sv):
                                                s_v_lp[idx_s] = sv
                                            else:
                                                ub_v_base[idx_s] = 0.0
                            if np.any(s_v_lp > 0.0):
                                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                                    s_w_lp = s_v_lp * v_guess
                                    c_sc_v = max(
                                        abs(float(complementarity_tol)),
                                        _finite_vec_mag(s_w_lp),
                                        1e-300,
                                    )
                                    if np.isfinite(c_sc_v) and np.all(np.isfinite(s_w_lp)):
                                        comp_row_lp = s_w_lp / c_sc_v
                                        comp_rhs_lp = float(complementarity_tol) / c_sc_v
                                    if comp_row_lp is not None and not (
                                        np.all(np.isfinite(comp_row_lp))
                                        and np.isfinite(comp_rhs_lp)
                                    ):
                                        comp_row_lp = None
                        # LP 0 (in w = v / v_guess): find feasible point.
                        a_ub0 = comp_row_lp[np.newaxis, :] if comp_row_lp is not None else None
                        b_ub0 = np.array([comp_rhs_lp], dtype=float) if comp_row_lp is not None else None
                        try:
                            lp0 = linprog(
                                np.ones(ms, dtype=float),
                                A_ub=a_ub0,
                                b_ub=b_ub0,
                                A_eq=a_eq_lp,
                                b_eq=b_eq_lp,
                                bounds=[(0.0, None if not np.isfinite(ub_v_base[idx_s]) else float(ub_v_base[idx_s])) for idx_s in range(ms)],
                                method="highs",
                            )
                        except (RuntimeError, ValueError):
                            return
                        if not (lp0.success and lp0.x is not None and np.all(np.isfinite(lp0.x))):
                            return
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            v0_lp = lp0.x * v_guess
                        if not np.all(np.isfinite(v0_lp)):
                            return
                        v_ref = max(1.0, float(np.max(v0_lp)), 4.0 * _ratio_to_float(max_k_abs, 1))
                        if not np.isfinite(v_ref) or v_ref <= 0.0:
                            return
                        # Per-column scaling col_sc so mixed-scale coordinates (e.g., O(100)
                        # alongside O(2**40)) are simultaneously O(1) in Chebyshev LP.
                        col_sc = np.full(ms, v_ref, dtype=float)
                        if v_hint_all is not None:
                            for idx_s, q_orig in enumerate(sub_q):
                                vh = float(v_hint_all[q_orig])
                                if np.isfinite(vh) and vh > 1e-12:
                                    col_sc[idx_s] = max(vh, 1e-12)
                        elif np.any(v0_lp > 0.0):
                            for idx_s in range(ms):
                                if v0_lp[idx_s] > 1e-12:
                                    col_sc[idx_s] = max(float(v0_lp[idx_s]), 1.0)
                        # LP 1 (column-scaled w1 = v / col_sc):
                        # maximize interior margin t s.t. w1 >= t, 0 <= w1 <= 10.
                        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                            a_col_sc = a_lp * col_sc[np.newaxis, :]
                            r_sc_w = np.maximum(
                                np.max(np.abs(a_col_sc), axis=1),
                                np.abs(b_lp),
                            )
                            r_sc_w = np.where(r_sc_w > 1e-300, r_sc_w, 1.0)
                            a_eq_w = a_col_sc / r_sc_w[:, np.newaxis]
                            b_eq_w = b_lp / r_sc_w
                        if not (np.all(np.isfinite(a_eq_w)) and np.all(np.isfinite(b_eq_w))):
                            v_ctr = v0_lp
                        else:
                            c_ch = np.zeros(ms + 1, dtype=float)
                            c_ch[ms] = -1.0
                            ub_rows = [np.zeros(ms + 1, dtype=float) for _ in range(ms)]
                            for idx_s in range(ms):
                                ub_rows[idx_s][idx_s] = -1.0
                                ub_rows[idx_s][ms] = 1.0
                            ub_rhs = [0.0] * ms
                            if comp_row_lp is not None:
                                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                                    cr_w = comp_row_lp * (col_sc / v_guess)
                                    cr_sc = max(abs(comp_rhs_lp), _finite_vec_mag(cr_w), 1e-300)
                                    if np.isfinite(cr_sc) and np.all(np.isfinite(cr_w)):
                                        row_c = np.zeros(ms + 1, dtype=float)
                                        row_c[:ms] = cr_w / cr_sc
                                        rhs_c = comp_rhs_lp / cr_sc
                                        if np.all(np.isfinite(row_c)) and np.isfinite(rhs_c):
                                            ub_rows.append(row_c)
                                            ub_rhs.append(rhs_c)
                            bnds_ch = [
                                (0.0, 0.0 if ub_v_base[idx_s] == 0.0 else 10.0)
                                for idx_s in range(ms)
                            ] + [(0.0, 10.0)]
                            try:
                                lp_ch = linprog(
                                    c_ch,
                                    A_ub=np.vstack(ub_rows),
                                    b_ub=np.asarray(ub_rhs, dtype=float),
                                    A_eq=np.hstack([a_eq_w, np.zeros((nr_s, 1), dtype=float)]),
                                    b_eq=b_eq_w,
                                    bounds=bnds_ch,
                                    method="highs",
                                )
                            except (RuntimeError, ValueError):
                                lp_ch = None
                            if (
                                lp_ch is not None
                                and lp_ch.success
                                and lp_ch.x is not None
                                and np.all(np.isfinite(lp_ch.x))
                            ):
                                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                    v_ctr_try = lp_ch.x[:ms] * col_sc
                                v_ctr = v_ctr_try if np.all(np.isfinite(v_ctr_try)) else v0_lp
                            else:
                                v_ctr = v0_lp

                        # Convert v_ctr to exact integer ratios once for Babai.
                        t_base_rat = [float(x).as_integer_ratio() for x in v_ctr]
                        for q_d in range(0, 45):
                            if q_d >= p0_h:
                                v_cur = [vn << (q_d - p0_h) for vn in v0_n]
                                p_rem = 0
                                p_out = q_d
                            else:
                                v_cur = v0_n[:]
                                p_rem = p0_h - q_d
                                p_out = p0_h
                            t_sc_rat = [
                                (tn << q_d, td) if td == 1 else _q_norm(tn << q_d, td)
                                for tn, td in t_base_rat
                            ]
                            den_rem = 1 << p_rem
                            for i_b in range(k_null - 1, -1, -1):
                                if norm2_k[i_b][0] <= 0:
                                    continue
                                dot_q = (0, 1)
                                for t in range(ms):
                                    diff_t = _q_sub(t_sc_rat[t], (v_cur[t], den_rem))
                                    dot_q = _q_add_loc(
                                        dot_q, _q_mul(diff_t, b_star_k[i_b][t])
                                    )
                                ci_b = _q_round_loc(_q_div(dot_q, norm2_k[i_b]))
                                if ci_b != 0:
                                    ci_s = ci_b << p_rem
                                    for t in range(ms):
                                        v_cur[t] += k_cols[i_b][t] * ci_s
                            if all(vn >= 0 for vn in v_cur):
                                ok_53 = True
                                for vn in v_cur:
                                    if vn > 0:
                                        tz_v = (vn & -vn).bit_length() - 1
                                        if (vn >> tz_v).bit_length() > 53:
                                            ok_53 = False
                                            break
                                if ok_53:
                                    u_h = np.zeros(mc_s, dtype=float)
                                    h_ok = True
                                    for idx_s, q_orig in enumerate(sub_q):
                                        if v_cur[idx_s] > 0:
                                            fv = _v_to_u_float(
                                                v_cur[idx_s], 1, u_shift[q_orig] - p_out
                                            )
                                            if not np.isfinite(fv):
                                                h_ok = False
                                                break
                                            u_h[q_orig] = fv
                                    if h_ok:
                                        _consider_loc(u_h)
                                        if best_loc_s == 0.0:
                                            return

                    # 1. Extract the exact relative-interior support via iterated
                    # scale-free homogeneous LPs:
                    #   max sum_{q in rem} w_q  s.t.  A v - b * tau = 0,
                    #   v >= 0, 0 <= w_q <= min(v_q, 1), 1 <= tau <= 1e12.
                    # Because tau >= 1 scales v freely, neither constant-sum faces
                    # nor mixed-scale rows can saturate w_q below 1 on any positive
                    # coordinate, and averaging v / tau yields an interior scale hint.
                    ri_supp: Optional[List[int]] = None
                    v_ri_hint: Optional[np.ndarray] = None
                    a_ri = np.zeros((nf_s, mc_s), dtype=float)
                    b_ri = np.zeros(nf_s, dtype=float)
                    for i in range(nf_s):
                        max_bl_ri = max(
                            [abs(b_int[i]).bit_length()]
                            + [abs(a_int[i][q]).bit_length() for q in range(mc_s)]
                        )
                        sh_ri = max(0, max_bl_ri - 200)
                        den_ri = 1 << sh_ri
                        b_ri[i] = _ratio_to_float(b_int[i], den_ri)
                        for q in range(mc_s):
                            a_ri[i, q] = _ratio_to_float(a_int[i][q], den_ri)
                    a_eq_ri: Optional[np.ndarray] = None
                    b_eq_ri: Optional[np.ndarray] = None
                    comp_row_ri: Optional[np.ndarray] = None
                    comp_rhs_ri = 0.0
                    ub_ri_v = np.full(mc_s, np.inf, dtype=float)
                    if np.all(np.isfinite(a_ri)) and np.all(np.isfinite(b_ri)):
                        a_ri_max = np.max(np.abs(a_ri), axis=1)
                        a_ri_max = np.where(a_ri_max > 1e-300, a_ri_max, 1.0)
                        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                            a_eq_try = a_ri / a_ri_max[:, np.newaxis]
                            b_ri_over_a = b_ri / a_ri_max
                            v_ri_guess = max(1.0, float(np.max(np.abs(b_ri_over_a))))
                            b_eq_try = b_ri_over_a / v_ri_guess
                        if (
                            np.isfinite(v_ri_guess)
                            and v_ri_guess > 0.0
                            and np.all(np.isfinite(a_eq_try))
                            and np.all(np.isfinite(b_eq_try))
                        ):
                            a_eq_ri = a_eq_try
                            b_eq_ri = b_eq_try
                            if complementarity_tol is not None and any(
                                s_loc[q] > 0.0 for q in range(mc_s)
                            ):
                                s_v_ri = np.zeros(mc_s, dtype=float)
                                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                    for q in range(mc_s):
                                        if s_loc[q] > 0.0:
                                            sh_q = u_shift[q]
                                            if sh_q > 1023:
                                                ub_ri_v[q] = 0.0
                                            elif sh_q >= -1022:
                                                sv = float(s_loc[q]) * float(np.ldexp(1.0, sh_q))
                                                if np.isfinite(sv):
                                                    s_v_ri[q] = sv
                                                else:
                                                    ub_ri_v[q] = 0.0
                                if np.any(s_v_ri > 0.0):
                                    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                                        s_w_ri = s_v_ri * v_ri_guess
                                        c_sc_ri = max(
                                            abs(float(complementarity_tol)),
                                            _finite_vec_mag(s_w_ri),
                                            1e-300,
                                        )
                                        if np.isfinite(c_sc_ri) and np.all(np.isfinite(s_w_ri)):
                                            cr_try = s_w_ri / c_sc_ri
                                            cr_rhs_try = float(complementarity_tol) / c_sc_ri
                                            if np.all(np.isfinite(cr_try)) and np.isfinite(cr_rhs_try):
                                                comp_row_ri = cr_try
                                                comp_rhs_ri = cr_rhs_try
                            pos_set: set = set()
                            v_hint_acc = np.zeros(mc_s, dtype=float)
                            n_hint_acc = 0
                            nz_r, nz_c = np.nonzero(a_eq_ri)
                            eq_rows = np.concatenate([nz_r, np.arange(nf_s, dtype=int)])
                            eq_cols = np.concatenate([nz_c, np.full(nf_s, 2 * mc_s, dtype=int)])
                            eq_data = np.concatenate([a_eq_ri[nz_r, nz_c], -b_eq_ri])
                            a_eq_hom = csc_matrix(
                                (eq_data, (eq_rows, eq_cols)),
                                shape=(nf_s, 2 * mc_s + 1),
                            )
                            b_eq_hom = np.zeros(nf_s, dtype=float)
                            ub_r_parts = [np.arange(mc_s, dtype=int), np.arange(mc_s, dtype=int)]
                            ub_c_parts = [
                                np.arange(mc_s, dtype=int),
                                np.arange(mc_s, 2 * mc_s, dtype=int),
                            ]
                            ub_d_parts = [
                                -np.ones(mc_s, dtype=float),
                                np.ones(mc_s, dtype=float),
                            ]
                            n_ub_hom = mc_s
                            if comp_row_ri is not None:
                                nz_cr = np.nonzero(comp_row_ri)[0]
                                ub_r_parts.append(np.full(len(nz_cr) + 1, mc_s, dtype=int))
                                ub_c_parts.append(
                                    np.concatenate([nz_cr, np.array([2 * mc_s], dtype=int)])
                                )
                                ub_d_parts.append(
                                    np.concatenate([comp_row_ri[nz_cr], np.array([-comp_rhs_ri], dtype=float)])
                                )
                                n_ub_hom = mc_s + 1
                            a_ub_hom = csc_matrix(
                                (
                                    np.concatenate(ub_d_parts),
                                    (np.concatenate(ub_r_parts), np.concatenate(ub_c_parts)),
                                ),
                                shape=(n_ub_hom, 2 * mc_s + 1),
                            )
                            b_ub_hom = np.zeros(n_ub_hom, dtype=float)
                            bnds_hom = (
                                [
                                    (0.0, 0.0 if ub_ri_v[q] == 0.0 else None)
                                    for q in range(mc_s)
                                ]
                                + [(0.0, 1.0)] * mc_s
                                + [(1.0, 1e12)]
                            )
                            for _ in range(min(mc_s, 64)):
                                rem_idx = [q for q in range(mc_s) if q not in pos_set]
                                if not rem_idx:
                                    break
                                c_ri = np.zeros(2 * mc_s + 1, dtype=float)
                                for q in rem_idx:
                                    c_ri[mc_s + q] = -1.0
                                try:
                                    lp_ri = linprog(
                                        c_ri,
                                        A_ub=a_ub_hom,
                                        b_ub=b_ub_hom,
                                        A_eq=a_eq_hom,
                                        b_eq=b_eq_hom,
                                        bounds=bnds_hom,
                                        method="highs",
                                    )
                                except (RuntimeError, ValueError):
                                    break
                                if not (
                                    lp_ri is not None
                                    and lp_ri.success
                                    and lp_ri.x is not None
                                    and np.all(np.isfinite(lp_ri.x))
                                ):
                                    break
                                tau_ri = float(lp_ri.x[2 * mc_s])
                                if not (np.isfinite(tau_ri) and tau_ri >= 0.5):
                                    break
                                newly_pos = [
                                    q
                                    for q in rem_idx
                                    if float(lp_ri.x[mc_s + q]) > 1e-4
                                    or (float(lp_ri.x[q]) / tau_ri) > 1e-12
                                ]
                                if not newly_pos:
                                    break
                                pos_set.update(newly_pos)
                                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                                    v_step = (lp_ri.x[:mc_s] / tau_ri) * v_ri_guess
                                if np.all(np.isfinite(v_step)):
                                    v_hint_acc += np.maximum(v_step, 0.0)
                                    n_hint_acc += 1
                            if n_hint_acc > 0:
                                v_ri_hint = v_hint_acc / float(n_hint_acc)
                            if 1 <= len(pos_set) < mc_s:
                                ri_supp = sorted(pos_set)

                    def _solve_support_caratheodory(cand_cols: List[int]) -> None:
                        if best_loc_s == 0.0 or not cand_cols:
                            return
                        active_r_c = [
                            i for i in range(nf_s)
                            if any(a_int[i][q] != 0 for q in cand_cols)
                        ]
                        nr_c = len(active_r_c)
                        if nr_c == 0 or nr_c > 48:
                            return
                        n_cand = len(cand_cols)
                        if n_cand <= min(64, max(24, nr_c + 12)):
                            _solve_hnf_on_cols(cand_cols, v_ri_hint)
                            return
                        # Caratheodory sub-support reduction: find a basic
                        # feasible solution (<= nr_c positive cols), add columns
                        # that preserve row GCDs plus compact lattice batches,
                        # and solve those compact sub-cones with exact HNF+LLL+Babai.
                        if a_eq_ri is None or b_eq_ri is None:
                            if n_cand <= 64:
                                _solve_hnf_on_cols(cand_cols, v_ri_hint)
                            return
                        a_ub_bfs = (
                            comp_row_ri[cand_cols][np.newaxis, :]
                            if comp_row_ri is not None
                            else None
                        )
                        b_ub_bfs = (
                            np.array([comp_rhs_ri], dtype=float)
                            if comp_row_ri is not None
                            else None
                        )
                        bnds_bfs = [
                            (0.0, 0.0 if ub_ri_v[q] == 0.0 else None)
                            for q in cand_cols
                        ]
                        try:
                            lp_bfs = linprog(
                                np.ones(n_cand, dtype=float),
                                A_ub=a_ub_bfs,
                                b_ub=b_ub_bfs,
                                A_eq=a_eq_ri[:, cand_cols],
                                b_eq=b_eq_ri,
                                bounds=bnds_bfs,
                                method="highs",
                            )
                        except (RuntimeError, ValueError):
                            if n_cand <= 64:
                                _solve_hnf_on_cols(cand_cols, v_ri_hint)
                            return
                        if not (
                            lp_bfs.success
                            and lp_bfs.x is not None
                            and np.all(np.isfinite(lp_bfs.x))
                        ):
                            if n_cand <= 64:
                                _solve_hnf_on_cols(cand_cols, v_ri_hint)
                            return
                        bfs_cols = [
                            cand_cols[idx_c]
                            for idx_c in range(n_cand)
                            if float(lp_bfs.x[idx_c]) > 1e-12
                        ]
                        if not bfs_cols:
                            if n_cand <= 64:
                                _solve_hnf_on_cols(cand_cols, v_ri_hint)
                            return
                        bfs_set = set(bfs_cols)
                        rest_cols = [q for q in cand_cols if q not in bfs_set]
                        work_cols = list(bfs_cols)
                        work_set = set(work_cols)
                        # Greedily add columns that reduce per-row GCDs so the
                        # sub-cone shares the full matrix's integer lattice.
                        row_gcds = []
                        for i in active_r_c:
                            g_r = 0
                            for q in work_cols:
                                if a_int[i][q] != 0:
                                    g_r = _igcd(g_r, a_int[i][q])
                            row_gcds.append(g_r)
                        for q in rest_cols:
                            if len(work_cols) >= 64:
                                break
                            improves_g = False
                            for idx_r, i in enumerate(active_r_c):
                                av = a_int[i][q]
                                if av != 0:
                                    g_new = _igcd(row_gcds[idx_r], av)
                                    if g_new < row_gcds[idx_r] or row_gcds[idx_r] == 0:
                                        improves_g = True
                                        break
                            if improves_g:
                                work_cols.append(q)
                                work_set.add(q)
                                for idx_r, i in enumerate(active_r_c):
                                    if a_int[i][q] != 0:
                                        row_gcds[idx_r] = _igcd(row_gcds[idx_r], a_int[i][q])
                        target_1 = min(n_cand, 64, max(len(work_cols), nr_c + 8, 2 * nr_c))
                        for q in rest_cols:
                            if len(work_cols) >= target_1:
                                break
                            if q not in work_set:
                                work_cols.append(q)
                                work_set.add(q)
                        _solve_hnf_on_cols(work_cols, v_ri_hint)
                        if best_loc_s == 0.0:
                            return
                        # Expand with remaining uncovered columns in up to 3 windows
                        # of size <= 64 anchored on bfs_cols so sub-lattice prime
                        # congruences broken by late columns are still covered.
                        uncovered = [q for q in rest_cols if q not in work_set]
                        if len(work_cols) < min(n_cand, 64) and uncovered:
                            take_n = min(n_cand, 64) - len(work_cols)
                            work_cols.extend(uncovered[:take_n])
                            uncovered = uncovered[take_n:]
                            _solve_hnf_on_cols(work_cols, v_ri_hint)
                            if best_loc_s == 0.0:
                                return
                        cap_extra = max(0, 64 - len(bfs_cols))
                        if cap_extra > 0 and uncovered:
                            for batch_i in range(3):
                                chunk = uncovered[batch_i * cap_extra : (batch_i + 1) * cap_extra]
                                if not chunk:
                                    break
                                _solve_hnf_on_cols(list(bfs_cols) + chunk, v_ri_hint)
                                if best_loc_s == 0.0:
                                    return

                    if ri_supp is not None:
                        _solve_support_caratheodory(ri_supp)
                        if best_loc_s == 0.0:
                            return _scatter_red(best_loc_u)
                    _solve_support_caratheodory(list(range(mc_s)))
                    if best_loc_s == 0.0:
                        return _scatter_red(best_loc_u)

                return _scatter_red(best_loc_u)

            def _try_exact_components(cols_elig: List[int]) -> None:
                if best_s == 0.0 or not cols_elig:
                    return
                comps = _find_components(cols_elig)
                if not comps:
                    return
                u_comb = best_u.copy()
                any_changed = False
                for comp_r, comp_c in comps:
                    u_loc = _solve_exact_component(comp_r, comp_c)
                    if u_loc is not None:
                        u_comb[comp_c] = u_loc
                        any_changed = True
                if any_changed:
                    _consider(u_comb)

            active_pos = [
                j
                for j in range(m)
                if best_u[j] > 0.0 and np.any(a_f[:, j] != 0.0)
            ]
            active_zero = [
                j
                for j in range(m)
                if best_u[j] == 0.0 and np.any(a_f[:, j] != 0.0)
            ]
            ordered_all = active_pos + active_zero
            zero_slack_cols = [j for j in ordered_all if constraint_slack[j] == 0.0]
            if zero_slack_cols:
                _try_exact_components(zero_slack_cols)
            if (
                best_s > 0.0
                and len(ordered_all) > len(zero_slack_cols)
                and (complementarity_tol is None or complementarity_tol > 0.0)
            ):
                _try_exact_components(ordered_all)

            # Global small-dyadic cone MILP fallback per connected component when
            # local ULP refinement and exact 1-ray/sequential rational solvers
            # leave a residual (e.g. non-power-of-2 huge scales 1e50..1e300).
            if best_s > 0.0:
                milp_cols = (
                    zero_slack_cols
                    if (complementarity_tol is not None and complementarity_tol <= 0.0)
                    else ordered_all
                )
                comps_m = _find_components(milp_cols)
                if comps_m:
                    u_m_comb = best_u.copy()
                    any_m_changed = False
                    for orig_comp_r, orig_comp_c in comps_m:
                        dedup_m = _dedup_component(orig_comp_r, orig_comp_c)
                        if dedup_m is None:
                            continue
                        comp_r, comp_c = dedup_m
                        nf_c = len(comp_r)
                        mc_c = len(comp_c)
                        if not (1 <= nf_c <= 12 and 1 <= mc_c <= 24):
                            continue
                        a_c = a_f[np.ix_(comp_r, comp_c)]
                        g_c_vec = g_f[comp_r]
                        r_c_cur = _exact_linear_residual(
                            g_c_vec, a_f[np.ix_(comp_r, orig_comp_c)], best_u[orig_comp_c]
                        )
                        if np.all(np.isfinite(r_c_cur)) and float(np.max(np.abs(r_c_cur))) <= 0.0:
                            continue
                        g_peak = float(np.max(np.abs(g_c_vec)))
                        if not (np.isfinite(g_peak) and g_peak > 0.0):
                            continue
                        best_cm_s = (
                            float(np.max(np.abs(r_c_cur)))
                            if np.all(np.isfinite(r_c_cur))
                            else np.inf
                        )
                        best_cm_u: Optional[np.ndarray] = None
                        for shift_bits in (None, 0, -1, -2):
                            if best_cm_s == 0.0:
                                break
                            elig_q: List[int] = []
                            step_q: List[float] = []
                            for q_idx, j_col in enumerate(comp_c):
                                c_j = float(col_scale[j_col])
                                if not (np.isfinite(c_j) and c_j > 1e-300):
                                    continue
                                if shift_bits is None:
                                    st_j = 1.0
                                else:
                                    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                                        u_ref = max(float(best_u[j_col]), g_peak / c_j)
                                    if not (np.isfinite(u_ref) and u_ref > 0.0):
                                        continue
                                    _, exp_j = np.frexp(u_ref)
                                    exp_s = min(1023, max(-1022, int(exp_j) + shift_bits))
                                    st_j = float(np.ldexp(1.0, exp_s))
                                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                    a_col_st = a_c[:, q_idx] * st_j
                                if np.isfinite(st_j) and st_j > 0.0 and np.all(np.isfinite(a_col_st)):
                                    elig_q.append(q_idx)
                                    step_q.append(st_j)
                            if not elig_q:
                                continue
                            elig_arr = np.asarray(elig_q, dtype=int)
                            st_vec = np.asarray(step_q, dtype=float)
                            k_e = int(elig_arr.size)
                            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                a_st = a_c[:, elig_arr] * st_vec[np.newaxis, :]
                            if not np.all(np.isfinite(a_st)):
                                continue
                            n_v = k_e + 2 * nf_c
                            c_g = np.zeros(n_v, dtype=float)
                            c_g[:k_e] = 1e-5
                            int_g = np.zeros(n_v, dtype=int)
                            int_g[:k_e] = 1
                            lb_g = np.zeros(n_v, dtype=float)
                            ub_g = np.full(n_v, np.inf, dtype=float)
                            ub_g[:k_e] = 64.0
                            rsc_g = np.maximum(np.abs(g_c_vec), np.max(np.abs(a_st), axis=1))
                            rsc_g = np.where(rsc_g > 1e-300, rsc_g, 1.0)
                            rsc_g_peak = float(np.max(rsc_g))
                            r_g: List[int] = []
                            c_gi: List[int] = []
                            v_g: List[float] = []
                            clb_g: List[float] = []
                            cub_g: List[float] = []
                            rid_g = 0
                            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                                for i in range(nf_c):
                                    rsc_i = float(rsc_g[i])
                                    for q in range(k_e):
                                        vq = float(a_st[i, q] / rsc_i)
                                        if vq != 0.0:
                                            r_g.append(rid_g)
                                            c_gi.append(q)
                                            v_g.append(vq)
                                    r_g.append(rid_g)
                                    c_gi.append(k_e + i)
                                    v_g.append(-1.0)
                                    r_g.append(rid_g)
                                    c_gi.append(k_e + nf_c + i)
                                    v_g.append(1.0)
                                    rhs_i = float(-g_c_vec[i] / rsc_i)
                                    clb_g.append(rhs_i)
                                    cub_g.append(rhs_i)
                                    w_i = rsc_i / rsc_g_peak if rsc_g_peak > 0.0 else 1.0
                                    c_g[k_e + i] = w_i
                                    c_g[k_e + nf_c + i] = w_i
                                    rid_g += 1
                            comp_sl = np.array([constraint_slack[comp_c[q]] for q in elig_q], dtype=float)
                            if complementarity_tol is not None and np.any(comp_sl > 0.0):
                                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                    s_eg = comp_sl * st_vec
                                if np.all(np.isfinite(s_eg)):
                                    c_sc_g = max(
                                        abs(float(complementarity_tol)),
                                        _finite_vec_mag(s_eg),
                                        1e-300,
                                    )
                                else:
                                    c_sc_g = np.inf
                                if np.isfinite(c_sc_g):
                                    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                                        for q in range(k_e):
                                            if s_eg[q] != 0.0:
                                                r_g.append(rid_g)
                                                c_gi.append(q)
                                                v_g.append(float(s_eg[q] / c_sc_g))
                                        clb_g.append(-np.inf)
                                        cub_g.append(float(complementarity_tol) / c_sc_g)
                                    rid_g += 1
                            if (
                                np.all(np.isfinite(v_g))
                                and np.all(np.isfinite(cub_g))
                                and not np.any(np.isnan(clb_g))
                                and np.all(np.isfinite(c_g))
                            ):
                                try:
                                    g_res = milp(
                                        c=c_g,
                                        integrality=int_g,
                                        bounds=Bounds(lb_g, ub_g),
                                        constraints=LinearConstraint(
                                            csc_matrix((v_g, (r_g, c_gi)), shape=(rid_g, n_v)),
                                            clb_g,
                                            cub_g,
                                        ),
                                        options={"time_limit": 0.1, "mip_rel_gap": 1e-11},
                                    )
                                except (RuntimeError, ValueError):
                                    g_res = None
                                if g_res is not None and g_res.success and g_res.x is not None:
                                    k_g_sol = np.maximum(0, np.round(g_res.x[:k_e]).astype(int))
                                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                        u_vals = k_g_sol.astype(float) * st_vec
                                    if np.all(np.isfinite(u_vals)):
                                        u_cand_c = np.zeros(mc_c, dtype=float)
                                        u_cand_c[elig_arr] = u_vals
                                        r_cand_c = _exact_linear_residual(g_c_vec, a_c, u_cand_c)
                                        if np.all(np.isfinite(r_cand_c)):
                                            sc_cand = float(np.max(np.abs(r_cand_c)))
                                            if sc_cand < best_cm_s:
                                                best_cm_s = sc_cand
                                                best_cm_u = u_cand_c
                        if best_cm_u is not None:
                            u_m_comb[orig_comp_c] = 0.0
                            u_m_comb[comp_c] = best_cm_u
                            any_m_changed = True
                    if any_m_changed:
                        _consider(u_m_comb)
    return best_u


def _enumerate_feasible_clip_patterns(
    lo_diff: np.ndarray,
    hi_diff: np.ndarray,
    stationarity_tol: Optional[float],
    *,
    lo_cost_diff: Optional[np.ndarray] = None,
    hi_cost_diff: Optional[np.ndarray] = None,
    cost_tol: Optional[float] = None,
    max_patterns: int = 64,
) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    """Enumerate every near-bound clipping pattern within the L2 stationarity cap.

    Returns a list of ``(clip_hi, clip_lo)`` boolean masks sorted by ascending
    clipped-coordinate squared cost when at most ``max_patterns`` feasible
    patterns exist, or ``None`` if the feasible count exceeds ``max_patterns``.
    """
    n = lo_diff.size
    if n == 0 or np.any(lo_diff > 0.0) or np.any(hi_diff < 0.0):
        return None
    has_near_hi = np.isfinite(hi_diff) & (hi_diff > 0.0)
    has_near_lo = np.isfinite(lo_diff) & (lo_diff < 0.0)
    if not (np.any(has_near_hi) or np.any(has_near_lo)):
        return []

    lo_c = lo_diff if lo_cost_diff is None else lo_cost_diff
    hi_c = hi_diff if hi_cost_diff is None else hi_cost_diff
    tol_c = stationarity_tol if cost_tol is None else cost_tol

    scaled_coords: List[Tuple[int, List[Tuple[int, float]]]] = []
    if tol_c is None:
        total_count = 1
        raw_coords: List[Tuple[int, List[Tuple[int, float]]]] = []
        raw_diffs: List[float] = []
        for i in range(n):
            opts_raw: List[Tuple[int, float]] = []
            if has_near_hi[i]:
                d_hi = float(hi_c[i])
                opts_raw.append((1, d_hi))
                raw_diffs.append(d_hi)
            if has_near_lo[i]:
                d_lo = float(-lo_c[i])
                opts_raw.append((-1, d_lo))
                raw_diffs.append(d_lo)
            if opts_raw:
                total_count *= 1 + len(opts_raw)
                if total_count > max_patterns:
                    return None
                raw_coords.append((i, opts_raw))
        scale_c = max(raw_diffs) if raw_diffs else 1.0
        if not np.isfinite(scale_c) or scale_c <= 0.0:
            scale_c = 1.0
        for i, opts_raw in raw_coords:
            opts_s = sorted(
                ((sgn, (d / scale_c) ** 2) for sgn, d in opts_raw),
                key=lambda item: item[1],
            )
            scaled_coords.append((i, opts_s))
        cap = np.inf
    elif tol_c == 0.0:
        return [(np.zeros(n, dtype=bool), np.zeros(n, dtype=bool))]
    else:
        tol_f = float(tol_c)
        single_count = 0
        for i in range(n):
            opts_s: List[Tuple[int, float]] = []
            if has_near_hi[i]:
                with np.errstate(over="ignore"):
                    ratio = float(hi_c[i]) / tol_f
                if np.isfinite(ratio) and ratio <= 1.0 + 1e-12:
                    opts_s.append((1, ratio * ratio))
            if has_near_lo[i]:
                with np.errstate(over="ignore"):
                    ratio = float(-lo_c[i]) / tol_f
                if np.isfinite(ratio) and ratio <= 1.0 + 1e-12:
                    opts_s.append((-1, ratio * ratio))
            if opts_s:
                opts_s.sort(key=lambda item: item[1])
                single_count += len(opts_s)
                if 1 + single_count > max_patterns:
                    return None
                scaled_coords.append((i, opts_s))
        cap = 1.0 + 1e-9

    scaled_coords.sort(key=lambda item: item[1][0][1])
    k_coords = len(scaled_coords)
    min_costs = [item[1][0][1] for item in scaled_coords]
    if (
        np.isfinite(cap)
        and k_coords >= 7
        and 128 > max_patterns
        and sum(min_costs[:7]) <= cap
    ):
        return None

    found: List[Tuple[float, Tuple[Tuple[int, int], ...]]] = []
    stack: List[Tuple[int, float, Tuple[Tuple[int, int], ...]]] = [(0, 0.0, ())]
    while stack:
        idx, cur_cost, chosen = stack.pop()
        if idx >= k_coords or cur_cost + min_costs[idx] > cap:
            found.append((cur_cost, chosen))
            if len(found) > max_patterns:
                return None
            continue
        coord_i, opts_s = scaled_coords[idx]
        stack.append((idx + 1, cur_cost, chosen))
        for sgn, opt_cost in reversed(opts_s):
            nxt_cost = cur_cost + opt_cost
            if nxt_cost <= cap:
                stack.append((idx + 1, nxt_cost, chosen + ((coord_i, sgn),)))

    found.sort(key=lambda item: (item[0], len(item[1])))
    patterns: List[Tuple[np.ndarray, np.ndarray]] = []
    for _, chosen in found:
        c_hi = np.zeros(n, dtype=bool)
        c_lo = np.zeros(n, dtype=bool)
        for coord_i, sgn in chosen:
            if sgn > 0:
                c_hi[coord_i] = True
            else:
                c_lo[coord_i] = True
        patterns.append((c_hi, c_lo))
    return patterns


def _polish_clip_pattern(
    grad: np.ndarray,
    active_constraint_matrix: np.ndarray,
    constraint_slack: np.ndarray,
    lo_diff: np.ndarray,
    hi_diff: np.ndarray,
    clip_hi: np.ndarray,
    clip_lo: np.ndarray,
    u_seed: np.ndarray,
    r_scale: float,
    complementarity_tol: Optional[float],
    lo_raw: Optional[np.ndarray] = None,
    hi_raw: Optional[np.ndarray] = None,
    residual_scale: float = 1.0,
    preserve_stationarity: bool = False,
) -> List[np.ndarray]:
    """Polish multipliers to machine precision for a fixed clipping pattern."""
    _n, m = active_constraint_matrix.shape
    u_seed_clean = np.where(
        np.isfinite(u_seed), np.maximum(0.0, np.asarray(u_seed, dtype=float)), 0.0
    )
    exact_hi = np.isfinite(hi_diff) & (hi_diff == 0.0)
    exact_lo = np.isfinite(lo_diff) & (lo_diff == 0.0)
    exact_both = exact_hi & exact_lo
    free_rows = ~(clip_hi | clip_lo | exact_hi | exact_lo)
    hi_con = (clip_hi | exact_hi) & ~exact_both
    lo_con = (clip_lo | exact_lo) & ~exact_both
    col_scale = _finite_col_scales(active_constraint_matrix)
    g_norm = _finite_vec_mag(grad)

    def _pattern_feasibility_lp() -> Tuple[Optional[np.ndarray], bool]:
        if not (np.any(hi_con) or np.any(lo_con)):
            return np.zeros(m, dtype=float), False
        with np.errstate(over="ignore", divide="ignore"):
            v_lp_scale = max(g_norm, r_scale, 1e-300) / col_scale
        if not (np.all(np.isfinite(v_lp_scale)) and np.all(v_lp_scale > 0.0)):
            return None, False
        ub_rows: List[np.ndarray] = []
        ub_rhs: List[float] = []
        for idx in np.flatnonzero(hi_con):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                a_v = -active_constraint_matrix[idx] * v_lp_scale
                rhs_v = float(grad[idx]) - float(hi_diff[idx])
            if not (np.all(np.isfinite(a_v)) and np.isfinite(rhs_v)):
                return None, False
            row_sc = max(_finite_vec_mag(a_v), abs(rhs_v), 1e-300)
            if not np.isfinite(row_sc):
                return None, False
            ub_rows.append(a_v / row_sc)
            ub_rhs.append(rhs_v / row_sc)
        for idx in np.flatnonzero(lo_con):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                a_v = active_constraint_matrix[idx] * v_lp_scale
                rhs_v = float(lo_diff[idx]) - float(grad[idx])
            if not (np.all(np.isfinite(a_v)) and np.isfinite(rhs_v)):
                return None, False
            row_sc = max(_finite_vec_mag(a_v), abs(rhs_v), 1e-300)
            if not np.isfinite(row_sc):
                return None, False
            ub_rows.append(a_v / row_sc)
            ub_rhs.append(rhs_v / row_sc)
        lp_bounds: List[Tuple[float, Optional[float]]] = []
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            s_lp_v = constraint_slack * v_lp_scale
        if not np.all(np.isfinite(s_lp_v)):
            return None, False
        if complementarity_tol is not None:
            for j in range(m):
                if constraint_slack[j] > 0.0:
                    with np.errstate(over="ignore", divide="ignore"):
                        hi_j = (complementarity_tol / constraint_slack[j]) / v_lp_scale[j]
                    lp_bounds.append((0.0, float(hi_j) if np.isfinite(hi_j) else None))
                else:
                    lp_bounds.append((0.0, None))
            if np.any(constraint_slack > 0.0):
                row_sc = max(_finite_vec_mag(s_lp_v), float(complementarity_tol), 1e-300)
                if np.isfinite(row_sc):
                    ub_rows.append(s_lp_v / row_sc)
                    ub_rhs.append(float(complementarity_tol) / row_sc)
        else:
            lp_bounds = [(0.0, None)] * m
        s_max = float(np.max(s_lp_v)) if s_lp_v.size else 0.0
        lp_cost = (
            s_lp_v / s_max
            if (s_max > 0.0 and np.isfinite(s_max))
            else np.zeros(m, dtype=float)
        )
        a_ub = np.vstack(ub_rows)
        b_ub = np.asarray(ub_rhs, dtype=float)
        if not (np.all(np.isfinite(a_ub)) and np.all(np.isfinite(b_ub))):
            return None, False
        try:
            lp_res = linprog(
                lp_cost, A_ub=a_ub, b_ub=b_ub, bounds=lp_bounds, method="highs"
            )
        except (RuntimeError, ValueError):
            return None, False
        if lp_res.success and lp_res.x is not None and np.all(np.isfinite(lp_res.x)):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                u_lp = np.maximum(0.0, np.asarray(lp_res.x, dtype=float) * v_lp_scale)
            if np.all(np.isfinite(u_lp)):
                return u_lp, False
        if getattr(lp_res, "status", None) == 2:
            try:
                lp_rel = linprog(
                    lp_cost,
                    A_ub=a_ub,
                    b_ub=b_ub + 1e-7,
                    bounds=lp_bounds,
                    method="highs",
                )
            except (RuntimeError, ValueError):
                return None, False
            if getattr(lp_rel, "status", None) == 2:
                return None, True
            if lp_rel.success and lp_rel.x is not None and np.all(np.isfinite(lp_rel.x)):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    u_rel = np.maximum(
                        0.0, np.asarray(lp_rel.x, dtype=float) * v_lp_scale
                    )
                if np.all(np.isfinite(u_rel)):
                    return u_rel, False
        return None, False

    if not np.any(free_rows):
        if not (np.any(hi_con) or np.any(lo_con)):
            return [np.zeros(m, dtype=float)]
        u_feas, _ = _pattern_feasibility_lp()
        return [] if u_feas is None else [u_feas]

    a_f = active_constraint_matrix[free_rows]
    g_f = grad[free_rows]
    f_col_raw = _safe_col_norms(a_f)
    f_col_peaks = np.max(np.abs(a_f), axis=0)
    f_col_use = np.where(np.isfinite(f_col_raw), f_col_raw, f_col_peaks)
    f_col_scale = np.where(
        np.isfinite(f_col_use) & (f_col_use > 1e-300), f_col_use, col_scale
    )
    cands: List[np.ndarray] = []

    def _pattern_eval(u_vec: np.ndarray) -> Tuple[bool, float, float]:
        r_full = _exact_linear_residual(grad, active_constraint_matrix, u_vec)
        f_res = _safe_l2_norm(r_full[free_rows])
        viol = 0.0
        if np.any(hi_con):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                hi_gap = hi_diff[hi_con] - r_full[hi_con]
            viol = max(viol, float(np.max(np.maximum(0.0, hi_gap))))
        if np.any(lo_con):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                lo_gap = r_full[lo_con] - lo_diff[lo_con]
            viol = max(viol, float(np.max(np.maximum(0.0, lo_gap))))
        comp_v = _exact_dot(constraint_slack, u_vec, 0.0)
        comp_ok = complementarity_tol is None or comp_v <= complementarity_tol
        return (viol == 0.0 and comp_ok), viol, f_res

    # 1) Direct QR/SVD least squares on interior rows conditioned on a_f
    # (both unweighted physical L2 and Ruiz-equilibrated for row anisotropy).
    b_f = -g_f
    b_norm = _finite_vec_mag(b_f)
    u_ls: Optional[np.ndarray] = None

    def _solve_lsq_candidate(
        a_sys: np.ndarray, b_sys: np.ndarray, c_div: np.ndarray, b_div: float
    ) -> Optional[np.ndarray]:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            v_f_scale = b_div / c_div
        if not (np.all(np.isfinite(v_f_scale)) and np.all(v_f_scale > 0.0)):
            return None
        ub_v = np.full(m, np.inf, dtype=float)
        if complementarity_tol is not None:
            pos_s = constraint_slack > 0.0
            with np.errstate(over="ignore", divide="ignore"):
                ub_v[pos_s] = (
                    complementarity_tol / constraint_slack[pos_s]
                ) / v_f_scale[pos_s]
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                ls = lsq_linear(
                    a_sys,
                    b_sys,
                    bounds=(np.zeros(m, dtype=float), ub_v),
                )
            if ls.x is not None and np.all(np.isfinite(ls.x)):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    u_try = np.maximum(
                        0.0, np.asarray(ls.x, dtype=float) * v_f_scale
                    )
                if np.all(np.isfinite(u_try)):
                    return u_try
        except (RuntimeError, ValueError):
            pass
        return None

    if b_norm > 1e-300:
        u_ls = _solve_lsq_candidate(
            a_f / f_col_scale[np.newaxis, :],
            b_f / b_norm,
            f_col_scale,
            b_norm,
        )
        if u_ls is not None:
            cands.append(u_ls)
    else:
        u_ls = np.zeros(m, dtype=float)
        cands.append(u_ls)

    skip_qp = False
    if u_ls is not None:
        ls_feas, _ls_viol, ls_fres = _pattern_eval(u_ls)
        if ls_feas and ls_fres <= 1e-6 * max(r_scale, 1e-300):
            skip_qp = True

    if not skip_qp and a_f.shape[0] > 1:
        nz_f = np.max(np.abs(a_f), axis=1) > 0.0
        if np.any(nz_f):
            a_feq, r_fsc, c_fsc = _ruiz_equilibrate(a_f[nz_f])
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                b_feq = b_f[nz_f] / r_fsc
            if np.all(np.isfinite(b_feq)):
                b_feq_mag = _finite_vec_mag(b_feq)
                if b_feq_mag > 1e-300:
                    u_ls_eq = _solve_lsq_candidate(
                        a_feq, b_feq / b_feq_mag, c_fsc, b_feq_mag
                    )
                    if u_ls_eq is not None:
                        cands.append(u_ls_eq)
                        eq_feas, eq_viol, eq_fres = _pattern_eval(u_ls_eq)
                        if u_ls is None:
                            u_ls = u_ls_eq
                        else:
                            cur_feas, cur_viol, cur_fres = _pattern_eval(u_ls)
                            if (0 if eq_feas else 1, eq_viol, eq_fres) < (
                                0 if cur_feas else 1,
                                cur_viol,
                                cur_fres,
                            ):
                                u_ls = u_ls_eq
                        if eq_feas and eq_fres <= 1e-6 * max(r_scale, 1e-300):
                            skip_qp = True

    # 2) Unit-conditioned residual-shift convex QP honoring all pattern clipping
    # inequalities and the complementarity budget.
    if not skip_qp:
        seeds_pool: List[np.ndarray] = [u_seed_clean]
        if u_ls is not None:
            seeds_pool.append(u_ls)
        proved_infeasible = False
        if np.any(hi_con) or np.any(lo_con):
            any_seed_feas = any(_pattern_eval(s_u)[0] for s_u in seeds_pool)
            if not any_seed_feas:
                u_feas, proved_infeasible = _pattern_feasibility_lp()
                if u_feas is not None:
                    cands.append(u_feas)
                    seeds_pool.append(u_feas)

        if not proved_infeasible:
            best_anchor = seeds_pool[0]
            best_key = None
            for s_u in seeds_pool:
                s_feas, s_viol, s_fres = _pattern_eval(s_u)
                key = (0 if s_feas else 1, s_viol, s_fres)
                if best_key is None or key < best_key:
                    best_key = key
                    best_anchor = s_u

            def _run_pattern_qp(
                u_anchor: np.ndarray, *, equilibrate: bool = False
            ) -> Optional[np.ndarray]:
                r0 = _exact_linear_residual(g_f, a_f, u_anchor)
                r0_norm = _finite_vec_mag(r0)
                viol_scale = 0.0
                hi_rems: List[Tuple[int, float]] = []
                for idx in np.flatnonzero(hi_con):
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        rem_i = float(
                            _exact_dot(
                                active_constraint_matrix[idx],
                                u_anchor,
                                float(grad[idx]),
                            )
                            - float(hi_diff[idx])
                        )
                    if not np.isfinite(rem_i):
                        return None
                    hi_rems.append((int(idx), rem_i))
                    if rem_i < 0.0:
                        viol_scale = max(viol_scale, -rem_i)
                lo_rems: List[Tuple[int, float]] = []
                for idx in np.flatnonzero(lo_con):
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        rem_i = float(
                            float(lo_diff[idx])
                            - _exact_dot(
                                active_constraint_matrix[idx],
                                u_anchor,
                                float(grad[idx]),
                            )
                        )
                    if not np.isfinite(rem_i):
                        return None
                    lo_rems.append((int(idx), rem_i))
                    if rem_i < 0.0:
                        viol_scale = max(viol_scale, -rem_i)
                if equilibrate:
                    nz_q = np.max(np.abs(a_f), axis=1) > 0.0
                    if not np.any(nz_q):
                        return None
                    a_qeq, r_qsc, c_qsc = _ruiz_equilibrate(a_f[nz_q])
                    with np.errstate(
                        over="ignore", divide="ignore", invalid="ignore"
                    ):
                        r0_qeq = r0[nz_q] / r_qsc
                    if not np.all(np.isfinite(r0_qeq)):
                        return None
                    r0_qmag = _finite_vec_mag(r0_qeq)
                    f_qscale = max(r0_qmag, 1e-12)
                    with np.errstate(over="ignore", divide="ignore"):
                        du_scale = f_qscale / c_qsc
                    if not (
                        np.all(np.isfinite(du_scale))
                        and np.all(du_scale > 0.0)
                    ):
                        return None
                    a_d = a_qeq
                    r0_d = r0_qeq / f_qscale
                else:
                    f_scale = max(r0_norm, viol_scale, r_scale, 1e-300)
                    c_base = col_scale if viol_scale > 0.0 else f_col_scale
                    with np.errstate(over="ignore", divide="ignore"):
                        du_scale = f_scale / c_base
                    if not (
                        np.all(np.isfinite(du_scale))
                        and np.all(du_scale > 0.0)
                    ):
                        return None
                    with np.errstate(
                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                    ):
                        a_d = (a_f * du_scale[np.newaxis, :]) / f_scale
                        r0_d = r0 / f_scale
                if not (np.all(np.isfinite(a_d)) and np.all(np.isfinite(r0_d))):
                    return None

                def _obj(d_vec: np.ndarray) -> Tuple[float, np.ndarray]:
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        res_v = r0_d + a_d @ d_vec
                        return 0.5 * float(np.dot(res_v, res_v)), a_d.T @ res_v

                def _safe_dot_ineq(d_vec: np.ndarray, coeff: np.ndarray, rhs: float, sign: float) -> float:
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        return rhs + sign * float(np.dot(coeff, d_vec))

                cons = []
                if complementarity_tol is not None and np.any(constraint_slack > 0.0):
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        s_d = constraint_slack * du_scale
                    if not np.all(np.isfinite(s_d)):
                        return None
                    s_rem = complementarity_tol - _exact_dot(
                        constraint_slack, u_anchor, 0.0
                    )
                    c_sc = max(_finite_vec_mag(s_d), abs(s_rem), 1e-300)
                    cons.append(
                        {
                            "type": "ineq",
                            "fun": lambda d_vec, sd=s_d / c_sc, rem=s_rem / c_sc: _safe_dot_ineq(
                                d_vec, sd, rem, -1.0
                            ),
                            "jac": lambda _d, sd=s_d / c_sc: -sd,
                        }
                    )
                for idx, rem_i in hi_rems:
                    row_i = active_constraint_matrix[idx]
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        a_row_d = row_i * du_scale
                    if not np.all(np.isfinite(a_row_d)):
                        return None
                    sc_i = max(_finite_vec_mag(a_row_d), abs(rem_i), 1e-300)
                    cons.append(
                        {
                            "type": "ineq",
                            "fun": lambda d_vec, ad=a_row_d / sc_i, rm=rem_i / sc_i: _safe_dot_ineq(
                                d_vec, ad, rm, 1.0
                            ),
                            "jac": lambda _d, ad=a_row_d / sc_i: ad,
                        }
                    )
                for idx, rem_i in lo_rems:
                    row_i = active_constraint_matrix[idx]
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        a_row_d = -row_i * du_scale
                    if not np.all(np.isfinite(a_row_d)):
                        return None
                    sc_i = max(_finite_vec_mag(a_row_d), abs(rem_i), 1e-300)
                    cons.append(
                        {
                            "type": "ineq",
                            "fun": lambda d_vec, ad=a_row_d / sc_i, rm=rem_i / sc_i: _safe_dot_ineq(
                                d_vec, ad, rm, 1.0
                            ),
                            "jac": lambda _d, ad=a_row_d / sc_i: ad,
                        }
                    )
                bounds_d = []
                for j in range(m):
                    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                        lo_j_f = float(-u_anchor[j] / du_scale[j])
                    lo_j: Optional[float] = lo_j_f if np.isfinite(lo_j_f) else None
                    if complementarity_tol is not None and constraint_slack[j] > 0.0:
                        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                            hi_j = float(
                                (complementarity_tol / constraint_slack[j] - u_anchor[j])
                                / du_scale[j]
                            )
                        if not np.isfinite(hi_j):
                            hi_j = None
                        elif lo_j is not None and hi_j < lo_j:
                            hi_j = lo_j
                    else:
                        hi_j = None
                    bounds_d.append((lo_j, hi_j))
                try:
                    qp_res = minimize(
                        _obj,
                        np.zeros(m, dtype=float),
                        jac=True,
                        bounds=bounds_d,
                        constraints=cons,
                        method="SLSQP",
                        options={"maxiter": 200, "ftol": 1e-15},
                    )
                    if qp_res.x is not None and np.all(np.isfinite(qp_res.x)):
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            u_qp = np.maximum(
                                0.0,
                                u_anchor + np.asarray(qp_res.x, dtype=float) * du_scale,
                            )
                        if np.all(np.isfinite(u_qp)):
                            return u_qp
                except (RuntimeError, ValueError):
                    pass
                return None

            cur_anchor = best_anchor
            prev_fres = _safe_l2_norm(_exact_linear_residual(g_f, a_f, cur_anchor))
            qp_hit_tol = False
            for _ in range(3):
                u_qp = _run_pattern_qp(cur_anchor)
                if u_qp is None:
                    break
                cands.append(u_qp)
                qp_feas, _qp_viol, qp_fres = _pattern_eval(u_qp)
                if qp_feas and qp_fres <= 1e-6 * max(r_scale, 1e-300):
                    qp_hit_tol = True
                    break
                if qp_feas and qp_fres < 0.5 * prev_fres:
                    cur_anchor = u_qp
                    prev_fres = qp_fres
                else:
                    break
            if not qp_hit_tol and a_f.shape[0] > 1:
                row_peaks_f = np.max(np.abs(a_f), axis=1)
                pos_rp = row_peaks_f[row_peaks_f > 0.0]
                if pos_rp.size > 1 and float(np.max(pos_rp)) > 1e2 * float(
                    np.min(pos_rp)
                ):
                    eq_anchor = cur_anchor
                    eq_prev = prev_fres
                    for _ in range(2):
                        u_qpe = _run_pattern_qp(eq_anchor, equilibrate=True)
                        if u_qpe is None:
                            break
                        cands.append(u_qpe)
                        qpe_feas, _qpe_viol, qpe_fres = _pattern_eval(u_qpe)
                        if qpe_feas and qpe_fres <= 1e-6 * max(r_scale, 1e-300):
                            break
                        if qpe_feas and qpe_fres < 0.5 * eq_prev:
                            eq_anchor = u_qpe
                            eq_prev = qpe_fres
                        else:
                            break

    refined: List[np.ndarray] = []
    lo_score = lo_diff if lo_raw is None else lo_raw
    hi_score = hi_diff if hi_raw is None else hi_raw
    for u_item in [u_seed_clean] + cands:
        refined.append(
            _iterative_refine_free_rows(
                grad,
                active_constraint_matrix,
                constraint_slack,
                lo_score,
                hi_score,
                free_rows,
                u_item,
                complementarity_tol,
                residual_scale=residual_scale,
                preserve_stationarity=preserve_stationarity,
            )
        )
    cands.extend(refined)
    return cands


def _milp_bound_projected_candidates(
    grad: np.ndarray,
    active_constraint_matrix: np.ndarray,
    constraint_slack: np.ndarray,
    lo_diff: np.ndarray,
    hi_diff: np.ndarray,
    stationarity_tol: Optional[float],
    complementarity_tol: Optional[float],
    lo_raw: Optional[np.ndarray] = None,
    hi_raw: Optional[np.ndarray] = None,
    residual_scale: float = 1.0,
    stationarity_tol_scaled: Optional[float] = None,
    u_anchor: Optional[np.ndarray] = None,
    certify_fn: Optional[
        Callable[[np.ndarray, np.ndarray, np.ndarray], bool]
    ] = None,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Solve exact row-scaled HiGHS MILPs for bound-projected KKT multipliers.

    Models ``clip(grad + A u, lo_diff, hi_diff)`` with binary clipping indicators
    on every finite near-bound coordinate and a 10-tangent L2-squared epigraph on
    interior residuals, subject to ``u >= 0`` and ``slack @ u <= complementarity_tol``.
    When ``u_anchor`` is supplied, shifts variables to ``u = u_anchor + delta_u``
    around the exact integer-mantissa anchor residual to eliminate high-scale
    cancellation. Returns ``(u, clip_hi_mask, clip_lo_mask)`` tuples for
    pattern-conditioned machine-precision polishing.
    """
    n, m = active_constraint_matrix.shape
    if n == 0 or m == 0:
        return []
    if np.any(lo_diff > 0.0) or np.any(hi_diff < 0.0):
        return []
    has_near_hi = np.isfinite(hi_diff) & (hi_diff > 0.0)
    has_near_lo = np.isfinite(lo_diff) & (lo_diff < 0.0)
    if not (np.any(has_near_hi) or np.any(has_near_lo)):
        return []

    fin_b = np.concatenate([hi_diff[has_near_hi], -lo_diff[has_near_lo]])
    if stationarity_tol is not None and stationarity_tol > 0.0:
        r_scale = float(stationarity_tol)
    elif fin_b.size > 0:
        sorted_b = np.sort(fin_b)
        mid = sorted_b.size // 2
        if sorted_b.size % 2 == 1:
            r_scale = float(sorted_b[mid])
        else:
            a_mid = float(sorted_b[mid - 1])
            b_mid = float(sorted_b[mid])
            r_scale = a_mid + 0.5 * (b_mid - a_mid)
    else:
        g_norm_tmp = _finite_vec_mag(grad)
        r_scale = g_norm_tmp if g_norm_tmp > 1e-300 else 1.0
    r_scale = max(r_scale, 1e-300)

    with np.errstate(over="ignore"):
        lo_s = lo_diff / r_scale
        hi_s = hi_diff / r_scale
    col_scale = _finite_col_scales(active_constraint_matrix)

    shifted = u_anchor is not None
    if shifted:
        u_anc = np.maximum(0.0, np.asarray(u_anchor, dtype=float).reshape(-1))
        r_base = _exact_linear_residual(grad, active_constraint_matrix, u_anc)
        if not np.all(np.isfinite(r_base)):
            return []
        r_clip_norm = _finite_vec_mag(np.clip(r_base, lo_diff, hi_diff))
        u_mag = max(r_clip_norm, r_scale)
        comp_anchor = _exact_dot(constraint_slack, u_anc, 0.0)
    else:
        u_anc = None
        r_base = grad
        g_norm = _finite_vec_mag(grad)
        u_mag = max(g_norm, r_scale)
        comp_anchor = 0.0

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        v_scale = u_mag / col_scale
    if not (np.all(np.isfinite(v_scale)) and np.all(v_scale > 0.0)):
        return []
    with np.errstate(over="ignore", invalid="ignore"):
        a_phys_v = active_constraint_matrix * v_scale[np.newaxis, :]
    if not np.all(np.isfinite(a_phys_v)):
        return []
    row_s = np.maximum(
        np.maximum(np.abs(r_base), np.max(np.abs(a_phys_v), axis=1)),
        r_scale,
    )
    row_s_tight = np.maximum(r_scale, row_s * 1e-6)
    with np.errstate(over="ignore", invalid="ignore"):
        slack_s = constraint_slack * v_scale
    tangent_pts = (0.125, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 32.0, 128.0)
    n_u_vars = 2 * m if shifted else m

    def _solve_once(
        big_m: float,
        row_s_eq: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], bool]:
        idx_cur = n_u_vars
        z_pos_idx = np.full(n, -1, dtype=int)
        z_neg_idx = np.full(n, -1, dtype=int)
        sq_idx = np.full(n, -1, dtype=int)
        p_idx = np.full(n, -1, dtype=int)
        q_idx = np.full(n, -1, dtype=int)
        y_hi_idx = np.full(n, -1, dtype=int)
        y_lo_idx = np.full(n, -1, dtype=int)
        for i in range(n):
            hi_fin = bool(np.isfinite(hi_s[i]))
            lo_fin = bool(np.isfinite(lo_s[i]))
            if hi_fin and lo_fin and hi_s[i] <= 0.0 and lo_s[i] >= 0.0:
                continue
            z_pos_idx[i] = idx_cur
            idx_cur += 1
            z_neg_idx[i] = idx_cur
            idx_cur += 1
            sq_idx[i] = idx_cur
            idx_cur += 1
            if hi_fin:
                if hi_s[i] <= 0.0:
                    p_idx[i] = idx_cur
                    idx_cur += 1
                elif (
                    stationarity_tol is None
                    or hi_diff[i] <= stationarity_tol * (1.0 + 1e-12)
                ):
                    p_idx[i] = idx_cur
                    idx_cur += 1
                    y_hi_idx[i] = idx_cur
                    idx_cur += 1
            if lo_fin:
                if lo_s[i] >= 0.0:
                    q_idx[i] = idx_cur
                    idx_cur += 1
                elif (
                    stationarity_tol is None
                    or -lo_diff[i] <= stationarity_tol * (1.0 + 1e-12)
                ):
                    q_idx[i] = idx_cur
                    idx_cur += 1
                    y_lo_idx[i] = idx_cur
                    idx_cur += 1
        n_vars = idx_cur

        lb = np.zeros(n_vars, dtype=float)
        ub = np.full(n_vars, np.inf, dtype=float)
        integrality = np.zeros(n_vars, dtype=int)
        c_obj = np.zeros(n_vars, dtype=float)

        if u_anc is not None:
            for j in range(m):
                with np.errstate(over="ignore", divide="ignore"):
                    neg_cap = float(u_anc[j] / v_scale[j])
                ub[m + j] = neg_cap if np.isfinite(neg_cap) else np.inf
                if complementarity_tol is not None and constraint_slack[j] > 0.0:
                    with np.errstate(over="ignore", divide="ignore"):
                        pos_cap = float(
                            max(
                                0.0,
                                complementarity_tol / constraint_slack[j]
                                - u_anc[j],
                            )
                            / v_scale[j]
                        )
                    if np.isfinite(pos_cap):
                        ub[j] = pos_cap
        elif complementarity_tol is not None:
            for j in range(m):
                if constraint_slack[j] > 0.0:
                    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                        cap_j = (complementarity_tol / constraint_slack[j]) / v_scale[j]
                    if np.isfinite(cap_j):
                        ub[j] = float(cap_j)

        rows_i: List[int] = []
        cols_j: List[int] = []
        vals: List[float] = []
        con_lb: List[float] = []
        con_ub: List[float] = []
        r_id = 0

        def _add_row(entries, lo_v: float, hi_v: float) -> None:
            nonlocal r_id
            for col, val in entries:
                if val != 0.0:
                    rows_i.append(r_id)
                    cols_j.append(col)
                    vals.append(float(val))
            con_lb.append(float(lo_v))
            con_ub.append(float(hi_v))
            r_id += 1

        p_caps: List[Tuple[int, float]] = []
        for i in range(n):
            if z_pos_idx[i] < 0:
                continue
            rs_eq = float(row_s_eq[i])
            rs_raw = float(row_s[i])
            z_unit = max(r_scale, rs_eq * 1e-5)
            z_coeff = z_unit / rs_eq
            z_ratio = z_unit / r_scale
            z_tan_scale = min(z_ratio, 1e4)
            entries: List[Tuple[int, float]] = []
            for j in range(m):
                if a_phys_v[i, j] != 0.0:
                    a_ij = float(a_phys_v[i, j]) / rs_eq
                    entries.append((j, a_ij))
                    if shifted:
                        entries.append((m + j, -a_ij))
            entries.append((int(z_pos_idx[i]), -z_coeff))
            entries.append((int(z_neg_idx[i]), z_coeff))
            c_obj[z_pos_idx[i]] = 1e-4 * z_tan_scale
            c_obj[z_neg_idx[i]] = 1e-4 * z_tan_scale
            c_obj[sq_idx[i]] = 1.0
            for ck in tangent_pts:
                slope = 2.0 * ck * z_tan_scale
                if slope > 1e6:
                    continue
                _add_row(
                    [
                        (int(z_pos_idx[i]), slope),
                        (int(z_neg_idx[i]), slope),
                        (int(sq_idx[i]), -1.0),
                    ],
                    -np.inf,
                    ck * ck,
                )
            hi_fin = bool(np.isfinite(hi_s[i]))
            lo_fin = bool(np.isfinite(lo_s[i]))
            big_m_eq = big_m * (rs_raw / rs_eq)
            if p_idx[i] >= 0:
                entries.append((int(p_idx[i]), -1.0))
                if y_hi_idx[i] >= 0:
                    yi = int(y_hi_idx[i])
                    hi_si = float(hi_s[i])
                    hi_zu = float(hi_diff[i]) / z_unit
                    integrality[yi] = 1
                    ub[yi] = 1.0
                    hi_cap = min(hi_si, 1e3)
                    c_obj[yi] = hi_cap * hi_cap + 1e-4 * hi_cap
                    hi_eq_coeff = float(hi_diff[i]) / rs_eq
                    if abs(hi_eq_coeff) >= 1e-8:
                        entries.append((yi, -hi_eq_coeff))
                    _add_row(
                        [(int(p_idx[i]), 1.0), (yi, -big_m_eq)],
                        -np.inf,
                        0.0,
                    )
                    p_caps.append((int(p_idx[i]), big_m_eq))
                    ub[z_pos_idx[i]] = hi_zu
                    sz = max(1.0, hi_zu)
                    if hi_zu >= 1e-8:
                        _add_row(
                            [(int(z_pos_idx[i]), 1.0 / sz), (yi, hi_zu / sz)],
                            -np.inf,
                            hi_zu / sz,
                        )
                else:
                    ub[z_pos_idx[i]] = 0.0
            elif hi_fin:
                ub[z_pos_idx[i]] = max(0.0, float(hi_diff[i]) / z_unit)
            if q_idx[i] >= 0:
                entries.append((int(q_idx[i]), 1.0))
                if y_lo_idx[i] >= 0:
                    yi = int(y_lo_idx[i])
                    lo_mag = float(-lo_s[i])
                    lo_zu = float(-lo_diff[i]) / z_unit
                    integrality[yi] = 1
                    ub[yi] = 1.0
                    lo_cap = min(lo_mag, 1e3)
                    c_obj[yi] = lo_cap * lo_cap + 1e-4 * lo_cap
                    lo_eq_coeff = float(lo_diff[i]) / rs_eq
                    if abs(lo_eq_coeff) >= 1e-8:
                        entries.append((yi, -lo_eq_coeff))
                    _add_row(
                        [(int(q_idx[i]), 1.0), (yi, -big_m_eq)],
                        -np.inf,
                        0.0,
                    )
                    p_caps.append((int(q_idx[i]), big_m_eq))
                    ub[z_neg_idx[i]] = lo_zu
                    sz = max(1.0, lo_zu)
                    if lo_zu >= 1e-8:
                        _add_row(
                            [(int(z_neg_idx[i]), 1.0 / sz), (yi, lo_zu / sz)],
                            -np.inf,
                            lo_zu / sz,
                        )
                else:
                    ub[z_neg_idx[i]] = 0.0
            elif lo_fin:
                ub[z_neg_idx[i]] = max(0.0, float(-lo_diff[i]) / z_unit)
            if y_hi_idx[i] >= 0 and y_lo_idx[i] >= 0:
                yhi = int(y_hi_idx[i])
                ylo = int(y_lo_idx[i])
                hi_zu = float(hi_diff[i]) / z_unit
                lo_zu = float(-lo_diff[i]) / z_unit
                _add_row([(yhi, 1.0), (ylo, 1.0)], -np.inf, 1.0)
                if hi_zu >= 1e-8:
                    sz_h = max(1.0, hi_zu)
                    _add_row(
                        [
                            (int(z_pos_idx[i]), 1.0 / sz_h),
                            (yhi, hi_zu / sz_h),
                            (ylo, hi_zu / sz_h),
                        ],
                        -np.inf,
                        hi_zu / sz_h,
                    )
                if lo_zu >= 1e-8:
                    sz_l = max(1.0, lo_zu)
                    _add_row(
                        [
                            (int(z_neg_idx[i]), 1.0 / sz_l),
                            (yhi, lo_zu / sz_l),
                            (ylo, lo_zu / sz_l),
                        ],
                        -np.inf,
                        lo_zu / sz_l,
                    )
            _add_row(
                entries, -float(r_base[i]) / rs_eq, -float(r_base[i]) / rs_eq
            )

        if (
            complementarity_tol is not None
            and np.all(np.isfinite(slack_s))
            and np.any(slack_s > 0.0)
        ):
            comp_rem = float(complementarity_tol) - float(comp_anchor)
            c_sc = max(
                float(complementarity_tol),
                abs(comp_rem),
                _finite_vec_mag(slack_s),
                1e-300,
            )
            comp_entries: List[Tuple[int, float]] = []
            for j in range(m):
                if slack_s[j] > 0.0:
                    s_j = float(slack_s[j]) / c_sc
                    comp_entries.append((j, s_j))
                    if shifted:
                        comp_entries.append((m + j, -s_j))
            _add_row(comp_entries, -np.inf, comp_rem / c_sc)

        if stationarity_tol is not None and stationarity_tol > 0.0:
            cap_entries = []
            tol_f = float(stationarity_tol)
            for i in range(n):
                if y_hi_idx[i] >= 0:
                    with np.errstate(over="ignore", under="ignore", divide="ignore"):
                        ratio_hi = float(hi_diff[i]) / tol_f
                        sq_hi = ratio_hi * ratio_hi
                    if np.isfinite(sq_hi):
                        cap_entries.append((int(y_hi_idx[i]), sq_hi))
                if y_lo_idx[i] >= 0:
                    with np.errstate(over="ignore", under="ignore", divide="ignore"):
                        ratio_lo = float(-lo_diff[i]) / tol_f
                        sq_lo = ratio_lo * ratio_lo
                    if np.isfinite(sq_lo):
                        cap_entries.append((int(y_lo_idx[i]), sq_lo))
            if cap_entries:
                _add_row(cap_entries, -np.inf, 1.0 + 1e-9)

        if r_id == 0:
            return None, None, None, False
        a_csc = csc_matrix((vals, (rows_i, cols_j)), shape=(r_id, n_vars))
        try:
            res = milp(
                c=c_obj,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(a_csc, con_lb, con_ub),
                options={"time_limit": 0.5, "mip_rel_gap": 1e-9},
            )
        except (RuntimeError, ValueError):
            return None, None, None, True
        if not (res.success and res.x is not None):
            return None, None, None, True
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if u_anc is not None:
                du_vec = (
                    np.asarray(res.x[:m], dtype=float)
                    - np.asarray(res.x[m : 2 * m], dtype=float)
                ) * v_scale
                u_sol = np.maximum(0.0, u_anc + du_vec)
            else:
                u_sol = np.maximum(0.0, np.asarray(res.x[:m], dtype=float) * v_scale)
        if not np.all(np.isfinite(u_sol)):
            return None, None, None, True
        clip_hi_mask = np.array(
            [bool(y_hi_idx[i] >= 0 and res.x[y_hi_idx[i]] > 0.5) for i in range(n)],
            dtype=bool,
        )
        clip_lo_mask = np.array(
            [bool(y_lo_idx[i] >= 0 and res.x[y_lo_idx[i]] > 0.5) for i in range(n)],
            dtype=bool,
        )
        hit_big_m = any(
            float(res.x[p_i]) >= 0.85 * cap_i for p_i, cap_i in p_caps
        )
        return u_sol, clip_hi_mask, clip_lo_mask, hit_big_m

    def _cand_certified(u_cand: np.ndarray) -> bool:
        stat_limit = (
            stationarity_tol
            if stationarity_tol_scaled is None
            else stationarity_tol_scaled
        )
        if stat_limit is None:
            return False
        r_cand = _exact_linear_residual(grad, active_constraint_matrix, u_cand)
        lo_chk = lo_diff if lo_raw is None else lo_raw
        hi_chk = hi_diff if hi_raw is None else hi_raw
        if residual_scale == 1.0:
            r_chk = r_cand
        else:
            with np.errstate(over="ignore"):
                r_chk = r_cand / residual_scale
        stat_cand = _safe_l2_norm(np.clip(r_chk, lo_chk, hi_chk))
        comp_cand = _exact_dot(constraint_slack, u_cand, 0.0)
        return bool(
            stat_cand <= stat_limit
            and (
                complementarity_tol is None
                or comp_cand <= complementarity_tol
            )
        )

    candidates: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for step_idx, big_m in enumerate((2.0, 50.0, 1e4, 1e7)):
        certified = False
        any_ok = False
        any_hit_m = False
        row_s_step = np.maximum(row_s_tight, row_s * (big_m * 1e-8))
        has_distinct_row_s = not np.array_equal(row_s_step, row_s)
        scales_to_try = (
            (row_s_step, row_s) if has_distinct_row_s else (row_s_step,)
        )
        for row_scale_vec in scales_to_try:
            u_cand, clip_hi_m, clip_lo_m, hit_m = _solve_once(
                big_m, row_scale_vec
            )
            any_hit_m = any_hit_m or hit_m
            if u_cand is not None:
                any_ok = True
                candidates.append((u_cand, clip_hi_m, clip_lo_m))
                if certify_fn is not None:
                    if certify_fn(u_cand, clip_hi_m, clip_lo_m):
                        certified = True
                        break
                elif _cand_certified(u_cand):
                    certified = True
                    break
        if certified:
            break
        if step_idx >= 1 and not any_hit_m and any_ok:
            break
    return candidates


@set_module("simsopt_alm.sqp")
def nonnegative_kkt_witness(
    base_grad,
    constraint_values,
    constraint_grads,
    *,
    x=None,
    base_bounds=None,
    active_tol: float = 1e-4,
    stationarity_tol: Optional[float] = None,
    complementarity_tol: Optional[float] = None,
) -> KKTWitness:
    """Fit nonnegative multipliers and report physical-units KKT residuals.

    Active rows are those with ``g_i >= -active_tol``.  A minimum-stationarity
    NNLS fit is refined on the same optimal face by a minimum-complementarity
    linear program, and (when tolerances are supplied) by a slack-capped joint
    fit.  Every candidate is explicitly clipped with
    ``np.maximum(0.0, ...)`` and re-scored in physical units, so a tiny negative
    multiplier can never escape.  With ``base_bounds`` the stationarity norm is
    the bound-projected gradient norm at ``x`` (the same projection ALM uses);
    otherwise it is the plain L2 norm.
    """
    return _fit_nonnegative_kkt_witness(
        base_grad,
        constraint_values,
        constraint_grads,
        x=x,
        base_bounds=base_bounds,
        active_tol=active_tol,
        stationarity_tol=stationarity_tol,
        complementarity_tol=complementarity_tol,
        residual_scale=1.0,
    )


def _fit_nonnegative_kkt_witness(
    base_grad,
    constraint_values,
    constraint_grads,
    *,
    x=None,
    base_bounds=None,
    active_tol: float = 1e-4,
    stationarity_tol: Optional[float] = None,
    complementarity_tol: Optional[float] = None,
    residual_scale: float = 1.0,
    allow_nonfinite: bool = False,
):
    """Internal witness fitter computing exact physical residuals before scaling."""
    active_tol_f = _optional_nonnegative_tol("active_tol", active_tol)
    stationarity_tol = _optional_nonnegative_tol(
        "stationarity_tol", stationarity_tol
    )
    complementarity_tol = _optional_nonnegative_tol(
        "complementarity_tol", complementarity_tol
    )
    scale_r = float(residual_scale)
    if not np.isfinite(scale_r) or scale_r <= 0.0:
        raise ValueError("residual_scale must be finite and positive")
    grad, values, rows = _validate_witness_inputs(
        base_grad, constraint_values, constraint_grads
    )
    checked_bounds = _validate_witness_bounds(base_bounds, grad.size, x)
    dimension = grad.size
    count = values.size

    active_mask = values >= -active_tol_f
    active_indices = tuple(int(index) for index in np.flatnonzero(active_mask))
    multipliers = np.zeros(count, dtype=float)
    max_violation = _max_violation(values)

    def _build_witness(
        full_mults: np.ndarray,
        stat_val: float,
        comp_val: float,
    ):
        if allow_nonfinite:
            arr = np.array(full_mults, dtype=float, copy=True)
            arr.setflags(write=False)
            return _InternalWitness(
                multipliers=arr,
                stationarity_norm=float(stat_val),
                complementarity_gap=float(comp_val),
                max_violation=float(max_violation),
                active_indices=active_indices,
            )
        return KKTWitness(
            multipliers=full_mults,
            stationarity_norm=stat_val,
            complementarity_gap=comp_val,
            max_violation=max_violation,
            active_indices=active_indices,
        )

    def _stationarity(residual: np.ndarray) -> float:
        if scale_r == 1.0:
            scaled_r = residual
        else:
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                scaled_r = residual / scale_r
        if checked_bounds is None:
            return _safe_l2_norm(scaled_r)
        x_array, bounds = checked_bounds
        return _safe_l2_norm(
            _safe_bound_projected_gradient(scaled_r, x_array, bounds)
        )

    # Fast path: without active rows (or in zero dimensions) every multiplier is
    # zero, so there is no reason to build bound columns or call NNLS.
    if not active_indices or dimension == 0:
        return _build_witness(
            multipliers, _stationarity(grad.copy()), 0.0
        )

    # OP-03: when complementarity_tol is supplied without stationarity_tol,
    # complementarity caps must never prune minimum-stationarity candidates.
    # Solve the unconstrained minimum-stationarity witness first, then try to
    # reduce complementarity without worsening stationarity_norm.
    if stationarity_tol is None and complementarity_tol is not None:
        x_mat = None if checked_bounds is None else checked_bounds[0]
        bounds_mat = None if checked_bounds is None else checked_bounds[1]
        w_min = _fit_nonnegative_kkt_witness(
            grad,
            values,
            rows,
            x=x_mat,
            base_bounds=bounds_mat,
            active_tol=active_tol_f,
            stationarity_tol=None,
            complementarity_tol=None,
            residual_scale=scale_r,
            allow_nonfinite=allow_nonfinite,
        )
        if (
            w_min.complementarity_gap <= complementarity_tol
            or not np.isfinite(w_min.stationarity_norm)
        ):
            return w_min
        w_joint = _fit_nonnegative_kkt_witness(
            grad,
            values,
            rows,
            x=x_mat,
            base_bounds=bounds_mat,
            active_tol=active_tol_f,
            stationarity_tol=w_min.stationarity_norm,
            complementarity_tol=complementarity_tol,
            residual_scale=scale_r,
            allow_nonfinite=allow_nonfinite,
        )
        if (w_joint.stationarity_norm < w_min.stationarity_norm) or (
            w_joint.stationarity_norm == w_min.stationarity_norm
            and w_joint.complementarity_gap < w_min.complementarity_gap
        ):
            return w_joint
        return w_min

    active_idx_arr = np.asarray(active_indices, dtype=int)
    n_active = int(active_idx_arr.size)
    constraint_slack = np.maximum(0.0, -values[active_idx_arr])

    bound_columns: List[np.ndarray] = []
    if checked_bounds is not None:
        x_array, bounds = checked_bounds
        with np.errstate(over="ignore", under="ignore"):
            for i, (lo_i, hi_i) in enumerate(bounds):
                if lo_i is not None and np.isfinite(lo_i):
                    lo_tol = 1e-12 * max(1.0, abs(float(lo_i)))
                    if x_array[i] <= lo_i + lo_tol:
                        col = np.zeros(dimension, dtype=float)
                        col[i] = -1.0
                        bound_columns.append(col)
                if hi_i is not None and np.isfinite(hi_i):
                    hi_tol = 1e-12 * max(1.0, abs(float(hi_i)))
                    if x_array[i] >= hi_i - hi_tol:
                        col = np.zeros(dimension, dtype=float)
                        col[i] = 1.0
                        bound_columns.append(col)

    active_constraint_matrix = np.column_stack(
        [rows[index] for index in active_indices]
    )
    fit_columns = [rows[index] for index in active_indices] + bound_columns
    active_matrix = np.column_stack(fit_columns)
    fit_count = int(active_matrix.shape[1])
    slack_ext = np.concatenate(
        [constraint_slack, np.zeros(len(bound_columns), dtype=float)]
    )

    def _metrics(fit_lam: np.ndarray) -> Tuple[float, float]:
        fit_lam = np.maximum(
            0.0, np.asarray(fit_lam, dtype=float).reshape(-1)
        )
        lam_active = fit_lam[:n_active]
        residual = _exact_linear_residual(
            grad, active_constraint_matrix, lam_active
        )
        return (
            _stationarity(residual),
            _exact_dot(constraint_slack, lam_active, 0.0),
        )

    def _witness(fit_lam: np.ndarray):
        fit_lam = np.maximum(
            0.0, np.asarray(fit_lam, dtype=float).reshape(-1)
        )
        lam_act = fit_lam[:n_active].copy()
        stat, comp = _metrics(lam_act)
        if not (np.isfinite(stat) and np.isfinite(comp)):
            cand_list: List[np.ndarray] = [np.zeros(n_active, dtype=float)]
            pos_sl = constraint_slack > 0.0
            n_pos_sl = int(np.sum(pos_sl))
            if n_pos_sl > 0:
                clamped = lam_act.copy()
                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                    cap_val = (0.5 * float(np.finfo(float).max) / float(n_pos_sl)) / constraint_slack[pos_sl]
                cap_val = np.where(np.isfinite(cap_val) & (cap_val > 0.0), cap_val, 0.0)
                clamped[pos_sl] = np.minimum(clamped[pos_sl], cap_val)
                cand_list.append(clamped)
            for cand_lam in cand_list:
                cs, cc = _metrics(cand_lam)
                if _is_better_metrics(cs, cc, stat, comp):
                    lam_act, stat, comp = cand_lam, cs, cc
        full = np.zeros(count, dtype=float)
        full[active_idx_arr] = lam_act
        return _build_witness(full, stat, comp)

    if checked_bounds is None:
        lo_ref_fit = np.full(dimension, -np.inf, dtype=float)
        hi_ref_fit = np.full(dimension, np.inf, dtype=float)
        free_ref_fit = np.ones(dimension, dtype=bool)
    else:
        x_rf, bounds_rf = checked_bounds
        with np.errstate(over="ignore", under="ignore"):
            lo_ref_fit = np.array(
                [
                    -np.inf if ub_i is None else float(x_rf[i]) - float(ub_i)
                    for i, (_lb_i, ub_i) in enumerate(bounds_rf)
                ],
                dtype=float,
            )
            hi_ref_fit = np.array(
                [
                    np.inf if lb_i is None else float(x_rf[i]) - float(lb_i)
                    for i, (lb_i, _ub_i) in enumerate(bounds_rf)
                ],
                dtype=float,
            )
        free_ref_fit = (lo_ref_fit < 0.0) & (hi_ref_fit > 0.0)

    def _is_better_metrics(
        cand_s: float, cand_c: float, cur_s: float, cur_c: float
    ) -> bool:
        cand_fin = bool(np.isfinite(cand_s) and np.isfinite(cand_c))
        cur_fin = bool(np.isfinite(cur_s) and np.isfinite(cur_c))
        if cand_fin != cur_fin:
            return cand_fin
        if not cand_fin:
            return False
        if stationarity_tol is None:
            if cand_s != cur_s:
                return cand_s < cur_s
            cand_c_ok = (
                complementarity_tol is None or cand_c <= complementarity_tol
            )
            cur_c_ok = (
                complementarity_tol is None or cur_c <= complementarity_tol
            )
            if cand_c_ok != cur_c_ok:
                return cand_c_ok
            return cand_c < cur_c
        cand_ok = cand_s <= stationarity_tol and (
            complementarity_tol is None or cand_c <= complementarity_tol
        )
        cur_ok = cur_s <= stationarity_tol and (
            complementarity_tol is None or cur_c <= complementarity_tol
        )
        if cand_ok != cur_ok:
            return cand_ok
        return (cand_s, cand_c) < (cur_s, cur_c)

    def _refine_fit_active(u_ext: np.ndarray) -> np.ndarray:
        if not np.any(free_ref_fit):
            return u_ext
        u_act = _iterative_refine_free_rows(
            grad,
            active_constraint_matrix,
            constraint_slack,
            lo_ref_fit,
            hi_ref_fit,
            free_ref_fit,
            np.maximum(
                0.0, np.asarray(u_ext, dtype=float).reshape(-1)[:n_active]
            ),
            complementarity_tol,
            residual_scale=scale_r,
            preserve_stationarity=(stationarity_tol is None),
        )
        out_ext = np.asarray(u_ext, dtype=float).copy()
        out_ext[:n_active] = u_act
        return out_ext

    # Stage 1-3 helper so we can retry with near-bound columns if tight
    # (1e-12) bound columns miss projected stationarity near an active bound.
    def _solve_fit(b_cols: List[np.ndarray]) -> Tuple[np.ndarray, float, float]:
        fit_cols = [rows[index] for index in active_indices] + b_cols
        a_mat = np.column_stack(fit_cols)
        f_count = int(a_mat.shape[1])
        s_ext = np.concatenate(
            [constraint_slack, np.zeros(len(b_cols), dtype=float)]
        )
        grad_mag_all = _finite_vec_mag(grad)

        def _run_fit_system(
            a_unit: np.ndarray,
            g_unit: np.ndarray,
            col_sc: np.ndarray,
            g_sc: float,
        ) -> Tuple[np.ndarray, float, float]:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                v_unit_scale = g_sc / col_sc

            def _w_to_u(w_vec: np.ndarray) -> Optional[np.ndarray]:
                w_pos = np.maximum(0.0, np.asarray(w_vec, dtype=float))
                with np.errstate(over="ignore", invalid="ignore"):
                    u_val = np.where(w_pos > 0.0, w_pos * v_unit_scale, 0.0)
                if not np.all(np.isfinite(u_val)):
                    return None
                return u_val

            w_fit = np.zeros(f_count, dtype=float)
            try:
                fit_scaled, _ = nnls(a_unit, g_unit)
                w_fit = np.maximum(0.0, np.asarray(fit_scaled, dtype=float))
                u_cand_nnls = _w_to_u(w_fit)
                u_sol = (
                    np.zeros(f_count, dtype=float)
                    if u_cand_nnls is None
                    else u_cand_nnls
                )
            except RuntimeError:
                u_sol = np.zeros(f_count, dtype=float)
            s_sol, c_sol = _metrics(u_sol)
            qr_local = None

            if c_sol > 0.0 and np.all(np.isfinite(v_unit_scale)):
                q_mat, r_unit = np.linalg.qr(a_unit, mode="reduced")
                qr_local = (q_mat, r_unit)
                rhs_unit = r_unit @ w_fit
                with np.errstate(
                    over="ignore", under="ignore", divide="ignore", invalid="ignore"
                ):
                    lp_slack = s_ext / col_sc
                if np.all(np.isfinite(lp_slack)):
                    slack_max = float(np.max(lp_slack)) if lp_slack.size else 0.0
                    lp_cost = (
                        lp_slack / slack_max
                        if (slack_max > 0.0 and np.isfinite(slack_max))
                        else lp_slack
                    )
                    lp_res = linprog(
                        lp_cost,
                        A_eq=r_unit,
                        b_eq=rhs_unit,
                        bounds=(0.0, None),
                        method="highs",
                    )
                    if not (lp_res.success and lp_res.x is not None):
                        tol_eq = 1e-12 * max(
                            1.0,
                            float(np.max(np.abs(rhs_unit)))
                            if rhs_unit.size
                            else 0.0,
                        )
                        lp_res = linprog(
                            lp_cost,
                            A_ub=np.vstack([r_unit, -r_unit]),
                            b_ub=np.concatenate(
                                [rhs_unit + tol_eq, -rhs_unit + tol_eq]
                            ),
                            bounds=(0.0, None),
                            method="highs",
                        )
                    if lp_res.success and lp_res.x is not None:
                        u_lp = _w_to_u(lp_res.x)
                        if u_lp is not None:
                            s_lp, c_lp = _metrics(u_lp)
                            if s_lp > 0.0:
                                u_lp = _refine_fit_active(u_lp)
                                s_lp, c_lp = _metrics(u_lp)
                            with np.errstate(over="ignore"):
                                g_over_r = grad_mag_all / scale_r
                            s_scale = max(
                                s_sol,
                                g_over_r if np.isfinite(g_over_r) else s_sol,
                            )
                            s_within = (
                                stationarity_tol is None
                                or s_sol > stationarity_tol
                                or s_lp <= stationarity_tol
                            )
                            if (
                                s_within
                                and s_lp <= s_sol + 1e-11 * s_scale
                                and c_lp < c_sol
                            ):
                                u_sol = u_lp
                                s_sol, c_sol = s_lp, c_lp

            if (
                complementarity_tol is not None
                and c_sol > complementarity_tol
                and np.all(np.isfinite(v_unit_scale))
                and np.all(v_unit_scale > 0.0)
            ):
                if qr_local is None:
                    q_mat, r_unit = np.linalg.qr(a_unit, mode="reduced")
                else:
                    q_mat, r_unit = qr_local
                g_proj_unit = q_mat.T @ g_unit
                upper = np.full(f_count, np.inf, dtype=float)
                pos_slack = s_ext > 0.0
                with np.errstate(over="ignore", divide="ignore"):
                    upper[pos_slack] = complementarity_tol / s_ext[pos_slack]
                    ub_w = upper / v_unit_scale
                free_cols = upper > 0.0
                u_cap = np.zeros(f_count, dtype=float)
                if np.any(free_cols):
                    try:
                        with np.errstate(
                            over="ignore", invalid="ignore", divide="ignore"
                        ):
                            ls_res = lsq_linear(
                                r_unit[:, free_cols],
                                g_proj_unit,
                                bounds=(0.0, ub_w[free_cols]),
                                method="trf",
                                tol=1e-15,
                            )
                        w_cap = np.zeros(f_count, dtype=float)
                        if ls_res.x is not None and np.all(np.isfinite(ls_res.x)):
                            w_cap[free_cols] = np.maximum(
                                0.0, np.asarray(ls_res.x, dtype=float)
                            )
                            u_try_cap = _w_to_u(w_cap)
                        else:
                            u_try_cap = None
                        u_cap = (
                            np.minimum(u_sol, upper)
                            if u_try_cap is None
                            else u_try_cap
                        )
                    except (RuntimeError, ValueError):
                        u_cap = np.minimum(u_sol, upper)

                s_ls, c_ls = _metrics(u_cap)
                if c_ls > complementarity_tol or (
                    stationarity_tol is not None and s_ls > stationarity_tol
                ):
                    r_qp = r_unit
                    g_qp = g_proj_unit
                    v_scale = v_unit_scale
                    ub_qp = ub_w
                    with np.errstate(
                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                    ):
                        s_qp = s_ext * v_scale
                        v_start = np.where(v_scale > 0.0, u_cap / v_scale, 0.0)
                    if np.all(np.isfinite(s_qp)) and np.all(np.isfinite(v_start)):
                        with np.errstate(
                            over="ignore", under="ignore", invalid="ignore"
                        ):
                            s_dot = float(np.dot(s_qp, v_start))
                        if s_dot > complementarity_tol and s_dot > 0.0:
                            with np.errstate(
                                over="ignore", under="ignore", divide="ignore", invalid="ignore"
                            ):
                                v_start[pos_slack] *= complementarity_tol / s_dot
                        c_scale = max(
                            float(complementarity_tol),
                            _finite_vec_mag(s_qp),
                            1e-300,
                        )
                        s_qp_norm = s_qp / c_scale
                        comp_rhs_norm = float(complementarity_tol) / c_scale

                        def _qp_obj(v_vec):
                            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                diff = r_qp @ v_vec - g_qp
                                return 0.5 * float(np.dot(diff, diff))

                        def _qp_grad(v_vec):
                            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                return r_qp.T @ (r_qp @ v_vec - g_qp)

                        def _qp_budget(v_vec):
                            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                return comp_rhs_norm - float(np.dot(s_qp_norm, v_vec))

                        def _qp_budget_jac(v_vec):
                            return -s_qp_norm

                        qp_bounds = [
                            (0.0, None if not np.isfinite(ub_i) else float(ub_i))
                            for ub_i in ub_qp
                        ]
                        try:
                            qp_res = minimize(
                                _qp_obj,
                                v_start,
                                jac=_qp_grad,
                                bounds=qp_bounds,
                                constraints=(
                                    {
                                        "type": "ineq",
                                        "fun": _qp_budget,
                                        "jac": _qp_budget_jac,
                                    },
                                ),
                                method="SLSQP",
                                options={"maxiter": 200, "ftol": 1e-15},
                            )
                            if qp_res.x is not None:
                                u_try_qp = _w_to_u(qp_res.x)
                                if u_try_qp is not None:
                                    u_cap = u_try_qp
                        except (RuntimeError, ValueError):
                            u_try_fb = _w_to_u(v_start)
                            if u_try_fb is not None:
                                u_cap = u_try_fb

                    s_dot = _exact_dot(s_ext, u_cap, 0.0)
                    if s_dot > complementarity_tol and s_dot > 0.0:
                        with np.errstate(
                            over="ignore", under="ignore", divide="ignore", invalid="ignore"
                        ):
                            scale = _safe_nextafter(complementarity_tol / s_dot, 0.0)
                        if np.isfinite(scale):
                            u_cap[pos_slack] *= max(0.0, float(scale))
                            if _exact_dot(s_ext, u_cap, 0.0) > complementarity_tol:
                                u_cap[pos_slack] *= 1.0 - 1e-14

                s_cap, c_cap = _metrics(u_cap)
                if s_cap > 0.0:
                    u_cap = _refine_fit_active(u_cap)
                    s_cap, c_cap = _metrics(u_cap)
                s_limit = s_sol if stationarity_tol is None else stationarity_tol
                if c_cap <= complementarity_tol and s_cap <= s_limit:
                    u_sol = u_cap
                    s_sol, c_sol = s_cap, c_cap

            if s_sol > 0.0:
                u_sol = _refine_fit_active(u_sol)
                s_sol, c_sol = _metrics(u_sol)
            return u_sol, s_sol, c_sol

        nnls_col_scale = _finite_col_scales(a_mat)
        nnls_g_scale = grad_mag_all if grad_mag_all > 1e-300 else 1.0
        u_sol, s_sol, c_sol = _run_fit_system(
            a_mat / nnls_col_scale[np.newaxis, :],
            -grad / nnls_g_scale,
            nnls_col_scale,
            nnls_g_scale,
        )
        # Ruiz two-sided equilibration recovers exact multipliers when severe
        # row-scale anisotropy makes column-only NNLS numerically rank-deficient.
        fit_target = 0.0 if stationarity_tol is None else stationarity_tol
        if a_mat.shape[0] > 1 and (s_sol > fit_target or c_sol > 0.0):
            nz_rows = np.max(np.abs(a_mat), axis=1) > 0.0
            if np.any(nz_rows):
                a_eq, r_sc_eq, c_sc_eq = _ruiz_equilibrate(a_mat[nz_rows])
                with np.errstate(
                    over="ignore", divide="ignore", invalid="ignore"
                ):
                    b_eq = -grad[nz_rows] / r_sc_eq
                if np.all(np.isfinite(b_eq)):
                    b_eq_mag = _finite_vec_mag(b_eq)
                    b_eq_scale = b_eq_mag if b_eq_mag > 1e-300 else 1.0
                    u_eq, s_eq, c_eq = _run_fit_system(
                        a_eq, b_eq / b_eq_scale, c_sc_eq, b_eq_scale
                    )
                    if _is_better_metrics(s_eq, c_eq, s_sol, c_sol):
                        u_sol, s_sol, c_sol = u_eq, s_eq, c_eq

        return u_sol, s_sol, c_sol

    u_best, stat_best, comp_best = _solve_fit(bound_columns)

    if checked_bounds is not None and (
        stat_best > (0.0 if stationarity_tol is None else stationarity_tol)
        or (complementarity_tol is not None and comp_best > complementarity_tol)
    ):
        x_array, bounds = checked_bounds
        lo_raw = np.array(
            [
                -np.inf if hi_i is None else float(x_array[i]) - float(hi_i)
                for i, (_, hi_i) in enumerate(bounds)
            ],
            dtype=float,
        )
        hi_raw = np.array(
            [
                np.inf if lo_i is None else float(x_array[i]) - float(lo_i)
                for i, (lo_i, _) in enumerate(bounds)
            ],
            dtype=float,
        )
        with np.errstate(over="ignore"):
            lo_diff = lo_raw if scale_r == 1.0 else lo_raw * scale_r
            hi_diff = hi_raw if scale_r == 1.0 else hi_raw * scale_r
        grad_norm_val = _finite_vec_mag(grad)
        g_scale = grad_norm_val if grad_norm_val > 1e-300 else 1.0
        row_scale = _finite_col_scales(active_constraint_matrix)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            v_scale = g_scale / row_scale
            a_scaled = active_constraint_matrix / row_scale[np.newaxis, :]
            g_scaled = grad / g_scale
            lo_scaled = lo_diff / g_scale
            hi_scaled = hi_diff / g_scale
        can_proj = bool(
            np.all(np.isfinite(v_scale))
            and np.all(v_scale > 0.0)
            and np.all(np.isfinite(a_scaled))
            and np.all(np.isfinite(g_scaled))
        )
        v_start = np.zeros(n_active, dtype=float)
        slack_scaled = np.zeros(n_active, dtype=float)
        ub_v = np.full(n_active, np.inf, dtype=float)
        proj_bounds: List[Tuple[float, Optional[float]]] = [(0.0, None)] * n_active
        proj_constraints: Tuple[Dict[str, object], ...] = ()
        if can_proj:
            with np.errstate(
                over="ignore", under="ignore", divide="ignore", invalid="ignore"
            ):
                v_start = np.where(
                    np.isfinite(v_scale) & (v_scale > 0.0),
                    u_best[:n_active] / v_scale,
                    0.0,
                )
            if not np.all(np.isfinite(v_start)):
                v_start = np.zeros(n_active, dtype=float)
            if complementarity_tol is not None:
                pos_c_slack = constraint_slack > 0.0
                with np.errstate(
                    over="ignore", under="ignore", divide="ignore", invalid="ignore"
                ):
                    slack_scaled = np.where(
                        pos_c_slack, constraint_slack * v_scale, 0.0
                    )
                if not np.all(np.isfinite(slack_scaled)):
                    can_proj = False
                else:
                    with np.errstate(
                        over="ignore", under="ignore", invalid="ignore"
                    ):
                        s_dot = float(np.dot(slack_scaled, v_start))
                    if s_dot > complementarity_tol and s_dot > 0.0:
                        with np.errstate(
                            over="ignore", under="ignore", divide="ignore", invalid="ignore"
                        ):
                            v_start[pos_c_slack] *= complementarity_tol / s_dot
                    c_scale = max(
                        float(complementarity_tol),
                        _finite_vec_mag(slack_scaled),
                        1e-300,
                    )
                    slack_norm = slack_scaled / c_scale
                    comp_proj_rhs = float(complementarity_tol) / c_scale
                    with np.errstate(
                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                    ):
                        ub_v[pos_c_slack] = (
                            complementarity_tol / slack_scaled[pos_c_slack]
                        )
                    proj_bounds = [
                        (0.0, None if not np.isfinite(ub_i) else float(ub_i))
                        for ub_i in ub_v
                    ]
                    def _proj_comp_fun(v_vec, sn=slack_norm, rhs=comp_proj_rhs):
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            return rhs - float(np.dot(sn, v_vec))

                    proj_constraints = (
                        {
                            "type": "ineq",
                            "fun": _proj_comp_fun,
                            "jac": lambda _v_vec, sn=slack_norm: -sn,
                        },
                    )

        def _proj_obj(v_vec):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                r_vec = g_scaled + a_scaled @ v_vec
                clipped = np.clip(r_vec, lo_scaled, hi_scaled)
                return 0.5 * float(np.dot(clipped, clipped))

        def _proj_grad(v_vec):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                r_vec = g_scaled + a_scaled @ v_vec
                clipped = np.clip(r_vec, lo_scaled, hi_scaled)
                interior = (r_vec > lo_scaled) & (r_vec < hi_scaled)
                return a_scaled.T @ np.where(interior, clipped, 0.0)

        def _run_proj_from(seed_v: np.ndarray) -> Tuple[np.ndarray, float, float]:
            seed = np.maximum(0.0, np.asarray(seed_v, dtype=float).copy())
            if not np.all(np.isfinite(seed)):
                return u_best[:n_active].copy(), stat_best, comp_best
            if complementarity_tol is not None:
                pos_c = constraint_slack > 0.0
                seed = np.minimum(seed, ub_v)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    s_d = float(np.dot(slack_scaled, seed))
                if s_d > complementarity_tol and s_d > 0.0:
                    with np.errstate(
                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                    ):
                        seed[pos_c] *= complementarity_tol / s_d
            seed_obj = _proj_obj(seed)
            eff_ftol = max(1e-30, min(1e-15, 1e-12 * seed_obj))
            try:
                res = minimize(
                    _proj_obj,
                    seed,
                    jac=_proj_grad,
                    bounds=proj_bounds,
                    constraints=proj_constraints,
                    method="SLSQP",
                    options={"maxiter": 200, "ftol": eff_ftol},
                )
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    u_cand = np.maximum(
                        0.0,
                        np.asarray(
                            res.x if res.x is not None else seed, dtype=float
                        )
                        * v_scale,
                    )
            except (RuntimeError, ValueError):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    u_cand = np.maximum(0.0, seed * v_scale)
            if not np.all(np.isfinite(u_cand)):
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    u_cand = np.maximum(0.0, seed * v_scale)
                if not np.all(np.isfinite(u_cand)):
                    return u_best[:n_active].copy(), stat_best, comp_best
            # Active-set lsq_linear polish handles extreme row anisotropy where
            # SLSQP's identity-initialized BFGS stalls on tiny interior gradients.
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                v_pol = np.where(v_scale > 0.0, u_cand / v_scale, 0.0)
            ub_pol = (
                ub_v.copy()
                if complementarity_tol is not None
                else np.full(n_active, np.inf, dtype=float)
            )
            free_pol = np.flatnonzero(ub_pol > 0.0)
            for _ in range(3):
                if free_pol.size == 0 or not np.all(np.isfinite(v_pol)):
                    break
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    r_pol = g_scaled + a_scaled @ v_pol
                interior_pol = (r_pol > lo_scaled) & (r_pol < hi_scaled)
                if not np.any(interior_pol):
                    break
                a_sub = a_scaled[np.ix_(interior_pol, free_pol)]
                b_sub = -g_scaled[interior_pol]
                b_norm = _finite_vec_mag(b_sub)
                if b_norm <= 1e-300:
                    v_next = np.zeros(n_active, dtype=float)
                    if _proj_obj(v_next) < _proj_obj(v_pol):
                        v_pol = v_next
                        u_cand = np.zeros(n_active, dtype=float)
                    break
                col_scale = _finite_col_scales(a_sub)
                with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                    ub_sub = ub_pol[free_pol] * col_scale / b_norm
                try:
                    with np.errstate(
                        over="ignore", under="ignore", invalid="ignore", divide="ignore"
                    ):
                        ls_pol = lsq_linear(
                            a_sub / col_scale[np.newaxis, :],
                            b_sub / b_norm,
                            bounds=(np.zeros(free_pol.size, dtype=float), ub_sub),
                            tol=1e-14,
                        )
                except (RuntimeError, ValueError):
                    break
                if ls_pol.x is None or not np.all(np.isfinite(ls_pol.x)):
                    break
                v_next = np.zeros(n_active, dtype=float)
                with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                    v_next[free_pol] = np.maximum(
                        0.0,
                        np.asarray(ls_pol.x, dtype=float) * (b_norm / col_scale),
                    )
                if not np.all(np.isfinite(v_next)):
                    break
                if complementarity_tol is not None:
                    pos_c = constraint_slack > 0.0
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        s_next = float(np.dot(slack_scaled, v_next))
                    if s_next > complementarity_tol and s_next > 0.0:
                        # Solve the unit-normalized polish QP with the shared
                        # complementarity budget so multiplier weight can shift
                        # toward the tighter-slack row instead of uniform scaling.
                        a_norm = a_sub / col_scale[np.newaxis, :]
                        b_normed = b_sub / b_norm
                        with np.errstate(
                            over="ignore", under="ignore", divide="ignore", invalid="ignore"
                        ):
                            w_init = v_next[free_pol] * (col_scale / b_norm)
                            s_sub = slack_scaled[free_pol] * (b_norm / col_scale)
                        if np.all(np.isfinite(w_init)) and np.all(np.isfinite(s_sub)):
                            with np.errstate(
                                over="ignore", under="ignore", invalid="ignore"
                            ):
                                s_w = float(np.dot(s_sub, w_init))
                            if s_w > complementarity_tol and s_w > 0.0:
                                with np.errstate(
                                    over="ignore", under="ignore", divide="ignore", invalid="ignore"
                                ):
                                    w_init = w_init * (complementarity_tol / s_w)
                            c_pol_scale = max(
                                float(complementarity_tol),
                                _finite_vec_mag(s_sub),
                                1e-300,
                            )
                            s_sub_norm = s_sub / c_pol_scale
                            comp_pol_rhs = float(complementarity_tol) / c_pol_scale
                            def _qp_pol_obj(w, a_n=a_norm, b_n=b_normed):
                                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                    d_w = a_n @ w - b_n
                                    return 0.5 * float(np.dot(d_w, d_w))

                            def _qp_pol_jac(w, a_n=a_norm, b_n=b_normed):
                                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                    return a_n.T @ (a_n @ w - b_n)

                            def _qp_pol_con(w, sn=s_sub_norm, rhs=comp_pol_rhs):
                                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                                    return rhs - float(np.dot(sn, w))

                            try:
                                qp_pol = minimize(
                                    _qp_pol_obj,
                                    w_init,
                                    jac=_qp_pol_jac,
                                    bounds=[
                                        (
                                            0.0,
                                            None
                                            if not np.isfinite(ub_i)
                                            else float(ub_i),
                                        )
                                        for ub_i in ub_sub
                                    ],
                                    constraints=(
                                        {
                                            "type": "ineq",
                                            "fun": _qp_pol_con,
                                            "jac": lambda _w, sn=s_sub_norm: -sn,
                                        },
                                    ),
                                    method="SLSQP",
                                    options={"maxiter": 200, "ftol": 1e-15},
                                )
                                if qp_pol.x is not None and np.all(np.isfinite(qp_pol.x)):
                                    with np.errstate(
                                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                                    ):
                                        v_try_q = np.zeros(n_active, dtype=float)
                                        v_try_q[free_pol] = np.maximum(
                                            0.0,
                                            np.asarray(qp_pol.x, dtype=float)
                                            * (b_norm / col_scale),
                                        )
                                    if np.all(np.isfinite(v_try_q)):
                                        v_next = v_try_q
                            except (RuntimeError, ValueError):
                                pass
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            s_next = float(np.dot(slack_scaled, v_next))
                        if s_next > complementarity_tol and s_next > 0.0:
                            with np.errstate(
                                over="ignore", under="ignore", divide="ignore", invalid="ignore"
                            ):
                                sc = _safe_nextafter(complementarity_tol / s_next, 0.0)
                            if np.isfinite(sc):
                                v_next[pos_c] *= max(0.0, float(sc))
                                with np.errstate(
                                    over="ignore", under="ignore", invalid="ignore"
                                ):
                                    s_check = float(np.dot(slack_scaled, v_next))
                                if s_check > complementarity_tol:
                                    v_next[pos_c] *= 1.0 - 1e-14
                if _proj_obj(v_next) < _proj_obj(v_pol):
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        u_try_pol = v_next * v_scale
                    if np.all(np.isfinite(u_try_pol)):
                        v_pol = v_next
                        u_cand = u_try_pol
                    else:
                        break
                else:
                    break
            if complementarity_tol is not None:
                pos_c = constraint_slack > 0.0
                s_d = _exact_dot(constraint_slack, u_cand, 0.0)
                if s_d > complementarity_tol and s_d > 0.0:
                    with np.errstate(
                        over="ignore", under="ignore", divide="ignore", invalid="ignore"
                    ):
                        sc = _safe_nextafter(complementarity_tol / s_d, 0.0)
                    if np.isfinite(sc):
                        u_cand[pos_c] *= max(0.0, float(sc))
                        if _exact_dot(constraint_slack, u_cand, 0.0) > complementarity_tol:
                            u_cand[pos_c] *= 1.0 - 1e-14
            s_c, c_c = _metrics(u_cand)
            return u_cand, s_c, c_c

        if can_proj:
            u_proj, stat_proj, comp_proj = _run_proj_from(v_start)
            if np.any(v_start > 0.0):
                u_zero_raw = np.zeros(n_active, dtype=float)
                s_z0, c_z0 = _metrics(u_zero_raw)
                u_z, s_z, c_z = _run_proj_from(u_zero_raw)
                for cand_u, cand_s, cand_c in ((u_zero_raw, s_z0, c_z0), (u_z, s_z, c_z)):
                    if _is_better_metrics(cand_s, cand_c, stat_proj, comp_proj):
                        u_proj, stat_proj, comp_proj = cand_u, cand_s, cand_c
        else:
            u_proj, stat_proj, comp_proj = (
                u_best[:n_active].copy(),
                stat_best,
                comp_best,
            )
        stat_target = 0.0 if stationarity_tol is None else stationarity_tol
        if stat_proj > stat_target or (
            complementarity_tol is not None and comp_proj > complementarity_tol
        ):
            with np.errstate(over="ignore"):
                stat_tol_phys = (
                    None
                    if stationarity_tol is None
                    else float(stationarity_tol) * scale_r
                )
            if stat_tol_phys is not None and not np.isfinite(stat_tol_phys):
                stat_tol_phys = None
            has_near_hi_w = np.isfinite(hi_diff) & (hi_diff > 0.0)
            has_near_lo_w = np.isfinite(lo_diff) & (lo_diff < 0.0)
            pol_r_scale = (
                float(stat_tol_phys)
                if (stat_tol_phys is not None and stat_tol_phys > 0.0)
                else max(_finite_vec_mag(grad) * 1e-6, 1e-300)
            )

            def _is_certified_pair(s_val: float, c_val: float) -> bool:
                return bool(
                    stationarity_tol is not None
                    and s_val <= stationarity_tol
                    and (
                        complementarity_tol is None
                        or c_val <= complementarity_tol
                    )
                )

            def _evaluate_raw_candidates(raw_list: List[np.ndarray]) -> bool:
                nonlocal u_proj, stat_proj, comp_proj
                for u_raw_c in raw_list:
                    pairs: List[Tuple[np.ndarray, float, float]] = []
                    if stationarity_tol is None:
                        s_raw, c_raw = _metrics(u_raw_c)
                        pairs.append((u_raw_c.copy(), s_raw, c_raw))
                    u_c = u_raw_c.copy()
                    if complementarity_tol is not None:
                        pos_c = constraint_slack > 0.0
                        s_m = _exact_dot(constraint_slack, u_c, 0.0)
                        if s_m > complementarity_tol and s_m > 0.0:
                            with np.errstate(
                                over="ignore", under="ignore", divide="ignore", invalid="ignore"
                            ):
                                sc = _safe_nextafter(complementarity_tol / s_m, 0.0)
                            if np.isfinite(sc):
                                u_c[pos_c] *= max(0.0, float(sc))
                                if _exact_dot(constraint_slack, u_c, 0.0) > complementarity_tol:
                                    u_c[pos_c] *= 1.0 - 1e-14
                    s_m0, c_m0 = _metrics(u_c)
                    pairs.append((u_c, s_m0, c_m0))
                    if can_proj and not _is_certified_pair(s_m0, c_m0):
                        with np.errstate(
                            over="ignore", under="ignore", divide="ignore", invalid="ignore"
                        ):
                            v_seed_m = np.where(v_scale > 0.0, u_c / v_scale, 0.0)
                        if np.all(np.isfinite(v_seed_m)):
                            u_mp, s_mp, c_mp = _run_proj_from(v_seed_m)
                            pairs.append((u_mp, s_mp, c_mp))
                    for cand_u, cand_s, cand_c in pairs:
                        if _is_better_metrics(
                            cand_s, cand_c, stat_proj, comp_proj
                        ):
                            u_proj, stat_proj, comp_proj = cand_u, cand_s, cand_c
                    if _is_certified_pair(stat_proj, comp_proj):
                        return True
                return False

            def _evaluate_one_milp(
                u_milp: np.ndarray,
                clip_hi_y: np.ndarray,
                clip_lo_y: np.ndarray,
            ) -> bool:
                raw_cands: List[np.ndarray] = [u_milp]
                raw_cands.extend(
                    _polish_clip_pattern(
                        grad,
                        active_constraint_matrix,
                        constraint_slack,
                        lo_diff,
                        hi_diff,
                        clip_hi_y,
                        clip_lo_y,
                        u_milp,
                        pol_r_scale,
                        complementarity_tol,
                        lo_raw=lo_raw,
                        hi_raw=hi_raw,
                        residual_scale=scale_r,
                        preserve_stationarity=(stationarity_tol is None),
                    )
                )
                r_milp = _exact_linear_residual(
                    grad, active_constraint_matrix, u_milp
                )
                clip_hi_r = has_near_hi_w & (r_milp >= hi_diff)
                clip_lo_r = has_near_lo_w & (r_milp <= lo_diff)
                if not (
                    np.array_equal(clip_hi_r, clip_hi_y)
                    and np.array_equal(clip_lo_r, clip_lo_y)
                ):
                    raw_cands.extend(
                        _polish_clip_pattern(
                            grad,
                            active_constraint_matrix,
                            constraint_slack,
                            lo_diff,
                            hi_diff,
                            clip_hi_r,
                            clip_lo_r,
                            u_milp,
                            pol_r_scale,
                            complementarity_tol,
                            lo_raw=lo_raw,
                            hi_raw=hi_raw,
                            residual_scale=scale_r,
                            preserve_stationarity=(stationarity_tol is None),
                        )
                    )
                return _evaluate_raw_candidates(raw_cands)

            # Layer 1: Exact L2-cap pattern enumeration when <= 64 feasible
            # clipping patterns exist (zero big-M tolerance leakage).
            enum_patterns = _enumerate_feasible_clip_patterns(
                lo_diff,
                hi_diff,
                stat_tol_phys,
                lo_cost_diff=lo_raw,
                hi_cost_diff=hi_raw,
                cost_tol=stationarity_tol,
                max_patterns=64,
            )
            if enum_patterns is not None:
                for clip_hi_p, clip_lo_p in enum_patterns:
                    pol_cands = _polish_clip_pattern(
                        grad,
                        active_constraint_matrix,
                        constraint_slack,
                        lo_diff,
                        hi_diff,
                        clip_hi_p,
                        clip_lo_p,
                        u_proj,
                        pol_r_scale,
                        complementarity_tol,
                        lo_raw=lo_raw,
                        hi_raw=hi_raw,
                        residual_scale=scale_r,
                        preserve_stationarity=(stationarity_tol is None),
                    )
                    if _evaluate_raw_candidates(pol_cands):
                        break
            else:
                # Layer 2 (> 64 feasible patterns): residual-shifted MILP around
                # u_proj first when partial cancellation is already present, then
                # global unshifted MILP fallback.
                done_milp = False
                if np.any(u_proj > 0.0):
                    r_anc_chk = _exact_linear_residual(
                        grad, active_constraint_matrix, u_proj
                    )
                    r_anc_clip = _safe_l2_norm(
                        np.clip(r_anc_chk, lo_diff, hi_diff)
                    )
                    if (
                        np.isfinite(r_anc_clip)
                        and 0.0 < r_anc_clip < 0.1 * grad_norm_val
                    ):
                        _milp_bound_projected_candidates(
                            grad,
                            active_constraint_matrix,
                            constraint_slack,
                            lo_diff,
                            hi_diff,
                            stat_tol_phys,
                            complementarity_tol,
                            lo_raw=lo_raw,
                            hi_raw=hi_raw,
                            residual_scale=scale_r,
                            stationarity_tol_scaled=stationarity_tol,
                            u_anchor=u_proj,
                            certify_fn=_evaluate_one_milp,
                        )
                        done_milp = _is_certified_pair(stat_proj, comp_proj)
                if not done_milp:
                    _milp_bound_projected_candidates(
                        grad,
                        active_constraint_matrix,
                        constraint_slack,
                        lo_diff,
                        hi_diff,
                        stat_tol_phys,
                        complementarity_tol,
                        lo_raw=lo_raw,
                        hi_raw=hi_raw,
                        residual_scale=scale_r,
                        stationarity_tol_scaled=stationarity_tol,
                        certify_fn=_evaluate_one_milp,
                    )
        if _is_better_metrics(stat_proj, comp_proj, stat_best, comp_best):
            u_best = u_proj

    if active_constraint_matrix.shape[1] > 0:
        u_best_active = np.maximum(
            0.0, np.asarray(u_best, dtype=float).reshape(-1)[:n_active]
        )
        stat_cur, comp_cur = _metrics(u_best_active)
        if stat_cur > 0.0 or (
            complementarity_tol is not None and comp_cur > complementarity_tol
        ):
            if checked_bounds is None:
                lo_ref = np.full(grad.size, -np.inf, dtype=float)
                hi_ref = np.full(grad.size, np.inf, dtype=float)
                free_ref = np.ones(grad.size, dtype=bool)
            else:
                x_ref, bounds_ref = checked_bounds
                with np.errstate(over="ignore", under="ignore"):
                    lo_ref = np.array(
                        [
                            -np.inf if ub_i is None else float(x_ref[i]) - float(ub_i)
                            for i, (_lb_i, ub_i) in enumerate(bounds_ref)
                        ],
                        dtype=float,
                    )
                    hi_ref = np.array(
                        [
                            np.inf if lb_i is None else float(x_ref[i]) - float(lb_i)
                            for i, (lb_i, _ub_i) in enumerate(bounds_ref)
                        ],
                        dtype=float,
                    )
                r_cur = _exact_linear_residual(
                    grad, active_constraint_matrix, u_best_active
                )
                if scale_r == 1.0:
                    r_cur_sc = r_cur
                else:
                    with np.errstate(over="ignore"):
                        r_cur_sc = r_cur / scale_r
                free_ref = (r_cur_sc > lo_ref) & (r_cur_sc < hi_ref)
            if np.any(free_ref):
                u_ref = _iterative_refine_free_rows(
                    grad,
                    active_constraint_matrix,
                    constraint_slack,
                    lo_ref,
                    hi_ref,
                    free_ref,
                    u_best_active,
                    complementarity_tol,
                    residual_scale=scale_r,
                    preserve_stationarity=(stationarity_tol is None),
                )
                stat_ref, comp_ref = _metrics(u_ref)
                if _is_better_metrics(stat_ref, comp_ref, stat_cur, comp_cur):
                    u_best = u_ref

    return _witness(u_best)


class _BudgetExhausted(Exception):
    """The hard physics-evaluation budget would be exceeded."""


class _NonFinitePhysics(Exception):
    """An evaluation returned a non-finite objective or constraint."""


def _validate_base_bounds(base_bounds, dimension: int):
    if base_bounds is None:
        return (
            np.full(dimension, -np.inf, dtype=float),
            np.full(dimension, np.inf, dtype=float),
            None,
        )
    normalized = _normalize_base_bounds(base_bounds, dimension)
    lower = np.empty(dimension, dtype=float)
    upper = np.empty(dimension, dtype=float)
    witness_bounds = []
    for index, (lo_f, hi_f) in enumerate(normalized):
        lower[index] = lo_f
        upper[index] = hi_f
        witness_bounds.append(
            (
                None if lo_f == -np.inf else lo_f,
                None if hi_f == np.inf else hi_f,
            )
        )
    return lower, upper, witness_bounds


def _candidate_margined_violation(
    smooth_values,
    hard_values,
    hard_max_violation: float,
    margins,
    smooth_indices,
) -> float:
    """Rank a candidate with both smooth and hard margin channels.

    Topological rows are excluded here: their smooth surrogates are not part
    of the smooth feasibility contract, and their hard values are certified
    separately by the topological gate.
    """
    smooth = np.asarray(smooth_values, dtype=float).reshape(-1)
    hard = np.asarray(hard_values, dtype=float).reshape(-1)
    margin_arr = np.asarray(margins, dtype=float).reshape(-1)
    smooth_idx = np.asarray(smooth_indices, dtype=int).reshape(-1)
    if smooth_idx.size > 0:
        with np.errstate(over="ignore", under="ignore"):
            smooth_eff = _max_violation(
                smooth[smooth_idx] + margin_arr[smooth_idx]
            )
            hard_eff = _max_violation(
                hard[smooth_idx] + margin_arr[smooth_idx]
            )
    else:
        smooth_eff = 0.0
        hard_eff = 0.0
    return max(smooth_eff, hard_eff, float(hard_max_violation))


def _prefer_sqp_candidate(
    alm_margined_ok: bool,
    sqp_margined_ok: bool,
    alm_physical_ok: bool,
    sqp_physical_ok: bool,
    alm_topo_ok: bool,
    sqp_topo_ok: bool,
    alm_objective: float,
    sqp_objective: float,
    alm_success: bool,
    sqp_success: bool,
    alm_hard_max_violation: float,
    sqp_hard_max_violation: float,
    alm_eff_viol: float,
    sqp_eff_viol: float,
) -> bool:
    """Return ``True`` when the SQP candidate should be selected."""
    sqp_wins_tie = (
        sqp_objective == alm_objective
        and sqp_success
        and not alm_success
    )
    if alm_margined_ok and sqp_margined_ok:
        if alm_success and not sqp_success:
            return False
        return bool(sqp_objective < alm_objective or sqp_wins_tie)
    if sqp_margined_ok:
        return True
    if alm_margined_ok:
        return False
    if alm_physical_ok and sqp_physical_ok:
        if alm_success and not sqp_success:
            return False
        return bool(sqp_objective < alm_objective or sqp_wins_tie)
    if sqp_physical_ok:
        return True
    if alm_physical_ok:
        return False
    if alm_topo_ok != sqp_topo_ok:
        return bool(sqp_topo_ok)
    if sqp_eff_viol < alm_eff_viol:
        return True
    if sqp_eff_viol > alm_eff_viol:
        return False
    if sqp_hard_max_violation < alm_hard_max_violation:
        return True
    return False


def _physics_arrays(physics, dimension: int, count: int) -> Dict[str, object]:
    if not isinstance(physics, ALMPhysics):
        raise TypeError("evaluate_physics must return an ALMPhysics instance")
    if not _is_real_scalar(physics.base_value):
        raise ValueError("ALMPhysics.base_value must be a real scalar")
    objective = float(physics.base_value)
    grad = _real_array(
        "ALMPhysics.base_grad", physics.base_grad, allow_nonfinite=True
    )
    values = _real_array(
        "ALMPhysics.constraint_values",
        physics.constraint_values,
        allow_nonfinite=True,
    )
    if grad.ndim != 1 or grad.shape != (dimension,):
        raise ValueError(
            "ALMPhysics.base_grad shape %s does not match (%d,)"
            % (grad.shape, dimension)
        )
    if values.ndim != 1 or values.shape != (count,):
        raise ValueError(
            "ALMPhysics.constraint_values shape %s does not match (%d,)"
            % (values.shape, count)
        )
    rows = []
    for index, raw_grad in enumerate(physics.constraint_grads):
        row = _real_array(
            "ALMPhysics.constraint_grads[%d]" % index,
            raw_grad,
            allow_nonfinite=True,
        )
        if row.ndim != 1 or row.shape != (dimension,):
            raise ValueError(
                "ALMPhysics.constraint_grads[%d] shape %s does not match (%d,)"
                % (index, row.shape, dimension)
            )
        rows.append(row)
    if len(rows) != count:
        raise ValueError(
            "ALMPhysics.constraint_grads length %d does not match %d names"
            % (len(rows), count)
        )
    extras = physics.extras
    if "nonfinite_evaluation" in extras:
        nf_flag = extras["nonfinite_evaluation"]
        if not isinstance(nf_flag, (bool, np.bool_)):
            raise ValueError(
                "ALMPhysics.extras['nonfinite_evaluation'] must be a bool"
            )
    else:
        nf_flag = False
    if "search_step_success" in extras:
        step_ok = extras["search_step_success"]
        if not isinstance(step_ok, (bool, np.bool_)):
            raise ValueError(
                "ALMPhysics.extras['search_step_success'] must be a bool"
            )
    else:
        step_ok = True
    checked_extras = {}
    for key in (
        "hard_signed_constraint_values",
        "hard_violation_values",
        "hard_dual_update_values",
        "surrogate_signed_constraint_values",
        "feasibility_values",
        "dual_update_values",
    ):
        if key in extras:
            arr = _real_array(
                "extras[%r]" % (key,), extras[key], allow_nonfinite=True
            )
            if arr.ndim != 1 or arr.shape != (count,):
                raise ValueError(
                    "extras[%r] shape %s does not match (%d,)"
                    % (key, arr.shape, count)
                )
            checked_extras[key] = arr

    if bool(nf_flag):
        raise _NonFinitePhysics("evaluate_physics flagged a non-finite evaluation")
    if not bool(step_ok):
        raise _NonFinitePhysics("evaluate_physics flagged a failed search step")
    hard_values, hard_violation_values, _ = _hard_channels(physics)
    surrogate_values = checked_extras.get(
        "surrogate_signed_constraint_values", values
    )
    finite = (
        np.isfinite(objective)
        and np.all(np.isfinite(grad))
        and np.all(np.isfinite(values))
        and np.all(np.isfinite(hard_values))
        and np.all(np.isfinite(hard_violation_values))
        and all(np.all(np.isfinite(row)) for row in rows)
        and all(np.all(np.isfinite(arr)) for arr in checked_extras.values())
    )
    if not finite:
        raise _NonFinitePhysics("evaluation is not finite")
    hard_max_violation = _max_violation(hard_violation_values)
    return {
        "objective": objective,
        "grad": grad,
        "values": values,
        "surrogate_values": surrogate_values,
        "has_explicit_surrogate": "surrogate_signed_constraint_values" in extras,
        "hard_values": hard_values,
        "hard_violation_values": hard_violation_values,
        "hard_max_violation": hard_max_violation,
        "grads": rows,
    }


def _intersect_box(
    lower: np.ndarray, upper: np.ndarray, z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse a numerically empty intersection onto ``z`` (which lies in it)."""
    box_lo = np.minimum(lower, z)
    box_hi = np.maximum(upper, z)
    return box_lo, box_hi


@set_module("simsopt_alm.sqp")
def minimize_boxed_sqp(
    x0,
    constraint_names,
    evaluate_physics,
    settings=None,
    *,
    variable_scales=None,
    base_bounds=None,
    constraint_margins=None,
    topological_constraint_indices=(),
    topological_check_fn=None,
    on_outer_step=None,
    inner_callback: Optional[Callable[[np.ndarray], None]] = None,
) -> SQPResult:
    """Minimize ``f`` over ``g <= 0`` with safeguarded sequential SLSQP.

    ``evaluate_physics(x) -> ALMPhysics`` deduplicates consecutive calls at the
    same physical point (e.g. SLSQP's separate objective, gradient, constraint
    and Jacobian callbacks); revisiting an earlier point after intervening
    evaluations re-evaluates it and counts toward ``max_physics_evals``.
    Topological rows never enter the SLSQP QP; they and
    ``topological_check_fn`` gate acceptance and incumbent certification.
    ``inner_callback`` receives a private physical-coordinate copy of each
    outer-accepted trust-box step; rejected SLSQP trials are not reported.
    """

    if settings is None:
        settings = SQPSettings()
    if not isinstance(settings, SQPSettings):
        raise TypeError("settings must be an SQPSettings instance")
    if not callable(evaluate_physics):
        raise TypeError("evaluate_physics must be callable")

    x0_array = _real_array("x0", x0)
    if x0_array.ndim != 1:
        raise ValueError("x0 must be one-dimensional")
    dimension = x0_array.size
    if not 1 <= dimension <= 10000:
        raise ValueError("x0 dimension must be in [1, 10000]")

    names_tuple = _validate_constraint_names(constraint_names)
    names = list(names_tuple)
    count = len(names)

    if variable_scales is None:
        scales = np.ones(dimension, dtype=float)
    else:
        scales = _real_array("variable_scales", variable_scales)
        if scales.ndim != 1 or scales.shape != (dimension,):
            raise ValueError("variable_scales must be a 1D vector matching x0")
        if np.any(scales <= 0.0):
            raise ValueError("variable_scales must be finite and positive")
    scales = scales.astype(float, copy=True)

    base_lo, base_hi, witness_bounds = _validate_base_bounds(
        base_bounds, dimension
    )
    margins = _validate_margins(constraint_margins, count)

    topological_indices = _validate_topological_constraint_indices(
        topological_constraint_indices, count
    )
    topological = set(topological_indices)
    smooth_indices = tuple(index for index in range(count) if index not in topological)

    if topological_check_fn is not None and not callable(topological_check_fn):
        raise TypeError("topological_check_fn must be callable")
    if on_outer_step is not None and not callable(on_outer_step):
        raise TypeError("on_outer_step must be callable")
    if inner_callback is not None and not callable(inner_callback):
        raise ValueError("inner_callback must be callable or None")

    x0_projected = np.clip(x0_array, base_lo, base_hi)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        z0 = x0_projected / scales
        base_lo_z = base_lo / scales
        base_hi_z = base_hi / scales
    if not np.all(np.isfinite(z0)):
        raise ValueError("x0 overflowed to a non-finite value after coordinate scaling")
    if np.any(np.isfinite(base_lo) & ~np.isfinite(base_lo_z)) or np.any(
        np.isfinite(base_hi) & ~np.isfinite(base_hi_z)
    ):
        raise ValueError("base_bounds overflowed after coordinate scaling")
    smooth_idx_arr = np.asarray(smooth_indices, dtype=int)
    smooth_margins_arr = (
        margins[smooth_idx_arr] if smooth_idx_arr.size > 0 else np.zeros(0, dtype=float)
    )
    has_smooth_margins = bool(np.any(smooth_margins_arr > 0.0))

    def _to_physical(z_value: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            raw_phys = np.asarray(z_value, dtype=float) * scales
        return np.clip(raw_phys, base_lo, base_hi)

    def _solver_violations(entry_obj: dict) -> Tuple[float, float, float, float]:
        values_arr = np.asarray(entry_obj["values"], dtype=float)
        surrogate_arr = np.asarray(
            entry_obj.get("surrogate_values", values_arr), dtype=float
        )
        hard_arr = np.asarray(entry_obj["hard_values"], dtype=float)
        physical_hard_max = float(entry_obj["hard_max_violation"])
        if smooth_idx_arr.size > 0:
            physical_smooth_max = max(
                _max_violation(values_arr[smooth_idx_arr]),
                _max_violation(surrogate_arr[smooth_idx_arr]),
            )
            with np.errstate(over="ignore", under="ignore"):
                solver_smooth_max = max(
                    _max_violation(values_arr[smooth_idx_arr] + smooth_margins_arr),
                    _max_violation(
                        surrogate_arr[smooth_idx_arr] + smooth_margins_arr
                    ),
                )
                solver_hard_max = max(
                    _max_violation(hard_arr[smooth_idx_arr] + smooth_margins_arr),
                    physical_hard_max,
                )
        else:
            physical_smooth_max = 0.0
            solver_smooth_max = 0.0
            solver_hard_max = physical_hard_max
        return (
            solver_smooth_max,
            solver_hard_max,
            physical_smooth_max,
            physical_hard_max,
        )

    state = {
        "n_evals": 0,
        "last_key": None,
        "last_z": None,
        "last_physics": None,
        "last_entry": None,
        "last_error": None,
        "current_lo": None,
        "current_hi": None,
        "strict_exceptions": True,
    }
    best_margined = {
        "x": None,
        "objective": np.inf,
        "physics": None,
        "entry": None,
    }
    best_physical = {
        "x": None,
        "objective": np.inf,
        "physics": None,
        "entry": None,
    }
    drift_limit = [np.inf]

    def _consider_best(x_phys: np.ndarray, physics: ALMPhysics, entry: dict) -> None:
        if not entry["topological_ok"] or entry["objective"] > drift_limit[0]:
            return
        solver_smooth, solver_hard, phys_smooth, phys_hard = _solver_violations(
            entry
        )
        if (
            max(solver_hard, solver_smooth) <= settings.feasibility_tol
            and entry["objective"] < best_margined["objective"]
        ):
            best_margined["x"] = x_phys.copy()
            best_margined["objective"] = float(entry["objective"])
            best_margined["physics"] = physics
            best_margined["entry"] = entry
        if (
            phys_hard <= settings.feasibility_tol
            and entry["objective"] < best_physical["objective"]
        ):
            best_physical["x"] = x_phys.copy()
            best_physical["objective"] = float(entry["objective"])
            best_physical["physics"] = physics
            best_physical["entry"] = entry

    def _topology_status(x_phys: np.ndarray, hard_values: np.ndarray):
        ok = True
        reasons = []
        if topological_check_fn is not None:
            function_ok, function_reason = _run_topological_check(
                topological_check_fn, x_phys
            )
            if not function_ok:
                ok = False
                reasons.append(function_reason)
        for index in topological_indices:
            if hard_values[index] > 0.0:
                ok = False
                reasons.append(
                    "topological constraint '%s' violated (g=%.6g)"
                    % (names[index], float(hard_values[index]))
                )
        return ok, "; ".join(reason for reason in reasons if reason)

    def _evaluate_at_z(z_value):
        z_array = np.asarray(z_value, dtype=float).reshape(-1)
        if z_array.size != dimension:
            raise ValueError("SLSQP passed a point with the wrong dimension")
        if not np.all(np.isfinite(z_array)):
            raise _NonFinitePhysics("SLSQP passed a non-finite point")
        z_eval = np.clip(z_array, state["current_lo"], state["current_hi"])
        x_phys = _to_physical(z_eval)
        if not np.all(np.isfinite(x_phys)):
            raise _NonFinitePhysics("trial point overflowed physical coordinates")
        key = (dimension, x_phys.tobytes())
        if state["last_key"] == key:
            if state["last_error"] is not None:
                raise _NonFinitePhysics(state["last_error"])
            return z_eval, state["last_physics"]

        budget = settings.max_physics_evals
        if budget is not None and state["n_evals"] >= int(budget):
            raise _BudgetExhausted("physics evaluation budget exhausted")
        state["n_evals"] += 1
        try:
            physics = evaluate_physics(x_phys.copy())
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            if state["strict_exceptions"]:
                raise
            state["last_key"] = key
            state["last_z"] = z_eval.copy()
            state["last_physics"] = None
            state["last_entry"] = None
            state["last_error"] = str(exc)
            raise _NonFinitePhysics(str(exc)) from exc
        try:
            arrays = _physics_arrays(physics, dimension, count)
        except _NonFinitePhysics as exc:
            state["last_key"] = key
            state["last_z"] = z_eval.copy()
            state["last_physics"] = None
            state["last_entry"] = None
            state["last_error"] = str(exc)
            raise
        hard_values = np.asarray(arrays["hard_values"], dtype=float)
        topological_ok, topological_reason = _topology_status(
            x_phys, hard_values
        )
        entry = dict(arrays)
        entry["topological_ok"] = bool(topological_ok)
        entry["topological_reason"] = topological_reason

        state["last_key"] = key
        state["last_z"] = z_eval.copy()
        state["last_physics"] = physics
        state["last_entry"] = entry
        state["last_error"] = None
        return z_eval, physics

    # Evaluate and certify the (box-projected) initial point.
    with np.errstate(over="ignore", under="ignore"):
        state["current_lo"] = np.minimum(
            np.maximum(base_lo_z, z0 - (settings.global_step_box or np.inf)), z0
        )
        state["current_hi"] = np.maximum(
            np.minimum(base_hi_z, z0 + (settings.global_step_box or np.inf)), z0
        )
    try:
        _, initial_physics = _evaluate_at_z(z0)
    except _NonFinitePhysics as exc:
        raise ValueError("non-finite ALMPhysics at the initial point: %s" % exc)
    state["strict_exceptions"] = False
    initial_entry = state["last_entry"]
    init_solver_smooth, init_solver_hard, _, _ = _solver_violations(initial_entry)
    if not (np.isfinite(init_solver_smooth) and np.isfinite(init_solver_hard)):
        raise ValueError(
            "margined constraint values overflowed float64 at the initial point"
        )
    initial_objective = float(initial_entry["objective"])
    initial_reference = (
        max(abs(initial_objective), float(settings.objective_scale_floor))
        if settings.dynamic_objective_scale
        else 1.0
    )
    eff_stationarity_tol = float(settings.stationarity_tol)
    eff_comp_tol = float(settings.feasibility_tol)
    shifted_comp_tol = eff_comp_tol * min(1.0, initial_reference)
    if settings.max_objective_drift is not None:
        with np.errstate(over="ignore", under="ignore"):
            drift_limit[0] = initial_objective + abs(initial_objective) * float(
                settings.max_objective_drift
            )
    _consider_best(_to_physical(z0), initial_physics, initial_entry)

    z_current = z0.copy()
    current_physics = initial_physics
    current_entry = initial_entry
    current_topological_ok = bool(initial_entry["topological_ok"])
    current_hard_max = float(initial_entry["hard_max_violation"])

    last_accepted_z = z_current.copy()
    last_accepted_physics = current_physics
    last_accepted_entry = current_entry

    trust_radius = float(settings.trust_radius_init)
    history: List[SQPOuterRecord] = []
    accepted_steps = 0
    rejected_steps = 0
    total_nit = 0
    small_step_count = 0
    topology_limited = False
    termination_reason = ""
    termination_message = ""

    def _fit_witness(
        physics_obj: ALMPhysics,
        entry_obj: dict,
        x_phys: np.ndarray,
        *,
        apply_margins: bool,
        grad_scale: float,
        allow_nonfinite: bool = False,
    ):
        with np.errstate(over="ignore", under="ignore"):
            smooth_vals = (
                np.asarray(entry_obj["values"], dtype=float)[smooth_idx_arr]
                + (smooth_margins_arr if apply_margins else 0.0)
                if smooth_idx_arr.size > 0
                else np.zeros(0, dtype=float)
            )
            stat_tol_arg = (
                eff_stationarity_tol
                if apply_margins
                else eff_stationarity_tol * max(1.0, initial_reference)
            )
        if not np.isfinite(stat_tol_arg):
            stat_tol_arg = None
        if not np.all(np.isfinite(smooth_vals)):
            if allow_nonfinite:
                empty_u = np.zeros(count, dtype=float)
                empty_u.setflags(write=False)
                return _InternalWitness(
                    multipliers=empty_u,
                    stationarity_norm=float(np.inf),
                    complementarity_gap=float(np.inf),
                    max_violation=float(np.inf),
                    active_indices=(),
                )
            raise ValueError("margined constraint values overflowed float64")
        smooth_grads = tuple(
            physics_obj.constraint_grads[idx] for idx in smooth_indices
        )
        sub_witness = _fit_nonnegative_kkt_witness(
            np.asarray(physics_obj.base_grad, dtype=float),
            smooth_vals,
            smooth_grads,
            x=x_phys,
            base_bounds=witness_bounds,
            stationarity_tol=stat_tol_arg,
            complementarity_tol=(
                shifted_comp_tol if apply_margins else eff_comp_tol
            ),
            residual_scale=grad_scale,
            allow_nonfinite=allow_nonfinite,
        )
        full_multipliers = np.zeros(count, dtype=float)
        if smooth_idx_arr.size > 0:
            full_multipliers[smooth_idx_arr] = sub_witness.multipliers
        mapped_active = tuple(
            smooth_indices[idx] for idx in sub_witness.active_indices
        )
        if allow_nonfinite:
            full_multipliers.setflags(write=False)
            return _InternalWitness(
                multipliers=full_multipliers,
                stationarity_norm=sub_witness.stationarity_norm,
                complementarity_gap=sub_witness.complementarity_gap,
                max_violation=sub_witness.max_violation,
                active_indices=mapped_active,
            )
        return KKTWitness(
            multipliers=full_multipliers,
            stationarity_norm=sub_witness.stationarity_norm,
            complementarity_gap=sub_witness.complementarity_gap,
            max_violation=sub_witness.max_violation,
            active_indices=mapped_active,
        )

    def _shifted_witness(
        physics_obj: ALMPhysics, entry_obj: dict, x_phys: np.ndarray
    ):
        return _fit_witness(
            physics_obj,
            entry_obj,
            x_phys,
            apply_margins=True,
            grad_scale=initial_reference,
            allow_nonfinite=True,
        )

    def _has_signal_mismatch(
        entry_obj: dict, witness_obj: KKTWitness, *, apply_margins: bool
    ) -> bool:
        if smooth_idx_arr.size == 0:
            return False
        u_smooth = np.asarray(witness_obj.multipliers, dtype=float)[smooth_idx_arr]
        if not np.any(u_smooth > 0.0):
            return False
        smooth_vals = np.asarray(entry_obj["values"], dtype=float)[
            smooth_idx_arr
        ]
        surr_smooth = np.asarray(entry_obj["surrogate_values"], dtype=float)[
            smooth_idx_arr
        ]
        hard_smooth = np.asarray(entry_obj["hard_values"], dtype=float)[
            smooth_idx_arr
        ]
        if not np.any((smooth_vals != hard_smooth) | (surr_smooth != hard_smooth)):
            return False
        with np.errstate(over="ignore", under="ignore"):
            diff_sh = np.abs(smooth_vals - hard_smooth)
            diff_uh = np.abs(surr_smooth - hard_smooth)
        if np.any(
            (u_smooth > 0.0)
            & (np.maximum(diff_sh, diff_uh) > settings.feasibility_tol)
        ):
            return True
        if apply_margins:
            with np.errstate(over="ignore", under="ignore"):
                hard_m = hard_smooth + smooth_margins_arr
                surr_m = surr_smooth + smooth_margins_arr
            hard_comp = _complementarity_dot(
                u_smooth,
                np.maximum(0.0, -hard_m),
            )
            surr_comp = _complementarity_dot(
                u_smooth,
                np.maximum(0.0, -surr_m),
            )
            return max(hard_comp, surr_comp) > shifted_comp_tol
        hard_comp = _complementarity_dot(u_smooth, np.maximum(0.0, -hard_smooth))
        surr_comp = _complementarity_dot(u_smooth, np.maximum(0.0, -surr_smooth))
        return max(hard_comp, surr_comp) > eff_comp_tol

    def _is_sqp_converged(
        physics_obj: ALMPhysics, entry_obj: dict, x_phys: np.ndarray
    ) -> bool:
        if not entry_obj["topological_ok"]:
            return False
        s_smooth, s_hard, _, _ = _solver_violations(entry_obj)
        if max(s_hard, s_smooth) > settings.feasibility_tol:
            return False
        shifted_w = _shifted_witness(physics_obj, entry_obj, x_phys)
        if (
            not np.isfinite(shifted_w.stationarity_norm)
            or shifted_w.stationarity_norm > eff_stationarity_tol
            or not np.isfinite(shifted_w.complementarity_gap)
            or shifted_w.complementarity_gap > shifted_comp_tol
        ):
            return False
        if _has_signal_mismatch(entry_obj, shifted_w, apply_margins=True):
            return False
        if not has_smooth_margins:
            phys_w = _fit_witness(
                physics_obj,
                entry_obj,
                x_phys,
                apply_margins=False,
                grad_scale=1.0,
            )
            if phys_w.complementarity_gap > eff_comp_tol:
                return False
            if _has_signal_mismatch(entry_obj, phys_w, apply_margins=False):
                return False
        return True

    def _box_for(z_center: np.ndarray):
        with np.errstate(over="ignore", under="ignore"):
            lower = np.maximum(base_lo_z, z_center - trust_radius)
            upper = np.minimum(base_hi_z, z_center + trust_radius)
            if settings.global_step_box is not None:
                lower = np.maximum(lower, z0 - float(settings.global_step_box))
                upper = np.minimum(upper, z0 + float(settings.global_step_box))
        return _intersect_box(lower, upper, z_center)

    for outer_step in range(int(settings.max_outer_steps)):
        state["current_lo"], state["current_hi"] = _box_for(z_current)
        used_radius = trust_radius

        current_x_phys = _to_physical(z_current)
        current_solver_smooth, current_solver_hard, _, _ = _solver_violations(
            current_entry
        )
        if _is_sqp_converged(current_physics, current_entry, current_x_phys):
            termination_reason = "converged"
            termination_message = "hard-feasible, topologically valid KKT point"
            break

        if settings.dynamic_objective_scale:
            reference = max(
                abs(float(current_entry["objective"])),
                float(settings.objective_scale_floor),
            )
        else:
            reference = 1.0
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            objective_factor = 1.0 / reference
            current_solver_viol = max(current_solver_hard, current_solver_smooth)
            current_merit = (
                float(current_entry["objective"]) * objective_factor
                + settings.merit_penalty * current_solver_viol
            )

        smooth_margin = (
            np.asarray([margins[index] for index in smooth_indices], dtype=float)
            if smooth_indices
            else np.zeros(0, dtype=float)
        )

        def _objective(z_value):
            _, physics = _evaluate_at_z(z_value)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                val = float(physics.base_value) * objective_factor
            if not np.isfinite(val):
                raise _NonFinitePhysics("scaled objective overflowed")
            return val

        def _objective_jac(z_value):
            _, physics = _evaluate_at_z(z_value)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                jac_val = (
                    np.asarray(physics.base_grad, dtype=float).reshape(-1)
                    * scales
                    * objective_factor
                )
            if not np.all(np.isfinite(jac_val)):
                raise _NonFinitePhysics("scaled objective gradient overflowed")
            return jac_val

        if smooth_indices:
            def _constraint_fun(z_value):
                _, physics = _evaluate_at_z(z_value)
                values = np.asarray(
                    physics.constraint_values, dtype=float
                ).reshape(-1)
                with np.errstate(over="ignore", under="ignore"):
                    c_val = -(
                        values[np.asarray(smooth_indices, dtype=int)]
                        + smooth_margin
                    )
                if not np.all(np.isfinite(c_val)):
                    raise _NonFinitePhysics("margined constraint value overflowed")
                return c_val

            def _constraint_jac(z_value):
                _, physics = _evaluate_at_z(z_value)
                rows = np.asarray(
                    [
                        np.asarray(physics.constraint_grads[index], dtype=float)
                        for index in smooth_indices
                    ],
                    dtype=float,
                )
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    jac_c = -(rows * scales[np.newaxis, :])
                if not np.all(np.isfinite(jac_c)):
                    raise _NonFinitePhysics("scaled constraint Jacobian overflowed")
                return jac_c

            constraints = (
                {
                    "type": "ineq",
                    "fun": _constraint_fun,
                    "jac": _constraint_jac,
                },
            )
        else:
            constraints = ()

        bounds = [
            (float(lower), float(upper))
            for lower, upper in zip(state["current_lo"], state["current_hi"])
        ]

        status = -1
        nit = 0
        step_norm = 0.0
        candidate_entry = None
        candidate_z = z_current
        accepted = False
        reason = ""
        try:
            slsqp_result = minimize(
                _objective,
                z_current,
                jac=_objective_jac,
                bounds=bounds,
                constraints=constraints,
                method="SLSQP",
                options={
                    "maxiter": int(settings.slsqp_maxiter_per_step),
                    "ftol": float(settings.slsqp_ftol),
                    "disp": False,
                },
            )
            status = int(getattr(slsqp_result, "status", -1))
            nit = int(getattr(slsqp_result, "nit", 0) or 0)
            total_nit += nit
            try:
                candidate_z, candidate_physics = _evaluate_at_z(slsqp_result.x)
            except _NonFinitePhysics as exc:
                reason = "non-finite candidate: %s" % exc
            else:
                with np.errstate(over="ignore", under="ignore"):
                    step_norm = _safe_l2_norm(candidate_z - z_current)
                if not np.isfinite(step_norm):
                    step_norm = 0.0
                    reason = "non-finite candidate step norm"
                else:
                    candidate_entry = state["last_entry"]
                    candidate_topological = bool(candidate_entry["topological_ok"])
                    (
                        candidate_solver_smooth,
                        candidate_solver_hard,
                        _,
                        _,
                    ) = _solver_violations(candidate_entry)
                    candidate_solver_viol = max(
                        candidate_solver_hard, candidate_solver_smooth
                    )
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        candidate_merit = (
                            float(candidate_entry["objective"]) * objective_factor
                            + settings.merit_penalty * candidate_solver_viol
                        )
                        merit_tol = 1e-12 * max(
                            1.0, abs(current_merit), abs(candidate_merit)
                        )
                    if np.isfinite(current_solver_viol):
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            req_viol = current_solver_viol - max(
                                1e-12, 1e-4 * current_solver_viol
                            )
                        feasibility_progress = (
                            current_solver_viol > settings.feasibility_tol
                            and (
                                candidate_solver_viol <= settings.feasibility_tol
                                or candidate_solver_viol <= req_viol
                            )
                        )
                    else:
                        feasibility_progress = bool(
                            np.isfinite(candidate_solver_viol)
                        )
                    if not candidate_topological:
                        reason = (
                            "topology gate: "
                            + (candidate_entry["topological_reason"] or "violated")
                        )
                        topology_limited = True
                    elif (
                        drift_limit[0] < np.inf
                        and float(candidate_entry["objective"]) > drift_limit[0]
                    ):
                        reason = "objective drift exceeds max_objective_drift"
                    elif not feasibility_progress and (
                        not np.isfinite(candidate_merit)
                        or candidate_merit > current_merit + merit_tol
                    ):
                        reason = (
                            "merit increase (%.6g > %.6g)"
                            % (candidate_merit, current_merit)
                        )
                    elif step_norm <= _TINY * max(
                        1.0, _safe_l2_norm(z_current)
                    ):
                        if (
                            status == 0
                            and max(candidate_solver_hard, candidate_solver_smooth)
                            <= settings.feasibility_tol
                            and candidate_topological
                        ):
                            accepted = True
                            reason = "accepted stationary step"
                            small_step_count = 2
                        else:
                            reason = (
                                "no-progress step before certification "
                                "(SLSQP status %d)" % status
                            )
                    else:
                        accepted = True
                        reason = "accepted"
        except _BudgetExhausted as exc:
            reason = str(exc)
            rejected_steps += 1
            record = SQPOuterRecord(
                outer_step=outer_step,
                trust_radius=used_radius,
                objective=float(current_entry["objective"]),
                smooth_max_violation=_max_violation(
                    np.asarray(
                        [
                            current_entry["values"][index]
                            for index in smooth_indices
                        ],
                        dtype=float,
                    )
                )
                if smooth_indices
                else 0.0,
                hard_max_violation=current_hard_max,
                topological_ok=current_topological_ok,
                accepted=False,
                slsqp_status=status,
                slsqp_nit=nit,
                physics_evals_total=int(state["n_evals"]),
                step_norm_scaled=0.0,
                reason=reason,
            )
            history.append(record)
            if on_outer_step is not None:
                on_outer_step(record)
            termination_reason = "physics_budget_exhausted"
            termination_message = reason
            break
        except _NonFinitePhysics as exc:
            reason = "non-finite trial evaluation: %s" % exc

        if candidate_entry is not None:
            smooth_values = np.asarray(
                [candidate_entry["values"][index] for index in smooth_indices],
                dtype=float,
            )
            record = SQPOuterRecord(
                outer_step=outer_step,
                trust_radius=used_radius,
                objective=float(candidate_entry["objective"]),
                smooth_max_violation=_max_violation(smooth_values)
                if smooth_indices
                else 0.0,
                hard_max_violation=float(
                    candidate_entry["hard_max_violation"]
                ),
                topological_ok=bool(candidate_entry["topological_ok"]),
                accepted=bool(accepted),
                slsqp_status=status,
                slsqp_nit=nit,
                physics_evals_total=int(state["n_evals"]),
                step_norm_scaled=float(step_norm),
                reason=reason,
            )
        else:
            record = SQPOuterRecord(
                outer_step=outer_step,
                trust_radius=used_radius,
                objective=float(current_entry["objective"]),
                smooth_max_violation=_max_violation(
                    np.asarray(
                        [
                            current_entry["values"][index]
                            for index in smooth_indices
                        ],
                        dtype=float,
                    )
                )
                if smooth_indices
                else 0.0,
                hard_max_violation=current_hard_max,
                topological_ok=current_topological_ok,
                accepted=False,
                slsqp_status=status,
                slsqp_nit=nit,
                physics_evals_total=int(state["n_evals"]),
                step_norm_scaled=float(step_norm),
                reason=reason or "no candidate",
            )
        history.append(record)
        if on_outer_step is not None:
            on_outer_step(record)

        if accepted and candidate_entry is not None:
            z_current = candidate_z
            current_physics = candidate_physics
            current_entry = candidate_entry
            current_topological_ok = bool(candidate_entry["topological_ok"])
            current_hard_max = float(candidate_entry["hard_max_violation"])
            topology_limited = False
            last_accepted_z = z_current.copy()
            last_accepted_physics = current_physics
            last_accepted_entry = current_entry
            accepted_x_phys = _to_physical(z_current)
            if inner_callback is not None:
                inner_callback(np.array(accepted_x_phys, dtype=float, copy=True))
            _consider_best(accepted_x_phys, current_physics, current_entry)
            accepted_steps += 1
            if step_norm <= 1e-10 * max(1.0, _safe_l2_norm(z_current)):
                small_step_count += 1
            else:
                small_step_count = 0
            if step_norm >= 0.5 * used_radius:
                trust_radius = min(
                    float(settings.trust_radius_max),
                    used_radius * float(settings.trust_radius_grow),
                )
            (
                accepted_solver_smooth,
                accepted_solver_hard,
                _,
                _,
            ) = _solver_violations(current_entry)
            if (
                max(accepted_solver_hard, accepted_solver_smooth)
                <= settings.feasibility_tol
                and current_topological_ok
                and small_step_count >= 2
            ):
                with np.errstate(over="ignore", under="ignore"):
                    step_from_x0 = float(np.max(np.abs(z_current - z0)))
                global_box_tol = (
                    max(1e-12, 1e-8 * float(settings.global_step_box))
                    if settings.global_step_box is not None
                    else 0.0
                )
                global_box_active = (
                    settings.global_step_box is not None
                    and step_from_x0 > 0.0
                    and step_from_x0
                    >= float(settings.global_step_box) - global_box_tol
                )
                if _is_sqp_converged(
                    current_physics, current_entry, accepted_x_phys
                ):
                    termination_reason = "converged"
                    termination_message = (
                        "hard-feasible topological point with vanishing trust-box steps"
                    )
                elif global_box_active:
                    termination_reason = "global_box_limited"
                    termination_message = (
                        "stopped at global_step_box boundary before reaching KKT stationarity"
                    )
                else:
                    termination_reason = "step_stall"
                    termination_message = (
                        "vanishing trust-box steps before reaching KKT stationarity"
                    )
                break
            if (
                outer_step == int(settings.max_outer_steps) - 1
                and _is_sqp_converged(
                    current_physics, current_entry, accepted_x_phys
                )
            ):
                termination_reason = "converged"
                termination_message = (
                    "hard-feasible, topologically valid KKT point"
                )
                break
        else:
            rejected_steps += 1
            trust_radius = used_radius * float(settings.trust_radius_shrink)
            if trust_radius < float(settings.trust_radius_min):
                floor_x_phys = _to_physical(z_current)
                if _is_sqp_converged(
                    current_physics, current_entry, floor_x_phys
                ):
                    termination_reason = "converged"
                    termination_message = (
                        "trust radius floor reached at a certified KKT point"
                    )
                elif topology_limited:
                    termination_reason = "topology_limited"
                    termination_message = (
                        "trust radius fell below trust_radius_min at a topological barrier"
                    )
                else:
                    termination_reason = "trust_radius_floor"
                    termination_message = (
                        "trust radius fell below trust_radius_min"
                    )
                break
    else:
        termination_reason = "max_outer_steps"
        termination_message = "maximum number of trust-box rounds reached"

    if not termination_reason:
        termination_reason = "max_outer_steps"
        termination_message = "maximum number of trust-box rounds reached"

    last_x = _to_physical(last_accepted_z)
    last_objective = float(last_accepted_entry["objective"])

    selected_best = (
        best_margined if best_margined["x"] is not None else best_physical
    )
    if termination_reason != "converged" and selected_best["x"] is not None:
        use_margined = best_margined["x"] is not None
        (
            last_solver_smooth,
            last_solver_hard,
            _,
            last_phys_hard,
        ) = _solver_violations(last_accepted_entry)
        last_is_same_tier = bool(
            last_accepted_entry["topological_ok"]
            and last_objective <= drift_limit[0]
            and (
                max(last_solver_hard, last_solver_smooth)
                <= settings.feasibility_tol
                if use_margined
                else last_phys_hard <= settings.feasibility_tol
            )
        )
        should_restore = (
            not last_is_same_tier
            or float(selected_best["objective"]) < last_objective
        )
        if should_restore:
            returned_x = np.asarray(selected_best["x"], dtype=float).copy()
            returned_entry = selected_best["entry"]
            returned_physics = selected_best["physics"]
            restored = not np.array_equal(returned_x, last_x)
            restored_reason = (
                "best certified hard-feasible topological incumbent"
                if restored
                else None
            )
        else:
            returned_x = last_x.copy()
            returned_entry = last_accepted_entry
            returned_physics = last_accepted_physics
            restored = False
            restored_reason = None
    else:
        returned_x = last_x.copy()
        returned_entry = last_accepted_entry
        returned_physics = last_accepted_physics
        restored = False
        restored_reason = None

    witness = _fit_witness(
        returned_physics,
        returned_entry,
        returned_x,
        apply_margins=False,
        grad_scale=1.0,
    )
    shifted_returned_witness = _shifted_witness(
        returned_physics, returned_entry, returned_x
    )
    hard_values = np.asarray(returned_entry["hard_values"], dtype=float)
    values = np.asarray(returned_entry["values"], dtype=float)
    (
        ret_solver_smooth,
        ret_solver_hard,
        _ret_phys_smooth,
        ret_phys_hard,
    ) = _solver_violations(returned_entry)
    success = bool(
        termination_reason == "converged"
        and max(ret_solver_hard, ret_solver_smooth) <= settings.feasibility_tol
        and returned_entry["topological_ok"]
        and shifted_returned_witness.stationarity_norm <= eff_stationarity_tol
        and shifted_returned_witness.complementarity_gap <= shifted_comp_tol
        and not _has_signal_mismatch(
            returned_entry, shifted_returned_witness, apply_margins=True
        )
        and (
            has_smooth_margins
            or (
                witness.complementarity_gap <= eff_comp_tol
                and not _has_signal_mismatch(
                    returned_entry, witness, apply_margins=False
                )
            )
        )
    )

    return SQPResult(
        x=returned_x,
        success=success,
        termination_reason=termination_reason,
        message=termination_message,
        objective=float(returned_entry["objective"]),
        constraint_names=names_tuple,
        constraint_values=values,
        hard_constraint_values=hard_values,
        max_violation=ret_phys_hard,
        hard_max_violation=ret_phys_hard,
        topological_ok=bool(returned_entry["topological_ok"]),
        kkt_witness=witness,
        nit=int(total_nit),
        outer_steps=len(history),
        n_physics_evals=int(state["n_evals"]),
        accepted_steps=int(accepted_steps),
        rejected_steps=int(rejected_steps),
        restored_best_feasible=bool(restored),
        restored_best_feasible_reason=restored_reason,
        history=tuple(history),
        last_x=last_x,
        last_objective=last_objective,
    )


@set_module("simsopt_alm.sqp")
@dataclass(frozen=True)
class HybridALMSQPResult:
    """Result of an adaptive-ALM global phase followed by boxed-SQP polish.

    ``selected`` names which phase supplied the returned certified iterate
    (``"alm"`` or ``"sqp"``); the polish phase never replaces a certified
    hard-feasible, topologically valid ALM iterate with a worse or uncertified
    design.
    """

    x: np.ndarray
    selected: str
    success: bool
    termination_reason: str
    objective: float
    hard_max_violation: float
    topological_ok: bool
    n_physics_evals: int
    alm_result: AdaptiveALMResult
    sqp_result: Optional[SQPResult]

    def __post_init__(self) -> None:
        x_arr = _real_array("HybridALMSQPResult.x", self.x, expected_ndim=1)
        if x_arr.size == 0:
            raise ValueError("HybridALMSQPResult.x must be nonempty")
        owned_x = np.array(x_arr, dtype=float, copy=True)
        owned_x.setflags(write=False)
        object.__setattr__(self, "x", owned_x)
        if not isinstance(self.selected, str) or self.selected not in ("alm", "sqp"):
            raise ValueError("HybridALMSQPResult.selected must be 'alm' or 'sqp'")
        for name in ("success", "topological_ok"):
            val_b = getattr(self, name)
            if not isinstance(val_b, (bool, np.bool_)):
                raise ValueError(f"HybridALMSQPResult.{name} must be bool")
            object.__setattr__(self, name, bool(val_b))
        if not isinstance(self.termination_reason, str):
            raise ValueError("HybridALMSQPResult.termination_reason must be str")
        object.__setattr__(
            self,
            "objective",
            _finite_float("HybridALMSQPResult.objective", self.objective),
        )
        object.__setattr__(
            self,
            "hard_max_violation",
            _nonnegative_float(
                "HybridALMSQPResult.hard_max_violation", self.hard_max_violation
            ),
        )
        object.__setattr__(
            self,
            "n_physics_evals",
            _finite_int(
                "HybridALMSQPResult.n_physics_evals", self.n_physics_evals, 0
            ),
        )
        if not isinstance(self.alm_result, AdaptiveALMResult):
            raise ValueError(
                "HybridALMSQPResult.alm_result must be an AdaptiveALMResult"
            )
        if self.sqp_result is not None and not isinstance(
            self.sqp_result, SQPResult
        ):
            raise ValueError(
                "HybridALMSQPResult.sqp_result must be an SQPResult or None"
            )


@set_module("simsopt_alm.sqp")
def minimize_alm_sqp_hybrid(
    x0,
    constraint_names: Sequence[str],
    evaluate_physics: Callable[[np.ndarray], ALMPhysics],
    *,
    alm_settings: Optional[AdaptiveALMSettings] = None,
    sqp_settings: Optional[SQPSettings] = None,
    alm_eval_fraction: float = 0.65,
    max_physics_evals: Optional[int] = None,
    variable_scales=None,
    base_bounds=None,
    constraint_margins=None,
    topological_constraint_indices: Sequence[int] = (),
    topological_check_fn: Optional[Callable[[np.ndarray], Tuple[bool, str]]] = None,
    inner_callback: Optional[Callable[[np.ndarray], None]] = None,
) -> HybridALMSQPResult:
    """Run adaptive-scale PHR ALM and polish its incumbent with boxed SQP.

    Splits ``max_physics_evals`` between the ALM and SQP phases (when given)
    and returns whichever phase produced the lower-objective certified
    hard-feasible, topologically valid iterate (preferring margined-feasible
    incumbents when ``constraint_margins`` is given).  Both phases receive the
    same margins and topological rows; ``inner_callback`` receives every
    accepted inner L-BFGS-B iterate during ALM and every outer-accepted trust
    step during SQP.
    """
    names = _validate_constraint_names(constraint_names)
    count = len(names)
    margins = _validate_margins(constraint_margins, count)
    topological_indices = _validate_topological_constraint_indices(
        topological_constraint_indices, count
    )
    topological = set(topological_indices)
    smooth_indices = tuple(
        index for index in range(count) if index not in topological
    )
    if topological_check_fn is not None and not callable(topological_check_fn):
        raise TypeError("topological_check_fn must be callable")
    if inner_callback is not None and not callable(inner_callback):
        raise ValueError("inner_callback must be callable or None")

    fraction = _finite_float("alm_eval_fraction", alm_eval_fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError("alm_eval_fraction must lie in (0, 1]")
    if max_physics_evals is not None:
        total_budget = _finite_int("max_physics_evals", max_physics_evals, minimum=1)
    else:
        total_budget = None

    alm_cfg = AdaptiveALMSettings() if alm_settings is None else alm_settings
    if not isinstance(alm_cfg, AdaptiveALMSettings):
        raise TypeError("alm_settings must be an AdaptiveALMSettings instance")
    sqp_cfg = SQPSettings() if sqp_settings is None else sqp_settings
    if not isinstance(sqp_cfg, SQPSettings):
        raise TypeError("sqp_settings must be an SQPSettings instance")

    if total_budget is not None:
        with np.errstate(over="ignore", under="ignore"):
            raw_alm_budget = total_budget * fraction
        if not np.isfinite(raw_alm_budget):
            raise ValueError("max_physics_evals * alm_eval_fraction overflowed")
        alm_budget = max(1, int(round(raw_alm_budget)))
        if alm_cfg.max_physics_evals is not None:
            alm_budget = min(alm_budget, int(alm_cfg.max_physics_evals))
        alm_cfg = replace(alm_cfg, max_physics_evals=alm_budget)

    surrogate_by_x: Dict[bytes, Optional[np.ndarray]] = {}

    def _x_cache_key(x_val: np.ndarray) -> bytes:
        return (np.asarray(x_val, dtype=float).reshape(-1) + 0.0).tobytes()

    def _tracked_physics(x_val: np.ndarray) -> ALMPhysics:
        x_key = _x_cache_key(x_val)
        phys = evaluate_physics(x_val)
        if isinstance(phys, ALMPhysics):
            if "surrogate_signed_constraint_values" in phys.extras:
                try:
                    surr_arr = np.asarray(
                        phys.extras["surrogate_signed_constraint_values"],
                        dtype=float,
                    ).reshape(-1)
                    if surr_arr.size == count and np.all(np.isfinite(surr_arr)):
                        surrogate_by_x[x_key] = surr_arr.copy()
                except (TypeError, ValueError):
                    pass
            else:
                surrogate_by_x[x_key] = None
        return phys

    if not callable(evaluate_physics):
        raise TypeError("evaluate_physics must be callable")
    x0_array = _real_array("x0", x0)
    if x0_array.ndim != 1 or x0_array.size == 0:
        raise ValueError("x0 must be a nonempty one-dimensional array")
    if x0_array.size > 10000:
        raise ValueError("x0 must have at most 10000 coordinates")
    x0_array.setflags(write=False)
    n_dof = int(x0_array.size)

    raw_normalized_bounds = _normalize_base_bounds(base_bounds, n_dof)
    normalized_bounds = (
        None if raw_normalized_bounds is None else tuple(raw_normalized_bounds)
    )
    if variable_scales is not None:
        scales_arr = _real_array("variable_scales", variable_scales)
        if scales_arr.ndim != 1 or scales_arr.shape != (n_dof,):
            raise ValueError(
                f"variable_scales shape {scales_arr.shape} != ({n_dof},)"
            )
        if np.any(scales_arr <= 0.0):
            raise ValueError("variable_scales must be finite and positive")
        scales_arr.setflags(write=False)
    else:
        scales_arr = None

    alm_res = minimize_adaptive_alm(
        x0_array,
        names,
        _tracked_physics,
        alm_cfg,
        variable_scales=scales_arr,
        base_bounds=normalized_bounds,
        constraint_margins=None if constraint_margins is None else margins,
        topological_constraint_indices=topological_indices,
        topological_check_fn=topological_check_fn,
        inner_callback=inner_callback,
    )

    alm_hard_values = np.asarray(
        alm_res.hard_constraint_values, dtype=float
    ).reshape(-1)
    alm_smooth_values = np.asarray(
        alm_res.constraint_values, dtype=float
    ).reshape(-1)
    alm_tracked_surr = surrogate_by_x.get(_x_cache_key(alm_res.x))
    alm_surrogate_values = (
        alm_smooth_values
        if alm_tracked_surr is None
        else alm_tracked_surr
    )
    alm_multipliers = np.asarray(
        alm_res.multipliers, dtype=float
    ).reshape(-1)
    smooth_idx_arr = np.asarray(smooth_indices, dtype=int)
    has_smooth_margins = bool(
        smooth_idx_arr.size > 0 and np.any(margins[smooth_idx_arr] > 0.0)
    )
    alm_hard_comp_ok = True
    if smooth_idx_arr.size > 0:
        alm_s_vals = alm_smooth_values[smooth_idx_arr]
        alm_surr_vals = alm_surrogate_values[smooth_idx_arr]
        alm_h_vals = alm_hard_values[smooth_idx_arr]
        alm_u_vals = alm_multipliers[smooth_idx_arr]
        alm_pen_f = float(alm_res.penalty)
        alm_margins_s = margins[smooth_idx_arr]
        alm_shift_vals = np.zeros(smooth_idx_arr.size, dtype=float)
        alm_surr_shift_vals = np.zeros(smooth_idx_arr.size, dtype=float)
        for k_idx in range(smooth_idx_arr.size):
            with np.errstate(over="ignore", under="ignore"):
                s_plus_m = float(alm_s_vals[k_idx] + alm_margins_s[k_idx])
                surr_plus_m = float(alm_surr_vals[k_idx] + alm_margins_s[k_idx])
            if np.isfinite(s_plus_m):
                alm_shift_vals[k_idx] = max(
                    0.0,
                    _exact_dot(
                        np.array([alm_pen_f]),
                        np.array([s_plus_m]),
                        float(alm_u_vals[k_idx]),
                    ),
                )
            else:
                alm_shift_vals[k_idx] = float(np.inf) if s_plus_m > 0.0 else 0.0
            if np.isfinite(surr_plus_m):
                alm_surr_shift_vals[k_idx] = max(
                    0.0,
                    _exact_dot(
                        np.array([alm_pen_f]),
                        np.array([surr_plus_m]),
                        float(alm_u_vals[k_idx]),
                    ),
                )
            else:
                alm_surr_shift_vals[k_idx] = (
                    float(np.inf) if surr_plus_m > 0.0 else 0.0
                )
        alm_eff_u = np.maximum(
            np.maximum(alm_u_vals, alm_shift_vals), alm_surr_shift_vals
        )
        if np.any(alm_eff_u > 0.0):
            sqp_ref = max(
                abs(float(alm_res.objective)),
                float(sqp_cfg.objective_scale_floor),
            )
            shifted_hard_tol = (
                sqp_cfg.feasibility_tol * min(1.0, sqp_ref)
                if sqp_cfg.dynamic_objective_scale
                else sqp_cfg.feasibility_tol
            )
            with np.errstate(over="ignore", under="ignore"):
                diff_alm_sh = np.abs(alm_s_vals - alm_h_vals)
                diff_alm_uh = np.abs(alm_surr_vals - alm_h_vals)
                alm_h_m = alm_h_vals + margins[smooth_idx_arr]
                alm_surr_m = alm_surr_vals + margins[smooth_idx_arr]
            if np.any(
                (alm_s_vals != alm_h_vals) | (alm_surr_vals != alm_h_vals)
            ) and np.any(
                (alm_eff_u > 0.0)
                & (np.maximum(diff_alm_sh, diff_alm_uh) > sqp_cfg.feasibility_tol)
            ):
                alm_hard_comp_ok = False
            else:
                alm_shifted_hard_comp = _complementarity_dot(
                    alm_eff_u,
                    np.maximum(0.0, -alm_h_m),
                )
                alm_shifted_surr_comp = _complementarity_dot(
                    alm_eff_u,
                    np.maximum(0.0, -alm_surr_m),
                )
                if max(alm_shifted_hard_comp, alm_shifted_surr_comp) > shifted_hard_tol:
                    alm_hard_comp_ok = False
                elif not has_smooth_margins:
                    alm_hard_comp = _complementarity_dot(
                        alm_eff_u, np.maximum(0.0, -alm_h_vals)
                    )
                    alm_surr_comp = _complementarity_dot(
                        alm_eff_u, np.maximum(0.0, -alm_surr_vals)
                    )
                    if max(alm_hard_comp, alm_surr_comp) > sqp_cfg.feasibility_tol:
                        alm_hard_comp_ok = False
    alm_topo_ok = _run_topological_check(topological_check_fn, alm_res.x)[0]
    if topological_indices:
        alm_topo_ok = alm_topo_ok and all(
            float(alm_hard_values[i]) <= 0.0 for i in topological_indices
        )
    alm_eff_viol = max(
        _candidate_margined_violation(
            alm_res.constraint_values,
            alm_hard_values,
            float(alm_res.hard_max_violation),
            margins,
            smooth_indices,
        ),
        _candidate_margined_violation(
            alm_surrogate_values,
            alm_hard_values,
            float(alm_res.hard_max_violation),
            margins,
            smooth_indices,
        ),
    )
    alm_margined_ok = bool(
        alm_topo_ok
        and alm_eff_viol <= sqp_cfg.feasibility_tol
        and float(alm_res.hard_max_violation) <= sqp_cfg.feasibility_tol
    )
    alm_physical_ok = bool(
        alm_topo_ok
        and float(alm_res.hard_max_violation) <= sqp_cfg.feasibility_tol
    )

    remaining_budget = None
    if total_budget is not None:
        remaining_budget = total_budget - alm_res.n_physics_evals
        if remaining_budget <= 0:
            alm_hybrid_success = bool(
                alm_res.success and alm_margined_ok and alm_hard_comp_ok
            )
            alm_hybrid_reason = (
                alm_res.termination_reason
                if (
                    alm_hybrid_success
                    or alm_res.termination_reason != "converged"
                )
                else "feasibility_tol_not_met"
            )
            return HybridALMSQPResult(
                x=alm_res.x,
                selected="alm",
                success=alm_hybrid_success,
                termination_reason=alm_hybrid_reason,
                objective=float(alm_res.objective),
                hard_max_violation=float(alm_res.hard_max_violation),
                topological_ok=bool(alm_topo_ok),
                n_physics_evals=int(alm_res.n_physics_evals),
                alm_result=alm_res,
                sqp_result=None,
            )

    if remaining_budget is not None:
        sqp_budget = (
            remaining_budget
            if sqp_cfg.max_physics_evals is None
            else min(int(sqp_cfg.max_physics_evals), remaining_budget)
        )
        sqp_cfg = replace(sqp_cfg, max_physics_evals=sqp_budget)

    sqp_res = minimize_boxed_sqp(
        np.array(alm_res.x, dtype=float, copy=True),
        names,
        _tracked_physics,
        sqp_cfg,
        variable_scales=scales_arr,
        base_bounds=normalized_bounds,
        constraint_margins=None if constraint_margins is None else margins,
        topological_constraint_indices=topological_indices,
        topological_check_fn=topological_check_fn,
        inner_callback=inner_callback,
    )

    sqp_hard_values = np.asarray(
        sqp_res.hard_constraint_values, dtype=float
    ).reshape(-1)
    sqp_tracked_surr = surrogate_by_x.get(_x_cache_key(sqp_res.x))
    sqp_surrogate_values = (
        np.asarray(sqp_res.constraint_values, dtype=float).reshape(-1)
        if sqp_tracked_surr is None
        else sqp_tracked_surr
    )
    sqp_eff_viol = max(
        _candidate_margined_violation(
            sqp_res.constraint_values,
            sqp_hard_values,
            float(sqp_res.hard_max_violation),
            margins,
            smooth_indices,
        ),
        _candidate_margined_violation(
            sqp_surrogate_values,
            sqp_hard_values,
            float(sqp_res.hard_max_violation),
            margins,
            smooth_indices,
        ),
    )
    sqp_margined_ok = bool(
        sqp_res.topological_ok
        and sqp_eff_viol <= sqp_cfg.feasibility_tol
        and float(sqp_res.hard_max_violation) <= sqp_cfg.feasibility_tol
    )
    sqp_physical_ok = bool(
        sqp_res.topological_ok
        and float(sqp_res.hard_max_violation) <= sqp_cfg.feasibility_tol
    )

    choose_sqp = _prefer_sqp_candidate(
        alm_margined_ok=alm_margined_ok,
        sqp_margined_ok=sqp_margined_ok,
        alm_physical_ok=alm_physical_ok,
        sqp_physical_ok=sqp_physical_ok,
        alm_topo_ok=alm_topo_ok,
        sqp_topo_ok=bool(sqp_res.topological_ok),
        alm_objective=float(alm_res.objective),
        sqp_objective=float(sqp_res.objective),
        alm_success=bool(alm_res.success and alm_hard_comp_ok),
        sqp_success=bool(sqp_res.success),
        alm_hard_max_violation=float(alm_res.hard_max_violation),
        sqp_hard_max_violation=float(sqp_res.hard_max_violation),
        alm_eff_viol=alm_eff_viol,
        sqp_eff_viol=sqp_eff_viol,
    )

    total_evals = int(alm_res.n_physics_evals + sqp_res.n_physics_evals)
    if choose_sqp:
        same_point = np.array_equal(sqp_res.x, alm_res.x)
        sqp_hybrid_success = bool(
            sqp_margined_ok
            and (
                sqp_res.success
                or (
                    same_point
                    and alm_margined_ok
                    and alm_res.success
                    and alm_hard_comp_ok
                )
            )
        )
        sqp_hybrid_reason = (
            sqp_res.termination_reason
            if (
                sqp_hybrid_success
                or sqp_res.termination_reason != "converged"
            )
            else "feasibility_tol_not_met"
        )
        return HybridALMSQPResult(
            x=sqp_res.x,
            selected="sqp",
            success=sqp_hybrid_success,
            termination_reason=sqp_hybrid_reason,
            objective=float(sqp_res.objective),
            hard_max_violation=float(sqp_res.hard_max_violation),
            topological_ok=bool(sqp_res.topological_ok),
            n_physics_evals=total_evals,
            alm_result=alm_res,
            sqp_result=sqp_res,
        )

    alm_hybrid_success = bool(
        alm_margined_ok and alm_res.success and alm_hard_comp_ok
    )
    alm_hybrid_reason = (
        alm_res.termination_reason
        if (
            alm_hybrid_success
            or alm_res.termination_reason != "converged"
        )
        else "feasibility_tol_not_met"
    )
    return HybridALMSQPResult(
        x=alm_res.x,
        selected="alm",
        success=alm_hybrid_success,
        termination_reason=alm_hybrid_reason,
        objective=float(alm_res.objective),
        hard_max_violation=float(alm_res.hard_max_violation),
        topological_ok=bool(alm_topo_ok),
        n_physics_evals=total_evals,
        alm_result=alm_res,
        sqp_result=sqp_res,
    )
