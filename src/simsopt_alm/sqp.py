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
from numbers import Integral, Real
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog, lsq_linear, minimize, nnls

from ._src.alm_math import _bound_projected_gradient
from ._src.problem.physics import ALMPhysics
from ._src.public_api import set_module
from .adaptive import (
    AdaptiveALMResult,
    AdaptiveALMSettings,
    _hard_channels,
    _run_topological_check,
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
    value_f = float(value)
    if not np.isfinite(value_f):
        raise ValueError(f"{name} must be finite")
    return value_f


def _finite_int(name: str, value, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value_i = int(value)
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
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a nonnegative finite float")
    if isinstance(value, Real):
        return _nonnegative_float(name, value)
    if np.ndim(value) == 0:
        scalar = np.asarray(value)
        if scalar.dtype.kind in ("i", "u", "f"):
            return _nonnegative_float(name, float(scalar))
    raise ValueError(f"{name} must be a nonnegative finite float")


def _max_violation(values: np.ndarray) -> float:
    return float(max(0.0, np.max(values))) if values.size else 0.0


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
        multipliers = np.array(self.multipliers, dtype=float, copy=True)
        if multipliers.ndim != 1:
            raise ValueError("KKTWitness.multipliers must be one-dimensional")
        if not np.all(np.isfinite(multipliers)):
            raise ValueError("KKTWitness.multipliers must be finite")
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
        object.__setattr__(
            self, "active_indices", tuple(int(index) for index in self.active_indices)
        )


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
        _finite_int("SQPSettings.max_outer_steps", self.max_outer_steps, 1)
        _finite_int(
            "SQPSettings.slsqp_maxiter_per_step",
            self.slsqp_maxiter_per_step,
            1,
        )
        if self.max_physics_evals is not None:
            _finite_int(
                "SQPSettings.max_physics_evals", self.max_physics_evals, 1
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
        if self.global_step_box is not None:
            _positive_float("SQPSettings.global_step_box", self.global_step_box)
        _positive_float("SQPSettings.feasibility_tol", self.feasibility_tol)
        _positive_float("SQPSettings.stationarity_tol", self.stationarity_tol)
        _positive_float("SQPSettings.slsqp_ftol", self.slsqp_ftol)
        _positive_float(
            "SQPSettings.objective_scale_floor", self.objective_scale_floor
        )
        if type(self.dynamic_objective_scale) is not bool:
            raise ValueError("SQPSettings.dynamic_objective_scale must be bool")
        _nonnegative_float("SQPSettings.merit_penalty", self.merit_penalty)
        if self.max_objective_drift is not None:
            _nonnegative_float(
                "SQPSettings.max_objective_drift", self.max_objective_drift
            )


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
        for name in ("x", "constraint_values", "hard_constraint_values", "last_x"):
            array = np.array(getattr(self, name), dtype=float, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "constraint_names", tuple(self.constraint_names))


def _validate_witness_inputs(base_grad, constraint_values, constraint_grads):
    grad = np.asarray(base_grad, dtype=float).reshape(-1)
    values = np.asarray(constraint_values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(grad)):
        raise ValueError("base_grad must be finite")
    if not np.all(np.isfinite(values)):
        raise ValueError("constraint_values must be finite")
    rows = []
    for index, raw_grad in enumerate(constraint_grads):
        row = np.asarray(raw_grad, dtype=float).reshape(-1)
        if row.size != grad.size:
            raise ValueError(
                "constraint_grads[%d] has length %d, expected %d"
                % (index, row.size, grad.size)
            )
        if not np.all(np.isfinite(row)):
            raise ValueError("constraint_grads[%d] must be finite" % index)
        rows.append(row)
    if len(rows) != values.size:
        raise ValueError(
            "constraint_grads length %d does not match constraint count %d"
            % (len(rows), values.size)
        )
    return grad, values, rows


def _validate_witness_bounds(base_bounds, dimension: int, x):
    if base_bounds is None:
        return None
    if x is None:
        raise ValueError("x is required when base_bounds is given")
    x_array = np.asarray(x, dtype=float).reshape(-1)
    if x_array.size != dimension:
        raise ValueError("x length must match base_grad")
    if len(base_bounds) != dimension:
        raise ValueError("base_bounds length must match base_grad")
    bounds = []
    for index, pair in enumerate(base_bounds):
        if len(pair) != 2:
            raise ValueError("base_bounds[%d] must be a (lower, upper) pair" % index)
        lower, upper = pair
        lower_f = -np.inf if lower is None else float(lower)
        upper_f = np.inf if upper is None else float(upper)
        if np.isnan(lower_f) or np.isnan(upper_f):
            raise ValueError("base_bounds[%d] must not be NaN" % index)
        if lower_f > upper_f:
            raise ValueError("base_bounds[%d] has lower > upper" % index)
        bounds.append(
            (
                None if lower_f == -np.inf else lower_f,
                None if upper_f == np.inf else upper_f,
            )
        )
    return x_array, bounds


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

    active_tol_f = _optional_nonnegative_tol("active_tol", active_tol)
    stationarity_tol = _optional_nonnegative_tol(
        "stationarity_tol", stationarity_tol
    )
    complementarity_tol = _optional_nonnegative_tol(
        "complementarity_tol", complementarity_tol
    )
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

    def _stationarity(residual: np.ndarray) -> float:
        if checked_bounds is None:
            return float(np.linalg.norm(residual))
        x_array, bounds = checked_bounds
        return float(
            np.linalg.norm(
                _bound_projected_gradient(residual, x_array, bounds)
            )
        )

    # Fast path: without active rows every multiplier is zero, so there is no
    # reason to build (possibly thousands of) bound columns or call NNLS.
    if not active_indices:
        return KKTWitness(
            multipliers=multipliers,
            stationarity_norm=_stationarity(grad.copy()),
            complementarity_gap=0.0,
            max_violation=max_violation,
            active_indices=active_indices,
        )

    active_idx_arr = np.asarray(active_indices, dtype=int)
    n_active = int(active_idx_arr.size)
    constraint_slack = np.maximum(0.0, -values[active_idx_arr])

    bound_columns: List[np.ndarray] = []
    if checked_bounds is not None:
        x_array, bounds = checked_bounds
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
        residual = grad + active_constraint_matrix @ lam_active
        return (
            _stationarity(residual),
            float(np.dot(constraint_slack, lam_active)),
        )

    def _witness(fit_lam: np.ndarray) -> KKTWitness:
        fit_lam = np.maximum(
            0.0, np.asarray(fit_lam, dtype=float).reshape(-1)
        )
        full = np.zeros(count, dtype=float)
        full[active_idx_arr] = fit_lam[:n_active]
        stat, comp = _metrics(fit_lam)
        return KKTWitness(
            multipliers=full,
            stationarity_norm=stat,
            complementarity_gap=comp,
            max_violation=max_violation,
            active_indices=active_indices,
        )

    # Stage 1-3 helper so we can retry with near-bound columns if tight
    # (1e-12) bound columns miss projected stationarity near an active bound.
    def _solve_fit(b_cols: List[np.ndarray]) -> Tuple[np.ndarray, float, float]:
        fit_cols = [rows[index] for index in active_indices] + b_cols
        a_mat = np.column_stack(fit_cols)
        f_count = int(a_mat.shape[1])
        s_ext = np.concatenate(
            [constraint_slack, np.zeros(len(b_cols), dtype=float)]
        )
        try:
            fit_raw, _ = nnls(a_mat, -grad)
        except RuntimeError:
            fit_raw = np.zeros(f_count, dtype=float)
        u_sol = np.maximum(0.0, np.asarray(fit_raw, dtype=float))
        s_sol, c_sol = _metrics(u_sol)
        qr_local = None

        if float(np.dot(s_ext, u_sol)) > 0.0:
            q_mat, r_mat = np.linalg.qr(a_mat, mode="reduced")
            qr_local = (q_mat, r_mat)
            rhs = r_mat @ np.maximum(0.0, np.asarray(fit_raw, dtype=float))
            col_norms = np.linalg.norm(r_mat, axis=0)
            col_scale = np.where(col_norms > 1e-30, col_norms, 1.0)
            r_scaled = r_mat / col_scale[np.newaxis, :]
            lp_slack = s_ext / col_scale
            slack_max = float(np.max(lp_slack))
            lp_cost = lp_slack / slack_max if slack_max > 0.0 else lp_slack
            lp_res = linprog(
                lp_cost,
                A_eq=r_scaled,
                b_eq=rhs,
                bounds=(0.0, None),
                method="highs",
            )
            if not (lp_res.success and lp_res.x is not None):
                tol_eq = 1e-12 * max(
                    1.0, float(np.max(np.abs(rhs))) if rhs.size else 0.0
                )
                lp_res = linprog(
                    lp_cost,
                    A_ub=np.vstack([r_scaled, -r_scaled]),
                    b_ub=np.concatenate([rhs + tol_eq, -rhs + tol_eq]),
                    bounds=(0.0, None),
                    method="highs",
                )
            if lp_res.success and lp_res.x is not None:
                u_lp = np.maximum(
                    0.0, np.asarray(lp_res.x, dtype=float) / col_scale
                )
                s_lp, c_lp = _metrics(u_lp)
                s_scale = max(1.0, s_sol, float(np.linalg.norm(grad)))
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

        if complementarity_tol is not None and c_sol > complementarity_tol:
            if qr_local is None:
                q_mat, r_mat = np.linalg.qr(a_mat, mode="reduced")
            else:
                q_mat, r_mat = qr_local
            g_proj = q_mat.T @ (-grad)
            upper = np.full(f_count, np.inf, dtype=float)
            pos_slack = s_ext > 0.0
            upper[pos_slack] = complementarity_tol / s_ext[pos_slack]
            free_cols = upper > 0.0
            u_cap = np.zeros(f_count, dtype=float)
            g_norm_val = float(np.linalg.norm(g_proj))
            g_scale = g_norm_val if g_norm_val > 1e-30 else 1.0
            if np.any(free_cols):
                r_free = r_mat[:, free_cols]
                c_norms = np.linalg.norm(r_free, axis=0)
                c_scale = np.where(c_norms > 1e-30, c_norms, 1.0)
                r_norm = r_free / c_scale[np.newaxis, :]
                g_norm = g_proj / g_scale
                ub_norm = upper[free_cols] * (c_scale / g_scale)
                try:
                    ls_res = lsq_linear(
                        r_norm,
                        g_norm,
                        bounds=(0.0, ub_norm),
                        method="trf",
                        tol=1e-15,
                    )
                    u_cap[free_cols] = np.maximum(
                        0.0,
                        np.asarray(ls_res.x, dtype=float) * (g_scale / c_scale),
                    )
                except (RuntimeError, ValueError):
                    u_cap = np.minimum(u_sol, upper)

            s_ls, c_ls = _metrics(u_cap)
            if c_ls > complementarity_tol or (
                stationarity_tol is not None and s_ls > stationarity_tol
            ):
                all_c_norms = np.linalg.norm(r_mat, axis=0)
                all_c_scale = np.where(
                    all_c_norms > 1e-30, all_c_norms, 1.0
                )
                v_scale = g_scale / all_c_scale
                r_qp = r_mat / all_c_scale[np.newaxis, :]
                g_qp = g_proj / g_scale
                ub_qp = upper / v_scale
                s_qp = s_ext * v_scale
                v_start = np.where(v_scale > 0.0, u_cap / v_scale, 0.0)
                s_dot = float(np.dot(s_qp, v_start))
                if s_dot > complementarity_tol and s_dot > 0.0:
                    v_start[pos_slack] *= complementarity_tol / s_dot
                c_scale = (
                    complementarity_tol if complementarity_tol > 1e-30 else 1.0
                )

                def _qp_obj(v_vec):
                    diff = r_qp @ v_vec - g_qp
                    return 0.5 * float(np.dot(diff, diff))

                def _qp_grad(v_vec):
                    return r_qp.T @ (r_qp @ v_vec - g_qp)

                def _qp_budget(v_vec):
                    return (
                        complementarity_tol - float(np.dot(s_qp, v_vec))
                    ) / c_scale

                def _qp_budget_jac(v_vec):
                    return -s_qp / c_scale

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
                        u_cap = np.maximum(
                            0.0, np.asarray(qp_res.x, dtype=float) * v_scale
                        )
                except (RuntimeError, ValueError):
                    u_cap = np.maximum(0.0, v_start * v_scale)

                s_dot = float(np.dot(s_ext, u_cap))
                if s_dot > complementarity_tol and s_dot > 0.0:
                    scale = np.nextafter(complementarity_tol / s_dot, 0.0)
                    u_cap[pos_slack] *= max(0.0, float(scale))
                    if float(np.dot(s_ext, u_cap)) > complementarity_tol:
                        u_cap[pos_slack] *= 1.0 - 1e-14

            s_cap, c_cap = _metrics(u_cap)
            s_limit = s_sol if stationarity_tol is None else stationarity_tol
            if c_cap <= complementarity_tol and s_cap <= s_limit:
                u_sol = u_cap
                s_sol, c_sol = s_cap, c_cap

        return u_sol, s_sol, c_sol

    u_best, stat_best, comp_best = _solve_fit(bound_columns)

    if checked_bounds is not None and (
        stat_best > (0.0 if stationarity_tol is None else stationarity_tol)
        or (complementarity_tol is not None and comp_best > complementarity_tol)
    ):
        x_array, bounds = checked_bounds
        lo_diff = np.array(
            [
                -np.inf if hi_i is None else float(x_array[i]) - float(hi_i)
                for i, (_, hi_i) in enumerate(bounds)
            ],
            dtype=float,
        )
        hi_diff = np.array(
            [
                np.inf if lo_i is None else float(x_array[i]) - float(lo_i)
                for i, (lo_i, _) in enumerate(bounds)
            ],
            dtype=float,
        )
        grad_norm_val = float(np.linalg.norm(grad))
        g_scale = grad_norm_val if grad_norm_val > 1e-30 else 1.0
        row_norms = np.linalg.norm(active_constraint_matrix, axis=0)
        row_scale = np.where(row_norms > 1e-30, row_norms, 1.0)
        v_scale = g_scale / row_scale
        a_scaled = active_constraint_matrix / row_scale[np.newaxis, :]
        g_scaled = grad / g_scale
        lo_scaled = lo_diff / g_scale
        hi_scaled = hi_diff / g_scale

        v_start = np.where(
            v_scale > 0.0, u_best[:n_active] / v_scale, 0.0
        )
        if complementarity_tol is not None:
            pos_c_slack = constraint_slack > 0.0
            slack_scaled = constraint_slack * v_scale
            s_dot = float(np.dot(slack_scaled, v_start))
            if s_dot > complementarity_tol and s_dot > 0.0:
                v_start[pos_c_slack] *= complementarity_tol / s_dot
            c_scale = (
                complementarity_tol if complementarity_tol > 1e-30 else 1.0
            )
            ub_v = np.full(n_active, np.inf, dtype=float)
            ub_v[pos_c_slack] = complementarity_tol / slack_scaled[pos_c_slack]
            proj_bounds = [
                (0.0, None if not np.isfinite(ub_i) else float(ub_i))
                for ub_i in ub_v
            ]
            proj_constraints = (
                {
                    "type": "ineq",
                    "fun": lambda v_vec: (
                        complementarity_tol
                        - float(np.dot(slack_scaled, v_vec))
                    )
                    / c_scale,
                    "jac": lambda _v_vec: -slack_scaled / c_scale,
                },
            )
        else:
            proj_bounds = [(0.0, None)] * n_active
            proj_constraints = ()

        def _proj_obj(v_vec):
            r_vec = g_scaled + a_scaled @ v_vec
            clipped = np.clip(r_vec, lo_scaled, hi_scaled)
            return 0.5 * float(np.dot(clipped, clipped))

        def _proj_grad(v_vec):
            r_vec = g_scaled + a_scaled @ v_vec
            clipped = np.clip(r_vec, lo_scaled, hi_scaled)
            interior = (r_vec > lo_scaled) & (r_vec < hi_scaled)
            return a_scaled.T @ np.where(interior, clipped, 0.0)

        def _run_proj_from(seed_v: np.ndarray) -> Tuple[np.ndarray, float, float]:
            seed = np.maximum(0.0, np.asarray(seed_v, dtype=float).copy())
            if complementarity_tol is not None:
                pos_c = constraint_slack > 0.0
                seed = np.minimum(seed, ub_v)
                s_d = float(np.dot(slack_scaled, seed))
                if s_d > complementarity_tol and s_d > 0.0:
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
                u_cand = np.maximum(
                    0.0,
                    np.asarray(
                        res.x if res.x is not None else seed, dtype=float
                    )
                    * v_scale,
                )
            except (RuntimeError, ValueError):
                u_cand = np.maximum(0.0, seed * v_scale)
            # Active-set lsq_linear polish handles extreme row anisotropy where
            # SLSQP's identity-initialized BFGS stalls on tiny interior gradients.
            v_pol = np.where(v_scale > 0.0, u_cand / v_scale, 0.0)
            lb_pol = np.zeros(n_active, dtype=float)
            ub_pol = (
                ub_v.copy()
                if complementarity_tol is not None
                else np.full(n_active, np.inf, dtype=float)
            )
            free_pol = np.flatnonzero(ub_pol > 0.0)
            for _ in range(3):
                if free_pol.size == 0:
                    break
                r_pol = g_scaled + a_scaled @ v_pol
                interior_pol = (r_pol > lo_scaled) & (r_pol < hi_scaled)
                if not np.any(interior_pol):
                    break
                a_sub = a_scaled[np.ix_(interior_pol, free_pol)]
                b_sub = -g_scaled[interior_pol]
                b_norm = float(np.linalg.norm(b_sub))
                if b_norm <= 1e-300:
                    break
                col_norms = np.linalg.norm(a_sub, axis=0)
                col_scale = np.where(col_norms > 1e-300, col_norms, 1.0)
                ub_sub = ub_pol[free_pol] * col_scale / b_norm
                try:
                    ls_pol = lsq_linear(
                        a_sub / col_scale[np.newaxis, :],
                        b_sub / b_norm,
                        bounds=(np.zeros(free_pol.size, dtype=float), ub_sub),
                        tol=1e-14,
                    )
                except (RuntimeError, ValueError):
                    break
                if ls_pol.x is None:
                    break
                v_next = np.zeros(n_active, dtype=float)
                v_next[free_pol] = np.maximum(
                    0.0,
                    np.asarray(ls_pol.x, dtype=float) * (b_norm / col_scale),
                )
                if complementarity_tol is not None:
                    pos_c = constraint_slack > 0.0
                    s_next = float(np.dot(slack_scaled, v_next))
                    if s_next > complementarity_tol and s_next > 0.0:
                        # Solve the unit-normalized polish QP with the shared
                        # complementarity budget so multiplier weight can shift
                        # toward the tighter-slack row instead of uniform scaling.
                        a_norm = a_sub / col_scale[np.newaxis, :]
                        b_normed = b_sub / b_norm
                        w_init = v_next[free_pol] * (col_scale / b_norm)
                        s_sub = slack_scaled[free_pol] * (b_norm / col_scale)
                        s_w = float(np.dot(s_sub, w_init))
                        if s_w > complementarity_tol and s_w > 0.0:
                            w_init = w_init * (complementarity_tol / s_w)
                        c_pol_scale = (
                            complementarity_tol if complementarity_tol > 1e-30 else 1.0
                        )
                        try:
                            qp_pol = minimize(
                                lambda w: 0.5
                                * float(np.sum((a_norm @ w - b_normed) ** 2)),
                                w_init,
                                jac=lambda w: a_norm.T @ (a_norm @ w - b_normed),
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
                                        "fun": lambda w: (
                                            complementarity_tol
                                            - float(np.dot(s_sub, w))
                                        )
                                        / c_pol_scale,
                                        "jac": lambda _w: -s_sub / c_pol_scale,
                                    },
                                ),
                                method="SLSQP",
                                options={"maxiter": 200, "ftol": 1e-15},
                            )
                            if qp_pol.x is not None:
                                v_next = np.zeros(n_active, dtype=float)
                                v_next[free_pol] = np.maximum(
                                    0.0,
                                    np.asarray(qp_pol.x, dtype=float)
                                    * (b_norm / col_scale),
                                )
                        except (RuntimeError, ValueError):
                            pass
                        s_next = float(np.dot(slack_scaled, v_next))
                        if s_next > complementarity_tol and s_next > 0.0:
                            sc = np.nextafter(complementarity_tol / s_next, 0.0)
                            v_next[pos_c] *= max(0.0, float(sc))
                            if float(np.dot(slack_scaled, v_next)) > complementarity_tol:
                                v_next[pos_c] *= 1.0 - 1e-14
                if _proj_obj(v_next) < _proj_obj(v_pol):
                    v_pol = v_next
                    u_cand = v_pol * v_scale
                else:
                    break
            if complementarity_tol is not None:
                pos_c = constraint_slack > 0.0
                s_d = float(np.dot(constraint_slack, u_cand))
                if s_d > complementarity_tol and s_d > 0.0:
                    sc = np.nextafter(complementarity_tol / s_d, 0.0)
                    u_cand[pos_c] *= max(0.0, float(sc))
                    if float(np.dot(constraint_slack, u_cand)) > complementarity_tol:
                        u_cand[pos_c] *= 1.0 - 1e-14
            s_c, c_c = _metrics(u_cand)
            return u_cand, s_c, c_c

        u_proj, stat_proj, comp_proj = _run_proj_from(v_start)
        if np.any(v_start > 0.0):
            u_zero_raw = np.zeros(n_active, dtype=float)
            s_z0, c_z0 = _metrics(u_zero_raw)
            u_z, s_z, c_z = _run_proj_from(u_zero_raw)
            for cand_u, cand_s, cand_c in ((u_zero_raw, s_z0, c_z0), (u_z, s_z, c_z)):
                cand_ok = (
                    (stationarity_tol is None or cand_s <= stationarity_tol)
                    and (complementarity_tol is None or cand_c <= complementarity_tol)
                )
                cur_ok = (
                    (stationarity_tol is None or stat_proj <= stationarity_tol)
                    and (complementarity_tol is None or comp_proj <= complementarity_tol)
                )
                if (cand_ok and not cur_ok) or (
                    cand_ok == cur_ok and (cand_s, cand_c) < (stat_proj, comp_proj)
                ):
                    u_proj, stat_proj, comp_proj = cand_u, cand_s, cand_c
        stat_target = 0.0 if stationarity_tol is None else stationarity_tol
        for _sweep in range(2):
            if stat_proj <= stat_target and (
                complementarity_tol is None or comp_proj <= complementarity_tol
            ):
                break
            improved_in_sweep = False
            for j in range(n_active):
                r_cur = g_scaled + a_scaled @ np.where(
                    v_scale > 0.0, u_proj / v_scale, 0.0
                )
                clipped_hi = np.flatnonzero(r_cur > hi_scaled)
                clipped_lo = np.flatnonzero(r_cur < lo_scaled)
                col_j = a_scaled[:, j]
                cand_steps = []
                for idx in clipped_hi:
                    if col_j[idx] < -1e-15:
                        cand_steps.append(-r_cur[idx] / col_j[idx])
                for idx in clipped_lo:
                    if col_j[idx] > 1e-15:
                        cand_steps.append(-r_cur[idx] / col_j[idx])
                if not cand_steps:
                    continue
                seed_v = np.where(v_scale > 0.0, u_proj / v_scale, 0.0)
                seed_v[j] += float(min(cand_steps))
                u_esc, stat_esc, comp_esc = _run_proj_from(seed_v)
                esc_ok = (
                    (stationarity_tol is None or stat_esc <= stationarity_tol)
                    and (
                        complementarity_tol is None
                        or comp_esc <= complementarity_tol
                    )
                )
                cur_ok = (
                    (stationarity_tol is None or stat_proj <= stationarity_tol)
                    and (
                        complementarity_tol is None
                        or comp_proj <= complementarity_tol
                    )
                )
                if (esc_ok and not cur_ok) or (
                    esc_ok == cur_ok
                    and (stat_esc, comp_esc) < (stat_proj, comp_proj)
                ):
                    u_proj, stat_proj, comp_proj = u_esc, stat_esc, comp_esc
                    improved_in_sweep = True
                    if esc_ok:
                        break
            if not improved_in_sweep:
                break

        if stat_proj > stat_target:
            # Coupled multi-constraint escape from u=0: solve an LP to pull
            # every enterable clipped coordinate simultaneously into [lo, hi].
            r_init = g_scaled
            ent_hi = np.flatnonzero(
                (r_init > hi_scaled) & np.any(a_scaled < -1e-15, axis=1)
            )
            ent_lo = np.flatnonzero(
                (r_init < lo_scaled) & np.any(a_scaled > 1e-15, axis=1)
            )
            ent_hi_all = np.flatnonzero(
                np.isfinite(hi_scaled)
                & ((r_init > hi_scaled) | np.any(a_scaled > 1e-15, axis=1))
            )
            ent_lo_all = np.flatnonzero(
                np.isfinite(lo_scaled)
                & ((r_init < lo_scaled) | np.any(a_scaled < -1e-15, axis=1))
            )
            if (
                ent_hi.size > 0
                or ent_lo.size > 0
                or ent_hi_all.size > 0
                or ent_lo_all.size > 0
            ):
                def _solve_ent_lp(hi_idx: np.ndarray, lo_idx: np.ndarray):
                    lp_rows = []
                    lp_rhs_zero = []
                    lp_rhs_box = []
                    if hi_idx.size > 0:
                        lp_rows.append(a_scaled[hi_idx])
                        lp_rhs_zero.append(-g_scaled[hi_idx])
                        lp_rhs_box.append(hi_scaled[hi_idx] - g_scaled[hi_idx])
                        unbounded_lo = hi_idx[~np.isfinite(lo_scaled[hi_idx])]
                        if unbounded_lo.size > 0:
                            lp_rows.append(-a_scaled[unbounded_lo])
                            lp_rhs_zero.append(g_scaled[unbounded_lo])
                            lp_rhs_box.append(g_scaled[unbounded_lo])
                    if lo_idx.size > 0:
                        lp_rows.append(-a_scaled[lo_idx])
                        lp_rhs_zero.append(g_scaled[lo_idx])
                        lp_rhs_box.append(g_scaled[lo_idx] - lo_scaled[lo_idx])
                        unbounded_hi = lo_idx[~np.isfinite(hi_scaled[lo_idx])]
                        if unbounded_hi.size > 0:
                            lp_rows.append(a_scaled[unbounded_hi])
                            lp_rhs_zero.append(-g_scaled[unbounded_hi])
                            lp_rhs_box.append(-g_scaled[unbounded_hi])
                    if complementarity_tol is not None and np.any(
                        constraint_slack > 0.0
                    ):
                        comp_row = (slack_scaled / c_scale)[np.newaxis, :]
                        comp_rhs = np.array(
                            [complementarity_tol / c_scale], dtype=float
                        )
                        lp_rows.append(comp_row)
                        lp_rhs_zero.append(comp_rhs)
                        lp_rhs_box.append(comp_rhs)
                    a_lp = np.vstack(lp_rows)
                    res_lp = linprog(
                        np.ones(n_active, dtype=float),
                        A_ub=a_lp,
                        b_ub=np.concatenate(lp_rhs_zero),
                        bounds=proj_bounds,
                        method="highs",
                    )
                    if not (res_lp.success and res_lp.x is not None):
                        res_lp = linprog(
                            np.ones(n_active, dtype=float),
                            A_ub=a_lp,
                            b_ub=np.concatenate(lp_rhs_box),
                            bounds=proj_bounds,
                            method="highs",
                        )
                    return res_lp

                def _accept_lp(res_lp) -> bool:
                    nonlocal u_proj, stat_proj, comp_proj
                    if not (res_lp.success and res_lp.x is not None):
                        return False
                    u_lp, stat_lp, comp_lp = _run_proj_from(
                        np.asarray(res_lp.x, dtype=float)
                    )
                    lp_ok = (
                        (stationarity_tol is None or stat_lp <= stationarity_tol)
                        and (
                            complementarity_tol is None
                            or comp_lp <= complementarity_tol
                        )
                    )
                    cur_ok = (
                        (stationarity_tol is None or stat_proj <= stationarity_tol)
                        and (
                            complementarity_tol is None
                            or comp_proj <= complementarity_tol
                        )
                    )
                    if (lp_ok and not cur_ok) or (
                        lp_ok == cur_ok
                        and (stat_lp, comp_lp) < (stat_proj, comp_proj)
                    ):
                        u_proj, stat_proj, comp_proj = u_lp, stat_lp, comp_lp
                    return lp_ok

                def _run_ent_search(seed_hi: np.ndarray, seed_lo: np.ndarray) -> bool:
                    if seed_hi.size == 0 and seed_lo.size == 0:
                        return False
                    if _accept_lp(_solve_ent_lp(seed_hi, seed_lo)) and (
                        stationarity_tol is not None or stat_proj <= stat_target
                    ):
                        return True
                    n_ent = int(seed_hi.size + seed_lo.size)
                    if n_ent > 1:
                        lp_budget = min(1024, max(256, 24 * n_ent))
                        found_ok = False
                        tested_sets = {(tuple(seed_hi.tolist()), tuple(seed_lo.tolist()))}
                        drop_cache = {}

                        def _next_drop_candidates(cur_hi, cur_lo):
                            nonlocal lp_budget
                            key = (tuple(cur_hi.tolist()), tuple(cur_lo.tolist()))
                            if key in drop_cache:
                                return drop_cache[key]
                            if lp_budget <= 0:
                                return ([], [], [], np.inf)
                            s_rows = []
                            s_rhs = []
                            s_slack_idx = []
                            s_weights = []
                            s_map = []
                            if cur_hi.size > 0:
                                for k, idx_hi in enumerate(cur_hi):
                                    m = len(s_map)
                                    s_map.append(("hi", int(k)))
                                    s_weights.append(max(float(hi_diff[idx_hi]), 0.0))
                                    s_rows.append(a_scaled[idx_hi])
                                    s_rhs.append(hi_scaled[idx_hi] - g_scaled[idx_hi])
                                    s_slack_idx.append(m)
                                    if not np.isfinite(lo_scaled[idx_hi]):
                                        s_rows.append(-a_scaled[idx_hi])
                                        s_rhs.append(g_scaled[idx_hi])
                                        s_slack_idx.append(m)
                            if cur_lo.size > 0:
                                for k, idx_lo in enumerate(cur_lo):
                                    m = len(s_map)
                                    s_map.append(("lo", int(k)))
                                    s_weights.append(max(float(-lo_diff[idx_lo]), 0.0))
                                    s_rows.append(-a_scaled[idx_lo])
                                    s_rhs.append(g_scaled[idx_lo] - lo_scaled[idx_lo])
                                    s_slack_idx.append(m)
                                    if not np.isfinite(hi_scaled[idx_lo]):
                                        s_rows.append(a_scaled[idx_lo])
                                        s_rhs.append(-g_scaled[idx_lo])
                                        s_slack_idx.append(m)
                            n_slacks = len(s_map)
                            if n_slacks <= 1:
                                drop_cache[key] = ([], [], [], np.inf)
                                return ([], [], [], np.inf)
                            s_mat = np.zeros((len(s_rows), n_slacks), dtype=float)
                            s_mat[np.arange(len(s_rows)), s_slack_idx] = -1.0
                            a_sl = np.hstack([np.vstack(s_rows), s_mat])
                            b_sl = np.asarray(s_rhs, dtype=float)
                            if complementarity_tol is not None and np.any(constraint_slack > 0.0):
                                comp_r = np.concatenate([slack_scaled / c_scale, np.zeros(n_slacks)])
                                a_sl = np.vstack([a_sl, comp_r[np.newaxis, :]])
                                b_sl = np.concatenate([b_sl, np.array([complementarity_tol / c_scale])])
                            w_arr = np.asarray(s_weights, dtype=float)
                            if stationarity_tol is not None:
                                w_norm = np.where(
                                    w_arr > stationarity_tol * (1.0 + 1e-12),
                                    1e4,
                                    1.0,
                                )
                            else:
                                w_max = float(np.max(w_arr))
                                w_norm = (
                                    np.maximum(w_arr / w_max, 1e-6)
                                    if w_max > 1e-30
                                    else np.ones(n_slacks, dtype=float)
                                )
                            c_sl = np.concatenate([np.zeros(n_active), w_norm])
                            sl_res = linprog(
                                c_sl,
                                A_ub=a_sl,
                                b_ub=b_sl,
                                bounds=list(proj_bounds) + [(0.0, None)] * n_slacks,
                                method="highs",
                            )
                            lp_budget -= 1
                            if not (sl_res.success and sl_res.x is not None):
                                drop_cache[key] = ([], [], [], np.inf)
                                return ([], [], [], np.inf)
                            slacks = sl_res.x[n_active:]
                            stat_sl = float(
                                np.linalg.norm(
                                    np.clip(
                                        g_scaled + a_scaled @ sl_res.x[:n_active],
                                        lo_scaled,
                                        hi_scaled,
                                    )
                                )
                                * g_scale
                            )
                            sorted_idx = np.argsort(-slacks)
                            all_order = [s_map[m] for m in sorted_idx]
                            pos_order = [
                                s_map[m]
                                for m in sorted_idx
                                if slacks[m] > 1e-12
                            ]
                            if not pos_order:
                                pos_order = all_order
                            bound_order = [
                                s_map[m]
                                for m in np.lexsort((-slacks, w_arr))
                            ]
                            drop_cache[key] = (pos_order, bound_order, all_order, stat_sl)
                            return (pos_order, bound_order, all_order, stat_sl)

                        def _drop_one(cur_hi, cur_lo, kind, pos):
                            if kind == "hi":
                                return np.delete(cur_hi, pos), cur_lo
                            return cur_hi, np.delete(cur_lo, pos)

                        # Greedy passes handle deep multi-block conflicts in O(depth) LP calls:
                        # try smallest-clipping-bound-first, largest-slack-first, and
                        # smallest-positive-slack-first.
                        for mode, pick_idx in (("bound", 0), ("pos", 0), ("pos", -1)):
                            if found_ok or lp_budget <= 0:
                                break
                            g_hi, g_lo = seed_hi, seed_lo
                            while (
                                (g_hi.size + g_lo.size) > 1
                                and lp_budget > 0
                                and not found_ok
                            ):
                                pos_order, bound_order, _, _ = _next_drop_candidates(
                                    g_hi, g_lo
                                )
                                order = pos_order if mode == "pos" else bound_order
                                if not order:
                                    break
                                kind, pos = order[pick_idx]
                                nxt_hi, nxt_lo = _drop_one(g_hi, g_lo, kind, pos)
                                if nxt_hi.size + nxt_lo.size == 0:
                                    break
                                key = (tuple(nxt_hi.tolist()), tuple(nxt_lo.tolist()))
                                if key not in tested_sets:
                                    tested_sets.add(key)
                                    lp_budget -= 1
                                    accepted = _accept_lp(_solve_ent_lp(nxt_hi, nxt_lo))
                                    if accepted and (
                                        stationarity_tol is not None
                                        or stat_proj <= stat_target
                                    ):
                                        found_ok = True
                                        break
                                g_hi, g_lo = nxt_hi, nxt_lo

                        # Best-first fallback (ordered by clipped stationarity norm) explores
                        # alternative drop branches without combinatorial FIFO blowup.
                        if not found_ok and lp_budget > 0:
                            tie_counter = 0
                            _, _, _, root_score = _next_drop_candidates(seed_hi, seed_lo)
                            pq = [(root_score, 0, tie_counter, seed_hi, seed_lo)]
                            queued_sets = {(tuple(seed_hi.tolist()), tuple(seed_lo.tolist()))}
                            while pq and lp_budget > 0 and not found_ok:
                                best_idx = min(range(len(pq)), key=pq.__getitem__)
                                _, depth, _, cur_hi, cur_lo = pq.pop(best_idx)
                                _, _, all_order, _ = _next_drop_candidates(cur_hi, cur_lo)
                                for kind, pos in all_order:
                                    if lp_budget <= 0:
                                        break
                                    nxt_hi, nxt_lo = _drop_one(cur_hi, cur_lo, kind, pos)
                                    if nxt_hi.size + nxt_lo.size == 0:
                                        continue
                                    key = (tuple(nxt_hi.tolist()), tuple(nxt_lo.tolist()))
                                    res_lp = None
                                    if key not in tested_sets:
                                        tested_sets.add(key)
                                        lp_budget -= 1
                                        res_lp = _solve_ent_lp(nxt_hi, nxt_lo)
                                        accepted = _accept_lp(res_lp)
                                        if accepted and (
                                            stationarity_tol is not None
                                            or stat_proj <= stat_target
                                        ):
                                            found_ok = True
                                            break
                                    if key not in queued_sets and lp_budget > 0:
                                        queued_sets.add(key)
                                        if res_lp is not None and res_lp.success and res_lp.x is not None:
                                            score = float(
                                                np.linalg.norm(
                                                    np.clip(
                                                        g_scaled
                                                        + a_scaled
                                                        @ np.asarray(res_lp.x, dtype=float),
                                                        lo_scaled,
                                                        hi_scaled,
                                                    )
                                                )
                                                * g_scale
                                            )
                                        else:
                                            _, _, _, score = _next_drop_candidates(
                                                nxt_hi, nxt_lo
                                            )
                                        tie_counter += 1
                                        pq.append(
                                            (score, depth + 1, tie_counter, nxt_hi, nxt_lo)
                                        )
                        return found_ok
                    return False

                if not _run_ent_search(ent_hi, ent_lo):
                    if not (
                        np.array_equal(ent_hi_all, ent_hi)
                        and np.array_equal(ent_lo_all, ent_lo)
                    ):
                        _run_ent_search(ent_hi_all, ent_lo_all)

        if stat_proj > stat_target:
            # Fallback ray along summed individual escape steps.
            r_cur = g_scaled + a_scaled @ v_start
            clipped_hi = np.flatnonzero(r_cur > hi_scaled)
            clipped_lo = np.flatnonzero(r_cur < lo_scaled)
            ray = np.zeros(n_active, dtype=float)
            for j in range(n_active):
                col_j = a_scaled[:, j]
                steps = [
                    -r_cur[idx] / col_j[idx]
                    for idx in clipped_hi
                    if col_j[idx] < -1e-15
                ] + [
                    -r_cur[idx] / col_j[idx]
                    for idx in clipped_lo
                    if col_j[idx] > 1e-15
                ]
                if steps:
                    ray[j] = float(min(steps))
            if np.any(ray > 0.0):
                dr = a_scaled @ ray
                alphas = [1.0]
                for idx in clipped_hi:
                    if dr[idx] < -1e-15:
                        alphas.append(float(-r_cur[idx] / dr[idx]))
                for idx in clipped_lo:
                    if dr[idx] > 1e-15:
                        alphas.append(float(-r_cur[idx] / dr[idx]))
                for alpha in sorted(set(alphas)):
                    if alpha <= 0.0:
                        continue
                    u_ray, stat_ray, comp_ray = _run_proj_from(
                        v_start + alpha * ray
                    )
                    ray_ok = (
                        (stationarity_tol is None or stat_ray <= stationarity_tol)
                        and (
                            complementarity_tol is None
                            or comp_ray <= complementarity_tol
                        )
                    )
                    cur_ok = (
                        (stationarity_tol is None or stat_proj <= stationarity_tol)
                        and (
                            complementarity_tol is None
                            or comp_proj <= complementarity_tol
                        )
                    )
                    if (ray_ok and not cur_ok) or (
                        ray_ok == cur_ok
                        and (stat_ray, comp_ray) < (stat_proj, comp_proj)
                    ):
                        u_proj, stat_proj, comp_proj = u_ray, stat_ray, comp_ray
                        if ray_ok:
                            break
        proj_ok = (
            (stationarity_tol is None or stat_proj <= stationarity_tol)
            and (
                complementarity_tol is None
                or comp_proj <= complementarity_tol
            )
        )
        best_ok = (
            (stationarity_tol is None or stat_best <= stationarity_tol)
            and (
                complementarity_tol is None
                or comp_best <= complementarity_tol
            )
        )
        if (proj_ok and not best_ok) or (
            proj_ok == best_ok
            and (stat_proj, comp_proj) < (stat_best, comp_best)
        ):
            u_best = u_proj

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
    lower = np.empty(dimension, dtype=float)
    upper = np.empty(dimension, dtype=float)
    witness_bounds = []
    if len(base_bounds) != dimension:
        raise ValueError("base_bounds length must match x0")
    for index, pair in enumerate(base_bounds):
        if len(pair) != 2:
            raise ValueError("base_bounds[%d] must be a (lower, upper) pair" % index)
        lo, hi = pair
        lo_f = -np.inf if lo is None else float(lo)
        hi_f = np.inf if hi is None else float(hi)
        if np.isnan(lo_f) or np.isnan(hi_f):
            raise ValueError("base_bounds[%d] must not be NaN" % index)
        if lo_f > hi_f:
            raise ValueError("base_bounds[%d] has lower > upper" % index)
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
        return bool(sqp_objective < alm_objective or sqp_wins_tie)
    if sqp_margined_ok:
        return True
    if alm_margined_ok:
        return False
    if alm_physical_ok and sqp_physical_ok:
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
    extras = physics.extras
    if bool(extras.get("nonfinite_evaluation", False)):
        raise _NonFinitePhysics("evaluate_physics flagged a non-finite evaluation")
    step_ok = extras.get("search_step_success", True)
    if step_ok is not None and not bool(step_ok):
        raise _NonFinitePhysics("evaluate_physics flagged a failed search step")
    objective = float(physics.base_value)
    grad = np.asarray(physics.base_grad, dtype=float)
    values = np.asarray(physics.constraint_values, dtype=float)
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
        row = np.asarray(raw_grad, dtype=float)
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
    for key in ("hard_signed_constraint_values", "hard_violation_values"):
        if key in extras:
            arr = np.asarray(extras[key], dtype=float)
            if arr.ndim != 1 or arr.shape != (count,):
                raise ValueError(
                    "extras[%r] shape %s does not match (%d,)"
                    % (key, arr.shape, count)
                )
    hard_values, hard_violation_values, _ = _hard_channels(physics)
    finite = (
        np.isfinite(objective)
        and np.all(np.isfinite(grad))
        and np.all(np.isfinite(values))
        and np.all(np.isfinite(hard_values))
        and np.all(np.isfinite(hard_violation_values))
        and all(np.all(np.isfinite(row)) for row in rows)
    )
    if not finite:
        raise _NonFinitePhysics("evaluation is not finite")
    hard_max_violation = max(
        _max_violation(hard_values),
        _max_violation(hard_violation_values),
    )
    return {
        "objective": objective,
        "grad": grad,
        "values": values,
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

    x0_array = np.asarray(x0, dtype=float)
    if x0_array.ndim != 1:
        raise ValueError("x0 must be one-dimensional")
    x0_array = x0_array.reshape(-1)
    dimension = x0_array.size
    if not 1 <= dimension <= 10000:
        raise ValueError("x0 dimension must be in [1, 10000]")
    if not np.all(np.isfinite(x0_array)):
        raise ValueError("x0 must be finite")

    names_tuple = _validate_constraint_names(constraint_names)
    names = list(names_tuple)
    count = len(names)

    if variable_scales is None:
        scales = np.ones(dimension, dtype=float)
    else:
        scales = np.asarray(variable_scales, dtype=float).reshape(-1)
        if scales.size != dimension:
            raise ValueError("variable_scales length must match x0")
        if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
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
    z0 = x0_projected / scales
    base_lo_z = base_lo / scales
    base_hi_z = base_hi / scales
    smooth_idx_arr = np.asarray(smooth_indices, dtype=int)
    smooth_margins_arr = (
        margins[smooth_idx_arr] if smooth_idx_arr.size > 0 else np.zeros(0, dtype=float)
    )

    def _to_physical(z_value: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(z_value, dtype=float) * scales, base_lo, base_hi)

    def _solver_violations(entry_obj: dict) -> Tuple[float, float, float, float]:
        values_arr = np.asarray(entry_obj["values"], dtype=float)
        hard_arr = np.asarray(entry_obj["hard_values"], dtype=float)
        physical_hard_max = float(entry_obj["hard_max_violation"])
        if smooth_idx_arr.size > 0:
            physical_smooth_max = _max_violation(values_arr[smooth_idx_arr])
            solver_smooth_max = _max_violation(
                values_arr[smooth_idx_arr] + smooth_margins_arr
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
            max(phys_hard, phys_smooth) <= settings.feasibility_tol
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
            arrays = _physics_arrays(physics, dimension, count)
        except _NonFinitePhysics as exc:
            state["last_key"] = key
            state["last_z"] = z_eval.copy()
            state["last_physics"] = None
            state["last_entry"] = None
            state["last_error"] = str(exc)
            raise
        except (ValueError, FloatingPointError) as exc:
            if state["strict_exceptions"]:
                raise
            state["last_key"] = key
            state["last_z"] = z_eval.copy()
            state["last_physics"] = None
            state["last_entry"] = None
            state["last_error"] = str(exc)
            raise _NonFinitePhysics(str(exc)) from exc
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
    initial_objective = float(initial_entry["objective"])
    initial_reference = (
        max(abs(initial_objective), float(settings.objective_scale_floor))
        if settings.dynamic_objective_scale
        else 1.0
    )
    eff_stationarity_tol = float(settings.stationarity_tol)
    eff_comp_tol = float(settings.feasibility_tol)
    shifted_comp_tol = eff_comp_tol / max(1.0, initial_reference)
    if settings.max_objective_drift is not None:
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
    ) -> KKTWitness:
        smooth_vals = (
            np.asarray(entry_obj["values"], dtype=float)[smooth_idx_arr]
            + (smooth_margins_arr if apply_margins else 0.0)
            if smooth_idx_arr.size > 0
            else np.zeros(0, dtype=float)
        )
        smooth_grads = tuple(
            physics_obj.constraint_grads[idx] for idx in smooth_indices
        )
        sub_witness = nonnegative_kkt_witness(
            np.asarray(physics_obj.base_grad, dtype=float) / grad_scale,
            smooth_vals,
            smooth_grads,
            x=x_phys,
            base_bounds=witness_bounds,
            stationarity_tol=(
                eff_stationarity_tol
                if apply_margins
                else eff_stationarity_tol * initial_reference
            ),
            complementarity_tol=(
                shifted_comp_tol if apply_margins else eff_comp_tol
            ),
        )
        full_multipliers = np.zeros(count, dtype=float)
        if smooth_idx_arr.size > 0:
            full_multipliers[smooth_idx_arr] = sub_witness.multipliers
        mapped_active = tuple(
            smooth_indices[idx] for idx in sub_witness.active_indices
        )
        return KKTWitness(
            multipliers=full_multipliers,
            stationarity_norm=sub_witness.stationarity_norm,
            complementarity_gap=sub_witness.complementarity_gap,
            max_violation=sub_witness.max_violation,
            active_indices=mapped_active,
        )

    def _shifted_witness(physics_obj: ALMPhysics, entry_obj: dict, x_phys: np.ndarray) -> KKTWitness:
        return _fit_witness(
            physics_obj,
            entry_obj,
            x_phys,
            apply_margins=True,
            grad_scale=initial_reference,
        )

    def _box_for(z_center: np.ndarray):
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
        current_witness = _shifted_witness(
            current_physics, current_entry, current_x_phys
        )
        current_solver_smooth, current_solver_hard, _, _ = _solver_violations(
            current_entry
        )
        feasible_now = (
            max(current_solver_hard, current_solver_smooth)
            <= settings.feasibility_tol
            and current_topological_ok
        )
        if (
            feasible_now
            and current_witness.stationarity_norm <= eff_stationarity_tol
            and current_witness.complementarity_gap <= shifted_comp_tol
        ):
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
            return float(physics.base_value) * objective_factor

        def _objective_jac(z_value):
            _, physics = _evaluate_at_z(z_value)
            return (
                np.asarray(physics.base_grad, dtype=float).reshape(-1)
                * scales
                * objective_factor
            )

        if smooth_indices:
            def _constraint_fun(z_value):
                _, physics = _evaluate_at_z(z_value)
                values = np.asarray(
                    physics.constraint_values, dtype=float
                ).reshape(-1)
                return -(values[np.asarray(smooth_indices, dtype=int)] + smooth_margin)

            def _constraint_jac(z_value):
                _, physics = _evaluate_at_z(z_value)
                rows = np.asarray(
                    [
                        np.asarray(physics.constraint_grads[index], dtype=float)
                        for index in smooth_indices
                    ],
                    dtype=float,
                )
                return -(rows * scales[np.newaxis, :])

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
                candidate_entry = state["last_entry"]
                step_norm = float(np.linalg.norm(candidate_z - z_current))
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
                candidate_merit = (
                    float(candidate_entry["objective"]) * objective_factor
                    + settings.merit_penalty * candidate_solver_viol
                )
                merit_tol = 1e-12 * max(
                    1.0, abs(current_merit), abs(candidate_merit)
                )
                feasibility_progress = (
                    current_solver_viol > settings.feasibility_tol
                    and (
                        candidate_solver_viol <= settings.feasibility_tol
                        or candidate_solver_viol
                        <= current_solver_viol
                        - max(1e-12, 1e-4 * current_solver_viol)
                    )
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
                elif (
                    not feasibility_progress
                    and candidate_merit > current_merit + merit_tol
                ):
                    reason = (
                        "merit increase (%.6g > %.6g)"
                        % (candidate_merit, current_merit)
                    )
                elif step_norm <= _TINY * max(
                    1.0, float(np.linalg.norm(z_current))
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
            last_accepted_z = z_current.copy()
            last_accepted_physics = current_physics
            last_accepted_entry = current_entry
            accepted_x_phys = _to_physical(z_current)
            if inner_callback is not None:
                inner_callback(np.array(accepted_x_phys, dtype=float, copy=True))
            _consider_best(accepted_x_phys, current_physics, current_entry)
            accepted_steps += 1
            if step_norm <= 1e-10 * max(1.0, float(np.linalg.norm(z_current))):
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
                step_witness = _shifted_witness(
                    current_physics, current_entry, accepted_x_phys
                )
                global_box_active = (
                    settings.global_step_box is not None
                    and float(np.max(np.abs(z_current - z0)))
                    >= float(settings.global_step_box) - 1e-8
                )
                if (
                    step_witness.stationarity_norm <= eff_stationarity_tol
                    and step_witness.complementarity_gap <= shifted_comp_tol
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
        else:
            rejected_steps += 1
            trust_radius = used_radius * float(settings.trust_radius_shrink)
            if trust_radius < float(settings.trust_radius_min):
                floor_x_phys = _to_physical(z_current)
                floor_witness = _shifted_witness(
                    current_physics, current_entry, floor_x_phys
                )
                (
                    floor_solver_smooth,
                    floor_solver_hard,
                    _,
                    _,
                ) = _solver_violations(current_entry)
                if (
                    max(floor_solver_hard, floor_solver_smooth)
                    <= settings.feasibility_tol
                    and current_topological_ok
                    and floor_witness.stationarity_norm <= eff_stationarity_tol
                    and floor_witness.complementarity_gap <= shifted_comp_tol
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
        returned_x = np.asarray(selected_best["x"], dtype=float).copy()
        returned_entry = selected_best["entry"]
        returned_physics = selected_best["physics"]
        restored = not np.array_equal(returned_x, last_x)
        restored_reason = (
            "best certified hard-feasible topological incumbent" if restored else None
        )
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
        ret_phys_smooth,
        ret_phys_hard,
    ) = _solver_violations(returned_entry)
    success = bool(
        termination_reason == "converged"
        and max(ret_solver_hard, ret_solver_smooth) <= settings.feasibility_tol
        and returned_entry["topological_ok"]
        and shifted_returned_witness.stationarity_norm <= eff_stationarity_tol
        and shifted_returned_witness.complementarity_gap <= shifted_comp_tol
        and (
            bool(np.any(margins > 0.0))
            or witness.complementarity_gap <= eff_comp_tol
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
        max_violation=ret_phys_smooth if topological_indices else _max_violation(values),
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
        x_arr = np.array(self.x, dtype=float, copy=True)
        x_arr.setflags(write=False)
        object.__setattr__(self, "x", x_arr)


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
        alm_budget = max(1, int(round(total_budget * fraction)))
        if alm_cfg.max_physics_evals is not None:
            alm_budget = min(alm_budget, int(alm_cfg.max_physics_evals))
        alm_cfg = replace(alm_cfg, max_physics_evals=alm_budget)

    alm_res = minimize_adaptive_alm(
        x0,
        names,
        evaluate_physics,
        alm_cfg,
        variable_scales=variable_scales,
        base_bounds=base_bounds,
        constraint_margins=None if constraint_margins is None else margins,
        topological_constraint_indices=topological_indices,
        topological_check_fn=topological_check_fn,
        inner_callback=inner_callback,
    )

    alm_hard_values = np.asarray(
        alm_res.hard_constraint_values, dtype=float
    ).reshape(-1)
    alm_topo_ok = _run_topological_check(topological_check_fn, alm_res.x)[0]
    if topological_indices:
        alm_topo_ok = alm_topo_ok and all(
            float(alm_hard_values[i]) <= 0.0 for i in topological_indices
        )
    alm_eff_viol = _candidate_margined_violation(
        alm_res.constraint_values,
        alm_hard_values,
        float(alm_res.hard_max_violation),
        margins,
        smooth_indices,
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
            return HybridALMSQPResult(
                x=alm_res.x,
                selected="alm",
                success=bool(alm_res.success and alm_margined_ok),
                termination_reason=alm_res.termination_reason,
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
        evaluate_physics,
        sqp_cfg,
        variable_scales=variable_scales,
        base_bounds=base_bounds,
        constraint_margins=None if constraint_margins is None else margins,
        topological_constraint_indices=topological_indices,
        topological_check_fn=topological_check_fn,
        inner_callback=inner_callback,
    )

    sqp_hard_values = np.asarray(
        sqp_res.hard_constraint_values, dtype=float
    ).reshape(-1)
    sqp_eff_viol = _candidate_margined_violation(
        sqp_res.constraint_values,
        sqp_hard_values,
        float(sqp_res.hard_max_violation),
        margins,
        smooth_indices,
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
        alm_success=bool(alm_res.success),
        sqp_success=bool(sqp_res.success),
        alm_hard_max_violation=float(alm_res.hard_max_violation),
        sqp_hard_max_violation=float(sqp_res.hard_max_violation),
        alm_eff_viol=alm_eff_viol,
        sqp_eff_viol=sqp_eff_viol,
    )

    total_evals = int(alm_res.n_physics_evals + sqp_res.n_physics_evals)
    if choose_sqp:
        same_point = np.array_equal(sqp_res.x, alm_res.x)
        return HybridALMSQPResult(
            x=sqp_res.x,
            selected="sqp",
            success=bool(
                sqp_margined_ok
                and (
                    sqp_res.success
                    or (same_point and alm_margined_ok and alm_res.success)
                )
            ),
            termination_reason=sqp_res.termination_reason,
            objective=float(sqp_res.objective),
            hard_max_violation=float(sqp_res.hard_max_violation),
            topological_ok=bool(sqp_res.topological_ok),
            n_physics_evals=total_evals,
            alm_result=alm_res,
            sqp_result=sqp_res,
        )

    return HybridALMSQPResult(
        x=alm_res.x,
        selected="alm",
        success=bool(alm_margined_ok and alm_res.success),
        termination_reason=alm_res.termination_reason,
        objective=float(alm_res.objective),
        hard_max_violation=float(alm_res.hard_max_violation),
        topological_ok=bool(alm_topo_ok),
        n_physics_evals=total_evals,
        alm_result=alm_res,
        sqp_result=sqp_res,
    )
