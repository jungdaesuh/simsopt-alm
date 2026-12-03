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

from ._src.alm_math import _bound_projected_gradient
from ._src.problem.physics import ALMPhysics
from ._src.public_api import set_module
from .adaptive import (
    AdaptiveALMResult,
    AdaptiveALMSettings,
    _exact_dot,
    _exact_fsum,
    _exact_linear_residual,
    _hard_channels,
    _is_real_scalar,
    _is_strict_int,
    _normalize_base_bounds,
    _real_array,
    _run_topological_check,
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
    value_f = float(value)
    if not np.isfinite(value_f):
        raise ValueError(f"{name} must be finite")
    return value_f


def _finite_int(name: str, value, minimum: Optional[int] = None) -> int:
    if not _is_strict_int(value):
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
    x_array = _real_array("x", x).reshape(-1)
    if x_array.size != dimension:
        raise ValueError("x length must match base_grad")
    normalized = _normalize_base_bounds(base_bounds, dimension)
    bounds = [
        (
            None if lower_f == -np.inf else lower_f,
            None if upper_f == np.inf else upper_f,
        )
        for lower_f, upper_f in normalized
    ]
    return x_array, bounds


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
            with np.errstate(over="ignore"):
                r_sc = r_phys / scale_r
        return _safe_l2_norm(np.clip(r_sc, lo_raw, hi_raw))

    best_u = u_init.copy()
    best_comp = _exact_dot(constraint_slack, best_u, 0.0)
    best_ok = complementarity_tol is None or best_comp <= complementarity_tol
    best_s = _score_stat(best_u)
    col_norms = _safe_col_norms(a_f)
    col_scale = np.where(col_norms > 1e-300, col_norms, 1.0)

    def _consider(u_try: np.ndarray) -> None:
        nonlocal best_u, best_comp, best_ok, best_s
        if not np.all(np.isfinite(u_try)):
            return
        comp_try = _exact_dot(constraint_slack, u_try, 0.0)
        ok_try = complementarity_tol is None or comp_try <= complementarity_tol
        s_try = _score_stat(u_try)
        if (ok_try and not best_ok) or (
            ok_try == best_ok and (s_try, comp_try) < (best_s, best_comp)
        ):
            best_u = u_try.copy()
            best_comp = comp_try
            best_ok = ok_try
            best_s = s_try

    pos_slack = constraint_slack > 0.0

    for mask in (np.ones(m, dtype=bool), u_init > 0.0):
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        a_sub = a_f[:, idx] / col_scale[idx][np.newaxis, :]
        uk = u_init.copy()
        for _ in range(5):
            r = _exact_linear_residual(g_f, a_f, uk)
            r_norm = _safe_l2_norm(r)
            if r_norm == 0.0 or not np.isfinite(r_norm):
                break
            try:
                du_s, _, _, _ = np.linalg.lstsq(a_sub, -r / r_norm, rcond=None)
            except np.linalg.LinAlgError:
                break
            du = (du_s * r_norm) / col_scale[idx]
            uk_next = uk.copy()
            uk_next[idx] = np.maximum(0.0, uk_next[idx] + du)
            _consider(uk_next)
            if np.array_equal(uk_next, uk):
                # When coarse coordinates are already on their nearest float64
                # lattice point (|du_j| < 0.5 ulp), test symmetric 1D exact
                # coordinate shifts so finer coordinates can still cancel residual.
                for j_col in idx:
                    col_vec = a_f[:, j_col]
                    denom = _exact_dot(col_vec, col_vec, 0.0)
                    if denom > 0.0 and np.isfinite(denom):
                        step_j = -_exact_dot(col_vec, r, 0.0) / denom
                        if np.isfinite(step_j) and step_j != 0.0:
                            u_1d = uk.copy()
                            u_1d[j_col] = max(0.0, float(u_1d[j_col] + step_j))
                            _consider(u_1d)
                break
            if (
                complementarity_tol is not None
                and _exact_dot(constraint_slack, uk_next, 0.0)
                > complementarity_tol
            ):
                s_sub = constraint_slack[idx] / col_scale[idx]
                s_norm = _safe_l2_norm(s_sub)
                uk_c_best = None
                if s_norm > 1e-300:
                    s_hat = s_sub / s_norm
                    comp_uk = _exact_dot(constraint_slack, uk, 0.0)
                    alpha = (complementarity_tol - comp_uk) / s_norm
                    a_s = a_sub @ s_hat
                    a_proj = a_sub - np.outer(a_s, s_hat)
                    rhs = -(r + alpha * a_s)
                    rhs_norm = _safe_l2_norm(rhs)
                    if rhs_norm > 0.0 and np.isfinite(rhs_norm):
                        try:
                            dw, _, _, _ = np.linalg.lstsq(
                                a_proj, rhs / rhs_norm, rcond=None
                            )
                            dw_full = dw * rhs_norm
                            dw_perp = (
                                dw_full - float(np.dot(s_hat, dw_full)) * s_hat
                            )
                            du_c = (alpha * s_hat + dw_perp) / col_scale[idx]
                            uk_c = uk.copy()
                            uk_c[idx] = np.maximum(0.0, uk_c[idx] + du_c)
                            _consider(uk_c)
                            uk_c_best = uk_c
                            comp_c = _exact_dot(constraint_slack, uk_c, 0.0)
                            if comp_c > complementarity_tol and comp_c > 0.0:
                                uk_safe = uk_c.copy()
                                sc = np.nextafter(
                                    complementarity_tol / comp_c, 0.0
                                )
                                uk_safe[pos_slack] *= max(0.0, float(sc))
                                if (
                                    _exact_dot(constraint_slack, uk_safe, 0.0)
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

    # Bounded 1-ULP lattice polish around best_u using exact residuals.
    if best_s > 0.0:
        nz = np.flatnonzero(best_u > 0.0)
        if 1 <= nz.size <= 3:
            u_center = best_u.copy()
            k = int(nz.size)
            for code in range(3 ** k):
                u_try = u_center.copy()
                rem = code
                changed = False
                for pos in range(k):
                    digit = (rem % 3) - 1
                    rem //= 3
                    if digit == -1:
                        u_try[nz[pos]] = max(
                            0.0, float(np.nextafter(u_center[nz[pos]], -np.inf))
                        )
                        changed = True
                    elif digit == 1:
                        u_try[nz[pos]] = float(
                            np.nextafter(u_center[nz[pos]], np.inf)
                        )
                        changed = True
                if changed:
                    _consider(u_try)
        elif 4 <= nz.size <= 16:
            for _ in range(2):
                prev_s = best_s
                for j in nz:
                    val_j = best_u[j]
                    if val_j <= 0.0:
                        continue
                    for nxt in (
                        max(0.0, float(np.nextafter(val_j, -np.inf))),
                        float(np.nextafter(val_j, np.inf)),
                    ):
                        u_try = best_u.copy()
                        u_try[j] = nxt
                        _consider(u_try)
                if best_s >= prev_s:
                    break
    return best_u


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
) -> List[np.ndarray]:
    """Polish multipliers to machine precision for a fixed MILP clipping pattern."""
    _n, m = active_constraint_matrix.shape
    exact_hi = np.isfinite(hi_diff) & (hi_diff == 0.0)
    exact_lo = np.isfinite(lo_diff) & (lo_diff == 0.0)
    exact_both = exact_hi & exact_lo
    free_rows = ~(clip_hi | clip_lo | exact_hi | exact_lo)
    hi_con = (clip_hi | exact_hi) & ~exact_both
    lo_con = (clip_lo | exact_lo) & ~exact_both
    if not np.any(free_rows):
        return []

    a_f = active_constraint_matrix[free_rows]
    g_f = grad[free_rows]
    cands: List[np.ndarray] = []

    # 1) Direct QR/SVD least squares on interior rows (no SLSQP ftol floor).
    col_norms = _safe_col_norms(active_constraint_matrix)
    col_scale = np.where(col_norms > 1e-300, col_norms, 1.0)
    g_norm = _safe_l2_norm(grad)
    v_scale = max(g_norm, r_scale, 1e-300) / col_scale
    a_fv = a_f * v_scale[np.newaxis, :]
    slack_v = constraint_slack * v_scale
    b_f = -g_f
    b_norm = _safe_l2_norm(b_f)
    if b_norm > 1e-300:
        ub_v = np.full(m, np.inf, dtype=float)
        if complementarity_tol is not None:
            pos_s = slack_v > 0.0
            ub_v[pos_s] = complementarity_tol / slack_v[pos_s]
        try:
            ls = lsq_linear(
                a_fv / b_norm,
                b_f / b_norm,
                bounds=(np.zeros(m, dtype=float), ub_v),
            )
            if ls.x is not None and np.all(np.isfinite(ls.x)):
                cands.append(
                    np.maximum(0.0, np.asarray(ls.x, dtype=float) * v_scale)
                )
        except (RuntimeError, ValueError):
            pass
    else:
        cands.append(np.zeros(m, dtype=float))

    # 2) Unit-conditioned residual-shift convex QP around u_seed honoring all
    # pattern clipping inequalities and the complementarity budget.
    r0 = _exact_linear_residual(g_f, a_f, u_seed)
    r0_norm = _safe_l2_norm(r0)
    f_scale = max(r0_norm, r_scale, 1e-300)
    f_col_norms = _safe_col_norms(a_f)
    f_col_scale = np.where(f_col_norms > 1e-300, f_col_norms, col_scale)
    with np.errstate(over="ignore", divide="ignore"):
        du_scale = f_scale / f_col_scale
    if not (np.all(np.isfinite(du_scale)) and np.all(du_scale > 0.0)):
        return cands
    a_d = (a_f * du_scale[np.newaxis, :]) / f_scale
    r0_d = r0 / f_scale
    if not (np.all(np.isfinite(a_d)) and np.all(np.isfinite(r0_d))):
        return cands

    def _obj(d_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        res_v = r0_d + a_d @ d_vec
        return 0.5 * float(np.dot(res_v, res_v)), a_d.T @ res_v

    cons = []
    if complementarity_tol is not None and np.any(constraint_slack > 0.0):
        s_d = constraint_slack * du_scale
        s_rem = complementarity_tol - _exact_dot(constraint_slack, u_seed, 0.0)
        c_sc = max(_safe_l2_norm(s_d), abs(s_rem), 1e-300)
        cons.append(
            {
                "type": "ineq",
                "fun": lambda d_vec, sd=s_d / c_sc, rem=s_rem / c_sc: rem
                - float(np.dot(sd, d_vec)),
                "jac": lambda _d, sd=s_d / c_sc: -sd,
            }
        )
    for idx in np.flatnonzero(hi_con):
        row_i = active_constraint_matrix[idx]
        a_row_d = row_i * du_scale
        rem_i = float(
            _exact_dot(row_i, u_seed, float(grad[idx])) - hi_diff[idx]
        )
        sc_i = max(_safe_l2_norm(a_row_d), abs(rem_i), 1e-300)
        cons.append(
            {
                "type": "ineq",
                "fun": lambda d_vec, ad=a_row_d / sc_i, rm=rem_i / sc_i: rm
                + float(np.dot(ad, d_vec)),
                "jac": lambda _d, ad=a_row_d / sc_i: ad,
            }
        )
    for idx in np.flatnonzero(lo_con):
        row_i = active_constraint_matrix[idx]
        a_row_d = -row_i * du_scale
        rem_i = float(
            lo_diff[idx] - _exact_dot(row_i, u_seed, float(grad[idx]))
        )
        sc_i = max(_safe_l2_norm(a_row_d), abs(rem_i), 1e-300)
        cons.append(
            {
                "type": "ineq",
                "fun": lambda d_vec, ad=a_row_d / sc_i, rm=rem_i / sc_i: rm
                + float(np.dot(ad, d_vec)),
                "jac": lambda _d, ad=a_row_d / sc_i: ad,
            }
        )
    bounds_d = []
    for j in range(m):
        lo_j = float(-u_seed[j] / du_scale[j])
        if complementarity_tol is not None and constraint_slack[j] > 0.0:
            hi_j = float(
                (complementarity_tol / constraint_slack[j] - u_seed[j])
                / du_scale[j]
            )
            if hi_j < lo_j:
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
            u_qp = np.maximum(
                0.0, u_seed + np.asarray(qp_res.x, dtype=float) * du_scale
            )
            cands.append(u_qp)
    except (RuntimeError, ValueError):
        pass

    refined: List[np.ndarray] = []
    lo_score = lo_diff if lo_raw is None else lo_raw
    hi_score = hi_diff if hi_raw is None else hi_raw
    for u_item in [u_seed] + cands:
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
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Solve exact row-scaled HiGHS MILPs for bound-projected KKT multipliers.

    Models ``clip(grad + A u, lo_diff, hi_diff)`` with binary clipping indicators
    on every finite near-bound coordinate and a 10-tangent L2-squared epigraph on
    interior residuals, subject to ``u >= 0`` and ``slack @ u <= complementarity_tol``.
    Returns ``(u, clip_hi_mask, clip_lo_mask)`` tuples for pattern-conditioned
    machine-precision polishing.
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
        r_scale = float(np.median(fin_b))
    else:
        g_norm_tmp = _safe_l2_norm(grad)
        r_scale = g_norm_tmp if g_norm_tmp > 1e-300 else 1.0
    r_scale = max(r_scale, 1e-300)

    with np.errstate(over="ignore"):
        lo_s = lo_diff / r_scale
        hi_s = hi_diff / r_scale
    col_norms = _safe_col_norms(active_constraint_matrix)
    col_scale = np.where(col_norms > 1e-300, col_norms, 1.0)
    g_norm = _safe_l2_norm(grad)
    u_mag = max(g_norm, r_scale)
    v_scale = u_mag / col_scale
    a_phys_v = active_constraint_matrix * v_scale[np.newaxis, :]
    row_s = np.maximum(
        np.maximum(np.abs(grad), np.max(np.abs(a_phys_v), axis=1)),
        r_scale,
    )
    # Keep equality rows scaled near r_scale (capped so matrix entries stay <= 1e6,
    # well inside HiGHS's numerical stability region), with automatic fallback to
    # O(1) row_s normalization if a tight-scaled solve ever fails or stalls.
    row_s_tight = np.maximum(r_scale, row_s * 1e-6)
    slack_s = constraint_slack * v_scale
    tangent_pts = (0.125, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0, 32.0, 128.0)

    def _solve_once(
        big_m: float,
        row_s_eq: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], bool]:
        idx_cur = m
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

        if complementarity_tol is not None:
            for j in range(m):
                if slack_s[j] > 0.0:
                    ub[j] = complementarity_tol / slack_s[j]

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
            # Keep z coefficients >= 1e-5 so HiGHS's 1e-9 small_matrix_value
            # cutoff never silently drops residual variables from equality rows.
            z_unit = max(r_scale, rs_eq * 1e-5)
            z_coeff = z_unit / rs_eq
            z_ratio = z_unit / r_scale
            z_tan_scale = min(z_ratio, 1e4)
            entries = [
                (j, float(a_phys_v[i, j]) / rs_eq)
                for j in range(m)
                if a_phys_v[i, j] != 0.0
            ]
            entries.append((int(z_pos_idx[i]), -z_coeff))
            entries.append((int(z_neg_idx[i]), z_coeff))
            c_obj[z_pos_idx[i]] = 1e-4 * z_tan_scale
            c_obj[z_neg_idx[i]] = 1e-4 * z_tan_scale
            c_obj[sq_idx[i]] = z_tan_scale * z_tan_scale
            for ck in tangent_pts:
                ck_eff = ck / z_tan_scale
                _add_row(
                    [
                        (int(z_pos_idx[i]), 2.0 * ck_eff),
                        (int(z_neg_idx[i]), 2.0 * ck_eff),
                        (int(sq_idx[i]), -1.0),
                    ],
                    -np.inf,
                    ck_eff * ck_eff,
                )
            hi_fin = bool(np.isfinite(hi_s[i]))
            lo_fin = bool(np.isfinite(lo_s[i]))
            # Scale excess variables p/q in rs_eq units (coefficient +/-1.0 in
            # the equality row) so a 1e-7 big-M primal tolerance cannot be
            # amplified by rs_raw/rs_eq into huge phantom residual slack.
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
                # Clipping forbidden (> stationarity_tol): cap interior residual.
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
            _add_row(entries, -float(grad[i]) / rs_eq, -float(grad[i]) / rs_eq)

        if complementarity_tol is not None and np.any(slack_s > 0.0):
            c_sc = complementarity_tol if complementarity_tol > 1e-300 else 1.0
            _add_row(
                [
                    (j, float(slack_s[j]) / c_sc)
                    for j in range(m)
                    if slack_s[j] > 0.0
                ],
                -np.inf,
                complementarity_tol / c_sc,
            )

        if stationarity_tol is not None:
            cap_entries = []
            cap_scale = (
                stationarity_tol * stationarity_tol
                if stationarity_tol > 1e-150
                else 1.0
            )
            for i in range(n):
                if y_hi_idx[i] >= 0:
                    cap_entries.append(
                        (int(y_hi_idx[i]), (float(hi_diff[i]) ** 2) / cap_scale)
                    )
                if y_lo_idx[i] >= 0:
                    cap_entries.append(
                        (int(y_lo_idx[i]), (float(lo_diff[i]) ** 2) / cap_scale)
                    )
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
        u_sol = np.maximum(0.0, np.asarray(res.x[:m], dtype=float) * v_scale)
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

    candidates: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for step_idx, big_m in enumerate((2.0, 50.0, 1e4, 1e7)):
        certified = False
        any_ok = False
        any_hit_m = False
        # Keep big_m * (rs_raw / rs_eq) <= 1e8 so HiGHS stays well-conditioned.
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
                r_cand = _exact_linear_residual(
                    grad, active_constraint_matrix, u_cand
                )
                lo_chk = lo_diff if lo_raw is None else lo_raw
                hi_chk = hi_diff if hi_raw is None else hi_raw
                if residual_scale == 1.0:
                    r_chk = r_cand
                else:
                    with np.errstate(over="ignore"):
                        r_chk = r_cand / residual_scale
                stat_cand = _safe_l2_norm(np.clip(r_chk, lo_chk, hi_chk))
                comp_cand = _exact_dot(constraint_slack, u_cand, 0.0)
                stat_limit = (
                    stationarity_tol
                    if stationarity_tol_scaled is None
                    else stationarity_tol_scaled
                )
                if (
                    stat_limit is not None
                    and stat_cand <= stat_limit
                    and (
                        complementarity_tol is None
                        or comp_cand <= complementarity_tol
                    )
                ):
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
) -> KKTWitness:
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

    def _stationarity(residual: np.ndarray) -> float:
        if scale_r == 1.0:
            scaled_r = residual
        else:
            with np.errstate(over="ignore"):
                scaled_r = residual / scale_r
        if checked_bounds is None:
            return _safe_l2_norm(scaled_r)
        x_array, bounds = checked_bounds
        return _safe_l2_norm(
            _bound_projected_gradient(scaled_r, x_array, bounds)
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
        residual = _exact_linear_residual(
            grad, active_constraint_matrix, lam_active
        )
        return (
            _stationarity(residual),
            _exact_dot(constraint_slack, lam_active, 0.0),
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
        nnls_col_norms = _safe_col_norms(a_mat)
        nnls_col_scale = np.where(nnls_col_norms > 1e-300, nnls_col_norms, 1.0)
        nnls_g_norm = _safe_l2_norm(grad)
        nnls_g_scale = nnls_g_norm if nnls_g_norm > 1e-300 else 1.0
        try:
            fit_scaled, _ = nnls(
                a_mat / nnls_col_scale[np.newaxis, :], -grad / nnls_g_scale
            )
            fit_raw = np.maximum(0.0, np.asarray(fit_scaled, dtype=float)) * (
                nnls_g_scale / nnls_col_scale
            )
        except RuntimeError:
            fit_raw = np.zeros(f_count, dtype=float)
        u_sol = np.maximum(0.0, np.asarray(fit_raw, dtype=float))
        s_sol, c_sol = _metrics(u_sol)
        qr_local = None

        if float(np.dot(s_ext, u_sol)) > 0.0:
            q_mat, r_mat = np.linalg.qr(a_mat, mode="reduced")
            qr_local = (q_mat, r_mat)
            rhs = r_mat @ np.maximum(0.0, np.asarray(fit_raw, dtype=float))
            col_norms = _safe_col_norms(r_mat)
            col_scale = np.where(col_norms > 1e-300, col_norms, 1.0)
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
                s_scale = max(1.0, s_sol, _safe_l2_norm(grad) / scale_r)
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
            g_norm_val = _safe_l2_norm(g_proj)
            g_scale = g_norm_val if g_norm_val > 1e-300 else 1.0
            if np.any(free_cols):
                r_free = r_mat[:, free_cols]
                c_norms = _safe_col_norms(r_free)
                c_scale = np.where(c_norms > 1e-300, c_norms, 1.0)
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
                all_c_norms = _safe_col_norms(r_mat)
                all_c_scale = np.where(
                    all_c_norms > 1e-300, all_c_norms, 1.0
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

                s_dot = _exact_dot(s_ext, u_cap, 0.0)
                if s_dot > complementarity_tol and s_dot > 0.0:
                    scale = np.nextafter(complementarity_tol / s_dot, 0.0)
                    u_cap[pos_slack] *= max(0.0, float(scale))
                    if _exact_dot(s_ext, u_cap, 0.0) > complementarity_tol:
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
        grad_norm_val = _safe_l2_norm(grad)
        g_scale = grad_norm_val if grad_norm_val > 1e-300 else 1.0
        row_norms = _safe_col_norms(active_constraint_matrix)
        row_scale = np.where(row_norms > 1e-300, row_norms, 1.0)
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
                b_norm = _safe_l2_norm(b_sub)
                if b_norm <= 1e-300:
                    v_next = np.zeros(n_active, dtype=float)
                    if _proj_obj(v_next) < _proj_obj(v_pol):
                        v_pol = v_next
                        u_cand = v_pol * v_scale
                    break
                col_norms = _safe_col_norms(a_sub)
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
                s_d = _exact_dot(constraint_slack, u_cand, 0.0)
                if s_d > complementarity_tol and s_d > 0.0:
                    sc = np.nextafter(complementarity_tol / s_d, 0.0)
                    u_cand[pos_c] *= max(0.0, float(sc))
                    if _exact_dot(constraint_slack, u_cand, 0.0) > complementarity_tol:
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
            milp_candidates = _milp_bound_projected_candidates(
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
            )
            has_near_hi_w = np.isfinite(hi_diff) & (hi_diff > 0.0)
            has_near_lo_w = np.isfinite(lo_diff) & (lo_diff < 0.0)
            pol_r_scale = (
                float(stat_tol_phys)
                if (stat_tol_phys is not None and stat_tol_phys > 0.0)
                else max(_safe_l2_norm(grad) * 1e-6, 1e-300)
            )
            for u_milp, clip_hi_y, clip_lo_y in milp_candidates:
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
                        )
                    )
                for u_raw_c in raw_cands:
                    u_c = u_raw_c.copy()
                    if complementarity_tol is not None:
                        pos_c = constraint_slack > 0.0
                        s_m = _exact_dot(constraint_slack, u_c, 0.0)
                        if s_m > complementarity_tol and s_m > 0.0:
                            sc = np.nextafter(complementarity_tol / s_m, 0.0)
                            u_c[pos_c] *= max(0.0, float(sc))
                            if _exact_dot(constraint_slack, u_c, 0.0) > complementarity_tol:
                                u_c[pos_c] *= 1.0 - 1e-14
                    s_m0, c_m0 = _metrics(u_c)
                    v_seed_m = np.where(v_scale > 0.0, u_c / v_scale, 0.0)
                    u_mp, s_mp, c_mp = _run_proj_from(v_seed_m)
                    for cand_u, cand_s, cand_c in (
                        (u_c, s_m0, c_m0),
                        (u_mp, s_mp, c_mp),
                    ):
                        cand_ok = (
                            (stationarity_tol is None or cand_s <= stationarity_tol)
                            and (
                                complementarity_tol is None
                                or cand_c <= complementarity_tol
                            )
                        )
                        cur_ok = (
                            (stationarity_tol is None or stat_proj <= stationarity_tol)
                            and (
                                complementarity_tol is None
                                or comp_proj <= complementarity_tol
                            )
                        )
                        if (cand_ok and not cur_ok) or (
                            cand_ok == cur_ok
                            and (cand_s, cand_c) < (stat_proj, comp_proj)
                        ):
                            u_proj, stat_proj, comp_proj = cand_u, cand_s, cand_c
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
        if (
            proj_ok
            and not best_ok
            and (stationarity_tol is not None or stat_proj <= stat_best)
        ) or (
            proj_ok == best_ok
            and (stat_proj, comp_proj) < (stat_best, comp_best)
        ):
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
                lo_ref = np.array(
                    [
                        -np.inf if ub_i is None else x_ref[i] - ub_i
                        for i, (_lb_i, ub_i) in enumerate(bounds_ref)
                    ],
                    dtype=float,
                )
                hi_ref = np.array(
                    [
                        np.inf if lb_i is None else x_ref[i] - lb_i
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
                )
                stat_ref, comp_ref = _metrics(u_ref)
                ref_ok = (
                    (stationarity_tol is None or stat_ref <= stationarity_tol)
                    and (
                        complementarity_tol is None
                        or comp_ref <= complementarity_tol
                    )
                )
                cur_ok = (
                    (stationarity_tol is None or stat_cur <= stationarity_tol)
                    and (
                        complementarity_tol is None
                        or comp_cur <= complementarity_tol
                    )
                )
                if (
                    ref_ok
                    and not cur_ok
                    and (stationarity_tol is not None or stat_ref <= stat_cur)
                ) or (
                    ref_ok == cur_ok
                    and (stat_ref, comp_ref) < (stat_cur, comp_cur)
                ):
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
    with np.errstate(over="ignore"):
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
        return np.clip(np.asarray(z_value, dtype=float) * scales, base_lo, base_hi)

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
    shifted_comp_tol = eff_comp_tol * min(1.0, initial_reference)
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
        sub_witness = _fit_nonnegative_kkt_witness(
            np.asarray(physics_obj.base_grad, dtype=float),
            smooth_vals,
            smooth_grads,
            x=x_phys,
            base_bounds=witness_bounds,
            stationarity_tol=(
                eff_stationarity_tol
                if apply_margins
                else eff_stationarity_tol * max(1.0, initial_reference)
            ),
            complementarity_tol=(
                shifted_comp_tol if apply_margins else eff_comp_tol
            ),
            residual_scale=grad_scale,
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
        if np.any(
            (u_smooth > 0.0)
            & (
                np.maximum(
                    np.abs(smooth_vals - hard_smooth),
                    np.abs(surr_smooth - hard_smooth),
                )
                > settings.feasibility_tol
            )
        ):
            return True
        if apply_margins:
            hard_comp = _exact_dot(
                u_smooth,
                np.maximum(0.0, -(hard_smooth + smooth_margins_arr)),
                0.0,
            )
            surr_comp = _exact_dot(
                u_smooth,
                np.maximum(0.0, -(surr_smooth + smooth_margins_arr)),
                0.0,
            )
            return max(hard_comp, surr_comp) > shifted_comp_tol
        hard_comp = _exact_dot(u_smooth, np.maximum(0.0, -hard_smooth), 0.0)
        surr_comp = _exact_dot(u_smooth, np.maximum(0.0, -surr_smooth), 0.0)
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
            shifted_w.stationarity_norm > eff_stationarity_tol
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
                step_norm = _safe_l2_norm(candidate_z - z_current)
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

    surrogate_by_x: Dict[bytes, Optional[np.ndarray]] = {}

    def _x_cache_key(x_val: np.ndarray) -> bytes:
        return (np.asarray(x_val, dtype=float).reshape(-1) + 0.0).tobytes()

    def _tracked_physics(x_val: np.ndarray) -> ALMPhysics:
        phys = evaluate_physics(x_val)
        if isinstance(phys, ALMPhysics):
            x_key = _x_cache_key(x_val)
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

    alm_res = minimize_adaptive_alm(
        x0,
        names,
        _tracked_physics,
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
        alm_shift_vals = np.maximum(
            0.0,
            alm_u_vals
            + float(alm_res.penalty) * (alm_s_vals + margins[smooth_idx_arr]),
        )
        alm_surr_shift_vals = np.maximum(
            0.0,
            alm_u_vals
            + float(alm_res.penalty)
            * (alm_surr_vals + margins[smooth_idx_arr]),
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
            if np.any(
                (alm_s_vals != alm_h_vals) | (alm_surr_vals != alm_h_vals)
            ) and np.any(
                (alm_eff_u > 0.0)
                & (
                    np.maximum(
                        np.abs(alm_s_vals - alm_h_vals),
                        np.abs(alm_surr_vals - alm_h_vals),
                    )
                    > sqp_cfg.feasibility_tol
                )
            ):
                alm_hard_comp_ok = False
            else:
                alm_shifted_hard_comp = _exact_dot(
                    alm_eff_u,
                    np.maximum(0.0, -(alm_h_vals + margins[smooth_idx_arr])),
                    0.0,
                )
                alm_shifted_surr_comp = _exact_dot(
                    alm_eff_u,
                    np.maximum(
                        0.0, -(alm_surr_vals + margins[smooth_idx_arr])
                    ),
                    0.0,
                )
                if max(alm_shifted_hard_comp, alm_shifted_surr_comp) > shifted_hard_tol:
                    alm_hard_comp_ok = False
                elif not has_smooth_margins:
                    alm_hard_comp = _exact_dot(
                        alm_eff_u, np.maximum(0.0, -alm_h_vals), 0.0
                    )
                    alm_surr_comp = _exact_dot(
                        alm_eff_u, np.maximum(0.0, -alm_surr_vals), 0.0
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
