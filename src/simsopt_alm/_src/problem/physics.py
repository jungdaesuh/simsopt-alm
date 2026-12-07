"""Build a :func:`minimize_alm` evaluator from simsopt objectives.

A constraint row is ``row(base_objective) -> (signed_value, grad, ...)`` at the dofs just
set: ``signed_value <= 0`` is feasible, ``grad`` spans ``base_objective``'s free dofs, and
trailing items are ignored. ``functools.partial(signed_upper_bound, objective, bound)`` and a
:mod:`simsopt_alm.signed_constraints` kernel with its leading arguments bound are rows.

:class:`ALMPhysics` is what an evaluation depends on besides the multipliers and the
penalty; :func:`cached_alm_evaluator` reuses it when ``minimize_alm`` revisits an x.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from typing import Callable, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from ..alm_math import augmented_inequality_objective
from ..public_api import set_module
from ..state_views import _frozen_event_value, _require_acyclic_containers, _writable_copy
from .evaluation import ALMEvaluation, ALMEvaluator

__all__ = [
    "ALMPhysics",
    "CachedALMEvaluator",
    "alm_problem_physics",
    "cached_alm_evaluator",
    "evaluate_alm_problem",
    "signed_lower_bound",
    "signed_upper_bound",
]

# Evaluation keys ``extras`` may not overlay, and why: the terms that depend
# on the multipliers or the penalty, which ALMPhysics.evaluation computes, and
# the physics that L and its gradient are built from, which has one source.
_RESERVED_EXTRA_KEYS = (
    (
        frozenset(
            (
                "total",
                "grad",
                "positive_shift_values",
                "augmented_term_by_constraint",
                "stationarity_norm",
            )
        ),
        "depend on the multipliers or the penalty; ALMPhysics.evaluation computes them",
    ),
    (
        frozenset(("base_value", "base_grad", "constraint_values", "constraint_grads")),
        "are ALMPhysics fields; pass them to the constructor",
    ),
)


@set_module("simsopt_alm")
@dataclass(frozen=True, eq=False)
class ALMPhysics:
    """The multiplier- and penalty-independent part of one ALM evaluation at one x.

    ``extras`` are further evaluation keys that depend only on x: routing
    (``feasibility_values``, ``dual_update_values``, the hybrid quartet), scales,
    tolerances and diagnostics, but neither the four physics fields nor a term
    that depends on the multipliers or the penalty (``ValueError``); an extra
    ``nonfinite_evaluation=True`` makes ``total`` NaN. The instance owns
    read-only copies of every array it is given and of every mapping, list and
    tuple in ``extras`` (any ``Mapping``, not only a dict), which must not
    contain themselves; other objects in ``extras`` are kept by reference.
    """

    base_value: float
    base_grad: np.ndarray
    constraint_values: np.ndarray
    constraint_grads: Tuple[np.ndarray, ...]
    extras: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        for reserved_keys, reason in _RESERVED_EXTRA_KEYS:
            rejected = sorted(reserved_keys.intersection(self.extras))
            if rejected:
                raise ValueError(f"ALMPhysics extras {rejected} {reason}")
        _require_acyclic_containers(self.extras, context="ALMPhysics extras", path="extras")
        # The solver's read-only copy rule (state_views.py): arrays become read-only
        # copies, mappings read-only views, lists and tuples tuples. One memo
        # per field: its keys are ids of objects alive only during that call.
        for name, value in (
            ("base_value", float(self.base_value)),
            ("base_grad", _frozen_event_value(np.asarray(self.base_grad, dtype=float), {})),
            (
                "constraint_values",
                _frozen_event_value(np.asarray(self.constraint_values, dtype=float), {}),
            ),
            (
                "constraint_grads",
                _frozen_event_value(
                    tuple(np.asarray(grad, dtype=float) for grad in self.constraint_grads), {}
                ),
            ),
            ("extras", _frozen_event_value(dict(self.extras), {})),
        ):
            object.__setattr__(self, name, value)

    def evaluation(self, multipliers, penalty) -> ALMEvaluation:
        """:func:`augmented_inequality_objective` at ``multipliers`` and ``penalty``,
        with ``extras`` overlaid; a new dict whose arrays and lists the caller owns."""
        evaluation = augmented_inequality_objective(
            self.base_value,
            self.base_grad,
            self.constraint_values,
            [grad.copy() for grad in self.constraint_grads],
            multipliers,
            penalty,
        )
        evaluation.update(
            (key, _writable_copy(value)) for key, value in self.extras.items()
        )
        if self.extras.get("nonfinite_evaluation"):
            evaluation["total"] = float("nan")
        return evaluation


@set_module("simsopt_alm")
class CachedALMEvaluator(ALMEvaluator, Protocol):
    """An :class:`ALMEvaluator` that reuses its physics at a revisited x."""

    def cache_clear(self) -> None:
        """Forget the reused physics; the next call evaluates it again."""


class _CachedALMEvaluator:
    """``(x, multipliers, penalty) -> dict`` over one reused :class:`ALMPhysics`."""

    __slots__ = ("_evaluate_physics", "_x_key", "_physics")

    def __init__(self, evaluate_physics: Callable[[np.ndarray], ALMPhysics]):
        self._evaluate_physics = evaluate_physics
        self._x_key = None
        self._physics = None

    def __call__(self, x, multipliers, penalty) -> ALMEvaluation:
        x_array = np.asarray(x, dtype=float)
        x_key = (x_array.shape, x_array.tobytes())
        if x_key != self._x_key:
            self._physics = self._evaluate_physics(x)
            self._x_key = x_key
        return self._physics.evaluation(multipliers, penalty)

    def cache_clear(self) -> None:
        """Forget the reused physics; the next call evaluates it again."""
        self._x_key = None
        self._physics = None


@set_module("simsopt_alm")
def cached_alm_evaluator(
    evaluate_physics: Callable[[np.ndarray], ALMPhysics],
) -> CachedALMEvaluator:
    """The ``evaluate_problem`` of :func:`minimize_alm` for ``evaluate_physics(x) -> ALMPhysics``.

    It calls ``evaluate_physics`` only when x differs bitwise from the last call's
    and otherwise reuses that physics for the new multipliers and penalty. Call its
    ``cache_clear()`` when anything else the physics reads changes. One instance per
    solve, not shared between threads.
    """
    return _CachedALMEvaluator(evaluate_physics)


@set_module("simsopt_alm")
def signed_upper_bound(objective, upper_bound, base_objective):
    """``(objective.J() - upper_bound, gradient)``; the gradient spans ``base_objective``'s free dofs."""
    signed_value = float(objective.J()) - float(upper_bound)
    grad = np.asarray(objective.dJ(partials=True)(base_objective), dtype=float)
    return signed_value, grad


@set_module("simsopt_alm")
def signed_lower_bound(objective, lower_bound, base_objective):
    """``(lower_bound - objective.J(), gradient)``; the gradient spans ``base_objective``'s free dofs."""
    signed_value, grad = signed_upper_bound(objective, lower_bound, base_objective)
    return -signed_value, -grad


def _is_real_dtype(dt) -> bool:
    try:
        dtype = np.dtype(dt)
    except (TypeError, ValueError):
        return False
    return dtype.kind in ("f", "i", "u") or (
        dtype.kind == "V" and dtype.fields is None and np.can_cast(dtype, np.float64, casting="safe")
    )


def _is_real_scale(v) -> bool:
    if isinstance(v, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return False
    return isinstance(v, (Real, np.floating, np.integer)) or (
        getattr(v, "ndim", None) == 0 and getattr(v, "dtype", None) is not None and _is_real_dtype(v.dtype)
    )


def _validated_constraint_scales(constraint_scales: Sequence[float], count: int) -> np.ndarray:
    """Validate positive finite 1D real scales matching ``count`` rows."""
    msg = "constraint_scales must be a 1D sequence of positive finite real numbers"
    if isinstance(constraint_scales, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise ValueError(msg)
    raw_dtype = getattr(constraint_scales, "dtype", None)
    try:
        if raw_dtype is not None and _is_real_dtype(raw_dtype):
            scales = np.array(constraint_scales, dtype=float, copy=True)
        else:
            if raw_dtype is not None:
                if np.dtype(raw_dtype).kind != "O":
                    raise ValueError(msg)
                items = np.asarray(constraint_scales, dtype=object)
                if items.ndim != 1:
                    raise ValueError(f"constraint_scales must have shape ({count},); got {items.shape}")
            else:
                items = list(constraint_scales)
            if any(not _is_real_scale(v) for v in items):
                raise ValueError(msg)
            scales = np.array([float(v) for v in items], dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(str(exc) if isinstance(exc, ValueError) else msg) from exc
    if scales.ndim != 1 or scales.shape != (count,):
        raise ValueError(f"constraint_scales must have shape ({count},); got {scales.shape}")
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise ValueError("constraint_scales must be finite and positive")
    return scales


@set_module("simsopt_alm")
def alm_problem_physics(
    dofs, base_objective, inequalities, *, constraint_scales: Optional[Sequence[float]] = None
) -> ALMPhysics:
    """Set ``base_objective.x = dofs``; return :class:`ALMPhysics` for ``f`` and ``inequalities``.

    Optional positive ``constraint_scales`` divides each row and its gradient
    by its scale and records ``constraint_scales`` and ``raw_constraint_values``.
    """
    inequality_rows = tuple(inequalities)
    scales = None if constraint_scales is None else _validated_constraint_scales(constraint_scales, len(inequality_rows))
    base_objective.x = dofs
    base_value, base_grad = float(base_objective.J()), np.asarray(base_objective.dJ(), dtype=float)
    rows = [row(base_objective)[:2] for row in inequality_rows]
    if scales is None:
        return ALMPhysics(
            base_value=base_value, base_grad=base_grad,
            constraint_values=[v for v, _ in rows], constraint_grads=[g for _, g in rows],
        )
    raw_values = np.array([v for v, _ in rows], dtype=float)
    return ALMPhysics(
        base_value=base_value, base_grad=base_grad,
        constraint_values=raw_values / scales,
        constraint_grads=[np.asarray(g, dtype=float) / float(s) for (_, g), s in zip(rows, scales)],
        extras={"constraint_scales": scales, "raw_constraint_values": raw_values},
    )


@set_module("simsopt_alm")
def evaluate_alm_problem(
    dofs, base_objective, inequalities, multipliers, penalty, *,
    constraint_scales: Optional[Sequence[float]] = None,
) -> ALMEvaluation:
    """Set ``base_objective.x = dofs``; return :func:`augmented_inequality_objective`
    for ``f = base_objective.J()`` and ``inequalities`` (optionally scaled by ``constraint_scales``).
    """
    return alm_problem_physics(
        dofs, base_objective, inequalities, constraint_scales=constraint_scales
    ).evaluation(multipliers, penalty)
