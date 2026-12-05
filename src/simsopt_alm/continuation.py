"""Formulation and multi-resolution acceleration for coil optimization.

Four tools that any solver (:func:`simsopt_alm.minimize_alm`,
``minimize_adaptive_alm``, ``minimize_boxed_sqp``) can drive:

* **Coarse-to-fine Fourier prolongation.** Solve at a low Fourier order and a
  coarse quadrature first, then prolongate into the next order. A
  :class:`simsopt.geo.CurveXYZFourier` of order ``M`` stores
  ``3 * (2 * M + 1)`` dofs as three axis blocks, each laid out
  ``[c(0), s(1), c(1), s(2), c(2), ..., s(M), c(M)]``.
  :func:`prolongate_curve_fourier_coeffs` copies the shared modes and
  zero-pads (or truncates) the rest in that layout, so the curve geometry is
  unchanged by a prolongation. :func:`prolongate_fourier_dofs` does the same
  for a concatenated vector of curves plus trailing dofs such as free coil
  currents, which it copies verbatim. :func:`transfer_curve_and_current_dofs`
  copies each curve and each current instance-by-instance between two
  ``CoilModel``-like sets, never through SIMSOPT's global object-ID ordering,
  so two independently built models cannot permute each other's dofs.

* **LSE temperature annealing.** :func:`anneal_temperature_schedule` returns
  the geometric cooling schedule ``T_0 -> T_end`` for the log-sum-exp
  smoothing temperature of the signed constraints, closing the fixed-
  temperature flux gap across continuation stages. Interpolation happens in
  log space, so a schedule spanning the whole admissible range does not
  underflow.

* **Multi-stage continuation.** :func:`run_continuation` threads a warm start
  (coordinates and physical multipliers) through :class:`ContinuationStage`
  entries, calls a solver-agnostic ``run_stage(stage, x0, multipliers,
  max_evals)`` callback, optionally prolongates the coordinates between stages,
  enforces an optional global evaluation budget and records per-stage
  provenance in :class:`StageResult` / :class:`ContinuationResult`.

* **Tangential arclength gauge.** A ``CurveXYZFourier`` representation is not
  unique: reparameterizing the curve changes the Fourier coefficients without
  changing the curve image, leaving objective Hessians with exact zero modes
  along those directions. :func:`arclength_variation_value_and_grad` measures
  the variance of ``||gamma'||``, which vanishes exactly for a uniform-speed
  parameterization and adds curvature along speed-changing directions.
  :func:`arclength_variation_curve_objective`
  wraps it as a SIMSOPT-compatible objective with an analytic gradient through
  a duck-typed ``curve.gammadash()`` /
  ``curve.dgammadash_by_dcoeff_vjp(...)(objective_optimizable)`` pair, so this
  module does not import ``simsopt``.

Domain: Fourier orders are integers ``>= 0``; DOF vectors have exactly
``3 * (2 * order + 1)`` entries per curve; temperatures lie in
``TEMPERATURE_RANGE`` with ``t_end <= t_start``; ``gammadash`` has shape
``(N_q, 3)`` with ``N_q >= 2`` and every speed ``||gamma'_q||`` positive.
Everything else (non-finite values, negative orders, mismatched lengths,
degenerate tangents) raises ``ValueError`` naming the offending value.
"""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass, field, fields
from numbers import Integral, Real
from types import MappingProxyType
from typing import Callable, Mapping, Optional, Sequence, Tuple

import numpy as np

from ._src.public_api import set_module

# Match signed_constraints.TEMPERATURE_RANGE while keeping SIMSOPT optional.
TEMPERATURE_RANGE = (1.0e-100, 1.0e100)

__all__ = [
    "ContinuationResult",
    "ContinuationStage",
    "StageResult",
    "StageBudgetExceeded",
    "anneal_temperature_schedule",
    "arclength_variation_curve_objective",
    "arclength_variation_value_and_grad",
    "prolongate_curve_fourier_coeffs",
    "prolongate_fourier_dofs",
    "run_continuation",
    "transfer_curve_and_current_dofs",
]


_MAX_SAFE_INT = (1 << 31) - 1
_MAX_SCHEDULE_STAGES = 1_000_000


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


def _require_count(value, name, minimum=0, maximum=_MAX_SAFE_INT):
    """An integer in ``[minimum, maximum]``, with booleans excluded."""
    if not _is_strict_int(value):
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")
    out = int(value)
    if out < minimum or (maximum is not None and out > maximum):
        raise ValueError(
            f"{name} must be an integer in [{minimum}, {maximum}]; got {value!r}"
        )
    return out


def _is_real_scalar(value) -> bool:
    if isinstance(value, (bool, np.bool_, np.timedelta64, np.datetime64)):
        return False
    if isinstance(value, (Real, np.floating, np.integer)):
        return True
    if hasattr(value, "ndim") and hasattr(value, "dtype"):
        try:
            if value.ndim == 0:
                return _is_real_dtype(value.dtype)
        except (TypeError, ValueError):
            return False
    return False


def _require_temperature(value):
    lower, upper = TEMPERATURE_RANGE
    error = f"smoothing temperature must lie in [{lower:g}, {upper:g}]; got {value!r}"
    if isinstance(value, (str, bytes, bool, np.bool_)):
        raise ValueError(error)
    try:
        arr = np.asarray(value)
        if arr.ndim != 0 or np.iscomplexobj(arr) or not _is_real_scalar(arr.item()):
            raise ValueError
        temperature = float(arr.item())
    except (TypeError, ValueError, OverflowError):
        raise ValueError(error) from None
    if not lower <= temperature <= upper:
        raise ValueError(error)
    return temperature


def _ordered_iterable(name: str, value) -> list:
    """Materialize an ordered iterable, rejecting strings, bytes, mappings, sets, and typed numeric arrays."""
    if isinstance(value, (str, bytes, Mapping, set, frozenset)):
        raise ValueError(f"{name} must be an ordered sequence")
    raw_dtype = getattr(value, "dtype", None)
    if raw_dtype is not None:
        try:
            np_dt = np.dtype(raw_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an ordered sequence") from exc
        if getattr(value, "ndim", None) != 1 or np_dt.kind != "O":
            raise ValueError(f"{name} must be an ordered sequence")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an ordered sequence") from exc


def _require_finite_array(values, name, ndim=None):
    """``values`` as a finite float ``ndarray``; ``ValueError`` otherwise."""
    if isinstance(values, (str, bytes, bool, np.bool_, Mapping, set, frozenset)):
        raise ValueError(f"{name} must be a real float array")
    try:
        raw_dtype = getattr(values, "dtype", None)
        if raw_dtype is not None:
            np_dt = np.dtype(raw_dtype)
            if _is_real_dtype(np_dt):
                array = np.array(values, dtype=float, copy=True)
            elif np_dt.kind == "O":
                raw = np.asarray(values, dtype=object)
                flat = [item for item in raw.reshape(-1)]
                for item in flat:
                    if not _is_real_scalar(item):
                        raise ValueError
                array = np.array([float(item) for item in flat], dtype=float).reshape(
                    raw.shape
                )
            else:
                raise ValueError
        else:
            raw = np.asarray(values, dtype=object)
            flat = [item for item in raw.reshape(-1)]
            for item in flat:
                if not _is_real_scalar(item):
                    raise ValueError
            array = np.array([float(item) for item in flat], dtype=float).reshape(
                raw.shape
            )
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a real float array") from None
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional; got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _curve_block_length(order):
    """Number of dofs of one ``CurveXYZFourier`` axis block at ``order``."""
    return 2 * order + 1


@set_module("simsopt_alm.continuation")
def prolongate_curve_fourier_coeffs(
    coeffs: np.ndarray, src_order: int, dst_order: int
) -> np.ndarray:
    """Map one ``CurveXYZFourier`` coefficient vector between Fourier orders.

    ``coeffs`` holds ``3 * (2 * src_order + 1)`` entries in SIMSOPT's layout:
    three axis blocks of ``[c(0), s(1), c(1), ..., s(M), c(M)]``. The result
    holds ``3 * (2 * dst_order + 1)`` entries with every shared mode
    ``0..min(src_order, dst_order)`` copied exactly; higher modes are
    zero-padded when ``dst_order > src_order`` and dropped when
    ``dst_order < src_order``. Prolongation preserves the sampled curve
    exactly: ``dst.gamma() == src.gamma()`` at the same quadrature points.

    Raises ``ValueError`` for a non-integer or negative order, a wrong-length
    or non-finite coefficient vector.
    """
    src_order = _require_count(src_order, "src_order")
    dst_order = _require_count(dst_order, "dst_order")
    array = _require_finite_array(coeffs, "coeffs", ndim=1)
    expected = 3 * _curve_block_length(src_order)
    if array.size != expected:
        raise ValueError(
            f"coeffs must have 3 * (2 * src_order + 1) = {expected} entries for "
            f"src_order={src_order}; got {array.size}"
        )
    shared = _curve_block_length(min(src_order, dst_order))
    src_block = _curve_block_length(src_order)
    dst_block = _curve_block_length(dst_order)
    result = np.zeros(3 * dst_block, dtype=float)
    for axis in range(3):
        start = axis * src_block
        result[axis * dst_block : axis * dst_block + shared] = array[
            start : start + shared
        ]
    return result


@set_module("simsopt_alm.continuation")
def prolongate_fourier_dofs(
    x_src: np.ndarray,
    *,
    n_curves: int,
    src_order: int,
    dst_order: int,
    n_trailing_dofs: int = 0,
) -> np.ndarray:
    """Prolongate ``n_curves`` concatenated Fourier curves and trailing dofs.

    ``x_src`` is ``[curve_0, ..., curve_{n_curves - 1}, trailing_dofs]`` with
    each curve block of length ``3 * (2 * src_order + 1)``. Every curve is
    mapped with :func:`prolongate_curve_fourier_coeffs`; the last
    ``n_trailing_dofs`` entries (e.g. free coil currents) are copied verbatim.

    Raises ``ValueError`` for non-integer or negative counts/orders, a
    wrong-length or non-finite vector.
    """
    n_curves = _require_count(n_curves, "n_curves")
    src_order = _require_count(src_order, "src_order")
    dst_order = _require_count(dst_order, "dst_order")
    n_trailing_dofs = _require_count(n_trailing_dofs, "n_trailing_dofs")
    array = _require_finite_array(x_src, "x_src", ndim=1)
    src_block = 3 * _curve_block_length(src_order)
    dst_block = 3 * _curve_block_length(dst_order)
    expected = n_curves * src_block + n_trailing_dofs
    if array.size != expected:
        raise ValueError(
            f"x_src must have n_curves * 3 * (2 * src_order + 1) + "
            f"n_trailing_dofs = {expected} entries for n_curves={n_curves}, "
            f"src_order={src_order}, n_trailing_dofs={n_trailing_dofs}; "
            f"got {array.size}"
        )
    result = np.empty(n_curves * dst_block + n_trailing_dofs, dtype=float)
    for index in range(n_curves):
        source = array[index * src_block : (index + 1) * src_block]
        result[index * dst_block : (index + 1) * dst_block] = (
            prolongate_curve_fourier_coeffs(source, src_order, dst_order)
        )
    if n_trailing_dofs:
        result[n_curves * dst_block :] = array[n_curves * src_block :]
    return result


@set_module("simsopt_alm.continuation")
def transfer_curve_and_current_dofs(
    src_curves: Sequence[object],
    dst_curves: Sequence[object],
    src_currents: Sequence[object] = (),
    dst_currents: Sequence[object] = (),
) -> None:
    """Copy curves and currents instance-by-instance between two coil sets.

    Each ``src_curves[k]`` / ``dst_curves[k]`` pair is a SIMSOPT-like curve
    with ``order`` and ``x``; the source coefficients are prolongated into the
    destination order with :func:`prolongate_curve_fourier_coeffs` and assigned
    to ``dst_curves[k].x``. Each ``src_currents[k]`` / ``dst_currents[k]`` pair
    (SIMSOPT ``Current`` objects, or anything with ``x``) copies its values
    verbatim. The transfer never relies on SIMSOPT's global object-ID DOF
    ordering, so two independently constructed models cannot permute each
    other's dofs.

    Raises ``ValueError`` for unequal curve or current counts, mismatched
    coefficient or current shapes, or non-finite coefficients or currents.
    All vectors are checked before writing any destination.
    """
    sources = _ordered_iterable("src_curves", src_curves)
    destinations = _ordered_iterable("dst_curves", dst_curves)
    if len(sources) != len(destinations):
        raise ValueError(
            "src_curves and dst_curves must have the same length; got "
            f"{len(sources)} and {len(destinations)}"
        )
    source_currents = _ordered_iterable("src_currents", src_currents)
    destination_currents = _ordered_iterable("dst_currents", dst_currents)
    if len(source_currents) != len(destination_currents):
        raise ValueError(
            "src_currents and dst_currents must have the same length; got "
            f"{len(source_currents)} and {len(destination_currents)}"
        )
    def _target_storage_obj(obj):
        node = obj
        seen = set()
        while id(node) not in seen:
            seen.add(id(node))
            inner = getattr(node, "current_to_scale", None)
            if inner is None:
                break
            node = inner
        return getattr(node, "dofs", node)

    updates = []
    seen_targets = set()
    retained_targets = []
    for index, (source, destination) in enumerate(zip(sources, destinations)):
        target_obj = _target_storage_obj(destination)
        target_id = id(target_obj)
        if target_id in seen_targets:
            raise ValueError(
                f"dst_curves[{index}] duplicates an earlier destination target"
            )
        seen_targets.add(target_id)
        retained_targets.append(target_obj)
        src_order = _require_count(
            getattr(source, "order", None), f"src_curves[{index}].order"
        )
        dst_order = _require_count(
            getattr(destination, "order", None), f"dst_curves[{index}].order"
        )
        source_coeffs = _require_finite_array(
            source.x, f"src_curves[{index}].x", ndim=1
        )
        expected = 3 * _curve_block_length(dst_order)
        name = f"dst_curves[{index}].x"
        destination_coeffs = _require_finite_array(destination.x, name, ndim=1)
        if destination_coeffs.size != expected:
            raise ValueError(
                f"{name} must have 3 * (2 * dst_order + 1) = "
                f"{expected} entries for dst_order={dst_order}; got "
                f"{destination_coeffs.size}"
            )
        updates.append(
            (
                destination,
                "x",
                destination_coeffs.copy(),
                prolongate_curve_fourier_coeffs(source_coeffs, src_order, dst_order),
            )
        )
    for index, (source, destination) in enumerate(
        zip(source_currents, destination_currents)
    ):
        target_obj = _target_storage_obj(destination)
        target_id = id(target_obj)
        if target_id in seen_targets:
            raise ValueError(
                f"dst_currents[{index}] duplicates an earlier destination target"
            )
        seen_targets.add(target_id)
        retained_targets.append(target_obj)
        values = _require_finite_array(source.x, f"src_currents[{index}].x", ndim=1)
        name = f"dst_currents[{index}].x"
        current = _require_finite_array(destination.x, name, ndim=1)
        if current.shape != values.shape:
            raise ValueError(f"{name} must have shape {values.shape}; got {current.shape}")
        if values.size > 0:
            updates.append((destination, "x", current.copy(), values.copy()))
        else:
            src_full = getattr(source, "full_x", None)
            dst_full = getattr(destination, "full_x", None)
            if src_full is None or dst_full is None:
                raise ValueError(
                    f"dst_currents[{index}] has no free dofs and no full_x "
                    "attribute for transferring fixed current values"
                )
            src_full_arr = _require_finite_array(
                src_full, f"src_currents[{index}].full_x", ndim=1
            )
            dst_full_arr = _require_finite_array(
                dst_full, f"dst_currents[{index}].full_x", ndim=1
            )
            if src_full_arr.shape != dst_full_arr.shape:
                raise ValueError(
                    f"dst_currents[{index}].full_x must have shape "
                    f"{src_full_arr.shape}; got {dst_full_arr.shape}"
                )
            updates.append(
                (destination, "full_x", dst_full_arr.copy(), src_full_arr.copy())
            )
    applied = []
    try:
        for destination, attr, previous, new_values in updates:
            applied.append((destination, attr, previous))
            setattr(destination, attr, new_values)
    except Exception:
        for destination, attr, previous in reversed(applied):
            try:
                setattr(destination, attr, previous)
            except Exception:
                pass
        raise


@set_module("simsopt_alm.continuation")
def anneal_temperature_schedule(
    t_start: float, t_end: float, num_stages: int
) -> Tuple[float, ...]:
    """Geometric LSE temperature schedule from ``t_start`` to ``t_end``.

    Returns ``num_stages`` temperatures, geometrically spaced in log space so
    every entry lies in ``[t_end, t_start]`` and the endpoints are exact:
    ``schedule[0] == t_start`` and ``schedule[-1] == t_end``. A single stage
    returns ``(t_start,)``.

    Raises ``ValueError`` unless both temperatures lie in
    ``TEMPERATURE_RANGE``, ``t_end <= t_start`` and ``num_stages >= 1``.
    """
    start = _require_temperature(t_start)
    end = _require_temperature(t_end)
    if not end <= start:
        raise ValueError(
            f"t_end must not exceed t_start; got t_start={t_start!r}, "
            f"t_end={t_end!r}"
        )
    stages = _require_count(
        num_stages, "num_stages", minimum=1, maximum=_MAX_SCHEDULE_STAGES
    )
    if stages == 1:
        return (start,)
    if start == end:
        return (start,) * stages
    log_start = np.log(start)
    log_end = np.log(end)
    fractions = np.arange(stages, dtype=float) / (stages - 1)
    values = np.exp(log_start + fractions * (log_end - log_start))
    np.clip(values, end, start, out=values)
    values[0] = start
    values[-1] = end
    return tuple(float(value) for value in values)


@set_module("simsopt_alm.continuation")
def arclength_variation_value_and_grad(
    gammadash: np.ndarray, *, normalized: bool = True
) -> Tuple[float, np.ndarray]:
    """Variance of the tangent speed and its exact gradient.

    With ``l_q = ||gammadash_q||_2`` and ``l_bar = mean(l)``, returns
    ``(V, dV/dgammadash)`` where

    * ``normalized=False``: ``V = 0.5 * mean((l - l_bar)^2)`` and
      ``dV/dl_q = (l_q - l_bar) / N_q``;
    * ``normalized=True``: ``V = 0.5 * mean((l - l_bar)^2) / l_bar^2`` and
      ``dV/dl_q = (l_q * l_bar - mean(l^2)) / (N_q * l_bar^3)``.

    The gradient with respect to the tangents is ``(dV/dl_q) * gammadash_q /
    l_q``. ``V`` vanishes exactly for a uniform-speed (constant ``l``)
    parameterization. At uniform speed it adds positive curvature along
    reparameterizations that change the speed, leaving the constant phase
    shift of a closed curve free.

    Raises ``ValueError`` for a shape other than ``(N_q, 3)`` with ``N_q >= 2``,
    a non-finite entry, or a non-positive speed ``l_q``.
    """
    array = _require_finite_array(gammadash, "gammadash", ndim=2)
    if array.shape[1] != 3:
        raise ValueError(
            f"gammadash must have shape (N_q, 3); got {array.shape}"
        )
    count = array.shape[0]
    if count < 2:
        raise ValueError(f"gammadash must have at least 2 samples; got {count}")
    with np.errstate(over="ignore", under="ignore"):
        speeds = np.hypot(np.hypot(array[:, 0], array[:, 1]), array[:, 2])
    valid = np.isfinite(speeds) & (speeds > 0.0)
    if not np.all(valid):
        bad = int(np.flatnonzero(~valid)[0])
        raise ValueError(
            f"every gammadash speed ||gamma'_q|| must be positive and finite; got "
            f"{speeds[bad]!r} at q={bad}"
        )
    # Center before squaring to resolve even very small departures from
    # constant speed. Scale first to keep the variance and mean in range.
    scale = speeds.max()
    mean_speed = np.mean(speeds / scale)
    offsets = (speeds - scale) / scale
    deviations = offsets - offsets.mean()
    half_variance = 0.5 * np.mean(deviations**2)
    directions = array / speeds[:, None]
    with np.errstate(over="ignore", under="ignore"):
        if normalized:
            value = half_variance / mean_speed**2
            slopes = (deviations / mean_speed**2 - 2 * value / mean_speed) / count
            gradient = (slopes[:, None] * directions) / scale
        else:
            rms = scale * np.sqrt(half_variance)
            value = rms**2
            gradient = ((deviations / count * scale)[:, None] * directions)
    if not np.isfinite(value) or not np.all(np.isfinite(gradient)):
        raise ValueError("arclength variation is not representable as finite floats")
    return float(value), gradient


@set_module("simsopt_alm.continuation")
def arclength_variation_curve_objective(
    curve: object, objective_optimizable: object, *, normalized: bool = True
) -> Tuple[float, np.ndarray]:
    """Arclength variation of ``curve`` and its gradient over free dofs.

    Duck-typed: samples ``curve.gammadash()`` (shape ``(N_q, 3)``), evaluates
    :func:`arclength_variation_value_and_grad`, and contracts with
    ``curve.dgammadash_by_dcoeff_vjp(dV_dgammadash)(objective_optimizable)``
    (SIMSOPT's ``Derivative`` or a plain array). ``objective_optimizable`` is
    the SIMSOPT object whose free dofs the gradient is returned over, so this
    works for a curve alone or for a model owning it without importing
    ``simsopt``.

    Raises ``ValueError`` under the same conditions as
    :func:`arclength_variation_value_and_grad`, or when the contracted
    gradient is non-finite.
    """
    value, dvalue_dtangents = arclength_variation_value_and_grad(
        curve.gammadash(), normalized=normalized
    )
    free_x = getattr(objective_optimizable, "x", None)
    if free_x is not None and np.size(free_x) == 0:
        return float(value), np.zeros(0, dtype=float)
    vjp = curve.dgammadash_by_dcoeff_vjp(dvalue_dtangents)
    if callable(vjp) and not isinstance(vjp, np.ndarray):
        gradient = np.asarray(vjp(objective_optimizable), dtype=float)
    else:
        gradient = np.asarray(vjp, dtype=float)
    if not np.all(np.isfinite(gradient)):
        raise ValueError(
            "curve.dgammadash_by_dcoeff_vjp returned a non-finite gradient"
        )
    return float(value), gradient


def _readonly(array):
    """A read-only float copy of ``array``."""
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _require_finite_float(value, name, minimum=None):
    """A finite result scalar, optionally bounded below."""
    domain = "finite" if minimum is None else f"finite and >= {minimum}"
    error = f"{name} must be {domain}; got {value!r}"
    if isinstance(value, (str, bytes, bool, np.bool_)):
        raise ValueError(error)
    try:
        arr = np.asarray(value)
        if arr.ndim != 0 or np.iscomplexobj(arr) or not _is_real_scalar(arr.item()):
            raise ValueError
        number = float(arr.item())
    except (TypeError, ValueError, OverflowError):
        raise ValueError(error) from None
    if not np.isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(error)
    return number


class _StageMetadata(Mapping):
    """A read-only mapping that can be reconstructed by pickle and deepcopy."""

    def __init__(self, entries):
        self._entries = MappingProxyType(dict(entries))

    def __getitem__(self, key):
        return self._entries[key]

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def __deepcopy__(self, memo):
        # asdict deep-copies mapping leaves; the stage constructor freezes its copy.
        return deepcopy(dict(self._entries), memo)

    def __reduce__(self):
        return type(self), (dict(self._entries),)


class _ContinuationRecord:
    def __reduce__(self):
        # Re-run the constructors so restored NumPy arrays are also read-only.
        return type(self), tuple(getattr(self, item.name) for item in fields(self))


@set_module("simsopt_alm.continuation")
@dataclass(frozen=True)
class ContinuationStage(_ContinuationRecord):
    """One continuation stage: a Fourier order and a smoothing temperature.

    ``quadpoints`` (if given) is the coarse quadrature count the stage should
    use; ``max_evals`` caps the evaluations the stage may spend; ``metadata``
    is an immutable mapping of caller diagnostics. ``fourier_order`` must be a
    nonnegative integer, ``temperature`` must lie in ``TEMPERATURE_RANGE``,
    ``quadpoints`` must be a positive integer and ``max_evals`` a nonnegative
    one. Raises ``ValueError`` otherwise.
    """

    name: str
    fourier_order: int
    temperature: float
    quadpoints: Optional[int] = None
    max_evals: Optional[int] = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"stage name must be a non-empty str; got {self.name!r}")
        object.__setattr__(
            self, "fourier_order", _require_count(self.fourier_order, "fourier_order")
        )
        object.__setattr__(
            self, "temperature", _require_temperature(self.temperature)
        )
        if self.quadpoints is not None:
            quadpoints = _require_count(self.quadpoints, "quadpoints", minimum=1)
            object.__setattr__(self, "quadpoints", quadpoints)
        if self.max_evals is not None:
            object.__setattr__(
                self, "max_evals", _require_count(self.max_evals, "max_evals")
            )
        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"metadata must be a mapping; got {self.metadata!r}")
        metadata = dict(self.metadata)
        for key in metadata:
            if not isinstance(key, str):
                raise ValueError(f"metadata keys must be str; got {key!r}")
        object.__setattr__(self, "metadata", _StageMetadata(metadata))


@set_module("simsopt_alm.continuation")
@dataclass(frozen=True)
class StageResult(_ContinuationRecord):
    """Outcome of one :class:`ContinuationStage`, with provenance.

    ``x`` and ``multipliers`` are stored as read-only float arrays;
    ``elapsed_s`` is wall-clock seconds, ``n_evals`` the evaluations spent.
    Raises ``ValueError`` for non-finite values, a negative evaluation count
    or elapsed time, or a non-boolean ``success``.
    """

    stage: ContinuationStage
    x: np.ndarray
    objective: float
    max_violation: float
    multipliers: Optional[np.ndarray]
    n_evals: int
    elapsed_s: float
    success: bool
    termination_reason: str

    def __post_init__(self):
        if not isinstance(self.stage, ContinuationStage):
            raise ValueError(
                f"stage must be a ContinuationStage; got {type(self.stage).__name__}"
            )
        object.__setattr__(
            self, "x", _readonly(_require_finite_array(self.x, "x", 1))
        )
        object.__setattr__(self, "objective", _require_finite_float(self.objective, "objective"))
        object.__setattr__(
            self,
            "max_violation",
            _require_finite_float(self.max_violation, "max_violation", minimum=0),
        )
        if self.multipliers is not None:
            multipliers = _require_finite_array(self.multipliers, "multipliers", 1)
            if np.any(multipliers < 0.0):
                raise ValueError("multipliers must be nonnegative")
            object.__setattr__(self, "multipliers", _readonly(multipliers))
        object.__setattr__(self, "n_evals", _require_count(self.n_evals, "n_evals"))
        object.__setattr__(
            self, "elapsed_s", _require_finite_float(self.elapsed_s, "elapsed_s", minimum=0)
        )
        if not isinstance(self.success, (bool, np.bool_)):
            raise ValueError(f"success must be a bool; got {self.success!r}")
        object.__setattr__(self, "success", bool(self.success))
        if not isinstance(self.termination_reason, str):
            raise ValueError(
                f"termination_reason must be a str; got {self.termination_reason!r}"
            )


@set_module("simsopt_alm.continuation")
@dataclass(frozen=True)
class ContinuationResult(_ContinuationRecord):
    """Outcome of :func:`run_continuation`: final state and every stage.

    ``x`` is the read-only final coordinates, ``stages`` the completed
    :class:`StageResult` entries in order, ``total_evals`` their evaluation
    sum and ``total_elapsed_s`` the driver's wall-clock time. ``success`` is
    true only when every requested stage ran and the last one succeeded.
    """

    x: np.ndarray
    objective: float
    max_violation: float
    success: bool
    total_evals: int
    total_elapsed_s: float
    stages: Tuple[StageResult, ...]

    def __post_init__(self):
        object.__setattr__(
            self, "x", _readonly(_require_finite_array(self.x, "x", 1))
        )
        object.__setattr__(self, "objective", _require_finite_float(self.objective, "objective"))
        object.__setattr__(
            self,
            "max_violation",
            _require_finite_float(self.max_violation, "max_violation", minimum=0),
        )
        if not isinstance(self.success, (bool, np.bool_)):
            raise ValueError(f"success must be a bool; got {self.success!r}")
        object.__setattr__(self, "success", bool(self.success))
        object.__setattr__(
            self, "total_evals", _require_count(self.total_evals, "total_evals")
        )
        object.__setattr__(
            self, "total_elapsed_s",
            _require_finite_float(self.total_elapsed_s, "total_elapsed_s", minimum=0),
        )
        stages = tuple(_ordered_iterable("stages", self.stages))
        for result in stages:
            if not isinstance(result, StageResult):
                raise ValueError(
                    "stages must contain StageResult entries; got "
                    f"{type(result).__name__}"
                )
        object.__setattr__(self, "stages", stages)


def _coerce_stage_result(raw, stage, elapsed_s):
    """A :class:`StageResult` for ``stage`` from ``raw`` (result or mapping)."""
    if isinstance(raw, StageResult):
        return StageResult(
            stage=stage,
            x=raw.x,
            objective=raw.objective,
            max_violation=raw.max_violation,
            multipliers=raw.multipliers,
            n_evals=raw.n_evals,
            elapsed_s=elapsed_s,
            success=raw.success,
            termination_reason=raw.termination_reason,
        )

    def get(name, default=None):
        if isinstance(raw, Mapping):
            return raw.get(name, default)
        return getattr(raw, name, default)

    missing = [
        name
        for name in (
            "x",
            "objective",
            "max_violation",
            "n_evals",
            "success",
            "termination_reason",
        )
        if get(name) is None
    ]
    if missing:
        raise ValueError(
            "run_stage result is missing required field(s): " + ", ".join(missing)
        )
    return StageResult(
        stage=stage,
        x=get("x"),
        objective=get("objective"),
        max_violation=get("max_violation"),
        multipliers=get("multipliers"),
        n_evals=get("n_evals"),
        elapsed_s=elapsed_s,
        success=get("success"),
        termination_reason=get("termination_reason"),
    )


class StageBudgetExceeded(ValueError):
    """The last of ``stages`` exceeded its assigned ``budget``."""

    def __init__(self, stages, budget):
        self.stages = tuple(stages)
        self.budget = budget
        last = self.stages[-1]
        super().__init__(
            f"stage {last.stage.name!r} spent {last.n_evals} evaluations but its budget was {budget}"
        )

    def __reduce__(self):
        return type(self), (self.stages, self.budget)


@set_module("simsopt_alm.continuation")
def run_continuation(
    stages: Sequence[ContinuationStage],
    x0: np.ndarray,
    run_stage: Callable[
        [ContinuationStage, np.ndarray, Optional[np.ndarray], Optional[int]],
        object,
    ],
    *,
    prolongate_x: Optional[
        Callable[[np.ndarray, ContinuationStage, ContinuationStage], np.ndarray]
    ] = None,
    initial_multipliers: Optional[np.ndarray] = None,
    total_eval_budget: Optional[int] = None,
    stop_on_stage_failure: bool = False,
) -> ContinuationResult:
    """Run continuation stages with warm starts and an optional global budget.

    ``run_stage(stage, x0, multipliers, max_evals)`` solves one stage and
    returns a :class:`StageResult` (or a mapping/object with ``x``,
    ``objective``, ``max_violation``, ``n_evals``, ``success``,
    ``termination_reason`` and optional ``multipliers``). The driver:

    * passes ``initial_multipliers`` to the first stage and thereafter the
      multipliers of the last stage that returned any;
    * before stage ``k > 0`` calls ``prolongate_x(previous_x,
      previous_stage, stage)`` when given, otherwise carries the previous
      coordinates unchanged;
    * passes ``min(stage.max_evals, remaining_global_budget)`` as the stage
      budget and verifies the stage did not overspend it;
    * records the wall-clock time and evaluation count of each stage, stops
      cleanly when the global budget is exhausted, and stops after a failed
      stage when ``stop_on_stage_failure`` is true.

    Callback warm starts are read-only float arrays. ``success`` is true only
    when every requested stage ran and the last succeeded.
    Raises ``ValueError`` for no stages, a non-finite warm start,
    a budget below 1 or a malformed ``run_stage`` result. Overspending raises
    :class:`StageBudgetExceeded` with every completed stage, including the overrun.
    """
    if not callable(run_stage):
        raise TypeError("run_stage must be callable")
    if prolongate_x is not None and not callable(prolongate_x):
        raise TypeError("prolongate_x must be callable or None")
    if not isinstance(stop_on_stage_failure, (bool, np.bool_)):
        raise ValueError("stop_on_stage_failure must be a bool")
    stage_list = tuple(_ordered_iterable("stages", stages))
    if not stage_list:
        raise ValueError("stages must contain at least one ContinuationStage")
    for stage in stage_list:
        if not isinstance(stage, ContinuationStage):
            raise ValueError(
                f"stages must contain ContinuationStage entries; got "
                f"{type(stage).__name__}"
            )
    coordinates = _readonly(_require_finite_array(x0, "x0", 1))
    if total_eval_budget is not None:
        total_eval_budget = _require_count(total_eval_budget, "total_eval_budget", minimum=1)
    multipliers = None
    if initial_multipliers is not None:
        mult_arr = _require_finite_array(
            initial_multipliers, "initial_multipliers", 1
        )
        if np.any(mult_arr < 0.0):
            raise ValueError("initial_multipliers must be nonnegative")
        multipliers = _readonly(mult_arr)
    start_time = time.perf_counter()
    results = []
    total_evals = 0
    previous_stage = None
    previous_x = coordinates
    completed_all = True
    for position, stage in enumerate(stage_list):
        remaining = None
        if total_eval_budget is not None:
            remaining = total_eval_budget - total_evals
            if remaining <= 0 and stage.max_evals != 0:
                completed_all = False
                break
        if position == 0:
            stage_x0 = coordinates
        elif prolongate_x is not None:
            stage_x0 = _readonly(
                _require_finite_array(
                    prolongate_x(previous_x, previous_stage, stage),
                    "prolongate_x result",
                    1,
                )
            )
        else:
            stage_x0 = previous_x
        stage_budget = stage.max_evals
        if remaining is not None:
            stage_budget = (
                remaining if stage_budget is None else min(stage_budget, remaining)
            )
        call_start = time.perf_counter()
        raw = run_stage(stage, stage_x0, multipliers, stage_budget)
        elapsed = time.perf_counter() - call_start
        result = _coerce_stage_result(raw, stage, elapsed)
        results.append(result)
        if stage_budget is not None and result.n_evals > stage_budget:
            raise StageBudgetExceeded(results, stage_budget)
        total_evals += result.n_evals
        previous_x = result.x
        previous_stage = stage
        if result.multipliers is not None:
            multipliers = result.multipliers
        if not result.success and stop_on_stage_failure:
            completed_all = position == len(stage_list) - 1
            break
    final = results[-1]
    return ContinuationResult(
        x=final.x,
        objective=final.objective,
        max_violation=final.max_violation,
        success=completed_all and final.success,
        total_evals=total_evals,
        total_elapsed_s=time.perf_counter() - start_time,
        stages=tuple(results),
    )
