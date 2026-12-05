"""Smooth signed geometry constraints ``g(x) <= 0`` for constrained coil optimization.

Every kernel returns ``(signed_value, grad, hard_signed_value)``.
``hard_signed_value`` is the constraint at the extremum over the sampled points
(quadrature points of curves and surface), and ``signed_value`` its log-sum-exp
surrogate at ``temperature`` T over every sample (curvature) or every point pair
(distances). The sparse distance calculation drops a tail bounded below
floating-point precision relative to the nearest pair. Each pair enters through
``s(d) = sqrt(d^2 + T^2) - T`` (``d - T <= s(d) <= d``, differentiable
at coincident points), so ``signed_value`` is a smooth function of the sampled
points and ``grad = d(signed_value)/dx`` over the free dofs of
``objective_optimizable`` holds everywhere (an empty array when it has
none). The surrogate is conservative:
``hard_signed_value <= signed_value <= hard_signed_value + T log N`` for N
curvature samples, ``+ T (log N + 1)`` for N distance pairs. Unlike the stock
hinge objectives, the value keeps the slack when the constraint is inactive.

Domain: ``temperature`` lies in [1e-100, 1e100] (in the constrained quantity's
units) and every sample coordinate is finite with ``|x| <= 1e100``; every
kernel raises ``ValueError`` naming the bound and the value otherwise, before
any early return. There every distance is below 3.5e100, ``sqrt(d^2 + T^2)``
and ``T log N`` are representable, and near contact d underflows gracefully.
Zero temperature is rejected, not read as the hard limit: that limit is
``hard_signed_value``.

Accuracy: a distance row's signed value has absolute error at most a small
multiple of machine epsilon times the row's scale, ``max(bound, the largest
sampled distance, T log N)``; its gradient, whose log-sum-exp weights depend on
``s / T``, at most a small multiple of epsilon times ``scale / T``. A value much
smaller than its scale (``bound - soft`` for bound and distances near 1e100) is
not resolved: it is a difference of nearly equal numbers. The curvature row is
the soft maximum of the curvature simsopt's ``curve.kappa()`` and
``dkappa_by_dcoeff_vjp`` provide, so its accuracy is simsopt's; a nonfinite
curvature or curvature derivative from them raises ``ValueError`` naming the
curve, so no nonfinite gradient is returned.
"""

import threading
from numbers import Integral, Real
from typing import Dict, Mapping, Optional

import numpy as np
from scipy.spatial import cKDTree

from simsopt._core.derivative import Derivative
from simsopt_alm.errors import UnusableEvaluation

__all__ = [
    "distance_kernel_stats",
    "reset_distance_kernel_stats",
    "smooth_max_curvature_signed_constraint",
    "smooth_min_curve_curve_signed_constraint",
    "smooth_min_curve_surface_signed_constraint",
]


# Pair storage is bounded per block. Dense blocks use about eight floats
# per pair, or 4–5 MiB of pair scratch. Sparse searches also keep one index
# per point set and at most two tile indexes, with storage linear in their
# point counts.
_PAIR_BLOCK = 1 << 16
_SPARSE_PAIR_BLOCK = 1 << 15

# Process-wide fast-path telemetry: which distance kernel produced a row.
# Exposed only through read-only copies via ``distance_kernel_stats()``.
_DISTANCE_KERNEL_STATS = {"sparse": 0, "dense": 0}
_DISTANCE_KERNEL_STATS_LOCK = threading.Lock()


def distance_kernel_stats() -> Dict[str, int]:
    """Return a copy of the process-wide distance-kernel dispatch counts:
    ``{"sparse": n, "dense": m}``."""
    with _DISTANCE_KERNEL_STATS_LOCK:
        return dict(_DISTANCE_KERNEL_STATS)


def reset_distance_kernel_stats() -> None:
    """Reset the process-wide distance-kernel dispatch counts to zero."""
    with _DISTANCE_KERNEL_STATS_LOCK:
        for key in _DISTANCE_KERNEL_STATS:
            _DISTANCE_KERNEL_STATS[key] = 0

# The kernels' domain (module docstring).
TEMPERATURE_RANGE = (1.0e-100, 1.0e100)
COORDINATE_BOUND = 1.0e100


def _require_finite_scalar(name: str, value) -> float:
    """``value`` as a finite real float; ``ValueError`` for bools, complex, or nonfinite."""
    if not _is_real_scalar(value):
        raise ValueError(f"{name} must be a real finite number; got {value!r}")
    try:
        scalar = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a real finite number; got {value!r}") from exc
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return scalar


def require_smoothing_temperature(temperature) -> float:
    """``temperature`` as a float; ``ValueError`` unless in ``TEMPERATURE_RANGE``."""
    value = _require_finite_scalar("smoothing temperature", temperature)
    lower, upper = TEMPERATURE_RANGE
    if not lower <= value <= upper:
        raise ValueError(
            f"smoothing temperature must lie in [{lower:g}, {upper:g}]; got {temperature!r}"
        )
    return value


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


def _ordered_iterable(
    name: str,
    value,
    *,
    allow_real_ndim: Optional[int] = None,
    allow_int_ndim: Optional[int] = None,
) -> list:
    """Materialize an ordered iterable, rejecting strings, bytes, mappings, sets, and incompatible typed arrays."""
    if isinstance(value, (str, bytes, Mapping, set, frozenset)):
        raise ValueError(f"{name} must be an ordered sequence")
    raw_dtype = getattr(value, "dtype", None)
    if raw_dtype is not None:
        try:
            np_dt = np.dtype(raw_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an ordered sequence") from exc
        ndim = getattr(value, "ndim", None)
        ok = (ndim == 1 and np_dt.kind == "O") or (
            allow_real_ndim is not None
            and ndim == allow_real_ndim
            and _is_real_dtype(np_dt)
        ) or (
            allow_int_ndim is not None
            and ndim == allow_int_ndim
            and np_dt.kind in ("i", "u", "O")
        )
        if not ok:
            raise ValueError(f"{name} must be an ordered sequence")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an ordered sequence") from exc


def _require_real_float_array(name: str, values) -> np.ndarray:
    """Convert numeric array-like to float64, rejecting strings, mappings, sets, and bools."""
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
                return np.array(values, dtype=float, copy=True)
            except Exception as exc:
                raise ValueError(f"{name} must be a real numeric array") from exc
        if np_dt.kind == "O":
            try:
                raw = np.asarray(values, dtype=object)
            except Exception as exc:
                raise ValueError(f"{name} must be a real numeric array") from exc
            flat = [item for item in raw.reshape(-1)]
            for item in flat:
                if not _is_real_scalar(item):
                    raise ValueError(f"{name} must contain real numbers")
            try:
                return np.array([float(item) for item in flat], dtype=float).reshape(raw.shape)
            except OverflowError as exc:
                raise ValueError(f"{name} must be finite") from exc
        raise ValueError(f"{name} must be a real numeric array")
    try:
        raw = np.asarray(values, dtype=object)
    except Exception as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
    flat = [item for item in raw.reshape(-1)]
    for item in flat:
        if not _is_real_scalar(item):
            raise ValueError(f"{name} must contain real numbers")
    try:
        return np.array([float(item) for item in flat], dtype=float).reshape(raw.shape)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc


def require_sample_coordinates(points) -> np.ndarray:
    """``points`` as a float array; ``ValueError`` unless every coordinate is
    finite with ``|x| <= COORDINATE_BOUND``."""
    array = _require_real_float_array("sample coordinates", points)
    largest = float(np.max(np.abs(array), initial=0.0))
    if not largest <= COORDINATE_BOUND:
        raise ValueError(
            f"sample coordinates must be finite with |x| <= {COORDINATE_BOUND:g}; "
            f"got max |x| = {largest!r}"
        )
    return array


def _validated_pair_weights(set_pairs, pair_weights):
    """``pair_weights`` as a tuple of positive finite floats, or ``None``."""
    if pair_weights is None:
        return None
    array = _require_real_float_array("pair_weights", pair_weights)
    if array.shape != (len(set_pairs),):
        raise ValueError(
            f"pair_weights must have shape ({len(set_pairs)},); got {array.shape}"
        )
    if not np.all(np.isfinite(array) & (array > 0.0)):
        raise ValueError("pair_weights must be finite and positive")
    return tuple(float(weight) for weight in array)


def soft_min_pair_distance(point_sets, set_pairs, temperature: float, *, pair_weights=None):
    """Soft minimum of the distances between every point pair of the listed sets.

    ``point_sets`` are ``(n_k, 3)`` arrays; ``set_pairs`` lists ``(a, b)``
    indices of sets whose every point pair counts. Returns ``(hard_min,
    soft_min, point_gradients)``: the smallest pair distance d, ``-T log sum
    exp(-s/T)`` over all pairs of the smooth distance ``s = sqrt(d^2 + T^2) -
    T`` (at most ``hard_min``, at least ``hard_min - T (log N + 1)``), and
    ``d(soft_min)/d points`` per set. ``temperature`` and the points must lie
    in the module's domain (``ValueError`` otherwise); no square or quotient
    of d or T is formed unscaled, so d underflows gracefully near contact.
    Both implementations bound temporary storage by visiting pairs in blocks.

    ``pair_weights`` optionally gives one positive finite weight per entry of
    ``set_pairs``. Pair ``p`` then enters the sum with multiplicities scaled by
    ``w_p``: ``soft_min = shift - T log(sum_p w_p sum_{u,v} exp((shift - s)/T))``
    and the gradient is the corresponding weighted average. Identical weights
    shift the value by ``-T log(w)`` and leave the gradient unchanged.
    """
    temperature = require_smoothing_temperature(temperature)
    raw_point_sets = _ordered_iterable("point_sets", point_sets, allow_real_ndim=3)
    point_sets = [require_sample_coordinates(points) for points in raw_point_sets]
    for index, points in enumerate(point_sets):
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError(
                f"point_sets[{index}] must have shape (n, 3) with n >= 1; got {points.shape}"
            )
    raw_pairs = _ordered_iterable("set_pairs", set_pairs, allow_int_ndim=2)
    if not raw_pairs:
        raise ValueError("set_pairs must contain at least one index pair")
    n_sets = len(point_sets)
    normalized_pairs = []
    for index, pair in enumerate(raw_pairs):
        if isinstance(pair, (str, bytes, Mapping, set, frozenset)):
            raise ValueError(f"set_pairs[{index}] must be a (left, right) pair")
        try:
            pair_items = tuple(pair)
        except TypeError as exc:
            raise ValueError(
                f"set_pairs[{index}] must be a (left, right) pair"
            ) from exc
        if len(pair_items) != 2:
            raise ValueError(f"set_pairs[{index}] must be a (left, right) pair")
        left_idx, right_idx = pair_items
        if (
            not _is_strict_int(left_idx)
            or not _is_strict_int(right_idx)
            or not (0 <= int(left_idx) < n_sets and 0 <= int(right_idx) < n_sets)
        ):
            raise ValueError(f"set_pairs[{index}] indices out of range for {n_sets} point sets")
        normalized_pairs.append((int(left_idx), int(right_idx)))
    set_pairs = tuple(normalized_pairs)
    pair_weights = _validated_pair_weights(set_pairs, pair_weights)
    sparse = _sparse_pair_distance(point_sets, set_pairs, temperature, pair_weights)
    if sparse is not None:
        with _DISTANCE_KERNEL_STATS_LOCK:
            _DISTANCE_KERNEL_STATS["sparse"] += 1
        return sparse
    with _DISTANCE_KERNEL_STATS_LOCK:
        _DISTANCE_KERNEL_STATS["dense"] += 1
    return _dense_pair_distance(point_sets, set_pairs, temperature, pair_weights)


def _dense_pair_distance(point_sets, set_pairs, temperature, pair_weights=None):
    gradients = [np.zeros_like(points) for points in point_sets]
    shift_dist = np.inf
    shift_log_w = 0.0
    hard_min = np.inf
    weight_sum = 0.0
    for pair_index, (left_index, right_index) in enumerate(set_pairs):
        left, right = point_sets[left_index], point_sets[right_index]
        pair_weight = 1.0 if pair_weights is None else pair_weights[pair_index]
        column_step = min(len(right), _PAIR_BLOCK)
        row_step = max(1, _PAIR_BLOCK // column_step)
        for row_start in range(0, len(left), row_step):
            rows = slice(row_start, row_start + row_step)
            for column_start in range(0, len(right), column_step):
                columns = slice(column_start, column_start + column_step)
                left_block, right_block = left[rows], right[columns]
                # d from the coordinate differences by hypot, which neither
                # underflows nor overflows where d is representable (a sum of
                # squares loses d = 1e-170 and d = 1e200); hard_min is the
                # sampled minimum.
                differences = [
                    np.subtract.outer(left_block[:, axis], right_block[:, axis])
                    for axis in range(3)
                ]
                pair_distances = np.hypot(np.hypot(differences[0], differences[1]), differences[2])
                hard_min = min(hard_min, float(np.min(pair_distances)))
                # r = hypot(d, T) >= T > 0, and s = sqrt(d^2 + T^2) - T as
                # d (d / r) / (1 + T / r): no cancellation for d << T, and
                # both quotients lie in [0, 1].
                roots = np.hypot(pair_distances, temperature)
                distances = pair_distances / roots
                distances /= 1.0 + temperature / roots
                distances *= pair_distances
                block_min = float(np.min(distances))
                log_weight = (
                    0.0 if pair_weights is None else float(np.log(pair_weight))
                )
                if not np.isfinite(shift_dist):
                    shift_dist = block_min
                    shift_log_w = log_weight
                else:
                    delta_exponent = (block_min - shift_dist) / temperature - (
                        log_weight - shift_log_w
                    )
                    if delta_exponent < 0.0:
                        # Re-reference the sums to the new minimum without adding
                        # temperature * log_weight to distances before subtraction.
                        rescale = float(np.exp(delta_exponent))
                        weight_sum *= rescale
                        for gradient in gradients:
                            gradient *= rescale
                        shift_dist = block_min
                        shift_log_w = log_weight
                weights = np.subtract(shift_dist, distances)
                weights /= temperature
                if pair_weights is not None:
                    weights += log_weight - shift_log_w
                np.exp(weights, out=weights)
                weight_sum += float(np.sum(weights))
                # d(s_ij)/d(left_i) = (left_i - right_j) / r_ij, a vector no
                # longer than 1, summed with the weights directly (the matmul
                # identity left_i sum_j c_ij - (c @ right)_i cancels terms of
                # size |left| / T, garbage when T is small).
                for axis, directions in enumerate(differences):
                    directions /= roots
                    gradients[left_index][rows, axis] += np.einsum("ij,ij->i", weights, directions)
                    gradients[right_index][columns, axis] -= np.einsum(
                        "ij,ij->j", weights, directions
                    )
    for gradient in gradients:
        gradient /= weight_sum
    soft_min = shift_dist - temperature * (shift_log_w + float(np.log(weight_sum)))
    return hard_min, soft_min, gradients


def _pair_tiles(tree, step):
    if step >= tree.n:
        yield slice(None), tree
    else:
        for start in range(0, tree.n, step):
            window = slice(start, start + step)
            yield window, cKDTree(tree.data[window])


def _sparse_pair_distance(point_sets, set_pairs, temperature, pair_weights=None):
    """Use a bounded tree search, or return None for the dense reference."""
    if not 1e-6 <= temperature <= 0.01 or any(
        points.ndim != 2 or points.shape[1] != 3 or not len(points)
        or np.max(np.abs(points)) > 10.0 for points in point_sets
    ):
        return None
    pair_count = sum(len(point_sets[i]) * len(point_sets[j]) for i, j in set_pairs)
    if not _SPARSE_PAIR_BLOCK <= pair_count <= (1 << 30):
        return None

    trees = [cKDTree(points) for points in point_sets]
    nearest = min(float(trees[j].query(point_sets[i])[0].min()) for i, j in set_pairs)
    if nearest < 1e-150:
        return None

    # s(d) >= d - T and s(d_min) <= d_min. Beyond d_min + 65*T, each pair
    # contributes < exp(-64) relative to the nearest. The extra width covers
    # rounding in tree distances; pair_count bounds the total omitted weight.
    min_weight = 1.0 if pair_weights is None else min(pair_weights)
    tail_width = 66.0
    if pair_weights is not None:
        # A discarded pair can carry more weight than the nearest one.
        tail_width += np.log(max(pair_weights)) - np.log(min_weight)
    cutoff = nearest + tail_width * temperature
    if sum(trees[i].count_neighbors(trees[j], cutoff) for i, j in set_pairs) > pair_count // 8:
        return None

    shift_dist = np.inf
    shift_log_w = 0.0
    gradients = [np.zeros_like(points) for points in point_sets]
    weight_sum = 0.0
    hard_min = np.inf
    for pair_index, (i, j) in enumerate(set_pairs):
        first, second = trees[i], trees[j]
        pair_weight = 1.0 if pair_weights is None else pair_weights[pair_index]
        log_weight = 0.0 if pair_weights is None else float(np.log(pair_weight))
        column_step = min(second.n, _SPARSE_PAIR_BLOCK)
        row_step = max(1, _SPARSE_PAIR_BLOCK // column_step)
        # The wider column index is shared by every row tile. Build it once
        # while retaining only the current row and column indexes.
        for columns, right_tree in _pair_tiles(second, column_step):
            for rows, left_tree in _pair_tiles(first, row_step):
                entries = left_tree.sparse_distance_matrix(right_tree, cutoff, output_type="ndarray")
                if not len(entries):
                    continue
                left, right = entries["i"], entries["j"]
                differences = left_tree.data[left] - right_tree.data[right]
                distances = np.hypot(np.hypot(differences[:, 0], differences[:, 1]), differences[:, 2])
                hard_min = min(hard_min, float(distances.min()))
                roots = np.hypot(distances, temperature)
                smooth_distances = distances * ((distances / roots) / (1.0 + temperature / roots))
                tile_min = float(np.min(smooth_distances))
                if not np.isfinite(shift_dist):
                    shift_dist = tile_min
                    shift_log_w = log_weight
                else:
                    delta_exponent = (tile_min - shift_dist) / temperature - (
                        log_weight - shift_log_w
                    )
                    if delta_exponent < 0.0:
                        rescale = float(np.exp(delta_exponent))
                        weight_sum *= rescale
                        for gradient in gradients:
                            gradient *= rescale
                        shift_dist = tile_min
                        shift_log_w = log_weight
                exponents = (shift_dist - smooth_distances) / temperature
                if pair_weights is not None:
                    exponents = exponents + (log_weight - shift_log_w)
                weights = np.exp(exponents)
                weight_sum += float(weights.sum())
                weighted_directions = (differences / roots[:, None]) * weights[:, None]
                for axis, direction in enumerate(weighted_directions.T):
                    gradients[i][rows, axis] += np.bincount(left, direction, minlength=left_tree.n)
                    gradients[j][columns, axis] -= np.bincount(right, direction, minlength=right_tree.n)
    if not np.isfinite(weight_sum) or weight_sum <= 1e-290:
        return None
    for gradient in gradients:
        gradient /= weight_sum
    soft_min = shift_dist - temperature * (shift_log_w + float(np.log(weight_sum)))
    if pair_weights is None:
        soft_min = min(hard_min, soft_min)
    return hard_min, soft_min, gradients


def surface_dgamma_by_dcoeff_derivative(surface, point_gradient):
    surface_vjp = surface.dgamma_by_dcoeff_vjp(point_gradient)
    if isinstance(surface_vjp, Derivative):
        return surface_vjp
    return Derivative({surface: np.asarray(surface_vjp, dtype=float)})


def _no_pair_result(minimum_distance, objective_optimizable):
    # No pair can violate the spacing, so the constraint holds with the full
    # clearance as slack, in both the smooth and the hard signal.
    signed_value = -float(minimum_distance)
    return (
        signed_value,
        np.zeros_like(np.asarray(objective_optimizable.x)),
        signed_value,
    )


def _gradient_over_free_dofs(derivative: Derivative, objective_optimizable) -> np.ndarray:
    """``derivative`` over the free dofs of ``objective_optimizable``, empty
    when it has none (as ``_no_pair_result``): simsopt cannot evaluate a
    ``Derivative`` over no dofs."""
    if np.size(objective_optimizable.x) == 0:
        return np.zeros(0)
    return np.asarray(derivative(objective_optimizable), dtype=float)


def _curve_derivative(curves, point_gradients) -> Derivative:
    derivative = Derivative({})
    for curve, point_gradient in zip(curves, point_gradients):
        if np.any(point_gradient):
            derivative += curve.dgamma_by_dcoeff_vjp(point_gradient)
    return derivative


def _finite_curvature_output(curve, quantity: str, values: np.ndarray) -> np.ndarray:
    """``values`` (simsopt's curvature of ``curve``, or its derivative);
    ``ValueError`` naming the curve if any is nonfinite."""
    if not np.all(np.isfinite(values)):
        raise UnusableEvaluation(
            f"simsopt returned a nonfinite {quantity} for curve {curve.name}; the "
            "curvature row takes simsopt's curvature as given"
        )
    return values


def smooth_max_curvature_signed_constraint(
    curve,
    threshold,
    temperature,
    objective_optimizable,
    *,
    kappa=None,
):
    """Signed ``max(kappa) - threshold`` for one curve, over its quadrature points.

    ``kappa`` optionally passes ``curve.kappa()`` already evaluated at the
    current dofs, so a caller that also reports the hard maximum evaluates it once.
    """
    threshold_f = _require_finite_scalar("threshold", threshold)
    temperature = require_smoothing_temperature(temperature)
    gamma = require_sample_coordinates(curve.gamma())
    kappa = _finite_curvature_output(
        curve,
        "curvature",
        _require_real_float_array("kappa", curve.kappa() if kappa is None else kappa),
    )
    if kappa.shape != (len(gamma),) or kappa.size == 0:
        raise ValueError(
            f"kappa must have shape ({len(gamma)},) with n >= 1; got {kappa.shape}"
        )
    hard_max = float(np.max(kappa))
    with np.errstate(over="ignore", under="ignore"):
        exp_shifted = np.exp((kappa - hard_max) / temperature)
        weight_sum = float(np.sum(exp_shifted))
        smooth_max = hard_max + temperature * float(np.log(weight_sum))
        signed_value = smooth_max - threshold_f
        hard_signed_value = hard_max - threshold_f
    if not (np.isfinite(signed_value) and np.isfinite(hard_signed_value)):
        raise ValueError(
            "smooth_max_curvature_signed_constraint overflowed float64"
        )
    grad = _finite_curvature_output(
        curve,
        "curvature derivative",
        _gradient_over_free_dofs(
            curve.dkappa_by_dcoeff_vjp(exp_shifted / weight_sum), objective_optimizable
        ),
    )
    return signed_value, grad, hard_signed_value


def _symmetry_reduced_pairs(curve_count, num_basecurves):
    """The exact orbit-counting pair list and weights for ``M``-fold symmetry.

    ``curves[0:B]`` are the generators and every later curve is an isometric
    image of one of them. The full sum over unordered pairs equals ``M`` copies
    of each generator-generator pair plus ``M / 2`` copies of each
    generator-image pair, so only those ``B (B - 1) / 2 + B (N - B)`` pairs are
    visited. Returns ``(set_pairs, pair_weights, B, M)``.
    """
    if not _is_strict_int(num_basecurves):
        raise ValueError(
            f"num_basecurves must be an integer; got {num_basecurves!r}"
        )
    base_count = int(num_basecurves)
    curve_count = int(curve_count)
    if not 1 <= base_count <= curve_count:
        raise ValueError(
            f"num_basecurves must lie in [1, {curve_count}]; got {num_basecurves!r}"
        )
    if curve_count % base_count:
        raise ValueError(
            f"num_basecurves must divide the curve count {curve_count}; "
            f"got {num_basecurves!r}"
        )
    copies = curve_count // base_count
    if copies == 1:
        return (
            [(i, j) for i in range(curve_count) for j in range(i)],
            None,
            base_count,
            copies,
        )
    pairs = [(b1, b2) for b1 in range(base_count) for b2 in range(b1)]
    weights = [float(copies)] * len(pairs)
    image_pairs = [
        (base, image)
        for base in range(base_count)
        for image in range(base_count, curve_count)
    ]
    pairs.extend(image_pairs)
    weights.extend([0.5 * float(copies)] * len(image_pairs))
    return pairs, weights, base_count, copies


def smooth_min_curve_curve_signed_constraint(
    curves,
    minimum_distance,
    temperature,
    objective_optimizable,
    *,
    num_basecurves: Optional[int] = None,
):
    """Signed ``minimum_distance - min_{i<j} dist(curve_i, curve_j)`` over the
    curves' quadrature points.

    Fewer than two curves has no pair, so it returns ``-minimum_distance`` and a
    zero gradient.

    ``num_basecurves`` optionally states that ``curves[0:B]`` generate an exact
    ``M = len(curves) / B``-fold isometric symmetry group and the remaining
    curves are its images. The same log-sum-exp value and gradient are then
    obtained from the symmetry-reduced pair list (``B (B - 1) / 2`` pairs at
    weight ``M`` and ``B (N - B)`` pairs at weight ``M / 2``), differentiating
    through the image curves' base-curve dependencies as before. ``None`` keeps
    the all-pairs behavior unchanged.
    """
    minimum_distance_f = _require_finite_scalar("minimum_distance", minimum_distance)
    temperature = require_smoothing_temperature(temperature)
    curves = _ordered_iterable("curves", curves)
    curve_points = [require_sample_coordinates(curve.gamma()) for curve in curves]
    pair_weights = None
    set_pairs = None
    if num_basecurves is not None:
        set_pairs, pair_weights, _base_count, copies = _symmetry_reduced_pairs(
            len(curves), num_basecurves
        )
        if copies == 1:
            set_pairs = None
    if set_pairs is None:
        if len(curves) < 2:
            return _no_pair_result(minimum_distance_f, objective_optimizable)
        set_pairs = [(i, j) for i in range(len(curve_points)) for j in range(i)]
    hard_min, smooth_min, point_gradients = soft_min_pair_distance(
        curve_points,
        set_pairs,
        temperature,
        pair_weights=pair_weights,
    )
    grad = _gradient_over_free_dofs(
        _curve_derivative(curves, point_gradients), objective_optimizable
    )
    # grad = d(smooth_min)/dx, but signed_value = min_dist - smooth_min,
    # so d(signed_value)/dx = -d(smooth_min)/dx = -grad.
    signed_value = minimum_distance_f - smooth_min
    hard_signed_value = minimum_distance_f - hard_min
    return signed_value, -grad, hard_signed_value


def smooth_min_curve_surface_signed_constraint(
    curves,
    surface,
    minimum_distance,
    temperature,
    objective_optimizable,
):
    """Signed ``minimum_distance - min_i dist(curve_i, surface)`` over the
    curves' and the surface's quadrature points.

    The gradient includes the surface dofs when ``objective_optimizable`` owns
    them. No curves returns ``-minimum_distance`` and a zero gradient.
    """
    minimum_distance_f = _require_finite_scalar("minimum_distance", minimum_distance)
    temperature = require_smoothing_temperature(temperature)
    curves = _ordered_iterable("curves", curves)
    surface_gamma = require_sample_coordinates(surface.gamma())
    point_sets = [require_sample_coordinates(curve.gamma()) for curve in curves]
    if not curves:
        return _no_pair_result(minimum_distance_f, objective_optimizable)
    point_sets.append(surface_gamma.reshape((-1, 3)))
    surface_index = len(curves)
    hard_min, smooth_min, point_gradients = soft_min_pair_distance(
        point_sets,
        [(curve_index, surface_index) for curve_index in range(len(curves))],
        temperature,
    )
    derivative = _curve_derivative(curves, point_gradients[:surface_index])
    surface_gradient = point_gradients[surface_index]
    if np.any(surface_gradient):
        derivative += surface_dgamma_by_dcoeff_derivative(
            surface,
            surface_gradient.reshape(surface_gamma.shape),
        )
    grad = _gradient_over_free_dofs(derivative, objective_optimizable)
    # grad = d(smooth_min)/dx, but signed_value = min_dist - smooth_min,
    # so d(signed_value)/dx = -d(smooth_min)/dx = -grad.
    signed_value = minimum_distance_f - smooth_min
    hard_signed_value = minimum_distance_f - hard_min
    return signed_value, -grad, hard_signed_value
