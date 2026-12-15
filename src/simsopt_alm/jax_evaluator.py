"""Opt-in pure-JAX Stage-2 evaluator: coil physics, signed geometry rows, batching.

Install the ``jax`` extra for the CPU evaluator. Importing this module enables
JAX's process-wide ``jax_enable_x64`` setting. The package root leaves JAX
unloaded. The evaluator uses NumPy, JAX, :class:`~simsopt_alm.ALMPhysics`
and :class:`~simsopt_alm.errors.UnusableEvaluation`. It also runs with a
CUDA-enabled JAX installation without the SIMSOPT C++ extension.
:func:`stage2_spec_from_simsopt` extracts the static problem from live SIMSOPT
objects by duck typing (``.gamma()``, ``.x``, ``.quadpoints``, ``.normal()``,
``.unitnormal()``, ``.nfp``, ``.stellsym``, ``.current``) without importing
``simsopt``.

Conventions match SIMSOPT's ``CurveXYZFourier``, ``coils_via_symmetries``,
``BiotSavart``, ``SquaredFlux``, ``CurveLength`` and ``MeanSquaredCurvature``:

* ``quadpoints`` are in ``[0, 1)`` and ``phi = 2 pi quadpoints``;
* per-axis coefficients are ``[c0, s1, c1, ..., s_order, c_order]``;
* ``gamma'`` and ``gamma''`` include the ``2 pi m`` factors;
* symmetry images are ``R_z(2 pi k / nfp)`` applied to ``(x, -y, -z)`` for the
  stellarator-symmetric copy, whose current is negated (the curve parameter is
  not reversed);
* ``B = 1e-7 / n_quad * sum_c I_c sum_q gamma'_q x (r - gamma_q) / |...|^3``;
* lengths are ``mean(|gamma'|)`` and mean squared curvature is
  ``mean(kappa^2 |gamma'|) / mean(|gamma'|)``.

Smooth signed constraints mirror :mod:`simsopt_alm.signed_constraints`:
log-sum-exp surrogates over every sampled curvature, coil-coil pair (with the
exact symmetry-orbit weights) and coil-surface pair. The data domain is
``n_base in [1, 64]``, ``order in [1, 32]``, ``n_quad in [8, 4096]``, a surface
grid up to ``256 x 256``, finite coefficients/currents, and constraint
temperatures in ``[1e-100, 1e100]``; anything else raises ``ValueError``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Dict, Mapping, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ._src.problem.physics import ALMPhysics
from .errors import UnusableEvaluation

jax.config.update("jax_enable_x64", True)

__all__ = [
    "Stage2JAXEvaluator",
    "Stage2JAXSpec",
    "stage2_spec_from_simsopt",
]

_TWO_PI = 2.0 * math.pi
_TEMPERATURE_RANGE = (1.0e-100, 1.0e100)
_BFIELD_FACTOR = 1.0e-7
_MAX_SURFACE_SIDE = 256
_FLUX_DEFINITIONS = {
    "quadratic_flux": "quadratic_flux",
    "quadratic flux": "quadratic_flux",
    "normalized": "normalized",
    "local": "local",
}


_MAX_SAFE_INT = (1 << 31) - 1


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


def _safe_vec3_norm(arr: np.ndarray) -> np.ndarray:
    """Overflow- and underflow-safe Euclidean norm along the last axis of (..., 3) vectors."""
    with np.errstate(over="ignore", under="ignore"):
        return np.hypot(np.hypot(arr[..., 0], arr[..., 1]), arr[..., 2])


def _require_finite(name: str, value) -> np.ndarray:
    return _require_real_array(name, value)


def _require_real_array(name: str, value) -> np.ndarray:
    """Return ``value`` as a finite float array, rejecting non-real dtypes and mixed bools."""
    if isinstance(value, (str, bytes, bool, np.bool_, Mapping, set, frozenset)):
        raise ValueError(f"{name} must be a real numeric array")
    raw_dtype = getattr(value, "dtype", None)
    if raw_dtype is not None:
        try:
            np_dt = np.dtype(raw_dtype)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a real numeric array") from exc
        if _is_real_dtype(np_dt):
            try:
                array = np.array(value, dtype=float, copy=True)
            except Exception as exc:
                raise ValueError(f"{name} must be a real numeric array") from exc
        elif np_dt.kind == "O":
            try:
                raw = np.asarray(value, dtype=object)
            except Exception as exc:
                raise ValueError(f"{name} must be a real numeric array") from exc
            flat = [item for item in raw.reshape(-1)]
            for item in flat:
                if not _is_real_scalar(item):
                    raise ValueError(f"{name} must contain real numbers")
            try:
                array = np.array([float(item) for item in flat], dtype=float).reshape(
                    raw.shape
                )
            except OverflowError as exc:
                raise ValueError(f"{name} must be finite") from exc
        else:
            raise ValueError(
                f"{name} must be a real numeric array; got dtype {np_dt}"
            )
    else:
        try:
            raw = np.asarray(value, dtype=object)
        except Exception as exc:
            raise ValueError(f"{name} must be a real numeric array") from exc
        flat = [item for item in raw.reshape(-1)]
        for item in flat:
            if not _is_real_scalar(item):
                raise ValueError(f"{name} must contain real numbers")
        try:
            array = np.array([float(item) for item in flat], dtype=float).reshape(
                raw.shape
            )
        except OverflowError as exc:
            raise ValueError(f"{name} must be finite") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _require_real_float(name: str, value) -> float:
    """Return a finite real float, rejecting bools, complexes and strings."""
    if not _is_real_scalar(value):
        raise ValueError(f"{name} must be a finite real number; got {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite; got {value!r}") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return result


def _require_strict_positive_int(name: str, value) -> int:
    """Return an integer >= 1, rejecting bools and non-integral numbers."""
    return _require_count(name, value, 1, None)


def _require_temperature(name: str, value) -> float:
    temperature = _require_real_float(name, value)
    lower, upper = _TEMPERATURE_RANGE
    if not lower <= temperature <= upper:
        raise ValueError(
            f"{name} must lie in [{lower:g}, {upper:g}]; got {value!r}"
        )
    return temperature


def _require_count(
    name: str, value, lower: int, upper: Optional[int]
) -> int:
    if not _is_strict_int(value):
        raise ValueError(f"{name} must be an integer; got {value!r}")
    count = int(value)
    eff_upper = _MAX_SAFE_INT if upper is None else upper
    if count < lower or count > eff_upper:
        bound_desc = (
            f"[{lower}, {eff_upper}]" if upper is not None else f"[{lower}, {eff_upper}]"
        )
        raise ValueError(f"{name} must lie in {bound_desc}; got {value!r}")
    return count


def _require_threshold(name: str, value) -> Optional[float]:
    if value is None:
        return None
    return _require_real_float(name, value)


@dataclass(frozen=True)
class Stage2JAXSpec:
    """Static, NumPy-valued description of a Stage-2 problem.

    ``fixed_currents`` holds the base currents in order; the entries selected
    by ``free_current_mask`` are the initial values of the current dofs that
    follow the base-curve dofs in ``x``. ``surface_gamma`` has shape
    ``(n_phi, n_theta, 3)`` and ``surface_unitnormal`` / ``surface_normal_norm``
    the matching unit normals and ``|normal|`` weights.
    """

    n_basecurves: int
    order: int
    n_quad: int
    nfp: int
    stellsym: bool
    quadpoints: np.ndarray
    surface_gamma: np.ndarray
    surface_unitnormal: np.ndarray
    surface_normal_norm: np.ndarray
    free_current_mask: np.ndarray
    fixed_currents: np.ndarray
    length_weight: float
    flux_definition: str
    curvature_threshold: Optional[float]
    curvature_temperature: float
    msc_threshold: Optional[float]
    cc_threshold: Optional[float]
    cc_temperature: float
    cs_threshold: Optional[float]
    cs_temperature: float
    total_length_threshold: Optional[float] = None
    use_symmetry_cc: bool = True
    current_scales: Optional[np.ndarray] = None
    constraint_scales: Optional[np.ndarray] = None

    def __post_init__(self):
        base_count = _require_count("n_basecurves", self.n_basecurves, 1, 64)
        order = _require_count("order", self.order, 1, 32)
        n_quad = _require_count("n_quad", self.n_quad, 8, 4096)
        nfp = _require_count("nfp", self.nfp, 1, 64)
        if not isinstance(self.stellsym, (bool, np.bool_)):
            raise ValueError(f"stellsym must be a bool; got {self.stellsym!r}")
        if not isinstance(self.use_symmetry_cc, (bool, np.bool_)):
            raise ValueError(
                f"use_symmetry_cc must be a bool; got {self.use_symmetry_cc!r}"
            )
        quadpoints = _require_finite("quadpoints", self.quadpoints)
        if quadpoints.ndim != 1 or quadpoints.shape != (n_quad,):
            raise ValueError(
                f"quadpoints must have shape ({n_quad},); got {quadpoints.shape}"
            )
        if np.any(quadpoints < 0.0) or np.any(quadpoints >= 1.0):
            raise ValueError("quadpoints must lie in [0, 1)")
        surface_gamma = _require_finite("surface_gamma", self.surface_gamma)
        if surface_gamma.ndim != 3 or surface_gamma.shape[2] != 3:
            raise ValueError("surface_gamma must have shape (n_phi, n_theta, 3)")
        n_phi, n_theta = surface_gamma.shape[:2]
        if not 1 <= n_phi <= _MAX_SURFACE_SIDE or not 1 <= n_theta <= _MAX_SURFACE_SIDE:
            raise ValueError(
                "surface grid sides must lie in [1, 256]; got "
                f"({n_phi}, {n_theta})"
            )
        unitnormal = _require_finite("surface_unitnormal", self.surface_unitnormal)
        normal_norm = _require_finite("surface_normal_norm", self.surface_normal_norm)
        if unitnormal.shape != surface_gamma.shape:
            raise ValueError("surface_unitnormal must match surface_gamma's shape")
        unitnormal_norms = _safe_vec3_norm(unitnormal)
        if not (
            np.all(np.isfinite(unitnormal_norms))
            and np.allclose(unitnormal_norms, 1.0, rtol=1e-6, atol=1e-6)
        ):
            raise ValueError("surface_unitnormal must have unit length")
        if normal_norm.shape != (n_phi, n_theta):
            raise ValueError(
                "surface_normal_norm must have shape (n_phi, n_theta)"
            )
        if np.any(normal_norm <= 0.0):
            raise ValueError("surface_normal_norm must be positive")
        if isinstance(
            self.free_current_mask, (str, bytes, Mapping, set, frozenset)
        ):
            raise ValueError("free_current_mask must be boolean")
        mask = np.asarray(self.free_current_mask)
        if mask.shape != (base_count,):
            raise ValueError(
                f"free_current_mask must have shape ({base_count},); got {mask.shape}"
            )
        if mask.dtype != np.bool_:
            if mask.dtype.kind not in ("i", "u") or not np.all(
                (mask == 0) | (mask == 1)
            ):
                raise ValueError("free_current_mask must be boolean")
            mask = mask.astype(bool)
        currents = _require_finite("fixed_currents", self.fixed_currents)
        if currents.ndim != 1 or currents.shape != (base_count,):
            raise ValueError(
                f"fixed_currents must have shape ({base_count},); got {currents.shape}"
            )
        length_weight = _require_real_float("length_weight", self.length_weight)
        if length_weight < 0.0:
            raise ValueError(
                f"length_weight must be finite and nonnegative; got {self.length_weight!r}"
            )
        if not isinstance(self.flux_definition, str):
            raise ValueError(
                "flux_definition must be 'quadratic_flux', 'normalized' or "
                f"'local'; got {self.flux_definition!r}"
            )
        definition = _FLUX_DEFINITIONS.get(self.flux_definition)
        if definition is None:
            raise ValueError(
                "flux_definition must be 'quadratic_flux', 'normalized' or "
                f"'local'; got {self.flux_definition!r}"
            )
        def _ro_copy(arr, dtype=float):
            out = np.array(arr, dtype=dtype, copy=True)
            out.setflags(write=False)
            return out

        object.__setattr__(self, "n_basecurves", base_count)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "n_quad", n_quad)
        object.__setattr__(self, "nfp", nfp)
        object.__setattr__(self, "stellsym", bool(self.stellsym))
        object.__setattr__(self, "use_symmetry_cc", bool(self.use_symmetry_cc))
        object.__setattr__(self, "quadpoints", _ro_copy(quadpoints))
        object.__setattr__(self, "surface_gamma", _ro_copy(surface_gamma))
        object.__setattr__(self, "surface_unitnormal", _ro_copy(unitnormal))
        object.__setattr__(self, "surface_normal_norm", _ro_copy(normal_norm))
        object.__setattr__(self, "free_current_mask", _ro_copy(mask, dtype=bool))
        object.__setattr__(self, "fixed_currents", _ro_copy(currents))
        if self.current_scales is None:
            scales_arr = np.ones((base_count,), dtype=float)
        else:
            scales_arr = _require_finite("current_scales", self.current_scales)
            if scales_arr.ndim != 1 or scales_arr.shape != (base_count,):
                raise ValueError(
                    f"current_scales must have shape ({base_count},); got {scales_arr.shape}"
                )
        object.__setattr__(self, "current_scales", _ro_copy(scales_arr))
        object.__setattr__(self, "length_weight", length_weight)
        object.__setattr__(self, "flux_definition", definition)
        object.__setattr__(
            self,
            "curvature_threshold",
            _require_threshold("curvature_threshold", self.curvature_threshold),
        )
        object.__setattr__(
            self,
            "curvature_temperature",
            _require_temperature(
                "curvature_temperature", self.curvature_temperature
            ),
        )
        object.__setattr__(
            self,
            "msc_threshold",
            _require_threshold("msc_threshold", self.msc_threshold),
        )
        object.__setattr__(
            self,
            "cc_threshold",
            _require_threshold("cc_threshold", self.cc_threshold),
        )
        object.__setattr__(
            self,
            "cc_temperature",
            _require_temperature("cc_temperature", self.cc_temperature),
        )
        object.__setattr__(
            self,
            "cs_threshold",
            _require_threshold("cs_threshold", self.cs_threshold),
        )
        object.__setattr__(
            self,
            "cs_temperature",
            _require_temperature("cs_temperature", self.cs_temperature),
        )
        object.__setattr__(
            self,
            "total_length_threshold",
            _require_threshold(
                "total_length_threshold", self.total_length_threshold
            ),
        )
        if self.constraint_scales is None:
            object.__setattr__(self, "constraint_scales", None)
        else:
            c_scales = _require_real_array("constraint_scales", self.constraint_scales)
            if c_scales.ndim != 1 or c_scales.shape != (self.n_constraints,):
                raise ValueError(
                    f"constraint_scales must have shape ({self.n_constraints},); "
                    f"got {c_scales.shape}"
                )
            if np.any(c_scales <= 0.0):
                raise ValueError("constraint_scales must be finite and positive")
            object.__setattr__(self, "constraint_scales", _ro_copy(c_scales))

    @property
    def n_dof(self) -> int:
        """Length of the flat optimization vector ``x``."""
        return (
            self.n_basecurves * 3 * (2 * self.order + 1)
            + int(np.count_nonzero(self.free_current_mask))
        )

    @property
    def n_constraints(self) -> int:
        """Number of signed constraint rows the evaluator returns."""
        return (
            (1 if self.cc_threshold is not None else 0)
            + (1 if self.cs_threshold is not None else 0)
            + (self.n_basecurves if self.curvature_threshold is not None else 0)
            + (self.n_basecurves if self.msc_threshold is not None else 0)
            + (1 if self.total_length_threshold is not None else 0)
        )

    def constraint_names(self) -> Tuple[str, ...]:
        """Row names, in evaluator order."""
        names = []
        if self.cc_threshold is not None:
            names.append("coil_coil_distance")
        if self.cs_threshold is not None:
            names.append("coil_surface_distance")
        if self.curvature_threshold is not None:
            names.extend(
                "max_curvature_{}".format(index)
                for index in range(self.n_basecurves)
            )
        if self.msc_threshold is not None:
            names.extend(
                "mean_squared_curvature_{}".format(index)
                for index in range(self.n_basecurves)
            )
        if self.total_length_threshold is not None:
            names.append("total_length")
        return tuple(names)


def _curve_order(curve, dof_size: int) -> int:
    order = getattr(curve, "order", None)
    if order is not None:
        return _require_count("curve.order", order, 1, 32)
    if dof_size % 3:
        raise ValueError(
            f"curve dof count {dof_size} is not divisible by three"
        )
    return _require_count("curve.order", (dof_size // 3 - 1) // 2, 1, 32)


def _current_value(current) -> float:
    value = getattr(current, "current", None)
    if value is None:
        getter = getattr(current, "get_value", None)
        if getter is None:
            raise ValueError("current must expose .current or .get_value()")
        value = getter()
    return _require_real_float("current value", value)


def _current_is_free(current) -> bool:
    x = getattr(current, "x", None)
    if x is None:
        return True
    return int(np.size(np.asarray(x))) > 0


def _unwrap_scaled_current(current):
    """Walk nested ``ScaledCurrent`` wrappers, returning ``(root, total_scale)``."""
    total_scale = 1.0
    node = current
    seen = set()
    while id(node) not in seen:
        seen.add(id(node))
        inner = getattr(node, "current_to_scale", None)
        scale_attr = getattr(node, "scale", None)
        if inner is not None and scale_attr is not None:
            parents = getattr(node, "parents", ())
            if len(parents) > 1:
                raise ValueError(
                    "ScaledCurrent with extra parent dependencies is not supported"
                )
            scale_f = _require_real_float("current scale", scale_attr)
            with np.errstate(over="ignore", under="ignore"):
                total_scale *= scale_f
            if not np.isfinite(total_scale):
                raise ValueError("nested ScaledCurrent product overflowed")
            node = inner
        else:
            break
    return node, total_scale


def _current_dof_and_scale(current) -> Tuple[float, float, object]:
    """Return ``(native_dof_or_value, scale, root_current)`` so
    ``native * scale == physical_current`` (including nested ``ScaledCurrent``
    wrappers and zero scales)."""
    root, total_scale = _unwrap_scaled_current(current)
    physical = _current_value(current)
    if getattr(root, "parents", ()):
        raise ValueError(
            "composite current expressions (such as CurrentSum) are not supported; "
            "use Current or ScaledCurrent"
        )
    if hasattr(root, "dofs") and type(root).__name__ != "Current":
        raise ValueError(
            f"unsupported current type {type(root).__name__!r}; "
            "use Current or ScaledCurrent"
        )
    root_x = getattr(root, "x", None)
    root_x_arr = None
    if root_x is not None:
        root_x_arr = _require_real_array("current dofs", root_x).reshape(-1)
        if root_x_arr.size > 1:
            raise ValueError(
                f"multi-DOF currents (got {root_x_arr.size} dofs) are not supported"
            )
    if root is not current:
        if root_x_arr is not None and root_x_arr.size == 1:
            root_x_val = float(root_x_arr[0])
            root_phys = _current_value(root)
            if not np.isclose(root_x_val, root_phys, rtol=1e-12, atol=1e-15):
                raise ValueError(
                    "composite or offset current expressions are not supported; "
                    "use Current or ScaledCurrent"
                )
            return root_x_val, total_scale, root
        root_val = _current_value(root)
        return root_val, total_scale, root
    scale_attr = getattr(current, "scale", None)
    if scale_attr is not None:
        scale_f = _require_real_float("current scale", scale_attr)
        if root_x_arr is not None and root_x_arr.size == 1:
            x_val = float(root_x_arr[0])
            with np.errstate(over="ignore", under="ignore"):
                scaled_prod = x_val * scale_f
            if not (
                np.isfinite(scaled_prod)
                and np.isclose(scaled_prod, physical, rtol=1e-12, atol=1e-15)
            ):
                raise ValueError(
                    "scaled current value does not match scale * x"
                )
            return x_val, scale_f, root
        return physical, 1.0, root
    if root_x_arr is not None and root_x_arr.size == 1:
        root_x_val = float(root_x_arr[0])
        if not np.isclose(root_x_val, physical, rtol=1e-12, atol=1e-15):
            raise ValueError(
                "composite or offset current expressions are not supported; "
                "use Current or ScaledCurrent"
            )
    return physical, 1.0, root


def stage2_spec_from_simsopt(
    base_curves,
    currents,
    surface,
    *,
    length_weight=0.0,
    flux_definition="quadratic_flux",
    curvature_threshold=None,
    curvature_temperature=1.0e-2,
    msc_threshold=None,
    cc_threshold=None,
    cc_temperature=1.0e-2,
    cs_threshold=None,
    cs_temperature=1.0e-2,
    total_length_threshold=None,
    use_symmetry_cc=True,
    coils=None,
    constraint_scales=None,
) -> Tuple[Stage2JAXSpec, np.ndarray, Tuple[str, ...]]:
    """Extract a :class:`Stage2JAXSpec`, its ``x0`` and constraint names from
    live SIMSOPT objects, without importing ``simsopt``.

    ``x0`` concatenates the base curves' dofs and the free base currents'
    values. If ``coils`` is supplied its length must equal
    ``len(base_curves) * nfp * (1 + int(stellsym))``, the image count
    ``coils_via_symmetries`` produces.
    """
    base_curves = _ordered_iterable("base_curves", base_curves)
    currents = _ordered_iterable("currents", currents)
    if not base_curves:
        raise ValueError("base_curves must contain at least one curve")
    if len(currents) != len(base_curves):
        raise ValueError(
            "currents must have one entry per base curve: got "
            f"{len(currents)} currents for {len(base_curves)} curves"
        )
    n_basecurves = len(base_curves)
    seen_curve_dofs = set()
    curve_dofs_refs = []
    for index, curve in enumerate(base_curves):
        if getattr(curve, "parents", ()):
            raise ValueError(
                f"base_curves[{index}] has parent dependencies (e.g. RotatedCurve); "
                "Stage2JAXSpec requires direct CurveXYZFourier base curves"
            )
        storage = getattr(curve, "dofs", curve)
        storage_key = id(storage)
        if storage_key in seen_curve_dofs:
            raise ValueError(
                f"base_curves[{index}] duplicates or shares DOFs with an earlier base curve; "
                "Stage2JAXSpec requires independent base curves"
            )
        seen_curve_dofs.add(storage_key)
        curve_dofs_refs.append(storage)
    curve_dofs = [
        _require_finite("curve dofs", curve.x).reshape(-1) for curve in base_curves
    ]
    dof_sizes = {int(arr.size) for arr in curve_dofs}
    if len(dof_sizes) != 1:
        raise ValueError("every base curve must have the same number of dofs")
    dof_size = dof_sizes.pop()
    orders = {_curve_order(curve, dof_size) for curve in base_curves}
    if len(orders) != 1:
        raise ValueError("every base curve must have the same order")
    order = orders.pop()
    if dof_size != 3 * (2 * order + 1):
        raise ValueError(
            f"curve dof count {dof_size} does not match order {order}"
        )
    expected_local_names = [
        name
        for axis in ("x", "y", "z")
        for name in (
            [f"{axis}c(0)"]
            + [
                term
                for mode in range(1, order + 1)
                for term in (f"{axis}s({mode})", f"{axis}c({mode})")
            ]
        )
    ]
    for index, curve in enumerate(base_curves):
        free_status = getattr(curve, "dofs_free_status", None)
        if free_status is not None and not np.all(free_status):
            raise ValueError(
                f"base_curves[{index}] has fixed DOFs; Stage2JAXSpec requires all CurveXYZFourier DOFs free"
            )
        full_x = getattr(curve, "full_x", None)
        if full_x is not None and int(_require_finite(f"base_curves[{index}].full_x", full_x).size) != dof_size:
            raise ValueError(
                f"base_curves[{index}] full_x size does not match free dof count {dof_size}"
            )
        local_names = getattr(curve, "local_dof_names", None)
        if local_names is not None and list(local_names) != expected_local_names:
            raise ValueError(
                f"base_curves[{index}] DOF layout is not CurveXYZFourier(order={order})"
            )
    quadpoints = None
    for curve in base_curves:
        points = getattr(curve, "quadpoints", None)
        if points is None:
            gamma_q = _require_finite("curve gamma", curve.gamma())
            if gamma_q.ndim != 2 or gamma_q.shape[0] == 0:
                raise ValueError("curve.gamma() must have shape (n_quad, 3)")
            points = np.linspace(0.0, 1.0, int(gamma_q.shape[0]), endpoint=False)
        points = _require_finite("curve quadpoints", points).reshape(-1)
        if quadpoints is None:
            quadpoints = points
        elif points.shape != quadpoints.shape or not np.allclose(
            points, quadpoints, rtol=0.0, atol=0.0
        ):
            raise ValueError("every base curve must share the same quadpoints")
    n_quad = int(quadpoints.size)
    raw_nfp = getattr(surface, "nfp")
    nfp = _require_count("nfp", raw_nfp, 1, 64)
    raw_stellsym = getattr(surface, "stellsym")
    if not isinstance(raw_stellsym, (bool, np.bool_)):
        raise ValueError(f"surface.stellsym must be a bool; got {raw_stellsym!r}")
    stellsym = bool(raw_stellsym)
    surface_gamma = _require_finite("surface_gamma", surface.gamma())
    if surface_gamma.ndim != 3 or surface_gamma.shape[2] != 3:
        raise ValueError("surface.gamma() must have shape (n_phi, n_theta, 3)")
    normal = _require_finite("surface normal", surface.normal())
    normal_norm = _safe_vec3_norm(normal)
    if not np.all(np.isfinite(normal_norm)) or np.any(normal_norm <= 0.0):
        raise ValueError("surface normal must be finite and nonzero")
    unitnormal_getter = getattr(surface, "unitnormal", None)
    if unitnormal_getter is not None:
        raw_unit = _require_finite("surface unitnormal", unitnormal_getter())
        raw_unit_norms = _safe_vec3_norm(raw_unit)
        if np.all(np.isfinite(raw_unit_norms)) and np.allclose(
            raw_unit_norms, 1.0, rtol=1e-6, atol=1e-6
        ):
            unitnormal = raw_unit
        elif np.any(normal_norm > 1.0e150):
            with np.errstate(over="ignore", under="ignore"):
                unitnormal = normal / normal_norm[:, :, None]
        else:
            unitnormal = raw_unit
    else:
        with np.errstate(over="ignore", under="ignore"):
            unitnormal = normal / normal_norm[:, :, None]
    modes = np.arange(1, order + 1, dtype=float)
    angles = 2.0 * np.pi * quadpoints[:, None] * modes[None, :]
    sines = np.sin(angles)
    cosines = np.cos(angles)
    freqs = 2.0 * np.pi * modes
    base_gammas = []
    for index, (curve, dofs) in enumerate(zip(base_curves, curve_dofs)):
        coeffs = dofs.reshape(3, 2 * order + 1)
        sin_c = coeffs[:, 1 : 2 * order : 2]
        cos_c = coeffs[:, 2 : 2 * order + 1 : 2]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            expected_gamma = (
                coeffs[:, 0][None, :]
                + sines @ sin_c.T
                + cosines @ cos_c.T
            )
        actual_gamma = _require_finite("curve gamma", curve.gamma())
        with np.errstate(over="ignore", under="ignore"):
            gamma_matches = (
                np.all(np.isfinite(expected_gamma))
                and actual_gamma.shape == expected_gamma.shape
                and np.allclose(
                    actual_gamma, expected_gamma, rtol=1e-10, atol=1e-12
                )
            )
        if not gamma_matches:
            raise ValueError(
                f"base_curves[{index}] geometry does not match CurveXYZFourier(order={order}) dofs"
            )
        gammadash_getter = getattr(curve, "gammadash", None)
        if gammadash_getter is not None:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                expected_dash = (
                    (cosines * freqs[None, :]) @ sin_c.T
                    - (sines * freqs[None, :]) @ cos_c.T
                )
            actual_dash = _require_finite("curve gammadash", gammadash_getter())
            with np.errstate(over="ignore", under="ignore"):
                dash_matches = (
                    np.all(np.isfinite(expected_dash))
                    and actual_dash.shape == expected_dash.shape
                    and np.allclose(
                        actual_dash, expected_dash, rtol=1e-9, atol=1e-11
                    )
                )
            if not dash_matches:
                raise ValueError(
                    f"base_curves[{index}] tangent does not match CurveXYZFourier(order={order}) dofs"
                )
        base_gammas.append(expected_gamma)
    current_triples = [_current_dof_and_scale(current) for current in currents]
    current_dofs = np.array([item[0] for item in current_triples], dtype=float)
    current_scales = np.array([item[1] for item in current_triples], dtype=float)
    if not (np.all(np.isfinite(current_dofs)) and np.all(np.isfinite(current_scales))):
        raise ValueError("currents must be finite")
    free_current_mask = np.array(
        [_current_is_free(current) for current in currents], dtype=bool
    )
    seen_free_roots = set()
    free_root_refs = []
    for index, (is_free, item) in enumerate(zip(free_current_mask, current_triples)):
        if is_free:
            root_obj = item[2]
            storage = getattr(root_obj, "dofs", root_obj)
            storage_key = id(storage)
            if storage_key in seen_free_roots:
                raise ValueError(
                    f"currents[{index}] shares an underlying free Current with "
                    "another base coil; Stage2JAXSpec requires independent base currents"
                )
            seen_free_roots.add(storage_key)
            free_root_refs.append(storage)
    if coils is not None:
        coils_list = _ordered_iterable("coils", coils)
        expected = n_basecurves * nfp * (1 + int(stellsym))
        if len(coils_list) != expected:
            raise ValueError(
                f"coils has {len(coils_list)} entries; the symmetry expansion of "
                f"{n_basecurves} base curves gives {expected}"
            )
        flip_mat = np.diag([1.0, -1.0, -1.0])
        with np.errstate(over="ignore", under="ignore"):
            phys_currents = current_dofs * current_scales
        if not np.all(np.isfinite(phys_currents)):
            raise ValueError("physical coil currents overflowed float64")
        expected_pairs = []
        for period in range(nfp):
            angle = _TWO_PI * period / nfp
            rot = np.array(
                [
                    [math.cos(angle), -math.sin(angle), 0.0],
                    [math.sin(angle), math.cos(angle), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
            for flip in ((False, True) if stellsym else (False,)):
                mat = rot.T @ flip_mat if flip else rot.T
                sign = -1.0 if flip else 1.0
                for base_idx in range(n_basecurves):
                    if period == 0 and not flip:
                        g_exp = base_gammas[base_idx]
                    else:
                        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                            g_exp = base_gammas[base_idx] @ mat
                        if not np.all(np.isfinite(g_exp)):
                            raise ValueError(
                                "symmetry-expanded base curve geometry overflowed float64"
                            )
                    expected_pairs.append((g_exp, sign * float(phys_currents[base_idx])))
        unmatched = list(range(len(expected_pairs)))
        for c_idx, coil in enumerate(coils_list):
            coil_curve = getattr(coil, "curve", None)
            coil_curr = getattr(coil, "current", None)
            if coil_curve is None or coil_curr is None:
                raise ValueError(
                    f"coils[{c_idx}] must expose .curve and .current"
                )
            c_gamma = _require_finite("coil gamma", coil_curve.gamma())
            c_val = _current_value(coil_curr)
            matched_pos = None
            for pos, exp_i in enumerate(unmatched):
                exp_gamma, exp_curr = expected_pairs[exp_i]
                with np.errstate(over="ignore", under="ignore"):
                    coil_matches = (
                        c_gamma.shape == exp_gamma.shape
                        and np.isclose(c_val, exp_curr, rtol=1e-9, atol=1e-11)
                        and np.allclose(c_gamma, exp_gamma, rtol=1e-9, atol=1e-11)
                    )
                if coil_matches:
                    matched_pos = pos
                    break
            if matched_pos is None:
                raise ValueError(
                    f"coils[{c_idx}] does not match the symmetry expansion of "
                    "(base_curves, currents, nfp, stellsym)"
                )
            unmatched.pop(matched_pos)
    x0 = np.concatenate(
        curve_dofs + [current_dofs[free_current_mask]]
    )
    spec = Stage2JAXSpec(
        n_basecurves=n_basecurves,
        order=order,
        n_quad=n_quad,
        nfp=nfp,
        stellsym=stellsym,
        quadpoints=quadpoints,
        surface_gamma=surface_gamma,
        surface_unitnormal=unitnormal,
        surface_normal_norm=normal_norm,
        free_current_mask=free_current_mask,
        fixed_currents=current_dofs,
        current_scales=current_scales,
        length_weight=length_weight,
        flux_definition=flux_definition,
        curvature_threshold=curvature_threshold,
        curvature_temperature=curvature_temperature,
        msc_threshold=msc_threshold,
        cc_threshold=cc_threshold,
        cc_temperature=cc_temperature,
        cs_threshold=cs_threshold,
        cs_temperature=cs_temperature,
        total_length_threshold=total_length_threshold,
        use_symmetry_cc=use_symmetry_cc,
        constraint_scales=constraint_scales,
    )
    return spec, x0, spec.constraint_names()


def _smooth_distance(distance, temperature):
    """``s = d (d / r) / (1 + T / r)`` with ``r = hypot(d, T)``."""
    root = jnp.hypot(distance, temperature)
    return distance * ((distance / root) / (1.0 + temperature / root))


def _pair_distances(left, right):
    """Return sampled distances with a zero derivative at coincident points,
    avoiding unscaled squaring underflow/overflow."""
    difference = left[:, None, :] - right[None, :, :]
    nonzero = jnp.any(difference != 0.0, axis=-1)
    safe_diff = jnp.where(nonzero[..., None], difference, 1.0)
    dist = jnp.hypot(
        jnp.hypot(safe_diff[..., 0], safe_diff[..., 1]), safe_diff[..., 2]
    )
    return jnp.where(nonzero, dist, 0.0)


def _weighted_soft_min(distance_blocks, weights, temperature):
    """Streaming weighted log-sum-exp and hard minimum over distance blocks."""
    first = distance_blocks[0]
    smooth = _smooth_distance(first, temperature)
    shift = jnp.min(smooth)
    total = weights[0] * jnp.sum(jnp.exp((shift - smooth) / temperature))
    hard = jnp.min(first)
    for block, weight in zip(distance_blocks[1:], weights[1:]):
        smooth = _smooth_distance(block, temperature)
        block_min = jnp.min(smooth)
        new_shift = jnp.minimum(shift, block_min)
        total = total * jnp.exp((new_shift - shift) / temperature)
        total = total + weight * jnp.sum(
            jnp.exp((new_shift - smooth) / temperature)
        )
        shift = new_shift
        hard = jnp.minimum(hard, jnp.min(block))
    soft = shift - temperature * jnp.log(total)
    return hard, soft


def _curvature_terms(gammadash, gammadashdash):
    """Return sampled curvature and the arc-length-weighted mean square."""
    cross = jnp.cross(gammadash, gammadashdash)
    speed_sq = jnp.sum(gammadash * gammadash, axis=-1)
    arc_length = jnp.sqrt(speed_sq)
    # Scale cross by speed_sq before squaring so large-radius curves never
    # overflow speed_sq**3 while keeping inflection derivatives finite.
    cross_over_speed_sq = cross / speed_sq[..., None]
    cross_ratio_sq = jnp.sum(
        cross_over_speed_sq * cross_over_speed_sq, axis=-1
    )
    curvature_sq = cross_ratio_sq / speed_sq
    # At an inflection use the zero subgradient of the cross-product norm.
    # Mask the sqrt argument too: reverse-mode AD differentiates both branches.
    zero = cross_ratio_sq == 0.0
    cross_norm = jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, cross_ratio_sq)))
    curvature = cross_norm / arc_length
    mean_squared_curvature = jnp.mean(
        curvature_sq * arc_length, axis=-1
    ) / jnp.mean(arc_length, axis=-1)
    return curvature, mean_squared_curvature


class Stage2JAXEvaluator:
    """A JIT-compiled Stage-2 evaluator returning :class:`ALMPhysics`.

    ``__call__(x)`` synchronously evaluates the objective, every signed
    constraint and their Jacobians, with the hybrid quartet in ``extras``.
    ``evaluate_batch(xs)`` maps the same computation over a batch with
    ``jax.vmap``. ``solve_batch_adaptive_alm`` runs a fully on-device batched
    PHR solver: no host-device synchronization occurs inside its loops.
    """

    def __init__(self, spec: Stage2JAXSpec):
        if not isinstance(spec, Stage2JAXSpec):
            raise ValueError("spec must be a Stage2JAXSpec")
        self.spec = spec
        self._quadpoints = jnp.asarray(spec.quadpoints)
        self._surface_gamma = jnp.asarray(spec.surface_gamma)
        self._surface_points = self._surface_gamma.reshape((-1, 3))
        self._surface_unitnormal = jnp.asarray(
            spec.surface_unitnormal
        ).reshape((-1, 3))
        self._surface_normal_norm = jnp.asarray(
            spec.surface_normal_norm
        ).reshape(-1)
        self._surface_count = int(self._surface_points.shape[0])
        self._base_currents = jnp.asarray(spec.fixed_currents)
        self._current_scales = jnp.asarray(spec.current_scales)
        self._constraint_scales = (
            None
            if spec.constraint_scales is None
            else jnp.asarray(spec.constraint_scales)
        )
        self._free_current_mask = jnp.asarray(spec.free_current_mask)
        self._pair_indices = (
            self._build_pair_indices()
            if spec.cc_threshold is not None
            else ((), ())
        )
        self.jit_compile_count = 0
        self.batch_eval_count = 0
        self._full_physics_jit = jax.jit(self._full_physics)
        self._batch_jit = jax.jit(jax.vmap(self._full_physics))
        self._batch_step_jit = None

    # ------------------------------------------------------------------ geometry
    def _base_geometry(self, x):
        spec = self.spec
        base_count = spec.n_basecurves
        order = spec.order
        dof = 3 * (2 * order + 1)
        coefficients = x[: base_count * dof].reshape(
            base_count, 3, 2 * order + 1
        )
        n_quad = spec.n_quad
        gamma = jnp.broadcast_to(
            coefficients[:, :, 0][:, None, :], (base_count, n_quad, 3)
        )
        gammadash = jnp.zeros_like(gamma)
        gammadashdash = jnp.zeros_like(gamma)
        for mode in range(1, order + 1):
            angle = (_TWO_PI * mode) * self._quadpoints
            sine = jnp.sin(angle)[None, :, None]
            cosine = jnp.cos(angle)[None, :, None]
            sin_coefficients = coefficients[:, :, 2 * mode - 1][:, None, :]
            cos_coefficients = coefficients[:, :, 2 * mode][:, None, :]
            gamma = gamma + sin_coefficients * sine + cos_coefficients * cosine
            frequency = _TWO_PI * mode
            gammadash = gammadash + frequency * (
                sin_coefficients * cosine - cos_coefficients * sine
            )
            gammadashdash = gammadashdash - frequency * frequency * (
                sin_coefficients * sine + cos_coefficients * cosine
            )
        tail = x[base_count * dof :]
        raw_currents = self._base_currents.at[
            self._free_current_mask
        ].set(tail)
        currents = raw_currents * self._current_scales
        return gamma, gammadash, gammadashdash, currents

    def _symmetry_matrices(self):
        spec = self.spec
        flip_matrix = np.diag([1.0, -1.0, -1.0])
        matrices = []
        signs = []
        for period in range(spec.nfp):
            angle = _TWO_PI * period / spec.nfp
            rotation = np.array(
                [
                    [math.cos(angle), -math.sin(angle), 0.0],
                    [math.sin(angle), math.cos(angle), 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )
            for flip in ((False, True) if spec.stellsym else (False,)):
                matrix = rotation.T
                if flip:
                    matrix = matrix @ flip_matrix
                matrices.append(jnp.asarray(matrix))
                signs.append(-1.0 if flip else 1.0)
        return matrices, signs

    def _expand_symmetries(self, gamma, gammadash, currents):
        spec = self.spec
        matrices, signs = self._symmetry_matrices()
        gammas = []
        dashes = []
        expanded_currents = []
        index = 0
        for period in range(spec.nfp):
            flips = (False, True) if spec.stellsym else (False,)
            for flip in flips:
                matrix = matrices[index]
                sign = signs[index]
                for base in range(spec.n_basecurves):
                    if period == 0 and not flip:
                        gammas.append(gamma[base])
                        dashes.append(gammadash[base])
                    else:
                        gammas.append(gamma[base] @ matrix)
                        dashes.append(gammadash[base] @ matrix)
                    expanded_currents.append(sign * currents[base])
                index += 1
        return (
            jnp.stack(gammas),
            jnp.stack(dashes),
            jnp.stack(expanded_currents),
        )

    def _build_pair_indices(self):
        spec = self.spec
        curve_count = spec.n_basecurves * spec.nfp * (1 + int(spec.stellsym))
        if spec.use_symmetry_cc and spec.nfp * (1 + int(spec.stellsym)) > 1:
            base = spec.n_basecurves
            copies = curve_count // base
            pairs = [
                (first, second)
                for first in range(base)
                for second in range(first)
            ]
            weights = [float(copies)] * len(pairs)
            image_pairs = [
                (generator, image)
                for generator in range(base)
                for image in range(base, curve_count)
            ]
            pairs.extend(image_pairs)
            weights.extend([0.5 * float(copies)] * len(image_pairs))
            return tuple(pairs), tuple(weights)
        return (
            tuple(
                (first, second)
                for first in range(curve_count)
                for second in range(first)
            ),
            tuple(1.0 for _ in range(curve_count * (curve_count - 1) // 2)),
        )

    # ------------------------------------------------------------------- physics
    def _biot_savart(self, gammas, dashes, currents):
        spec = self.spec
        n_quad = spec.n_quad
        points = self._surface_points
        point_count = self._surface_count
        coil_count = int(gammas.shape[0])
        if coil_count * n_quad * point_count <= 2_000_000:
            difference = points[None, None, :, :] - gammas[:, :, None, :]
            squared = jnp.sum(difference * difference, axis=-1)
            inverse_cube = squared ** (-1.5)
            cross = jnp.cross(dashes[:, :, None, :], difference)
            contributions = (
                (_BFIELD_FACTOR / n_quad)
                * currents[:, None, None, None]
                * (cross * inverse_cube[..., None])
            )
            return jnp.sum(contributions, axis=(0, 1))
        def _coil_accum(acc, coil_data):
            gamma_c, dash_c, current_c = coil_data
            difference = points[None, :, :] - gamma_c[:, None, :]
            squared = jnp.sum(difference * difference, axis=-1)
            inverse_cube = squared ** (-1.5)
            cross = jnp.cross(dash_c[:, None, :], difference)
            contribution = jnp.sum(cross * inverse_cube[..., None], axis=0)
            return acc + (_BFIELD_FACTOR / n_quad) * current_c * contribution, None

        total, _ = jax.lax.scan(
            _coil_accum,
            jnp.zeros_like(points),
            (gammas, dashes, currents),
        )
        return total

    def _flux(self, b_field):
        spec = self.spec
        b_normal = jnp.sum(b_field * self._surface_unitnormal, axis=-1)
        normal_norm = self._surface_normal_norm
        point_count = normal_norm.size
        if spec.flux_definition == "normalized":
            numerator = jnp.sum(b_normal * b_normal * normal_norm)
            denominator = jnp.sum(
                jnp.sum(b_field * b_field, axis=-1) * normal_norm
            )
            return 0.5 * numerator / denominator
        if spec.flux_definition == "local":
            b_squared = jnp.sum(b_field * b_field, axis=-1)
            return 0.5 * jnp.sum(
                (b_normal * b_normal / b_squared) * normal_norm
            ) / point_count
        return 0.5 * jnp.sum(b_normal * b_normal * normal_norm) / point_count

    def _base_terms(self, x):
        spec = self.spec
        gamma, gammadash, gammadashdash, currents = self._base_geometry(x)
        gammas, dashes, expanded_currents = self._expand_symmetries(
            gamma, gammadash, currents
        )
        b_field = self._biot_savart(gammas, dashes, expanded_currents)
        need_lengths = (
            spec.length_weight != 0.0
            or spec.total_length_threshold is not None
        )
        lengths = (
            jnp.mean(jnp.linalg.norm(gammadash, axis=-1), axis=-1)
            if need_lengths
            else jnp.zeros((spec.n_basecurves,), dtype=gamma.dtype)
        )
        need_curv = (
            spec.curvature_threshold is not None
            or spec.msc_threshold is not None
        )
        if need_curv:
            curvature, mean_squared_curvature = _curvature_terms(gammadash, gammadashdash)
        else:
            curvature = jnp.zeros((spec.n_basecurves, spec.n_quad), dtype=gamma.dtype)
            mean_squared_curvature = jnp.zeros((spec.n_basecurves,), dtype=gamma.dtype)
        return (
            gamma,
            gammadash,
            gammadashdash,
            currents,
            gammas,
            dashes,
            lengths,
            curvature,
            mean_squared_curvature,
            b_field,
        )

    def _base_objective(self, x):
        spec = self.spec
        (
            _gamma,
            _gammadash,
            _gammadashdash,
            _currents,
            _gammas,
            _dashes,
            lengths,
            _curvature,
            _msc,
            b_field,
        ) = self._base_terms(x)
        flux_val = self._flux(b_field)
        if spec.length_weight == 0.0:
            return flux_val
        return flux_val + spec.length_weight * jnp.sum(lengths)

    def _coil_pair_distances(self, gammas, pair_indices):
        return [_pair_distances(gammas[first], gammas[second])
                for first, second in pair_indices]

    def _coil_surface_distances(self, gammas):
        return [_pair_distances(gamma, self._surface_points) for gamma in gammas]

    def _raw_constraint_bundle(self, x):
        spec = self.spec
        (
            _gamma,
            _gammadash,
            _gammadashdash,
            _currents,
            gammas,
            _dashes,
            lengths,
            curvature,
            mean_squared_curvature,
            _b_field,
        ) = self._base_terms(x)
        smooth_rows = []
        hard_rows = []
        if spec.cc_threshold is not None:
            pairs, weights = self._pair_indices
            if not pairs:
                # As in signed_constraints: no pair has the full clearance.
                no_pair_value = -float(spec.cc_threshold)
                smooth_rows.append(no_pair_value)
                hard_rows.append(no_pair_value)
            else:
                blocks = self._coil_pair_distances(gammas, pairs)
                hard, soft = _weighted_soft_min(
                    blocks, weights, spec.cc_temperature
                )
                smooth_rows.append(float(spec.cc_threshold) - soft)
                hard_rows.append(float(spec.cc_threshold) - hard)
        if spec.cs_threshold is not None:
            blocks = self._coil_surface_distances(gammas)
            hard, soft = _weighted_soft_min(
                blocks,
                tuple(1.0 for _ in blocks),
                spec.cs_temperature,
            )
            smooth_rows.append(float(spec.cs_threshold) - soft)
            hard_rows.append(float(spec.cs_threshold) - hard)
        if spec.curvature_threshold is not None:
            temperature = spec.curvature_temperature
            threshold = float(spec.curvature_threshold)
            for index in range(spec.n_basecurves):
                values = curvature[index]
                hard_max = jnp.max(values)
                smooth_max = hard_max + temperature * jnp.log(
                    jnp.sum(jnp.exp((values - hard_max) / temperature))
                )
                smooth_rows.append(smooth_max - threshold)
                hard_rows.append(hard_max - threshold)
        if spec.msc_threshold is not None:
            threshold = float(spec.msc_threshold)
            for index in range(spec.n_basecurves):
                smooth_rows.append(mean_squared_curvature[index] - threshold)
                hard_rows.append(mean_squared_curvature[index] - threshold)
        if spec.total_length_threshold is not None:
            row = jnp.sum(lengths) - float(spec.total_length_threshold)
            smooth_rows.append(row)
            hard_rows.append(row)
        if not smooth_rows:
            return jnp.zeros(0), jnp.zeros(0)
        return jnp.stack(smooth_rows), jnp.stack(hard_rows)

    def _constraint_bundle(self, x):
        smooth, hard = self._raw_constraint_bundle(x)
        if self._constraint_scales is None:
            return smooth, hard
        return smooth / self._constraint_scales, hard / self._constraint_scales

    def _constraint_values(self, x):
        smooth, _hard = self._constraint_bundle(x)
        return smooth

    def _constraint_hard_values(self, x):
        _smooth, hard = self._constraint_bundle(x)
        return hard

    def _full_physics(self, x):
        # Runs on JIT cache misses when tracing, rather than on cached calls.
        self.jit_compile_count += 1
        base_value, base_grad = jax.value_and_grad(self._base_objective)(x)
        raw_smooth, raw_hard = self._raw_constraint_bundle(x)
        if self._constraint_scales is None:
            constraint_values = raw_smooth
            hard_values = raw_hard
        else:
            constraint_values = raw_smooth / self._constraint_scales
            hard_values = raw_hard / self._constraint_scales
        constraint_jacobian = jax.jacrev(self._constraint_values)(x)
        return (
            base_value,
            base_grad,
            constraint_values,
            constraint_jacobian,
            hard_values,
            raw_smooth,
            raw_hard,
        )

    # -------------------------------------------------------------------- public
    def _validate_x(self, x) -> np.ndarray:
        array = _require_real_array("x", x)
        if array.ndim != 1 or array.shape[0] != self.spec.n_dof:
            raise ValueError(
                f"x must have shape ({self.spec.n_dof},); got {array.shape}"
            )
        return array

    def __call__(self, x) -> ALMPhysics:
        array = self._validate_x(x)
        (
            base_value,
            base_grad,
            constraint_values,
            constraint_jacobian,
            hard_values,
            raw_smooth,
            raw_hard,
        ) = self._full_physics_jit(jnp.asarray(array))
        base_value = float(np.asarray(base_value))
        base_grad = np.asarray(base_grad)
        constraint_values = np.asarray(constraint_values)
        constraint_jacobian = np.asarray(constraint_jacobian)
        hard_values = np.asarray(hard_values)
        raw_smooth = np.asarray(raw_smooth)
        raw_hard = np.asarray(raw_hard)
        if not (
            np.isfinite(base_value)
            and np.all(np.isfinite(base_grad))
            and np.all(np.isfinite(constraint_values))
            and np.all(np.isfinite(constraint_jacobian))
            and np.all(np.isfinite(hard_values))
            and np.all(np.isfinite(raw_smooth))
            and np.all(np.isfinite(raw_hard))
        ):
            raise UnusableEvaluation("the JAX Stage-2 evaluation is not finite at x")
        hard_violation = np.maximum(hard_values, 0.0)
        max_violation = (
            float(np.max(hard_violation)) if hard_violation.size else 0.0
        )
        extras = {
            "dual_update_values": hard_values,
            "feasibility_values": hard_violation,
            "max_feasibility_violation": max_violation,
            "hard_signed_constraint_values": hard_values,
            "hard_violation_values": hard_violation,
            "surrogate_signed_constraint_values": constraint_values,
            "hard_dual_update_values": hard_values,
        }
        if self.spec.constraint_scales is not None:
            extras["constraint_scales"] = self.spec.constraint_scales
            extras["raw_constraint_values"] = raw_smooth
            extras["raw_surrogate_signed_constraint_values"] = raw_smooth
            extras["raw_hard_signed_constraint_values"] = raw_hard
            extras["raw_hard_violation_values"] = np.maximum(raw_hard, 0.0)
            extras["raw_dual_update_values"] = raw_hard
            extras["raw_hard_dual_update_values"] = raw_hard
        return ALMPhysics(
            base_value=base_value,
            base_grad=base_grad,
            constraint_values=constraint_values,
            constraint_grads=tuple(constraint_jacobian),
            extras=extras,
        )

    def evaluate_batch(self, xs) -> Dict[str, np.ndarray]:
        """Evaluate a ``(B, n_dof)`` batch, returning NumPy arrays."""
        array = _require_real_array("xs", xs)
        if array.ndim != 1 and array.ndim != 2:
            raise ValueError(
                f"xs must have shape (B, {self.spec.n_dof}); got {array.shape}"
            )
        if array.ndim == 1:
            array = array[None, :]
        if array.shape[1] != self.spec.n_dof:
            raise ValueError(
                f"xs must have shape (B, {self.spec.n_dof}); got {array.shape}"
            )
        if array.shape[0] < 1:
            raise ValueError("xs must contain at least one batch row")
        (
            base_value,
            base_grad,
            constraint_values,
            constraint_jacobian,
            hard_values,
            raw_smooth,
            raw_hard,
        ) = self._batch_jit(jnp.asarray(array))
        base_value_arr = np.asarray(base_value)
        base_grad_arr = np.asarray(base_grad)
        constraint_values_arr = np.asarray(constraint_values)
        constraint_jacobian_arr = np.asarray(constraint_jacobian)
        hard_values_arr = np.asarray(hard_values)
        raw_smooth_arr = np.asarray(raw_smooth)
        raw_hard_arr = np.asarray(raw_hard)
        finite_rows = np.ones(base_value_arr.shape[0], dtype=bool)
        for values in (
            base_value_arr,
            base_grad_arr,
            constraint_values_arr,
            constraint_jacobian_arr,
            hard_values_arr,
            raw_smooth_arr,
            raw_hard_arr,
        ):
            finite_rows &= np.all(
                np.isfinite(values).reshape(values.shape[0], -1), axis=1
            )
        if not np.all(finite_rows):
            bad_row = int(np.flatnonzero(~finite_rows)[0])
            raise UnusableEvaluation(
                "the JAX Stage-2 batch evaluation is not finite at batch row "
                f"{bad_row}"
            )
        self.batch_eval_count += 1
        out = {
            "base_value": base_value_arr,
            "base_grad": base_grad_arr,
            "constraint_values": constraint_values_arr,
            "constraint_grads": constraint_jacobian_arr,
            "hard_constraint_values": hard_values_arr,
        }
        if self.spec.constraint_scales is not None:
            out["constraint_scales"] = np.array(
                self.spec.constraint_scales, dtype=float, copy=True
            )
            out["raw_constraint_values"] = raw_smooth_arr
            out["raw_hard_constraint_values"] = raw_hard_arr
        return out

    # ------------------------------------------------------------------- solver
    def _scaled_phr_value(self, z, scales, multipliers, penalty, reference):
        x = z * scales
        base = self._base_objective(x)
        constraints = self._constraint_values(x)
        lam = multipliers / reference
        rho = penalty / reference
        active = jnp.maximum(0.0, lam + rho * constraints)
        return base / reference + (
            jnp.sum(active * active) - jnp.sum(lam * lam)
        ) / (2.0 * rho)

    def _build_batch_step(self):
        if self._batch_step_jit is not None:
            return self._batch_step_jit

        def inner_step(carry, _index):
            (
                z,
                prev_z,
                prev_grad,
                has_prev,
                had_nonfinite,
                scales,
                multipliers,
                penalty,
                reference,
            ) = carry
            value, grad = jax.value_and_grad(self._scaled_phr_value)(
                z, scales, multipliers, penalty, reference
            )
            grad_norm_sq = jnp.sum(grad * grad)
            step_nonfinite = jnp.logical_not(
                jnp.isfinite(value)
                & jnp.all(jnp.isfinite(grad))
                & jnp.isfinite(grad_norm_sq)
            )
            dz = z - prev_z
            dg = grad - prev_grad
            sy = jnp.sum(dz * dg)
            ss = jnp.sum(dz * dz)
            bb_raw = jnp.where(sy > 1e-20, ss / jnp.maximum(sy, 1e-30), 1.0)
            bb_step = jnp.clip(bb_raw, 1.0e-6, 1.0e3)
            init_step = jnp.where(
                has_prev,
                bb_step,
                jnp.minimum(1.0, 1.0 / jnp.maximum(jnp.sqrt(grad_norm_sq), 1.0)),
            )
            slope = -grad_norm_sq

            def body(state):
                iteration, step, accepted = state
                trial = z - step * grad
                trial_value = self._scaled_phr_value(
                    trial, scales, multipliers, penalty, reference
                )
                sufficient = jnp.isfinite(trial_value) & (
                    trial_value <= value + 1.0e-4 * step * slope
                )
                return (
                    iteration + 1,
                    jnp.where(sufficient, step, 0.5 * step),
                    sufficient,
                )

            def condition(state):
                return (state[0] < 20) & jnp.logical_not(state[2]) & (grad_norm_sq > 1e-30)

            _iteration, step, accepted = jax.lax.while_loop(
                condition, body, (0, init_step, False)
            )
            next_z = jnp.where(accepted, z - step * grad, z)
            return (
                next_z,
                z,
                grad,
                accepted,
                had_nonfinite | step_nonfinite,
                scales,
                multipliers,
                penalty,
                reference,
            ), None

        def one_start(
            x0,
            scales,
            max_outer,
            inner_steps,
            penalty_factor,
            penalty_relax,
            relative_penalty_min,
            relative_penalty_max,
            feasibility_tol,
            reference_floor,
            sufficient_decrease_tau,
            relax_feasibility_tol,
        ):
            self.jit_compile_count += 1
            multipliers = jnp.zeros(
                (self.spec.n_constraints,), dtype=jnp.float64
            )
            initial_obj = self._base_objective(x0)
            initial_constraints = self._constraint_values(x0)
            initial_nonfinite = jnp.logical_not(
                jnp.isfinite(initial_obj)
                & jnp.all(jnp.isfinite(initial_constraints))
            )
            initial_violation = jnp.max(initial_constraints, initial=0.0)
            relative_penalty = jnp.asarray(relative_penalty_min, dtype=jnp.float64)
            z0 = x0 / scales

            def outer_step(carry, _index):
                (
                    z,
                    multipliers,
                    relative_penalty,
                    previous_violation,
                    best_x,
                    best_violation,
                    best_objective,
                    had_nonfinite,
                ) = carry
                x_start = z * scales
                start_obj = self._base_objective(x_start)
                reference = jnp.maximum(
                    jnp.abs(start_obj), reference_floor
                )
                penalty = relative_penalty * reference
                zero_z = jnp.zeros_like(z)
                (z, _, _, _, inner_nonfinite, _, _, _, _), _ = jax.lax.scan(
                    inner_step,
                    (
                        z,
                        zero_z,
                        zero_z,
                        False,
                        False,
                        scales,
                        multipliers,
                        penalty,
                        reference,
                    ),
                    None,
                    length=inner_steps,
                )
                x = z * scales
                obj = self._base_objective(x)
                constraints = self._constraint_values(x)
                outer_nonfinite = jnp.logical_not(
                    jnp.isfinite(start_obj)
                    & jnp.isfinite(obj)
                    & jnp.all(jnp.isfinite(constraints))
                )
                violation = jnp.max(constraints, initial=0.0)
                shifted_violation = (
                    jnp.max(
                        jnp.abs(jnp.maximum(constraints, -multipliers / penalty)),
                        initial=0.0,
                    )
                    if self.spec.n_constraints > 0
                    else jnp.asarray(0.0, dtype=jnp.float64)
                )
                multipliers = jnp.maximum(
                    0.0, multipliers + penalty * constraints
                )
                poor = (shifted_violation > feasibility_tol) & (
                    shifted_violation > sufficient_decrease_tau * previous_violation
                )
                relative_penalty = jnp.where(
                    poor,
                    jnp.minimum(relative_penalty * penalty_factor, relative_penalty_max),
                    jnp.where(
                        shifted_violation <= relax_feasibility_tol,
                        jnp.maximum(
                            relative_penalty_min, relative_penalty * penalty_relax
                        ),
                        relative_penalty,
                    ),
                )
                now_feasible = violation <= feasibility_tol
                best_was_feasible = best_violation <= feasibility_tol
                better = (
                    (now_feasible & jnp.logical_not(best_was_feasible))
                    | (now_feasible & best_was_feasible & (obj < best_objective))
                    | (
                        jnp.logical_not(now_feasible)
                        & jnp.logical_not(best_was_feasible)
                        & (violation < best_violation)
                    )
                )
                return (
                    z,
                    multipliers,
                    relative_penalty,
                    shifted_violation,
                    jnp.where(better, x, best_x),
                    jnp.where(better, violation, best_violation),
                    jnp.where(better, obj, best_objective),
                    had_nonfinite | inner_nonfinite | outer_nonfinite,
                ), None

            (
                z,
                multipliers,
                relative_penalty,
                _shifted,
                best_x,
                best_violation,
                best_objective,
                had_nonfinite,
            ), _ = jax.lax.scan(
                outer_step,
                (
                    z0,
                    multipliers,
                    relative_penalty,
                    initial_violation,
                    x0,
                    initial_violation,
                    initial_obj,
                    initial_nonfinite,
                ),
                None,
                length=max_outer,
            )
            x = z * scales
            objective = self._base_objective(x)
            constraints = self._constraint_values(x)
            violation = jnp.max(constraints, initial=0.0)
            final_ref = jnp.maximum(jnp.abs(objective), reference_floor)
            penalty = relative_penalty * final_ref
            return (
                x,
                multipliers,
                penalty,
                objective,
                constraints,
                violation,
                best_x,
                best_violation,
                best_objective,
                had_nonfinite,
            )

        batched = jax.jit(
            jax.vmap(
                one_start,
                in_axes=(0,) + (None,) * 11,
            ),
            static_argnums=(2, 3),
        )
        self._batch_step_jit = batched
        return batched

    def solve_batch_adaptive_alm(
        self,
        xs0,
        *,
        max_outer=15,
        inner_steps=40,
        penalty_factor=4.0,
        penalty_cap=1.0e6,
        penalty_relax=0.5,
        relative_penalty_min=1.0,
        feasibility_tol=1.0e-6,
        reference_floor=1.0e-12,
        variable_scales=None,
        sufficient_decrease_tau=0.5,
        relax_feasibility_tol=1.0e-4,
    ) -> Dict[str, np.ndarray]:
        """Run a batched, fully on-device adaptive dynamic-scale PHR solve with
        Barzilai-Borwein step sizing and Armijo backtracking from ``(B, n_dof)``
        starts. Returns one NumPy array per result field after a single host
        transfer at the end. ``penalty_cap`` caps the relative penalty; the
        physical penalty returned for each row also includes its objective reference.
        ``reference_floor`` sets the minimum objective magnitude used to scale each
        row's penalty. If the objective starts at or can reach zero, set the
        floor to the objective's natural scale.
        ``sufficient_decrease_tau`` sets the required violation reduction and
        ``relax_feasibility_tol`` the threshold for relaxing the relative penalty."""
        array = _require_real_array("xs0", xs0)
        if array.ndim != 2 or array.shape[1] != self.spec.n_dof:
            raise ValueError(
                f"xs0 must have shape (B, {self.spec.n_dof}); got {array.shape}"
            )
        if array.shape[0] < 1:
            raise ValueError("xs0 must contain at least one batch row")
        if variable_scales is None:
            scales_arr = np.ones((self.spec.n_dof,), dtype=float)
        else:
            scales_arr = _require_real_array(
                "variable_scales", variable_scales
            )
            if scales_arr.ndim != 1 or scales_arr.shape != (self.spec.n_dof,):
                raise ValueError(
                    "variable_scales must be a 1D array of length "
                    f"{self.spec.n_dof}; got shape {scales_arr.shape}"
                )
            if np.any(scales_arr <= 0.0):
                raise ValueError(
                    "variable_scales must be finite and positive"
                )
        max_outer = _require_strict_positive_int("max_outer", max_outer)
        inner_steps = _require_strict_positive_int("inner_steps", inner_steps)
        penalty_factor = _require_real_float("penalty_factor", penalty_factor)
        if not penalty_factor > 1.0:
            raise ValueError(
                f"penalty_factor must be > 1.0; got {penalty_factor!r}"
            )
        penalty_relax = _require_real_float("penalty_relax", penalty_relax)
        if not 0.0 < penalty_relax <= 1.0:
            raise ValueError(
                f"penalty_relax must lie in (0.0, 1.0]; got {penalty_relax!r}"
            )
        relative_penalty_min = _require_real_float(
            "relative_penalty_min", relative_penalty_min
        )
        if not relative_penalty_min > 0.0:
            raise ValueError(
                "relative_penalty_min must be > 0.0; got "
                f"{relative_penalty_min!r}"
            )
        penalty_cap = _require_real_float("penalty_cap", penalty_cap)
        if not penalty_cap >= relative_penalty_min:
            raise ValueError(
                "penalty_cap must be finite and >= "
                f"relative_penalty_min; got {penalty_cap!r}"
            )
        feasibility_tol = _require_real_float(
            "feasibility_tol", feasibility_tol
        )
        if not feasibility_tol > 0.0:
            raise ValueError(
                f"feasibility_tol must be > 0.0; got {feasibility_tol!r}"
            )
        reference_floor = _require_real_float(
            "reference_floor", reference_floor
        )
        if not reference_floor > 0.0:
            raise ValueError(
                f"reference_floor must be > 0.0; got {reference_floor!r}"
            )
        sufficient_decrease_tau = _require_real_float("sufficient_decrease_tau", sufficient_decrease_tau)
        if not 0.0 < sufficient_decrease_tau < 1.0:
            raise ValueError("sufficient_decrease_tau must lie in (0, 1)")
        relax_feasibility_tol = _require_real_float("relax_feasibility_tol", relax_feasibility_tol)
        if relax_feasibility_tol <= 0.0:
            raise ValueError("relax_feasibility_tol must be positive")
        batched = self._build_batch_step()
        (
            x,
            multipliers,
            penalty,
            objective,
            constraints,
            violation,
            best_x,
            best_violation,
            best_objective,
            had_nonfinite,
        ) = batched(
            jnp.asarray(array),
            jnp.asarray(scales_arr),
            max_outer,
            inner_steps,
            penalty_factor,
            penalty_relax,
            relative_penalty_min,
            penalty_cap,
            feasibility_tol,
            reference_floor,
            sufficient_decrease_tau,
            relax_feasibility_tol,
        )
        results = {
            "x": np.asarray(x),
            "multipliers": np.asarray(multipliers),
            "penalty": np.asarray(penalty),
            "objective": np.asarray(objective),
            "constraint_values": np.asarray(constraints),
            "max_violation": np.asarray(violation),
            "best_x": np.asarray(best_x),
            "best_max_violation": np.asarray(best_violation),
            "best_objective": np.asarray(best_objective),
        }
        batch_size = array.shape[0]
        finite_rows = ~np.asarray(had_nonfinite, dtype=bool).reshape(batch_size)
        for values in results.values():
            finite_rows &= np.all(
                np.isfinite(values).reshape(batch_size, -1), axis=1
            )
        if not np.all(finite_rows):
            bad_row = int(np.flatnonzero(~finite_rows)[0])
            raise UnusableEvaluation(
                "the JAX Stage-2 batched solve produced non-finite results at "
                f"batch row {bad_row}"
            )
        return results
