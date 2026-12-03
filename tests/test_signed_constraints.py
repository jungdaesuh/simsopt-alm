import ast
import tracemalloc
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.special import logsumexp

from simsopt._core import Optimizable
from simsopt.field import Current, coils_via_symmetries
from simsopt.geo import create_equally_spaced_curves
from simsopt.geo.curve import RotatedCurve
from simsopt.geo.curveobjectives import CurveCurveDistance
from simsopt.geo.curvexyzfourier import CurveXYZFourier
from simsopt.geo.surfacerzfourier import SurfaceRZFourier

from simsopt_alm import signed_constraints
from simsopt_alm.signed_constraints import (
    smooth_max_curvature_signed_constraint,
    smooth_min_curve_curve_signed_constraint,
    smooth_min_curve_surface_signed_constraint,
)


def _circle(radius, center_z, quadpoint_count=64):
    curve = CurveXYZFourier(quadpoint_count, 1)
    curve.set("xc(1)", radius)
    curve.set("ys(1)", radius)
    curve.set("zc(0)", center_z)
    return curve


def _torus(major_radius, minor_radius):
    surface = SurfaceRZFourier(
        nfp=1,
        stellsym=True,
        mpol=1,
        ntor=1,
        quadpoints_phi=np.linspace(0.0, 1.0, 32, endpoint=False),
        quadpoints_theta=np.linspace(0.0, 1.0, 16, endpoint=False),
    )
    surface.set("rc(0,0)", major_radius)
    surface.set("rc(1,0)", minor_radius)
    surface.set("zs(1,0)", minor_radius)
    return surface


def _fixed_torus(major_radius, minor_radius):
    surface = _torus(major_radius, minor_radius)
    surface.fix_all()
    return surface


def _circle_with_bump():
    # A unit circle with a second harmonic, so kappa has a distinct maximum.
    curve = CurveXYZFourier(64, 2)
    curve.set("xc(1)", 1.0)
    curve.set("ys(1)", 1.0)
    curve.set("xc(2)", 0.1)
    return curve


class _JointDofs(Optimizable):
    """Owns no dofs; its free dofs are the union of its parents'."""

    def __init__(self, parents):
        super().__init__(depends_on=parents)


class PairDistanceTreeTests(unittest.TestCase):
    def test_sparse_tiles_preserve_the_hard_minimum_and_both_gradients(self):
        # Equidistant points in different tiles contribute to the same sum.
        left = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
        right = np.ones((2**15 + 1, 3))
        right[0] = [0.0, 0.001, 0.002]
        right[-1] = [0.25, -0.001, -0.002]
        points = [left, right]
        pairs = [(0, 1)]
        temperature = 0.001
        hard, smooth, gradients = signed_constraints._dense_pair_distance(
            points, pairs, temperature
        )
        with mock.patch.object(signed_constraints, "_dense_pair_distance", side_effect=AssertionError):
            sparse_hard, sparse_smooth, sparse_gradients = (
                signed_constraints.soft_min_pair_distance(points, iter(pairs), temperature)
            )
        self.assertEqual(hard, sparse_hard)
        self.assertAlmostEqual(smooth, sparse_smooth, places=15)
        for expected, actual in zip(gradients, sparse_gradients):
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-15)

    def test_many_sparse_tiles_do_not_retain_their_trees(self):
        rng = np.random.default_rng(886)
        points = [rng.uniform(-9.0, 9.0, (2**15, 3)) for _ in range(2)]
        with mock.patch.object(signed_constraints, "_dense_pair_distance", side_effect=AssertionError):
            tracemalloc.start()
            try:
                signed_constraints.soft_min_pair_distance(points, [(0, 1)], 1e-6)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        self.assertLess(peak, 16 * 2**20, f"peak scratch memory {peak} bytes")

    def test_large_surface_tiles_are_indexed_once(self):
        rng = np.random.default_rng(817)
        left = rng.uniform(-9.0, 9.0, (128, 3))
        right = rng.uniform(-9.0, 9.0, (2**16, 3))
        points = [left, right]
        pairs = [(0, 1)]
        temperature = 1e-6
        make_tree = signed_constraints.cKDTree
        with mock.patch.object(signed_constraints, "cKDTree", side_effect=make_tree) as indexes:
            with mock.patch.object(signed_constraints, "_dense_pair_distance", side_effect=AssertionError):
                actual_minimum, _, _ = signed_constraints.soft_min_pair_distance(
                    points, pairs, temperature
                )
        large_tile_builds = sum(len(call.args[0]) == len(right) // 2 for call in indexes.call_args_list)
        self.assertEqual(large_tile_builds, 2)
        expected_minimum, _, _ = signed_constraints._dense_pair_distance(points, pairs, temperature)
        self.assertEqual(actual_minimum, expected_minimum)

    def test_dense_overlap_and_subnormal_squared_distances_use_the_reference(self):
        rng = np.random.default_rng(5194)
        left = rng.uniform(-0.003, 0.003, (256, 3))
        right = rng.uniform(-0.003, 0.003, (256, 3))
        near = np.zeros_like(left)
        almost_coincident = np.full_like(right, 1e-170)
        dense_reference = signed_constraints._dense_pair_distance
        for points in ([left, right], [near, almost_coincident]):
            with self.subTest(first_point=points[0][0].tolist()):
                expected = dense_reference(points, [(0, 1)], 0.005)
                with mock.patch.object(signed_constraints, "_dense_pair_distance", wraps=dense_reference) as dense:
                    actual = signed_constraints.soft_min_pair_distance(points, [(0, 1)], 0.005)
                dense.assert_called_once()
                self.assertEqual(actual[:2], expected[:2])
                for actual_gradient, expected_gradient in zip(actual[2], expected[2]):
                    np.testing.assert_array_equal(actual_gradient, expected_gradient)


def _central_difference(signed_value_fn, dofs_owner, direction, step=1.0e-6):
    x0 = dofs_owner.x.copy()
    dofs_owner.x = x0 + step * direction
    forward = signed_value_fn()
    dofs_owner.x = x0 - step * direction
    backward = signed_value_fn()
    dofs_owner.x = x0
    return (forward - backward) / (2.0 * step)


class CurveCurveSignedConstraintTests(unittest.TestCase):
    def test_separated_circles_are_strictly_feasible(self):
        # Stock CurveCurveDistance.J() is a hinge: zero whenever the curves are
        # farther apart than the threshold, so it cannot tell slack from
        # active. The signed value keeps the slack: g = d_min - distance < 0.
        curves = [_circle(1.0, 0.0), _circle(1.0, 0.5)]
        minimum_distance = 0.1
        objective = CurveCurveDistance(curves, minimum_distance)

        signed_value, grad, hard_signed_value = (
            smooth_min_curve_curve_signed_constraint(
                curves, minimum_distance, 0.01, objective
            )
        )

        self.assertEqual(objective.J(), 0.0)
        self.assertLess(signed_value, 0.0)
        self.assertAlmostEqual(hard_signed_value, minimum_distance - 0.5, places=12)
        # Smooth min <= hard min, so the surrogate is never looser than the
        # hard signal.
        self.assertGreaterEqual(signed_value, hard_signed_value)
        self.assertEqual(grad.shape, objective.x.shape)
        self.assertTrue(np.all(np.isfinite(grad)))

    def test_single_curve_has_no_pairs_and_is_feasible(self):
        # With fewer than two curves there is no pair to violate the spacing,
        # so the constraint is satisfied: both signals are <= 0 and the
        # gradient is exactly zero.
        curve = _circle(1.0, 0.0)
        objective = CurveCurveDistance([curve], 0.1)

        signed_value, grad, hard_signed_value = (
            smooth_min_curve_curve_signed_constraint([curve], 0.1, 0.01, objective)
        )

        self.assertLessEqual(signed_value, 0.0)
        self.assertLessEqual(hard_signed_value, 0.0)
        np.testing.assert_array_equal(grad, np.zeros_like(objective.x))

    def test_gradient_matches_central_difference(self):
        curves = [_circle(1.0, 0.0), _circle(0.9, 0.3)]
        dofs_owner = _JointDofs(curves)
        direction = np.random.default_rng(0).standard_normal(dofs_owner.x.size)

        _signed, grad, _hard = smooth_min_curve_curve_signed_constraint(
            curves, 0.4, 0.01, dofs_owner
        )
        finite_difference = _central_difference(
            lambda: smooth_min_curve_curve_signed_constraint(
                curves, 0.4, 0.01, dofs_owner
            )[0],
            dofs_owner,
            direction,
        )

        np.testing.assert_allclose(grad @ direction, finite_difference, rtol=1.0e-6)


class CurveSurfaceSignedConstraintTests(unittest.TestCase):
    def test_axis_inside_torus_reports_hard_clearance_and_surface_gradient(self):
        # The circle is the torus axis: every surface point is 0.3 away.
        curve = _circle(1.0, 0.0)
        surface = _torus(1.0, 0.3)
        dofs_owner = _JointDofs([curve, surface])
        direction = np.random.default_rng(1).standard_normal(dofs_owner.x.size)

        signed_value, grad, hard_signed_value = (
            smooth_min_curve_surface_signed_constraint(
                [curve], surface, 0.4, 0.01, dofs_owner
            )
        )
        finite_difference = _central_difference(
            lambda: smooth_min_curve_surface_signed_constraint(
                [curve], surface, 0.4, 0.01, dofs_owner
            )[0],
            dofs_owner,
            direction,
        )

        self.assertAlmostEqual(hard_signed_value, 0.4 - 0.3, places=12)
        self.assertGreaterEqual(signed_value, hard_signed_value)
        self.assertTrue(np.any(grad[curve.x.size :] != 0.0), "surface dofs move g")
        np.testing.assert_allclose(grad @ direction, finite_difference, rtol=1.0e-6)

    def test_no_curves_is_feasible(self):
        surface = _torus(1.0, 0.3)
        dofs_owner = _JointDofs([surface])

        signed_value, grad, hard_signed_value = (
            smooth_min_curve_surface_signed_constraint(
                [], surface, 0.4, 0.01, dofs_owner
            )
        )

        self.assertEqual(signed_value, -0.4)
        self.assertEqual(hard_signed_value, -0.4)
        np.testing.assert_array_equal(grad, np.zeros_like(dofs_owner.x))


class MaxCurvatureSignedConstraintTests(unittest.TestCase):
    def test_circle_reports_hard_excess_and_finite_difference_gradient(self):
        curve = _circle_with_bump()
        dofs_owner = _JointDofs([curve])
        direction = np.random.default_rng(2).standard_normal(dofs_owner.x.size)

        signed_value, grad, hard_signed_value = smooth_max_curvature_signed_constraint(
            curve, 1.5, 0.05, dofs_owner
        )
        finite_difference = _central_difference(
            lambda: smooth_max_curvature_signed_constraint(
                curve, 1.5, 0.05, dofs_owner
            )[0],
            dofs_owner,
            direction,
        )

        self.assertAlmostEqual(
            hard_signed_value, float(np.max(curve.kappa())) - 1.5, places=12
        )
        self.assertGreaterEqual(signed_value, hard_signed_value)
        np.testing.assert_allclose(grad @ direction, finite_difference, rtol=1.0e-5)

    def test_precomputed_kappa_gives_the_same_result(self):
        curve = _circle_with_bump()
        dofs_owner = _JointDofs([curve])
        kappa = curve.kappa().copy()

        reference = smooth_max_curvature_signed_constraint(curve, 1.5, 0.05, dofs_owner)
        with mock.patch.object(
            curve,
            "kappa",
            side_effect=AssertionError("kappa was supplied by the caller"),
        ):
            reused = smooth_max_curvature_signed_constraint(
                curve, 1.5, 0.05, dofs_owner, kappa=kappa
            )

        self.assertEqual(reused[0], reference[0])
        self.assertEqual(reused[2], reference[2])
        np.testing.assert_array_equal(reused[1], reference[1])


class FixedGeometryTests(unittest.TestCase):
    """GEO-02: an objective with no free dofs gets the row's value and an
    empty gradient from every kernel, as the no-pair path returns, instead
    of an error from building a gradient over no dofs."""

    def assert_value_kept_and_gradient_empty(self, evaluate, fix, owner):
        free = evaluate()
        fix()
        self.assertEqual(owner.x.size, 0)
        fixed = evaluate()
        self.assertEqual(fixed[0], free[0])
        self.assertEqual(fixed[2], free[2])
        self.assertEqual(fixed[1].shape, (0,))

    def test_curvature_row_of_a_fixed_curve(self):
        curve = _circle_with_bump()
        owner = _JointDofs([curve])
        self.assert_value_kept_and_gradient_empty(
            lambda: smooth_max_curvature_signed_constraint(curve, 1.5, 0.05, owner),
            curve.fix_all,
            owner,
        )

    def test_curve_curve_row_of_fixed_curves(self):
        # The review's reproduction: separated circles, all coefficients fixed.
        curves = [_circle(1.0, 0.0, 32), _circle(1.0, 2.0, 32)]
        owner = CurveCurveDistance(curves, 0.1)
        self.assert_value_kept_and_gradient_empty(
            lambda: smooth_min_curve_curve_signed_constraint(curves, 0.1, 0.01, owner),
            lambda: [curve.fix_all() for curve in curves],
            owner,
        )

    def test_curve_surface_row_of_fixed_geometry(self):
        curve = _circle(2.0, 0.0)
        surface = _torus(1.0, 0.3)
        owner = _JointDofs([curve, surface])
        self.assert_value_kept_and_gradient_empty(
            lambda: smooth_min_curve_surface_signed_constraint(
                [curve], surface, 0.4, 0.01, owner
            ),
            lambda: (curve.fix_all(), surface.fix_all()),
            owner,
        )


class SignedConstraintTemperatureTests(unittest.TestCase):
    """Every kernel takes a finite positive temperature and rejects any other
    with a ValueError naming it (zero is not the hard limit: the hard signal
    is the third return value)."""

    # Outside [1e-100, 1e100] as well (Codex R20: the domain is enforced).
    INVALID = (-0.01, 0.0, float("nan"), float("inf"), -float("inf"),
               1.0e-200, 9.0e-101, 1.1e100, 1.0e150, 3.0e307)

    def _kernels(self):
        curves = [_circle(1.0, 0.0), _circle(1.0, 0.5)]
        surface = _torus(1.0, 0.3)
        curve = _circle_with_bump()
        return {
            "curve_curve": lambda t: smooth_min_curve_curve_signed_constraint(
                curves, 0.1, t, _JointDofs(curves)
            ),
            "curve_surface": lambda t: smooth_min_curve_surface_signed_constraint(
                [_circle(0.1, 0.0)], surface, 0.4, t, _JointDofs([surface])
            ),
            "curvature": lambda t: smooth_max_curvature_signed_constraint(
                curve, 1.5, t, _JointDofs([curve])
            ),
        }

    def test_an_invalid_temperature_is_rejected_by_name(self):
        for name, kernel in self._kernels().items():
            for temperature in self.INVALID:
                with self.subTest(kernel=name, temperature=temperature):
                    with self.assertRaisesRegex(ValueError, "temperature"):
                        kernel(temperature)

    def test_a_finite_positive_temperature_is_accepted(self):
        for name, kernel in self._kernels().items():
            with self.subTest(kernel=name):
                signed_value, grad, hard_signed_value = kernel(1.0e-3)
                self.assertTrue(np.isfinite(signed_value))
                self.assertTrue(np.all(np.isfinite(grad)))
                self.assertGreaterEqual(signed_value, hard_signed_value)


class _SupportEdgeCase:
    """A kernel, its dofs owner and one dof, at a temperature that puts a sample
    exactly at ``4 T`` from the extremum (the edge of the support window the
    kernels once truncated to, where they were discontinuous)."""

    def __init__(self, evaluate, owner, curve, dof_name):
        self.evaluate = evaluate
        self.owner = owner
        self.index = list(owner.dof_names).index(f"{curve.name}:{dof_name}")

    def at_offset(self, offset):
        x0 = self.owner.x.copy()
        moved = x0.copy()
        moved[self.index] += offset
        self.owner.x = moved
        try:
            return self.evaluate()
        finally:
            self.owner.x = x0


def _bumped_circle(radius, z, count=32, bump=0.04):
    curve = CurveXYZFourier(count, 2)
    curve.set("xc(1)", radius)
    curve.set("ys(1)", radius)
    curve.set("zc(0)", z)
    curve.set("xc(2)", bump)
    return curve


def _support_edge_cases():
    # Codex round-16 R16-02 reproduction geometry.
    curvature_curve = _bumped_circle(1.0, 0.0, count=64, bump=0.1)
    kappa = curvature_curve.kappa().copy()
    curvature_temperature = float((np.max(kappa) - kappa[13]) / 4)

    first, second = _bumped_circle(1.0, 0.0), _bumped_circle(0.9, 0.3)
    pair_distances = np.linalg.norm(
        first.gamma()[:, None, :] - second.gamma()[None, :, :], axis=2
    ).ravel()
    pair_temperature = float(
        (np.sort(pair_distances)[len(pair_distances) // 5] - np.min(pair_distances)) / 4
    )

    surface_curve = _bumped_circle(1.7, 0.07)
    surface_curve.set("yc(0)", 0.03)
    surface = SurfaceRZFourier(
        nfp=1,
        stellsym=True,
        mpol=1,
        ntor=1,
        quadpoints_phi=np.linspace(0, 1, 16, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, 16, endpoint=False),
    )
    surface.set("rc(0,0)", 1.0)
    surface.set("rc(1,0)", 0.3)
    surface.set("zs(1,0)", 0.3)
    surface.fix_all()
    surface_distances = np.linalg.norm(
        surface_curve.gamma()[:, None, :] - surface.gamma().reshape(-1, 3)[None, :, :],
        axis=2,
    ).ravel()
    surface_temperature = float(
        (np.sort(surface_distances)[200] - np.min(surface_distances)) / 4
    )

    curvature_owner = _JointDofs([curvature_curve])
    pair_owner = _JointDofs([first, second])
    surface_owner = _JointDofs([surface_curve])
    return {
        "curvature": _SupportEdgeCase(
            lambda: smooth_max_curvature_signed_constraint(
                curvature_curve, 1.5, curvature_temperature, curvature_owner
            ),
            curvature_owner,
            curvature_curve,
            "xc(2)",
        ),
        "curve_curve": _SupportEdgeCase(
            lambda: smooth_min_curve_curve_signed_constraint(
                [first, second], 0.4, pair_temperature, pair_owner
            ),
            pair_owner,
            second,
            "xc(1)",
        ),
        "curve_surface": _SupportEdgeCase(
            lambda: smooth_min_curve_surface_signed_constraint(
                [surface_curve], surface, 0.4, surface_temperature, surface_owner
            ),
            surface_owner,
            surface_curve,
            "xc(1)",
        ),
    }


class SupportChangeSmoothnessTests(unittest.TestCase):
    """The rows are smooth where a sample crosses 4 T from the extremum: the
    value is continuous there and the gradient matches finite differences."""

    def test_the_value_is_continuous_across_the_support_edge(self):
        for name, case in _support_edge_cases().items():
            with self.subTest(kernel=name):
                gradient = case.at_offset(0.0)[1][case.index]
                for step in (1.0e-8, 1.0e-10):
                    jump = case.at_offset(step)[0] - case.at_offset(-step)[0]
                    self.assertLessEqual(
                        abs(jump - 2.0 * step * gradient),
                        1.0e-12,
                        f"the {name} row jumps by {jump:.3e} over a {2 * step:.0e} "
                        "move: it is not continuous there",
                    )

    def test_the_gradient_matches_finite_differences_across_the_support_edge(self):
        for name, case in _support_edge_cases().items():
            gradient = case.at_offset(0.0)[1][case.index]
            for step in (1.0e-4, 1.0e-6, 1.0e-8):
                with self.subTest(kernel=name, step=step):
                    finite_difference = (
                        case.at_offset(step)[0] - case.at_offset(-step)[0]
                    ) / (2.0 * step)
                    self.assertAlmostEqual(
                        finite_difference,
                        gradient,
                        delta=1.0e-5 * max(1.0, abs(gradient)),
                        msg=f"the {name} gradient disagrees with a central "
                        f"difference of step {step:.0e}",
                    )


class FullLogSumExpTests(unittest.TestCase):
    def test_distance_rows_are_the_log_sum_exp_of_the_smooth_distance_over_every_pair(self):
        curves = [_circle(1.0, 0.0, 16), _circle(0.9, 0.3, 12), _circle(1.1, -0.4, 8)]
        surface = _fixed_torus(1.0, 0.3)
        temperature = 0.05
        points = [np.asarray(c.gamma()) for c in curves]
        surface_points = surface.gamma().reshape((-1, 3))

        def reference(pairs, minimum_distance):
            distances = np.concatenate(
                [np.linalg.norm(a[:, None] - b[None], axis=2).ravel() for a, b in pairs]
            )
            # Pairs enter through the smooth distance s(d) = sqrt(d^2 + T^2) - T.
            smooth = np.sqrt(distances**2 + temperature**2) - temperature
            soft = -temperature * logsumexp(-smooth / temperature)
            return minimum_distance - soft, minimum_distance - np.min(distances)

        curve_pairs = [(points[i], points[j]) for i in range(3) for j in range(i)]
        signed, _grad, hard = smooth_min_curve_curve_signed_constraint(
            curves, 0.4, temperature, _JointDofs(curves)
        )
        np.testing.assert_allclose((signed, hard), reference(curve_pairs, 0.4), rtol=1e-13)

        surface_pairs = [(p, surface_points) for p in points]
        signed, _grad, hard = smooth_min_curve_surface_signed_constraint(
            curves, surface, 0.4, temperature, _JointDofs(curves)
        )
        np.testing.assert_allclose(
            (signed, hard), reference(surface_pairs, 0.4), rtol=1e-13
        )

    def test_curvature_row_is_the_log_sum_exp_over_every_point(self):
        curve = _circle_with_bump()
        kappa = np.asarray(curve.kappa())
        signed, _grad, hard = smooth_max_curvature_signed_constraint(
            curve, 1.5, 0.05, _JointDofs([curve])
        )
        self.assertAlmostEqual(signed, 0.05 * logsumexp(kappa / 0.05) - 1.5, places=13)
        self.assertEqual(hard, float(np.max(kappa)) - 1.5)

    def test_blocking_does_not_change_the_result(self):
        # Blocks of 7 pairs split rows and columns unevenly and move the
        # running shift many times; the sums are the same up to rounding.
        curves = [_circle(1.0, 0.0, 16), _circle(0.9, 0.3, 12)]
        surface = _fixed_torus(1.0, 0.3)
        owner = _JointDofs(curves)
        kernels = {
            "curve_curve": lambda: smooth_min_curve_curve_signed_constraint(
                curves, 0.4, 0.05, owner
            ),
            "curve_surface": lambda: smooth_min_curve_surface_signed_constraint(
                curves, surface, 0.4, 0.05, owner
            ),
        }
        for name, kernel in kernels.items():
            with self.subTest(kernel=name):
                whole = kernel()
                with mock.patch.object(signed_constraints, "_PAIR_BLOCK", 7):
                    blocked = kernel()
                self.assertEqual(blocked[2], whole[2])
                self.assertAlmostEqual(blocked[0], whole[0], delta=1e-14)
                np.testing.assert_allclose(blocked[1], whole[1], rtol=1e-12, atol=1e-15)

    def test_coincident_samples_give_a_finite_gradient(self):
        # Two unit circles in perpendicular planes share the sample (1, 0, 0):
        # that pair has distance 0, where the smooth distance is flat.
        xy = _circle(1.0, 0.0, 8)
        xz = CurveXYZFourier(8, 1)
        xz.set("xc(1)", 1.0)
        xz.set("zs(1)", 1.0)
        owner = _JointDofs([xy, xz])
        signed, grad, hard = smooth_min_curve_curve_signed_constraint(
            [xy, xz], 0.1, 0.01, owner
        )
        self.assertEqual(hard, 0.1)
        self.assertGreaterEqual(signed, hard)
        self.assertTrue(np.all(np.isfinite(grad)))

    @staticmethod
    def _collision_cases(temperature):
        """Both distance rows at ``temperature``, each with a dofs owner and the
        index of a dof that moves one sample set through exact coincidence
        along z: one of two identical circles, and the torus's outboard
        midplane circle sampled at the surface's toroidal angles (every curve
        sample is a surface sample)."""
        first, second = _circle(1.0, 0.0, 32), _circle(1.0, 0.0, 32)
        pair_owner = _JointDofs([first, second])
        curve = _circle(1.3, 0.0, 32)
        surface = SurfaceRZFourier(
            nfp=1,
            stellsym=True,
            mpol=1,
            ntor=1,
            quadpoints_phi=np.linspace(0.0, 1.0, 32, endpoint=False),
            quadpoints_theta=np.linspace(0.0, 1.0, 8, endpoint=False),
        )
        surface.set("rc(0,0)", 1.0)
        surface.set("rc(1,0)", 0.3)
        surface.set("zs(1,0)", 0.3)
        surface.fix_all()
        surface_owner = _JointDofs([curve])
        return {
            "curve_curve": (
                lambda: smooth_min_curve_curve_signed_constraint(
                    [first, second], 0.1, temperature, pair_owner
                ),
                pair_owner,
                list(pair_owner.dof_names).index(f"{second.name}:zc(0)"),
            ),
            "curve_surface": (
                lambda: smooth_min_curve_surface_signed_constraint(
                    [curve], surface, 0.1, temperature, surface_owner
                ),
                surface_owner,
                list(surface_owner.dof_names).index(f"{curve.name}:zc(0)"),
            ),
        }

    @staticmethod
    def _evaluate_moved(evaluate, owner, index, shift):
        x0 = owner.x.copy()
        moved = x0.copy()
        moved[index] += shift
        owner.x = moved
        try:
            return evaluate()
        finally:
            owner.x = x0

    def test_distance_rows_are_differentiable_through_coincidence(self):
        # Codex R17-01: at -h, 0 and +h the one-sided differences on either
        # side agree with the analytic derivative (the Euclidean pair distance
        # had a cusp there: derivative -1, 0, +1).
        step, offset = 1.0e-7, 1.0e-3
        for name, (evaluate, owner, index) in self._collision_cases(0.01).items():
            self.assertEqual(self._evaluate_moved(evaluate, owner, index, 0.0)[2], 0.1)

            def value_and_derivative(shift):
                signed, grad, _hard = self._evaluate_moved(evaluate, owner, index, shift)
                return signed, grad[index]

            for position in (-offset, 0.0, offset):
                with self.subTest(kernel=name, position=position):
                    value, derivative = value_and_derivative(position)
                    forward = (value_and_derivative(position + step)[0] - value) / step
                    backward = (value - value_and_derivative(position - step)[0]) / step
                    for label, difference in (("forward", forward), ("backward", backward)):
                        self.assertAlmostEqual(
                            difference,
                            derivative,
                            delta=1.0e-4,
                            msg=f"{label} difference {difference:.6g} vs analytic "
                            f"{derivative:.6g} at z offset {position:g}",
                        )

    def test_edge_temperatures_give_finite_rows_at_and_near_contact(self):
        # Codex R18-01 at the domain's temperature edges: values and gradients
        # stay finite at and next to contact, the gradient no larger than the
        # unit direction a pair can give, the row no looser than the hard
        # value. (T = 1e-200 and 1e150, where T^2 underflowed or overflowed,
        # are now rejected: SignedConstraintDomainTests.)
        for temperature in (1.0e-100, 1.0e100):
            for name, (evaluate, owner, index) in self._collision_cases(temperature).items():
                for position in (-1.0e-3, -1.0e-8, 0.0, 1.0e-8, 1.0e-3):
                    with self.subTest(temperature=temperature, kernel=name, position=position):
                        signed, grad, hard = self._evaluate_moved(evaluate, owner, index, position)
                        self.assertTrue(np.isfinite(signed))
                        self.assertTrue(np.all(np.isfinite(grad)), grad)
                        self.assertLessEqual(abs(grad[index]), 1.0 + 1.0e-12)
                        self.assertGreaterEqual(signed, hard)

    def test_memory_stays_bounded_at_a_realistic_size(self):
        # 4 coils of 128 points against a 64 x 64 surface: 2.1 million pairs,
        # whose differences alone would take 50 MB if built at once.
        curves = [_circle(1.0 + 0.05 * k, 0.1 * k, 128) for k in range(4)]
        surface = SurfaceRZFourier(
            nfp=1,
            stellsym=True,
            mpol=1,
            ntor=1,
            quadpoints_phi=np.linspace(0.0, 1.0, 64, endpoint=False),
            quadpoints_theta=np.linspace(0.0, 1.0, 64, endpoint=False),
        )
        surface.set("rc(0,0)", 1.0)
        surface.set("rc(1,0)", 0.3)
        surface.set("zs(1,0)", 0.3)
        surface.fix_all()
        owner = _JointDofs(curves)
        tracemalloc.start()
        try:
            signed, grad, hard = smooth_min_curve_surface_signed_constraint(
                curves, surface, 0.4, 0.005, owner
            )
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 16 * 2**20, f"peak scratch memory {peak} bytes")
        self.assertGreaterEqual(signed, hard)
        self.assertTrue(np.all(np.isfinite(grad)))


def _decimal_soft_min(left, right, temperature, moving, digits=80, offset=0.0):
    """``digits``-digit oracle of ``soft_min_pair_distance`` over every pair of
    the exact binary64 points ``left`` x ``right``: ``(hard, offset - soft,
    derivative)``, the derivative being that of soft when every point of the
    ``moving`` set ("left" or "right") shifts by +1 along z. The smooth
    distance is s = d^2 / (r + T), r = sqrt(d^2 + T^2) (exact, no
    cancellation); ``offset - soft`` is rounded once, as a signed row's
    ``bound - soft``."""
    with localcontext() as context:
        context.prec = digits
        t = Decimal(float(temperature))
        pairs = []
        for p in np.asarray(left, dtype=float):
            for q in np.asarray(right, dtype=float):
                difference = [Decimal(float(a)) - Decimal(float(b)) for a, b in zip(p, q)]
                d = sum(c * c for c in difference).sqrt()
                r = (d * d + t * t).sqrt()
                pairs.append((d, d * d / (r + t), difference[2] / r))
        shift = min(smooth for _d, smooth, _dz in pairs)
        # A weight below e^-10000 is invisible next to the minimum's weight 1.
        weights = [((shift - smooth) / t).exp() if (shift - smooth) / t > -10000 else Decimal(0)
                   for _d, smooth, _dz in pairs]
        total = sum(weights)
        sign = 1 if moving == "left" else -1
        derivative = sign * sum(w * dz for w, (_d, _s, dz) in zip(weights, pairs)) / total
        soft = shift - t * total.ln()
        return (float(min(d for d, _s, _dz in pairs)),
                float(Decimal(float(offset)) - soft) if offset else float(soft),
                float(derivative))


# (z of the moving samples, z of the fixed ones, temperature), all inside the
# enforced domain (T in [1e-100, 1e100], |coordinate| <= 1e100): d ~ T, d >> T
# and contact at an ordinary T; near contact, contact and d = T at T = 1e-100;
# d = T = 1e100; and d = 2e100 against T = 1 (Codex R19-01, R20).
SCALE_CASES = (
    (1.0e-3, 0.0, 1.0e-3),
    (0.2, 0.0, 1.0e-3),
    (0.0, 0.0, 1.0e-3),
    (1.0e-150, 0.0, 1.0e-100),
    (0.0, 0.0, 1.0e-100),
    (1.0e-100, 0.0, 1.0e-100),
    (1.0e100, 0.0, 1.0e100),
    (1.0e100, -1.0e100, 1.0),
)


class SignedConstraintDomainTests(unittest.TestCase):
    """Outside T in [1e-100, 1e100] or |sample coordinate| <= 1e100 (finite),
    every row and the pair helper raise a ValueError naming the bound and the
    value, instead of returning a row whose intermediates overflowed or
    underflowed (Codex R18-R20)."""

    def test_the_helper_rejects_out_of_domain_temperatures_and_points(self):
        origin = np.zeros((1, 3))
        cases = {
            # Codex R19-01: d = 1e-170 at T = 1e-200.
            "T = 1e-200": ([np.array([[0.0, 0.0, 1.0e-170]]), origin], 1.0e-200, r"1e-100.*1e-200"),
            "T = 1e150": ([np.array([[0.0, 0.0, 1.0]]), origin], 1.0e150, r"1e\+100.*1e\+150"),
            # Codex R19-01: d = 1e200.
            "d = 1e200": ([np.array([[0.0, 0.0, 1.0e200]]), origin], 1.0, r"1e\+100.*1e\+200"),
            "NaN point": ([np.array([[0.0, 0.0, np.nan]]), origin], 1.0, r"finite.*nan"),
            # Codex R20-01: one pair at d = T = 1.5e308.
            "R20-01": ([np.array([[1.5e308, 0.0, 0.0]]), origin], 1.5e308, r"temperature.*1\.5e\+308"),
            # Codex R20-02: eight pairs at d = T = 1e308.
            "R20-02": ([np.array([[1.0e308, 0.0, 0.0]]), np.zeros((8, 3))], 1.0e308,
                       r"temperature.*1e\+308"),
            "R20-02 points": ([np.array([[1.0e308, 0.0, 0.0]]), np.zeros((8, 3))], 1.0,
                              r"coordinates.*1e\+308"),
        }
        for label, (point_sets, temperature, message) in cases.items():
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, message):
                    signed_constraints.soft_min_pair_distance(point_sets, [(0, 1)], temperature)

    def test_the_rows_reject_out_of_domain_samples(self):
        far = _circle(1.0, 1.5e308, 16)
        near = _circle(1.0, 0.0, 16)
        surface = _fixed_torus(1.0, 0.3)
        cases = {
            # Codex R20-02's public row: separation 1.5e308 at T = 3e307.
            "curve_curve R20-02": (lambda: smooth_min_curve_curve_signed_constraint(
                [near, far], 0.0, 3.0e307, _JointDofs([near, far])), r"1e\+100.*3e\+307"),
            "curve_curve": (lambda: smooth_min_curve_curve_signed_constraint(
                [near, far], 0.1, 1.0e-3, _JointDofs([near, far])), r"1e\+100.*1\.5e\+308"),
            "curve_surface": (lambda: smooth_min_curve_surface_signed_constraint(
                [far], surface, 0.1, 1.0e-3, _JointDofs([far])), r"1e\+100.*1\.5e\+308"),
            "curvature": (lambda: smooth_max_curvature_signed_constraint(
                far, 1.5, 0.05, _JointDofs([far])), r"1e\+100.*1\.5e\+308"),
        }
        for label, (row, message) in cases.items():
            with self.subTest(row=label):
                with self.assertRaisesRegex(ValueError, message):
                    row()


EPS = float(np.finfo(float).eps)


class AccuracyContractTests(unittest.TestCase):
    """The rows' accuracy contract (module docstring), checked against a
    250-digit oracle on Codex's round-21 cancellation cases: the value has
    absolute error <= 64 eps x scale, scale = max(bound, the largest sampled
    distance, T log N), and the gradient <= 64 eps x scale / T (the
    log-sum-exp weights depend on s / T). A result much smaller than its
    scale, e.g. bound - soft at 1e100, is not resolved (Codex R21-01)."""

    def assert_within_contract(self, actual, expected, scale, label):
        self.assertTrue(np.isfinite(actual), f"{label}: {actual!r}")
        self.assertLessEqual(abs(actual - expected), 64.0 * EPS * scale,
                             f"{label}: {actual!r} vs oracle {expected!r}, scale {scale:.3g}")

    def assert_derivative_resolved(self, actual, expected, label):
        """Relative error <= 64 eps against the oracle. The distance rows'
        contract allowance, 64 eps x scale / T, is about 1.4e86 at scale 1e100
        and T = 1, which no wrong sign or a zero would exceed. There every
        sampled pair is effectively tied (the binary64 distances are identical,
        the geometric differences tiny), so the log-sum-exp weights may be
        uniform; but every pair's unit-vector z component is the same +-1, and
        a weighted average of identical values is that value whatever the
        weights, so the derivative is resolved to a few ulp of its O(1) size
        even though the value is not."""
        self.assertNotEqual(expected, 0.0, f"{label}: the oracle derivative must be nonzero")
        self.assertLessEqual(abs(actual - expected), 64.0 * EPS * abs(expected),
                             f"{label}: {actual!r} vs oracle {expected!r}")

    def test_the_helper_meets_the_contract_under_cancellation(self):
        left, right, temperature = np.array([[1.366289638048277e99, 0.0, 0.0]]), np.zeros((2, 3)), 1.0e99
        hard, soft, gradients = signed_constraints.soft_min_pair_distance(
            [left, right], [(0, 1)], temperature)
        # The oracle's derivative is along z; this pair lies along x, so
        # rotate it: the same pair along z.
        oracle_hard, oracle_soft, _dz = _decimal_soft_min(left, right, temperature, "left", 250)
        _h, _s, oracle_derivative = _decimal_soft_min(
            left[:, ::-1], right, temperature, "left", 250)
        scale = max(oracle_hard, temperature * np.log(2.0))
        self.assert_within_contract(hard, oracle_hard, scale, "hard")
        self.assert_within_contract(soft, oracle_soft, scale, "soft")
        self.assert_within_contract(gradients[0][0, 0], oracle_derivative, scale / temperature,
                                    "gradient")

    def test_the_distance_rows_meet_the_contract_under_cancellation(self):
        # Codex R21-01: circles 1e100 apart with bound 1e100 and T = 1; the
        # row is 6.5 at 250 digits and 0 in binary64, within 64 eps x 1e100.
        bound, temperature = 1.0e100, 1.0
        first, second = _circle(1.0, 0.0, 16), _circle(1.0, 1.0e100, 16)
        owner = _JointDofs([first, second])
        signed, grad, _hard = smooth_min_curve_curve_signed_constraint(
            [first, second], bound, temperature, owner)
        oracle_hard, oracle_signed, oracle_derivative = _decimal_soft_min(
            first.gamma(), second.gamma(), temperature, "right", 250, offset=bound)
        largest = float(np.max(np.linalg.norm(
            first.gamma()[:, None] - second.gamma()[None], axis=2)))
        scale = max(bound, largest, temperature * np.log(256.0))
        index = list(owner.dof_names).index(f"{second.name}:zc(0)")
        self.assert_within_contract(signed, oracle_signed, scale, "curve_curve signed")
        self.assert_within_contract(grad[index], -oracle_derivative, scale / temperature,
                                    "curve_curve gradient")
        self.assert_derivative_resolved(grad[index], -oracle_derivative, "curve_curve gradient")

        curve, surface = _circle(1.3, 1.0e100, 16), _fixed_torus(1.0, 0.3)
        surface_owner = _JointDofs([curve])
        signed, grad, _hard = smooth_min_curve_surface_signed_constraint(
            [curve], surface, bound, temperature, surface_owner)
        points = surface.gamma().reshape((-1, 3))
        oracle_hard, oracle_signed, oracle_derivative = _decimal_soft_min(
            curve.gamma(), points, temperature, "left", 250, offset=bound)
        largest = float(np.max(np.linalg.norm(curve.gamma()[:, None] - points[None], axis=2)))
        scale = max(bound, largest, temperature * np.log(16.0 * len(points)))
        index = list(surface_owner.dof_names).index(f"{curve.name}:zc(0)")
        self.assert_within_contract(signed, oracle_signed, scale, "curve_surface signed")
        self.assert_within_contract(grad[index], -oracle_derivative, scale / temperature,
                                    "curve_surface gradient")
        self.assert_derivative_resolved(grad[index], -oracle_derivative, "curve_surface gradient")


class CurvatureBackendTests(unittest.TestCase):
    """The curvature row is the soft maximum of simsopt's kappa: its accuracy
    is simsopt's, and a nonfinite kappa or kappa derivative raises instead of
    reaching the optimizer (Codex R21-02)."""

    @staticmethod
    def _small_circle(radius):
        curve = CurveXYZFourier(32, 1)
        curve.set("xc(1)", radius)
        curve.set("ys(1)", radius)
        return curve

    def test_a_nonfinite_kappa_derivative_raises_naming_the_curve(self):
        # simsopt's kappa is 0 and its derivative nonfinite at radius 1e-80.
        curve = self._small_circle(1.0e-80)
        with self.assertRaisesRegex(ValueError, f"nonfinite.*{curve.name}"):
            smooth_max_curvature_signed_constraint(curve, 0.0, 1.0e-100, _JointDofs([curve]))

    def test_radius_1e_minus_50_is_still_correct(self):
        curve = self._small_circle(1.0e-50)
        signed, grad, hard = smooth_max_curvature_signed_constraint(
            curve, 0.0, 1.0e-100, _JointDofs([curve]))
        self.assertAlmostEqual(hard / 1.0e50, 1.0, places=12)
        self.assertAlmostEqual(signed / 1.0e50, 1.0, places=12)
        self.assertTrue(np.all(np.isfinite(grad)))


class NoPairDomainTests(unittest.TestCase):
    """A row with no pair still validates every supplied point set and T
    (Codex R21-03)."""

    def test_a_single_out_of_domain_curve_raises(self):
        curve = _circle(1.0e200, 0.0, 16)
        with self.assertRaisesRegex(ValueError, r"1e\+100.*1e\+200"):
            smooth_min_curve_curve_signed_constraint([curve], 0.1, 0.01, _JointDofs([curve]))

    def test_an_out_of_domain_surface_without_curves_raises(self):
        surface = _fixed_torus(1.0e200, 0.3)
        with self.assertRaisesRegex(ValueError, r"1e\+100.*1e\+200"):
            smooth_min_curve_surface_signed_constraint([], surface, 0.1, 0.01, _JointDofs([surface]))

    def test_no_pair_rows_still_check_the_temperature(self):
        curve = _circle(1.0, 0.0, 16)
        with self.assertRaisesRegex(ValueError, "temperature"):
            smooth_min_curve_curve_signed_constraint([curve], 0.1, 1.0e-200, _JointDofs([curve]))


class ScaleSafePairDistanceTests(unittest.TestCase):
    """Hard and smooth distances and their derivatives match an 80-digit
    oracle wherever the true values are representable (Codex R19-01: squaring
    the differences sent d = 1e-170 to 0, with gradients near 1e30)."""

    def assert_close(self, actual, expected, label):
        self.assertTrue(np.isfinite(actual), f"{label}: {actual!r} is not finite")
        self.assertLessEqual(
            abs(actual - expected),
            1.0e-12 * abs(expected) + 1.0e-300,
            f"{label}: {actual!r} != oracle {expected!r}",
        )

    def test_one_pair_matches_the_oracle(self):
        cases = [(np.array([[0.0, 0.0, moving]]), np.array([[0.0, 0.0, fixed]]), temperature)
                 for moving, fixed, temperature in SCALE_CASES]
        # The domain's largest pair: opposite corners of the 1e100 cube, d = 3.46e100.
        cases.append((np.full((1, 3), 1.0e100), np.full((1, 3), -1.0e100), 1.0))
        for left, right, temperature in cases:
            with self.subTest(left=left[0].tolist(), right=right[0].tolist(), temperature=temperature):
                hard, soft, gradients = signed_constraints.soft_min_pair_distance(
                    [left, right], [(0, 1)], temperature
                )
                oracle_hard, oracle_soft, oracle_derivative = _decimal_soft_min(
                    left, right, temperature, "left"
                )
                self.assert_close(hard, oracle_hard, "hard")
                self.assert_close(soft, oracle_soft, "soft")
                self.assert_close(gradients[0][0, 2], oracle_derivative, "left gradient")
                self.assert_close(gradients[1][0, 2], -oracle_derivative, "right gradient")

    def test_public_rows_match_the_oracle(self):
        # Codex's public probe: circles offset along z, and a circle over the
        # torus's outboard midplane samples.
        for moving, fixed, temperature in SCALE_CASES:
            distance = moving - fixed
            minimum_distance = 2.0 * distance if distance > 0 else 0.1
            first, second = _circle(1.0, fixed, 16), _circle(1.0, moving, 16)
            pair_owner = _JointDofs([first, second])
            signed, grad, hard = smooth_min_curve_curve_signed_constraint(
                [first, second], minimum_distance, temperature, pair_owner
            )
            oracle_hard, oracle_soft, oracle_derivative = _decimal_soft_min(
                first.gamma(), second.gamma(), temperature, "right"
            )
            index = list(pair_owner.dof_names).index(f"{second.name}:zc(0)")
            with self.subTest(row="curve_curve", distance=distance, temperature=temperature):
                self.assert_close(hard, minimum_distance - oracle_hard, "hard")
                self.assert_close(signed, minimum_distance - oracle_soft, "signed")
                self.assert_close(grad[index], -oracle_derivative, "z derivative")

            curve = _circle(1.3, moving, 16)
            surface = SurfaceRZFourier(
                nfp=1,
                stellsym=True,
                mpol=1,
                ntor=1,
                quadpoints_phi=np.linspace(0.0, 1.0, 16, endpoint=False),
                quadpoints_theta=np.linspace(0.0, 1.0, 4, endpoint=False),
            )
            surface.set("rc(0,0)", 1.0)
            surface.set("rc(1,0)", 0.3)
            surface.set("zs(1,0)", 0.3)
            surface.fix_all()
            surface_owner = _JointDofs([curve])
            signed, grad, hard = smooth_min_curve_surface_signed_constraint(
                [curve], surface, minimum_distance, temperature, surface_owner
            )
            oracle_hard, oracle_soft, oracle_derivative = _decimal_soft_min(
                curve.gamma(), surface.gamma().reshape((-1, 3)), temperature, "left"
            )
            index = list(surface_owner.dof_names).index(f"{curve.name}:zc(0)")
            with self.subTest(row="curve_surface", distance=distance, temperature=temperature):
                self.assert_close(hard, minimum_distance - oracle_hard, "hard")
                self.assert_close(signed, minimum_distance - oracle_soft, "signed")
                self.assert_close(grad[index], -oracle_derivative, "z derivative")


class SampledGeometryTests(unittest.TestCase):
    def test_the_hard_value_is_the_extremum_over_the_samples_only(self):
        # Codex R16-05: a thin rotated ellipse (semi-axes 1 and 0.01) sampled
        # at 30 points is feasible for a curvature bound of 15, while 30,000
        # samples of the same coefficients reach a curvature of 1e4.
        phase = np.pi / 30
        curve = CurveXYZFourier(30, 2)
        curve.set("xc(1)", np.cos(phase))
        curve.set("xs(1)", -np.sin(phase))
        curve.set("yc(1)", 0.01 * np.sin(phase))
        curve.set("ys(1)", 0.01 * np.cos(phase))
        dense = CurveXYZFourier(30000, 2)
        dense.x = curve.x
        signed, _grad, hard = smooth_max_curvature_signed_constraint(
            curve, 15.0, 0.05, _JointDofs([curve])
        )
        self.assertEqual(hard, float(np.max(curve.kappa())) - 15.0)
        self.assertLess(signed, 0.0)
        self.assertGreater(float(np.max(dense.kappa())), 1.0e3)

    def test_curve_surface_constraint_sees_a_fixed_coefficient_change(self):
        # A circle of radius 2.1 in the z = 0 plane touches the outboard
        # midplane of the torus (R0 = 2, a = 0.1) and clears the R0 = 1 one.
        surface = _torus(1.0, 0.1)
        surface.fix_all()
        curve = _circle(2.1, 0.0, quadpoint_count=128)
        objective = CurveCurveDistance([curve], 0.1)
        smooth_min_curve_surface_signed_constraint([curve], surface, 0.1, 1e-3, objective)

        surface.set("rc(0,0)", 2.0)
        cached = smooth_min_curve_surface_signed_constraint(
            [curve], surface, 0.1, 1e-3, objective
        )
        fresh = smooth_min_curve_surface_signed_constraint(
            [curve], _fixed_torus(2.0, 0.1), 0.1, 1e-3, objective
        )

        self.assertEqual(cached[2], fresh[2])
        self.assertEqual(cached[0], fresh[0])


class PairWeightTests(unittest.TestCase):
    def test_uniform_weights_shift_the_value_and_keep_the_gradient(self):
        rng = np.random.default_rng(41)
        left = rng.uniform(-1.0, 1.0, (9, 3))
        right = rng.uniform(-1.0, 1.0, (7, 3)) + np.array([0.4, 0.0, 0.0])
        points = [left, right]
        pairs = [(0, 1)]
        temperature = 0.05
        hard, soft, gradients = signed_constraints._dense_pair_distance(
            points, pairs, temperature
        )
        weighted_hard, weighted_soft, weighted_gradients = (
            signed_constraints.soft_min_pair_distance(
                points, pairs, temperature, pair_weights=[3.0]
            )
        )
        self.assertEqual(weighted_hard, hard)
        self.assertAlmostEqual(
            weighted_soft, soft - temperature * np.log(3.0), places=15
        )
        for expected, actual in zip(gradients, weighted_gradients):
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-16)

    def test_nonuniform_weights_match_duplicated_point_sets(self):
        rng = np.random.default_rng(42)
        left = rng.uniform(-1.0, 1.0, (8, 3))
        first = rng.uniform(-1.0, 1.0, (6, 3)) + np.array([0.3, 0.0, 0.0])
        second = rng.uniform(-1.0, 1.0, (5, 3)) + np.array([0.0, 0.5, 0.0])
        temperature = 0.05
        hard, soft, gradients = signed_constraints.soft_min_pair_distance(
            [left, first, second],
            [(0, 1), (0, 2)],
            temperature,
            pair_weights=[2.0, 1.0],
        )
        reference_hard, reference_soft, reference_gradients = (
            signed_constraints._dense_pair_distance(
                [left, first, first.copy(), second],
                [(0, 1), (0, 2), (0, 3)],
                temperature,
            )
        )
        self.assertEqual(hard, reference_hard)
        self.assertAlmostEqual(soft, reference_soft, places=14)
        np.testing.assert_allclose(gradients[0], reference_gradients[0],
                                   rtol=1e-14, atol=1e-16)
        np.testing.assert_allclose(
            gradients[1],
            reference_gradients[1] + reference_gradients[2],
            rtol=1e-14,
            atol=1e-16,
        )
        np.testing.assert_allclose(gradients[2], reference_gradients[3],
                                   rtol=1e-14, atol=1e-16)

    def test_sparse_weighted_row_matches_the_dense_reference(self):
        rng = np.random.default_rng(43)
        left = rng.uniform(-1.0, 1.0, (24, 3))
        right = rng.uniform(-1.0, 1.0, (24, 3)) + np.array([2.0, 0.0, 0.0])
        points = [left, right]
        weights = [2.0, 0.5]
        # Two set pairs (the second with the sets swapped) exercise weighted
        # sparse accumulation into both sets.
        set_pairs = [(0, 1), (1, 0)]
        temperature = 0.005
        expected = signed_constraints._dense_pair_distance(
            points, set_pairs, temperature, weights
        )
        with mock.patch.object(signed_constraints, "_SPARSE_PAIR_BLOCK", 64):
            actual = signed_constraints.soft_min_pair_distance(
                points, set_pairs, temperature, pair_weights=weights
            )
        self.assertEqual(actual[0], expected[0])
        self.assertAlmostEqual(actual[1], expected[1], places=14)
        for expected_gradient, actual_gradient in zip(expected[2], actual[2]):
            np.testing.assert_allclose(
                actual_gradient, expected_gradient, rtol=1e-13, atol=1e-15
            )

    def test_invalid_pair_weights_are_rejected(self):
        points = [np.zeros((2, 3)), np.ones((2, 3))]
        for weights in ([], [1.0, 1.0], [[1.0]], 1.0, [0.0], [-1.0], [np.nan], [np.inf]):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "pair_weights"):
                    signed_constraints.soft_min_pair_distance(
                        points, [(0, 1)], 0.01, pair_weights=weights
                    )


def _symmetry_fixture():
    def base_curve(radius, z, phase):
        curve = CurveXYZFourier(24, 2)
        curve.set("xc(0)", radius * np.cos(phase))
        curve.set("yc(0)", radius * np.sin(phase))
        curve.set("xc(1)", 0.35 * np.cos(phase))
        curve.set("yc(1)", 0.35 * np.sin(phase))
        curve.set("xs(1)", 0.12)
        curve.set("ys(1)", -0.08)
        curve.set("zc(0)", z)
        curve.set("zc(1)", 0.03)
        return curve

    bases = [base_curve(1.1, 0.0, 0.3), base_curve(0.9, 0.4, 1.0)]
    images = []
    for period in range(2):
        angle = np.pi * period
        flips = (False, True)
        for flip in flips:
            for base in bases:
                if period == 0 and not flip:
                    continue
                images.append(RotatedCurve(base, angle, flip))
    return bases, bases + images


class SymmetryPruningTests(unittest.TestCase):
    def test_reduced_pairs_match_every_pair_to_machine_precision(self):
        bases, curves = _symmetry_fixture()
        self.assertEqual(len(curves), 4 * len(bases))
        owner = _JointDofs(curves)
        full = smooth_min_curve_curve_signed_constraint(
            curves, 0.4, 0.01, owner
        )
        reduced = smooth_min_curve_curve_signed_constraint(
            curves, 0.4, 0.01, owner, num_basecurves=len(bases)
        )
        self.assertLessEqual(abs(full[2] - reduced[2]), 1e-14)
        self.assertLessEqual(abs(full[0] - reduced[0]), 1e-14)
        np.testing.assert_allclose(reduced[1], full[1], rtol=1e-13, atol=1e-14)

    def test_one_copy_falls_through_to_all_pairs(self):
        curves = [_circle(1.0, 0.0), _circle(0.9, 0.3)]
        owner = _JointDofs(curves)
        full = smooth_min_curve_curve_signed_constraint(
            curves, 0.4, 0.01, owner
        )
        explicit = smooth_min_curve_curve_signed_constraint(
            curves, 0.4, 0.01, owner, num_basecurves=2
        )
        self.assertEqual(explicit[0], full[0])
        self.assertEqual(explicit[2], full[2])
        np.testing.assert_array_equal(explicit[1], full[1])

    def test_invalid_num_basecurves_is_rejected(self):
        _bases, curves = _symmetry_fixture()
        owner = _JointDofs(curves)
        for value in (0, 3, -1, len(curves) + 1, True, 2.5, 2.0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "num_basecurves"):
                    smooth_min_curve_curve_signed_constraint(
                        curves, 0.4, 0.01, owner, num_basecurves=value
                    )


class DistanceKernelTelemetryTests(unittest.TestCase):
    def test_small_uniform_weight_preserves_sparse_soft_min_and_gradient(self):
        theta = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
        left = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
        right = left + [0.0, 0.0, 4.0]
        temperature = 0.0001
        weight = 1e-6
        expected = signed_constraints._dense_pair_distance(
            [left, right], [(0, 1)], temperature
        )
        signed_constraints.reset_distance_kernel_stats()
        hard, soft, gradients = signed_constraints.soft_min_pair_distance(
            [left, right], [(0, 1)], temperature, pair_weights=[weight]
        )
        self.assertEqual(signed_constraints.distance_kernel_stats(), {"sparse": 1, "dense": 0})
        self.assertEqual(hard, expected[0])
        self.assertGreater(soft, hard)
        self.assertAlmostEqual(soft, expected[1] - temperature * np.log(weight), places=14)
        np.testing.assert_allclose(gradients, expected[2], rtol=0.0, atol=1e-14)

    def test_the_sparse_tree_fires_on_the_qa_stage_two_geometry(self):
        qa_input = Path(signed_constraints.__file__).parent / "data" / "input.LandremanPaul2021_QA"
        surface = SurfaceRZFourier.from_vmec_input(
            qa_input, range="half period", nphi=32, ntheta=32
        )
        bases = create_equally_spaced_curves(
            4, surface.nfp, stellsym=True, R0=1.0, R1=0.5, order=5
        )
        currents = [Current(1e5) for _ in bases]
        curves = [
            coil.curve for coil in coils_via_symmetries(bases, currents, surface.nfp, True)
        ]
        owner = _JointDofs(curves)
        signed_constraints.reset_distance_kernel_stats()
        reduced = smooth_min_curve_curve_signed_constraint(
            curves, 0.1, 0.005, owner, num_basecurves=len(bases)
        )
        smooth_min_curve_surface_signed_constraint(curves, surface, 0.3, 0.005, owner)
        self.assertEqual(signed_constraints.distance_kernel_stats(), {"sparse": 2, "dense": 0})
        full = smooth_min_curve_curve_signed_constraint(curves, 0.1, 0.005, owner)
        self.assertAlmostEqual(reduced[0], full[0], delta=1e-14)
        self.assertAlmostEqual(reduced[2], full[2], delta=1e-14)
        np.testing.assert_allclose(reduced[1], full[1], rtol=0.0, atol=1e-14)

    def test_the_dense_reference_fires_on_coincident_curves(self):
        theta = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
        circle = np.stack(
            [np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1
        )
        signed_constraints.reset_distance_kernel_stats()
        signed_constraints.soft_min_pair_distance(
            [circle, circle.copy()], [(0, 1)], 0.005
        )
        stats = signed_constraints.distance_kernel_stats()
        self.assertEqual(stats["sparse"], 0)
        self.assertGreater(stats["dense"], 0, stats)

    def test_extreme_pair_weights_stay_finite_without_overflow(self):
        # R8-F02: large finite pair_weights must be normalized in log space.
        pts = [
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        ]
        hard_min, soft_min, grads = signed_constraints.soft_min_pair_distance(
            pts, [(0, 1)], temperature=0.1, pair_weights=[1.0e308]
        )
        expected_unweighted = np.hypot(1.0, 0.1) - 0.1 - 0.1 * np.log(4.0)
        self.assertAlmostEqual(hard_min, 1.0, places=12)
        self.assertTrue(np.isfinite(soft_min))
        self.assertAlmostEqual(
            soft_min, expected_unweighted - 0.1 * np.log(1.0e308), places=10
        )
        for grad in grads:
            self.assertTrue(np.all(np.isfinite(grad)))

    def test_sparse_partial_underflow_pair_weights_fall_back_to_dense(self):
        # R10-F02: subnormal sparse weights must fall back to dense.
        p0 = np.zeros((256, 3))
        p1 = np.tile([6.0, 0.0, 0.0], (256, 1))
        p1[0] = [0.06, 0.08, 0.0]
        p2 = np.tile([9.0, 0.0, 0.0], (256, 1))
        hard_min, soft_min, grads = signed_constraints.soft_min_pair_distance(
            [p0, p1, p2], [(0, 1), (0, 2)], 0.001, pair_weights=[1e-300, 1e23]
        )
        self.assertAlmostEqual(hard_min, 0.1, places=12)
        self.assertAlmostEqual(soft_min, 0.7842353503287405, places=10)
        np.testing.assert_allclose(
            grads[1][0], [0.599970, 0.799960, 0.0], atol=1e-5, rtol=0.0
        )

    def test_sparse_underflowing_pair_weights_fall_back_to_dense(self):
        # R9-F02: extreme dynamic range in pair_weights must fall back to dense
        # when retained sparse weights underflow to zero.
        p0 = np.zeros((256, 3))
        p1 = np.tile([6.0, 0.0, 0.0], (256, 1))
        p1[0] = [0.1, 0.0, 0.0]
        p2 = np.tile([9.0, 0.0, 0.0], (256, 1))
        hard_min, soft_min, grads = signed_constraints.soft_min_pair_distance(
            [p0, p1, p2], [(0, 1), (0, 2)], 0.001, pair_weights=[1e-300, 1e300]
        )
        self.assertAlmostEqual(hard_min, 0.1, places=12)
        self.assertTrue(np.isfinite(soft_min))
        self.assertAlmostEqual(soft_min, 0.7842353503287404, places=10)
        for grad in grads:
            self.assertTrue(np.all(np.isfinite(grad)))

    def test_dense_pair_weights_preserve_gradient_multiplicities_at_tiny_temperature(self):
        # R17-F02: adding T * log(w) to distances before subtracting m_min rounds
        # away pair_weights at small supported temperatures like T=1e-20.
        points = [
            np.array([[0.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0]]),
            np.array([[0.0, 1.0, 0.0]]),
        ]
        hard_min, soft_min, grads = signed_constraints.soft_min_pair_distance(
            points, [(0, 1), (0, 2)], 1e-20, pair_weights=[2.0, 1.0]
        )
        self.assertAlmostEqual(hard_min, 1.0, places=12)
        self.assertAlmostEqual(soft_min, 1.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(grads[1])), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(grads[2])), 1.0 / 3.0, places=12)

    def test_sparse_dynamic_range_and_cancellation_match_dense(self):
        # S1 & S3: sparse path must re-reference (shift_dist, shift_log_w) per
        # tile just like the dense path so extreme weights and small T match.
        p0 = np.zeros((256, 3))
        p1 = np.tile([2.0, 0.0, 0.0], (256, 1))
        p1[0] = [0.06, 0.08, 0.0]
        p2 = np.tile([9.0, 0.0, 0.0], (256, 1))
        h_s, s_s, g_s = signed_constraints.soft_min_pair_distance(
            [p0, p1, p2], [(0, 1), (0, 2)], 0.001, pair_weights=[1e-300, 1e300]
        )
        h_d, s_d, g_d = signed_constraints._dense_pair_distance(
            [p0, p1, p2], [(0, 1), (0, 2)], 0.001, [1e-300, 1e300]
        )
        self.assertAlmostEqual(h_s, h_d, places=12)
        self.assertAlmostEqual(s_s, s_d, places=10)
        for gs, gd in zip(g_s, g_d):
            np.testing.assert_allclose(gs, gd, rtol=1e-10, atol=1e-12)

        q0 = np.zeros((256, 3))
        q1 = np.tile([5.0, 0.0, 0.0], (256, 1))
        q1[0] = [1.0, 0.0, 0.0]
        q2 = np.tile([6.0, 0.0, 0.0], (256, 1))
        q2[0] = [0.0, 1.0, 0.0]
        h2_s, s2_s, g2_s = signed_constraints.soft_min_pair_distance(
            [q0, q1, q2], [(0, 1), (0, 2)], 1e-20, pair_weights=[2.0, 1.0]
        )
        self.assertAlmostEqual(h2_s, 1.0, places=12)
        self.assertAlmostEqual(s2_s, 1.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(g2_s[1][0])), 2.0 / 3.0, places=12)
        self.assertAlmostEqual(float(np.linalg.norm(g2_s[2][0])), 1.0 / 3.0, places=12)

    def test_domain_and_generator_validations(self):
        # S2, S4, S5: empty/bad-shape inputs, non-finite/bool scalars, malformed
        # kappa, and generator curve iterables.
        p = np.zeros((4, 3))
        for bad_args in (
            ([np.empty((0, 3)), p], [(0, 1)], 0.1, None),
            ([np.zeros((4, 2)), p], [(0, 1)], 0.1, None),
            ([p, p], [], 0.1, None),
            ([p, p], [(0, 5)], 0.1, None),
            ([p, p], [(0, 1)], True, None),
            ([p, p], [(0, 1)], 0.1, [True]),
        ):
            with self.assertRaises(ValueError):
                signed_constraints.soft_min_pair_distance(
                    bad_args[0], bad_args[1], bad_args[2], pair_weights=bad_args[3]
                )

        c1, c2 = _circle(1.0, 0.0, 16), _circle(1.0, 0.5, 16)
        surface = _fixed_torus(1.0, 0.3)
        owner = _JointDofs([c1, c2])
        for bad_bound in (np.nan, np.inf, True, 1.0 + 0.0j):
            with self.assertRaises(ValueError):
                smooth_max_curvature_signed_constraint(c1, bad_bound, 0.05, _JointDofs([c1]))
            with self.assertRaises(ValueError):
                smooth_min_curve_curve_signed_constraint([c1, c2], bad_bound, 0.05, owner)
            with self.assertRaises(ValueError):
                smooth_min_curve_surface_signed_constraint([c1], surface, bad_bound, 0.05, _JointDofs([c1]))

        class _BadKappaCurve:
            name = "bad_kappa"
            def gamma(self):
                return np.zeros((4, 3))
            def kappa(self):
                return np.zeros((2, 2))
            def dkappa_by_dcoeff_vjp(self, v):
                return lambda _o: np.zeros(1)

        with self.assertRaises(ValueError):
            smooth_max_curvature_signed_constraint(_BadKappaCurve(), 1.0, 0.05, _JointDofs([c1]))

        # S5: one-shot generators must work identically to lists.
        expected_cc = smooth_min_curve_curve_signed_constraint([c1, c2], 0.1, 0.05, owner)
        actual_cc = smooth_min_curve_curve_signed_constraint((c for c in (c1, c2)), 0.1, 0.05, owner)
        self.assertAlmostEqual(actual_cc[0], expected_cc[0], places=14)
        np.testing.assert_allclose(actual_cc[1], expected_cc[1], atol=1e-14)
        self.assertAlmostEqual(actual_cc[2], expected_cc[2], places=14)

        owner_cs = _JointDofs([c1])
        expected_cs = smooth_min_curve_surface_signed_constraint([c1], surface, 0.1, 0.05, owner_cs)
        actual_cs = smooth_min_curve_surface_signed_constraint((c for c in (c1,)), surface, 0.1, 0.05, owner_cs)
        self.assertAlmostEqual(actual_cs[0], expected_cs[0], places=14)
        np.testing.assert_allclose(actual_cs[1], expected_cs[1], atol=1e-14)
        self.assertAlmostEqual(actual_cs[2], expected_cs[2], places=14)

        # Unordered sets/mappings and mixed boolean arrays must be rejected.
        pts = [
            np.array([[0.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0]]),
            np.array([[2.0, 0.0, 0.0]]),
        ]
        with self.assertRaises(ValueError):
            signed_constraints.soft_min_pair_distance(
                pts, {(0, 1), (0, 2)}, 0.01, pair_weights=[1.0, 100.0]
            )
        with self.assertRaises(ValueError):
            signed_constraints.soft_min_pair_distance(
                pts, {(0, 1): "bad"}, 0.01
            )
        with self.assertRaises(ValueError):
            signed_constraints.soft_min_pair_distance(
                pts, [{0, 1}], 0.01
            )
        with self.assertRaises(ValueError):
            signed_constraints.soft_min_pair_distance(
                {0: pts[0]}, [(0, 0)], 0.01
            )
        with self.assertRaises(ValueError):
            signed_constraints.soft_min_pair_distance(
                [[[True, 0.0, 0.0]], pts[1]], [(0, 1)], 0.01
            )
        with self.assertRaises(ValueError):
            signed_constraints.soft_min_pair_distance(
                pts, [(0, 1), (0, 2)], 0.01, pair_weights=[True, 1.0]
            )
        with self.assertRaises(ValueError):
            smooth_min_curve_curve_signed_constraint({c1, c2}, 0.1, 0.05, owner)
        with self.assertRaises(ValueError):
            smooth_min_curve_surface_signed_constraint({c1}, surface, 0.1, 0.05, owner_cs)


class SignedConstraintsImportBoundaryTests(unittest.TestCase):
    def test_the_rows_import_nothing_from_the_solver(self):
        # The geometry rows depend on geometry and numerical primitives.
        # Keep the allowlist specific enough to catch a solver dependency.
        tree = ast.parse(Path(signed_constraints.__file__).read_text(encoding="utf-8"))
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "signed_constraints imports a solver module")
                modules.add(node.module)
        self.assertEqual(
            modules,
            {"numbers", "threading", "typing", "numpy", "scipy.spatial", "simsopt._core.derivative"},
        )


if __name__ == "__main__":
    unittest.main()
