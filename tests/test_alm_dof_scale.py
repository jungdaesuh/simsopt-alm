"""The inner attempts' scaled coordinates and the trust-radius ceiling.

With a ``dof_scale`` an L-BFGS-B attempt iterates in ``y = (x - origin) /
scale``, a box of absolute half-width ``radius * dof_scale_i`` and a first step
sized to span it; trust growth measures the step in the same scaled units. The
helpers are private, so these tests import them directly.

The loop-level case runs through the public ``minimize_alm`` without a
``dof_scale``: it checks that ``trust_radius_max`` caps the growth the solver
already performs, and that passing ``None`` changes nothing.
"""

import dataclasses
import unittest

import numpy as np

from simsopt_alm import (
    ALMPhysics,
    ALMSettings,
    augmented_inequality_objective,
    cached_alm_evaluator,
    minimize_alm,
)
from simsopt_alm._src.inner.attempts import (
    _InnerCoordinates,
    _build_box_bounds,
    _checked_dof_scale,
    _held_by_bounds,
    _trust_step_extent,
)
from simsopt_alm.history import ALMHistoryRecorder

TARGET = np.array([3.0, -2.0, 0.5])
CURVATURE = np.array([1.0, 100.0, 1.0e4])


def _quadratic(x):
    delta = np.asarray(x, dtype=float) - TARGET
    return 0.5 * float(np.sum(CURVATURE * delta**2)), CURVATURE * delta


def _linear(gradient):
    return lambda x: (float(np.dot(gradient, x)), np.asarray(gradient, dtype=float))


class AlmDofScaleFiniteDifferenceTests(unittest.TestCase):
    def test_scaled_gradient_matches_central_differences(self):
        origin = np.array([0.3, -0.7, 1.1])
        scale = np.array([2.0, 1.0e-3, 5.0e-5])
        y = np.array([0.4, -3.0, 25.0])
        scaled_objective = _InnerCoordinates(origin=origin, scale=scale).objective(
            _quadratic
        )
        _total, scaled_gradient = scaled_objective(y)
        scaled_gradient = np.asarray(scaled_gradient, dtype=float)

        # Measured max relative errors at steps 0.1, 0.01 and 0.001 are
        # 7.1e-12, 1.9e-10 and 1.4e-9: round-off grows as 1 / step, as the
        # quadratic's central difference is otherwise exact. 1e-8 is one
        # decade above the measured floor.
        for step in (0.1, 0.01, 0.001):
            with self.subTest(step=step):
                finite_difference = np.empty(3)
                for index in range(3):
                    offset = np.zeros(3)
                    offset[index] = step
                    upper_total = scaled_objective(y + offset)[0]
                    lower_total = scaled_objective(y - offset)[0]
                    finite_difference[index] = (upper_total - lower_total) / (2.0 * step)
                relative_error = np.abs(finite_difference - scaled_gradient) / np.abs(
                    scaled_gradient
                )
                self.assertLessEqual(float(np.max(relative_error)), 1.0e-8)


class AlmDofScaleCoordinateTests(unittest.TestCase):
    def test_start_maps_back_to_the_origin_bitwise(self):
        origin = np.array([0.3, -0.7, 1.1])
        scale = np.array([2.0, 1.0e-3, 5.0e-5])
        coordinates = _InnerCoordinates(origin=origin, scale=scale)
        self.assertTrue(np.array_equal(coordinates.to_x(coordinates.start()), origin))

    def test_bounds_map_to_the_scaled_coordinates_and_back(self):
        origin = np.array([0.5, -1.0, 0.3])
        scale = np.array([2.0, 0.25, 4.0])
        coordinates = _InnerCoordinates(origin=origin, scale=scale)
        x_bounds = [(-1.0, 1.0), (-np.inf, 4.0), (0.3, 0.3)]

        y_bounds = coordinates.bounds(x_bounds)

        self.assertEqual(
            y_bounds, [(-0.75, 0.25), (-np.inf, 20.0), (0.0, 0.0)]
        )
        back_mapped = [
            (
                float(origin[index] + scale[index] * y_bounds[index][0]),
                float(origin[index] + scale[index] * y_bounds[index][1]),
            )
            for index in range(3)
        ]
        self.assertEqual(back_mapped, x_bounds)

    def test_raw_coordinates_are_the_identity(self):
        origin = np.array([0.3, -0.7, 1.1])
        coordinates = _InnerCoordinates(origin=origin, scale=None)
        objective = _linear(np.array([1.0, 2.0, 3.0]))

        def callback(_x):
            return None

        def bounds(x_bounds):
            return x_bounds

        def options(x_options):
            return x_options

        self.assertIs(coordinates.objective(objective), objective)
        self.assertIs(coordinates.callback(callback), callback)
        self.assertIs(coordinates.options(options), options)
        self.assertIs(coordinates.bounds(bounds), bounds)
        self.assertTrue(np.array_equal(coordinates.start(), origin))

    def test_gtol_is_a_raw_gradient_tolerance_and_ftol_is_off(self):
        scale = np.array([1.0e-8, 3.0e-6, 2.0e-4])
        coordinates = _InnerCoordinates(origin=np.zeros(3), scale=scale)
        options = coordinates.options({"gtol": 1.0e-4, "ftol": 1.0e-11, "maxiter": 7})

        self.assertEqual(options["gtol"], 1.0e-4 * 1.0e-8)
        self.assertEqual(options["ftol"], 0.0)
        self.assertEqual(options["maxiter"], 7)

    def test_first_step_spans_the_box(self):
        dof_scale = np.array([1.0e-8, 1.0e-6, 1.0e-4])
        start_grad = np.array([3.0, -40.0, 0.2])
        # A zero origin keeps this check clear of the cancellation in
        # to_x(y) - origin at these steps (about 1e-10 in the largest
        # coordinate's scaled units for an origin near 1).
        origin = np.zeros(3)
        radius = 0.7
        coordinates = _InnerCoordinates.for_attempt(
            origin,
            dof_scale,
            start_grad,
            np.ones(3, dtype=bool),
            radius,
        )

        # L-BFGS-B's first step is -grad in its own coordinates; that
        # gradient is scale * start_grad.
        step = coordinates.to_x(-coordinates.scale * start_grad) - origin
        extent = np.max(np.abs(step) / dof_scale)

        self.assertAlmostEqual(float(extent), radius, places=12)

    def test_a_coordinate_held_by_its_bound_does_not_size_the_step(self):
        dof_scale = np.array([1.0, 1.0])
        start_grad = np.array([100.0, 1.0])
        coordinates = _InnerCoordinates.for_attempt(
            np.zeros(2),
            dof_scale,
            start_grad,
            np.array([False, True]),
            1.0,
        )

        self.assertTrue(np.array_equal(coordinates.scale, dof_scale))

    def test_a_stationary_start_keeps_dof_scale(self):
        dof_scale = np.array([2.0, 3.0])
        coordinates = _InnerCoordinates.for_attempt(
            np.zeros(2),
            dof_scale,
            np.zeros(2),
            np.ones(2, dtype=bool),
            0.5,
        )

        self.assertIs(coordinates.scale, dof_scale)


class AlmDofScaleBoxAndExtentTests(unittest.TestCase):
    def test_scaled_box_half_width_is_radius_times_the_scale(self):
        center = np.array([5.0, -0.2, 0.0])
        scale = np.array([1.0e-3, 0.5, 2.0])
        radius = 0.4

        bounds = _build_box_bounds(center, radius, dof_scale=scale)

        expected = [
            (float(value - width), float(value + width))
            for value, width in zip(center, radius * scale)
        ]
        self.assertEqual(bounds, expected)

    def test_relative_box_is_unchanged_without_a_scale(self):
        bounds = _build_box_bounds(np.array([5.0, -0.2]), 0.1)

        np.testing.assert_allclose(
            np.asarray(bounds, dtype=float),
            np.array([[4.5, 5.5], [-0.3, -0.1]]),
            rtol=0.0,
            atol=1.0e-15,
        )

    def test_step_extent_is_the_largest_box_fraction(self):
        scale = np.array([1.0, 0.01])

        self.assertEqual(_trust_step_extent(np.array([0.5, 0.004]), scale), 0.5)
        self.assertEqual(_trust_step_extent(np.array([0.1, 0.004]), scale), 0.4)
        self.assertEqual(_trust_step_extent(np.array([3.0, 4.0]), None), 5.0)


class AlmDofScaleCheckedScaleTests(unittest.TestCase):
    def test_none_stays_none(self):
        self.assertIsNone(_checked_dof_scale(None, 3))

    def test_returns_an_owned_read_only_vector(self):
        source = np.array([1.0, 2.0, 3.0])
        scale = _checked_dof_scale(source, 3)

        self.assertFalse(scale.flags.writeable)
        self.assertFalse(np.shares_memory(scale, source))
        source[0] = 99.0
        self.assertEqual(list(scale), [1.0, 2.0, 3.0])

    def test_rejects_invalid_entries_and_the_wrong_length(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError) as caught:
                    _checked_dof_scale(np.array([1.0, bad, 2.0]), 3)
                self.assertEqual(
                    str(caught.exception),
                    "ALM dof_scale entries must be finite and positive.",
                )
        with self.assertRaises(ValueError) as caught:
            _checked_dof_scale(np.array([1.0, 2.0]), 3)
        self.assertEqual(
            str(caught.exception), "ALM dof_scale must match the iterate shape."
        )


class AlmDofScaleHeldByBoundsTests(unittest.TestCase):
    _BOUNDS = [(-1.0, 1.0), (0.0, 2.0), (-2.0, -1.0)]

    def test_without_bounds_every_coordinate_is_free(self):
        mask = _held_by_bounds(np.array([1.0, 0.0, -2.0]), np.array([-1.0, 1.0, 1.0]), None)

        self.assertFalse(np.any(mask))

    def test_a_bound_coordinate_with_an_outward_gradient_is_held(self):
        mask = _held_by_bounds(
            np.array([1.0, 0.0, -2.0]), np.array([-1.0, 1.0, 1.0]), self._BOUNDS
        )

        self.assertEqual(list(mask), [True, True, True])

    def test_a_bound_coordinate_with_an_inward_gradient_is_free(self):
        mask = _held_by_bounds(
            np.array([1.0, 0.0, -2.0]), np.array([1.0, -1.0, -1.0]), self._BOUNDS
        )

        self.assertFalse(np.any(mask))

    def test_interior_coordinates_are_free(self):
        mask = _held_by_bounds(
            np.array([0.0, 1.0, -1.5]), np.array([-1.0, 1.0, 1.0]), self._BOUNDS
        )

        self.assertFalse(np.any(mask))


class AlmDofScalePropertyTests(unittest.TestCase):
    def test_bounds_round_trip_keeps_the_point_inside_the_x_bounds(self):
        rng = np.random.default_rng(2026)
        for _ in range(500):
            origin = rng.uniform(-5.0, 5.0, size=3)
            scale = 10.0 ** rng.uniform(-8.0, 2.0, size=3)
            coordinates = _InnerCoordinates(origin=origin, scale=scale)
            lower = rng.uniform(-10.0, 0.0, size=3)
            upper = lower + 10.0 ** rng.uniform(-3.0, 1.0, size=3)
            x_bounds = list(zip(lower.tolist(), upper.tolist()))
            y_lower, y_upper = np.asarray(coordinates.bounds(x_bounds), dtype=float).T
            fraction = rng.random(3)
            y = y_lower + fraction * (y_upper - y_lower)

            x = coordinates.to_x(y)

            tolerance = 1.0e-12 * np.maximum(1.0, np.abs(np.concatenate((lower, upper))))
            self.assertTrue(np.all(x >= lower - tolerance[:3]))
            self.assertTrue(np.all(x <= upper + tolerance[3:]))
            self.assertTrue(np.array_equal(coordinates.to_x(coordinates.start()), origin))

    def test_first_step_extent_in_scaled_units_is_the_radius(self):
        rng = np.random.default_rng(2026)
        for _ in range(500):
            origin = rng.uniform(-5.0, 5.0, size=3)
            dof_scale = 10.0 ** rng.uniform(-8.0, 2.0, size=3)
            start_grad = rng.normal(size=3)
            movable = rng.random(3) < 0.6
            if not np.any(movable):
                movable[int(rng.integers(0, 3))] = True
            radius = float(10.0 ** rng.uniform(-3.0, 2.0))
            coordinates = _InnerCoordinates.for_attempt(
                origin, dof_scale, start_grad, movable, radius
            )

            # The x image of the first y step, computed without the
            # cancellation of to_x(y) - origin (about 1e-6 relative at
            # scale 1e-8, beyond this test's 1e-12).
            step = -coordinates.scale * (coordinates.scale * start_grad)
            extent = float(np.max(np.abs(step[movable]) / dof_scale[movable]))

            self.assertAlmostEqual(extent / radius, 1.0, delta=1.0e-12)

    def test_raw_step_extent_is_the_plain_norm_bitwise(self):
        rng = np.random.default_rng(2026)
        for _ in range(500):
            step = rng.normal(size=3)
            self.assertEqual(
                _trust_step_extent(step, None), float(np.linalg.norm(step))
            )


_LOOP_TARGET = np.array([1.0, -1.0, 2.0])


def _loop_physics(x):
    delta = np.asarray(x, dtype=float) - _LOOP_TARGET
    return ALMPhysics(
        base_value=0.5 * float(np.dot(delta, delta)),
        base_grad=delta.copy(),
        constraint_values=np.array([x[0] - 10.0]),
        constraint_grads=(np.array([1.0, 0.0, 0.0]),),
    )


def _run_loop_toy(**settings_kwargs):
    """The loop-level quadratic, with every evaluator x recorded bitwise."""
    seen = []
    cached = cached_alm_evaluator(_loop_physics)

    def evaluate_problem(x, multipliers, penalty):
        seen.append(np.asarray(x, dtype=float).tobytes())
        return cached(x, multipliers, penalty)

    recorder = ALMHistoryRecorder(None)
    result = minimize_alm(
        np.zeros(3),
        ["inactive"],
        evaluate_problem,
        ALMSettings(max_outer_iterations=3, trust_radius_init=0.05, **settings_kwargs),
        {"maxiter": 50},
        on_outer_step=recorder.record,
    )
    return result, recorder, seen


class AlmDofScaleTrustRadiusCapTests(unittest.TestCase):
    def test_the_cap_binds_and_no_recorded_radius_exceeds_it(self):
        _result, recorder, _seen = _run_loop_toy(trust_radius_max=0.08)
        radii = [entry["trust_radius"] for entry in recorder.history()]

        self.assertTrue(radii)
        self.assertTrue(all(float(radius) <= 0.08 for radius in radii))
        self.assertTrue(any(float(radius) == 0.08 for radius in radii))

        _uncapped_result, uncapped_recorder, _uncapped_seen = _run_loop_toy(
            trust_radius_max=None
        )
        uncapped_radii = [entry["trust_radius"] for entry in uncapped_recorder.history()]
        self.assertTrue(any(float(radius) > 0.08 for radius in uncapped_radii))

    def test_explicit_none_matches_an_omitted_maximum_bitwise(self):
        _result_none, _recorder_none, seen_none = _run_loop_toy(trust_radius_max=None)
        _result_omitted, _recorder_omitted, seen_omitted = _run_loop_toy()

        self.assertTrue(seen_none)
        self.assertEqual(seen_none, seen_omitted)


class MinimizeWithDofScaleTests(unittest.TestCase):
    """Run-level checks of ``minimize_alm(dof_scale=...)``: the absolute
    scaled trust box, the unchanged default trajectory, validation before any
    evaluation, the inner callback's early stop, base-bound clamping and
    seeded containment."""

    _INNER_OPTIONS = {
        "maxiter": 40,
        "maxcor": 10,
        "ftol": 1.0e-14,
        "gtol": 1.0e-10,
    }

    def _physics(self, x):
        delta = np.asarray(x, dtype=float) - TARGET
        return ALMPhysics(
            base_value=0.5 * float(np.sum(CURVATURE * delta**2)),
            base_grad=CURVATURE * delta,
            constraint_values=np.array([x[0] - 10.0]),
            constraint_grads=(np.array([1.0, 0.0, 0.0]),),
        )

    def _run(
        self,
        start,
        settings,
        dof_scale=None,
        *,
        omit_scale=False,
        base_bounds=None,
        record_events=False,
    ):
        seen = []
        cached = cached_alm_evaluator(self._physics)

        def evaluate_problem(x, multipliers, penalty):
            seen.append(np.asarray(x, dtype=float).copy())
            return cached(x, multipliers, penalty)

        events = []
        recorder = ALMHistoryRecorder(None)

        def record(event):
            events.append(event)
            recorder.record(event)

        kwargs = dict(
            base_bounds=base_bounds,
            on_outer_step=record if record_events else None,
        )
        if not omit_scale:
            kwargs["dof_scale"] = (
                None
                if dof_scale is None
                else np.asarray(dof_scale, dtype=float)
            )
        result = minimize_alm(
            np.asarray(start, dtype=float),
            ["inactive"],
            evaluate_problem,
            settings,
            dict(self._INNER_OPTIONS),
            **kwargs,
        )
        return result, seen, events

    def test_every_trial_of_the_first_inner_solve_stays_in_the_scaled_box(self):
        scale = np.array([0.1, 0.01, 0.001])
        radius = 2.0
        settings = ALMSettings(
            max_outer_iterations=1,
            max_subproblem_continuations=0,
            trust_radius_init=radius,
            trust_radius_max=radius,
        )

        _result, seen, _events = self._run(
            np.zeros(3), settings, dof_scale=scale
        )

        points = np.asarray(seen, dtype=float)
        self.assertTrue(points.size)
        self.assertTrue(
            np.all(np.abs(points) <= radius * scale * (1.0 + 1.0e-12))
        )
        self.assertGreater(
            float(np.max(np.abs(points) / scale)), 0.5 * radius
        )

    def test_a_scaled_run_reaches_the_minimizer(self):
        scale = np.array([1.0, 0.1, 0.01])
        settings = ALMSettings(
            max_outer_iterations=3,
            trust_radius_init=1.0,
            trust_radius_max=50.0,
        )

        result, _seen, _events = self._run(
            np.zeros(3), settings, dof_scale=scale
        )

        np.testing.assert_allclose(
            result.x, TARGET, rtol=0.0, atol=1.0e-5
        )

    def test_no_scale_keeps_todays_trajectory(self):
        settings = ALMSettings(
            max_outer_iterations=3,
            trust_radius_init=0.5,
            trust_radius_max=2.0,
        )
        start = np.array([2.5, -1.5, 0.75])

        _none_result, none_seen, _none_events = self._run(
            start, settings, dof_scale=None
        )
        _omitted_result, omitted_seen, _omitted_events = self._run(
            start, settings, omit_scale=True
        )

        self.assertTrue(none_seen)
        self.assertEqual(len(none_seen), len(omitted_seen))
        for none_point, omitted_point in zip(none_seen, omitted_seen):
            self.assertEqual(none_point.tobytes(), omitted_point.tobytes())

    def test_bad_scales_raise_before_any_evaluation(self):
        calls = []
        cached = cached_alm_evaluator(self._physics)

        def evaluate_problem(x, multipliers, penalty):
            calls.append(np.asarray(x, dtype=float).copy())
            return cached(x, multipliers, penalty)

        cases = (
            (
                np.array([0.0, 1.0, 1.0]),
                "ALM dof_scale entries must be finite and positive.",
            ),
            (
                np.array([-1.0, 1.0, 1.0]),
                "ALM dof_scale entries must be finite and positive.",
            ),
            (
                np.array([np.nan, 1.0, 1.0]),
                "ALM dof_scale entries must be finite and positive.",
            ),
            (
                np.array([1.0, 1.0]),
                "ALM dof_scale must match the iterate shape.",
            ),
        )
        for scale, message in cases:
            with self.subTest(scale=scale):
                calls.clear()
                with self.assertRaises(ValueError) as caught:
                    minimize_alm(
                        np.zeros(3),
                        ["inactive"],
                        evaluate_problem,
                        ALMSettings(),
                        dict(self._INNER_OPTIONS),
                        dof_scale=scale,
                    )
                self.assertEqual(str(caught.exception), message)
                self.assertEqual(len(calls), 0)

    def test_the_kkt_early_stop_still_works_with_scaled_coordinates(self):
        # The callback's gate is the dual-update gate: max violation within
        # max(feasibility_tol, 1 / penalty^0.1) and the augmented-gradient
        # norm within max(stationarity_tol, 1 / penalty). At the target the
        # gradient is zero; the start is t + [0.05, 0.001, 1e-5], so
        # ||c * delta|| = sqrt(0.05^2 + 0.1^2 + 0.1^2) ~ 0.15 <= 1 and the
        # inactive constraint's violation is 0.
        start = TARGET + np.array([0.05, 0.001, 1.0e-5])
        scale = np.array([1.0, 0.1, 0.001])
        radius = 0.5
        self.assertLessEqual(
            float(np.linalg.norm(CURVATURE * (start - TARGET))), 1.0
        )
        self.assertLessEqual(float(start[0]), 10.0)
        settings = ALMSettings(
            max_outer_iterations=1,
            max_subproblem_continuations=0,
            trust_radius_init=radius,
            trust_radius_max=radius,
        )

        result, _seen, events = self._run(
            start, settings, dof_scale=scale, record_events=True
        )

        self.assertEqual(len(events), 1)
        inner = events[0].inner
        self.assertIsNotNone(inner)
        self.assertEqual(inner.inner_stop, "raw_stationarity")
        self.assertEqual(inner.attempts, 1)
        self.assertTrue(
            np.all(
                np.abs(result.x - start)
                <= radius * scale * (1.0 + 1.0e-12)
            )
        )

    def test_base_bounds_still_clamp_correctly(self):
        # The target of coordinate 1 is -2, outside its base box [0, 0.5]:
        # the constrained minimum is the lower bound 0.
        bounds = [(-np.inf, np.inf), (0.0, 0.5), (-np.inf, np.inf)]
        settings = ALMSettings(
            max_outer_iterations=10,
            trust_radius_init=1.0,
            trust_radius_max=50.0,
        )

        result, seen, _events = self._run(
            np.zeros(3),
            settings,
            dof_scale=np.array([1.0, 0.1, 0.01]),
            base_bounds=bounds,
        )

        self.assertEqual(float(result.x[1]), 0.0)
        points = np.asarray(seen, dtype=float)
        self.assertTrue(points.size)
        self.assertTrue(np.all(points[:, 1] >= bounds[1][0]))
        self.assertTrue(np.all(points[:, 1] <= bounds[1][1]))

    def test_property_scaled_box_containment(self):
        rng = np.random.default_rng(11)
        checked = 0
        while checked < 30:
            checked += 1
            scale = 10.0 ** rng.uniform(-6.0, 0.0, size=3)
            radius = float(rng.uniform(0.1, 3.0))
            start = rng.uniform(-2.0, 2.0, size=3)
            settings = ALMSettings(
                max_outer_iterations=1,
                max_subproblem_continuations=0,
                trust_radius_init=radius,
                trust_radius_max=radius,
            )

            _result, seen, _events = self._run(
                start, settings, dof_scale=scale
            )

            points = np.asarray(seen, dtype=float)
            self.assertTrue(points.size)
            width = radius * scale
            # The box corners are float64 sums of start and width; allow one
            # spacing at the corner so the check compares the points, not
            # the rounding of the bound itself. The relative 1e-12 term is
            # far below that spacing when width is tiny next to |start|.
            limit = width * (1.0 + 1.0e-12) + np.spacing(
                np.maximum(np.abs(start), width)
            )
            self.assertTrue(
                np.all(np.abs(points - start) <= limit),
                f"start={start} scale={scale} radius={radius}",
            )

    def test_scaled_coordinates_never_escape_base_bounds_on_eval_callback_or_restore(self):
        seen = []
        callbacks = []

        def strict_nonnegative(x, lam, penalty):
            seen.append(x.copy())
            if float(x[0]) < 0.0:
                raise ValueError(f"escaped lower bound: {x[0]!r}")
            return augmented_inequality_objective(
                1.2 * float(x[0]) + float(x[1]),
                np.array([1.2, 1.0]),
                np.array([-1.0]),
                np.array([[0.0, 0.0]]),
                lam,
                penalty,
            )

        boundaries = []
        result = minimize_alm(
            np.array([0.2, 0.05]),
            ["inactive"],
            strict_nonnegative,
            ALMSettings(
                max_outer_iterations=1,
                max_subproblem_continuations=0,
                trust_radius_init=0.5,
            ),
            {"maxiter": 1},
            base_bounds=[(0.0, 10.0), (-1.0, 10.0)],
            dof_scale=np.array([5.0, 0.1]),
            inner_callback=lambda x: callbacks.append(x.copy()),
            on_outer_boundary=boundaries.append,
        )
        self.assertTrue(seen)
        self.assertTrue(all(float(p[0]) >= 0.0 for p in seen))
        self.assertTrue(all(float(p[0]) >= 0.0 for p in callbacks))
        self.assertGreaterEqual(float(result.x[0]), 0.0)
        for boundary in boundaries:
            self.assertGreaterEqual(float(boundary.state.x[0]), 0.0)
            if boundary.state.best_feasible is not None:
                self.assertGreaterEqual(float(boundary.state.best_feasible.x[0]), 0.0)

    def test_dof_scale_rejects_2d_bool_and_complex_inputs(self):
        def trivial(x, lam, penalty):
            return augmented_inequality_objective(
                0.5 * float(x[0]) ** 2,
                np.array([float(x[0])]),
                np.array([-1.0]),
                np.array([[0.0]]),
                lam,
                penalty,
            )

        for bad_scale in (np.array([[1.0]]), True, [True], [np.array(True)], np.array([1.0 + 1.0j])):
            with self.subTest(bad_scale=bad_scale):
                with self.assertRaises(ValueError):
                    minimize_alm(
                        np.array([0.1]),
                        ["inactive"],
                        trivial,
                        ALMSettings(max_outer_iterations=1, trust_radius_init=1.0),
                        {"maxiter": 1},
                        dof_scale=bad_scale,
                    )
        # Mixed 2-element list containing a 0-d bool ndarray must also be rejected.
        def trivial2(x, lam, penalty):
            return augmented_inequality_objective(
                0.5 * float(np.dot(x, x)),
                np.array(x, dtype=float),
                np.array([-1.0]),
                np.array([[0.0, 0.0]]),
                lam,
                penalty,
            )

        with self.assertRaises(ValueError):
            minimize_alm(
                np.array([0.1, 0.2]),
                ["inactive"],
                trivial2,
                ALMSettings(max_outer_iterations=1, trust_radius_init=1.0),
                {"maxiter": 1},
                dof_scale=[np.array(True), 0.2],
            )

    def test_resume_rejects_best_feasible_incumbent_outside_tighter_base_bounds(self):
        calls = []

        def eval_fn(x, lam, penalty):
            calls.append(float(x[0]))
            return augmented_inequality_objective(
                float((x[0] - 0.9) ** 2),
                np.array([2.0 * (float(x[0]) - 0.9)]),
                np.array([float(x[0]) - 0.5]),
                np.array([[1.0]]),
                lam,
                penalty,
            )

        boundaries = []
        minimize_alm(
            np.array([0.5]),
            ["c"],
            eval_fn,
            ALMSettings(max_outer_iterations=3, max_subproblem_continuations=0, trust_radius_init=0.2),
            {"maxiter": 1},
            base_bounds=[(0.0, 1.0)],
            on_outer_boundary=boundaries.append,
        )
        # Synthesize a boundary where current x=0.4 is inside [0, 0.45] while
        # best_feasible.x=0.5 lies outside the tighter upper bound 0.45.
        nonterminal = [
            b
            for b in boundaries
            if b.termination_reason is None and b.state.best_feasible is not None
        ]
        self.assertTrue(nonterminal)
        boundary = nonterminal[0]
        shifted_state = dataclasses.replace(boundary.state, x=np.array([0.4]))
        shifted_boundary = dataclasses.replace(boundary, state=shifted_state)
        calls.clear()
        with self.assertRaisesRegex(ValueError, "best_feasible.x lies outside base_bounds"):
            minimize_alm(
                np.array([0.4]),
                ["c"],
                eval_fn,
                ALMSettings(max_outer_iterations=3, trust_radius_init=0.2),
                {"maxiter": 1},
                base_bounds=[(0.0, 0.45)],
                resume_from=shifted_boundary,
            )
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
