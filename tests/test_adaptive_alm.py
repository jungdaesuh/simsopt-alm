"""Tests for the opt-in adaptive PHR ALM and Fourier coordinate scaling."""

import json
import unittest

import numpy as np

from simsopt_alm import ALMPhysics
from simsopt_alm.adaptive import (
    AdaptiveALMCheckpoint,
    AdaptiveALMSettings,
    fourier_sobolev_scales,
    minimize_adaptive_alm,
)


def quadratic_physics(x):
    """min (x - 2)^2 subject to x - 1 <= 0 (solution x = 1)."""
    return ALMPhysics(
        base_value=float((x[0] - 2.0) ** 2),
        base_grad=np.array([2.0 * (x[0] - 2.0)]),
        constraint_values=np.array([x[0] - 1.0]),
        constraint_grads=(np.array([1.0]),),
    )


def unconstrained_physics(x):
    return ALMPhysics(
        base_value=float(np.sum((x - 3.0) ** 2)),
        base_grad=2.0 * (x - 3.0),
        constraint_values=np.zeros(0),
        constraint_grads=(),
    )


def multi_decade_physics(x):
    f = 0.03 * ((x[0] - 2.0) ** 2 + (x[1] - 2.0) ** 2)
    return ALMPhysics(
        base_value=float(f),
        base_grad=0.06 * (x - 2.0),
        constraint_values=np.array([x[0] + x[1] - 2.0]),
        constraint_grads=(np.array([1.0, 1.0]),),
    )


class FourierSobolevScaleTests(unittest.TestCase):
    def test_modes_and_non_fourier_names(self):
        names = [
            "CurveXYZFourier1:xc(0)",
            "CurveXYZFourier1:xs(3)",
            "CurveXYZFourier1:yc(2)",
            "CurveXYZFourier2:zs(1)",
            "coil_current",
            "XC(4)",
        ]
        scales = fourier_sobolev_scales(names, power=2.0, non_fourier_scale=7.0)
        self.assertEqual(scales.dtype, np.float64)
        np.testing.assert_allclose(
            scales, [1.0, 3.0 ** -2, 2.0 ** -2, 1.0, 7.0, 4.0 ** -2]
        )
        self.assertTrue(np.all(np.isfinite(scales)))

    def test_min_scale_floor_and_power_zero(self):
        np.testing.assert_allclose(
            fourier_sobolev_scales(["xc(100)"], power=2.0, min_scale=0.5),
            [0.5],
        )
        np.testing.assert_allclose(
            fourier_sobolev_scales(["xc(7)", "foo"], power=0.0),
            [1.0, 1.0],
        )

    def test_invalid_arguments(self):
        for kwargs in (
            {"power": -1.0},
            {"power": float("nan")},
            {"min_scale": 0.0},
            {"min_scale": float("inf")},
            {"non_fourier_scale": 0.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    fourier_sobolev_scales(["xc(1)"], **kwargs)
        with self.assertRaises(ValueError):
            fourier_sobolev_scales([3])


class AdaptiveSettingsTests(unittest.TestCase):
    def test_defaults_are_frozen_and_valid(self):
        settings = AdaptiveALMSettings()
        self.assertEqual(settings.max_outer_iterations, 30)
        self.assertEqual(settings.inner_maxiter_per_outer, 50)
        self.assertEqual(settings.maxcor, 100)
        self.assertTrue(settings.dynamic_reference)
        self.assertTrue(settings.adaptive_penalty)
        self.assertFalse(settings.use_dual_update_gate)
        with self.assertRaises(Exception):
            settings.maxcor = 5

    def test_out_of_domain_values_raise(self):
        invalid = (
            {"max_outer_iterations": 0},
            {"inner_maxiter_per_outer": 0},
            {"max_physics_evals": 0},
            {"maxcor": 0},
            {"maxls": 0},
            {"ftol": 0.0},
            {"feasibility_tol": -1.0},
            {"stationarity_tol": 0.0},
            {"relative_stationarity_tol": 0.0},
            {"relative_penalty_init": 0.0},
            {"penalty_scale": 1.0},
            {"penalty_relax": 0.0},
            {"penalty_relax": 1.5},
            {"relative_penalty_min": 0.0},
            {"relative_penalty_max": 0.0},
            {"relative_penalty_init": 2.0, "relative_penalty_max": 1.0},
            {"relative_penalty_min": 3.0, "relative_penalty_max": 2.0},
            {"sufficient_decrease_tau": 1.0},
            {"relax_feasibility_tol": 0.0},
            {"reference_floor": 0.0},
            {"multiplier_max": 0.0},
            {"dynamic_reference": 1},
            {"adaptive_penalty": "yes"},
            {"use_dual_update_gate": None},
            {"max_physics_evals": float("nan")},
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AdaptiveALMSettings(**kwargs)

    def test_disabled_optional_limits_are_allowed(self):
        settings = AdaptiveALMSettings(
            max_physics_evals=None, multiplier_max=None
        )
        self.assertIsNone(settings.max_physics_evals)
        self.assertIsNone(settings.multiplier_max)


class AdaptiveSolverTests(unittest.TestCase):
    def test_constrained_quadratic_converges_and_returns_read_only_arrays(self):
        result = minimize_adaptive_alm(
            np.array([0.0]), ["g"], quadratic_physics
        )
        self.assertTrue(result.success, result.termination_reason)
        self.assertEqual(result.termination_reason, "converged")
        self.assertAlmostEqual(float(result.x[0]), 1.0, places=5)
        self.assertLessEqual(result.max_violation, 1e-6)
        self.assertLessEqual(result.hard_max_violation, 1e-6)
        self.assertLessEqual(result.stationarity_norm, 1e-6)
        self.assertLessEqual(result.complementarity_gap, 1e-6)
        self.assertTrue(np.all(result.multipliers >= 0.0))
        self.assertGreater(result.penalty, 0.0)
        self.assertEqual(result.constraint_names, ("g",))
        self.assertGreater(len(result.history), 0)
        with self.assertRaises(ValueError):
            result.x[0] = 0.0
        with self.assertRaises(ValueError):
            result.multipliers[0] = 0.0
        with self.assertRaises(ValueError):
            result.last_x[0] = 0.0
        with self.assertRaises(AttributeError):
            result.history[0].reference = 0.0

    def test_unconstrained_problem_with_zero_constraints(self):
        result = minimize_adaptive_alm(
            np.array([-1.0, 5.0]), [], unconstrained_physics
        )
        self.assertTrue(result.success, result.termination_reason)
        np.testing.assert_allclose(result.x, [3.0, 3.0], atol=1e-5)
        self.assertEqual(result.constraint_values.shape, (0,))
        self.assertEqual(result.hard_constraint_values.shape, (0,))
        self.assertEqual(result.multipliers.shape, (0,))
        self.assertEqual(result.max_violation, 0.0)
        self.assertEqual(result.complementarity_gap, 0.0)
        with self.assertRaises(ValueError):
            result.x[0] = 1.0

    def test_coordinate_scales_and_infinite_box_bounds(self):
        evaluations = []

        def physics(x):
            evaluations.append(np.array(x, copy=True))
            return ALMPhysics(
                base_value=float(np.sum((x - np.array([2.0, 2.0])) ** 2)),
                base_grad=2.0 * (x - np.array([2.0, 2.0])),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        bounds = [(-np.inf, 1.5), (0.5, np.inf)]
        scales = np.array([10.0, 0.1])
        result = minimize_adaptive_alm(
            np.array([0.0, 0.0]),
            [],
            physics,
            variable_scales=scales,
            base_bounds=bounds,
        )
        self.assertEqual(result.termination_reason, "converged")
        np.testing.assert_allclose(result.x, [1.5, 2.0], atol=2e-4)
        for point in evaluations:
            self.assertLessEqual(point[0], 1.5 + 1e-12)
            self.assertGreaterEqual(point[1], 0.5 - 1e-12)
        self.assertGreater(len(evaluations), 0)

    def test_maxcor_is_clamped_per_inner_solve(self):
        result = minimize_adaptive_alm(
            np.array([0.0, 1.0]), [], unconstrained_physics,
            AdaptiveALMSettings(maxcor=1000, inner_maxiter_per_outer=50),
        )
        self.assertEqual(result.history[0].effective_maxcor, 2)
        result_one = minimize_adaptive_alm(
            np.array([0.0, 1.0]), [], unconstrained_physics,
            AdaptiveALMSettings(maxcor=1, inner_maxiter_per_outer=50),
        )
        self.assertEqual(result_one.history[0].effective_maxcor, 1)

    def test_physics_cache_has_no_duplicate_calls(self):
        calls = []

        def physics(x):
            calls.append(np.array(x, copy=True))
            return quadratic_physics(x)

        result = minimize_adaptive_alm(np.array([0.0]), ["g"], physics)
        keys = {(point.shape, point.tobytes()) for point in calls}
        self.assertEqual(len(calls), len(keys))
        self.assertEqual(len(calls), result.n_physics_evals)

    def test_physics_budget_is_hard_and_never_exceeded(self):
        calls = []

        def physics(x):
            calls.append(np.array(x, copy=True))
            return quadratic_physics(x)

        result = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            physics,
            AdaptiveALMSettings(max_physics_evals=3),
        )
        self.assertLessEqual(result.n_physics_evals, 3)
        self.assertLessEqual(len(calls), 3)
        self.assertEqual(result.termination_reason, "physics_budget_exhausted")
        self.assertTrue(np.all(np.isfinite(result.x)))
        # Inner accepted hard-feasible iterates found before budget exhaustion are retained (R1-12).
        self.assertIn(
            result.restored_best_feasible_reason,
            (None, "better_hard_feasible_objective", "final_iterate_hard_infeasible"),
        )
        self.assertLessEqual(result.objective, quadratic_physics(np.array([0.0])).base_value)

    def test_nonfinite_line_search_trials_are_survivable(self):
        def physics(x):
            if x[0] > 1.5:
                return ALMPhysics(
                    base_value=float("nan"),
                    base_grad=np.array([0.0]),
                    constraint_values=np.array([x[0] - 3.0]),
                    constraint_grads=(np.array([1.0]),),
                )
            return quadratic_physics(x)

        result = minimize_adaptive_alm(
            np.array([0.0]), ["g"], physics,
            AdaptiveALMSettings(max_outer_iterations=3),
        )
        self.assertTrue(np.all(np.isfinite(result.x)))
        self.assertLessEqual(result.hard_max_violation, 1e-6)
        self.assertLessEqual(result.objective, 4.0)

    def test_restores_hard_feasible_incumbent(self):
        def physics(x):
            smooth = np.array([x[0] - 1.0])
            hard = np.array([x[0] - 0.5])
            return ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 2.0)]),
                constraint_values=smooth,
                constraint_grads=(np.array([1.0]),),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                },
            )

        result = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            physics,
            AdaptiveALMSettings(max_outer_iterations=1),
        )
        self.assertTrue(result.restored_best_feasible)
        self.assertEqual(
            result.restored_best_feasible_reason,
            "final_iterate_hard_infeasible",
        )
        self.assertLessEqual(result.hard_max_violation, 1e-6)
        self.assertAlmostEqual(float(result.x[0]), 0.0, places=12)
        self.assertGreater(float(result.last_x[0]), 1.0)

    def test_initial_penalty_and_multiplier_values_are_used(self):
        result = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=1),
            initial_multipliers=np.array([0.25]),
            initial_penalty=2.0,
        )
        self.assertEqual(len(result.history), 1)
        self.assertAlmostEqual(result.history[0].penalty_physical, 2.0)
        self.assertAlmostEqual(result.history[0].penalty_scaled, 0.5)
        self.assertGreaterEqual(result.multipliers[0], 0.0)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([float("nan")]), [], unconstrained_physics
            )
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([0.0]), [], unconstrained_physics,
                variable_scales=np.array([0.0]),
            )
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([0.0]), [], unconstrained_physics,
                base_bounds=[(2.0, 1.0)],
            )
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([0.0]), ["g"], quadratic_physics,
                initial_multipliers=np.array([-1.0]),
            )
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([0.0]), ["g", "unused"], quadratic_physics
            )

    def test_callbacks_are_called_once_per_completed_outer(self):
        records = []
        accepted = []
        result = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            on_outer_step=records.append,
            accepted_callback=accepted.append,
        )
        self.assertEqual(len(records), len(result.history))
        self.assertEqual(len(accepted), result.accepted_steps)
        self.assertEqual(len(accepted), len(result.history))


class AdaptiveActivationTests(unittest.TestCase):
    def test_dynamic_reference_and_adaptive_penalty_activate(self):
        adaptive = minimize_adaptive_alm(
            np.array([-100.0, 80.0]),
            ["sum"],
            multi_decade_physics,
            AdaptiveALMSettings(max_outer_iterations=10),
        )
        fixed = minimize_adaptive_alm(
            np.array([-100.0, 80.0]),
            ["sum"],
            multi_decade_physics,
            AdaptiveALMSettings(
                max_outer_iterations=10,
                dynamic_reference=False,
                adaptive_penalty=False,
            ),
        )
        self.assertGreaterEqual(len(adaptive.history), 2)
        self.assertGreaterEqual(len(fixed.history), 2)
        first = adaptive.history[0]
        self.assertLess(
            min(record.reference for record in adaptive.history),
            0.01 * first.reference,
        )
        self.assertLess(
            adaptive.history[-1].penalty_physical,
            0.01 * first.penalty_physical,
        )
        self.assertGreaterEqual(
            fixed.history[-1].penalty_physical,
            fixed.history[0].penalty_physical,
        )
        self.assertGreater(
            adaptive.history[0].reference,
            100.0 * adaptive.history[-1].reference,
        )
        self.assertLess(
            adaptive.history[-1].penalty_physical,
            fixed.history[-1].penalty_physical,
        )
        self.assertTrue(np.all(np.isfinite(adaptive.x)))
        self.assertTrue(np.all(np.isfinite(fixed.x)))

    def test_dual_update_gate_option_stays_finite(self):
        result = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(use_dual_update_gate=True),
        )
        self.assertTrue(np.all(np.isfinite(result.x)))
        for record in result.history:
            self.assertIsInstance(record.dual_updated, bool)


class AdaptiveCheckpointTests(unittest.TestCase):
    def test_checkpoint_json_round_trip_and_resume(self):
        first = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=1),
        )
        checkpoint = first.checkpoint
        payload = json.loads(json.dumps(checkpoint.to_dict()))
        restored = AdaptiveALMCheckpoint.from_dict(payload)
        np.testing.assert_array_equal(restored.x, checkpoint.x)
        np.testing.assert_array_equal(
            restored.multipliers_physical, checkpoint.multipliers_physical
        )
        self.assertEqual(
            restored.completed_outer_iterations,
            checkpoint.completed_outer_iterations,
        )
        self.assertEqual(
            restored.total_physics_evals, checkpoint.total_physics_evals
        )
        with self.assertRaises(ValueError):
            restored.x[0] = 0.0
        with self.assertRaises(ValueError):
            restored.best_feasible_x[0] = 0.0

        resumed = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=6),
            resume_from=restored,
        )
        self.assertGreater(
            resumed.checkpoint.completed_outer_iterations,
            checkpoint.completed_outer_iterations,
        )
        self.assertGreater(len(resumed.history), 0)
        self.assertTrue(np.all(np.isfinite(resumed.x)))

    def test_resume_from_dict(self):
        first = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=1),
        )
        payload = json.loads(json.dumps(first.checkpoint.to_dict()))
        resumed = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=6),
            resume_from=payload,
        )
        self.assertGreater(
            resumed.checkpoint.completed_outer_iterations,
            first.checkpoint.completed_outer_iterations,
        )

    def test_resume_outside_bounds_is_rejected(self):
        first = minimize_adaptive_alm(
            np.array([0.0, 0.0]), [], unconstrained_physics,
            AdaptiveALMSettings(max_outer_iterations=1),
            base_bounds=[(-10.0, 10.0), (-10.0, 10.0)],
        )
        payload = first.checkpoint.to_dict()
        payload["x"] = [50.0, 0.0]
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([0.0, 0.0]), [], unconstrained_physics,
                base_bounds=[(-10.0, 10.0), (-10.0, 10.0)],
                resume_from=payload,
            )

    def test_tiny_and_large_objectives_scale_invariantly(self):
        # Regression for R1-04 (tiny |f| ~ 1e-8 warm start) and R1-05 (large |f| ~ 1e8 multiplier cap).
        for scale_f in (1.0e-8, 1.0e8):
            with self.subTest(scale_f=scale_f):
                def scaled_quad(x):
                    f = scale_f * float((x[0] - 2.0) ** 2 + (x[1] - 2.0) ** 2)
                    grad = scale_f * np.array([2.0 * (x[0] - 2.0), 2.0 * (x[1] - 2.0)])
                    g = np.array([x[0] + x[1] - 2.0])
                    return ALMPhysics(
                        base_value=f,
                        base_grad=grad,
                        constraint_values=g,
                        constraint_grads=(np.array([1.0, 1.0]),),
                    )

                res = minimize_adaptive_alm(
                    np.array([0.0, 0.0]),
                    ["sum_cap"],
                    scaled_quad,
                    AdaptiveALMSettings(max_outer_iterations=25, inner_maxiter_per_outer=30),
                )
                self.assertTrue(res.success, f"scale_f={scale_f}: {res.termination_reason} {res.message}")
                self.assertGreater(res.outer_iterations, 0)
                np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-4)

    def test_dual_update_gate_uses_loosening_schedule(self):
        # Regression for R1-03: use_dual_update_gate=True must still allow dual updates before final 1e-6 feasibility.
        def problem(x):
            f = float((x[0] - 3.0) ** 2 + (x[1] - 3.0) ** 2)
            grad = np.array([2.0 * (x[0] - 3.0), 2.0 * (x[1] - 3.0)])
            g = np.array([x[0] + x[1] - 2.0])
            return ALMPhysics(
                base_value=f,
                base_grad=grad,
                constraint_values=g,
                constraint_grads=(np.array([1.0, 1.0]),),
            )

        res = minimize_adaptive_alm(
            np.array([5.0, 5.0]),
            ["sum_cap"],
            problem,
            AdaptiveALMSettings(
                max_outer_iterations=20,
                inner_maxiter_per_outer=30,
                use_dual_update_gate=True,
            ),
        )
        self.assertTrue(res.success, res.message)
        self.assertTrue(any(rec.dual_updated for rec in res.history))
        np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
