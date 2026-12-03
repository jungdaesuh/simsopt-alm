"""Tests for the opt-in adaptive PHR ALM and Fourier coordinate scaling."""

from dataclasses import replace
import json
import unittest
import warnings

import numpy as np
from scipy.optimize import Bounds

from simsopt_alm import ALMPhysics
from simsopt_alm.adaptive import (
    AdaptiveALMCheckpoint,
    AdaptiveALMOuterRecord,
    AdaptiveALMSettings,
    _safe_col_norms,
    _safe_l2_norm,
    fourier_sobolev_scales,
    minimize_adaptive_alm,
)
from simsopt_alm.sqp import minimize_alm_sqp_hybrid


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


class AdaptiveHardeningTests(unittest.TestCase):
    def test_barrier_recovers_from_sharp_nonfinite_wall(self):
        def wall_physics(x):
            if abs(float(x[0])) > 0.5:
                raise RuntimeError("nonfinite wall")
            return ALMPhysics(
                base_value=float((x[0] - 0.4) ** 2),
                base_grad=np.array([2.0 * (x[0] - 0.4)]),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        result = minimize_adaptive_alm(
            np.array([0.0]), [], wall_physics
        )
        self.assertTrue(result.success, result.termination_reason)
        self.assertGreater(result.nit, 1)
        self.assertGreater(result.history[0].inner_nit, 1)
        self.assertAlmostEqual(float(result.x[0]), 0.4, places=5)
        self.assertTrue(np.all(np.isfinite(result.x)))

        bounded = minimize_adaptive_alm(
            np.array([0.0]),
            [],
            wall_physics,
            AdaptiveALMSettings(
                max_outer_iterations=3, max_physics_evals=4
            ),
        )
        self.assertLessEqual(bounded.n_physics_evals, 4)
        self.assertTrue(np.all(np.isfinite(bounded.x)))

    def test_dynamic_penalty_tracks_reference_and_escalates_relative_penalty(self):
        # Escalation raises relative_penalty while physical penalty continues
        # tracking the dynamic reference so multi-decade basins stay well-conditioned.
        def far_target_physics(x):
            return ALMPhysics(
                base_value=float((x[0] - 100.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 100.0)]),
                constraint_values=np.array([x[0] - 0.1]),
                constraint_grads=(np.array([1.0]),),
            )

        infeasible = minimize_adaptive_alm(
            np.array([10.0]),
            ["cap"],
            far_target_physics,
            AdaptiveALMSettings(
                max_outer_iterations=2, inner_maxiter_per_outer=2
            ),
            initial_penalty=0.01,
        )
        self.assertGreaterEqual(len(infeasible.history), 2)
        first, second = infeasible.history[0], infeasible.history[1]
        self.assertGreater(second.relative_penalty, first.relative_penalty)

        def feasible_quadratic(x):
            return ALMPhysics(
                base_value=float((x[0] - 1.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 1.0)]),
                constraint_values=np.array([x[0] - 2.0]),
                constraint_grads=(np.array([1.0]),),
            )

        relaxing = minimize_adaptive_alm(
            np.array([10.0]),
            ["cap"],
            feasible_quadratic,
            AdaptiveALMSettings(
                max_outer_iterations=3, inner_maxiter_per_outer=2
            ),
        )
        self.assertGreaterEqual(len(relaxing.history), 2)
        first, second = relaxing.history[0], relaxing.history[1]
        self.assertLessEqual(first.objective, 81.0 / 20.0)
        self.assertLessEqual(
            first.shifted_violation,
            AdaptiveALMSettings().relax_feasibility_tol,
        )
        self.assertLess(second.penalty_physical, first.penalty_physical)

    def test_constraint_margins_shift_solver_but_report_physical_values(self):
        result = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            constraint_margins=[0.2],
        )
        self.assertTrue(result.success, result.termination_reason)
        self.assertLessEqual(
            float(result.x[0]), 0.8 + 1e-5
        )
        self.assertLessEqual(
            float(result.constraint_values[0]), -0.2 + 1e-6
        )
        self.assertLessEqual(
            float(result.hard_constraint_values[0]), -0.2 + 1e-6
        )
        self.assertLessEqual(result.max_violation, 1e-6)
        self.assertGreater(float(result.multipliers[0]), 0.0)

        first = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=1),
            constraint_margins=[0.2],
        )
        payload = json.loads(json.dumps(first.checkpoint.to_dict()))
        resumed = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=6),
            resume_from=payload,
            constraint_margins=[0.2],
        )
        self.assertTrue(np.all(np.isfinite(resumed.x)))
        self.assertLessEqual(
            float(resumed.constraint_values[0]), -0.2 + 1e-4
        )

        for margins in (
            [0.1, 0.2],
            [-0.1],
            [float("nan")],
            [float("inf")],
            ["bad"],
            [None],
        ):
            with self.subTest(margins=margins):
                with self.assertRaises(ValueError):
                    minimize_adaptive_alm(
                        np.array([0.0]),
                        ["g"],
                        quadratic_physics,
                        constraint_margins=margins,
                    )

    def test_topological_rows_are_excluded_and_never_crossed(self):
        def topological_physics(x):
            hard = np.array([x[0] - 1.0, x[0] - 0.5])
            return ALMPhysics(
                base_value=float((x[0] - 0.4) ** 2),
                base_grad=np.array([2.0 * (x[0] - 0.4)]),
                constraint_values=hard,
                constraint_grads=(np.array([1.0]), np.array([1.0])),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                },
            )

        result = minimize_adaptive_alm(
            np.array([0.0]),
            ["smooth", "topological"],
            topological_physics,
            topological_constraint_indices=[1],
        )
        self.assertTrue(result.success, result.termination_reason)
        self.assertAlmostEqual(float(result.x[0]), 0.4, places=5)
        self.assertEqual(float(result.multipliers[1]), 0.0)
        self.assertLessEqual(float(result.hard_constraint_values[1]), 1e-6)
        self.assertTrue(
            all(float(record.shifted_violation) >= 0.0 for record in result.history)
        )

        linked_start = minimize_adaptive_alm(
            np.array([0.6]),
            ["smooth", "topological"],
            topological_physics,
            topological_constraint_indices=[1],
        )
        self.assertTrue(linked_start.success, linked_start.termination_reason)
        self.assertAlmostEqual(float(linked_start.x[0]), 0.4, places=5)
        self.assertLessEqual(
            float(linked_start.hard_constraint_values[1]), 1e-6
        )

        def all_topological_physics(x):
            return ALMPhysics(
                base_value=float((x[0] - 0.4) ** 2),
                base_grad=np.array([2.0 * (x[0] - 0.4)]),
                constraint_values=np.array([x[0] - 0.5]),
                constraint_grads=(np.array([1.0]),),
            )

        all_topological = minimize_adaptive_alm(
            np.array([0.0]),
            ["topological"],
            all_topological_physics,
            topological_constraint_indices=[0],
        )
        self.assertTrue(
            all_topological.success, all_topological.termination_reason
        )
        self.assertAlmostEqual(float(all_topological.x[0]), 0.4, places=5)
        self.assertEqual(float(all_topological.multipliers[0]), 0.0)

        for indices in (
            [True],
            [0.0],
            [0, 0],
            [-1],
            [1],
            "0",
            b"0",
            0,
        ):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    minimize_adaptive_alm(
                        np.array([0.0]),
                        ["g"],
                        quadratic_physics,
                        topological_constraint_indices=indices,
                    )

    def test_inner_callback_receives_physical_coordinates(self):
        calls = []

        def physics(x):
            calls.append(np.array(x, dtype=float, copy=True))
            return ALMPhysics(
                base_value=float((x[0] - 1.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 1.0)]),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        inner_points = []
        accepted = []
        result = minimize_adaptive_alm(
            np.array([0.0]),
            [],
            physics,
            variable_scales=np.array([10.0]),
            base_bounds=[(0.0, 1.5)],
            inner_callback=inner_points.append,
            accepted_callback=accepted.append,
        )
        self.assertGreater(len(inner_points), 0)
        self.assertEqual(len(accepted), len(result.history))
        self.assertGreaterEqual(len(inner_points), len(accepted))
        for point in inner_points:
            self.assertEqual(point.shape, (1,))
            self.assertGreaterEqual(float(point[0]), 0.0 - 1e-12)
            self.assertLessEqual(float(point[0]), 1.5 + 1e-12)
            self.assertTrue(
                any(
                    np.allclose(point, call)
                    for call in calls
                )
            )
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([0.0]),
                [],
                unconstrained_physics,
                inner_callback=object(),
            )

    def test_zero_constraints_with_optional_features_is_unchanged(self):
        result = minimize_adaptive_alm(
            np.array([-1.0, 5.0]),
            [],
            unconstrained_physics,
            constraint_margins=[],
            topological_constraint_indices=[],
        )
        self.assertTrue(result.success, result.termination_reason)
        np.testing.assert_allclose(result.x, [3.0, 3.0], atol=1e-5)
        self.assertEqual(result.constraint_values.shape, (0,))
        self.assertEqual(result.multipliers.shape, (0,))

    def test_resumed_physical_only_incumbent_does_not_block_margined_incumbent(self):
        # Regression for R1-01: a resumed physical-only incumbent must not block
        # a higher-objective margined-feasible iterate found after resume.
        ckpt = AdaptiveALMCheckpoint(
            x=np.array([0.8]),
            multipliers_physical=np.array([0.0]),
            penalty_physical=1.0,
            relative_penalty=1.0,
            fixed_reference=4.0,
            previous_shifted_violation=0.1,
            completed_outer_iterations=1,
            total_inner_iterations=1,
            total_physics_evals=1,
            best_feasible_x=np.array([0.95]),  # g = -0.05 (physical ok, violates 0.2 margin)
            best_feasible_objective=1.1025,    # (0.95 - 2)^2 = 1.1025 < (0.8 - 2)^2 = 1.44
            best_feasible_is_margined=False,
        )
        resumed = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=10, inner_maxiter_per_outer=20),
            resume_from=ckpt.to_dict(),
            constraint_margins=[0.2],
        )
        self.assertTrue(resumed.success, resumed.termination_reason)
        self.assertLessEqual(float(resumed.hard_constraint_values[0]) + 0.2, 1e-6)
        self.assertAlmostEqual(float(resumed.x[0]), 0.8, places=4)

    def test_resume_with_nonunit_scales_and_one_remaining_eval_does_not_leak_budget(self):
        # Regression for R1-02 & R2-12: choose an x/scale pair whose round-trip
        # genuinely changes the bit representation so the cache-key path runs.
        x_val = 0.9860894628834065
        scale_val = 1.0 / 9.0
        self.assertNotEqual((x_val / scale_val) * scale_val, x_val)
        scales = np.array([scale_val])
        ckpt = AdaptiveALMCheckpoint(
            x=np.array([x_val]),
            multipliers_physical=np.zeros(0),
            penalty_physical=1.0,
            relative_penalty=1.0,
            fixed_reference=4.0,
            previous_shifted_violation=0.0,
            completed_outer_iterations=1,
            total_inner_iterations=1,
            total_physics_evals=5,
            best_feasible_x=None,
            best_feasible_objective=None,
        )
        resumed = minimize_adaptive_alm(
            np.array([x_val]),
            [],
            unconstrained_physics,
            AdaptiveALMSettings(
                max_outer_iterations=3,
                inner_maxiter_per_outer=5,
                max_physics_evals=6,
            ),
            variable_scales=scales,
            resume_from=ckpt,
        )
        self.assertEqual(resumed.n_physics_evals, 6)
        self.assertEqual(resumed.termination_reason, "physics_budget_exhausted")
        self.assertTrue(np.all(np.isfinite(resumed.x)))

    def test_resume_preserves_relative_penalty_across_checkpoint(self):
        # Resumed run reproduces uninterrupted next-outer physical penalty.
        def infeasible_drop(x):
            f = 1.0e-3 + (x[0] - 0.1) ** 2 + 10.0 * (x[1] - 0.1) ** 2
            grad = np.array([2.0 * (x[0] - 0.1), 20.0 * (x[1] - 0.1)])
            g = np.array([0.5 - x[0] - x[1]])
            return ALMPhysics(
                base_value=float(f),
                base_grad=grad,
                constraint_values=g,
                constraint_grads=(np.array([-1.0, -1.0]),),
            )

        settings_full = AdaptiveALMSettings(
            max_outer_iterations=3,
            inner_maxiter_per_outer=2,
            relative_penalty_init=1.0,
            penalty_scale=4.0,
        )
        full = minimize_adaptive_alm(
            np.array([-2.0, -2.0]), ["g"], infeasible_drop, settings_full
        )
        part1 = minimize_adaptive_alm(
            np.array([-2.0, -2.0]),
            ["g"],
            infeasible_drop,
            AdaptiveALMSettings(
                max_outer_iterations=1,
                inner_maxiter_per_outer=2,
                relative_penalty_init=1.0,
                penalty_scale=4.0,
            ),
        )
        part2 = minimize_adaptive_alm(
            np.array([-2.0, -2.0]),
            ["g"],
            infeasible_drop,
            settings_full,
            resume_from=part1.checkpoint.to_dict(),
        )
        self.assertAlmostEqual(
            part2.history[0].penalty_physical,
            full.history[1].penalty_physical,
            places=10,
        )

    def test_topological_wall_at_active_constrained_optimum(self):
        # Regression for Opus missing test: unconstrained optimum is beyond a
        # topological wall at x = 0.5 while the smooth constraint sits right at 0.5.
        def wall_at_opt(x):
            val = float(x[0])
            topo = 0.5 if val > 0.5 else -0.5
            hard = np.array([val - 0.5, topo])
            return ALMPhysics(
                base_value=float((val - 2.0) ** 2),
                base_grad=np.array([2.0 * (val - 2.0)]),
                constraint_values=hard,
                constraint_grads=(np.array([1.0]), np.array([0.0])),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                },
            )

        res = minimize_adaptive_alm(
            np.array([0.0]),
            ["smooth_cap", "topo_wall"],
            wall_at_opt,
            AdaptiveALMSettings(max_outer_iterations=15, inner_maxiter_per_outer=30),
            topological_constraint_indices=(1,),
        )
        self.assertLessEqual(float(res.x[0]), 0.5 + 1e-6)
        self.assertLessEqual(float(res.hard_constraint_values[1]), 0.0)
        self.assertGreater(float(res.x[0]), 0.45)
        self.assertEqual(float(res.multipliers[1]), 0.0)

    def test_resumed_checkpoint_incumbent_requires_current_certification(self):
        # Regression for R2-04: checkpoint best_feasible_x violating current
        # topology, bounds, or margins must never be restored.
        def topo_prob(x):
            val = float(x[0])
            return ALMPhysics(
                base_value=float((val - 2.0) ** 2),
                base_grad=np.array([2.0 * (val - 2.0)]),
                constraint_values=np.array([val - 0.9499995]),
                constraint_grads=(np.array([1.0]),),
            )

        ckpt = AdaptiveALMCheckpoint(
            x=np.array([0.9]),
            multipliers_physical=np.array([0.0]),
            penalty_physical=10.0,
            relative_penalty=10.0,
            fixed_reference=1.0,
            previous_shifted_violation=0.0,
            completed_outer_iterations=1,
            total_inner_iterations=1,
            total_physics_evals=2,
            best_feasible_x=np.array([0.95]),  # g = +5e-7 > 0 (topology-invalid!)
            best_feasible_objective=1.1025,
        )
        res = minimize_adaptive_alm(
            np.array([0.9]),
            ["g"],
            topo_prob,
            AdaptiveALMSettings(max_outer_iterations=1),
            resume_from=ckpt.to_dict(),
            topological_constraint_indices=(0,),
        )
        self.assertAlmostEqual(float(res.x[0]), 0.9, places=12)
        self.assertLessEqual(float(res.hard_constraint_values[0]), 0.0)

        # Also check tighter bounds and margins reject out-of-bounds/unmargined incumbent.
        res_margin = minimize_adaptive_alm(
            np.array([0.85]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=1),
            base_bounds=[(-1.0, 0.9)],
            constraint_margins=[0.1],
            resume_from=AdaptiveALMCheckpoint(
                x=np.array([0.85]),
                multipliers_physical=np.array([0.0]),
                penalty_physical=1.0,
                relative_penalty=1.0,
                fixed_reference=1.0,
                previous_shifted_violation=0.0,
                completed_outer_iterations=1,
                total_inner_iterations=1,
                total_physics_evals=2,
                best_feasible_x=np.array([0.95]),
                best_feasible_objective=1.1025,
            ).to_dict(),
        )
        self.assertLessEqual(float(res_margin.x[0]), 0.9 + 1e-12)

        # Saved incumbent whose smooth surrogate violates the margin must not
        # replace a converged live point.
        def smooth_gap_physics(x):
            val = float(x[0])
            smooth = np.array([val - 1.0])
            hard = np.array([val - 1.1])
            return ALMPhysics(
                base_value=float((val - 2.0) ** 2),
                base_grad=np.array([2.0 * (val - 2.0)]),
                constraint_values=smooth,
                constraint_grads=(np.array([1.0]),),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                },
            )

        res_smooth_gap = minimize_adaptive_alm(
            np.array([0.9]),
            ["g"],
            smooth_gap_physics,
            AdaptiveALMSettings(max_outer_iterations=5, inner_maxiter_per_outer=20),
            constraint_margins=[0.1],
            resume_from=AdaptiveALMCheckpoint(
                x=np.array([0.9]),
                multipliers_physical=np.array([2.2]),
                penalty_physical=10.0,
                relative_penalty=10.0,
                fixed_reference=1.21,
                previous_shifted_violation=0.0,
                completed_outer_iterations=1,
                total_inner_iterations=1,
                total_physics_evals=2,
                best_feasible_x=np.array([0.95]),  # hard=-0.15<= -0.1, but smooth=-0.05 > -0.1!
                best_feasible_objective=1.1025,
                best_feasible_is_margined=True,
            ).to_dict(),
        )
        self.assertLessEqual(float(res_smooth_gap.x[0]), 0.9 + 1e-5)

    def test_unusable_evaluation_flags_and_topological_check_fn_rejected(self):
        # Regression for R2-05 & R2-06: extras flags nonfinite_evaluation and
        # search_step_success=False trigger trial rejection; topological_check_fn
        # gates ALM trials and incumbents.
        for flag_key, flag_val in (
            ("nonfinite_evaluation", True),
            ("nonfinite_evaluation", np.bool_(True)),
            ("search_step_success", False),
            ("search_step_success", np.bool_(False)),
        ):
            with self.subTest(flag=flag_key):
                def flagged(x):
                    val = float(x[0])
                    extras = {flag_key: flag_val} if val > 0.5 else {}
                    return ALMPhysics(
                        base_value=float((val - 0.6) ** 2),
                        base_grad=np.array([2.0 * (val - 0.6)]),
                        constraint_values=np.zeros(0),
                        constraint_grads=(),
                        extras=extras,
                    )

                res = minimize_adaptive_alm(
                    np.array([0.0]),
                    [],
                    flagged,
                    AdaptiveALMSettings(max_outer_iterations=8, inner_maxiter_per_outer=20),
                )
                self.assertLessEqual(float(res.x[0]), 0.5 + 1e-12)

        def plain_quad(x):
            val = float(x[0])
            return ALMPhysics(
                base_value=float((val - 0.6) ** 2),
                base_grad=np.array([2.0 * (val - 0.6)]),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        res_topo = minimize_adaptive_alm(
            np.array([0.0]),
            [],
            plain_quad,
            AdaptiveALMSettings(max_outer_iterations=8, inner_maxiter_per_outer=20),
            topological_check_fn=lambda x: (bool(x[0] <= 0.5), "wall"),
        )
        self.assertLessEqual(float(res_topo.x[0]), 0.5 + 1e-12)

    def test_strict_dtype_callback_and_checkpoint_counter_validation(self):
        # Regression for R2-08, R2-09, R2-11.
        for bad_margin in (
            np.bool_(True),
            [np.bool_(False)],
            [".05"],
            np.array([0.1 + 1j]),
            [np.timedelta64(0)],
        ):
            with self.subTest(bad_margin=bad_margin):
                with self.assertRaises(ValueError):
                    minimize_adaptive_alm(
                        np.array([0.0]),
                        ["g"],
                        quadratic_physics,
                        constraint_margins=bad_margin,
                    )

        for bad_idx in ([np.bool_(True)], [np.timedelta64(0)]):
            with self.subTest(bad_idx=bad_idx):
                with self.assertRaises(ValueError):
                    minimize_adaptive_alm(
                        np.array([0.0]),
                        ["g"],
                        quadratic_physics,
                        topological_constraint_indices=bad_idx,
                    )

        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([3.0]), [], unconstrained_physics, accepted_callback=42
            )
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([3.0]), [], unconstrained_physics, on_outer_step=42
            )
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([0.0]), [1], quadratic_physics
            )

        base_payload = AdaptiveALMCheckpoint(
            x=np.array([0.0]),
            multipliers_physical=np.zeros(0),
            penalty_physical=1.0,
            relative_penalty=1.0,
            fixed_reference=1.0,
            previous_shifted_violation=0.0,
            completed_outer_iterations=1,
            total_inner_iterations=1,
            total_physics_evals=1,
            best_feasible_x=None,
            best_feasible_objective=None,
        ).to_dict()
        for bad_counter in (True, 1.9, "2"):
            with self.subTest(bad_counter=bad_counter):
                broken = dict(base_payload)
                broken["total_physics_evals"] = bad_counter
                with self.assertRaises(ValueError):
                    AdaptiveALMCheckpoint.from_dict(broken)

    def test_checkpoint_ignores_obsolete_floor_and_missing_margined_flag(self):
        legacy_payload = AdaptiveALMCheckpoint(
            x=np.array([0.8]),
            multipliers_physical=np.array([0.0]),
            penalty_physical=1.0,
            relative_penalty=1.0,
            fixed_reference=4.0,
            previous_shifted_violation=0.0,
            completed_outer_iterations=1,
            total_inner_iterations=1,
            total_physics_evals=1,
            best_feasible_x=np.array([0.8]),
            best_feasible_objective=1.44,
        ).to_dict()
        legacy_payload.pop("best_feasible_is_margined", None)
        legacy_payload["infeasible_penalty_floor"] = 1e4
        loaded = AdaptiveALMCheckpoint.from_dict(legacy_payload)
        self.assertIsNone(loaded.best_feasible_is_margined)
        self.assertNotIn("infeasible_penalty_floor", loaded.to_dict())

        def quadratic_physics(x):
            return ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 2.0)]),
                constraint_values=np.array([float(x[0] - 1.0)]),
                constraint_grads=(np.array([1.0]),),
            )

        resumed = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=25, inner_maxiter_per_outer=20),
            resume_from=legacy_payload,
        )
        self.assertTrue(resumed.success, resumed.termination_reason)
        self.assertAlmostEqual(float(resumed.x[0]), 1.0, places=4)

    def test_legacy_feasibility_and_dual_update_channels_are_honored(self):
        # R25-F01: legacy feasibility_values / dual_update_values extras must
        # gate convergence in both minimize_adaptive_alm and minimize_alm_sqp_hybrid.
        def legacy_extras_physics(_x):
            return ALMPhysics(
                base_value=1.0,
                base_grad=np.array([0.0]),
                constraint_values=np.array([-0.1]),
                constraint_grads=(np.array([0.0]),),
                extras={"feasibility_values": [0.2], "dual_update_values": [0.2]},
            )

        res_a = minimize_adaptive_alm(
            np.array([0.0]),
            ["c0"],
            legacy_extras_physics,
            AdaptiveALMSettings(max_physics_evals=3),
        )
        self.assertFalse(res_a.success)
        self.assertNotEqual(res_a.termination_reason, "converged")

        res_h = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            ["c0"],
            legacy_extras_physics,
            alm_settings=AdaptiveALMSettings(max_physics_evals=3),
        )
        self.assertFalse(res_h.success)
        self.assertNotEqual(res_h.termination_reason, "converged")

    def test_audit_extras_scaling_resume_and_checkpoint_regressions(self):
        # #1 & #2: max_violation honors feasibility_values, clamps negative
        # hard violations, and enforces surrogate_signed / signal_mismatch / bool flags.
        r_leg = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                float(x[0] ** 2),
                np.array([2.0 * x[0]]),
                np.array([-0.1]),
                (np.zeros(1),),
                extras={"feasibility_values": [0.2], "dual_update_values": [0.2]},
            ),
            AdaptiveALMSettings(max_outer_iterations=1),
        )
        self.assertAlmostEqual(r_leg.max_violation, 0.2, places=12)
        self.assertAlmostEqual(r_leg.hard_max_violation, 0.2, places=12)

        r_neg = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                1.0,
                np.zeros(1),
                np.array([0.2]),
                (np.zeros(1),),
                extras={"feasibility_values": [-0.5], "dual_update_values": [0.2]},
            ),
            AdaptiveALMSettings(max_outer_iterations=1),
        )
        self.assertGreaterEqual(r_neg.hard_max_violation, 0.2)
        self.assertIsNone(r_neg.checkpoint.best_feasible_x)

        r_surr = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                float(x[0]),
                np.array([1.0]),
                np.array([-1e-9]),
                (np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": [-0.5],
                    "hard_violation_values": [0.0],
                    "surrogate_signed_constraint_values": [-1e-9],
                    "hard_dual_update_values": [-0.5],
                },
            ),
            AdaptiveALMSettings(max_outer_iterations=1),
            initial_multipliers=np.array([1.0]),
        )
        self.assertFalse(r_surr.success)

        # Codex R30-F02: hard-channel complementarity > feasibility_tol blocks convergence
        # even when |surrogate - hard| <= feasibility_tol.
        r_hc = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                1.0 + 100.0 * float(x[0]),
                np.array([100.0]),
                np.array([-float(x[0]) - 1e-9]),
                (np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": [-float(x[0]) - 1e-7],
                    "hard_violation_values": [max(-float(x[0]) - 1e-7, 0.0)],
                    "surrogate_signed_constraint_values": [-float(x[0]) - 1e-9],
                    "hard_dual_update_values": [-float(x[0]) - 1e-7],
                },
            ),
            AdaptiveALMSettings(max_outer_iterations=1),
            initial_multipliers=np.array([100.0]),
        )
        self.assertFalse(r_hc.success)
        self.assertNotEqual(r_hc.termination_reason, "converged")

        # Codex R31-F02: omitting redundant surrogate_signed_constraint_values
        # must still enforce hard-channel complementarity.
        r_hc_no_surr = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                1.0 + 100.0 * float(x[0]),
                np.array([100.0]),
                np.array([-float(x[0]) - 1e-9]),
                (np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": [-float(x[0]) - 1e-7],
                    "hard_violation_values": [max(-float(x[0]) - 1e-7, 0.0)],
                    "hard_dual_update_values": [-float(x[0]) - 1e-7],
                },
            ),
            AdaptiveALMSettings(max_outer_iterations=1),
            initial_multipliers=np.array([100.0]),
        )
        self.assertFalse(r_hc_no_surr.success)
        self.assertNotEqual(r_hc_no_surr.termination_reason, "converged")

        # Self-audit: surrogate == hard while smooth != hard must also be gated.
        r_hc_surr_eq_hard = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                1.0 + 100.0 * float(x[0]),
                np.array([100.0]),
                np.array([-float(x[0]) - 1e-9]),
                (np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": [-float(x[0]) - 1e-7],
                    "hard_violation_values": [max(-float(x[0]) - 1e-7, 0.0)],
                    "surrogate_signed_constraint_values": [-float(x[0]) - 1e-7],
                    "hard_dual_update_values": [-float(x[0]) - 1e-7],
                },
            ),
            AdaptiveALMSettings(max_outer_iterations=1),
            initial_multipliers=np.array([100.0]),
        )
        self.assertFalse(r_hc_surr_eq_hard.success)
        self.assertNotEqual(r_hc_surr_eq_hard.termination_reason, "converged")

        # Surrogate complementarity > tol when |surr - hard| <= tol and smooth == hard.
        r_hc_surr_comp = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                1.0 + 100.0 * float(x[0]),
                np.array([100.0]),
                np.array([-float(x[0]) - 1e-9]),
                (np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": [-float(x[0]) - 1e-9],
                    "hard_violation_values": [max(-float(x[0]) - 1e-9, 0.0)],
                    "surrogate_signed_constraint_values": [-float(x[0]) - 1e-7],
                    "hard_dual_update_values": [-float(x[0]) - 1e-9],
                },
            ),
            AdaptiveALMSettings(max_outer_iterations=1),
            initial_multipliers=np.array([100.0]),
        )
        self.assertFalse(r_hc_surr_comp.success)
        self.assertNotEqual(r_hc_surr_comp.termination_reason, "converged")

        # Codex R33-F01: exact augmented-gradient evaluation prevents 1e12-scale
        # cancellation from falsely certifying stationarity in ALM.
        r_r33 = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            lambda x: ALMPhysics(
                1.0 - 3e11 * float(x[0]),
                np.array([-3e11]),
                np.array([3e-7 + 1e12 * float(x[0])]),
                (np.array([1e12]),),
            ),
            AdaptiveALMSettings(
                relative_penalty_init=1e6, max_outer_iterations=1
            ),
        )
        self.assertFalse(r_r33.success)
        self.assertNotEqual(r_r33.termination_reason, "converged")
        self.assertAlmostEqual(
            r_r33.history[0].stationarity_physical,
            1.1102230246251565e-5,
            places=12,
        )

        # Codex R33 advisory: extreme-scale gradients must not underflow to 0
        # or overflow to inf/ValueError in adaptive ALM.
        r_tiny_alm = minimize_adaptive_alm(
            np.array([0.0]),
            [],
            lambda x: ALMPhysics(
                1.0 + 1e-170 * float(x[0]),
                np.array([1e-170]),
                np.zeros(0),
                (),
            ),
            AdaptiveALMSettings(
                max_outer_iterations=1,
                max_physics_evals=1,
                stationarity_tol=5e-171,
            ),
        )
        self.assertFalse(r_tiny_alm.success)
        self.assertEqual(r_tiny_alm.stationarity_norm, 1e-170)

        r_huge_alm = minimize_adaptive_alm(
            np.array([0.0]),
            [],
            lambda x: ALMPhysics(
                1.0 + 1e155 * float(x[0]),
                np.array([1e155]),
                np.zeros(0),
                (),
            ),
            AdaptiveALMSettings(max_outer_iterations=1, max_physics_evals=1),
        )
        self.assertFalse(r_huge_alm.success)
        self.assertEqual(r_huge_alm.stationarity_norm, 1e155)

        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([0.0]),
                ["c"],
                lambda x: ALMPhysics(
                    1.0,
                    np.zeros(1),
                    np.array([-0.1]),
                    (np.zeros(1),),
                    extras={"search_step_success": "false"},
                ),
            )

        # #5 & #18: resumed incumbent survives max_physics_evals exhaustion, and
        # already-converged resume does not burn an extra eval on best_feasible_x.
        ckpt = AdaptiveALMCheckpoint(
            x=np.array([1.0]),
            multipliers_physical=np.array([0.0]),
            penalty_physical=1.0,
            relative_penalty=1.0,
            fixed_reference=1.0,
            previous_shifted_violation=0.5,
            completed_outer_iterations=1,
            total_inner_iterations=1,
            total_physics_evals=5,
            best_feasible_x=np.array([0.0]),
            best_feasible_objective=10.0,
        )

        def res_phys(x):
            if abs(float(x[0])) < 1e-12:
                return ALMPhysics(10.0, np.zeros(1), np.array([-0.1]), (np.zeros(1),))
            return ALMPhysics(
                1.0 + float((x[0] - 2.0) ** 2),
                np.array([2.0 * (x[0] - 2.0)]),
                np.array([0.5]),
                (np.zeros(1),),
            )

        r_res = minimize_adaptive_alm(
            np.array([1.0]),
            ["c"],
            res_phys,
            AdaptiveALMSettings(max_outer_iterations=5, max_physics_evals=7),
            resume_from=ckpt,
        )
        self.assertTrue(r_res.restored_best_feasible)
        self.assertAlmostEqual(float(r_res.x[0]), 0.0, places=12)
        self.assertIsNotNone(r_res.checkpoint.best_feasible_x)

        eval_xs = []
        ckpt_done = AdaptiveALMCheckpoint(
            x=np.array([0.0]),
            multipliers_physical=np.array([0.0]),
            penalty_physical=1.0,
            relative_penalty=1.0,
            fixed_reference=1.0,
            previous_shifted_violation=0.0,
            completed_outer_iterations=5,
            total_inner_iterations=5,
            total_physics_evals=5,
            best_feasible_x=np.array([1.0]),
            best_feasible_objective=1.0,
        )
        r_done = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: (
                eval_xs.append(float(x[0]))
                or ALMPhysics(float(x[0] ** 2), np.array([2.0 * x[0]]), np.array([-1.0]), (np.zeros(1),))
            ),
            AdaptiveALMSettings(max_outer_iterations=5),
            resume_from=ckpt_done,
        )
        self.assertTrue(r_done.success)
        self.assertEqual(eval_xs, [0.0])

        # #6: schema shape error on inner call 2 propagates loudly.
        calls = [0]

        def bad_call2(x):
            calls[0] += 1
            if calls[0] == 1:
                return ALMPhysics(float((x[0] - 1.0) ** 2), np.array([2.0 * (x[0] - 1.0)]), np.zeros(0), ())
            return ALMPhysics(1.0, np.zeros(2), np.zeros(0), ())

        with self.assertRaises(ValueError):
            minimize_adaptive_alm(np.array([0.0]), [], bad_call2)

        # #7: small variable_scales converges rather than stopping at nit=0.
        r_sc = minimize_adaptive_alm(
            np.array([1.0 + 1e-4]),
            [],
            lambda x: ALMPhysics(1.0 + 0.5 * float((x[0] - 1.0) ** 2), np.array([float(x[0] - 1.0)]), np.zeros(0), ()),
            AdaptiveALMSettings(max_outer_iterations=3, stationarity_tol=1e-6, relative_stationarity_tol=1e-10),
            variable_scales=np.array([1e-6]),
        )
        self.assertTrue(r_sc.success)
        self.assertLessEqual(r_sc.stationarity_norm, 1e-6)

        # #8 & #18: Bounds accepted (including scalar Bounds for multi-DOF and None endpoints);
        # (inf, inf), bool bounds, scale overflow, and corrupt checkpoints rejected.
        r_b = minimize_adaptive_alm(
            np.array([0.0]),
            [],
            lambda x: ALMPhysics(float((x[0] - 2.0) ** 2), np.array([2.0 * (x[0] - 2.0)]), np.zeros(0), ()),
            base_bounds=Bounds(-1.0, 1.0),
        )
        self.assertTrue(r_b.success)
        self.assertAlmostEqual(float(r_b.x[0]), 1.0, places=5)

        for b_multi in (Bounds(-1, 1), Bounds(None, 1.0)):
            r_b2 = minimize_adaptive_alm(
                np.array([0.0, 0.0]),
                [],
                lambda x: ALMPhysics(float(np.sum((x - 2.0) ** 2)), 2.0 * (x - 2.0), np.zeros(0), ()),
                base_bounds=b_multi,
            )
            self.assertTrue(r_b2.success)
            np.testing.assert_allclose(r_b2.x, [1.0, 1.0], atol=1e-5)

        for bad_b in ([(np.inf, np.inf)], [(-np.inf, -np.inf)], [(False, True)]):
            with self.assertRaises(ValueError):
                minimize_adaptive_alm(
                    np.array([0.0]),
                    [],
                    lambda x: ALMPhysics(0.0, np.zeros(1), np.zeros(0), ()),
                    base_bounds=bad_b,
                )
        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                np.array([1.0]),
                [],
                lambda x: ALMPhysics(0.0, np.zeros(1), np.zeros(0), ()),
                variable_scales=[1e-310],
                base_bounds=[(0.0, 2.0)],
            )
        with self.assertRaises(ValueError):
            AdaptiveALMCheckpoint(
                x=np.array([0.0]),
                multipliers_physical=np.zeros(0),
                penalty_physical=1.0,
                relative_penalty=1.0,
                fixed_reference=1.0,
                previous_shifted_violation=0.0,
                completed_outer_iterations=0,
                total_inner_iterations=0,
                total_physics_evals=0,
                best_feasible_x=None,
                best_feasible_objective=42.0,
            )

        # #13: penalty refreshed, overflow guarded, and unscaled dual gate works.
        r_pen = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(1.0, np.zeros(1), np.array([0.5]), (np.zeros(1),)),
            AdaptiveALMSettings(max_outer_iterations=1, penalty_scale=4.0, relative_penalty_init=1.0),
        )
        self.assertAlmostEqual(r_pen.penalty, 4.0, places=12)
        self.assertAlmostEqual(r_pen.checkpoint.penalty_physical, 4.0, places=12)

        r_gate = minimize_adaptive_alm(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                1e-8 + 1e-7 * np.sin(float(x[0])),
                np.array([1e-7 * np.cos(float(x[0]))]),
                np.array([0.05]),
                (np.zeros(1),),
            ),
            AdaptiveALMSettings(
                max_outer_iterations=1,
                dynamic_reference=False,
                adaptive_penalty=False,
                use_dual_update_gate=True,
            ),
            initial_penalty=10.0,
        )
        self.assertTrue(r_gate.history[0].dual_updated)

    def test_extreme_scale_overflow_without_runtime_warnings(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self.assertEqual(_safe_l2_norm(np.full(4, 1e308)), np.inf)
            self.assertEqual(_safe_l2_norm(np.array([np.inf, 1e305])), np.inf)
            self.assertTrue(np.isnan(_safe_l2_norm(np.array([np.nan, 1e305]))))
            self.assertTrue(
                np.all(_safe_col_norms(np.full((4, 2), 1e308)) == np.inf)
            )
            col_nf = _safe_col_norms(np.array([[np.inf, np.nan], [1e305, 1e305]]))
            self.assertEqual(col_nf[0], np.inf)
            self.assertTrue(np.isnan(col_nf[1]))

            # Exact Codex d231ccc finding #2: overflowing penalty*constraint must
            # not leak NaN complementarity or inf stationarity diagnostics.
            p200 = lambda x: ALMPhysics(1e200, [0.0], [1e200 * x[0]], [[1e200]])
            with self.assertRaises(ValueError):
                minimize_adaptive_alm(
                    [1.0],
                    ["c"],
                    p200,
                    AdaptiveALMSettings(max_outer_iterations=1, max_physics_evals=2),
                )
            r_small_pen = minimize_adaptive_alm(
                [1.0],
                ["c"],
                p200,
                AdaptiveALMSettings(
                    max_outer_iterations=2,
                    max_physics_evals=5,
                    adaptive_penalty=False,
                ),
                initial_penalty=1e-100,
            )
            self.assertTrue(np.isfinite(r_small_pen.stationarity_norm))
            self.assertTrue(np.isfinite(r_small_pen.complementarity_gap))

            # Exact Codex d231ccc finding #3: AdaptiveALMResult and
            # AdaptiveALMOuterRecord enforce the input domain contract.
            r_ok = minimize_adaptive_alm(
                [0.0, 0.0],
                ["a"],
                lambda x: ALMPhysics(0.0, [0.0, 0.0], [0.0], ([0.0, 0.0],)),
            )
            for bad_kw in (
                {"x": [True, 0.0]},
                {"x": [float("nan"), 0.0]},
                {"constraint_names": {"a"}},
                {"stationarity_norm": float("inf")},
                {"complementarity_gap": float("nan")},
                {"history": set()},
            ):
                with self.assertRaises(ValueError):
                    replace(r_ok, **bad_kw)
            with self.assertRaises(ValueError):
                AdaptiveALMOuterRecord(
                    1, 1.0, 1.0, 1.0, 1.0, 0, 1, 1, 0.0, 0.0, 0.0, 0.0,
                    float("inf"), 0.0, False, 1, "0", "",
                )
            for use_gate in (False, True):
                for bounds in (None, [(0.0, 2.0)]):
                    res = minimize_adaptive_alm(
                        np.array([1.0]),
                        ("c0",),
                        lambda x: ALMPhysics(
                            1e-200,
                            np.array([1e155]),
                            np.array([0.1]),
                            (np.array([1.0]),),
                        ),
                        AdaptiveALMSettings(
                            reference_floor=1e-200,
                            use_dual_update_gate=use_gate,
                            max_outer_iterations=2,
                            max_physics_evals=5,
                        ),
                        base_bounds=bounds,
                    )
                    self.assertFalse(res.success)


if __name__ == "__main__":
    unittest.main()
