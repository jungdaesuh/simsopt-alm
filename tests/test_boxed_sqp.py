"""Tests for the standalone safeguarded trust-boxed SQP engine."""

from __future__ import annotations

import unittest
from typing import List, Tuple

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from simsopt_alm import ALMPhysics
from simsopt_alm.adaptive import AdaptiveALMSettings
from simsopt_alm.sqp import (
    HybridALMSQPResult,
    KKTWitness,
    SQPSettings,
    minimize_alm_sqp_hybrid,
    minimize_boxed_sqp,
    nonnegative_kkt_witness,
)


def _quadratic_physics(x: np.ndarray) -> ALMPhysics:
    shift = np.array([1.0, -0.5], dtype=float)
    return ALMPhysics(
        base_value=float(np.dot(x - shift, x - shift)),
        base_grad=2.0 * (x - shift),
        constraint_values=np.zeros(0),
        constraint_grads=(),
    )


class BoxedSQPTests(unittest.TestCase):
    def test_settings_reject_out_of_domain_values(self) -> None:
        for kwargs in (
            {"trust_radius_shrink": 1.0},
            {"trust_radius_grow": 1.0},
            {"trust_radius_init": 1e-3, "trust_radius_min": 1e-2},
            {"global_step_box": 0.0},
            {"max_physics_evals": 0},
            {"merit_penalty": -1.0},
            {"max_objective_drift": -1.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SQPSettings(**kwargs)

    def test_nonnegative_witness_is_physical_and_projected(self) -> None:
        grad = np.array([-1.0, 0.3])
        values = np.array([0.0, -1.0])
        rows = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        witness = nonnegative_kkt_witness(grad, values, rows)
        self.assertIsInstance(witness, KKTWitness)
        self.assertTrue(np.all(witness.multipliers >= 0.0))
        self.assertEqual(witness.active_indices, (0,))
        np.testing.assert_allclose(witness.multipliers, [1.0, 0.0])
        self.assertAlmostEqual(witness.stationarity_norm, 0.3, places=12)
        self.assertAlmostEqual(witness.complementarity_gap, 0.0, places=12)
        self.assertAlmostEqual(witness.max_violation, 0.0, places=12)
        with self.assertRaises(ValueError):
            witness.multipliers[0] = 2.0

        bounded = nonnegative_kkt_witness(
            np.array([2.0]),
            np.zeros(0),
            (),
            x=np.array([1.0]),
            base_bounds=[(1.0, None)],
        )
        self.assertEqual(bounded.stationarity_norm, 0.0)
        unbounded = nonnegative_kkt_witness(np.array([2.0]), np.zeros(0), ())
        self.assertEqual(unbounded.stationarity_norm, 2.0)

        empty = nonnegative_kkt_witness(np.zeros(2), np.zeros(0), ())
        self.assertEqual(empty.multipliers.shape, (0,))
        self.assertEqual(empty.max_violation, 0.0)

    def test_physics_cache_deduplicates_every_slsqp_callback(self) -> None:
        calls: List[Tuple[float, ...]] = []

        def physics(x):
            calls.append(tuple(float(value) for value in x))
            return _quadratic_physics(x)

        result = minimize_boxed_sqp(
            np.array([0.0, 0.0]),
            [],
            physics,
            SQPSettings(
                max_outer_steps=10,
                trust_radius_init=0.25,
                trust_radius_max=1.0,
                global_step_box=None,
            ),
        )
        self.assertEqual(result.n_physics_evals, len(calls))
        self.assertEqual(len(calls), len(set(calls)))
        self.assertLess(len(calls), 100)
        self.assertTrue(result.success, result.message)
        np.testing.assert_allclose(result.x, [1.0, -0.5], atol=1e-5)

    def test_global_box_bounds_every_trial_evaluation(self) -> None:
        seen: List[np.ndarray] = []

        def physics(x):
            seen.append(np.array(x, dtype=float, copy=True))
            return ALMPhysics(
                base_value=float((x[0] - 10.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 10.0)]),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        box = 0.25
        result = minimize_boxed_sqp(
            np.array([0.0]),
            [],
            physics,
            SQPSettings(
                max_outer_steps=8,
                trust_radius_init=0.5,
                trust_radius_max=1.0,
                global_step_box=box,
            ),
        )
        deviations = [abs(float(x[0])) for x in seen]
        self.assertLessEqual(max(deviations), box + 1e-12)
        self.assertLessEqual(abs(float(result.x[0])), box + 1e-12)
        self.assertLessEqual(abs(float(result.last_x[0])), box + 1e-12)
        self.assertFalse(result.success)
        self.assertEqual(result.termination_reason, "global_box_limited")

    def test_zero_gradient_topological_row_rejects_and_shrinks(self) -> None:
        def physics(x):
            outside = 1.0 if float(x[0]) < 0.0 else -1.0
            return ALMPhysics(
                base_value=float((x[0] + 1.0) ** 2 + (x[1] - 0.5) ** 2),
                base_grad=np.array(
                    [2.0 * (x[0] + 1.0), 2.0 * (x[1] - 0.5)]
                ),
                constraint_values=np.array([outside]),
                constraint_grads=(np.zeros(2),),
            )

        def topology(x):
            return bool(x[0] >= 0.0), "x0 must stay nonnegative"

        start = np.array([1.0, 0.5])
        settings = SQPSettings(
            max_outer_steps=80,
            trust_radius_init=0.5,
            trust_radius_min=1e-5,
            trust_radius_shrink=0.5,
            trust_radius_grow=1.5,
            global_step_box=None,
        )
        result = minimize_boxed_sqp(
            start,
            ["topological_region"],
            physics,
            settings,
            topological_constraint_indices=(0,),
            topological_check_fn=topology,
        )
        self.assertGreaterEqual(float(result.x[0]), -1e-12)
        self.assertTrue(result.topological_ok)
        self.assertLessEqual(float(result.constraint_values[0]), 0.0)
        self.assertTrue(
            any(
                (not record.accepted) and "topolog" in record.reason.lower()
                for record in result.history
            ),
            [record.reason for record in result.history],
        )
        radii = [record.trust_radius for record in result.history]
        self.assertLess(min(radii), settings.trust_radius_init)

        raw = scipy_minimize(
            lambda x: float((x[0] + 1.0) ** 2 + (x[1] - 0.5) ** 2),
            start,
            jac=lambda x: np.array(
                [2.0 * (x[0] + 1.0), 2.0 * (x[1] - 0.5)]
            ),
            method="SLSQP",
            options={"maxiter": 100, "ftol": 1e-12},
        )
        self.assertLess(float(raw.x[0]), -0.5)

    def test_constraint_margins_hold_against_true_constraint(self) -> None:
        def physics(x):
            return ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 2.0)]),
                constraint_values=np.array([float(x[0] - 1.0)]),
                constraint_grads=(np.array([1.0]),),
            )

        margin = 0.1
        result = minimize_boxed_sqp(
            np.array([0.0]),
            ["x0_upper"],
            physics,
            SQPSettings(
                max_outer_steps=30,
                trust_radius_init=0.5,
                trust_radius_max=2.0,
                global_step_box=None,
            ),
            constraint_margins=margin,
        )
        self.assertLessEqual(
            float(result.constraint_values[0]), -margin + 1e-6, result.message
        )
        self.assertLessEqual(float(result.hard_constraint_values[0]), 1e-6)

    def test_all_topological_rows_and_no_smooth_constraints(self) -> None:
        def physics(x):
            return ALMPhysics(
                base_value=float((x[0] - 1.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 1.0)]),
                constraint_values=np.array([-1.0, -2.0]),
                constraint_grads=(np.zeros(1), np.zeros(1)),
            )

        result = minimize_boxed_sqp(
            np.array([0.0]),
            ["first_integer", "second_integer"],
            physics,
            SQPSettings(
                max_outer_steps=15,
                trust_radius_init=0.5,
                trust_radius_max=2.0,
                global_step_box=None,
            ),
            topological_constraint_indices=(0, 1),
        )
        np.testing.assert_allclose(result.x, [1.0], atol=1e-5)
        self.assertTrue(result.topological_ok)
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.kkt_witness.multipliers.shape, (2,))
        self.assertTrue(np.all(result.kkt_witness.multipliers == 0.0))

    def test_budget_is_hard_and_initial_convergence_is_certified(self) -> None:
        def linear(x):
            return ALMPhysics(
                base_value=float((x[0] - 5.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 5.0)]),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        result = minimize_boxed_sqp(
            np.array([0.0]),
            [],
            linear,
            SQPSettings(max_physics_evals=2, max_outer_steps=10),
        )
        self.assertLessEqual(result.n_physics_evals, 2)
        self.assertEqual(result.termination_reason, "physics_budget_exhausted")

        def optimum(x):
            return ALMPhysics(
                base_value=float(x[0] ** 2),
                base_grad=np.array([2.0 * x[0]]),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        converged = minimize_boxed_sqp(np.array([0.0]), [], optimum)
        self.assertTrue(converged.success)
        self.assertEqual(converged.termination_reason, "converged")
        self.assertEqual(converged.outer_steps, 0)

    def test_invalid_inputs_are_rejected_loudly(self) -> None:
        with self.assertRaises(ValueError):
            minimize_boxed_sqp(
                np.array([0.0]),
                [],
                _quadratic_physics,
                base_bounds=[(1.0, -1.0)],
            )
        with self.assertRaises(ValueError):
            minimize_boxed_sqp(
                np.array([0.0]),
                ["c"],
                _quadratic_physics,
                constraint_margins=-1.0,
            )
        with self.assertRaises(ValueError):
            minimize_boxed_sqp(
                np.array([np.nan]), [], _quadratic_physics
            )
        with self.assertRaises(ValueError):
            minimize_boxed_sqp(
                np.array([0.0]),
                [],
                _quadratic_physics,
                topological_constraint_indices=(0,),
            )

    def test_result_arrays_are_read_only_copies(self) -> None:
        result = minimize_boxed_sqp(
            np.array([0.0, 0.0]), [], _quadratic_physics
        )
        with self.assertRaises(ValueError):
            result.x[0] = 99.0
        with self.assertRaises(ValueError):
            result.last_x[0] = 99.0

    def test_hybrid_alm_sqp_polishes_and_honors_total_budget(self) -> None:
        def problem(x: np.ndarray) -> ALMPhysics:
            # min (x0 - 2)^2 + (x1 - 2)^2 s.t. x0 + x1 - 2 <= 0 -> (1, 1), f = 2
            f = float((x[0] - 2.0) ** 2 + (x[1] - 2.0) ** 2)
            grad = np.array([2.0 * (x[0] - 2.0), 2.0 * (x[1] - 2.0)])
            g = np.array([x[0] + x[1] - 2.0])
            return ALMPhysics(
                base_value=f,
                base_grad=grad,
                constraint_values=g,
                constraint_grads=(np.array([1.0, 1.0]),),
            )

        hybrid = minimize_alm_sqp_hybrid(
            np.array([2.5, -0.5]),
            ["sum_cap"],
            problem,
            alm_settings=AdaptiveALMSettings(max_outer_iterations=3, inner_maxiter_per_outer=8),
            sqp_settings=SQPSettings(max_outer_steps=8, slsqp_maxiter_per_step=15),
            max_physics_evals=60,
            alm_eval_fraction=0.5,
        )
        self.assertIsInstance(hybrid, HybridALMSQPResult)
        self.assertLessEqual(hybrid.n_physics_evals, 60)
        self.assertLessEqual(hybrid.hard_max_violation, 1e-6)
        self.assertAlmostEqual(hybrid.objective, 2.0, places=5)
        np.testing.assert_allclose(hybrid.x, [1.0, 1.0], atol=1e-4)
        self.assertIsNotNone(hybrid.sqp_result)

    def test_anisotropic_variable_scales_and_base_bounds_converge(self) -> None:
        # Regression for R1-01 (missing *scales on objective grad) and R1-02 (physical bounds in z-space).
        def scaled_problem(x: np.ndarray) -> ALMPhysics:
            # min (x0 - 0.8)^2 + 100*(x1 - 0.05)^2 s.t. x0 + 2*x1 - 0.8 <= 0
            # with x0 in [-1, 1], x1 in [-0.2, 0.2], scales = [1.0, 0.01].
            f = float((x[0] - 0.8) ** 2 + 100.0 * (x[1] - 0.05) ** 2)
            grad = np.array([2.0 * (x[0] - 0.8), 200.0 * (x[1] - 0.05)])
            g = np.array([x[0] + 2.0 * x[1] - 0.8])
            return ALMPhysics(
                base_value=f,
                base_grad=grad,
                constraint_values=g,
                constraint_grads=(np.array([1.0, 2.0]),),
            )

        res = minimize_boxed_sqp(
            np.array([0.0, 0.0]),
            ["lin"],
            scaled_problem,
            SQPSettings(
                max_outer_steps=15,
                trust_radius_init=2.0,
                trust_radius_max=10.0,
                global_step_box=None,
            ),
            variable_scales=np.array([1.0, 0.01]),
            base_bounds=[(-1.0, 1.0), (-0.2, 0.2)],
        )
        # Analytic KKT optimum: 2(x0-0.8)+lam=0, 200(x1-0.05)+2*lam=0, x0+2*x1=0.8
        # -> x0 = 0.8 - 0.5*lam, x1 = 0.05 - 0.01*lam -> 0.9 - 0.52*lam = 0.8 -> lam = 0.1/0.52
        lam_star = 0.1 / 0.52
        x_star = np.array([0.8 - 0.5 * lam_star, 0.05 - 0.01 * lam_star])
        self.assertTrue(res.success, res.message)
        np.testing.assert_allclose(res.x, x_star, atol=1e-5)
        self.assertLessEqual(res.hard_max_violation, 1e-6)

    def test_tiny_objective_warm_start_does_not_stop_early(self) -> None:
        # Regression for R1-04: |f| ~ 1e-8 with ||grad|| ~ 1e-7 must not declare early convergence.
        def tiny_problem(x: np.ndarray) -> ALMPhysics:
            f = 1e-8 * float((x[0] - 1.0) ** 2 + 1.0)
            grad = np.array([2e-8 * (x[0] - 1.0)])
            return ALMPhysics(
                base_value=f,
                base_grad=grad,
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        res = minimize_boxed_sqp(
            np.array([0.0]),
            [],
            tiny_problem,
            SQPSettings(max_outer_steps=10, global_step_box=None),
        )
        self.assertTrue(res.success, res.message)
        self.assertGreater(res.outer_steps, 0)
        np.testing.assert_allclose(res.x, [1.0], atol=1e-5)

    def test_topological_barrier_without_kkt_stationarity_is_not_converged(self) -> None:
        # Regression for R1-06: hitting trust_radius_min at a non-stationary barrier must not report success=True.
        def barrier(x: np.ndarray) -> ALMPhysics:
            return ALMPhysics(
                base_value=float((x[0] + 1.0) ** 2),
                base_grad=np.array([2.0 * (x[0] + 1.0)]),
                constraint_values=np.array([1.0 if x[0] < 0.0 else -1.0]),
                constraint_grads=(np.zeros(1),),
            )

        res = minimize_boxed_sqp(
            np.array([0.05]),
            ["topo"],
            barrier,
            SQPSettings(max_outer_steps=40, trust_radius_init=0.2, trust_radius_min=1e-4, global_step_box=None),
            topological_constraint_indices=(0,),
        )
        self.assertFalse(res.success)
        self.assertEqual(res.termination_reason, "topology_limited")
        self.assertGreaterEqual(float(res.x[0]), -1e-12)


if __name__ == "__main__":
    unittest.main()
