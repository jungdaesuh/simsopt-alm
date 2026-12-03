"""Tests for the standalone safeguarded trust-boxed SQP engine."""

from __future__ import annotations

import unittest
from unittest.mock import patch
from typing import List, Tuple
import warnings

import numpy as np
from scipy.optimize import Bounds, minimize as scipy_minimize

from simsopt_alm import ALMPhysics
from simsopt_alm.adaptive import AdaptiveALMSettings, minimize_adaptive_alm
from simsopt_alm.sqp import (
    HybridALMSQPResult,
    KKTWitness,
    SQPSettings,
    _exact_dot,
    _exact_fsum,
    _prefer_sqp_candidate,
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

    def test_hybrid_forwards_margins_topology_and_inner_callback(self) -> None:
        def problem(x: np.ndarray) -> ALMPhysics:
            value = float(x[0])
            return ALMPhysics(
                base_value=(value - 2.0) ** 2,
                base_grad=np.array([2.0 * (value - 2.0)]),
                constraint_values=np.array([value - 1.0, value - 0.8]),
                constraint_grads=(np.array([1.0]), np.array([1.0])),
            )

        seen: List[np.ndarray] = []
        hybrid = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            ["smooth_cap", "topo_cap"],
            problem,
            alm_settings=AdaptiveALMSettings(
                max_outer_iterations=6, inner_maxiter_per_outer=15
            ),
            sqp_settings=SQPSettings(
                max_outer_steps=12,
                slsqp_maxiter_per_step=20,
                trust_radius_init=0.5,
                trust_radius_max=2.0,
                global_step_box=None,
            ),
            max_physics_evals=80,
            alm_eval_fraction=0.5,
            variable_scales=np.array([2.0]),
            constraint_margins=np.array([0.1, 0.1]),
            topological_constraint_indices=(1,),
            inner_callback=seen.append,
        )
        self.assertIsNotNone(hybrid.sqp_result)
        self.assertGreater(len(seen), 0)
        self.assertTrue(all(np.all(np.isfinite(point)) for point in seen))
        # Callback points are physical, not the scaled z-space iterates.
        self.assertTrue(any(abs(float(point[0])) >= 0.6 for point in seen))
        alm = hybrid.alm_result
        sqp = hybrid.sqp_result
        self.assertIsNotNone(sqp)
        self.assertLessEqual(float(alm.hard_constraint_values[0]), -0.09)
        self.assertLessEqual(float(alm.hard_constraint_values[1]), 1e-6)
        self.assertLessEqual(float(sqp.hard_constraint_values[0]), -0.09)
        self.assertLessEqual(float(sqp.hard_constraint_values[1]), 1e-6)
        self.assertLessEqual(float(hybrid.x[0]), 0.8 + 1e-4)

    def test_hybrid_fallback_prefers_topological_ok_over_smaller_violation(
        self,
    ) -> None:
        def problem(x: np.ndarray) -> ALMPhysics:
            value = float(x[0])
            return ALMPhysics(
                base_value=(value - 2.0) ** 2,
                base_grad=np.array([2.0 * (value - 2.0)]),
                constraint_values=np.array([value - 5.0]),
                constraint_grads=(np.array([1.0]),),
                extras={
                    "hard_signed_constraint_values": np.array(
                        [0.5 + 0.001 * (value + 1.0) ** 2]
                    )
                },
            )

        def topology(x: np.ndarray) -> Tuple[bool, str]:
            return bool(x[0] >= 0.0), "x0 must stay nonnegative"

        hybrid = minimize_alm_sqp_hybrid(
            np.array([-1.0]),
            ["hard"],
            problem,
            alm_settings=AdaptiveALMSettings(
                max_outer_iterations=4, inner_maxiter_per_outer=5
            ),
            sqp_settings=SQPSettings(
                max_outer_steps=15,
                slsqp_maxiter_per_step=20,
                trust_radius_init=2.0,
                trust_radius_max=2.0,
                global_step_box=None,
                merit_penalty=0.0,
            ),
            max_physics_evals=40,
            alm_eval_fraction=0.025,
            topological_check_fn=topology,
        )
        self.assertEqual(hybrid.selected, "sqp")
        self.assertTrue(hybrid.topological_ok)
        self.assertFalse(hybrid.success)
        self.assertIsNotNone(hybrid.sqp_result)
        self.assertLess(
            float(hybrid.alm_result.hard_max_violation),
            float(hybrid.sqp_result.hard_max_violation),
        )
        self.assertLess(float(hybrid.alm_result.x[0]), 0.0)
        self.assertGreaterEqual(float(hybrid.sqp_result.x[0]), 0.0)
        self.assertLessEqual(hybrid.n_physics_evals, 40)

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

    def test_inner_callback_receives_physical_accepted_copies(self) -> None:
        seen: List[np.ndarray] = []

        def remember(x: np.ndarray) -> None:
            seen.append(np.array(x, dtype=float, copy=True))
            # A caller mutating its copy must not corrupt the solver state.
            x[:] = 123456.0

        def scaled_problem(x: np.ndarray) -> ALMPhysics:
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
            inner_callback=remember,
        )
        self.assertTrue(res.success, res.message)
        self.assertGreater(res.accepted_steps, 0)
        self.assertEqual(len(seen), res.accepted_steps)
        np.testing.assert_array_equal(seen[-1], res.last_x)
        for point in seen:
            self.assertLessEqual(abs(float(point[0])), 1.0 + 1e-12)
            self.assertLessEqual(abs(float(point[1])), 0.2 + 1e-12)
        lam_star = 0.1 / 0.52
        np.testing.assert_allclose(
            res.x,
            [0.8 - 0.5 * lam_star, 0.05 - 0.01 * lam_star],
            atol=1e-5,
        )

        with self.assertRaises(ValueError):
            minimize_boxed_sqp(
                np.array([0.0]),
                [],
                _quadratic_physics,
                inner_callback=123,
            )

    def test_hybrid_candidate_selection_priorities(self) -> None:
        def choose(
            alm_margined: bool,
            sqp_margined: bool,
            alm_physical: bool = True,
            sqp_physical: bool = True,
            alm_topo: bool = True,
            sqp_topo: bool = True,
            alm_objective: float = 1.0,
            sqp_objective: float = 2.0,
            alm_success: bool = True,
            sqp_success: bool = True,
            alm_hard: float = 0.0,
            sqp_hard: float = 0.0,
            alm_eff: float = 0.0,
            sqp_eff: float = 0.0,
        ) -> bool:
            return _prefer_sqp_candidate(
                alm_margined_ok=alm_margined,
                sqp_margined_ok=sqp_margined,
                alm_physical_ok=alm_physical,
                sqp_physical_ok=sqp_physical,
                alm_topo_ok=alm_topo,
                sqp_topo_ok=sqp_topo,
                alm_objective=alm_objective,
                sqp_objective=sqp_objective,
                alm_success=alm_success,
                sqp_success=sqp_success,
                alm_hard_max_violation=alm_hard,
                sqp_hard_max_violation=sqp_hard,
                alm_eff_viol=alm_eff,
                sqp_eff_viol=sqp_eff,
            )

        # Both margined-certified: lower objective wins, then successful SQP.
        self.assertFalse(choose(True, True))
        self.assertTrue(choose(True, True, alm_objective=2.0, sqp_objective=1.0))
        self.assertTrue(
            choose(
                True,
                True,
                alm_objective=1.0,
                sqp_objective=1.0,
                alm_success=False,
                sqp_success=True,
            )
        )
        # Only one margined-certified: it wins even with a worse objective.
        self.assertTrue(
            choose(
                False,
                True,
                alm_objective=0.1,
                sqp_objective=10.0,
            )
        )
        self.assertFalse(
            choose(
                True,
                False,
                alm_objective=10.0,
                sqp_objective=0.1,
            )
        )
        # Neither margined: lower objective among physically certified.
        self.assertTrue(
            choose(
                False,
                False,
                alm_objective=2.0,
                sqp_objective=1.0,
            )
        )
        self.assertFalse(
            choose(
                False,
                False,
                alm_objective=1.0,
                sqp_objective=2.0,
            )
        )
        # Only one physically certified.
        self.assertTrue(
            choose(
                False,
                False,
                alm_physical=False,
                sqp_physical=True,
                alm_objective=0.1,
                sqp_objective=10.0,
            )
        )
        self.assertFalse(
            choose(
                False,
                False,
                alm_physical=True,
                sqp_physical=False,
                alm_objective=10.0,
                sqp_objective=0.1,
            )
        )
        # Neither certified: topological validity beats a smaller violation.
        self.assertTrue(
            choose(
                False,
                False,
                alm_physical=False,
                sqp_physical=False,
                alm_topo=False,
                sqp_topo=True,
                alm_objective=0.1,
                sqp_objective=10.0,
                alm_hard=0.1,
                sqp_hard=1.0,
                alm_eff=0.1,
                sqp_eff=1.0,
            )
        )
        self.assertFalse(
            choose(
                False,
                False,
                alm_physical=False,
                sqp_physical=False,
                alm_topo=True,
                sqp_topo=False,
                alm_objective=10.0,
                sqp_objective=0.1,
                alm_hard=1.0,
                sqp_hard=0.1,
                alm_eff=1.0,
                sqp_eff=0.1,
            )
        )
        # Same topological status: smaller effective violation, then hard violation.
        self.assertTrue(
            choose(
                False,
                False,
                alm_physical=False,
                sqp_physical=False,
                alm_hard=0.1,
                sqp_hard=1.0,
                alm_eff=0.2,
                sqp_eff=0.1,
            )
        )
        self.assertFalse(
            choose(
                False,
                False,
                alm_physical=False,
                sqp_physical=False,
                alm_hard=0.1,
                sqp_hard=1.0,
                alm_eff=0.1,
                sqp_eff=0.2,
            )
        )
        self.assertTrue(
            choose(
                False,
                False,
                alm_physical=False,
                sqp_physical=False,
                alm_hard=0.3,
                sqp_hard=0.1,
                alm_eff=0.2,
                sqp_eff=0.2,
            )
        )
        self.assertFalse(
            choose(
                False,
                False,
                alm_physical=False,
                sqp_physical=False,
                alm_hard=0.3,
                sqp_hard=0.3,
                alm_eff=0.2,
                sqp_eff=0.2,
            )
        )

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

    def test_sqp_margins_in_convergence_merit_and_incumbent(self) -> None:
        # Regression for R2-01: SQP must enforce constraint_margins in convergence,
        # merit, and incumbent selection.
        def prob_quad(x: np.ndarray) -> ALMPhysics:
            return ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 2.0)]),
                constraint_values=np.array([x[0] - 1.0]),
                constraint_grads=(np.array([1.0]),),
            )

        res = minimize_boxed_sqp(
            np.array([0.95]),
            ["g"],
            prob_quad,
            SQPSettings(max_outer_steps=15, global_step_box=None),
            constraint_margins=[0.1],
        )
        self.assertTrue(res.success, res.message)
        self.assertLessEqual(float(res.x[0]), 0.9 + 1e-5)

        # Merit must allow moving from unmargined 0.95 to margined 0.90.
        def prob_near(x: np.ndarray) -> ALMPhysics:
            return ALMPhysics(
                base_value=float((x[0] - 0.94) ** 2),
                base_grad=np.array([2.0 * (x[0] - 0.94)]),
                constraint_values=np.array([x[0] - 1.0]),
                constraint_grads=(np.array([1.0]),),
            )

        res_near = minimize_boxed_sqp(
            np.array([0.95]),
            ["g"],
            prob_near,
            SQPSettings(max_outer_steps=15, global_step_box=None),
            constraint_margins=[0.1],
        )
        self.assertTrue(res_near.success, res_near.message)
        self.assertLessEqual(float(res_near.x[0]), 0.9 + 1e-5)

        # Narrow trust radius requiring multiple partial-feasibility steps.
        res_narrow = minimize_boxed_sqp(
            np.array([0.95]),
            ["g"],
            prob_near,
            SQPSettings(
                max_outer_steps=15,
                trust_radius_init=0.02,
                trust_radius_max=0.02,
                global_step_box=None,
            ),
            constraint_margins=[0.1],
        )
        self.assertTrue(res_narrow.success, res_narrow.message)
        self.assertLessEqual(float(res_narrow.x[0]), 0.9 + 1e-5)

    def test_sqp_honors_hard_violation_channel_and_excludes_topo_surrogate(self) -> None:
        # Regression for R2-02 & R2-03.
        def hard_viol_channel(x: np.ndarray) -> ALMPhysics:
            return ALMPhysics(
                base_value=float(x[0] ** 2),
                base_grad=np.array([2.0 * x[0]]),
                constraint_values=np.array([-0.1]),
                constraint_grads=(np.zeros(1),),
                extras={
                    "hard_signed_constraint_values": np.array([-0.1]),
                    "hard_violation_values": np.array([0.02]),
                },
            )

        res_hv = minimize_boxed_sqp(
            np.array([0.0]),
            ["g"],
            hard_viol_channel,
            SQPSettings(max_outer_steps=2, global_step_box=None),
        )
        self.assertFalse(res_hv.success)
        self.assertGreaterEqual(res_hv.hard_max_violation, 0.02 - 1e-12)

        def topo_surrogate(x: np.ndarray) -> ALMPhysics:
            return ALMPhysics(
                base_value=float((x[0] - 1.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 1.0)]),
                constraint_values=np.array([float(x[0])]),
                constraint_grads=(np.array([1.0]),),
                extras={"hard_signed_constraint_values": np.array([-1.0])},
            )

        res_ts = minimize_boxed_sqp(
            np.array([0.0]),
            ["topo"],
            topo_surrogate,
            SQPSettings(max_outer_steps=10, global_step_box=None),
            topological_constraint_indices=(0,),
        )
        self.assertTrue(res_ts.success, res_ts.message)
        self.assertAlmostEqual(float(res_ts.x[0]), 1.0, places=4)
        self.assertEqual(float(res_ts.kkt_witness.multipliers[0]), 0.0)

    def test_sqp_and_hybrid_validation_dimension_clipping_and_unusable_flags(self) -> None:
        # Regression for R2-05, R2-06, R2-07, R2-09, R2-10.
        # R2-07: dimension 5001 (up to 10000) succeeds.
        zeros_5001 = np.zeros(5001, dtype=float)
        res_big = minimize_boxed_sqp(
            zeros_5001,
            [],
            lambda x: ALMPhysics(
                base_value=0.0,
                base_grad=np.zeros_like(x),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            ),
            SQPSettings(max_outer_steps=2, global_step_box=None),
        )
        self.assertTrue(res_big.success, res_big.message)

        # R2-10: fixed coordinate round-trip stays strictly within physical bounds.
        fixed = 0.9860894628834065
        res_clip = minimize_boxed_sqp(
            np.array([fixed]),
            ["topo"],
            lambda x: ALMPhysics(
                base_value=0.0,
                base_grad=np.zeros(1),
                constraint_values=np.array([float(x[0] - fixed)]),
                constraint_grads=(np.array([1.0]),),
            ),
            SQPSettings(max_outer_steps=2, global_step_box=None),
            variable_scales=np.array([1.0 / 9.0]),
            base_bounds=[(fixed, fixed)],
            topological_constraint_indices=(0,),
        )
        self.assertTrue(res_clip.success, res_clip.message)
        self.assertTrue(res_clip.topological_ok)
        self.assertEqual(float(res_clip.x[0]), fixed)

        # R2-06: hybrid enforces topological_check_fn during the ALM phase too.
        res_hyb_topo = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            [],
            lambda x: ALMPhysics(
                base_value=float((x[0] - 0.6) ** 2),
                base_grad=np.array([2.0 * (x[0] - 0.6)]),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            ),
            max_physics_evals=40,
            topological_check_fn=lambda x: (bool(x[0] <= 0.5), "wall"),
        )
        self.assertTrue(res_hyb_topo.topological_ok)
        self.assertLessEqual(float(res_hyb_topo.x[0]), 0.5 + 1e-12)

        # R2-05: unusable flag (including np.bool_(False)) prevents SQP acceptance.
        for bad_val in (False, np.bool_(False)):
            with self.subTest(bad_val=bad_val):
                res_flag = minimize_boxed_sqp(
                    np.array([0.0]),
                    [],
                    lambda x, bv=bad_val: ALMPhysics(
                        base_value=float((x[0] - 0.6) ** 2),
                        base_grad=np.array([2.0 * (x[0] - 0.6)]),
                        constraint_values=np.zeros(0),
                        constraint_grads=(),
                        extras={"search_step_success": bv} if float(x[0]) > 0.5 else {},
                    ),
                    SQPSettings(max_outer_steps=10, global_step_box=None),
                )
                self.assertLessEqual(float(res_flag.x[0]), 0.5 + 1e-12)

        # R2-09: entry validation rejects str names, non-str names, 2D grads, bad topo return.
        with self.assertRaises(ValueError):
            minimize_boxed_sqp(np.array([0.0]), "g", _quadratic_physics)
        with self.assertRaises(ValueError):
            minimize_boxed_sqp(
                np.array([0.0]),
                [],
                lambda x: ALMPhysics(0.0, np.zeros((1, 1)), np.zeros(0), ()),
            )
        calls = [0]

        def count_phys(x):
            calls[0] += 1
            return _quadratic_physics(x)

        with self.assertRaises(ValueError):
            minimize_alm_sqp_hybrid(np.array([0.0]), [1], count_phys)
        self.assertEqual(calls[0], 0)
        with self.assertRaises(ValueError):
            minimize_alm_sqp_hybrid(
                np.array([0.0]),
                [],
                lambda x: ALMPhysics(0.0, np.zeros(1), np.zeros(0), ()),
                max_physics_evals=1,
                topological_check_fn=lambda x: ("bad", "bad"),
            )


class KKTWitnessAndHybridRegressionTests(unittest.TestCase):
    def test_converged_iterate_is_not_replaced_by_lower_objective_incumbent(
        self,
    ) -> None:
        # P1: the KKT-converged iterate must beat a slightly infeasible,
        # marginally lower-objective warm-start incumbent.
        def physics(x):
            return ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2 + x[1] ** 2),
                base_grad=np.array(
                    [2.0 * (x[0] - 2.0), 2.0 * x[1]]
                ),
                constraint_values=np.array([float(x[0] - 1.0)]),
                constraint_grads=(np.array([1.0, 0.0]),),
            )

        result = minimize_boxed_sqp(
            np.array([1.0 + 5e-7, 1e-4]),
            ["c"],
            physics,
            SQPSettings(max_outer_steps=20, global_step_box=None),
        )
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.termination_reason, "converged")
        self.assertFalse(result.restored_best_feasible)
        np.testing.assert_array_equal(result.x, result.last_x)
        np.testing.assert_allclose(result.x, [1.0, 0.0], atol=1e-6)

    def test_hybrid_selects_margined_sqp_over_smooth_infeasible_alm(
        self,
    ) -> None:
        # P2: ALM stops at x=0.84 where hard+0.1<=0 but smooth+0.1>0; SQP
        # drives smooth+0.1<=0 to x=0.75 where both channels agree.
        def physics(x):
            smooth = float(x[0] - 0.85)
            hard = smooth - 2.0 * max(0.0, float(x[0]) - 0.79)
            return ALMPhysics(
                base_value=float((x[0] - 0.94) ** 2),
                base_grad=np.array([2.0 * (x[0] - 0.94)]),
                constraint_values=np.array([smooth]),
                constraint_grads=(np.array([1.0]),),
                extras={
                    "hard_signed_constraint_values": np.array([hard]),
                    "hard_violation_values": np.array([max(hard, 0.0)]),
                },
            )

        result = minimize_alm_sqp_hybrid(
            np.array([0.84]),
            ["g"],
            physics,
            alm_settings=AdaptiveALMSettings(max_physics_evals=1),
            sqp_settings=SQPSettings(
                max_outer_steps=20, global_step_box=None
            ),
            constraint_margins=0.1,
            max_physics_evals=40,
        )
        self.assertEqual(result.selected, "sqp")
        self.assertTrue(result.success, result.termination_reason)
        self.assertGreater(
            float(result.alm_result.constraint_values[0]) + 0.1,
            1e-6,
        )
        self.assertLessEqual(
            float(result.sqp_result.constraint_values[0]) + 0.1,
            1e-6,
        )
        np.testing.assert_allclose(result.x, [0.75], atol=1e-5)

    def test_hybrid_topological_surrogate_does_not_break_margined_gate(
        self,
    ) -> None:
        # The topological smooth surrogate is +0.1 while its hard value is
        # -1.0; the surrogate must not mark the candidate margin-infeasible.
        def physics(x):
            return ALMPhysics(
                base_value=float(1.0 + x[0] ** 2),
                base_grad=np.array([2.0 * x[0]]),
                constraint_values=np.array([-1.0, 0.1]),
                constraint_grads=(np.zeros(1), np.zeros(1)),
                extras={
                    "hard_signed_constraint_values": np.array(
                        [-1.0, -1.0]
                    )
                },
            )

        result = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            ["smooth", "topo"],
            physics,
            constraint_margins=0.1,
            topological_constraint_indices=(1,),
            max_physics_evals=40,
        )
        self.assertTrue(result.topological_ok)
        self.assertTrue(result.success, result.termination_reason)

    def test_kkt_witness_row_order_independent_on_tied_slacks(self) -> None:
        # P3: both orderings admit the same zero-complementarity witness.
        grad = np.array([-2.0])
        rows = (np.array([1.0]), np.array([1.0]))
        outcomes = []
        for order in (0, 1):
            if order == 0:
                values = np.array([-1e-5, 0.0])
            else:
                values = np.array([0.0, -1e-5])

            def physics(x, order=order):
                if order == 0:
                    constraint_values = np.array(
                        [x[0] - 1.0 - 1e-5, x[0] - 1.0]
                    )
                else:
                    constraint_values = np.array(
                        [x[0] - 1.0, x[0] - 1.0 - 1e-5]
                    )
                return ALMPhysics(
                    base_value=float((x[0] - 2.0) ** 2),
                    base_grad=np.array([2.0 * (x[0] - 2.0)]),
                    constraint_values=constraint_values,
                    constraint_grads=(
                        np.array([1.0]),
                        np.array([1.0]),
                    ),
                )

            witness = nonnegative_kkt_witness(grad, values, rows)
            result = minimize_boxed_sqp(
                np.array([1.0]),
                ["a", "b"],
                physics,
                SQPSettings(max_outer_steps=20, global_step_box=None),
            )
            self.assertTrue(result.success, result.message)
            self.assertTrue(result.termination_reason == "converged")
            self.assertAlmostEqual(witness.complementarity_gap, 0.0)
            self.assertAlmostEqual(
                result.kkt_witness.complementarity_gap, 0.0
            )
            self.assertAlmostEqual(
                witness.stationarity_norm,
                result.kkt_witness.stationarity_norm,
                places=9,
            )
            outcomes.append(
                (
                    witness.stationarity_norm,
                    witness.complementarity_gap,
                    result.success,
                )
            )
        np.testing.assert_allclose(outcomes[0], outcomes[1], atol=1e-9)

    def test_kkt_witness_unequal_slacks_selects_tighter_row(self) -> None:
        grad = np.array([-2.0])
        rows = (np.array([1.0]), np.array([1.0]))
        for order in (0, 1):
            if order == 0:
                values = np.array([-1e-5, -1e-9])
                tight_index = 1
            else:
                values = np.array([-1e-9, -1e-5])
                tight_index = 0
            witness = nonnegative_kkt_witness(grad, values, rows)
            self.assertAlmostEqual(
                witness.complementarity_gap, 2e-9, places=12
            )
            self.assertGreater(witness.multipliers[tight_index], 1.9)
            self.assertAlmostEqual(
                witness.multipliers[1 - tight_index], 0.0
            )

    def test_kkt_witness_near_parallel_rows_joint_certificate(self) -> None:
        grad = np.array([-2.0, -2e-7])
        values = np.array([-1e-4, 0.0])
        rows = (
            np.array([1.0, 1e-7]),
            np.array([1.0, 0.0]),
        )
        witness = nonnegative_kkt_witness(
            grad,
            values,
            rows,
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertLessEqual(witness.stationarity_norm, 1e-6)
        self.assertLessEqual(witness.complementarity_gap, 1e-6)

        def physics(x):
            return ALMPhysics(
                base_value=1.0,
                base_grad=grad,
                constraint_values=values,
                constraint_grads=rows,
            )

        result = minimize_boxed_sqp(
            np.array([1.0, 0.0]),
            ["a", "b"],
            physics,
            SQPSettings(max_outer_steps=5, global_step_box=None),
        )
        self.assertTrue(result.success, result.message)
        self.assertEqual(result.termination_reason, "converged")

    def test_kkt_witness_respects_multi_slack_complementarity_budget(
        self,
    ) -> None:
        grad = np.array([-0.016, -0.016])
        values = np.array([-1e-4, -1e-4])
        rows = (
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
        )
        # Each individual cap is 0.01 but the required multipliers sum to
        # 0.032, so only the joint budget can produce a <= 1e-6 witness.
        witness = nonnegative_kkt_witness(
            grad,
            values,
            rows,
            stationarity_tol=0.02,
            complementarity_tol=1e-6,
        )
        self.assertLessEqual(witness.complementarity_gap, 1e-6)
        self.assertLessEqual(witness.stationarity_norm, 0.02)
        # Without enough stationarity budget no joint witness may be claimed.
        strict = nonnegative_kkt_witness(
            grad,
            values,
            rows,
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertGreater(strict.complementarity_gap, 1e-6)

        # A point whose gradient cannot be represented at all stays failed.
        def non_kkt(x):
            return ALMPhysics(
                base_value=1.0,
                base_grad=np.array([1.0]),
                constraint_values=np.array([0.0]),
                constraint_grads=(np.array([0.0]),),
            )

        failed = minimize_boxed_sqp(
            np.array([0.0]),
            ["g"],
            non_kkt,
            SQPSettings(max_outer_steps=5, global_step_box=None),
        )
        self.assertFalse(failed.success)

    def test_kkt_witness_active_bound_beats_parallel_slack(self) -> None:
        witness = nonnegative_kkt_witness(
            np.array([2.0]),
            np.array([-1e-5]),
            (np.array([1.0]),),
            x=np.array([0.0]),
            base_bounds=[(0.0, None)],
        )
        self.assertEqual(float(witness.multipliers[0]), 0.0)
        self.assertEqual(witness.complementarity_gap, 0.0)
        self.assertAlmostEqual(witness.stationarity_norm, 0.0)

        def physics(x):
            return ALMPhysics(
                base_value=1.0,
                base_grad=np.array([2.0]),
                constraint_values=np.array([-1e-5]),
                constraint_grads=(np.array([1.0]),),
            )

        result = minimize_boxed_sqp(
            np.array([0.0]),
            ["g"],
            physics,
            SQPSettings(max_outer_steps=5, global_step_box=None),
            base_bounds=[(0.0, None)],
        )
        self.assertTrue(result.success, result.message)
        self.assertEqual(float(result.kkt_witness.multipliers[0]), 0.0)
        self.assertEqual(result.kkt_witness.complementarity_gap, 0.0)

        # Genuinely parallel active upper bound vs slack constraint: both
        # lam=2 and mu_hi=2 cancel grad=-2, so Stage 2 must pick mu_hi=2.
        parallel_upper = nonnegative_kkt_witness(
            np.array([-2.0]),
            np.array([-1e-5]),
            (np.array([1.0]),),
            x=np.array([1.0]),
            base_bounds=[(None, 1.0)],
        )
        self.assertEqual(float(parallel_upper.multipliers[0]), 0.0)
        self.assertEqual(parallel_upper.complementarity_gap, 0.0)
        self.assertAlmostEqual(parallel_upper.stationarity_norm, 0.0, places=12)

    def test_kkt_witness_zero_complementarity_tol_solves_over_tight_rows(self) -> None:
        witness = nonnegative_kkt_witness(
            np.array([-2.0, -2e-7]),
            np.array([-1e-4, 0.0]),
            (np.array([1.0, 1e-7]), np.array([1.0, 0.0])),
            stationarity_tol=1e-6,
            complementarity_tol=0.0,
        )
        self.assertEqual(float(witness.multipliers[0]), 0.0)
        self.assertAlmostEqual(float(witness.multipliers[1]), 2.0, places=12)
        self.assertEqual(witness.complementarity_gap, 0.0)
        self.assertLessEqual(witness.stationarity_norm, 1e-6)

    def test_kkt_witness_bound_only_10000_dof_is_cheap(self) -> None:
        dimension = 10000
        with patch(
            "simsopt_alm.sqp.nnls",
            side_effect=AssertionError("nnls should not run without active constraints"),
        ):
            witness = nonnegative_kkt_witness(
                np.ones(dimension),
                np.zeros(0),
                (),
                x=np.zeros(dimension),
                base_bounds=[(0.0, None)] * dimension,
            )
        self.assertEqual(witness.multipliers.shape, (0,))
        self.assertEqual(witness.complementarity_gap, 0.0)
        self.assertAlmostEqual(witness.stationarity_norm, 0.0)

    def test_kkt_witness_without_stationarity_tol_does_not_worsen_stationarity(self) -> None:
        # OP-03: passing only complementarity_tol must not degrade stationarity.
        witness = nonnegative_kkt_witness(
            np.array([-2.0]),
            np.array([-1e-4]),
            (np.array([1.0]),),
            complementarity_tol=1e-6,
        )
        self.assertAlmostEqual(witness.stationarity_norm, 0.0, places=12)
        self.assertAlmostEqual(float(witness.multipliers[0]), 2.0, places=12)

    def test_kkt_witness_rejects_invalid_tolerance_arguments(self) -> None:
        for name in ("active_tol", "stationarity_tol", "complementarity_tol"):
            for bad_value in (True, np.bool_(True), np.array(True), "1e-6", -1.0, np.nan):
                with self.subTest(name=name, bad_value=bad_value):
                    with self.assertRaises(ValueError):
                        nonnegative_kkt_witness(
                            np.zeros(1),
                            np.zeros(0),
                            (),
                            **{name: bad_value}
                        )

    def test_kkt_witness_tiny_scaled_rows_and_joint_fit_convergence(self) -> None:
        # R2-F01: tiny 1e-10 constraint gradients must remain row-order invariant.
        for reverse in (False, True):
            def tiny_physics(x):
                g = np.array([1e-10 * (x[0] - 1.0) - 1e-5, 1e-10 * (x[0] - 1.0)])
                if reverse:
                    g = g[::-1]
                return ALMPhysics(
                    base_value=float((x[0] - 2.0) ** 2),
                    base_grad=np.array([2.0 * (x[0] - 2.0)]),
                    constraint_values=g,
                    constraint_grads=(np.array([1e-10]), np.array([1e-10])),
                )

            res = minimize_boxed_sqp(
                np.ones(1),
                ["slack", "active"],
                tiny_physics,
                SQPSettings(max_outer_steps=5, global_step_box=None),
            )
            self.assertTrue(res.success, (reverse, res.message))
            self.assertAlmostEqual(res.kkt_witness.complementarity_gap, 0.0, places=12)

        # R2-F02: lsq_linear premature stopping must still reach joint witness.
        witness = nonnegative_kkt_witness(
            np.array([-5e-7, -1e-5]),
            np.array([-1e-4, -1e-4]),
            (np.array([5e-5, 0.0]), np.array([0.0, 1e-3])),
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertLessEqual(witness.stationarity_norm, 1e-6)
        self.assertLessEqual(witness.complementarity_gap, 1e-6)

        # R3-F01: mixed-scale RHS [1e6, 5e-6] must preserve exact witness.
        mixed_rhs = nonnegative_kkt_witness(
            np.array([-1e6, -5e-6]),
            np.array([0.0, -1e-5]),
            (np.array([1.0, 0.0]), np.array([0.0, 1.0])),
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertLessEqual(mixed_rhs.stationarity_norm, 1e-6)
        self.assertLessEqual(mixed_rhs.complementarity_gap, 1e-6)

        # R3-F02: poorly scaled QP multiplier coordinates [~1e5, ~1e8].
        for reverse in (False, True):
            g_vals = np.array([-1e-11, -1e-14])
            g_rows = [np.array([5e-12, 0.0]), np.array([0.0, 1e-10])]
            if reverse:
                g_vals = g_vals[::-1]
                g_rows = list(reversed(g_rows))
            scaled_qp = nonnegative_kkt_witness(
                np.array([-5e-7, -1e-2]),
                g_vals,
                tuple(g_rows),
                stationarity_tol=1e-6,
                complementarity_tol=1e-6,
            )
            self.assertLessEqual(scaled_qp.stationarity_norm, 1e-6, reverse)
            self.assertLessEqual(scaled_qp.complementarity_gap, 1e-6, reverse)

        # R4-F01: near-bound coordinate within projected stationarity tolerance.
        for bound_pair, x_init, grad_vec, row_vec in (
            ([(None, None), (0.0, None)], [0.0, 5e-7], [-1.0, 10.0], [1.0, -1.0]),
            ([(None, None), (None, 0.0)], [0.0, -5e-7], [-1.0, -10.0], [1.0, 1.0]),
        ):
            x0_arr = np.array(x_init)
            grad_arr = np.array(grad_vec)
            row_arr = np.array(row_vec)
            res = minimize_boxed_sqp(
                x0_arr,
                ["g"],
                lambda x, g0=grad_arr, r0=row_arr, x_ref=x0_arr: ALMPhysics(
                    base_value=float(1.0 + np.dot(g0, x - x_ref)),
                    base_grad=g0.copy(),
                    constraint_values=np.array([float(np.dot(r0, x - x_ref))]),
                    constraint_grads=(r0.copy(),),
                ),
                SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                base_bounds=bound_pair,
            )
            self.assertTrue(res.success, res.message)
            self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)
            self.assertLessEqual(res.kkt_witness.complementarity_gap, 1e-6)

        # R5-F01: exact bound-projected KKT tradeoff across multiple near-bound coordinates.
        for bound_pair, x_init, grad_vec, row_vec in (
            (
                [(None, None), (0.0, None), (0.0, None)],
                [0.0, 8e-7, 8e-7],
                [-1.0, 10.0, -1.0 + 7e-7],
                [1.0, -1.0, 1.0],
            ),
            (
                [(None, None), (None, 0.0), (None, 0.0)],
                [0.0, -8e-7, -8e-7],
                [-1.0, -10.0, -1.0 + 7e-7],
                [1.0, 1.0, 1.0],
            ),
        ):
            x0_arr = np.array(x_init)
            grad_arr = np.array(grad_vec)
            row_arr = np.array(row_vec)
            res = minimize_boxed_sqp(
                x0_arr,
                ["g"],
                lambda x, g0=grad_arr, r0=row_arr, x_ref=x0_arr: ALMPhysics(
                    base_value=float(1.0 + np.dot(g0, x - x_ref)),
                    base_grad=g0.copy(),
                    constraint_values=np.array([float(np.dot(r0, x - x_ref))]),
                    constraint_grads=(r0.copy(),),
                ),
                SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                base_bounds=bound_pair,
            )
            self.assertTrue(res.success, res.message)
            self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)
            self.assertLessEqual(res.kkt_witness.complementarity_gap, 1e-6)

        # R5-F02: large objective scale must not report success while physical
        # complementarity exceeds feasibility_tol.
        r5_2 = minimize_boxed_sqp(
            np.array([0.0]),
            ["g"],
            lambda x: ALMPhysics(
                base_value=float(100.0 * (1.0 - x[0])),
                base_grad=np.array([-100.0]),
                constraint_values=np.array([float(x[0] - 1e-7)]),
                constraint_grads=(np.array([1.0]),),
            ),
            SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
        )
        self.assertFalse(r5_2.success)
        self.assertGreater(r5_2.kkt_witness.complementarity_gap, 1e-6)

        # R6-F01: escape flat all-clipped region via interior-crossing seeds.
        for bound_pair, x_init, grad_vec, row_vec in (
            ([(0.0, None), (0.0, None)], [8e-7, 8e-7], [10.0, 10.0], [1.0, -1.0]),
            ([(None, 0.0), (None, 0.0)], [-8e-7, -8e-7], [-10.0, -10.0], [1.0, -1.0]),
        ):
            x0_arr = np.array(x_init)
            grad_arr = np.array(grad_vec)
            row_arr = np.array(row_vec)
            res = minimize_boxed_sqp(
                x0_arr,
                ["g"],
                lambda x, g0=grad_arr, r0=row_arr, x_ref=x0_arr: ALMPhysics(
                    base_value=float(1.0 + np.dot(g0, x - x_ref)),
                    base_grad=g0.copy(),
                    constraint_values=np.array([float(np.dot(r0, x - x_ref))]),
                    constraint_grads=(r0.copy(),),
                ),
                SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                base_bounds=bound_pair,
            )
            self.assertTrue(res.success, res.message)
            self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)
            self.assertLessEqual(res.kkt_witness.complementarity_gap, 1e-6)

        # R7-F01: >8 identical rows before the useful row (both orders).
        for rows_list in (
            [np.array([1.0, 1.0])] * 8 + [np.array([1.0, -1.0])],
            [np.array([1.0, -1.0])] + [np.array([1.0, 1.0])] * 8,
        ):
            x0_arr = np.array([8e-7, 8e-7])
            grad_arr = np.array([10.0, 10.0])
            res = minimize_boxed_sqp(
                x0_arr,
                [f"c{i}" for i in range(9)],
                lambda x, r_tuple=tuple(rows_list), g0=grad_arr, x_ref=x0_arr: ALMPhysics(
                    base_value=float(1.0 + np.dot(g0, x - x_ref)),
                    base_grad=g0.copy(),
                    constraint_values=np.array([float(np.dot(r, x - x_ref)) for r in r_tuple]),
                    constraint_grads=r_tuple,
                ),
                SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                base_bounds=[(0.0, None), (0.0, None)],
            )
            self.assertTrue(res.success, res.message)
            self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R7-F02: accumulating escape directions across multiple constraints (lower & upper).
        for bound_pair, x_init, grad_vec, rows_tuple in (
            (
                [(0.0, None)] * 3,
                [8e-7] * 3,
                [10.0] * 3,
                (np.array([1.0, -1.0, 0.0]), np.array([1.0, 0.0, -1.0])),
            ),
            (
                [(None, 0.0)] * 3,
                [-8e-7] * 3,
                [-10.0] * 3,
                (np.array([-1.0, 1.0, 0.0]), np.array([-1.0, 0.0, 1.0])),
            ),
        ):
            x0_arr = np.array(x_init)
            grad_arr = np.array(grad_vec)
            res = minimize_boxed_sqp(
                x0_arr,
                ["c0", "c1"],
                lambda x, r_tuple=rows_tuple, g0=grad_arr, x_ref=x0_arr: ALMPhysics(
                    base_value=float(1.0 + np.dot(g0, x - x_ref)),
                    base_grad=g0.copy(),
                    constraint_values=np.array([float(np.dot(r, x - x_ref)) for r in r_tuple]),
                    constraint_grads=r_tuple,
                ),
                SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                base_bounds=bound_pair,
            )
            self.assertTrue(res.success, res.message)
            self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R8-F01: coupled escape directions across multiple constraints (both orders & bounds).
        for bound_pair, x_init, grad_vec, rows_list in (
            (
                [(0.0, None)] * 3,
                [8e-7] * 3,
                [10.0] * 3,
                [np.array([1.0, -1.0, 0.5]), np.array([1.0, 0.5, -1.0])],
            ),
            (
                [(0.0, None)] * 3,
                [8e-7] * 3,
                [10.0] * 3,
                [np.array([1.0, 0.5, -1.0]), np.array([1.0, -1.0, 0.5])],
            ),
            (
                [(None, 0.0)] * 3,
                [-8e-7] * 3,
                [-10.0] * 3,
                [np.array([-1.0, 1.0, -0.5]), np.array([-1.0, -0.5, 1.0])],
            ),
        ):
            x0_arr = np.array(x_init)
            grad_arr = np.array(grad_vec)
            res = minimize_boxed_sqp(
                x0_arr,
                ["c0", "c1"],
                lambda x, r_tuple=tuple(rows_list), g0=grad_arr, x_ref=x0_arr: ALMPhysics(
                    base_value=float(1.0 + np.dot(g0, x - x_ref)),
                    base_grad=g0.copy(),
                    constraint_values=np.array([float(np.dot(r, x - x_ref)) for r in r_tuple]),
                    constraint_grads=r_tuple,
                ),
                SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                base_bounds=bound_pair,
            )
            self.assertTrue(res.success, res.message)
            self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R9-F01: unequal-ratio coupled constraints [[1, -1, 2], [1, 0.25, -1]].
        for bound_pair, x_init, grad_vec, rows_list in (
            (
                [(0.0, None)] * 3,
                [8e-7] * 3,
                [10.0] * 3,
                [np.array([1.0, -1.0, 2.0]), np.array([1.0, 0.25, -1.0])],
            ),
            (
                [(0.0, None)] * 3,
                [8e-7] * 3,
                [10.0] * 3,
                [np.array([1.0, 0.25, -1.0]), np.array([1.0, -1.0, 2.0])],
            ),
            (
                [(None, 0.0)] * 3,
                [-8e-7] * 3,
                [-10.0] * 3,
                [np.array([-1.0, 1.0, -2.0]), np.array([-1.0, -0.25, 1.0])],
            ),
        ):
            x0_arr = np.array(x_init)
            grad_arr = np.array(grad_vec)
            res = minimize_boxed_sqp(
                x0_arr,
                ["c0", "c1"],
                lambda x, r_tuple=tuple(rows_list), g0=grad_arr, x_ref=x0_arr: ALMPhysics(
                    base_value=float(1.0 + np.dot(g0, x - x_ref)),
                    base_grad=g0.copy(),
                    constraint_values=np.array([float(np.dot(r, x - x_ref)) for r in r_tuple]),
                    constraint_grads=r_tuple,
                ),
                SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                base_bounds=bound_pair,
            )
            self.assertTrue(res.success, res.message)
            self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R9-F03: small safety margin (1e-5 < active_tol) must still succeed.
        r9_3 = minimize_boxed_sqp(
            np.array([0.95]),
            ["g"],
            lambda x: ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 2.0)]),
                constraint_values=np.array([float(x[0] - 1.0)]),
                constraint_grads=(np.array([1.0]),),
            ),
            SQPSettings(max_outer_steps=15, global_step_box=None),
            constraint_margins=[1e-5],
        )
        self.assertTrue(r9_3.success, r9_3.message)
        self.assertAlmostEqual(float(r9_3.x[0]), 0.99999, places=5)

        # R10-F01: conflicting enterable coordinates (first two sum to 20).
        for bound_pair, x_init, grad_vec, rows_list in (
            (
                [(0.0, None)] * 3,
                [8e-7] * 3,
                [10.0] * 3,
                [np.array([1.0, -1.0, 2.0]), np.array([-0.25, 0.25, -1.0])],
            ),
            (
                [(0.0, None)] * 3,
                [8e-7] * 3,
                [10.0] * 3,
                [np.array([-0.25, 0.25, -1.0]), np.array([1.0, -1.0, 2.0])],
            ),
            (
                [(None, 0.0)] * 3,
                [-8e-7] * 3,
                [-10.0] * 3,
                [np.array([-1.0, 1.0, -2.0]), np.array([0.25, -0.25, 1.0])],
            ),
        ):
            x0_arr = np.array(x_init)
            grad_arr = np.array(grad_vec)
            res = minimize_boxed_sqp(
                x0_arr,
                ["c0", "c1"],
                lambda x, r_tuple=tuple(rows_list), g0=grad_arr, x_ref=x0_arr: ALMPhysics(
                    base_value=float(1.0 + np.dot(g0, x - x_ref)),
                    base_grad=g0.copy(),
                    constraint_values=np.array([float(np.dot(r, x - x_ref)) for r in r_tuple]),
                    constraint_grads=r_tuple,
                ),
                SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                base_bounds=bound_pair,
            )
            self.assertTrue(res.success, res.message)
            self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R11-F01: two independent conflicting blocks (6D, 4 constraints).
        block = np.array([[1.0, -1.0, 2.0], [-0.25, 0.25, -1.0]])
        rows_6d = np.kron(np.eye(2), block)
        for bound_pair, sign in (([(0.0, None)] * 6, 1.0), ([(None, 0.0)] * 6, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_6d
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = np.full(6, sign * 6e-7)
                grad_arr = np.full(6, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(r_mat.shape[0]))
                res = minimize_boxed_sqp(
                    x0_arr,
                    [f"c{i}" for i in range(4)],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R12-F01: three independent conflicting blocks (9D, 6 constraints).
        rows_9d = np.kron(np.eye(3), block)
        for bound_pair, sign in (([(0.0, None)] * 9, 1.0), ([(None, 0.0)] * 9, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_9d
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = np.full(9, sign * 5e-7)
                grad_arr = np.full(9, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(r_mat.shape[0]))
                res = minimize_boxed_sqp(
                    x0_arr,
                    [f"c{i}" for i in range(6)],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R13-F01: four independent conflicting blocks (12D, 8 constraints).
        rows_12d = np.kron(np.eye(4), block)
        for bound_pair, sign in (([(0.0, None)] * 12, 1.0), ([(None, 0.0)] * 12, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_12d
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = np.full(12, sign * 4.5e-7)
                grad_arr = np.full(12, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(r_mat.shape[0]))
                res = minimize_boxed_sqp(
                    x0_arr,
                    [f"c{i}" for i in range(8)],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R14-F01: dropping a zero-slack coordinate is required when the slack LP
        # attributes positive slack only to another coordinate.
        rows_r14 = np.array([[-1.5, -1.5, -1.25], [2.5, 0.5, 0.25]], dtype=float)
        for bound_pair, sign in (([(0.0, None)] * 3, 1.0), ([(None, 0.0)] * 3, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_r14
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = sign * np.array([9e-7, 3e-6, 3e-6], dtype=float)
                grad_arr = np.full(3, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(2))
                res = minimize_boxed_sqp(
                    x0_arr,
                    ["c0", "c1"],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R15-F01: unsuccessful certificate search must not crash when BFS
        # reaches singleton subsets (n_slacks <= 1) or exhausts lp_budget.
        for bound_pair, sign in (([(0.0, None)] * 3, 1.0), ([(None, 0.0)] * 3, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_r14
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = np.full(3, sign * 3e-6, dtype=float)
                grad_arr = np.full(3, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(2))
                for max_evals, expect_ok in ((1, False), (5, True)):
                    res = minimize_boxed_sqp(
                        x0_arr,
                        ["c0", "c1"],
                        lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                            base_value=float(1.0 + np.dot(g0, x - xr)),
                            base_grad=g0.copy(),
                            constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                            constraint_grads=rt,
                        ),
                        SQPSettings(max_outer_steps=5, max_physics_evals=max_evals, global_step_box=None),
                        base_bounds=bound_pair,
                    )
                    self.assertEqual(res.success, expect_ok, (sign, reverse, max_evals, res.message))

        # R16-F01: bounded certificate search must remain available above 32
        # enterable coordinates (11 blocks = 33D, 22 constraints).
        rows_33d = np.kron(np.eye(11), block)
        step_33d = 9e-7 / np.sqrt(11.0)
        for bound_pair, sign in (([(0.0, None)] * 33, 1.0), ([(None, 0.0)] * 33, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_33d
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = np.full(33, sign * step_33d)
                grad_arr = np.full(33, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(r_mat.shape[0]))
                res = minimize_boxed_sqp(
                    x0_arr,
                    [f"c{i}" for i in range(22)],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R17-F01: three independent R14 blocks (9D, 6 constraints).
        rows_r17 = np.kron(np.eye(3), rows_r14)
        x0_r17_base = np.tile([9e-7 / np.sqrt(3.0), 3e-6, 3e-6], 3)
        for bound_pair, sign in (([(0.0, None)] * 9, 1.0), ([(None, 0.0)] * 9, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_r17
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = sign * x0_r17_base
                grad_arr = np.full(9, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(6))
                res = minimize_boxed_sqp(
                    x0_arr,
                    [f"c{i}" for i in range(6)],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R18-F01: four independent R14 blocks (12D, 8 constraints).
        rows_r18 = np.kron(np.eye(4), rows_r14)
        x0_r18_base = np.tile([4.5e-7, 3e-6, 3e-6], 4)
        for bound_pair, sign in (([(0.0, None)] * 12, 1.0), ([(None, 0.0)] * 12, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_r18
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = sign * x0_r18_base
                grad_arr = np.full(12, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(8))
                res = minimize_boxed_sqp(
                    x0_arr,
                    [f"c{i}" for i in range(8)],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R19-F01: large coefficient scaling (2500.0) and stationarity_tol=None
        # must still drop the smallest-clipping-bound coordinates.
        rows_r19 = np.kron(
            np.eye(4),
            np.array([[-1.5, -1.5, -1.25], [2500.0, 0.5, 0.25]], dtype=float),
        )
        for bound_pair, sign in (([(0.0, None)] * 12, 1.0), ([(None, 0.0)] * 12, -1.0)):
            for reverse in (False, True):
                r_mat = sign * rows_r19
                if reverse:
                    r_mat = r_mat[::-1]
                x0_arr = sign * x0_r18_base
                grad_arr = np.full(12, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(8))
                res = minimize_boxed_sqp(
                    x0_arr,
                    [f"c{i}" for i in range(8)],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        w_default = nonnegative_kkt_witness(
            np.full(12, 10.0),
            np.zeros(8),
            tuple(rows_r18[i].copy() for i in range(8)),
            x=x0_r18_base,
            base_bounds=[(0.0, None)] * 12,
            stationarity_tol=None,
        )
        self.assertLessEqual(w_default.stationarity_norm, 1e-6)

        # R20-F01: best-first search ordered by clipped stationarity resolves
        # 4-block systems where the smallest-bound coordinate is not the right drop.
        block_r20 = np.array([[-1.5, -1.5, -1.25], [25.0, 0.5, 0.25]], dtype=float)
        rows_r20 = np.kron(np.eye(4), block_r20)
        x0_r20_base = np.tile([4.5e-7, 4e-7, 3e-6], 4)
        for bound_pair, sign in (([(0.0, None)] * 12, 1.0), ([(None, 0.0)] * 12, -1.0)):
            for reverse in (False, True):
                r_mat = sign * (rows_r20[::-1] if reverse else rows_r20)
                x0_arr = sign * x0_r20_base
                grad_arr = np.full(12, sign * 10.0)
                r_tuple = tuple(r_mat[i].copy() for i in range(8))
                res = minimize_boxed_sqp(
                    x0_arr,
                    [f"c{i}" for i in range(8)],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R20-F02: fallback search with stationarity_tol=None must not stop
        # early on the first feasible LP before finding the tightest certificate.
        rows_r20_2 = np.kron(np.eye(2), block_r20)
        x0_r20_2 = np.tile([9e-7 / np.sqrt(2.0), 8e-7 / np.sqrt(2.0), 3e-6], 2)
        for bound_pair, sign in (([(0.0, None)] * 6, 1.0), ([(None, 0.0)] * 6, -1.0)):
            for reverse in (False, True):
                r_mat = sign * (rows_r20_2[::-1] if reverse else rows_r20_2)
                w_r20 = nonnegative_kkt_witness(
                    np.full(6, sign * 10.0),
                    np.zeros(4),
                    tuple(r_mat[i].copy() for i in range(4)),
                    x=sign * x0_r20_2,
                    base_bounds=bound_pair,
                    stationarity_tol=None,
                )
                self.assertLessEqual(w_r20.stationarity_norm, 1e-6)

        # R21-F01: witness must test zero multipliers when the least-squares
        # seed lands on a flat clipped region (single row, mirrored, and
        # proportional duplicate rows in both orders).
        for bound_pair, sign in (([(0.0, None)] * 2, 1.0), ([(None, 0.0)] * 2, -1.0)):
            x0_r21 = sign * np.array([5e-7, 1.0], dtype=float)
            grad_r21 = sign * np.array([10.0, 0.0], dtype=float)
            row_base = sign * np.array([-1.0, 1.0], dtype=float)
            for r_tuple in (
                (row_base.copy(),),
                (row_base.copy(), 2.0 * row_base.copy()),
                (2.0 * row_base.copy(), row_base.copy()),
            ):
                res = minimize_boxed_sqp(
                    x0_r21,
                    [f"c{i}" for i in range(len(r_tuple))],
                    lambda x, rt=r_tuple, g0=grad_r21, xr=x0_r21: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, len(r_tuple), res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R22-F01: normalizing projected objective by full grad norm must not
        # shrink _proj_obj below SLSQP ftol=1e-15 when clipped residual is small.
        for bound_pair, sign in (
            ([(0.0, None), (None, None)], 1.0),
            ([(None, 0.0), (None, None)], -1.0),
        ):
            x0_r22 = np.array([sign * 5e-7, 0.0], dtype=float)
            grad_r22 = np.array([sign * 1000.0, -1e-5], dtype=float)
            row_r22 = np.array([sign * 1.0, 1.0], dtype=float)
            for r_tuple in (
                (row_r22.copy(),),
                (row_r22.copy(), 2.0 * row_r22.copy()),
                (2.0 * row_r22.copy(), row_r22.copy()),
            ):
                res = minimize_boxed_sqp(
                    x0_r22,
                    [f"c{i}" for i in range(len(r_tuple))],
                    lambda x, rt=r_tuple, g0=grad_r22, xr=x0_r22: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, len(r_tuple), res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R23-F01: active-set lsq_linear polish must resolve extreme row
        # anisotropy (rows=[[1.0, 1e-7]], grad=[1000.0, -1e-5]) where SLSQP stalls.
        for bound_pair, sign in (
            ([(0.0, None), (None, None)], 1.0),
            ([(None, 0.0), (None, None)], -1.0),
        ):
            x0_r23 = np.array([sign * 5e-7, 0.0], dtype=float)
            grad_r23 = np.array([sign * 1000.0, -1e-5], dtype=float)
            row_r23 = np.array([sign * 1.0, 1e-7], dtype=float)
            for r_tuple in (
                (row_r23.copy(),),
                (row_r23.copy(), 2.0 * row_r23.copy()),
                (2.0 * row_r23.copy(), row_r23.copy()),
            ):
                res = minimize_boxed_sqp(
                    x0_r23,
                    [f"c{i}" for i in range(len(r_tuple))],
                    lambda x, rt=r_tuple, g0=grad_r23, xr=x0_r23: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, len(r_tuple), res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)

        # R24-F01 / R24-F02: bounded polish with positive constraint slack
        # (normalized lsq_linear + shared complementarity budget projection).
        for bound_pair, sign in (
            ([(0.0, None), (None, None)], 1.0),
            ([(None, 0.0), (None, None)], -1.0),
        ):
            x0_r24 = np.array([sign * 5e-7, 0.0], dtype=float)
            grad_r24 = np.array([sign * 1000.0, -1e-5], dtype=float)
            row_r24 = np.array([sign * 1.0, 1e-7], dtype=float)
            for r_tuple, c_vals in (
                ((row_r24.copy(),), np.array([-1.04e-8])),
                ((row_r24.copy(), 2.0 * row_r24.copy()), np.array([-1.04e-8, -2.08e-8])),
                ((2.0 * row_r24.copy(), row_r24.copy()), np.array([-2.08e-8, -1.04e-8])),
            ):
                res = minimize_boxed_sqp(
                    x0_r24,
                    [f"c{i}" for i in range(len(r_tuple))],
                    lambda x, rt=r_tuple, cv=c_vals, g0=grad_r24, xr=x0_r24: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=cv + np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, len(r_tuple), res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)
                self.assertLessEqual(res.kkt_witness.complementarity_gap, 1e-6)

        # R24-F03: fixed-zero multiplier column (ub == 0 from complementarity_tol=0)
        # must be eliminated from lsq_linear polish instead of raising ValueError.
        w_r24_zero = nonnegative_kkt_witness(
            np.array([1000.0, -1e-5], dtype=float),
            np.array([0.0, -1e-5], dtype=float),
            (np.array([1.0, 1e-7]), np.array([1.0, 0.0])),
            x=np.array([5e-7, 0.0], dtype=float),
            base_bounds=[(0.0, None), (None, None)],
            stationarity_tol=1e-6,
            complementarity_tol=0.0,
        )
        self.assertLessEqual(w_r24_zero.stationarity_norm, 1e-6)
        self.assertEqual(w_r24_zero.complementarity_gap, 0.0)

        # R25-F02: identical rows with unequal positive slacks must solve the
        # normalized polish QP with the shared complementarity budget instead of
        # scaling uniformly.
        for bound_pair, sign in (
            ([(0.0, None), (None, None)], 1.0),
            ([(None, 0.0), (None, None)], -1.0),
        ):
            x0_r25 = np.array([sign * 5e-7, 0.0], dtype=float)
            grad_r25 = np.array([sign * 1000.0, -1e-5], dtype=float)
            row_r25 = np.array([sign * 1.0, 1e-7], dtype=float)
            for c_vals in (
                np.array([-1.04e-8, -2e-8]),
                np.array([-2e-8, -1.04e-8]),
            ):
                res = minimize_boxed_sqp(
                    x0_r25,
                    ["c0", "c1"],
                    lambda x, cv=c_vals, r=row_r25, g0=grad_r25, xr=x0_r25: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=cv + np.array([float(np.dot(r, x - xr)), float(np.dot(r, x - xr))]),
                        constraint_grads=(r.copy(), r.copy()),
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, c_vals, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)
                self.assertLessEqual(res.kkt_witness.complementarity_gap, 1e-6)

        # R26-F01: escape search must also cover coordinates that are
        # unclipped at u=0 (r_init <= hi) but become clipped along the escape.
        rows_r26 = np.array([[-1.0, -1.0, 0.0], [3.0, -1.0, 3.0]], dtype=float)
        for bound_pair, sign in (([(0.0, None)] * 3, 1.0), ([(None, 0.0)] * 3, -1.0)):
            for reverse in (False, True):
                r_mat = sign * (rows_r26[::-1] if reverse else rows_r26)
                x0_arr = sign * np.array([5e-7, 3e-6, 3e-6], dtype=float)
                grad_arr = sign * np.array([-1.0, 9.0, -12.0], dtype=float)
                r_tuple = tuple(r_mat[i].copy() for i in range(2))
                res = minimize_boxed_sqp(
                    x0_arr,
                    ["c0", "c1"],
                    lambda x, rt=r_tuple, g0=grad_arr, xr=x0_arr: ALMPhysics(
                        base_value=float(1.0 + np.dot(g0, x - xr)),
                        base_grad=g0.copy(),
                        constraint_values=np.array([float(np.dot(r, x - xr)) for r in rt]),
                        constraint_grads=rt,
                    ),
                    SQPSettings(max_outer_steps=5, max_physics_evals=1, global_step_box=None),
                    base_bounds=bound_pair,
                )
                self.assertTrue(res.success, (sign, reverse, res.message))
                self.assertLessEqual(res.kkt_witness.stationarity_norm, 1e-6)
                self.assertLessEqual(res.kkt_witness.complementarity_gap, 1e-6)

                # R27-F02: default stationarity_tol=None must also run the
                # expanded search when the initial LP does not reach stat_target.
                w_r27 = nonnegative_kkt_witness(
                    grad_arr,
                    np.zeros(2),
                    r_tuple,
                    x=x0_arr,
                    base_bounds=bound_pair,
                    stationarity_tol=None,
                )
                self.assertLessEqual(w_r27.stationarity_norm, 1e-6)

    def test_milp_kkt_witness_l1_ne_l2_and_high_dim_blocks(self) -> None:
        # Exact MILP resolves L1 != L2 optimum and 20-block 60D problems globally.
        w_l2 = nonnegative_kkt_witness(
            np.array([-1.0, 0.0]),
            np.zeros(1),
            (np.array([1.0, 1.0]),),
            x=np.array([9e-7, 4e-7]),
            base_bounds=[(0.0, None), (0.0, None)],
            stationarity_tol=7e-7,
        )
        self.assertLessEqual(w_l2.stationarity_norm, 7e-7)

        k_blocks = 20
        n_dim = 3 * k_blocks
        g = np.zeros(n_dim)
        x_pt = np.zeros(n_dim)
        rows = []
        for k in range(k_blocks):
            b = 3 * k
            x_pt[b : b + 3] = [1e-7, 1e-7, 1e-7]
            g[b : b + 3] = [-1.0, -1.0, 0.0]
            r = np.zeros(n_dim)
            r[b : b + 3] = [1.0, 1.0, 1.0]
            rows.append(r)
        w_60 = nonnegative_kkt_witness(
            g,
            np.zeros(k_blocks),
            tuple(rows),
            x=x_pt,
            base_bounds=[(0.0, None)] * n_dim,
            stationarity_tol=1e-6,
        )
        self.assertLessEqual(w_60.stationarity_norm, 1e-6)

        # Codex R29-F01: large-gradient row scaling must not wash out interior
        # residuals below HiGHS's primal tolerance; pattern polish hits 6.5e-7.
        for mult in (1.0, 1e3, 1e6):
            w_scale = nonnegative_kkt_witness(
                mult * np.array([-92.0, -156.7, 658.0]),
                np.array([-1e-7, -1e-7]),
                (
                    mult * np.array([0.0, 100.0, -300.0]),
                    mult * np.array([200.0, 0.0, -400.0]),
                ),
                x=1e-6 * np.array([0.83, 0.65, 2.59]),
                base_bounds=[(0.0, None)] * 3,
                stationarity_tol=7e-7,
                complementarity_tol=2.061e-7,
            )
            self.assertLessEqual(w_scale.stationarity_norm, 7e-7)
            self.assertLessEqual(w_scale.complementarity_gap, 2.061e-7)

        # Codex R30-F01: row scaling must stay inside HiGHS's conditioning range
        # and fall back to O(1) row normalization if needed across 1x..1e9x scales.
        for mult in (1.0, 1e3, 1e6, 1e9):
            for rev in (False, True):
                cg = (
                    mult * np.array([36.0, 29.0, -35.0]),
                    mult * np.array([8.0, -2.0, 21.0]),
                )
                cv = np.array([-6e-8, -2e-8])
                if rev:
                    cg = (cg[1], cg[0])
                    cv = cv[::-1]
                w_r30 = nonnegative_kkt_witness(
                    mult * np.array([-106.0, -127.5, 126.0]),
                    cv,
                    cg,
                    x=1e-6 * np.array([0.4, 2.2, 2.1]),
                    base_bounds=[(0.0, None)] * 3,
                    stationarity_tol=7e-7,
                    complementarity_tol=3.03e-7,
                )
                self.assertLessEqual(w_r30.stationarity_norm, 7e-7)
                self.assertLessEqual(w_r30.complementarity_gap, 3.03e-7)

        # Codex R31-F03: 1e9-scale SVD iterative refinement eliminates last-ULP
        # row-order dependence in both near-bound MILP and exact-bound paths.
        g_r31 = 1e9 * np.array([-22.5, 17.25, 138.25])
        cg_r31 = (
            1e9 * np.array([14.0, -11.0, -24.0]),
            1e9 * np.array([-26.0, 21.0, -27.0]),
        )
        cv_r31 = np.array([-8e-8, -8e-8])
        for x_case, bounds_case in (
            (np.array([4.1e-6, 2.8e-6, 5e-7]), [(0.0, None)] * 3),
            (np.array([4.1e-6, 2.8e-6, 0.0]), [(None, None), (None, None), (0.0, None)]),
        ):
            for rev in (False, True):
                cg = (cg_r31[1], cg_r31[0]) if rev else cg_r31
                cv = cv_r31[::-1] if rev else cv_r31
                w_r31 = nonnegative_kkt_witness(
                    g_r31,
                    cv,
                    cg,
                    x=x_case,
                    base_bounds=bounds_case,
                    stationarity_tol=7e-7,
                    complementarity_tol=3.03e-7,
                )
                self.assertLessEqual(w_r31.stationarity_norm, 7e-7)
                self.assertLessEqual(w_r31.complementarity_gap, 3.03e-7)
                r_s31 = minimize_boxed_sqp(
                    x_case,
                    ["c0", "c1"],
                    lambda x, cg=cg, cv=cv, xc=x_case: ALMPhysics(
                        base_value=float(1.0 + np.dot(g_r31, x - xc)),
                        base_grad=g_r31.copy(),
                        constraint_values=cv
                        + np.array([float(np.dot(row, x - xc)) for row in cg]),
                        constraint_grads=cg,
                    ),
                    SQPSettings(
                        max_outer_steps=1,
                        max_physics_evals=1,
                        feasibility_tol=3.03e-7,
                        stationarity_tol=7e-7,
                        dynamic_objective_scale=False,
                        global_step_box=None,
                    ),
                    base_bounds=bounds_case,
                )
                self.assertTrue(r_s31.success, (rev, r_s31.message))

        # Codex R32-F02: exact scoring eliminates FMA false positives and keeps
        # witness + SQP decisions strictly row-order invariant at 1e9 scale.
        g_r32 = 1e8 * np.array([-671.0, 856.0, 594.0])
        cg_r32 = (
            1e9 * np.array([-19.0, 9.0, 4.0]),
            1e9 * np.array([30.0, -25.0, -26.0]),
        )
        cv_r32 = np.array([-5e-8, -1e-7])
        x_r32 = np.array([3.1e-6, 5e-7, 3.8e-6])
        b_r32 = [(0.0, None)] * 3
        w32_f = nonnegative_kkt_witness(
            g_r32, cv_r32, cg_r32, x=x_r32, base_bounds=b_r32,
            stationarity_tol=7e-7, complementarity_tol=7e-7,
        )
        w32_t = nonnegative_kkt_witness(
            g_r32, cv_r32[::-1], (cg_r32[1], cg_r32[0]), x=x_r32, base_bounds=b_r32,
            stationarity_tol=7e-7, complementarity_tol=7e-7,
        )
        self.assertGreater(w32_f.stationarity_norm, 7e-7)
        self.assertGreater(w32_t.stationarity_norm, 7e-7)
        for rev in (False, True):
            cg = (cg_r32[1], cg_r32[0]) if rev else cg_r32
            cv = cv_r32[::-1] if rev else cv_r32
            r_s32 = minimize_boxed_sqp(
                x_r32,
                ["c0", "c1"],
                lambda x, cg=cg, cv=cv: ALMPhysics(
                    base_value=float(1.0 + np.dot(g_r32, x - x_r32)),
                    base_grad=g_r32.copy(),
                    constraint_values=cv
                    + np.array([float(np.dot(row, x - x_r32)) for row in cg]),
                    constraint_grads=cg,
                ),
                SQPSettings(
                    max_outer_steps=1,
                    max_physics_evals=1,
                    feasibility_tol=7e-7,
                    stationarity_tol=7e-7,
                    dynamic_objective_scale=False,
                    global_step_box=None,
                ),
                base_bounds=b_r32,
            )
            self.assertFalse(r_s32.success, (rev, r_s32.message))

        # Codex R32 exact arithmetic advisory: extreme exponent spans never
        # underflow or overflow to NaN.
        self.assertEqual(
            _exact_dot(np.array([1e300, -1e300, 1e-300]), np.ones(3)), 1e-300
        )
        self.assertEqual(_exact_fsum([1e308, 1e308, -1e308, -1e308]), 0.0)

        # Codex R33 advisory: scaled Euclidean norms prevent 1e-170 underflow
        # false success and 1e155 overflow ValueError in witness and boxed SQP.
        w_tiny = nonnegative_kkt_witness(
            np.array([1e-170]), np.zeros(0), (), stationarity_tol=5e-171
        )
        self.assertEqual(w_tiny.stationarity_norm, 1e-170)
        w_huge = nonnegative_kkt_witness(np.array([1e155]), np.zeros(0), ())
        self.assertEqual(w_huge.stationarity_norm, 1e155)
        r_sqp_tiny = minimize_boxed_sqp(
            np.array([0.0]),
            [],
            lambda x: ALMPhysics(
                1.0 + 1e-170 * float(x[0]),
                np.array([1e-170]),
                np.zeros(0),
                (),
            ),
            SQPSettings(
                max_outer_steps=1,
                max_physics_evals=1,
                stationarity_tol=5e-171,
                dynamic_objective_scale=False,
                global_step_box=None,
            ),
        )
        self.assertFalse(r_sqp_tiny.success)
        self.assertEqual(r_sqp_tiny.kkt_witness.stationarity_norm, 1e-170)
        r_sqp_huge = minimize_boxed_sqp(
            np.array([0.0]),
            [],
            lambda x: ALMPhysics(
                1.0 + 1e155 * float(x[0]),
                np.array([1e155]),
                np.zeros(0),
                (),
            ),
            SQPSettings(
                max_outer_steps=1,
                max_physics_evals=1,
                dynamic_objective_scale=False,
                global_step_box=None,
            ),
        )
        self.assertFalse(r_sqp_huge.success)
        self.assertEqual(r_sqp_huge.kkt_witness.stationarity_norm, 1e155)

    def test_sqp_and_hybrid_enforce_signal_mismatch_and_scalar_bounds(self) -> None:
        # Codex R29-F02: SQP and hybrid must refuse convergence when explicit
        # surrogate/hard channels disagree on a positive-multiplier row.
        def mismatch_phys(x: np.ndarray) -> ALMPhysics:
            v = float(x[0])
            surr = np.array([-v - 1e-9])
            hard = np.array([-v - 0.5])
            return ALMPhysics(
                base_value=1.0 + v,
                base_grad=np.array([1.0]),
                constraint_values=surr,
                constraint_grads=(np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                    "surrogate_signed_constraint_values": surr,
                    "hard_dual_update_values": hard,
                },
            )

        r_sqp = minimize_boxed_sqp(
            np.array([0.0]), ["c"], mismatch_phys, SQPSettings(max_outer_steps=2)
        )
        self.assertFalse(r_sqp.success)
        self.assertNotEqual(r_sqp.termination_reason, "converged")

        r_hyb = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            ["c"],
            mismatch_phys,
            alm_settings=AdaptiveALMSettings(max_outer_iterations=2),
            sqp_settings=SQPSettings(max_outer_steps=2),
        )
        self.assertFalse(r_hyb.success)
        self.assertNotEqual(r_hyb.termination_reason, "converged")

        # Codex R30-F02: hard-channel complementarity > feasibility_tol must block
        # success in ALM, SQP, and hybrid (both with and without polish) even when
        # |surrogate - hard| <= feasibility_tol.
        def hard_comp_phys(x: np.ndarray) -> ALMPhysics:
            v = float(x[0])
            surr = np.array([-v - 1e-9])
            hard = np.array([-v - 1e-7])
            return ALMPhysics(
                base_value=1.0 + 100.0 * v,
                base_grad=np.array([100.0]),
                constraint_values=surr,
                constraint_grads=(np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                    "surrogate_signed_constraint_values": surr,
                    "hard_dual_update_values": hard,
                },
            )

        for bud in (1, 5, 10, 15, 25):
            r_hb = minimize_alm_sqp_hybrid(
                np.array([0.0]), ["c"], hard_comp_phys, max_physics_evals=bud
            )
            if r_hb.success:
                if r_hb.selected == "alm":
                    hc = float(
                        np.dot(
                            r_hb.alm_result.multipliers,
                            np.maximum(0.0, -r_hb.alm_result.hard_constraint_values),
                        )
                    )
                else:
                    hc = float(
                        np.dot(
                            r_hb.sqp_result.kkt_witness.multipliers,
                            np.maximum(0.0, -r_hb.sqp_result.hard_constraint_values),
                        )
                    )
                self.assertLessEqual(hc, 1e-6)

        r_hb_loose = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            ["c"],
            hard_comp_phys,
            alm_settings=AdaptiveALMSettings(feasibility_tol=1e-4, max_outer_iterations=4),
            sqp_settings=SQPSettings(feasibility_tol=1e-6),
            alm_eval_fraction=1.0,
            max_physics_evals=20,
        )
        self.assertFalse(r_hb_loose.success)
        self.assertNotEqual(r_hb_loose.termination_reason, "converged")

        # Codex R31-F01: hybrid must enforce shifted hard complementarity with
        # positive margins both with and without polish.
        for bud in (10, 20):
            r_hm = minimize_alm_sqp_hybrid(
                np.array([0.0]),
                ["c"],
                hard_comp_phys,
                alm_settings=AdaptiveALMSettings(
                    feasibility_tol=1e-4, max_outer_iterations=4
                ),
                sqp_settings=SQPSettings(feasibility_tol=1e-6),
                alm_eval_fraction=1.0,
                max_physics_evals=bud,
                constraint_margins=[1e-8],
            )
            self.assertFalse(r_hm.success)
            self.assertNotEqual(r_hm.termination_reason, "converged")

        # Codex R31-F02: direct SQP must enforce hard complementarity even when
        # the redundant surrogate_signed_constraint_values extra is omitted.
        def hard_only_phys(x: np.ndarray) -> ALMPhysics:
            v = float(x[0])
            surr = np.array([-v - 1e-9])
            hard = np.array([-v - 1e-7])
            return ALMPhysics(
                base_value=1.0 + 100.0 * v,
                base_grad=np.array([100.0]),
                constraint_values=surr,
                constraint_grads=(np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                    "hard_dual_update_values": hard,
                },
            )

        r_sqp_no_surr = minimize_boxed_sqp(
            np.array([0.0]), ["c"], hard_only_phys, SQPSettings(max_outer_steps=2)
        )
        self.assertFalse(r_sqp_no_surr.success)
        self.assertNotEqual(r_sqp_no_surr.termination_reason, "converged")

        # Self-audit: surrogate == hard while smooth != hard must also be gated.
        def surr_eq_hard_phys(x: np.ndarray) -> ALMPhysics:
            v = float(x[0])
            smooth = np.array([-v - 1e-9])
            hard = np.array([-v - 1e-7])
            return ALMPhysics(
                base_value=1.0 + 100.0 * v,
                base_grad=np.array([100.0]),
                constraint_values=smooth,
                constraint_grads=(np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                    "surrogate_signed_constraint_values": hard,
                    "hard_dual_update_values": hard,
                },
            )

        r_sqp_sh = minimize_boxed_sqp(
            np.array([0.0]), ["c"], surr_eq_hard_phys, SQPSettings(max_outer_steps=2)
        )
        self.assertFalse(r_sqp_sh.success)
        self.assertNotEqual(r_sqp_sh.termination_reason, "converged")
        for bud in (10, 20):
            r_hyb_sh = minimize_alm_sqp_hybrid(
                np.array([0.0]),
                ["c"],
                surr_eq_hard_phys,
                alm_settings=AdaptiveALMSettings(
                    feasibility_tol=1e-4, max_outer_iterations=4
                ),
                sqp_settings=SQPSettings(feasibility_tol=1e-6),
                alm_eval_fraction=1.0,
                max_physics_evals=bud,
                constraint_margins=[1e-8],
            )
            self.assertFalse(r_hyb_sh.success)
            self.assertNotEqual(r_hyb_sh.termination_reason, "converged")

        # Codex R32-F01: hybrid must enforce explicit surrogate disagreement
        # during certification even when smooth == hard (with/without margins).
        def surr_disagree_phys(x: np.ndarray) -> ALMPhysics:
            v = float(x[0])
            sh = np.array([-v - 1e-9])
            surr = np.array([-v - 5e-5])
            return ALMPhysics(
                base_value=1.0 + v,
                base_grad=np.array([1.0]),
                constraint_values=sh,
                constraint_grads=(np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": sh,
                    "hard_violation_values": np.maximum(sh, 0.0),
                    "surrogate_signed_constraint_values": surr,
                    "hard_dual_update_values": sh,
                },
            )

        for marg in (None, [1e-8]):
            for bud in (4, 5):
                r_sd = minimize_alm_sqp_hybrid(
                    np.array([0.0]),
                    ["c"],
                    surr_disagree_phys,
                    alm_settings=AdaptiveALMSettings(
                        feasibility_tol=1e-4, max_outer_iterations=4
                    ),
                    sqp_settings=SQPSettings(),
                    alm_eval_fraction=1.0,
                    max_physics_evals=bud,
                    constraint_margins=marg,
                )
                self.assertFalse(r_sd.success, (marg, bud, r_sd))
                self.assertNotEqual(r_sd.termination_reason, "converged")

        # Surrogate complementarity > tol when |surr - hard| <= tol and smooth == hard.
        def surr_comp_phys(x: np.ndarray) -> ALMPhysics:
            v = float(x[0])
            sh = np.array([-v - 1e-9])
            surr = np.array([-v - 1e-7])
            return ALMPhysics(
                base_value=1.0 + 100.0 * v,
                base_grad=np.array([100.0]),
                constraint_values=sh,
                constraint_grads=(np.array([-1.0]),),
                extras={
                    "hard_signed_constraint_values": sh,
                    "hard_violation_values": np.maximum(sh, 0.0),
                    "surrogate_signed_constraint_values": surr,
                    "hard_dual_update_values": sh,
                },
            )

        r_sqp_sc = minimize_boxed_sqp(
            np.array([0.0]), ["c"], surr_comp_phys, SQPSettings(max_outer_steps=2)
        )
        self.assertFalse(r_sqp_sc.success)
        self.assertNotEqual(r_sqp_sc.termination_reason, "converged")

        # Codex R33-F01: hybrid must not falsely certify 1e12-scale ALM
        # cancellation across evaluation budgets 1, 2, and 5.
        def r33_cancel_phys(x: np.ndarray) -> ALMPhysics:
            v = float(x[0])
            return ALMPhysics(
                base_value=1.0 - 3e11 * v,
                base_grad=np.array([-3e11]),
                constraint_values=np.array([3e-7 + 1e12 * v]),
                constraint_grads=(np.array([1e12]),),
            )

        for bud in (1, 2, 5):
            r_h33 = minimize_alm_sqp_hybrid(
                np.array([0.0]),
                ["g"],
                r33_cancel_phys,
                alm_settings=AdaptiveALMSettings(
                    relative_penalty_init=1e6, max_outer_iterations=1
                ),
                alm_eval_fraction=1.0,
                max_physics_evals=bud,
            )
            self.assertFalse(r_h33.success, (bud, r_h33))
            self.assertNotEqual(r_h33.termination_reason, "converged")

        # Codex R34-F01: SQP and hybrid must compute exact KKT residuals in
        # original physical units before dividing by the objective reference.
        def r34_ref_phys(x: np.ndarray) -> ALMPhysics:
            v = float(x[0])
            return ALMPhysics(
                base_value=3.3 - 8.25e11 * v,
                base_grad=np.array([-8.25e11]),
                constraint_values=np.array([1e12 * v]),
                constraint_grads=(np.array([1e12]),),
            )

        for max_evals in (None, 1):
            for marg in (None, [1e-8]):
                cfg = (
                    SQPSettings()
                    if max_evals is None
                    else SQPSettings(max_physics_evals=max_evals)
                )
                r_s34 = minimize_boxed_sqp(
                    np.array([0.0]),
                    ["g"],
                    r34_ref_phys,
                    cfg,
                    constraint_margins=marg,
                )
                self.assertFalse(r_s34.success, (max_evals, marg, r_s34))
                self.assertNotEqual(r_s34.termination_reason, "converged")
                self.assertAlmostEqual(
                    r_s34.kkt_witness.stationarity_norm,
                    4.440892098500626e-5,
                    places=12,
                )

        for bud in (2, 5):
            r_h34 = minimize_alm_sqp_hybrid(
                np.array([0.0]),
                ["g"],
                r34_ref_phys,
                max_physics_evals=bud,
            )
            self.assertFalse(r_h34.success, (bud, r_h34))
            self.assertNotEqual(r_h34.termination_reason, "converged")

        # Codex R35-F01: MILP scaling must not emit sub-1e-9 residual coeffs or
        # let big-M primal tolerance amplify disabled/zero excess variables.
        x0_r35 = np.array([3e-7, 1.1e-6])
        grad_r35 = np.array([-30249997.0, 57750000.0])
        row_r35 = np.array([11e6, -21e6])
        for f0 in (0.03, 1e-6, 1e-12):
            for max_evals in (None, 1):
                cfg = (
                    SQPSettings()
                    if max_evals is None
                    else SQPSettings(max_physics_evals=max_evals)
                )
                r_s35 = minimize_boxed_sqp(
                    x0_r35,
                    ["g"],
                    lambda x, f0=f0: ALMPhysics(
                        float(f0 + grad_r35 @ (x - x0_r35)),
                        grad_r35,
                        np.array([row_r35 @ (x - x0_r35)]),
                        (row_r35,),
                    ),
                    cfg,
                    base_bounds=[(0.0, None)] * 2,
                )
                self.assertTrue(r_s35.success, (f0, max_evals, r_s35.message))
                self.assertAlmostEqual(
                    float(r_s35.kkt_witness.multipliers[0]), 2.75, places=9
                )
                self.assertAlmostEqual(
                    r_s35.kkt_witness.stationarity_norm, 3e-7, places=12
                )

        # 3D variant where all three clipping binaries are individually <= 1e-6,
        # yet only clipping coord 0 (u=2.75) satisfies the joint L2 cap.
        x0_3d = np.array([3e-7, 9e-7, 9e-7])
        grad_3d = np.array([-30249997.0, 57750000.0, 57750000.0])
        row_3d = np.array([11e6, -21e6, -21e6])
        r_3d = minimize_boxed_sqp(
            x0_3d,
            ["g"],
            lambda x: ALMPhysics(
                float(0.03 + grad_3d @ (x - x0_3d)),
                grad_3d,
                np.array([row_3d @ (x - x0_3d)]),
                (row_3d,),
            ),
            SQPSettings(max_physics_evals=1),
            base_bounds=[(0.0, None)] * 3,
        )
        self.assertTrue(r_3d.success, r_3d.message)
        self.assertAlmostEqual(
            float(r_3d.kkt_witness.multipliers[0]), 2.75, places=9
        )

        # Codex R29-F03: scalar SciPy Bounds(-1, 1) and None endpoints work for multi-DOF.
        def quad2(x: np.ndarray) -> ALMPhysics:
            return ALMPhysics(
                float(np.sum((x - 2.0) ** 2)),
                2.0 * (x - 2.0),
                np.zeros(0),
                (),
            )

        for b_multi in (Bounds(-1, 1), Bounds(None, 1.0)):
            r_s2 = minimize_boxed_sqp(np.array([0.0, 0.0]), [], quad2, base_bounds=b_multi)
            self.assertTrue(r_s2.success)
            np.testing.assert_allclose(r_s2.x, [1.0, 1.0], atol=1e-5)
            r_h2 = minimize_alm_sqp_hybrid(np.array([0.0, 0.0]), [], quad2, base_bounds=b_multi)
            self.assertTrue(r_h2.success)
            np.testing.assert_allclose(r_h2.x, [1.0, 1.0], atol=1e-5)

        w_b2 = nonnegative_kkt_witness(
            np.array([-2.0, -2.0]),
            np.zeros(0),
            (),
            x=np.array([1.0, 1.0]),
            base_bounds=Bounds(-1, 1),
        )
        self.assertEqual(w_b2.stationarity_norm, 0.0)

    def test_audit_sqp_and_hybrid_contract_regressions(self) -> None:
        # #1 & #2: max_violation honors feasibility_values/topo; invalid extras rejected.
        r_leg = minimize_boxed_sqp(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(
                float(x[0] ** 2),
                np.array([2.0 * x[0]]),
                np.array([-0.1]),
                (np.zeros(1),),
                extras={"feasibility_values": [0.2], "dual_update_values": [0.2]},
            ),
            SQPSettings(max_outer_steps=1),
        )
        self.assertAlmostEqual(r_leg.max_violation, 0.2, places=12)

        r_topo = minimize_boxed_sqp(
            np.array([0.0]),
            ["topo"],
            lambda x: ALMPhysics(float(x[0] ** 2), np.array([2.0 * x[0]]), np.array([0.5]), (np.zeros(1),)),
            SQPSettings(max_outer_steps=1),
            topological_constraint_indices=(0,),
        )
        self.assertAlmostEqual(r_topo.max_violation, 0.5, places=12)

        for bad_ex in (
            {"dual_update_values": [0.1, 0.2]},
            {"search_step_success": "false"},
            {"surrogate_signed_constraint_values": [np.nan]},
        ):
            with self.assertRaises(ValueError):
                minimize_boxed_sqp(
                    np.array([0.0]),
                    ["c"],
                    lambda x, ex=bad_ex: ALMPhysics(1.0, np.zeros(1), np.array([-0.1]), (np.zeros(1),), extras=ex),
                )

        # #3: never emit termination_reason='converged' with success=False;
        # topological-only margins must not bypass physical complementarity.
        r_31c = minimize_boxed_sqp(
            np.array([0.5]),
            ["topo", "c"],
            lambda x: ALMPhysics(1e-8, np.array([100.0]), np.array([-0.1, -1e-7]), (np.zeros(1), np.array([-1.0]))),
            SQPSettings(max_outer_steps=1, feasibility_tol=1e-6, stationarity_tol=1e-6),
            base_bounds=[(0.0, 1.0)],
            constraint_margins=[0.1, 0.0],
            topological_constraint_indices=(0,),
        )
        self.assertFalse(r_31c.termination_reason == "converged" and not r_31c.success)
        self.assertFalse(r_31c.success)

        # #4: reaching exact KKT optimum on final outer step returns converged.
        r_fin = minimize_boxed_sqp(
            np.array([1.2]),
            ["c"],
            lambda x: ALMPhysics(float(x[0] ** 2), np.array([2.0 * x[0]]), np.array([1.0 - x[0]]), (np.array([-1.0]),)),
            SQPSettings(max_outer_steps=1),
        )
        self.assertTrue(r_fin.success)
        self.assertEqual(r_fin.termination_reason, "converged")

        # #6: malformed ALMPhysics on call 2 propagates loudly.
        calls = [0]

        def bad_call2(x):
            calls[0] += 1
            if calls[0] == 1:
                return ALMPhysics(float((x[0] - 1.0) ** 2), np.array([2.0 * (x[0] - 1.0)]), np.zeros(0), ())
            return ALMPhysics(1.0, np.zeros(2), np.zeros(0), ())

        with self.assertRaises(ValueError):
            minimize_boxed_sqp(np.array([0.0]), [], bad_call2)

        # #8, #9, #18: SQPSettings string/bool, 2D scales, (inf, inf), Bounds parity.
        with self.assertRaises(ValueError):
            SQPSettings(trust_radius_init="0.5")
        with self.assertRaises(ValueError):
            minimize_boxed_sqp(
                np.array([0.0, 0.0]),
                [],
                lambda x: ALMPhysics(0.0, np.zeros(2), np.zeros(0), ()),
                variable_scales=np.ones((1, 2)),
            )
        with self.assertRaises(ValueError):
            minimize_boxed_sqp(
                np.array([0.0]),
                [],
                lambda x: ALMPhysics(0.0, np.zeros(1), np.zeros(0), ()),
                base_bounds=[(np.inf, np.inf)],
            )
        r_b = minimize_boxed_sqp(
            np.array([0.0]),
            [],
            lambda x: ALMPhysics(float((x[0] - 2.0) ** 2), np.array([2.0 * (x[0] - 2.0)]), np.zeros(0), ()),
            base_bounds=Bounds(-1.0, 1.0),
        )
        self.assertTrue(r_b.success)
        self.assertAlmostEqual(float(r_b.x[0]), 1.0, places=5)

        # #10: hybrid never downgrades converged ALM or returns (False, 'converged').
        r_hyb = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(1.0 - 1e-7 * float(x[0]), np.array([-1e-7]), np.array([-1.0]), (np.zeros(1),)),
            alm_settings=AdaptiveALMSettings(stationarity_tol=1e-6),
            sqp_settings=SQPSettings(stationarity_tol=1e-9, slsqp_ftol=1e-15, max_outer_steps=1),
        )
        self.assertEqual(r_hyb.selected, "alm")
        self.assertTrue(r_hyb.success)

        r_hyb2 = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(1.0, np.zeros(1), np.array([5e-5]), (np.zeros(1),)),
            alm_settings=AdaptiveALMSettings(feasibility_tol=1e-4),
            sqp_settings=SQPSettings(feasibility_tol=1e-6),
            max_physics_evals=1,
        )
        self.assertFalse(r_hyb2.termination_reason == "converged" and not r_hyb2.success)

        # #11: best_physical preserves hard-feasible LSE incumbent.
        def lse_inc(x):
            if float(x[0]) < 0.25:
                return ALMPhysics(
                    2.0 - float(x[0]),
                    np.array([-1.0]),
                    np.array([0.01]),
                    (np.zeros(1),),
                    extras={"hard_signed_constraint_values": [-0.05], "hard_violation_values": [0.0]},
                )
            return ALMPhysics(
                2.0 - float(x[0]),
                np.array([-1.0]),
                np.array([0.005]),
                (np.zeros(1),),
                extras={"hard_signed_constraint_values": [0.004], "hard_violation_values": [0.004]},
            )

        r_lse = minimize_boxed_sqp(np.array([0.0]), ["c"], lse_inc, SQPSettings(max_outer_steps=1))
        self.assertAlmostEqual(r_lse.hard_max_violation, 0.0, places=12)

        # #14, #15, #16: sticky topology_limited reset, tiny global_step_box, tie non-restore.
        def sticky_phys(x):
            v = float(x[0])
            if 0.2001 < v < 0.45:
                return ALMPhysics(np.nan, np.array([np.nan]), np.zeros(0), ())
            return ALMPhysics(10.0 - v, np.array([-1.0]), np.zeros(0), ())

        r_st = minimize_boxed_sqp(
            np.array([0.0]),
            [],
            sticky_phys,
            SQPSettings(max_outer_steps=10, trust_radius_init=0.5, trust_radius_min=0.05, trust_radius_shrink=0.4, trust_radius_grow=1.1),
            topological_check_fn=lambda x: (float(x[0]) <= 0.45, "topo crossed"),
        )
        self.assertEqual(r_st.termination_reason, "trust_radius_floor")

        r_gb = minimize_boxed_sqp(
            np.array([0.0]),
            [],
            lambda x: ALMPhysics(1e16 + float(x[0]), np.array([1.0]), np.zeros(0), ()),
            SQPSettings(
                global_step_box=1e-9,
                trust_radius_init=1e-10,
                trust_radius_min=1e-12,
                trust_radius_max=1e-9,
                dynamic_objective_scale=False,
                slsqp_ftol=1e-6,
            ),
        )
        self.assertNotEqual(r_gb.termination_reason, "global_box_limited")

        r_tie = minimize_boxed_sqp(
            np.array([0.0]),
            ["c"],
            lambda x: ALMPhysics(1.0, np.array([-1e-5]), np.array([-0.1]), (np.zeros(1),)),
            SQPSettings(max_outer_steps=1),
        )
        self.assertFalse(r_tie.restored_best_feasible)

    def test_exact_clip_pattern_enumeration_and_residual_shifted_milp(self) -> None:
        # Codex R36 reproducer: 4D 2-constraint 1e8-scale high-cancellation KKT
        # point near zero lower bounds where big-M MILP integrality leakage fails.
        x0 = np.array([3e-7, 9e-7, 9e-7, 9e-7])
        rows = 1e8 * np.array(
            [[4.0, 12.0, -22.0, 27.0], [-1.0, 29.0, 20.0, 22.0]]
        )
        grad = np.array(
            [-174999997.0, -4525000000.0, -850000000.0, -4775000000.0]
        )
        for order in ((0, 1), (1, 0)):
            r_ord = rows[list(order)]
            for f_scale in (1e-6, 1.0, 1e6):
                g_s = grad * f_scale

                def _phys(x, f0=f_scale, gs=g_s, r_mat=r_ord):
                    d = x - x0
                    return ALMPhysics(
                        float(f0 + gs @ d), gs, r_mat @ d, tuple(r_mat)
                    )

                settings_list = (
                    (SQPSettings(), SQPSettings(max_physics_evals=1))
                    if f_scale == 1.0
                    else (SQPSettings(max_physics_evals=1),)
                )
                for cfg in settings_list:
                    res = minimize_boxed_sqp(
                        x0,
                        ("g0", "g1"),
                        _phys,
                        cfg,
                        base_bounds=[(0.0, None)] * 4,
                    )
                    self.assertTrue(
                        res.success,
                        msg=(
                            f"order={order} f_scale={f_scale} "
                            f"reason={res.termination_reason} "
                            f"stat={res.kkt_witness.stationarity_norm}"
                        ),
                    )
                    self.assertEqual(res.kkt_witness.complementarity_gap, 0.0)
                    if f_scale <= 1.0:
                        self.assertLessEqual(
                            res.kkt_witness.stationarity_norm, 3.01e-7
                        )
            # Also without tolerances (global optimum over all <= 64 patterns).
            w_notol = nonnegative_kkt_witness(
                grad,
                np.zeros(2),
                tuple(r_ord),
                x=x0,
                base_bounds=[(0.0, None)] * 4,
            )
            self.assertLessEqual(w_notol.stationarity_norm, 3.01e-7)
            self.assertEqual(w_notol.complementarity_gap, 0.0)

        # Negative controls: must not falsely certify non-stationary, slack-
        # violating, or negative-multiplier problems.
        u_true = np.array([0.75, 1.25])
        w_bad_stat = nonnegative_kkt_witness(
            np.array([3.0, 2e-6, 0.0, 0.0]) - rows.T @ u_true,
            np.zeros(2),
            tuple(rows),
            x=np.array([3e-7, 0.5, 0.5, 0.5]),
            base_bounds=[(0.0, None)] * 4,
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertGreater(w_bad_stat.stationarity_norm, 1.3e-6)

        w_bad_comp = nonnegative_kkt_witness(
            np.array([3.0, 0.0, 0.0, 0.0]) - rows.T @ u_true,
            np.array([-1.05e-6 / 0.75, 0.0]),
            tuple(rows),
            x=x0,
            base_bounds=[(0.0, None)] * 4,
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertTrue(
            w_bad_comp.stationarity_norm > 1e-6
            or w_bad_comp.complementarity_gap > 1e-6
        )

        w_neg_mult = nonnegative_kkt_witness(
            np.array([3.0, 0.0, 0.0, 0.0]) - rows.T @ np.array([-0.75, 1.25]),
            np.zeros(2),
            tuple(rows),
            x=x0,
            base_bounds=[(0.0, None)] * 4,
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertGreater(w_neg_mult.stationarity_norm, 1e-6)
        self.assertTrue(np.all(w_neg_mult.multipliers >= 0.0))

        # All-clipped pattern (free_rows empty, positive multiplier required).
        w_all = nonnegative_kkt_witness(
            np.array([-1e8, -1e8]),
            np.array([0.0]),
            (np.array([1e8, 1e8]),),
            x=np.array([1e-7, 1e-7]),
            base_bounds=[(0.0, None), (0.0, None)],
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertLessEqual(w_all.stationarity_norm, 2e-7)

        # Underdetermined free rows with active upper-clip constraints at 1e8.
        a_ud = 1e8 * np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
        g_ud = np.array([-1e8 + 5.0, -1e8 + 5.0, -3e8])
        w_ud = nonnegative_kkt_witness(
            g_ud,
            np.zeros(3),
            tuple(a_ud.T),
            x=np.array([2e-7, 2e-7, 0.5]),
            base_bounds=[(0.0, None)] * 3,
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertLessEqual(w_ud.stationarity_norm, 3e-7)

        # 60D 1e8-scale high-cancellation (> 64 feasible clip patterns): exercises
        # the residual-shifted MILP + O(1) epigraph path.
        rng = np.random.default_rng(42)
        a_60 = 1e8 * rng.integers(-25, 26, size=(60, 4)).astype(float)
        u_60 = np.array([0.75, 1.25, 0.5, 1.5])
        r_60 = np.zeros(60)
        r_60[0] = 3.0
        r_60[1] = -4.0
        g_60 = r_60 - a_60 @ u_60
        x_60 = np.full(60, 0.5)
        x_60[:10] = 2e-7
        x_60[1] = 1.0 - 2e-7
        w_60 = nonnegative_kkt_witness(
            g_60,
            np.zeros(4),
            tuple(a_60.T),
            x=x_60,
            base_bounds=[(0.0, 1.0)] * 60,
            stationarity_tol=1e-6,
            complementarity_tol=1e-6,
        )
        self.assertLessEqual(w_60.stationarity_norm, 3e-7)
        self.assertEqual(w_60.complementarity_gap, 0.0)

    def test_extreme_scale_lp_overflow_and_mutating_hybrid_callback(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Parallel-row LP slack elimination across 325 orders of magnitude.
            for scale in (1e-170, 1e-15, 1.0, 1e155):
                a_row = np.array([scale, 0.0])
                w_par = nonnegative_kkt_witness(
                    -np.array([scale, 0.0]),
                    np.array([-1e-5, 0.0]),
                    (a_row, a_row),
                    stationarity_tol=1e-6,
                    complementarity_tol=1e-6,
                )
                self.assertLessEqual(
                    w_par.stationarity_norm, 1e-12 * max(1.0, scale)
                )
                self.assertEqual(w_par.complementarity_gap, 0.0)

            # Extreme objective_scale_floor with huge gradient must not crash or warn.
            for max_evals in (1, 5):
                res_ov = minimize_boxed_sqp(
                    np.array([1.0]),
                    (),
                    lambda x: ALMPhysics(
                        1e-200, np.array([1e155]), np.zeros(0), ()
                    ),
                    SQPSettings(
                        objective_scale_floor=1e-200,
                        max_physics_evals=max_evals,
                    ),
                )
                self.assertFalse(res_ov.success)
                self.assertTrue(np.isfinite(res_ov.kkt_witness.stationarity_norm))

        # Mutating evaluate_physics callback must not defeat hybrid surrogate tracking.
        def _mutating_hybrid_phys(x: np.ndarray) -> ALMPhysics:
            x[0] = 12345.0
            return ALMPhysics(
                base_value=1.0,
                base_grad=np.array([0.0]),
                constraint_values=np.array([0.0]),
                constraint_grads=(np.array([0.0]),),
                extras={
                    "hard_signed_constraint_values": np.array([0.0]),
                    "surrogate_signed_constraint_values": np.array([5e-4]),
                },
            )

        h_mut = minimize_alm_sqp_hybrid(
            np.array([0.0]),
            ("c0",),
            _mutating_hybrid_phys,
            alm_settings=AdaptiveALMSettings(
                feasibility_tol=1e-3,
                max_outer_iterations=1,
                max_physics_evals=1,
            ),
            sqp_settings=SQPSettings(feasibility_tol=1e-6, max_physics_evals=1),
            alm_eval_fraction=1.0,
            max_physics_evals=1,
        )
        self.assertTrue(h_mut.alm_result.success)
        self.assertFalse(h_mut.success)
        self.assertEqual(h_mut.termination_reason, "feasibility_tol_not_met")

    def test_ruiz_equilibration_anisotropy_and_1e308_norm_overflow(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Exact Codex 90eea2d blocker: 2^52 row-scale anisotropy makes
            # column-only scaling numerically rank-deficient.
            x0 = np.full(2, 0.5)
            rows = np.array([[2.0 ** 40, 2.0 ** -13], [2.0 ** 40, 2.0 ** -12]])
            grad = np.array([-(2.0 ** 41), -13.0 / 32768.0])
            for order in ((0, 1), (1, 0)):
                r_ord = rows[list(order)]
                for f0 in (1e-6, 1.0, 1e6):
                    gs = grad * f0

                    def _phys(x, f_val=f0, g_val=gs, r_mat=r_ord):
                        d = x - x0
                        return ALMPhysics(
                            float(f_val + g_val @ d),
                            g_val,
                            r_mat @ d,
                            tuple(r_mat),
                        )

                    cfgs = (
                        (SQPSettings(), SQPSettings(max_physics_evals=1))
                        if f0 == 1.0
                        else (SQPSettings(max_physics_evals=1),)
                    )
                    bounds_cases = (
                        ([(0.0, None)] * 2, None)
                        if f0 == 1.0
                        else ([(0.0, None)] * 2,)
                    )
                    for b_case in bounds_cases:
                        for cfg in cfgs:
                            res = minimize_boxed_sqp(
                                x0, ("g0", "g1"), _phys, cfg, base_bounds=b_case
                            )
                            self.assertTrue(
                                res.success,
                                msg=(
                                    f"order={order} f0={f0} b={b_case} "
                                    f"reason={res.termination_reason} "
                                    f"stat={res.kkt_witness.stationarity_norm}"
                                ),
                            )
                            self.assertEqual(
                                res.kkt_witness.complementarity_gap, 0.0
                            )
                            if f0 == 1.0:
                                self.assertEqual(
                                    res.kkt_witness.stationarity_norm, 0.0
                                )

            # 3D near-bound clip + 2^40/2^-13 row anisotropy.
            w_3d = nonnegative_kkt_witness(
                np.array([3.0 + 0.5e8, -(2.0 ** 41), -13.0 / 32768.0]),
                np.zeros(2),
                (
                    np.array([1e8, 2.0 ** 40, 2.0 ** -13]),
                    np.array([-1e8, 2.0 ** 40, 2.0 ** -12]),
                ),
                x=np.array([3e-7, 0.5, 0.5]),
                base_bounds=[(0.0, None)] * 3,
                stationarity_tol=1e-6,
                complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_3d.stationarity_norm, 3.01e-7)

            # Simultaneous 2^80 row and 2^-40 column anisotropy.
            dr = np.array([2.0 ** 40, 2.0 ** -40])
            dc = np.array([1.0, 2.0 ** -40])
            m_mat = np.array([[1.0, 1.0], [0.5, 1.0]])
            a_rc = (dr[:, None] * m_mat) * dc[None, :]
            g_rc = -(dr * (m_mat @ np.array([0.75, 1.25])))
            w_rc = nonnegative_kkt_witness(
                g_rc,
                np.zeros(2),
                tuple(a_rc.T),
                stationarity_tol=1e-6,
                complementarity_tol=1e-6,
            )
            self.assertEqual(w_rc.stationarity_norm, 0.0)

            # Row anisotropy + parallel slack row shifts weight to zero-slack copy.
            rows_par = (
                np.array([2.0 ** 40, 2.0 ** -13]),
                np.array([2.0 ** 40, 2.0 ** -12]),
                np.array([2.0 ** 40, 2.0 ** -13]),
            )
            w_par = nonnegative_kkt_witness(
                grad,
                np.array([-1e-4, 0.0, 0.0]),
                rows_par,
                stationarity_tol=1e-6,
                complementarity_tol=1e-6,
            )
            self.assertEqual(w_par.stationarity_norm, 0.0)
            self.assertEqual(w_par.complementarity_gap, 0.0)

            # Inconsistent anisotropic system preserves physical L2 minimum.
            w_inc = nonnegative_kkt_witness(
                np.array([-1e6, -2.0]),
                np.zeros(1),
                (np.array([1e6, 1e-6]),),
            )
            self.assertAlmostEqual(w_inc.stationarity_norm, 2.0, places=5)

            # 4x1e308 inputs whose Euclidean norm overflows float64 must still
            # recover exact u=[1] with zero warnings (exact, parallel, near-bound).
            g_308 = np.full(4, -1e308)
            a_308 = np.full(4, 1e308)
            for bounds in (None, [(0.0, None)] * 4):
                w_308 = nonnegative_kkt_witness(
                    g_308,
                    np.zeros(1),
                    (a_308,),
                    x=None if bounds is None else np.full(4, 0.5),
                    base_bounds=bounds,
                    stationarity_tol=1e-6,
                    complementarity_tol=1e-6,
                )
                self.assertEqual(w_308.stationarity_norm, 0.0)
                self.assertEqual(w_308.complementarity_gap, 0.0)
                np.testing.assert_allclose(w_308.multipliers, [1.0], rtol=0, atol=0)

            w_308_par = nonnegative_kkt_witness(
                g_308,
                np.array([-1e-5, 0.0]),
                (a_308, a_308),
                stationarity_tol=1e-6,
                complementarity_tol=1e-6,
            )
            self.assertEqual(w_308_par.stationarity_norm, 0.0)
            self.assertEqual(w_308_par.complementarity_gap, 0.0)

            w_308_clip = nonnegative_kkt_witness(
                np.array([-0.5e308, -1e308, -1e308, -1e308]),
                np.zeros(1),
                (a_308,),
                x=np.array([3e-7, 0.5, 0.5, 0.5]),
                base_bounds=[(0.0, None)] * 4,
                stationarity_tol=1e-6,
                complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_308_clip.stationarity_norm, 3.01e-7)

    def test_joint_ulp_lattice_order_invariance_and_op03_preservation(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Exact Codex ffb6cac blocker #1: underdetermined 4-constraint
            # anisotropic system requiring multi-coordinate ULP adjustment,
            # verified across multiple constraint permutations and boxed SQP
            # with zero SciPy trf_linear invalid-multiply warnings.
            a_mat = np.exp2([26.0, 40.0, -13.0, -20.0])[:, None] * np.array(
                [
                    [-2.0, 11.0, -1.0, 7.0],
                    [10.0, -11.0, -9.0, -12.0],
                    [0.0, 5.0, -9.0, -5.0],
                    [10.0, -7.0, -8.0, 7.0],
                ]
            )
            grad = np.array(
                [-1493172226.0, 31610959298560.0, 23.0 / 32768.0, -21.0 / 4194304.0]
            )
            x0 = np.array([-2e-7, 0.5, 0.5, 0.5])
            slack = np.array([2.0 ** -23, 2.0 ** -24, 0.0, 0.0])
            bounds = [(None, 0.0)] + [(0.0, None)] * 3

            for perm in (
                [0, 1, 2, 3],
                [3, 2, 1, 0],
                [1, 3, 0, 2],
                [2, 0, 3, 1],
            ):
                w = nonnegative_kkt_witness(
                    grad,
                    -slack[perm],
                    tuple(a_mat[:, perm].T),
                    x=x0,
                    base_bounds=bounds,
                    stationarity_tol=1e-6,
                    complementarity_tol=1e-6,
                )
                self.assertLessEqual(w.stationarity_norm, 2.01e-7)
                self.assertLessEqual(w.complementarity_gap, 1e-6)

            for perm in ([0, 1, 2, 3], [3, 2, 1, 0]):
                rows_p = a_mat[:, perm].T
                sl_p = slack[perm]

                def _phys(x, r_m=rows_p, s_v=sl_p):
                    d = x - x0
                    return ALMPhysics(
                        float(1.0 + grad @ d), grad, -s_v + r_m @ d, tuple(r_m)
                    )

                for cfg in (SQPSettings(), SQPSettings(max_physics_evals=1)):
                    res = minimize_boxed_sqp(
                        x0, ("g0", "g1", "g2", "g3"), _phys, cfg, base_bounds=bounds
                    )
                    self.assertTrue(
                        res.success,
                        msg=(
                            f"perm={perm} reason={res.termination_reason} "
                            f"stat={res.kkt_witness.stationarity_norm}"
                        ),
                    )
                    self.assertLessEqual(res.kkt_witness.stationarity_norm, 2.01e-7)
                    self.assertLessEqual(res.kkt_witness.complementarity_gap, 1e-6)

            # Exact Codex ffb6cac blocker #2 (OP-03): complementarity_tol without
            # stationarity_tol must never worsen minimum stationarity.
            w_op03 = nonnegative_kkt_witness(
                np.array([-2.0, -1.0]),
                np.array([-1e-4]),
                (np.array([1.0, 2.0]),),
                complementarity_tol=1e-6,
            )
            self.assertAlmostEqual(
                w_op03.stationarity_norm, float(np.sqrt(1.8)), places=12
            )
            self.assertAlmostEqual(float(w_op03.multipliers[0]), 0.8, places=12)

            w_op03_far = nonnegative_kkt_witness(
                np.array([-2.0, -1.0]),
                np.array([-1e-4]),
                (np.array([1.0, 2.0]),),
                x=np.array([5.0, 5.0]),
                base_bounds=[(0.0, None)] * 2,
                complementarity_tol=1e-6,
            )
            self.assertAlmostEqual(
                w_op03_far.stationarity_norm, float(np.sqrt(1.8)), places=12
            )

            w_op03_near = nonnegative_kkt_witness(
                np.array([-2.0, -1.0]),
                np.array([-1e-4]),
                (np.array([1.0, 2.0]),),
                x=np.array([0.5, 0.5]),
                base_bounds=[(0.0, None)] * 2,
                complementarity_tol=1e-6,
            )
            self.assertAlmostEqual(w_op03_near.stationarity_norm, 0.5, places=12)

            # Exact Codex f847bf2 blocker: complementarity_tol without
            # stationarity_tol must not prune bound-projected minimum-stationarity
            # candidates across any constraint permutation, while still lowering
            # complementarity on the optimal face when feasible.
            grad_c = np.array([-7.0, 6.0, -3.0])
            vals_c = np.array([-1e-4] * 3)
            rows_c = (
                np.array([3.0, 0.0, 2.0]),
                np.array([-4.0, 2.0, -3.0]),
                np.array([1.0, -2.0, 5.0]),
            )
            kw_c = dict(x=[1.0, 1.0, 2.0], base_bounds=[(0.0, None)] * 3)
            for perm in (
                (0, 1, 2),
                (0, 2, 1),
                (1, 0, 2),
                (1, 2, 0),
                (2, 0, 1),
                (2, 1, 0),
            ):
                r_p = tuple(rows_c[i] for i in perm)
                v_p = vals_c[list(perm)]
                w0_c = nonnegative_kkt_witness(grad_c, v_p, r_p, **kw_c)
                w1_c = nonnegative_kkt_witness(
                    grad_c, v_p, r_p, complementarity_tol=1e-6, **kw_c
                )
                self.assertAlmostEqual(w0_c.stationarity_norm, 1.0, places=12)
                self.assertAlmostEqual(w1_c.stationarity_norm, 1.0, places=12)
                self.assertLessEqual(
                    w1_c.stationarity_norm, w0_c.stationarity_norm
                )

            w_face_b = nonnegative_kkt_witness(
                grad_c,
                np.array([-1e-4, -1e-4, -1e-4, 0.0, 0.0]),
                rows_c + (rows_c[0], rows_c[1]),
                complementarity_tol=1e-6,
                **kw_c,
            )
            self.assertAlmostEqual(w_face_b.stationarity_norm, 1.0, places=12)
            self.assertLessEqual(w_face_b.complementarity_gap, 1e-6)

            # Exact Codex 6528251 blocker #1: iterators/generators must not be
            # exhausted across OP-03 passes or hybrid ALM->SQP handoff.
            w_iter = nonnegative_kkt_witness(
                [-1.0], [0.0], iter([[1.0]]), complementarity_tol=1e-6
            )
            self.assertEqual(w_iter.stationarity_norm, 0.0)
            self.assertEqual(w_iter.complementarity_gap, 0.0)
            np.testing.assert_allclose(w_iter.multipliers, [1.0])

            w_gen = nonnegative_kkt_witness(
                grad_c,
                vals_c,
                (r for r in rows_c),
                x=[1.0, 1.0, 2.0],
                base_bounds=((0.0, None) for _ in range(3)),
                complementarity_tol=1e-6,
            )
            self.assertAlmostEqual(w_gen.stationarity_norm, 1.0, places=12)

            # Exact Codex 571b443 blocker: deeply materialize nested pair
            # iterators in base_bounds (and copy Bounds/variable_scales) once
            # before ALM so SQP receives identical immutable bounds and scales.
            h_nested_1d = minimize_alm_sqp_hybrid(
                [0.5],
                [],
                lambda x: ALMPhysics(
                    float((x[0] - 1.0) ** 2), 2.0 * (x - 1.0), [], ()
                ),
                alm_settings=AdaptiveALMSettings(
                    max_outer_iterations=2, max_physics_evals=4
                ),
                sqp_settings=SQPSettings(
                    max_outer_steps=2, max_physics_evals=4
                ),
                base_bounds=(iter((0.0, 2.0)) for _ in range(1)),
            )
            self.assertIsNotNone(h_nested_1d.sqp_result)
            self.assertTrue(h_nested_1d.success)
            self.assertAlmostEqual(float(h_nested_1d.x[0]), 1.0, places=6)

            h_gen = minimize_alm_sqp_hybrid(
                np.array([0.5, 0.5]),
                ("g",),
                lambda x: ALMPhysics(
                    float(np.sum((x - 1.0) ** 2)),
                    2.0 * (x - 1.0),
                    np.array([-0.5]),
                    (np.zeros(2),),
                ),
                alm_settings=AdaptiveALMSettings(
                    max_outer_iterations=2, max_physics_evals=4
                ),
                sqp_settings=SQPSettings(
                    max_outer_steps=2, max_physics_evals=4
                ),
                base_bounds=(iter((0.0, 2.0)) for _ in range(2)),
                variable_scales=np.array([1.0, 1.0]),
            )
            self.assertIsNotNone(h_gen.sqp_result)
            self.assertTrue(h_gen.success)

            # Mutating caller-supplied Bounds or variable_scales during phase 1
            # (ALM) must not alter phase 2 (SQP).
            mut_scales = np.array([1.0, 1.0])
            mut_lb = np.array([0.0, 0.0])
            mut_ub = np.array([2.0, 2.0])
            mut_bounds = Bounds(mut_lb, mut_ub)

            def _mutating_hybrid_phys(x):
                mut_scales[0] = 50.0
                mut_lb[0] = 1.8
                mut_ub[0] = 1.9
                return ALMPhysics(
                    float(np.sum((x - 1.0) ** 2)),
                    2.0 * (x - 1.0),
                    np.array([-0.5]),
                    (np.zeros(2),),
                )

            h_mut_bounds = minimize_alm_sqp_hybrid(
                np.array([0.5, 0.5]),
                ("g",),
                _mutating_hybrid_phys,
                alm_settings=AdaptiveALMSettings(
                    max_outer_iterations=1, max_physics_evals=2
                ),
                sqp_settings=SQPSettings(
                    max_outer_steps=4, max_physics_evals=10
                ),
                variable_scales=mut_scales,
                base_bounds=mut_bounds,
            )
            self.assertIsNotNone(h_mut_bounds.sqp_result)
            np.testing.assert_allclose(h_mut_bounds.sqp_result.x, [1.0, 1.0], atol=1e-5)

            # Zero-dimension KKT witness with active rows must return clean zero
            # multipliers without calling Fortran NNLS on an empty matrix.
            w_empty = nonnegative_kkt_witness([], [0.0], [[]])
            self.assertEqual(w_empty.stationarity_norm, 0.0)
            self.assertEqual(w_empty.complementarity_gap, 0.0)
            np.testing.assert_array_equal(w_empty.multipliers, np.array([0.0]))

            # Reject dicts, sets, strings, and booleans on bounds, scales,
            # constraint names, and KKT witness vectors.
            p_simple = lambda x: ALMPhysics(float(x[0] ** 2), 2.0 * x, [], ())
            for bad_bounds in (
                {(0.0, 2.0): "x"},
                [{0.0: "a", 2.0: "b"}],
                {(0.0, 2.0)},
                [{0.0, 2.0}],
            ):
                with self.assertRaises(ValueError):
                    minimize_adaptive_alm([0.5], [], p_simple, base_bounds=bad_bounds)
                with self.assertRaises(ValueError):
                    minimize_boxed_sqp([0.5], [], p_simple, base_bounds=bad_bounds)
                with self.assertRaises(ValueError):
                    minimize_alm_sqp_hybrid([0.5], [], p_simple, base_bounds=bad_bounds)
            for bad_scales in ({1.0: "x"}, {1.0}, (1.0 for _ in range(1))):
                with self.assertRaises(ValueError):
                    minimize_alm_sqp_hybrid(
                        [0.5], [], p_simple, variable_scales=bad_scales
                    )
            for bad_names in ({"g": 1}, {"g"}):
                with self.assertRaises(ValueError):
                    minimize_boxed_sqp([0.5], bad_names, p_simple)
            with self.assertRaises(ValueError):
                nonnegative_kkt_witness("1.0", [0.0], [[1.0]])
            with self.assertRaises(ValueError):
                nonnegative_kkt_witness([True], [0.0], [[1.0]])
            with self.assertRaises(ValueError):
                nonnegative_kkt_witness([1.0], [0.0], {(1.0,): "x"})
            with self.assertRaises(ValueError):
                nonnegative_kkt_witness([1.0], [0.0], {(1.0,)})

            # Exact Codex 6528251 blocker #2: large and tiny finite scales
            # (> 64 patterns in MILP cap row) must not raise OverflowError.
            x0_cap = np.full(7, 5e-7)
            for sc in (1e-250, 1e-162, 1e162, 1e305):
                def _phys_cap(x, s=sc):
                    d = float(np.sum(x - x0_cap))
                    return ALMPhysics(
                        s * (1.0 + d),
                        np.full(7, s),
                        [d],
                        (np.ones(7),),
                    )

                res_cap = minimize_boxed_sqp(
                    x0_cap,
                    ["g"],
                    _phys_cap,
                    SQPSettings(
                        max_physics_evals=1,
                        objective_scale_floor=1e-300 if sc < 1.0 else 1e-12,
                    ),
                    base_bounds=[(0.0, None)] * 7,
                )
                self.assertFalse(res_cap.success)
                self.assertEqual(
                    res_cap.termination_reason, "physics_budget_exhausted"
                )

            x0_kkt = np.full(7, 2e-7)
            g_kkt = np.full(7, -1e162)
            g_kkt[0] = -0.5e162
            res_kkt_162 = minimize_boxed_sqp(
                x0_kkt,
                ["g"],
                lambda x: ALMPhysics(
                    1e162,
                    g_kkt,
                    np.array([float(np.sum(x - x0_kkt))]),
                    (np.ones(7),),
                ),
                SQPSettings(max_physics_evals=1),
                base_bounds=[(0.0, None)] * 7,
            )
            self.assertTrue(res_kkt_162.success)
            self.assertLessEqual(res_kkt_162.kkt_witness.stationarity_norm, 2.01e-7)


if __name__ == "__main__":
    unittest.main()
