"""Essential tests for trust-boxed SQP, hybrid ALM->SQP, and KKT witnesses."""

from __future__ import annotations

from dataclasses import replace
import unittest
import warnings

import numpy as np
from scipy.optimize import Bounds

from simsopt_alm import ALMPhysics
from simsopt_alm.adaptive import AdaptiveALMSettings
from simsopt_alm.sqp import (
    HybridALMSQPResult,
    KKTWitness,
    SQPOuterRecord,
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


class BoxedSQPAndWitnessTests(unittest.TestCase):
    def test_core_sqp_solve_cache_global_box_bounds_scales_budget_and_callbacks(self) -> None:
        calls = []

        def tracked(x):
            calls.append(tuple(float(v) for v in x))
            return _quadratic_physics(x)

        cb_pts = []
        res = minimize_boxed_sqp(
            np.array([0.0, 0.0]),
            [],
            tracked,
            SQPSettings(max_outer_steps=10, trust_radius_init=0.25, trust_radius_max=1.0, global_step_box=None),
            variable_scales=[10.0, 0.1],
            base_bounds=Bounds([-2.0, -2.0], [2.0, 2.0]),
            inner_callback=cb_pts.append,
        )
        self.assertTrue(res.success, res.message)
        np.testing.assert_allclose(res.x, [1.0, -0.5], atol=1e-5)
        self.assertEqual(res.n_physics_evals, len(calls))
        self.assertEqual(len(calls), len(set(calls)))
        self.assertGreater(len(cb_pts), 0)
        with self.assertRaises(ValueError):
            res.x[0] = 99.0

        # Global step box limits every trial evaluation and reports global_box_limited.
        seen = []

        def far_target(x):
            seen.append(float(x[0]))
            return ALMPhysics(float((x[0] - 10.0) ** 2), [2.0 * (x[0] - 10.0)], [], [])

        r_box = minimize_boxed_sqp(
            [0.0], [], far_target, SQPSettings(max_outer_steps=8, global_step_box=0.25)
        )
        self.assertLessEqual(max(abs(v) for v in seen), 0.25 + 1e-12)
        self.assertFalse(r_box.success)
        self.assertEqual(r_box.termination_reason, "global_box_limited")

        # Hard budget and initial-point certification.
        r_cap = minimize_boxed_sqp([0.0], [], far_target, SQPSettings(max_physics_evals=2))
        self.assertLessEqual(r_cap.n_physics_evals, 2)
        self.assertEqual(r_cap.termination_reason, "physics_budget_exhausted")
        r_opt = minimize_boxed_sqp(
            [0.0], [], lambda x: ALMPhysics(float(x[0] ** 2), [2.0 * x[0]], [], [])
        )
        self.assertTrue(r_opt.success and r_opt.outer_steps == 0)

    def test_topological_gate_margins_and_signal_mismatch_certification(self) -> None:
        # Topological row + callback reject crossing x0 < 0 and shrink trust radius.
        def topo_phys(x):
            return ALMPhysics(
                base_value=float((x[0] + 1.0) ** 2 + (x[1] - 0.5) ** 2),
                base_grad=np.array([2.0 * (x[0] + 1.0), 2.0 * (x[1] - 0.5)]),
                constraint_values=np.array([1.0 if x[0] < 0.0 else -1.0]),
                constraint_grads=(np.zeros(2),),
            )

        r_topo = minimize_boxed_sqp(
            [1.0, 0.5],
            ["topo"],
            topo_phys,
            SQPSettings(max_outer_steps=30, trust_radius_init=0.5, trust_radius_min=1e-4, global_step_box=None),
            topological_constraint_indices=(0,),
            topological_check_fn=lambda x: (bool(x[0] >= 0.0), "x0<0"),
        )
        self.assertGreaterEqual(float(r_topo.x[0]), -1e-12)
        self.assertTrue(r_topo.topological_ok)
        self.assertFalse(r_topo.success)
        self.assertLess(min(rec.trust_radius for rec in r_topo.history), 0.5)

        # Constraint margin holds strictly against true constraint.
        r_m = minimize_boxed_sqp(
            [0.0],
            ["g"],
            lambda x: ALMPhysics(float((x[0] - 2.0) ** 2), [2.0 * (x[0] - 2.0)], [x[0] - 1.0], [[1.0]]),
            SQPSettings(max_outer_steps=20, global_step_box=None),
            constraint_margins=0.1,
        )
        self.assertTrue(r_m.success, r_m.message)
        self.assertLessEqual(float(r_m.constraint_values[0]), -0.1 + 1e-6)
        self.assertLessEqual(float(r_m.hard_constraint_values[0]), 1e-6)

        # Explicit hard/surrogate signal mismatch blocks false convergence.
        def mismatched(x):
            return ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 2.0)]),
                constraint_values=np.array([x[0] - 1.0]),
                constraint_grads=(np.array([1.0]),),
                extras={
                    "hard_signed_constraint_values": np.array([x[0] - 1.5]),
                    "hard_violation_values": np.array([max(0.0, x[0] - 1.5)]),
                },
            )

        r_mis = minimize_boxed_sqp(
            [1.0], ["g"], mismatched, SQPSettings(max_outer_steps=1, max_physics_evals=1)
        )
        self.assertFalse(r_mis.success)

    def test_hybrid_alm_sqp_polish_budget_and_immutable_inputs(self) -> None:
        def problem(x: np.ndarray) -> ALMPhysics:
            return ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2 + (x[1] - 2.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 2.0), 2.0 * (x[1] - 2.0)]),
                constraint_values=np.array([x[0] + x[1] - 2.0]),
                constraint_grads=(np.array([1.0, 1.0]),),
            )

        x0 = np.array([2.5, -0.5])
        scales = np.array([1.0, 1.0])
        bounds_gen = (b for b in [(-5.0, 5.0), (-5.0, 5.0)])
        cb_calls = []

        def mutating_cb(x):
            cb_calls.append(x.copy())
            x0[:] = 999.0
            scales[:] = 999.0

        res = minimize_alm_sqp_hybrid(
            x0,
            ["sum_cap"],
            problem,
            alm_settings=AdaptiveALMSettings(max_outer_iterations=3, inner_maxiter_per_outer=8),
            sqp_settings=SQPSettings(max_outer_steps=8, slsqp_maxiter_per_step=15),
            variable_scales=scales,
            base_bounds=bounds_gen,
            max_physics_evals=60,
            alm_eval_fraction=0.5,
            inner_callback=mutating_cb,
        )
        self.assertIsInstance(res, HybridALMSQPResult)
        self.assertLessEqual(res.n_physics_evals, 60)
        self.assertLessEqual(res.hard_max_violation, 1e-6)
        np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-4)
        self.assertIsNotNone(res.sqp_result)
        self.assertGreater(len(cb_calls), 0)

    def test_kkt_witness_projection_order_invariance_complementarity_and_milp(self) -> None:
        # Basic nonnegative fit, read-only array, bound projection, and zero-dim.
        w = nonnegative_kkt_witness([-1.0, 0.3], [0.0, -1.0], ([1.0, 0.0], [0.0, 1.0]))
        self.assertIsInstance(w, KKTWitness)
        np.testing.assert_allclose(w.multipliers, [1.0, 0.0])
        self.assertAlmostEqual(w.stationarity_norm, 0.3, places=12)
        with self.assertRaises(ValueError):
            w.multipliers[0] = 2.0

        w_bnd = nonnegative_kkt_witness([2.0], [], (), x=[1.0], base_bounds=[(1.0, None)])
        self.assertEqual(w_bnd.stationarity_norm, 0.0)
        w_zero = nonnegative_kkt_witness([], [0.0], [[]])
        self.assertEqual(w_zero.stationarity_norm, 0.0)

        # Row-order invariance on tied slacks and multi-slack complementarity budget.
        g = np.array([-1.0, -1.0])
        vals = np.array([-1e-7, -1e-7])
        rows = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        w1 = nonnegative_kkt_witness(g, vals, rows, stationarity_tol=1e-6, complementarity_tol=5e-7)
        w2 = nonnegative_kkt_witness(g, vals[::-1], rows[::-1], stationarity_tol=1e-6, complementarity_tol=5e-7)
        self.assertAlmostEqual(w1.stationarity_norm, w2.stationarity_norm, places=12)
        self.assertLessEqual(w1.complementarity_gap, 5e-7)

        # Active bound beats slack constraint and MILP handles L1 != L2 bound-clipped rows.
        w_act = nonnegative_kkt_witness(
            [-1.0], [-1e-5], ([1.0],), x=[0.0], base_bounds=[(None, 0.0)],
            stationarity_tol=1e-6, complementarity_tol=1e-6,
        )
        self.assertEqual(w_act.stationarity_norm, 0.0)
        self.assertEqual(w_act.complementarity_gap, 0.0)

        # Anisotropic 2-block system exercising Ruiz equilibration & exact residual refinement.
        grad_big = np.array([-1e12, -1e-12])
        rows_big = (np.array([1e12, 0.0]), np.array([0.0, 1e-12]))
        w_big = nonnegative_kkt_witness(
            grad_big, [0.0, 0.0], rows_big, stationarity_tol=1e-6, complementarity_tol=1e-6
        )
        self.assertLessEqual(w_big.stationarity_norm, 1e-10)
        self.assertEqual(w_big.complementarity_gap, 0.0)

    def test_extreme_scale_and_overflow_without_runtime_warnings(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # Codex ce726c6 #1: trial coordinate scaling overflow stops cleanly.
            def arctan_phys(x):
                t = x[0] / 1e300
                return ALMPhysics(2.0 - np.arctan(t), [-1e-300 / (1.0 + t * t)], [], [])

            r1 = minimize_boxed_sqp(
                [0.0],
                [],
                arctan_phys,
                SQPSettings(
                    max_outer_steps=1,
                    max_physics_evals=3,
                    trust_radius_init=1e4,
                    trust_radius_max=1e4,
                    global_step_box=None,
                    stationarity_tol=1e-305,
                ),
                variable_scales=[1e305],
            )
            self.assertTrue(np.all(np.isfinite(r1.x)))

            # Codex ce726c6 #3: near-DBL_MAX constraint + margin rejected cleanly.
            p_huge = lambda x: ALMPhysics(1.0, [0.0], [1e308], [[0.0]])
            with self.assertRaises(ValueError):
                minimize_boxed_sqp(
                    [0.0], ["c"], p_huge, SQPSettings(max_physics_evals=1),
                    constraint_margins=[1e308],
                )
            with self.assertRaises(ValueError):
                minimize_alm_sqp_hybrid(
                    [0.0],
                    ["c"],
                    p_huge,
                    alm_settings=AdaptiveALMSettings(max_physics_evals=2),
                    sqp_settings=SQPSettings(max_physics_evals=2),
                    constraint_margins=[1e308],
                )

            # Extreme 1e308 / 1e-305 witness norms stay finite and warning-free.
            w_hi = nonnegative_kkt_witness(
                [-1e308, -1e308], [0.0], ([1e308, 1e308],),
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_hi.stationarity_norm, 1e-6)
            w_lo = nonnegative_kkt_witness(
                [-1e-305], [0.0], ([1e-305],),
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_lo.stationarity_norm, 1e-6)
            # MILP fallback candidate rescaling overflow (f9d4a2d finding) must not warn.
            w_milp_ov = nonnegative_kkt_witness(
                [0.0, -1e305, 0.0, 0.0],
                [0.0, 0.0],
                [[1.0, 0.0, 0.0, 0.0], [-1.0, 1e-5, 0.0, 0.0]],
                x=[0.0] * 4,
                base_bounds=[(-1.0, 1.0)] * 4,
            )
            self.assertTrue(np.all(np.isfinite(w_milp_ov.multipliers)))
            self.assertTrue(np.isfinite(w_milp_ov.stationarity_norm))
            # Opposite-sign extreme bounds (x=1e308, bounds=(-1e308, 1e308)) must not warn.
            for cv, cg in (([0.0], [[1.0]]), ([], [])):
                w_bnd_hi = nonnegative_kkt_witness(
                    [1.0], cv, cg, x=[1e308], base_bounds=[(-1e308, 1e308)]
                )
                self.assertTrue(np.isfinite(w_bnd_hi.stationarity_norm))
            # Even-length 1e308 bound median in MILP fallback must not overflow reduce.
            w_med = nonnegative_kkt_witness(
                [1.0] * 4, [0.0], [[1.0] * 4], x=[0.0] * 4, base_bounds=[(-1e308, 1e308)] * 4
            )
            self.assertAlmostEqual(w_med.stationarity_norm, 2.0, places=12)
            r_bnd_hi = minimize_boxed_sqp(
                [1e308], [], lambda x: ALMPhysics(1.0, [1e-308], [], []),
                SQPSettings(max_outer_steps=1, max_physics_evals=2),
                base_bounds=[(-1e308, 1e308)],
            )
            self.assertTrue(np.all(np.isfinite(r_bnd_hi.x)))
            # Zero-valued active columns must enter during ULP refinement at 2**40 scale.
            s40 = 2.0 ** 40
            w_zero_enter = nonnegative_kkt_witness(
                [8.0 * s40], [0.0, 0.0], [[-3.0 * s40], [s40]],
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_zero_enter.stationarity_norm, 1e-6)
            self.assertLessEqual(w_zero_enter.complementarity_gap, 1e-6)
            r_zero_enter = minimize_boxed_sqp(
                [0.0],
                ("c0", "c1"),
                lambda x: ALMPhysics(
                    float(8.0 * s40 * x[0]),
                    [8.0 * s40],
                    [-3.0 * s40 * x[0], s40 * x[0]],
                    [[-3.0 * s40], [s40]],
                ),
                SQPSettings(stationarity_tol=1e-6, feasibility_tol=1e-6),
                base_bounds=[(-1.0, 1.0)],
            )
            self.assertEqual(r_zero_enter.termination_reason, "converged")
            self.assertLessEqual(r_zero_enter.kkt_witness.stationarity_norm, 1e-6)
            # Huge-scale 2**100 and non-power-of-2 1e100 exact optima must converge.
            s100 = 2.0 ** 100
            w100 = nonnegative_kkt_witness(
                [-s100], [0.0, 0.0], [[3.0 * s100], [-5.0 * s100]],
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w100.stationarity_norm, 1e-6)
            r100 = minimize_boxed_sqp(
                [0.0],
                ("a", "b"),
                lambda x: ALMPhysics(
                    float(-s100 * x[0]), [-s100],
                    [3.0 * s100 * x[0], -5.0 * s100 * x[0]],
                    [[3.0 * s100], [-5.0 * s100]],
                ),
                SQPSettings(stationarity_tol=1e-6, feasibility_tol=1e-6),
            )
            self.assertEqual(r100.termination_reason, "converged")
            self.assertTrue(r100.success)
            g_dec = -(2.0 * 3e100 - 5e100)
            w_dec = nonnegative_kkt_witness(
                [g_dec], [0.0, 0.0], [[3e100], [-5e100]],
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_dec.stationarity_norm, 1e-6)
            # Large coprime multipliers (10007*5004 - 10009*5003 == 1) at 2**100,
            # reversed rows, tight active slack, and 2D prime chain.
            for rows_p in ([[10007.0 * s100], [-10009.0 * s100]], [[-10009.0 * s100], [10007.0 * s100]]):
                w_p = nonnegative_kkt_witness(
                    [-s100], [0.0, 0.0], rows_p,
                    stationarity_tol=1e-6, complementarity_tol=1e-6,
                )
                self.assertLessEqual(w_p.stationarity_norm, 1e-6)
            r_p = minimize_boxed_sqp(
                [0.0],
                ("a", "b"),
                lambda x: ALMPhysics(
                    float(-s100 * x[0]), [-s100],
                    [10007.0 * s100 * x[0], -10009.0 * s100 * x[0]],
                    [[10007.0 * s100], [-10009.0 * s100]],
                ),
                SQPSettings(stationarity_tol=1e-6, feasibility_tol=1e-6),
            )
            self.assertEqual(r_p.termination_reason, "converged")
            self.assertTrue(r_p.success)
            w_ps = nonnegative_kkt_witness(
                [-s100], [0.0, -1e-7], [[10007.0 * s100], [-10009.0 * s100]],
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_ps.stationarity_norm, 1e-6)
            self.assertLessEqual(w_ps.complementarity_gap, 1e-6)
            w_2p = nonnegative_kkt_witness(
                [-s100, -s100], [0.0, 0.0, 0.0],
                [[10007.0 * s100, 0.0], [-10009.0 * s100, 10007.0 * s100], [0.0, -10009.0 * s100]],
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_2p.stationarity_norm, 1e-6)
            # 3-col coprime tuple, zero-padded constraints/coords, kron(I_3, a),
            # dense row-mixed 3x9, and rank-1 redundant-row 2x3 at 2**100.
            a3 = np.array([[1022117.0], [1028171.0], [-1032247.0]])
            for mat_c, g_c in (
                (a3, -np.ones(1)),
                (np.array([[10007.0], [-10009.0]] + [[0.0]] * 15), -np.ones(1)),
                (np.hstack([np.array([[10007.0], [-10009.0]]), np.zeros((2, 8))]), np.array([-1.0] + [0.0] * 8)),
                (np.kron(np.eye(3), a3), -np.ones(3)),
                (np.kron(np.eye(3), a3) @ np.array([[1.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]]).T, -(np.array([[1.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]]) @ np.ones(3))),
                (np.hstack([a3, 2.0 * a3]), np.array([-1.0, -2.0])),
                (np.tile([[10007.0], [-10009.0]], (1, 13)), -np.ones(13)),
                (np.vstack([a3, np.full((22, 1), 1022117.0)]), -np.ones(1)),
            ):
                w_c = nonnegative_kkt_witness(
                    s100 * g_c, np.zeros(mat_c.shape[0]), s100 * mat_c,
                    stationarity_tol=1e-6, complementarity_tol=1e-6,
                )
                self.assertLessEqual(w_c.stationarity_norm, 1e-6)
            # Tight tol=1e-32 at unit scale and extreme slack*u overflow guard.
            w_t32 = nonnegative_kkt_witness(
                [-1.0], np.zeros(3), a3,
                stationarity_tol=1e-32, complementarity_tol=1e-32,
            )
            self.assertLessEqual(w_t32.stationarity_norm, 1e-32)
            w_sl_ov = nonnegative_kkt_witness([-1e308], [-1e5], [[300.0]], active_tol=1e6)
            self.assertTrue(np.isfinite(w_sl_ov.stationarity_norm))
            self.assertTrue(np.isfinite(w_sl_ov.complementarity_gap))
            # Independently scaled normals and order-independent coupled 3x6 cone.
            for col0_m in (s100, 1.0 / s100):
                w_ind = nonnegative_kkt_witness(
                    [-s100], np.zeros(3),
                    [[1022117.0 * col0_m * s100], [1028171.0 * s100], [-1032247.0 * s100]],
                    stationarity_tol=1e-6, complementarity_tol=1e-6,
                )
                self.assertLessEqual(w_ind.stationarity_norm, 1e-6)
            rows_b = np.array(
                [[1369, -9907, -7344], [-8433, -6723, 2121],
                 [-6987, -4950, -7420], [-8232, 9636, 9548],
                 [-800, 1760, 7142], [-3710, 8246, 5878]], dtype=float,
            )
            g_b = np.array([237819.0, -55698.0, -205395.0])
            w_b = nonnegative_kkt_witness(
                s100 * g_b, np.zeros(6), s100 * rows_b,
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w_b.stationarity_norm, 1e-6)
            # Large-integer (10^7) and binary-fraction (1/8) coupled cones.
            for g_cd in (
                np.array([187873889938.0, 14845769594.0, -109821746108.0]),
                np.array([1579087.75, -1253717.5, -1543891.625]),
            ):
                w_cd = nonnegative_kkt_witness(
                    s100 * g_cd, np.zeros(6), s100 * rows_b,
                    stationarity_tol=1e-6, complementarity_tol=1e-6,
                )
                self.assertLessEqual(w_cd.stationarity_norm, 1e-6)
            g_d = s100 * np.array([1579087.75, -1253717.5, -1543891.625])
            r_d = minimize_boxed_sqp(
                np.zeros(3),
                tuple(str(i) for i in range(6)),
                lambda x: ALMPhysics(float(g_d @ x), g_d, (s100 * rows_b) @ x, s100 * rows_b),
                SQPSettings(stationarity_tol=1e-6, feasibility_tol=1e-6),
            )
            self.assertEqual(r_d.termination_reason, "converged")
            self.assertTrue(r_d.success)
            # 8x16 exact lattice reduction (>400 LLL steps) and D + 19 forced-zero constraints.
            rng_lll = np.random.default_rng(45321)
            for n_l, m_l, low_l in ((3, 25, 10_000_000), (13, 26, 200), (4, 9, 10_000_000), (6, 12, 200), (12, 24, 200)):
                b_l = rng_lll.integers(-10000, 10000, size=(m_l, n_l))
                u_l = rng_lll.integers(low_l, 2 * low_l, size=m_l)
            b8, u8 = b_l[:16, :8].astype(float), u_l[:16].astype(float)
            w8 = nonnegative_kkt_witness(
                s100 * (-(b8.T @ u8)), np.zeros(16), s100 * b8,
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertLessEqual(w8.stationarity_norm, 1e-6)
            a_fz = s100 * np.vstack([
                np.column_stack([rows_b, np.zeros(6)]),
                [(k, 0.0, 0.0, 1.0) for k in range(1, 20)],
            ])
            g_fz = s100 * np.array([1579087.75, -1253717.5, -1543891.625, 0.0])
            r_fz = minimize_boxed_sqp(
                np.zeros(4), tuple(str(i) for i in range(25)),
                lambda x: ALMPhysics(float(g_fz @ x), g_fz, a_fz @ x, a_fz),
            )
            self.assertEqual(r_fz.termination_reason, "converged")
            self.assertTrue(r_fz.success)
            # Caratheodory >48-column cone (4x49) and constant-sum relative-interior face (5x49).
            rng_ca = np.random.default_rng(20261204)
            b_ca = rng_ca.integers(-10000, 10000, size=(49, 4))
            u_ca = rng_ca.integers(200, 400, size=49)
            a_ca, g_ca = s100 * b_ca, s100 * (-(b_ca.T @ u_ca))
            r_ca = minimize_boxed_sqp(
                np.zeros(4), tuple(str(i) for i in range(49)),
                lambda x: ALMPhysics(float(g_ca @ x), g_ca, a_ca @ x, a_ca),
            )
            self.assertEqual(r_ca.termination_reason, "converged")
            self.assertTrue(r_ca.success)
            m_cs = np.vstack([
                np.column_stack([rows_b, np.ones(6), np.zeros(6)]),
                [(k, 0.0, 0.0, 0.0, 1.0) for k in range(1, 44)],
            ])
            u_cs = np.array([63.375, 22.875, 16.5, 103.875, 50.25, 124.625] + [0.0] * 43)
            s200 = 2.0**200
            a_cs, g_cs = s200 * m_cs, s200 * (-(m_cs.T @ u_cs))
            r_cs = minimize_boxed_sqp(
                np.zeros(5), tuple(str(i) for i in range(49)),
                lambda x: ALMPhysics(float(g_cs @ x), g_cs, a_cs @ x, a_cs),
            )
            self.assertEqual(r_cs.termination_reason, "converged")
            self.assertTrue(r_cs.success)
            m_mix = np.vstack([
                np.column_stack([rows_b, np.ones(6), np.zeros(6)]),
                [[1.0, 0.0, 0.0, 0.0, 0.0]],
                [(k, 0.0, 0.0, 0.0, 1.0) for k in range(1, 44)],
            ])
            u_mix = np.array([63.375, 22.875, 16.5, 103.875, 50.25, 124.625, 2.0**40] + [0.0] * 43)
            w_mix = nonnegative_kkt_witness(
                s200 * (-(m_mix.T @ u_mix)), np.zeros(50), s200 * m_mix,
                stationarity_tol=1e-6, complementarity_tol=1e-6,
            )
            self.assertEqual(w_mix.stationarity_norm, 0.0)

    def test_settings_inputs_and_result_dataclass_validation(self) -> None:
        for kwargs in (
            {"trust_radius_shrink": 1.0},
            {"trust_radius_grow": 1.0},
            {"trust_radius_init": 1e-3, "trust_radius_min": 1e-2},
            {"global_step_box": 0.0},
            {"max_physics_evals": 0},
            {"merit_penalty": -1.0},
            {"max_objective_drift": -1.0},
            {"slsqp_maxiter_per_step": 2**63},
        ):
            with self.assertRaises(ValueError):
                SQPSettings(**kwargs)

        res = minimize_boxed_sqp([0.0, 0.0], [], _quadratic_physics, SQPSettings(max_outer_steps=1))
        for bad_call in (
            lambda: minimize_boxed_sqp([0.0], [], _quadratic_physics, base_bounds=[(1.0, -1.0)]),
            lambda: minimize_boxed_sqp([True, 0.0], [], _quadratic_physics),
            lambda: minimize_boxed_sqp([0.0], {"c"}, _quadratic_physics),
            lambda: minimize_boxed_sqp([0.0], ["c"], _quadratic_physics, constraint_margins=-1.0),
            lambda: minimize_boxed_sqp([np.nan], [], _quadratic_physics),
            lambda: minimize_boxed_sqp([0.0], [], _quadratic_physics, topological_constraint_indices=(0,)),
            lambda: minimize_alm_sqp_hybrid(
                [0.0], [], lambda x: ALMPhysics(0.0, [0.0], [], []), max_physics_evals=10**400
            ),
            lambda: nonnegative_kkt_witness([1.0], [0.0], ([1.0],), x=[np.nan]),
            lambda: nonnegative_kkt_witness([1.0], [0.0], {0: [1.0]}),
            lambda: nonnegative_kkt_witness([1.0], [0.0], ([1.0],), stationarity_tol=True),
            lambda: replace(res, hard_max_violation=-1.0),
            lambda: replace(res, success="yes"),
            lambda: KKTWitness([0.0], 0.0, 0.0, 0.0, [2**63]),
            lambda: SQPOuterRecord(0, 0.5, 0.0, 0.0, 0.0, True, True, 0, 1, 1, np.nan, "ok"),
        ):
            with self.assertRaises(ValueError):
                bad_call()


if __name__ == "__main__":
    unittest.main()
