"""Essential tests for adaptive dynamic-scale PHR ALM and Fourier scaling."""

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
    _bad_trial_barrier,
    _safe_col_norms,
    _safe_l2_norm,
    fourier_sobolev_scales,
    minimize_adaptive_alm,
)


def _quadratic_physics(x):
    return ALMPhysics(
        base_value=float((x[0] - 2.0) ** 2),
        base_grad=np.array([2.0 * (x[0] - 2.0)]),
        constraint_values=np.array([x[0] - 1.0]),
        constraint_grads=(np.array([1.0]),),
    )


def _unconstrained_physics(x):
    return ALMPhysics(
        base_value=float(np.sum((x - 3.0) ** 2)),
        base_grad=2.0 * (x - 3.0),
        constraint_values=np.zeros(0),
        constraint_grads=(),
    )


class AdaptiveALMTests(unittest.TestCase):
    def test_fourier_sobolev_scales_and_validation(self):
        names = ["CurveXYZFourier1:xc(0)", "xs(3)", "yc(2)", "coil_current", "XC(4)"]
        scales = fourier_sobolev_scales(names, power=2.0, non_fourier_scale=7.0)
        np.testing.assert_allclose(scales, [1.0, 9.0 ** -1, 4.0 ** -1, 7.0, 16.0 ** -1])
        np.testing.assert_allclose(fourier_sobolev_scales(["xc(100)"], min_scale=0.5), [0.5])
        np.testing.assert_allclose(fourier_sobolev_scales(["xc(2)"], power=0.0, min_scale=2.0), [2.0])
        huge_mode = "xc(" + "1" + "0" * 309 + ")"
        np.testing.assert_allclose(fourier_sobolev_scales([huge_mode], power=0.0), [1.0])
        np.testing.assert_allclose(
            fourier_sobolev_scales([huge_mode], power=0.001), [10.0 ** (-0.309)], rtol=1e-12
        )
        np.testing.assert_allclose(
            fourier_sobolev_scales([huge_mode], power=2.0, min_scale=1e-6), [1e-6]
        )
        np.testing.assert_allclose(
            fourier_sobolev_scales(["xc(\u0660)", "xc(" + "\u0660" * 20 + ")"]), [1.0, 1.0]
        )
        for bad in (
            lambda: fourier_sobolev_scales(["xc(1)"], power=-1.0),
            lambda: fourier_sobolev_scales(["xc(1)"], min_scale=0.0),
            lambda: fourier_sobolev_scales([3]),
            lambda: fourier_sobolev_scales({"xc(1)"}),
        ):
            with self.assertRaises(ValueError):
                bad()

    def test_constrained_unconstrained_scales_bounds_cache_budget_and_callbacks(self):
        calls, records, accepted = [], [], []

        def tracked(x):
            calls.append(x.tobytes())
            return _quadratic_physics(x)

        res = minimize_adaptive_alm(
            np.array([0.0]),
            ["g"],
            tracked,
            on_outer_step=records.append,
            accepted_callback=accepted.append,
        )
        self.assertTrue(res.success, res.termination_reason)
        self.assertAlmostEqual(float(res.x[0]), 1.0, places=5)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(len(calls), res.n_physics_evals)
        self.assertEqual(len(records), len(res.history))
        self.assertEqual(len(accepted), res.accepted_steps)
        with self.assertRaises(ValueError):
            res.x[0] = 0.0

        # Unconstrained + coordinate scales + infinite bounds + maxcor clamping.
        seen = []

        def bounded_phys(x):
            seen.append(x.copy())
            return ALMPhysics(
                base_value=float(np.sum((x - 2.0) ** 2)),
                base_grad=2.0 * (x - 2.0),
                constraint_values=np.zeros(0),
                constraint_grads=(),
            )

        res_b = minimize_adaptive_alm(
            np.array([0.0, 0.0]),
            [],
            bounded_phys,
            AdaptiveALMSettings(maxcor=1000),
            variable_scales=[10.0, 0.1],
            base_bounds=[(-np.inf, 1.5), (0.5, np.inf)],
        )
        self.assertTrue(res_b.success)
        np.testing.assert_allclose(res_b.x, [1.5, 2.0], atol=2e-4)
        self.assertEqual(res_b.history[0].effective_maxcor, 2)
        self.assertTrue(all(p[0] <= 1.5 + 1e-12 and p[1] >= 0.5 - 1e-12 for p in seen))

        # Hard physics budget.
        res_cap = minimize_adaptive_alm(
            np.array([0.0]), ["g"], _quadratic_physics, AdaptiveALMSettings(max_physics_evals=3)
        )
        self.assertLessEqual(res_cap.n_physics_evals, 3)
        self.assertEqual(res_cap.termination_reason, "physics_budget_exhausted")

    def test_dynamic_reference_adaptive_penalty_scale_invariance_and_dual_gate(self):
        def multi_decade(x):
            return ALMPhysics(
                base_value=float(0.03 * np.sum((x - 2.0) ** 2)),
                base_grad=0.06 * (x - 2.0),
                constraint_values=np.array([x[0] + x[1] - 2.0]),
                constraint_grads=(np.array([1.0, 1.0]),),
            )

        adaptive = minimize_adaptive_alm(
            [-100.0, 80.0], ["sum"], multi_decade, AdaptiveALMSettings(max_outer_iterations=10)
        )
        fixed = minimize_adaptive_alm(
            [-100.0, 80.0],
            ["sum"],
            multi_decade,
            AdaptiveALMSettings(
                max_outer_iterations=10, dynamic_reference=False, adaptive_penalty=False
            ),
        )
        self.assertLess(adaptive.history[-1].penalty_physical, 0.01 * adaptive.history[0].penalty_physical)
        self.assertLess(adaptive.history[-1].penalty_physical, fixed.history[-1].penalty_physical)

        # Objective scale invariance across 1e-8 and 1e8.
        for factor in (1e-8, 1e8):
            r = minimize_adaptive_alm(
                [0.0],
                ["g"],
                lambda x, f=factor: ALMPhysics(
                    base_value=float(f * (x[0] - 2.0) ** 2),
                    base_grad=np.array([2.0 * f * (x[0] - 2.0)]),
                    constraint_values=np.array([x[0] - 1.0]),
                    constraint_grads=(np.array([1.0]),),
                ),
            )
            self.assertTrue(r.success, factor)
            self.assertAlmostEqual(float(r.x[0]), 1.0, places=4)

        gated = minimize_adaptive_alm(
            [0.0], ["g"], _quadratic_physics, AdaptiveALMSettings(use_dual_update_gate=True)
        )
        self.assertTrue(np.all(np.isfinite(gated.x)))

    def test_checkpoint_roundtrip_and_resume_certification(self):
        first = minimize_adaptive_alm(
            [0.0], ["g"], _quadratic_physics, AdaptiveALMSettings(max_outer_iterations=1)
        )
        payload = json.loads(json.dumps(first.checkpoint.to_dict()))
        restored = AdaptiveALMCheckpoint.from_dict(payload)
        np.testing.assert_array_equal(restored.x, first.checkpoint.x)
        with self.assertRaises(ValueError):
            restored.x[0] = 0.0

        resumed = minimize_adaptive_alm(
            [0.0],
            ["g"],
            _quadratic_physics,
            AdaptiveALMSettings(max_outer_iterations=12),
            resume_from=payload,
        )
        self.assertTrue(resumed.success, resumed.termination_reason)
        self.assertAlmostEqual(float(resumed.x[0]), 1.0, places=5)
        self.assertGreaterEqual(resumed.outer_iterations, first.outer_iterations)

        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                [0.0], ["g"], _quadratic_physics,
                base_bounds=[(10.0, 20.0)], resume_from=restored,
            )

    def test_barrier_recovery_incumbent_restoration_margins_and_topology(self):
        # Non-finite wall recovery.
        def wall_phys(x):
            if x[0] > 1.5:
                return ALMPhysics(float("nan"), [0.0], [x[0] - 3.0], [[1.0]])
            return _quadratic_physics(x)

        r_wall = minimize_adaptive_alm(
            [0.0], ["g"], wall_phys, AdaptiveALMSettings(max_outer_iterations=4)
        )
        self.assertTrue(np.all(np.isfinite(r_wall.x)))
        self.assertLessEqual(r_wall.hard_max_violation, 1e-6)

        # Hard-feasible incumbent restoration when smooth < hard.
        def mismatch_phys(x):
            hard = np.array([x[0] - 0.5])
            return ALMPhysics(
                base_value=float((x[0] - 2.0) ** 2),
                base_grad=np.array([2.0 * (x[0] - 2.0)]),
                constraint_values=np.array([x[0] - 1.0]),
                constraint_grads=(np.array([1.0]),),
                extras={
                    "hard_signed_constraint_values": hard,
                    "hard_violation_values": np.maximum(hard, 0.0),
                },
            )

        r_rest = minimize_adaptive_alm(
            [0.0], ["g"], mismatch_phys, AdaptiveALMSettings(max_outer_iterations=1)
        )
        self.assertTrue(r_rest.restored_best_feasible)
        self.assertEqual(r_rest.restored_best_feasible_reason, "final_iterate_hard_infeasible")
        self.assertAlmostEqual(float(r_rest.x[0]), 0.0, places=12)

        # Constraint margins shift solver while reporting physical values.
        r_m = minimize_adaptive_alm(
            [0.0], ["g"], _quadratic_physics, constraint_margins=0.1
        )
        self.assertTrue(r_m.success, r_m.termination_reason)
        self.assertLessEqual(float(r_m.constraint_values[0]), -0.1 + 1e-5)

        # Topological row and callback prevent crossing x0 < 0.
        def topo_phys(x):
            return ALMPhysics(
                base_value=float((x[0] + 1.0) ** 2),
                base_grad=np.array([2.0 * (x[0] + 1.0)]),
                constraint_values=np.array([1.0 if x[0] < 0.0 else -1.0]),
                constraint_grads=(np.zeros(1),),
            )

        r_topo = minimize_adaptive_alm(
            [0.5],
            ["topo"],
            topo_phys,
            AdaptiveALMSettings(max_outer_iterations=5),
            topological_constraint_indices=(0,),
            topological_check_fn=lambda x: (bool(x[0] >= 0.0), "x0<0"),
        )
        self.assertGreaterEqual(float(r_topo.x[0]), -1e-12)

    def test_extreme_scale_and_overflow_without_runtime_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            self.assertEqual(_safe_l2_norm(np.array([np.inf, 1e305])), np.inf)
            self.assertTrue(np.isnan(_safe_l2_norm(np.array([np.nan, 1e305]))))
            bv, bg = _bad_trial_barrier(np.array([1e308]), np.array([-1e308]), 1.0, np.zeros(1))
            self.assertTrue(np.isfinite(bv) and np.all(np.isfinite(bg)))
            col_n = _safe_col_norms(np.array([[np.inf, 1.5e308], [1e305, 1.5e308]]))
            self.assertEqual(col_n[0], np.inf)
            self.assertEqual(col_n[1], np.inf)

            # Scaled-coordinate overflow at trial step (ce726c6 #1 sibling).
            def arctan_phys(x):
                t = x[0] / 1e300
                return ALMPhysics(2.0 - np.arctan(t), [-1e-300 / (1.0 + t * t)], [], [])

            r_ov = minimize_adaptive_alm(
                [0.0],
                [],
                arctan_phys,
                AdaptiveALMSettings(
                    max_outer_iterations=1, max_physics_evals=3, stationarity_tol=1e-305
                ),
                variable_scales=[1e305],
            )
            self.assertTrue(np.all(np.isfinite(r_ov.x)))

            # Initial margined constraint overflow (ce726c6 #3).
            p_huge = lambda x: ALMPhysics(1.0, [0.0], [1e308], [[0.0]])
            with self.assertRaises(ValueError):
                minimize_adaptive_alm(
                    [0.0], ["c"], p_huge, AdaptiveALMSettings(max_physics_evals=1),
                    constraint_margins=[1e308],
                )

            # High penalty escalation stays finite (no NaN complementarity / inf stationarity).
            r_pen = minimize_adaptive_alm(
                [0.0],
                ["c"],
                lambda x: ALMPhysics(1.0, [0.0], [-1.0], [[0.0]]),
                AdaptiveALMSettings(
                    max_outer_iterations=2, relative_penalty_init=1e200, relative_penalty_max=1e200
                ),
            )
            self.assertTrue(np.isfinite(r_pen.complementarity_gap))
            self.assertTrue(np.isfinite(r_pen.stationarity_norm))
            # Opposite-sign extreme bounds must not warn on projected gradient.
            r_bnd_hi = minimize_adaptive_alm(
                [1e308], [], lambda x: ALMPhysics(1.0, [1e-308], [], []),
                AdaptiveALMSettings(max_outer_iterations=1, max_physics_evals=2),
                base_bounds=[(-1e308, 1e308)],
            )
            self.assertTrue(np.all(np.isfinite(r_bnd_hi.x)))
            # Dual/penalty update overflow must roll back cleanly to finite diagnostics.
            c_lim = np.finfo(float).max / 1e300
            r_rb = minimize_adaptive_alm(
                [0.0],
                ["c"],
                lambda x: ALMPhysics(1e300, [0.0], [c_lim - x[0] ** 2], [[-2.0 * x[0]]]),
                AdaptiveALMSettings(max_outer_iterations=1),
            )
            self.assertTrue(np.isfinite(r_rb.stationarity_norm))
            self.assertTrue(np.isfinite(r_rb.complementarity_gap))
            self.assertTrue(np.all(np.isfinite(r_rb.multipliers)))

    def test_settings_inputs_and_result_dataclass_validation(self):
        for kwargs in (
            {"max_outer_iterations": 0},
            {"penalty_scale": 1.0},
            {"penalty_relax": 0.0},
            {"relative_penalty_min": 3.0, "relative_penalty_max": 2.0},
            {"dynamic_reference": 1},
            {"max_physics_evals": float("nan")},
            {"maxls": 2**63},
        ):
            with self.assertRaises(ValueError):
                AdaptiveALMSettings(**kwargs)

        res = minimize_adaptive_alm([0.0], ["g"], _quadratic_physics, AdaptiveALMSettings(max_outer_iterations=1))
        for bad_call in (
            lambda: minimize_adaptive_alm([np.nan], [], _unconstrained_physics),
            lambda: minimize_adaptive_alm([True, 0.0], [], _unconstrained_physics),
            lambda: minimize_adaptive_alm([0.0], [], _unconstrained_physics, variable_scales=[0.0]),
            lambda: minimize_adaptive_alm([0.0], [], _unconstrained_physics, base_bounds=[(2.0, 1.0)]),
            lambda: minimize_adaptive_alm([0.0], {"g"}, _quadratic_physics),
            lambda: minimize_adaptive_alm([0.0], ["g"], _quadratic_physics, initial_multipliers=[-1.0]),
            lambda: replace(res, stationarity_norm=np.inf),
            lambda: replace(res, complementarity_gap=-1.0),
            lambda: replace(res, success="yes"),
            lambda: replace(res.history[0], penalty_physical=0.0),
            lambda: replace(res.history[0], penalty_scaled=-1.0),
            lambda: AdaptiveALMOuterRecord(
                1, 1.0, 1.0, 1.0, 1.0, 0, 1, 1, 0.0, 0.0, 0.0, 0.0, np.nan, 0.0, False, 1, "ok", ""
            ),
        ):
            with self.assertRaises(ValueError):
                bad_call()

        # Scalar Bounds object is accepted.
        r_sb = minimize_adaptive_alm(
            [0.0], [], _unconstrained_physics, base_bounds=Bounds(-1.0, 1.0)
        )
        self.assertAlmostEqual(float(r_sb.x[0]), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
