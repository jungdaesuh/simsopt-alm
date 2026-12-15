"""Essential parity, batching, and contract tests for the JAX Stage-2 evaluator."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

import simsopt_alm
from simsopt._core import Optimizable
from simsopt.field import BiotSavart, Current, coils_via_symmetries
from simsopt.field.coil import ScaledCurrent
from simsopt.geo import create_equally_spaced_curves
from simsopt.geo.curve import RotatedCurve
from simsopt.geo.curveobjectives import CurveLength, MeanSquaredCurvature
from simsopt.geo.curveplanarfourier import CurvePlanarFourier
from simsopt.geo.curvexyzfourier import CurveXYZFourier
from simsopt.geo.surfacerzfourier import SurfaceRZFourier
from simsopt.objectives import SquaredFlux

from simsopt_alm import (
    ALMPhysics,
    alm_problem_physics,
    cached_alm_evaluator,
    signed_constraints,
    signed_upper_bound,
)
from simsopt_alm.errors import UnusableEvaluation
from simsopt_alm.adaptive import (
    AdaptiveALMSettings,
    fourier_sobolev_scales,
    minimize_adaptive_alm,
)
from simsopt_alm.jax_evaluator import (
    Stage2JAXEvaluator,
    Stage2JAXSpec,
    _curvature_terms,
    stage2_spec_from_simsopt,
)
from simsopt_alm.continuation import (
    ContinuationResult,
    prolongate_fourier_dofs,
    transfer_curve_and_current_dofs,
)
from simsopt_alm.sqp import (
    KKTWitness,
    SQPSettings,
    minimize_alm_sqp_hybrid,
    minimize_boxed_sqp,
    nonnegative_kkt_witness,
)

QA_INPUT = Path(simsopt_alm.__file__).parent / "data" / "input.LandremanPaul2021_QA"


class _JointDofs(Optimizable):
    def __init__(self, parents):
        super().__init__(depends_on=parents)


def _qa_bundle():
    surface = SurfaceRZFourier.from_vmec_input(
        str(QA_INPUT), range="half period", nphi=12, ntheta=8
    )
    base_curves = create_equally_spaced_curves(
        4, surface.nfp, stellsym=True, R0=1.0, R1=0.4, order=3, numquadpoints=12
    )
    rng = np.random.default_rng(20261202)
    for curve in base_curves:
        curve.x = curve.x + 0.004 * rng.standard_normal(curve.x.size)
    base_currents = [Current(1.0e5) for _ in base_curves]
    base_currents[0].fix_all()
    coils = coils_via_symmetries(base_curves, base_currents, surface.nfp, True)
    bs = BiotSavart(coils)
    bs.set_points(surface.gamma().reshape((-1, 3)))
    flux = SquaredFlux(surface, bs)
    lengths = [CurveLength(curve) for curve in base_curves]
    owner = _JointDofs([*base_curves, *base_currents])
    native_indices = np.concatenate(
        [np.arange(*owner.dof_indices[obj]) for obj in base_curves + base_currents]
    )
    spec, x0, names = stage2_spec_from_simsopt(
        base_curves,
        base_currents,
        surface,
        coils=coils,
        length_weight=1.0e-6,
        flux_definition="quadratic_flux",
        curvature_threshold=5.0,
        curvature_temperature=0.05,
        msc_threshold=5.0,
        cc_threshold=0.1,
        cc_temperature=0.005,
        cs_threshold=0.3,
        cs_temperature=0.005,
        total_length_threshold=20.0,
    )
    evaluator = Stage2JAXEvaluator(spec)
    physics = evaluator(x0)
    return {
        "surface": surface,
        "base_curves": base_curves,
        "base_currents": base_currents,
        "coils": coils,
        "curves": [c.curve for c in coils],
        "bs": bs,
        "flux": flux,
        "lengths": lengths,
        "owner": owner,
        "native_indices": native_indices,
        "spec": spec,
        "x0": x0,
        "names": names,
        "evaluator": evaluator,
        "physics": physics,
    }


def _compact_torus_surface(nphi=6, ntheta=5, r1=0.3):
    surface = SurfaceRZFourier(
        nfp=1,
        stellsym=False,
        mpol=1,
        ntor=0,
        quadpoints_phi=np.linspace(0.0, 1.0, nphi, endpoint=False),
        quadpoints_theta=np.linspace(0.0, 1.0, ntheta, endpoint=False),
    )
    surface.set("rc(0,0)", 1.0)
    surface.set("rc(1,0)", r1)
    return surface


class Stage2JAXEvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = _qa_bundle()

    def test_qa_parity_objective_field_and_all_five_constraints(self):
        qa = self.qa
        phys = qa["physics"]
        owner = qa["owner"]
        idx = qa["native_indices"]
        np.testing.assert_array_equal(qa["x0"], owner.x[idx])

        # Biot-Savart & base objective/gradient.
        native_b = np.asarray(qa["bs"].B())
        jax_b = np.asarray(qa["evaluator"]._base_terms(jnp.asarray(qa["x0"]))[9])
        np.testing.assert_allclose(jax_b, native_b, rtol=1e-12, atol=1e-14)
        native_val = qa["flux"].J() + 1.0e-6 * sum(l.J() for l in qa["lengths"])
        native_grad = qa["flux"].dJ(partials=True)(owner)
        for length in qa["lengths"]:
            native_grad = native_grad + 1.0e-6 * np.asarray(length.dJ(partials=True)(owner))
        self.assertAlmostEqual(phys.base_value, native_val, delta=1e-12)
        np.testing.assert_allclose(phys.base_grad, native_grad[idx], rtol=0.0, atol=1e-12)

        # CC (symmetry-reduced), CS, curvature, MSC, total length.
        cc = signed_constraints.smooth_min_curve_curve_signed_constraint(
            qa["curves"], 0.1, 0.005, owner, num_basecurves=len(qa["base_curves"])
        )
        cs = signed_constraints.smooth_min_curve_surface_signed_constraint(
            qa["curves"], qa["surface"], 0.3, 0.005, owner
        )
        self.assertAlmostEqual(phys.constraint_values[0], cc[0], delta=1e-14)
        self.assertAlmostEqual(phys.extras["hard_signed_constraint_values"][0], cc[2], delta=1e-14)
        np.testing.assert_allclose(phys.constraint_grads[0], cc[1][idx], rtol=0.0, atol=1e-14)
        self.assertAlmostEqual(phys.constraint_values[1], cs[0], delta=1e-12)
        np.testing.assert_allclose(phys.constraint_grads[1], cs[1][idx], rtol=0.0, atol=1e-12)

        for i, curve in enumerate(qa["base_curves"]):
            curv = signed_constraints.smooth_max_curvature_signed_constraint(curve, 5.0, 0.05, owner)
            self.assertAlmostEqual(phys.constraint_values[2 + i], curv[0], delta=1e-12)
            np.testing.assert_allclose(phys.constraint_grads[2 + i], curv[1][idx], rtol=0.0, atol=1e-12)
            msc = MeanSquaredCurvature(curve)
            self.assertAlmostEqual(phys.constraint_values[6 + i], msc.J() - 5.0, delta=1e-12)
            np.testing.assert_allclose(
                phys.constraint_grads[6 + i], msc.dJ(partials=True)(owner)[idx], rtol=0.0, atol=1e-12
            )

        tot_len_grad = sum(l.dJ(partials=True)(owner) for l in qa["lengths"])
        self.assertAlmostEqual(phys.constraint_values[-1], sum(l.J() for l in qa["lengths"]) - 20.0, delta=1e-12)
        np.testing.assert_allclose(phys.constraint_grads[-1], tot_len_grad[idx], rtol=0.0, atol=1e-12)

        # Hybrid quartet extras + ALM cache compatibility + coincident coil finite grad.
        hard = phys.extras["hard_signed_constraint_values"]
        np.testing.assert_array_equal(phys.extras["hard_violation_values"], np.maximum(hard, 0.0))
        eval_out = cached_alm_evaluator(qa["evaluator"])(qa["x0"], np.zeros(phys.constraint_values.size), 1.0)
        self.assertTrue(np.isfinite(eval_out["total"]))
        x_coinc = qa["x0"].copy()
        n_c = qa["base_curves"][0].x.size
        x_coinc[n_c : 2 * n_c] = x_coinc[:n_c]
        p_coinc = qa["evaluator"](x_coinc)
        self.assertEqual(p_coinc.extras["hard_signed_constraint_values"][0], 0.1)
        self.assertTrue(np.all(np.isfinite(p_coinc.constraint_grads[0])))

    def test_curvature_at_and_near_an_inflection(self):
        def curvature(tangent, acceleration):
            return _curvature_terms(tangent[None, :], acceleration[None, :])[0][0]

        tangent = jnp.array([1., 0., 0.])
        for lateral in (0., 1.e-7, -1.e-7):
            acceleration = jnp.array([0.5, lateral, 0.])
            value, (dt, da) = jax.value_and_grad(curvature, argnums=(0, 1))(tangent, acceleration)
            self.assertEqual(value, abs(lateral))
            sign = np.sign(lateral)
            np.testing.assert_allclose(dt, [-2 * abs(lateral), -0.5 * sign, 0.], atol=1e-16)
            np.testing.assert_allclose(da, [0., sign, 0.], atol=1e-16)

    def test_flux_definitions_and_scaled_current_parity(self):
        surface = _compact_torus_surface(4, 4, r1=0.15)
        curves = create_equally_spaced_curves(2, 1, stellsym=False, R0=1.0, R1=0.4, order=1, numquadpoints=8)
        raw = [Current(1.0), Current(1.2)]
        raw[0].fix_all()
        scaled = [ScaledCurrent(c, 1.0e5) for c in raw]
        coils = coils_via_symmetries(curves, scaled, 1, False)
        bs = BiotSavart(coils)
        bs.set_points(surface.gamma().reshape((-1, 3)))
        owner = _JointDofs([*curves, raw[1]])
        idx = np.concatenate([np.arange(*owner.dof_indices[obj]) for obj in [*curves, raw[1]]])
        for definition in ("quadratic flux", "normalized", "local"):
            native = SquaredFlux(surface, bs, definition=definition)
            spec, x0, _ = stage2_spec_from_simsopt(
                curves, scaled, surface, coils=coils, flux_definition=definition
            )
            self.assertAlmostEqual(float(x0[-1]), 1.2, places=12)
            phys = Stage2JAXEvaluator(spec)(x0)
            self.assertAlmostEqual(phys.base_value, float(native.J()), delta=1e-12)
            np.testing.assert_allclose(
                phys.base_grad,
                native.dJ(partials=True)(owner)[idx],
                rtol=0.0,
                atol=1e-11,
            )

    def test_relative_penalty_controls(self):
        curve = create_equally_spaced_curves(1, 1, False, order=1, numquadpoints=8)[0]
        spec, start, _ = stage2_spec_from_simsopt(
            [curve], [Current(1.)], _compact_torus_surface(), total_length_threshold=1.
        )

        class LinearConstraint(Stage2JAXEvaluator):
            def _base_objective(self, x):
                return jnp.asarray(2.)

            def _constraint_values(self, x):
                return jnp.array([1. - 0.5 * x[0]])

        evaluator = LinearConstraint(spec)
        def penalty(rounds, **kwargs):
            return evaluator.solve_batch_adaptive_alm(
                np.zeros_like(start)[None, :], max_outer=rounds, inner_steps=1, **kwargs
            )["penalty"][0]

        # With unit coordinates the first descent step reduces g from 1 to .75,
        # the second (after raising rho) to .25. The physical reference is 2.
        self.assertEqual(penalty(1, penalty_cap=3.), 6.)
        self.assertEqual(penalty(1, sufficient_decrease_tau=.8), 2.)
        self.assertEqual(penalty(2), 8.)
        self.assertEqual(penalty(2, relax_feasibility_tol=.3), 4.)
        for kwargs in ({"sufficient_decrease_tau": 1.}, {"relax_feasibility_tol": 0.}):
            with self.assertRaises(ValueError):
                penalty(1, **kwargs)

    def test_vmap_batch_and_on_device_phr_solver(self):
        surface = _compact_torus_surface(6, 5, r1=0.35)
        curves = create_equally_spaced_curves(2, 1, stellsym=False, R0=1.0, R1=0.4, order=1, numquadpoints=8)
        currents = [Current(1.0e4), Current(1.0e4)]
        currents[0].fix_all()
        spec, x0, _ = stage2_spec_from_simsopt(
            curves, currents, surface,
            length_weight=1.0e-6, curvature_threshold=5.0, curvature_temperature=0.05,
            msc_threshold=5.0, cc_threshold=0.1, cc_temperature=0.01,
            cs_threshold=0.05, cs_temperature=0.01, total_length_threshold=20.0,
        )
        ev = Stage2JAXEvaluator(spec)
        starts = np.stack([x0, x0 + 5e-4, x0 - 5e-4])
        batch = ev.evaluate_batch(starts)
        self.assertEqual(ev.batch_eval_count, 1)
        jit_after = ev.jit_compile_count
        repeat = ev.evaluate_batch(starts)
        self.assertEqual(ev.jit_compile_count, jit_after)
        np.testing.assert_array_equal(repeat["base_value"], batch["base_value"])
        single = ev(starts[1])
        self.assertAlmostEqual(batch["base_value"][1], single.base_value, delta=1e-12 * max(1.0, abs(single.base_value)))
        np.testing.assert_allclose(batch["constraint_grads"][1], np.asarray(single.constraint_grads), rtol=1e-11, atol=1e-13)

        sol = ev.solve_batch_adaptive_alm(starts, max_outer=3, inner_steps=4)
        self.assertEqual(sol["x"].shape, starts.shape)
        for v in sol.values():
            self.assertTrue(np.all(np.isfinite(v)))
        self.assertTrue(np.any(sol["best_objective"] < batch["base_value"]))

    def test_nonfinite_rejection_and_validation_guards(self):
        surface = _compact_torus_surface(4, 4, r1=0.4)
        curve = create_equally_spaced_curves(1, 1, stellsym=False, R0=1.0, R1=0.35, order=1, numquadpoints=8)[0]
        current = Current(1.0e4)
        spec, x0, _ = stage2_spec_from_simsopt([curve], [current], surface, flux_definition="normalized")
        ev = Stage2JAXEvaluator(spec)
        zero_x = x0.copy()
        zero_x[-1] = 0.0
        with self.assertRaisesRegex(UnusableEvaluation, "not finite"):
            ev(zero_x)
        before_cnt = ev.batch_eval_count
        with self.assertRaisesRegex(UnusableEvaluation, "batch row 1"):
            ev.evaluate_batch(np.stack([x0, zero_x]))
        self.assertEqual(ev.batch_eval_count, before_cnt)
        with self.assertRaisesRegex(ValueError, "non-finite results"):
            ev.solve_batch_adaptive_alm(np.stack([zero_x]), max_outer=2, inner_steps=2)

        # Huge finite surface normals (~4.3e198) extract cleanly; huge bad unitnormal raises ValueError.
        c_hi = CurveXYZFourier(8, 1)
        c_hi.x = [2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        s_hi = SurfaceRZFourier(quadpoints_phi=[0.0], quadpoints_theta=[0.0])
        s_hi.x = s_hi.x * 1e99
        spec_hi, _, _ = stage2_spec_from_simsopt([c_hi], [Current(1.0)], s_hi)
        np.testing.assert_allclose(spec_hi.surface_unitnormal, [[[1.0, 0.0, 0.0]]])
        with self.assertRaisesRegex(ValueError, "unit length"):
            replace(spec_hi, surface_unitnormal=np.array([[[1e200, 0.0, 0.0]]]))
        # JAX array bounds (including bfloat16) and int32 indices are accepted cleanly,
        # while empty JAX bool/complex arrays are rejected across numeric validators.
        w_jax = nonnegative_kkt_witness(
            jnp.array([1.0]), jnp.empty((0,), dtype=jnp.bfloat16), (), x=jnp.array([0.0]),
            base_bounds=jnp.array([[-1.0, 1.0]], dtype=jnp.bfloat16),
        )
        self.assertAlmostEqual(w_jax.stationarity_norm, 1.0, places=12)
        for bad_dt in (jnp.bool_, jnp.complex64):
            bad_empty = jnp.empty((0,), dtype=bad_dt)
            dummy_phys = lambda x: ALMPhysics(0.0, [0.0], [-1.0], [[0.0]])
            for bad_fn in (
                lambda b=bad_empty: nonnegative_kkt_witness([0.0], b, []),
                lambda b=bad_empty: nonnegative_kkt_witness([0.0], [], jnp.empty((0, 1), dtype=b.dtype)),
                lambda b=bad_empty: nonnegative_kkt_witness([], [], [], x=[], base_bounds=jnp.empty((0, 2), dtype=b.dtype)),
                lambda b=bad_empty: KKTWitness(b, 0.0, 0.0, 0.0, ()),
                lambda b=bad_empty: KKTWitness([0.0], 0.0, 0.0, 0.0, b),
                lambda b=bad_empty: minimize_adaptive_alm([0.0], ["t"], dummy_phys, topological_constraint_indices=b),
                lambda b=bad_empty: minimize_boxed_sqp([0.0], ["t"], dummy_phys, topological_constraint_indices=b),
                lambda b=bad_empty: minimize_alm_sqp_hybrid([0.0], ["t"], dummy_phys, topological_constraint_indices=b),
                lambda b=bad_empty: minimize_adaptive_alm([0.0], b, dummy_phys),
                lambda b=bad_empty: fourier_sobolev_scales(b),
                lambda b=bad_empty: prolongate_fourier_dofs(b, n_curves=0, src_order=0, dst_order=0),
            ):
                with self.assertRaises(ValueError):
                    bad_fn()
        for bad_order in (True, 1.9, np.inf):
            bad_curve = SimpleNamespace(
                order=bad_order,
                x=[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                quadpoints=curve.quadpoints,
                gamma=curve.gamma,
            )
            with self.assertRaises(ValueError):
                stage2_spec_from_simsopt([bad_curve], [current], surface)
        # Empty typed numeric/bool/complex arrays are rejected for object sequences.
        dummy_phys2 = lambda x: ALMPhysics(0.0, [0.0], [-1.0], [[0.0]])
        alm_ok = minimize_adaptive_alm([0.0], ["t"], dummy_phys2)
        sqp_ok = minimize_boxed_sqp([0.0], ["t"], dummy_phys2)
        obj_stub = SimpleNamespace(x=np.array([0.0]))
        surf_stub = SimpleNamespace(gamma=lambda: np.zeros((1, 1, 3)))
        for make_empty in (np.empty, jnp.empty):
            for bad_dt in (np.bool_, np.complex64, np.float32):
                bad_seq = make_empty((0,), dtype=bad_dt)
                for bad_fn in (
                    lambda b=bad_seq: replace(alm_ok, history=b),
                    lambda b=bad_seq: replace(sqp_ok, history=b),
                    lambda b=bad_seq: ContinuationResult([0.0], 0.0, 0.0, True, 0, 0.0, b),
                    lambda b=bad_seq: transfer_curve_and_current_dofs(b, []),
                    lambda b=bad_seq: transfer_curve_and_current_dofs([], b),
                    lambda b=bad_seq: transfer_curve_and_current_dofs([], [], b, []),
                    lambda b=bad_seq: transfer_curve_and_current_dofs([], [], [], b),
                    lambda b=bad_seq: signed_constraints.smooth_min_curve_curve_signed_constraint(b, 0.1, 0.01, obj_stub),
                    lambda b=bad_seq: signed_constraints.smooth_min_curve_surface_signed_constraint(b, surf_stub, 0.1, 0.01, obj_stub),
                ):
                    with self.assertRaises(ValueError):
                        bad_fn()

        # Invalid specs, controls, curves, currents, and collections fail cleanly.
        jit_before = ev.jit_compile_count
        for bad_call in (
            lambda: ev.solve_batch_adaptive_alm(np.stack([x0]), max_outer=0),
            lambda: ev.solve_batch_adaptive_alm(np.stack([x0]), penalty_factor=1.0),
            lambda: ev.solve_batch_adaptive_alm(np.stack([x0]), variable_scales=[0.0] * spec.n_dof),
            lambda: ev.evaluate_batch(np.empty((0, spec.n_dof))),
            lambda: ev.evaluate_batch(np.ones((1, spec.n_dof), dtype=bool)),
            lambda: ev(np.array([np.nan] * spec.n_dof)),
            lambda: replace(spec, n_basecurves=0),
            lambda: replace(spec, cc_temperature=0.0),
            lambda: replace(spec, flux_definition="unknown"),
            lambda: stage2_spec_from_simsopt([RotatedCurve(curve, 0.1, False)], [current], surface),
            lambda: stage2_spec_from_simsopt([CurvePlanarFourier(8, 1)], [current], surface),
            lambda: stage2_spec_from_simsopt([curve], [current + current], surface),
            lambda: stage2_spec_from_simsopt(
                [curve], [SimpleNamespace(current=10**400, x=[10**400])], surface
            ),
            lambda: stage2_spec_from_simsopt({curve}, [current], surface),
        ):
            with self.assertRaises(ValueError):
                bad_call()
        self.assertEqual(ev.jit_compile_count, jit_before)

        # Non-finite Stage2JAXEvaluator inner trials backtrack cleanly in
        # minimize_adaptive_alm and minimize_alm_sqp_hybrid, while direct
        # calls still raise ValueError and malformed physics schemas still fail.
        zero_x = np.zeros_like(x0)
        with self.assertRaises(ValueError):
            ev(zero_x)
        tripped = [0]
        reject_call = 2

        def flaky_jax_eval(x):
            if tripped[0] + 1 == reject_call:
                tripped[0] += 1
                return ev(zero_x)
            tripped[0] += 1
            return ev(x)

        alm_rec = minimize_adaptive_alm(
            x0,
            spec.constraint_names(),
            flaky_jax_eval,
            AdaptiveALMSettings(
                max_outer_iterations=1,
                inner_maxiter_per_outer=3,
                max_physics_evals=8,
            ),
        )
        self.assertGreater(alm_rec.accepted_steps, 0)
        self.assertLess(alm_rec.objective, ev(x0).base_value)
        self.assertIn(alm_rec.termination_reason, ("max_outer_iterations", "converged"))

        tripped[0] = 0
        reject_call = 3  # ALM initial, SQP initial, then the first SQP trial.
        hyb_rec = minimize_alm_sqp_hybrid(
            x0,
            spec.constraint_names(),
            flaky_jax_eval,
            alm_settings=AdaptiveALMSettings(
                max_outer_iterations=1,
                inner_maxiter_per_outer=3,
                max_physics_evals=1,
            ),
            sqp_settings=SQPSettings(max_outer_steps=4, max_physics_evals=7),
            max_physics_evals=8,
        )
        self.assertEqual(hyb_rec.alm_result.n_physics_evals, 1)
        self.assertEqual(hyb_rec.sqp_result.rejected_evaluations, 1)
        self.assertGreater(hyb_rec.sqp_result.n_physics_evals, 2)
        self.assertIn("not finite", hyb_rec.sqp_result.last_rejection_message)

        schema_calls = [0]

        def bad_schema_eval(x):
            schema_calls[0] += 1
            if schema_calls[0] == 1:
                return ev(x)
            return ALMPhysics(0.0, np.zeros(1), np.zeros(0), ())

        with self.assertRaises(ValueError):
            minimize_adaptive_alm(
                x0,
                spec.constraint_names(),
                bad_schema_eval,
                AdaptiveALMSettings(
                    max_outer_iterations=1,
                    inner_maxiter_per_outer=2,
                    max_physics_evals=5,
                ),
            )

    def test_constraint_scales_normalize_values_grads_hybrid_batch_and_validation(self):
        # Compact torus with all five constraint families so JAX 0.4.13 (Python 3.8)
        # compiles single, batched, and on-device solver paths in seconds.
        surface = _compact_torus_surface(6, 5, r1=0.35)
        base_curves = create_equally_spaced_curves(
            2, 1, stellsym=False, R0=1.0, R1=0.4, order=1, numquadpoints=8
        )
        base_currents = [Current(1.0e4), Current(1.0e4)]
        base_currents[0].fix_all()
        coils = coils_via_symmetries(base_curves, base_currents, 1, False)
        bs = BiotSavart(coils)
        bs.set_points(surface.gamma().reshape((-1, 3)))
        flux = SquaredFlux(surface, bs)
        lengths = [CurveLength(curve) for curve in base_curves]
        spec_raw, x0, names_raw = stage2_spec_from_simsopt(
            base_curves,
            base_currents,
            surface,
            coils=coils,
            length_weight=1.0e-6,
            flux_definition="quadratic_flux",
            curvature_threshold=5.0,
            curvature_temperature=0.05,
            msc_threshold=5.0,
            cc_threshold=0.1,
            cc_temperature=0.01,
            cs_threshold=0.05,
            cs_temperature=0.01,
            total_length_threshold=20.0,
        )
        ev_raw = Stage2JAXEvaluator(spec_raw)
        raw_phys = ev_raw(x0)
        scales = np.array(
            [0.1, 0.05] + [5.0] * spec_raw.n_basecurves + [5.0] * spec_raw.n_basecurves + [20.0],
            dtype=float,
        )
        spec_scaled, x0_s, names_s = stage2_spec_from_simsopt(
            base_curves,
            base_currents,
            surface,
            coils=coils,
            length_weight=1.0e-6,
            flux_definition="quadratic_flux",
            curvature_threshold=5.0,
            curvature_temperature=0.05,
            msc_threshold=5.0,
            cc_threshold=0.1,
            cc_temperature=0.01,
            cs_threshold=0.05,
            cs_temperature=0.01,
            total_length_threshold=20.0,
            constraint_scales=scales,
        )
        self.assertEqual(names_s, names_raw)
        np.testing.assert_array_equal(x0_s, x0)
        self.assertFalse(spec_scaled.constraint_scales.flags.writeable)
        np.testing.assert_array_equal(spec_scaled.constraint_scales, scales)

        ev_scaled = Stage2JAXEvaluator(spec_scaled)
        scaled_phys = ev_scaled(x0)

        self.assertAlmostEqual(scaled_phys.base_value, raw_phys.base_value, places=15)
        np.testing.assert_allclose(scaled_phys.base_grad, raw_phys.base_grad, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(
            scaled_phys.constraint_values,
            raw_phys.constraint_values / scales,
            rtol=1e-14,
            atol=1e-15,
        )
        for i, scale in enumerate(scales):
            np.testing.assert_allclose(
                scaled_phys.constraint_grads[i],
                raw_phys.constraint_grads[i] / scale,
                rtol=1e-13,
                atol=1e-14,
            )

        raw_hard = raw_phys.extras["hard_signed_constraint_values"]
        np.testing.assert_allclose(
            scaled_phys.extras["hard_signed_constraint_values"],
            raw_hard / scales,
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            scaled_phys.extras["feasibility_values"],
            np.maximum(raw_hard / scales, 0.0),
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_array_equal(scaled_phys.extras["constraint_scales"], scales)
        np.testing.assert_allclose(
            scaled_phys.extras["raw_constraint_values"],
            raw_phys.constraint_values,
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            scaled_phys.extras["raw_hard_signed_constraint_values"],
            raw_hard,
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            scaled_phys.extras["raw_hard_violation_values"],
            np.maximum(raw_hard, 0.0),
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            scaled_phys.extras["raw_dual_update_values"],
            raw_hard,
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            scaled_phys.extras["raw_hard_dual_update_values"],
            raw_hard,
            rtol=1e-14,
            atol=1e-15,
        )

        # Cross-check against CPU alm_problem_physics(..., constraint_scales=scales).
        total_len = sum(lengths)
        jf = flux + 1.0e-6 * total_len
        curves = [c.curve for c in coils]
        ineqs = [
            lambda obj: signed_constraints.smooth_min_curve_curve_signed_constraint(
                curves, 0.1, 0.01, obj
            ),
            lambda obj: signed_constraints.smooth_min_curve_surface_signed_constraint(
                curves, surface, 0.05, 0.01, obj
            ),
            *[
                (lambda obj, c=c: signed_constraints.smooth_max_curvature_signed_constraint(
                    c, 5.0, 0.05, obj
                ))
                for c in base_curves
            ],
            *[
                (lambda obj, c=c: signed_upper_bound(MeanSquaredCurvature(c), 5.0, obj))
                for c in base_curves
            ],
            lambda obj: signed_upper_bound(total_len, 20.0, obj),
        ]
        cpu_phys = alm_problem_physics(
            jf.x.copy(), jf, ineqs, constraint_scales=scales
        )
        np.testing.assert_allclose(
            scaled_phys.constraint_values,
            cpu_phys.constraint_values,
            rtol=1e-11,
            atol=1e-12,
        )

        # Batch evaluation and batched on-device adaptive ALM honor constraint_scales.
        starts = np.stack([x0, x0 * 1.002])
        raw_batch = ev_raw.evaluate_batch(starts)
        scaled_batch = ev_scaled.evaluate_batch(starts)
        np.testing.assert_allclose(
            scaled_batch["constraint_values"],
            raw_batch["constraint_values"] / scales[None, :],
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            scaled_batch["hard_constraint_values"],
            raw_batch["hard_constraint_values"] / scales[None, :],
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            scaled_batch["constraint_grads"],
            raw_batch["constraint_grads"] / scales[None, :, None],
            rtol=1e-13,
            atol=1e-14,
        )
        np.testing.assert_array_equal(scaled_batch["constraint_scales"], scales)
        np.testing.assert_allclose(
            scaled_batch["raw_constraint_values"],
            raw_batch["constraint_values"],
            rtol=1e-14,
            atol=1e-15,
        )

        solved = ev_scaled.solve_batch_adaptive_alm(starts, max_outer=1, inner_steps=2)
        self.assertTrue(np.all(np.isfinite(solved["constraint_values"])))
        np.testing.assert_allclose(
            solved["constraint_values"],
            ev_raw.evaluate_batch(solved["x"])["constraint_values"] / scales[None, :],
            rtol=1e-13,
            atol=1e-14,
        )

        # Zero-constraint spec accepts empty constraint_scales.
        zero_spec = replace(
            spec_raw,
            cc_threshold=None,
            cs_threshold=None,
            curvature_threshold=None,
            msc_threshold=None,
            total_length_threshold=None,
            constraint_scales=np.zeros(0),
        )
        zero_phys = Stage2JAXEvaluator(zero_spec)(x0)
        self.assertEqual(zero_phys.constraint_values.shape, (0,))
        self.assertEqual(zero_phys.extras["constraint_scales"].shape, (0,))

        # Hostile constraint_scales rejected loudly (including JAX non-real dtypes).
        for bad in (
            np.ones(spec_raw.n_constraints, dtype=bool),
            jnp.ones(spec_raw.n_constraints, dtype=jnp.bool_),
            jnp.ones(spec_raw.n_constraints, dtype=jnp.complex64),
            np.zeros(spec_raw.n_constraints),
            -scales,
            np.concatenate([scales[:1], [np.nan], scales[2:]]),
            np.concatenate([scales[:1], [np.inf], scales[2:]]),
            scales[:-1],
            scales[None, :],
            "invalid",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    replace(spec_raw, constraint_scales=bad)
        for bad_jax in (
            jnp.ones(len(ineqs), dtype=jnp.bool_),
            jnp.ones(len(ineqs), dtype=jnp.complex64),
        ):
            with self.subTest(bad_jax=bad_jax.dtype):
                with self.assertRaises(ValueError):
                    alm_problem_physics(jf.x.copy(), jf, ineqs, constraint_scales=bad_jax)
        for bad_jax_empty in (
            jnp.empty((0,), dtype=jnp.bool_),
            jnp.empty((0,), dtype=jnp.complex64),
        ):
            with self.subTest(bad_jax_empty=bad_jax_empty.dtype):
                with self.assertRaises(ValueError):
                    alm_problem_physics(jf.x.copy(), jf, (), constraint_scales=bad_jax_empty)


if __name__ == "__main__":
    unittest.main()
