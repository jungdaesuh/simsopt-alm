"""Pure-JAX Stage-2 evaluator: exact parity with native SIMSOPT and fast paths.

The parity fixture is the QA stage-two geometry of the package's example. All
values and gradients are compared with the native C++/SIMSOPT objects, and the
symmetry-reduced coil-coil row is checked against the full all-pairs row of
:mod:`simsopt_alm.signed_constraints` to ``1e-14``. The remaining tests check
that the JIT/vmap/solve fast paths actually run and increment their counters.
"""

import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import simsopt_alm
from simsopt._core import Optimizable
from simsopt.field import BiotSavart, Coil, Current, ScaledCurrent, coils_via_symmetries
from simsopt.geo import (
    CurveLength,
    CurvePlanarFourier,
    CurveXYZFourier,
    MeanSquaredCurvature,
    RotatedCurve,
    SurfaceRZFourier,
    create_equally_spaced_curves,
)
from simsopt.objectives import SquaredFlux

from simsopt_alm import cached_alm_evaluator
from simsopt_alm import signed_constraints
from simsopt_alm.jax_evaluator import (
    Stage2JAXEvaluator,
    Stage2JAXSpec,
    _pair_distances,
    stage2_spec_from_simsopt,
)

QA_INPUT = Path(simsopt_alm.__file__).parent / "data" / "input.LandremanPaul2021_QA"


class _JointDofs(Optimizable):
    """Owns no dofs; its free dofs are the union of its parents'."""

    def __init__(self, parents):
        super().__init__(depends_on=parents)


def _qa_fixture():
    surface = SurfaceRZFourier.from_vmec_input(
        str(QA_INPUT), range="half period", nphi=12, ntheta=8
    )
    base_curves = create_equally_spaced_curves(
        4,
        surface.nfp,
        stellsym=True,
        R0=1.0,
        R1=0.4,
        order=3,
        numquadpoints=12,
    )
    rng = np.random.default_rng(20261202)
    for curve in base_curves:
        curve.x = curve.x + 0.004 * rng.standard_normal(curve.x.size)
    base_currents = [Current(1.0e5) for _ in base_curves]
    base_currents[0].fix_all()
    coils = coils_via_symmetries(
        base_curves, base_currents, surface.nfp, True
    )
    bs = BiotSavart(coils)
    bs.set_points(surface.gamma().reshape((-1, 3)))
    flux = SquaredFlux(surface, bs)
    lengths = [CurveLength(curve) for curve in base_curves]
    owner = _JointDofs([*base_curves, *base_currents])
    native_indices = np.concatenate([
        np.arange(*owner.dof_indices[obj])
        for obj in base_curves + base_currents
    ])
    curves = [coil.curve for coil in coils]
    return {
        "surface": surface,
        "base_curves": base_curves,
        "base_currents": base_currents,
        "coils": coils,
        "curves": curves,
        "bs": bs,
        "flux": flux,
        "lengths": lengths,
        "owner": owner,
        "native_indices": native_indices,
    }


def _make_evaluator(fixture, **overrides):
    options = {
        "length_weight": 1.0e-6,
        "flux_definition": "quadratic_flux",
        "curvature_threshold": 5.0,
        "curvature_temperature": 0.05,
        "msc_threshold": 5.0,
        "cc_threshold": 0.1,
        "cc_temperature": 0.005,
        "cs_threshold": 0.3,
        "cs_temperature": 0.005,
        "total_length_threshold": 20.0,
    }
    options.update(overrides)
    spec, x0, names = stage2_spec_from_simsopt(
        fixture["base_curves"],
        fixture["base_currents"],
        fixture["surface"],
        coils=fixture["coils"],
        **options
    )
    return Stage2JAXEvaluator(spec), spec, x0, names


_SHARED_QA = {}


def _shared_qa_evaluator():
    if "bundle" not in _SHARED_QA:
        fixture = _qa_fixture()
        evaluator, spec, x0, names = _make_evaluator(fixture)
        physics = evaluator(x0)
        _SHARED_QA["bundle"] = (fixture, evaluator, spec, x0, names, physics)
    return _SHARED_QA["bundle"]


class Stage2JAXParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.fixture,
            cls.evaluator,
            cls.spec,
            cls.x0,
            cls.names,
            cls.physics,
        ) = _shared_qa_evaluator()

    def test_the_extractor_packs_curves_then_free_currents(self):
        self.assertEqual(self.x0.shape, self.fixture["owner"].x.shape)
        np.testing.assert_array_equal(
            self.x0, self.fixture["owner"].x[self.fixture["native_indices"]]
        )
        self.assertEqual(
            self.names,
            (
                "coil_coil_distance",
                "coil_surface_distance",
                "max_curvature_0",
                "max_curvature_1",
                "max_curvature_2",
                "max_curvature_3",
                "mean_squared_curvature_0",
                "mean_squared_curvature_1",
                "mean_squared_curvature_2",
                "mean_squared_curvature_3",
                "total_length",
            ),
        )

    def test_biot_savart_matches_the_native_field_including_symmetry_signs(self):
        self.fixture["bs"].set_points(
            self.fixture["surface"].gamma().reshape((-1, 3))
        )
        native = np.asarray(self.fixture["bs"].B())
        jax_field = np.asarray(
            self.evaluator._base_terms(jnp.asarray(self.x0))[9]
        )
        np.testing.assert_allclose(jax_field, native, rtol=1e-12, atol=1e-14)

    def test_objective_and_gradient_match_native_simsopt(self):
        fixture = self.fixture
        lengths = [length.J() for length in fixture["lengths"]]
        native_value = fixture["flux"].J() + 1.0e-6 * sum(lengths)
        native_grad = fixture["flux"].dJ(partials=True)(fixture["owner"])
        for length in fixture["lengths"]:
            native_grad = native_grad + 1.0e-6 * np.asarray(
                length.dJ(partials=True)(fixture["owner"])
            )
        self.assertAlmostEqual(
            self.physics.base_value,
            native_value,
            delta=1.0e-12,
        )
        np.testing.assert_allclose(
            self.physics.base_grad, native_grad[fixture["native_indices"]],
            rtol=0.0, atol=1e-12,
        )

    def test_curvature_and_mean_squared_curvature_rows_match_native(self):
        fixture = self.fixture
        owner = fixture["owner"]
        row = 2
        for index, curve in enumerate(fixture["base_curves"]):
            native = signed_constraints.smooth_max_curvature_signed_constraint(
                curve, 5.0, 0.05, owner
            )
            self.assertAlmostEqual(
                self.physics.constraint_values[row + index],
                native[0],
                delta=1.0e-12,
            )
            self.assertAlmostEqual(
                self.physics.extras["hard_signed_constraint_values"][row + index],
                native[2],
                delta=1.0e-12,
            )
            np.testing.assert_allclose(
                self.physics.constraint_grads[row + index],
                native[1][fixture["native_indices"]],
                rtol=0.0,
                atol=1e-12,
            )
        row += len(fixture["base_curves"])
        for index, curve in enumerate(fixture["base_curves"]):
            native = MeanSquaredCurvature(curve)
            expected = native.J() - 5.0
            self.assertAlmostEqual(
                self.physics.constraint_values[row + index],
                expected,
                delta=1.0e-12,
            )
            np.testing.assert_allclose(
                self.physics.constraint_grads[row + index],
                native.dJ(partials=True)(owner)[fixture["native_indices"]],
                rtol=0.0,
                atol=1e-12,
            )

    def test_curve_curve_row_matches_native_and_symmetry_reduction(self):
        fixture = self.fixture
        owner = fixture["owner"]
        full = signed_constraints.smooth_min_curve_curve_signed_constraint(
            fixture["curves"], 0.1, 0.005, owner
        )
        reduced = signed_constraints.smooth_min_curve_curve_signed_constraint(
            fixture["curves"],
            0.1,
            0.005,
            owner,
            num_basecurves=len(fixture["base_curves"]),
        )
        self.assertLessEqual(abs(full[2] - reduced[2]), 1.0e-14)
        self.assertLessEqual(abs(full[0] - reduced[0]), 1.0e-14)
        np.testing.assert_allclose(reduced[1], full[1], rtol=0.0, atol=1e-14)
        self.assertAlmostEqual(
            self.physics.constraint_values[0],
            reduced[0],
            delta=1.0e-14,
        )
        self.assertAlmostEqual(
            self.physics.extras["hard_signed_constraint_values"][0],
            reduced[2],
            delta=1.0e-14,
        )
        np.testing.assert_allclose(
            self.physics.constraint_grads[0],
            reduced[1][fixture["native_indices"]],
            rtol=0.0,
            atol=1e-14,
        )

    def test_coincident_coil_samples_keep_the_smooth_gradient_finite(self):
        x = self.x0.copy()
        curve_dofs = self.fixture["base_curves"][0].x.size
        x[curve_dofs:2 * curve_dofs] = x[:curve_dofs]
        physics = self.evaluator(x)
        self.assertEqual(physics.extras["hard_signed_constraint_values"][0], 0.1)
        self.assertTrue(np.all(np.isfinite(physics.constraint_grads[0])))

    def test_curve_surface_row_matches_native(self):
        fixture = self.fixture
        native = signed_constraints.smooth_min_curve_surface_signed_constraint(
            fixture["curves"], fixture["surface"], 0.3, 0.005, fixture["owner"]
        )
        self.assertAlmostEqual(
            self.physics.constraint_values[1],
            native[0],
            delta=1.0e-12,
        )
        self.assertAlmostEqual(
            self.physics.extras["hard_signed_constraint_values"][1],
            native[2],
            delta=1.0e-12,
        )
        np.testing.assert_allclose(
            self.physics.constraint_grads[1],
            native[1][fixture["native_indices"]],
            rtol=0.0,
            atol=1e-12,
        )

    def test_total_length_row_matches_native(self):
        fixture = self.fixture
        total = sum(length.J() for length in fixture["lengths"])
        expected = total - 20.0
        self.assertAlmostEqual(
            self.physics.constraint_values[-1],
            expected,
            delta=1.0e-12,
        )
        native_grad = sum(
            length.dJ(partials=True)(fixture["owner"])
            for length in fixture["lengths"]
        )
        np.testing.assert_allclose(
            self.physics.constraint_grads[-1],
            native_grad[fixture["native_indices"]],
            rtol=0.0,
            atol=1e-12,
        )

    def test_all_flux_definitions_match_native_simsopt(self):
        fixture = self.fixture
        for definition in ("quadratic flux", "normalized", "local"):
            with self.subTest(definition=definition):
                native = SquaredFlux(fixture["surface"], fixture["bs"], definition=definition)
                spec, x0, _names = stage2_spec_from_simsopt(
                    fixture["base_curves"],
                    fixture["base_currents"],
                    fixture["surface"],
                    flux_definition=definition,
                )
                physics = Stage2JAXEvaluator(spec)(x0)
                self.assertAlmostEqual(physics.base_value, native.J(), delta=1.0e-12)
                np.testing.assert_allclose(
                    physics.base_grad,
                    native.dJ(partials=True)(fixture["owner"])[fixture["native_indices"]],
                    rtol=0.0,
                    atol=1e-12,
                )


class Stage2JAXFastPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.fixture,
            cls.evaluator,
            cls.spec,
            cls.x0,
            _names,
            _physics,
        ) = _shared_qa_evaluator()

    def test_the_hybrid_quartet_matches_the_surrogate_and_hard_rows(self):
        physics = self.evaluator(self.x0)
        hard = physics.extras["hard_signed_constraint_values"]
        violation = physics.extras["hard_violation_values"]
        surrogate = physics.extras["surrogate_signed_constraint_values"]
        np.testing.assert_array_equal(
            hard, physics.extras["hard_dual_update_values"]
        )
        np.testing.assert_array_equal(violation, np.maximum(hard, 0.0))
        np.testing.assert_array_equal(
            surrogate, physics.constraint_values
        )
        self.assertEqual(
            physics.extras["max_feasibility_violation"],
            float(np.max(violation)),
        )

    def test_the_physics_feeds_the_cached_alm_evaluator(self):
        physics = self.evaluator(self.x0)
        evaluation = cached_alm_evaluator(self.evaluator)(
            self.x0,
            np.zeros(physics.constraint_values.size),
            1.0,
        )
        self.assertTrue(np.isfinite(evaluation["total"]))
        self.assertEqual(
            evaluation["grad"].shape, (self.evaluator.spec.n_dof,)
        )

    def test_vmap_batch_matches_single_evaluations_and_counts(self):
        phi = np.linspace(0.0, 1.0, 6, endpoint=False)
        theta = np.linspace(0.0, 1.0, 5, endpoint=False)
        surface = SurfaceRZFourier(
            nfp=1,
            stellsym=False,
            mpol=1,
            ntor=0,
            quadpoints_phi=phi,
            quadpoints_theta=theta,
        )
        surface.set("rc(0,0)", 1.0)
        surface.set("rc(1,0)", 0.3)
        base_curves = create_equally_spaced_curves(
            2, 1, stellsym=False, R0=1.0, R1=0.4, order=1, numquadpoints=8
        )
        base_currents = [Current(1.0e4), Current(1.0e4)]
        base_currents[0].fix_all()
        spec, x0, _names = stage2_spec_from_simsopt(
            base_curves,
            base_currents,
            surface,
            length_weight=1.0e-6,
            curvature_threshold=5.0,
            curvature_temperature=0.05,
            msc_threshold=5.0,
            cc_threshold=0.1,
            cc_temperature=0.01,
            cs_threshold=0.1,
            cs_temperature=0.01,
            total_length_threshold=20.0,
        )
        evaluator = Stage2JAXEvaluator(spec)
        starts = np.stack([x0, x0 + 1.0e-5, x0 - 2.0e-5])
        before = evaluator.batch_eval_count
        before_jit = evaluator.jit_compile_count
        batch = evaluator.evaluate_batch(starts)
        self.assertEqual(evaluator.batch_eval_count, before + 1)
        self.assertEqual(evaluator.jit_compile_count, before_jit + 1)
        repeat = evaluator.evaluate_batch(starts)
        self.assertEqual(evaluator.batch_eval_count, before + 2)
        self.assertEqual(evaluator.jit_compile_count, before_jit + 1)
        for name in batch:
            np.testing.assert_array_equal(repeat[name], batch[name])
        self.assertEqual(batch["base_value"].shape, (3,))
        self.assertEqual(batch["base_grad"].shape, (3, evaluator.spec.n_dof))
        self.assertEqual(
            batch["constraint_grads"].shape,
            (3, len(evaluator.spec.constraint_names()), evaluator.spec.n_dof),
        )
        for index in range(3):
            physics = evaluator(starts[index])
            self.assertAlmostEqual(
                batch["base_value"][index],
                physics.base_value,
                delta=1.0e-12 * max(1.0, abs(physics.base_value)),
            )
            np.testing.assert_allclose(
                batch["constraint_values"][index],
                physics.constraint_values,
                rtol=1.0e-12,
                atol=1.0e-14,
            )
            np.testing.assert_allclose(
                batch["constraint_grads"][index],
                np.asarray(physics.constraint_grads),
                rtol=1.0e-11,
                atol=1.0e-13,
            )

    def test_the_batched_phr_solver_runs_fully_on_device(self):
        phi = np.linspace(0.0, 1.0, 6, endpoint=False)
        theta = np.linspace(0.0, 1.0, 5, endpoint=False)
        surface = SurfaceRZFourier(
            nfp=1,
            stellsym=False,
            mpol=1,
            ntor=0,
            quadpoints_phi=phi,
            quadpoints_theta=theta,
        )
        surface.set("rc(0,0)", 1.0)
        surface.set("rc(1,0)", 0.4)
        gamma = surface.gamma()
        normal = surface.normal()
        normal_norm = np.linalg.norm(normal, axis=2)
        curve = create_equally_spaced_curves(
            1, 1, stellsym=False, R0=1.0, R1=0.35, order=1,
            numquadpoints=8,
        )[0]
        spec = Stage2JAXSpec(
            n_basecurves=1,
            order=1,
            n_quad=8,
            nfp=1,
            stellsym=False,
            quadpoints=curve.quadpoints,
            surface_gamma=gamma,
            surface_unitnormal=normal / normal_norm[:, :, None],
            surface_normal_norm=normal_norm,
            free_current_mask=np.array([True]),
            fixed_currents=np.array([1.0e4]),
            length_weight=1.0e-6,
            flux_definition="quadratic_flux",
            curvature_threshold=None,
            curvature_temperature=0.05,
            msc_threshold=None,
            cc_threshold=None,
            cc_temperature=0.005,
            cs_threshold=0.05,
            cs_temperature=0.005,
            total_length_threshold=None,
        )
        x0 = np.concatenate([curve.x, np.array([1.0e4])])
        starts = np.stack([x0, x0 + 5.0e-4, x0 - 5.0e-4, x0 + 1.0e-3])
        evaluator = Stage2JAXEvaluator(spec)
        initial = evaluator.evaluate_batch(starts)
        before_jit = evaluator.jit_compile_count
        result = evaluator.solve_batch_adaptive_alm(
            starts, max_outer=3, inner_steps=4
        )
        self.assertEqual(evaluator.jit_compile_count, before_jit + 1)
        self.assertEqual(result["x"].shape, starts.shape)
        self.assertEqual(result["multipliers"].shape, (4, 1))
        self.assertEqual(result["constraint_values"].shape, (4, 1))
        self.assertEqual(result["max_violation"].shape, (4,))
        for value in result.values():
            self.assertTrue(np.all(np.isfinite(value)))
        self.assertTrue(np.any(result["x"] != starts))
        self.assertTrue(np.any(result["objective"] < initial["base_value"]))
        self.assertIn("best_objective", result)
        # Regression for R1-09: feasible starts must improve best_objective / best_x, not freeze at x0.
        self.assertTrue(np.any(result["best_objective"] < initial["base_value"]))
        np.testing.assert_array_less(
            result["best_max_violation"],
            np.maximum(initial["constraint_values"][:, 0], 0.0) + 1.0e-14,
        )

    def test_scaled_current_extractor_matches_native_dof_and_gradient(self):
        # Regression for R1-13: ScaledCurrent packs native dof and scales gradient cleanly.
        surface = SurfaceRZFourier(
            nfp=2, stellsym=True, mpol=1, ntor=1,
            quadpoints_phi=np.linspace(0.0, 0.25, 4, endpoint=False),
            quadpoints_theta=np.linspace(0.0, 1.0, 4, endpoint=False),
        )
        surface.set("rc(0,0)", 1.0)
        surface.set("rc(1,0)", 0.15)
        surface.set("zs(1,0)", 0.15)
        base_curves = create_equally_spaced_curves(
            2, 2, stellsym=True, R0=1.0, R1=0.4, order=1, numquadpoints=12
        )
        raw_currents = [Current(1.0), Current(1.2)]
        raw_currents[0].fix_all()
        scaled_currents = [ScaledCurrent(c, 1.0e5) for c in raw_currents]
        coils = coils_via_symmetries(base_curves, scaled_currents, 2, True)
        bs = BiotSavart(coils)
        flux = SquaredFlux(surface, bs)

        spec, x0, _names = stage2_spec_from_simsopt(
            base_curves, scaled_currents, surface, coils=coils
        )
        # Free current dof is the native unscaled value ~1.2, NOT 1.2e5
        self.assertAlmostEqual(float(x0[-1]), 1.2, places=12)
        evaluator = Stage2JAXEvaluator(spec)
        physics = evaluator(x0)
        self.assertAlmostEqual(physics.base_value, float(flux.J()), places=14)
        # Check gradient w.r.t. the free ScaledCurrent dof
        native_cur_grad = float(flux.dJ(partials=True)(raw_currents[1])[0])
        self.assertAlmostEqual(float(physics.base_grad[-1]), native_cur_grad, places=12)

    def test_invalid_specs_and_points_are_rejected(self):
        base = dict(
            n_basecurves=1,
            order=1,
            n_quad=8,
            nfp=1,
            stellsym=False,
            quadpoints=np.linspace(0.0, 1.0, 8, endpoint=False),
            surface_gamma=np.zeros((2, 2, 3)),
            surface_unitnormal=np.array(
                [[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                 [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]
            ),
            surface_normal_norm=np.ones((2, 2)),
            free_current_mask=np.array([True]),
            fixed_currents=np.array([1.0]),
            length_weight=0.0,
            flux_definition="quadratic_flux",
            curvature_threshold=None,
            curvature_temperature=0.05,
            msc_threshold=None,
            cc_threshold=None,
            cc_temperature=0.005,
            cs_threshold=None,
            cs_temperature=0.005,
        )
        with self.assertRaisesRegex(ValueError, "n_basecurves"):
            Stage2JAXSpec(**dict(base, n_basecurves=0))
        with self.assertRaisesRegex(ValueError, "cc_temperature"):
            Stage2JAXSpec(**dict(base, cc_temperature=0.0))
        with self.assertRaisesRegex(ValueError, "flux_definition"):
            Stage2JAXSpec(**dict(base, flux_definition="unknown"))
        spec = Stage2JAXSpec(**base)
        evaluator = Stage2JAXEvaluator(spec)
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluator(np.array([np.nan] * spec.n_dof))
        with self.assertRaisesRegex(ValueError, "shape"):
            evaluator(np.zeros(spec.n_dof + 1))
        # OP-08: 0-d NumPy/JAX scalars are accepted for thresholds/temperatures.
        scalar_spec = Stage2JAXSpec(**dict(base, cc_threshold=np.float64(0.05)))
        self.assertAlmostEqual(scalar_spec.cc_threshold, 0.05)


def _normalized_single_current_fixture():
    """Circular coil around a toroidal surface with one free current."""
    phi = np.linspace(0.0, 1.0, 6, endpoint=False)
    theta = np.linspace(0.0, 1.0, 5, endpoint=False)
    surface = SurfaceRZFourier(
        nfp=1,
        stellsym=False,
        mpol=1,
        ntor=0,
        quadpoints_phi=phi,
        quadpoints_theta=theta,
    )
    surface.set("rc(0,0)", 1.0)
    surface.set("rc(1,0)", 0.4)
    curve = create_equally_spaced_curves(
        1, 1, stellsym=False, R0=1.0, R1=0.35, order=1, numquadpoints=8
    )[0]
    current = Current(1.0e4)
    coils = coils_via_symmetries([curve], [current], 1, False)
    spec, x0, _names = stage2_spec_from_simsopt(
        [curve],
        [current],
        surface,
        coils=coils,
        flux_definition="normalized",
    )
    return Stage2JAXEvaluator(spec), spec, x0


class Stage2JAXNonfiniteBatchRejectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator, cls.spec, cls.x0 = _normalized_single_current_fixture()
        cls.zero_current = cls.x0.copy()
        cls.zero_current[-1] = 0.0

    def test_nonzero_free_current_stays_finite_everywhere(self):
        physics = self.evaluator(self.x0)
        self.assertTrue(np.isfinite(physics.base_value))
        self.assertTrue(np.all(np.isfinite(physics.base_grad)))
        batch = self.evaluator.evaluate_batch(self.x0)
        for values in batch.values():
            self.assertTrue(np.all(np.isfinite(values)))
        result = self.evaluator.solve_batch_adaptive_alm(
            np.stack([self.x0]), max_outer=2, inner_steps=2
        )
        for values in result.values():
            self.assertTrue(np.all(np.isfinite(values)))

    def test_zero_free_current_is_rejected_by_call(self):
        with self.assertRaisesRegex(ValueError, "not finite"):
            self.evaluator(self.zero_current)

    def test_zero_free_current_is_rejected_by_evaluate_batch_without_counting(self):
        before = self.evaluator.batch_eval_count
        with self.assertRaisesRegex(ValueError, "batch row 0"):
            self.evaluator.evaluate_batch(self.zero_current)
        self.assertEqual(self.evaluator.batch_eval_count, before)

    def test_zero_free_current_is_rejected_by_solver(self):
        with self.assertRaisesRegex(ValueError, "non-finite results"):
            self.evaluator.solve_batch_adaptive_alm(
                np.stack([self.zero_current]), max_outer=2, inner_steps=2
            )

    def test_mixed_batch_names_the_first_bad_row_without_counting(self):
        before = self.evaluator.batch_eval_count
        with self.assertRaisesRegex(ValueError, "batch row 1"):
            self.evaluator.evaluate_batch(
                np.stack([self.x0, self.zero_current])
            )
        self.assertEqual(self.evaluator.batch_eval_count, before)

    def test_evaluate_batch_rejects_empty_boolean_and_complex_inputs(self):
        with self.assertRaises(ValueError):
            self.evaluator.evaluate_batch(
                np.empty((0, self.spec.n_dof), dtype=float)
            )
        with self.assertRaises(ValueError):
            self.evaluator.evaluate_batch(
                np.ones((1, self.spec.n_dof), dtype=bool)
            )
        with self.assertRaises(ValueError):
            self.evaluator.evaluate_batch(
                np.ones((1, self.spec.n_dof), dtype=complex)
            )

    def test_solve_batch_rejects_nonfinite_internal_curvature_gradient(self):
        # R2-F03: planar coil with zero curvature at t=0 has NaN dkappa; batched
        # solve must reject rather than silently retaining the starting point.
        n_quad = 8
        coil_dofs = np.array(
            [
                0.0, 0.0, 1.0, 0.0, -0.25,
                0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ]
        )
        spec = Stage2JAXSpec(
            n_basecurves=1,
            order=2,
            n_quad=n_quad,
            nfp=1,
            stellsym=False,
            quadpoints=np.arange(n_quad, dtype=float) / n_quad,
            surface_gamma=np.array([[[0.0, 0.0, 2.0]]]),
            surface_unitnormal=np.array([[[0.0, 0.0, 1.0]]]),
            surface_normal_norm=np.ones((1, 1)),
            free_current_mask=np.array([True]),
            fixed_currents=np.array([1.0e4]),
            length_weight=1.0e-6,
            flux_definition="quadratic_flux",
            curvature_threshold=5.0,
            curvature_temperature=0.05,
            msc_threshold=None,
            cc_threshold=None,
            cc_temperature=0.01,
            cs_threshold=None,
            cs_temperature=0.01,
        )
        evaluator = Stage2JAXEvaluator(spec)
        bad_x = np.concatenate([coil_dofs, np.array([1.0e4])])
        good_x = bad_x.copy()
        good_x[4] = 0.0
        with self.assertRaisesRegex(ValueError, "batch row 1"):
            evaluator.solve_batch_adaptive_alm(
                np.stack([good_x, bad_x]), max_outer=2, inner_steps=2
            )


class Stage2JAXControlValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evaluator, cls.spec, cls.x0 = _normalized_single_current_fixture()
        cls.starts = np.stack([cls.x0])
        cls.n_dof = cls.spec.n_dof

    def test_invalid_controls_fail_before_jit_compilation(self):
        invalid_options = [
            {"max_outer": 1.9},
            {"inner_steps": True},
            {"penalty_cap": -1.0},
            {"relative_penalty_min": 0.0},
            {"reference_floor": float("nan")},
            {"penalty_relax": 2.0},
            {"max_outer": 0},
            {"inner_steps": False},
            {"inner_steps": np.bool_(True)},
            {"penalty_factor": 1.0},
            {"penalty_factor": 0.5},
            {"penalty_factor": True},
            {"penalty_relax": 0.0},
            {"penalty_cap": 0.5},
            {"feasibility_tol": 0.0},
            {"feasibility_tol": -1.0e-6},
            {"reference_floor": 0.0},
            {"reference_floor": np.inf},
            {"xs0": np.empty((0, self.n_dof), dtype=float)},
            {"variable_scales": np.ones((2, self.n_dof))},
            {"variable_scales": np.ones(self.n_dof, dtype=bool)},
            {"variable_scales": np.ones(self.n_dof, dtype=complex)},
        ]
        for options in invalid_options:
            with self.subTest(options=options):
                arguments = dict(options)
                xs0 = arguments.pop("xs0", self.starts)
                before = self.evaluator.jit_compile_count
                with self.assertRaises(ValueError):
                    self.evaluator.solve_batch_adaptive_alm(
                        xs0, **arguments
                    )
                self.assertEqual(
                    self.evaluator.jit_compile_count,
                    before,
                    msg="invalid controls must not trigger JIT compilation",
                )

    def test_extract_stellarator_data_validates_every_curve_order(self):
        # R25-F03: an order-1 curve followed by an order-2 curve with 6 fixed
        # higher-harmonic coefficients exposes 9 free dofs on both, and must
        # raise ValueError in either order instead of silently dropping fixed dofs.
        c1 = CurveXYZFourier(16, 1)
        c2 = CurveXYZFourier(16, 2)
        for idx in range(9, 15):
            c2.fix(idx)
        surf = SurfaceRZFourier(nfp=2, stellsym=True)
        for pair in ([c1, c2], [c2, c1]):
            with self.assertRaises(ValueError):
                stage2_spec_from_simsopt(pair, [Current(1.0), Current(1.0)], surf)

    def test_extract_stellarator_data_rejects_transformed_curves(self):
        # R26-F02: wrapped/transformed curves such as RotatedCurve expose
        # underlying unrotated .x coefficients and must be rejected.
        c1 = CurveXYZFourier(16, 1)
        c1.x = np.ones(9)
        rot = RotatedCurve(c1, 0.7, False)
        surf = SurfaceRZFourier(nfp=2, stellsym=True)
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt([rot], [Current(1.0)], surf)

    def test_extract_stellarator_data_rejects_composite_current_expressions(self):
        # R27-F01: composite CurrentSum expressions (e.g. fixed - free) have
        # an offset and must be rejected instead of inferring a fake scale.
        c1 = CurveXYZFourier(16, 1)
        c1.x = np.ones(9)
        surf = SurfaceRZFourier(nfp=2, stellsym=True)
        fixed = Current(1e5)
        fixed.fix_all()
        free = Current(1e4)
        for expr in (
            fixed - free,
            fixed + free,
            2.0 * (fixed - free),
            -0.5 * (2.0 * (fixed + free)),
        ):
            with self.assertRaises(ValueError):
                stage2_spec_from_simsopt([c1], [expr], surf)

    def test_audit_j1_to_j8_extraction_and_numerical_guards(self):
        # J1: duplicate base_curves rejected.
        c1 = CurveXYZFourier(16, 1)
        c1.x = np.array([1.0, 0.0, 0.2, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0])
        surf = SurfaceRZFourier(nfp=2, stellsym=True)
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt([c1, c1], [Current(1.0), Current(2.0)], surf)

        # J2: zero-angle RotatedCurve and CurvePlanarFourier with fixed DOFs rejected.
        rot0 = RotatedCurve(c1, 0.0, False)
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt([rot0], [Current(1.0)], surf)
        cp = CurvePlanarFourier(16, 1)
        cp.fix(0)
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt([cp], [Current(1.0)], surf)

        # J3: coils inconsistent with symmetry expansion rejected.
        bad_coils = [Coil(c1, Current(1.0))]
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt([c1], [Current(1.0)], surf, coils=bad_coils)

        # J4: custom Optimizable current and multi-parent ScaledCurrent rejected.
        class _CustomCurrent(Optimizable):
            def __init__(self):
                super().__init__(x0=np.array([1.0, 2.0]))
            def get_value(self):
                return float(np.sum(self.x))
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt([c1], [_CustomCurrent()], surf)

        sc = ScaledCurrent(Current(1.0), 2.0)
        extra_parent = Current(3.0)
        sc.append_parent(extra_parent)
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt([c1], [sc], surf)

        # J5: _pair_distances does not underflow at 1e-170 and has zero grad at coincidence.
        a = jnp.array([[1e-170, 0.0, 0.0]])
        b = jnp.array([[0.0, 0.0, 0.0]])
        d = _pair_distances(a, b)
        self.assertAlmostEqual(float(d[0, 0]), 1e-170, delta=1e-182)
        g_coinc = jax.grad(lambda p: jnp.sum(_pair_distances(p, b)))(b)
        np.testing.assert_allclose(np.asarray(g_coinc), np.zeros((1, 3)), atol=0.0)

        # J6: length_weight=0.0 with a zero-speed quadpoint produces finite gradient.
        n_quad = 8
        spec0 = Stage2JAXSpec(
            n_basecurves=1,
            order=1,
            n_quad=n_quad,
            nfp=1,
            stellsym=False,
            quadpoints=np.arange(n_quad, dtype=float) / n_quad,
            surface_gamma=np.array([[[0.0, 0.0, 2.0]]]),
            surface_unitnormal=np.array([[[0.0, 0.0, 1.0]]]),
            surface_normal_norm=np.ones((1, 1)),
            free_current_mask=np.array([True]),
            fixed_currents=np.array([1.0]),
            length_weight=0.0,
            flux_definition="quadratic_flux",
            curvature_threshold=None,
            curvature_temperature=0.05,
            msc_threshold=None,
            cc_threshold=None,
            cc_temperature=0.01,
            cs_threshold=None,
            cs_temperature=0.01,
        )
        ev0 = Stage2JAXEvaluator(spec0)
        x_zero_speed = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        phys0 = ev0(x_zero_speed)
        self.assertTrue(np.isfinite(phys0.base_value))
        self.assertTrue(np.all(np.isfinite(phys0.base_grad)))

        # J7 & J8: bad spec inputs (complex/bool/non-unit normal/2D quadpoints) rejected.
        with self.assertRaises(ValueError):
            Stage2JAXSpec(
                n_basecurves=1, order=1, n_quad=4, nfp=1, stellsym=False,
                quadpoints=np.zeros((2, 2)),
                surface_gamma=np.array([[[0.0, 0.0, 2.0]]]),
                surface_unitnormal=np.array([[[0.0, 0.0, 1.0]]]),
                surface_normal_norm=np.ones((1, 1)),
                free_current_mask=np.array([True]),
                fixed_currents=np.array([1.0]),
                length_weight=0.0,
                flux_definition="quadratic_flux",
                curvature_threshold=None, curvature_temperature=0.05,
                msc_threshold=None, cc_threshold=None, cc_temperature=0.01,
                cs_threshold=None, cs_temperature=0.01,
            )
        with self.assertRaises(ValueError):
            Stage2JAXSpec(
                n_basecurves=1, order=1, n_quad=4, nfp=1, stellsym=False,
                quadpoints=np.arange(4, dtype=float) / 4.0,
                surface_gamma=np.array([[[0.0, 0.0, 2.0]]]),
                surface_unitnormal=np.array([[[0.0, 0.0, 2.0]]]),
                surface_normal_norm=np.ones((1, 1)),
                free_current_mask=np.array([True]),
                fixed_currents=np.array([1.0]),
                length_weight=0.0,
                flux_definition="quadratic_flux",
                curvature_threshold=None, curvature_temperature=0.05,
                msc_threshold=None, cc_threshold=None, cc_temperature=0.01,
                cs_threshold=None, cs_temperature=0.01,
            )
        with self.assertRaises(ValueError):
            Stage2JAXSpec(
                n_basecurves=1, order=1, n_quad=4, nfp=1, stellsym=False,
                quadpoints=np.arange(4, dtype=float) / 4.0,
                surface_gamma=np.array([[[0.0, 0.0, 2.0]]]),
                surface_unitnormal=np.array([[[0.0, 0.0, 1.0]]]),
                surface_normal_norm=np.ones((1, 1)),
                free_current_mask=np.array([1.0]),
                fixed_currents=np.array([1.0]),
                length_weight=0.0,
                flux_definition="quadratic_flux",
                curvature_threshold=None, curvature_temperature=0.05,
                msc_threshold=None, cc_threshold=None, cc_temperature=0.01,
                cs_threshold=None, cs_temperature=0.01,
            )
        # Reject mixed boolean numeric vectors and unordered sets/mappings.
        with self.assertRaises(ValueError):
            Stage2JAXSpec(
                n_basecurves=2, order=1, n_quad=8, nfp=1, stellsym=False,
                quadpoints=np.arange(8, dtype=float) / 8.0,
                surface_gamma=np.array([[[0.0, 0.0, 2.0]]]),
                surface_unitnormal=np.array([[[0.0, 0.0, 1.0]]]),
                surface_normal_norm=np.ones((1, 1)),
                free_current_mask=np.array([True, False]),
                fixed_currents=[True, 1.0],
                length_weight=0.0,
                flux_definition="quadratic_flux",
                curvature_threshold=None, curvature_temperature=0.05,
                msc_threshold=None, cc_threshold=None, cc_temperature=0.01,
                cs_threshold=None, cs_temperature=0.01,
            )
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt({object()}, [object()], object())
        with self.assertRaises(ValueError):
            stage2_spec_from_simsopt([object()], {object(): 1}, object())


if __name__ == "__main__":
    unittest.main()
