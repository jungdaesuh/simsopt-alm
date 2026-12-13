"""The opt-in ``simsopt_alm.measurement`` facade.

The measurement is held to the helpers the loop and the history recorder use
today: every field is compared with a direct call of its source function on
evaluations from golden scenarios (plain, hybrid and per-row scaled signals).
The validation boundary, ownership, read-only copies, the two public wrappers
and the opt-in import are exercised here too.
"""

import copy
import dataclasses
import subprocess
import sys
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import List, Optional

import numpy as np

import simsopt_alm as alm
from simsopt_alm._src import alm_math as private_math
from simsopt_alm._src.loop import history as private_history
from simsopt_alm._src.policy.default import _kkt_point
from simsopt_alm._src.problem.evaluation import _measure_iterate

# Captured before the measurement facade is imported, to prove the wrappers do
# not change the originals' public identity.
_ORIGINAL_SCHEDULE_MODULE = private_math.alm_penalty_schedule_tolerances.__module__
_ORIGINAL_VALIDATE_MODULE = private_math.validate_initial_multipliers.__module__

from simsopt_alm import measurement as alm_measurement  # noqa: E402

GOLDEN_DIR = Path(__file__).resolve().parent / "alm_golden"
if str(GOLDEN_DIR) not in sys.path:
    sys.path.insert(0, str(GOLDEN_DIR))
import alm_golden_scenarios as golden  # noqa: E402


def _settings() -> alm.ALMSettings:
    return alm.ALMSettings(
        max_outer_iterations=12,
        max_subproblem_continuations=2,
        penalty_init=10.0,
        penalty_scale=10.0,
        feasibility_tol=1.0e-6,
        stationarity_tol=1.0e-6,
    )


def _plain_scenario() -> dict:
    """The plain-signal ``toy_convex`` evaluator at its start point."""
    x = np.zeros(2)
    multipliers = np.array([0.25, 0.0])
    penalty = 10.0
    evaluation = golden.toy_convex_evaluate(x, multipliers, penalty)
    return {
        "name": "toy_convex",
        "evaluation": evaluation,
        "x": x,
        "multipliers": multipliers,
        "penalty": penalty,
        "constraint_names": golden.TOY_CONSTRAINTS,
        "constraint_blocks": ("sum_cap", "x0_floor"),
        "settings": _settings(),
    }


def _hybrid_scenario() -> dict:
    """The hybrid quartet of ``hybrid_mismatch_repair`` at its start point."""
    x = np.array([0.93, 1.0])
    multipliers = np.array([1.5])
    penalty = 10.0
    evaluate = golden.hybrid_band_evaluate(
        surrogate_bias=0.05, activity_tolerance=None
    )
    evaluation = evaluate(x, multipliers, penalty)
    return {
        "name": "hybrid_mismatch_repair",
        "evaluation": evaluation,
        "x": x,
        "multipliers": multipliers,
        "penalty": penalty,
        "constraint_names": golden.HYBRID_CONSTRAINTS,
        "constraint_blocks": ("gap",),
        "settings": alm.ALMSettings(
            max_outer_iterations=12,
            max_subproblem_continuations=2,
            penalty_init=10.0,
            penalty_scale=10.0,
            feasibility_tol=1.0e-6,
            stationarity_tol=1.0e-6,
            multiplier_max=0.1,
        ),
    }


def _scaled_scenario() -> dict:
    """``toy_convex`` with per-row constraint scales, at its start point."""
    x = np.zeros(2)
    multipliers = np.array([0.25, 0.0])
    penalty = 10.0
    base = golden.toy_convex_evaluate(x, multipliers, penalty)
    scales = np.array([2.0, 3.0])
    evaluation = alm.augmented_inequality_objective(
        base["base_value"],
        base["base_grad"],
        np.asarray(base["constraint_values"], dtype=float) / scales,
        [
            np.asarray(grad, dtype=float) / float(scale)
            for grad, scale in zip(base["constraint_grads"], scales)
        ],
        multipliers,
        penalty,
    )
    evaluation["constraint_scales"] = scales.copy()
    evaluation["raw_constraint_values"] = np.asarray(
        base["constraint_values"], dtype=float
    ).copy()
    return {
        "name": "toy_convex with per-row constraint scales",
        "evaluation": evaluation,
        "x": x,
        "multipliers": multipliers,
        "penalty": penalty,
        "constraint_names": golden.TOY_CONSTRAINTS,
        "constraint_blocks": ("sum_cap", "x0_floor"),
        "settings": _settings(),
    }


def _scenarios() -> List[dict]:
    return [_hybrid_scenario(), _plain_scenario(), _scaled_scenario()]


def _expected_measurement(scenario: dict, gate: Optional[float] = None) -> dict:
    evaluation = scenario["evaluation"]
    x = scenario["x"]
    multipliers = scenario["multipliers"]
    penalty = scenario["penalty"]
    settings = scenario["settings"]
    names = scenario["constraint_names"]
    blocks = scenario["constraint_blocks"]
    if gate is None:
        gate = settings.feasibility_tol
    update_feasibility_tol, update_stationarity_tol = (
        private_math.alm_penalty_schedule_tolerances(settings, penalty)
    )
    iterate = _measure_iterate(
        evaluation,
        x=x,
        base_bounds=None,
        multipliers=multipliers,
        penalty=penalty,
        update_feasibility_tol=update_feasibility_tol,
        update_stationarity_tol=update_stationarity_tol,
        effective_feasibility_tol=gate,
    )
    penalty_values = private_math._penalty_values(penalty, multipliers.size)
    positive_shift_values, augmented_terms = (
        private_math._positive_shift_and_augmented_terms(
            evaluation,
            multipliers,
            penalty_values,
            iterate.solver_constraint_values,
        )
    )
    raw_dual_estimates = private_math.alm_raw_dual_estimates(multipliers, evaluation)
    (
        dual_update_multipliers,
        multiplier_cap_binding,
        multiplier_cap_binding_indices,
    ) = private_math._project_nonnegative_multipliers_with_diagnostics(
        multipliers,
        iterate.routing_state.signal_state.preferred_dual_update_values,
        penalty,
        settings.multiplier_max,
    )
    raw_hard_violation_values = private_history._optional_array_to_float_list(
        private_history._optional_float_array(
            evaluation, "raw_hard_violation_values", None
        )
    )
    block_diagnostics = private_history._constraint_label_history_diagnostics(
        [str(name) for name in names],
        [str(block) for block in blocks],
        iterate.feasibility_values,
        raw_hard_violation_values,
        positive_shift_values,
        augmented_terms,
    )
    return {
        "iterate": iterate,
        "augmented_gradient_norm": private_math._augmented_stationarity_norm(
            evaluation
        ),
        "surrogate_kkt_stationarity_norm": (
            private_math._surrogate_kkt_stationarity_norm(
                evaluation, iterate.routing_state, gate
            )
        ),
        "complementarity_gap": private_math._complementarity_gap(
            private_math._constraint_routing_state(
                evaluation, multipliers, penalty, settings.feasibility_tol
            )
        ),
        "kkt_point": _kkt_point(iterate, settings),
        "penalty_values": penalty_values,
        "positive_shift_values": positive_shift_values,
        "augmented_terms": augmented_terms,
        "raw_dual_estimates": (
            None if raw_dual_estimates is None else tuple(raw_dual_estimates)
        ),
        "dual_update_multipliers": dual_update_multipliers,
        "multiplier_cap_binding": multiplier_cap_binding,
        "multiplier_cap_binding_indices": tuple(multiplier_cap_binding_indices),
        "conditioning": private_math._conditioning_metrics(evaluation),
        "multiplier_interpretation": private_history._multiplier_interpretation(
            evaluation
        ),
        "block_diagnostics": block_diagnostics,
    }


def _arrays_in(value, seen=None) -> List[np.ndarray]:
    if seen is None:
        seen = set()
    if id(value) in seen:
        return []
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        return [value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            array
            for field in dataclasses.fields(value)
            for array in _arrays_in(getattr(value, field.name), seen)
        ]
    if isinstance(value, Mapping):
        return [
            array for item in value.values() for array in _arrays_in(item, seen)
        ]
    if isinstance(value, (list, tuple)):
        return [array for item in value for array in _arrays_in(item, seen)]
    return []


class AlmMeasurementFieldTests(unittest.TestCase):
    def assert_value_equal(self, actual, expected, path="value") -> None:
        if isinstance(expected, np.ndarray):
            self.assertIsInstance(actual, np.ndarray, path)
            self.assertEqual(actual.dtype, expected.dtype, path)
            self.assertEqual(actual.shape, expected.shape, path)
            self.assertEqual(actual.tobytes(), expected.tobytes(), path)
        elif dataclasses.is_dataclass(expected) and not isinstance(expected, type):
            self.assertTrue(dataclasses.is_dataclass(actual), path)
            for field in dataclasses.fields(expected):
                self.assert_value_equal(
                    getattr(actual, field.name),
                    getattr(expected, field.name),
                    "{}.{}".format(path, field.name),
                )
        elif isinstance(expected, Mapping):
            self.assertEqual(list(actual), list(expected), path)
            for key in expected:
                self.assert_value_equal(actual[key], expected[key], path)
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected), path)
            for index, (actual_item, expected_item) in enumerate(
                zip(actual, expected)
            ):
                self.assert_value_equal(
                    actual_item, expected_item, "{}[{}]".format(path, index)
                )
        else:
            self.assertEqual(actual, expected, path)

    def test_x_is_needed_only_with_base_bounds(self) -> None:
        # Without base_bounds the stationarity norm never reads x, so the
        # measurement without x equals the one with it.
        for scenario in _scenarios():
            with self.subTest(scenario=scenario["name"]):
                arguments = {
                    "multipliers": scenario["multipliers"],
                    "penalty": scenario["penalty"],
                    "settings": scenario["settings"],
                    "constraint_names": scenario["constraint_names"],
                    "constraint_blocks": scenario["constraint_blocks"],
                }
                self.assert_value_equal(
                    alm_measurement.measure_alm_state(scenario["evaluation"], **arguments),
                    alm_measurement.measure_alm_state(
                        scenario["evaluation"], x=scenario["x"], **arguments
                    ),
                )

    def test_each_field_is_its_source_helpers_value(self) -> None:
        for scenario in _scenarios():
            with self.subTest(scenario=scenario["name"]):
                measurement = alm_measurement.measure_alm_state(
                    scenario["evaluation"],
                    multipliers=scenario["multipliers"],
                    penalty=scenario["penalty"],
                    settings=scenario["settings"],
                    x=scenario["x"],
                    constraint_names=scenario["constraint_names"],
                    constraint_blocks=scenario["constraint_blocks"],
                )
                expected = _expected_measurement(scenario)
                self.assert_value_equal(measurement.iterate, expected["iterate"])
                self.assertEqual(
                    measurement.augmented_gradient_norm,
                    expected["augmented_gradient_norm"],
                )
                self.assertEqual(
                    measurement.surrogate_kkt_stationarity_norm,
                    expected["surrogate_kkt_stationarity_norm"],
                )
                self.assertEqual(
                    measurement.complementarity_gap,
                    expected["complementarity_gap"],
                )
                self.assertEqual(measurement.kkt_point, expected["kkt_point"])
                self.assertEqual(
                    measurement.penalty_values.tobytes(),
                    expected["penalty_values"].tobytes(),
                )
                self.assertEqual(
                    measurement.positive_shift_values.tobytes(),
                    expected["positive_shift_values"].tobytes(),
                )
                self.assertEqual(
                    measurement.augmented_terms.tobytes(),
                    expected["augmented_terms"].tobytes(),
                )
                self.assertEqual(
                    measurement.raw_dual_estimates,
                    expected["raw_dual_estimates"],
                )
                self.assertEqual(
                    measurement.dual_update_multipliers.tobytes(),
                    expected["dual_update_multipliers"].tobytes(),
                )
                self.assertEqual(
                    measurement.multiplier_cap_binding,
                    expected["multiplier_cap_binding"],
                )
                self.assertEqual(
                    measurement.multiplier_cap_binding_indices,
                    expected["multiplier_cap_binding_indices"],
                )
                self.assertEqual(
                    measurement.conditioning.as_dict(), expected["conditioning"]
                )
                self.assertEqual(
                    measurement.multiplier_interpretation,
                    expected["multiplier_interpretation"],
                )
                self.assert_value_equal(
                    measurement.block_diagnostics, expected["block_diagnostics"]
                )
                if scenario["name"].startswith("toy_convex with"):
                    self.assertIsNotNone(measurement.raw_dual_estimates)
                if scenario["name"] == "hybrid_mismatch_repair":
                    self.assertTrue(measurement.multiplier_cap_binding)
                    self.assertEqual(
                        measurement.multiplier_cap_binding_indices, (0,)
                    )

    def test_kkt_point_matches_the_default_policy_convergence_decision(self) -> None:
        settings = _settings()
        events = []
        result = alm.minimize_alm(
            np.zeros(2),
            list(golden.TOY_CONSTRAINTS),
            golden.toy_convex_evaluate,
            settings,
            {"maxiter": 200},
            on_outer_step=events.append,
        )
        self.assertTrue(result.success)
        self.assertGreater(len(events), 1)
        converged_steps = 0
        for event in events:
            measured = event.measured
            x = event.start_x if event.inner is None else event.inner.x
            measurement = alm_measurement.measure_alm_state(
                measured.evaluation,
                multipliers=measured.multipliers,
                penalty=measured.penalty,
                settings=settings,
                x=x,
            )
            converged = event.action == "converged"
            self.assertEqual(measurement.kkt_point, converged)
            converged_steps += int(converged)
        self.assertEqual(converged_steps, 1)
        self.assertEqual(events[-1].action, "converged")

    def test_block_diagnostics_need_constraint_names(self) -> None:
        scenario = _scaled_scenario()
        measurement = alm_measurement.measure_alm_state(
            scenario["evaluation"],
            multipliers=scenario["multipliers"],
            penalty=scenario["penalty"],
            settings=scenario["settings"],
            x=scenario["x"],
        )
        self.assertIsNone(measurement.block_diagnostics)

    def test_conditioning_as_dict_matches_the_history_keys(self) -> None:
        scenario = _plain_scenario()
        measurement = alm_measurement.measure_alm_state(
            scenario["evaluation"],
            multipliers=scenario["multipliers"],
            penalty=scenario["penalty"],
            settings=scenario["settings"],
            x=scenario["x"],
        )
        expected = private_math._conditioning_metrics(scenario["evaluation"])
        as_dict = measurement.conditioning.as_dict()
        self.assertEqual(list(as_dict), list(expected))
        for key, value in expected.items():
            self.assertEqual(as_dict[key], value)


class AlmMeasurementValidationTests(unittest.TestCase):
    def assert_unchanged_value(self, actual, expected, path="value") -> None:
        if isinstance(expected, np.ndarray):
            self.assertIsInstance(actual, np.ndarray, path)
            self.assertEqual(actual.tobytes(), expected.tobytes(), path)
        elif isinstance(expected, dict):
            self.assertEqual(list(actual), list(expected), path)
            for key in expected:
                self.assert_unchanged_value(actual[key], expected[key], path)
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected), path)
            for actual_item, expected_item in zip(actual, expected):
                self.assert_unchanged_value(actual_item, expected_item, path)
        elif isinstance(expected, (float, np.floating)) and np.isnan(expected):
            self.assertTrue(np.isnan(actual), path)
        else:
            self.assertEqual(actual, expected, path)

    def assert_validation_error(self, **overrides) -> None:
        scenario = _plain_scenario()
        arguments = {
            "evaluation": copy.deepcopy(scenario["evaluation"]),
            "multipliers": np.array([0.25, 0.0]),
            "penalty": 10.0,
            "settings": _settings(),
            "x": np.zeros(2),
            "constraint_names": scenario["constraint_names"],
            "constraint_blocks": scenario["constraint_blocks"],
        }
        arguments.update(overrides)
        expected_evaluation = copy.deepcopy(arguments["evaluation"])
        expected_multipliers = copy.deepcopy(arguments["multipliers"])
        expected_penalty = copy.deepcopy(arguments["penalty"])
        with self.assertRaises(ValueError):
            alm_measurement.measure_alm_state(**arguments)
        self.assert_unchanged_value(arguments["evaluation"], expected_evaluation)
        self.assert_unchanged_value(
            np.asarray(arguments["multipliers"]), np.asarray(expected_multipliers)
        )
        self.assert_unchanged_value(
            np.asarray(arguments["penalty"]), np.asarray(expected_penalty)
        )

    def test_invalid_settings_raise_before_computation(self) -> None:
        for settings in (None, object(), 1.0):
            with self.subTest(settings=settings):
                self.assert_validation_error(settings=settings)

    def test_nonfinite_evaluation_raises(self) -> None:
        scenario = _plain_scenario()
        for field, value in (
            ("total", np.nan),
            ("grad", np.array([np.inf, 0.0])),
            ("constraint_values", np.array([np.nan, 0.0])),
        ):
            with self.subTest(field=field):
                evaluation = copy.deepcopy(scenario["evaluation"])
                evaluation[field] = value
                self.assert_validation_error(evaluation=evaluation)

    def test_invalid_multipliers_raise(self) -> None:
        for multipliers in (
            np.zeros(1),
            np.array([-1.0, 0.0]),
            np.array([np.nan, 0.0]),
            np.array([np.inf, 0.0]),
        ):
            with self.subTest(multipliers=multipliers):
                self.assert_validation_error(multipliers=multipliers)

    def test_invalid_penalty_raises(self) -> None:
        for penalty in (0.0, -1.0, np.nan, np.inf, np.array([1.0])):
            with self.subTest(penalty=penalty):
                self.assert_validation_error(penalty=penalty)

    def test_invalid_effective_tolerance_raises(self) -> None:
        for tolerance in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(tolerance=tolerance):
                self.assert_validation_error(effective_feasibility_tol=tolerance)

    def test_x_and_base_bounds_must_match(self) -> None:
        self.assert_validation_error(
            x=np.zeros(2), base_bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
        )
        self.assert_validation_error(x=None, base_bounds=((0.0, 1.0), (0.0, 1.0)))

    def test_constraint_metadata_must_match_the_rows(self) -> None:
        self.assert_validation_error(
            constraint_names=None, constraint_blocks=("sum_cap", "x0_floor")
        )
        self.assert_validation_error(constraint_names=("sum_cap",))
        self.assert_validation_error(
            constraint_names=("sum_cap", "x0_floor"), constraint_blocks=("sum_cap",)
        )

    def test_success_does_not_mutate_its_inputs(self) -> None:
        scenario = _plain_scenario()
        evaluation = copy.deepcopy(scenario["evaluation"])
        multipliers = scenario["multipliers"].copy()
        penalty = scenario["penalty"]
        expected_evaluation = copy.deepcopy(evaluation)
        expected_multipliers = multipliers.copy()
        measurement = alm_measurement.measure_alm_state(
            evaluation,
            multipliers=multipliers,
            penalty=penalty,
            settings=scenario["settings"],
            x=scenario["x"],
            constraint_names=scenario["constraint_names"],
            constraint_blocks=scenario["constraint_blocks"],
        )
        self.assert_unchanged_value(evaluation, expected_evaluation)
        self.assert_unchanged_value(multipliers, expected_multipliers)
        self.assertEqual(penalty, 10.0)
        self.assertIsInstance(measurement, alm_measurement.ALMStateMeasurement)


class AlmMeasurementOwnershipTests(unittest.TestCase):
    def test_every_returned_array_is_read_only(self) -> None:
        scenario = _hybrid_scenario()
        measurement = alm_measurement.measure_alm_state(
            scenario["evaluation"],
            multipliers=scenario["multipliers"],
            penalty=scenario["penalty"],
            settings=scenario["settings"],
            x=scenario["x"],
            constraint_names=scenario["constraint_names"],
            constraint_blocks=scenario["constraint_blocks"],
        )
        arrays = _arrays_in(measurement)
        self.assertGreaterEqual(len(arrays), 6)
        for array in arrays:
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array[...] = 0.0

    def test_later_input_changes_do_not_reach_the_measurement(self) -> None:
        scenario = _plain_scenario()
        evaluation = copy.deepcopy(scenario["evaluation"])
        multipliers = scenario["multipliers"].copy()
        measurement = alm_measurement.measure_alm_state(
            evaluation,
            multipliers=multipliers,
            penalty=scenario["penalty"],
            settings=scenario["settings"],
            x=scenario["x"],
        )
        expected = _expected_measurement(scenario)
        evaluation["grad"][:] = 99.0
        evaluation["constraint_grads"][0][:] = 99.0
        evaluation["total"] = 99.0
        multipliers[:] = 99.0
        self.assertEqual(
            measurement.iterate.evaluation["grad"].tobytes(),
            expected["iterate"].evaluation["grad"].tobytes(),
        )
        self.assertEqual(
            measurement.iterate.multipliers.tobytes(),
            expected["iterate"].multipliers.tobytes(),
        )
        self.assertEqual(
            measurement.dual_update_multipliers.tobytes(),
            expected["dual_update_multipliers"].tobytes(),
        )


class AlmMeasurementWrapperTests(unittest.TestCase):
    def test_wrappers_return_the_private_results_bitwise(self) -> None:
        rng = np.random.default_rng(20261213)
        for _ in range(20):
            settings = alm.ALMSettings(
                feasibility_tol=float(10.0 ** rng.uniform(-8.0, -1.0)),
                stationarity_tol=float(10.0 ** rng.uniform(-8.0, -1.0)),
            )
            n_constraints = int(rng.integers(1, 5))
            if rng.random() < 0.5:
                penalty = float(rng.uniform(0.1, 1.0e4))
            else:
                penalty = rng.uniform(0.1, 1.0e4, size=n_constraints)
            expected_tolerances = private_math.alm_penalty_schedule_tolerances(
                settings, penalty
            )
            self.assertEqual(
                alm_measurement.alm_penalty_schedule_tolerances(settings, penalty),
                expected_tolerances,
            )

            multipliers = rng.uniform(0.0, 10.0, size=n_constraints)
            expected_multipliers = private_math.validate_initial_multipliers(
                multipliers, n_constraints
            )
            validated = alm_measurement.validate_initial_multipliers(
                multipliers, n_constraints
            )
            self.assertEqual(validated.dtype, expected_multipliers.dtype)
            self.assertEqual(validated.shape, expected_multipliers.shape)
            self.assertEqual(validated.tobytes(), expected_multipliers.tobytes())

    def test_wrappers_carry_the_measurement_module(self) -> None:
        self.assertEqual(
            alm_measurement.alm_penalty_schedule_tolerances.__module__,
            "simsopt_alm.measurement",
        )
        self.assertEqual(
            alm_measurement.validate_initial_multipliers.__module__,
            "simsopt_alm.measurement",
        )
        self.assertEqual(
            private_math.alm_penalty_schedule_tolerances.__module__,
            _ORIGINAL_SCHEDULE_MODULE,
        )
        self.assertEqual(
            private_math.validate_initial_multipliers.__module__,
            _ORIGINAL_VALIDATE_MODULE,
        )

    def test_importing_the_package_does_not_load_the_measurement_module(self) -> None:
        probe = (
            "import simsopt_alm\n"
            "import sys\n"
            "print('simsopt_alm.measurement' in sys.modules)\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode, 0, completed.stdout + completed.stderr
        )
        self.assertEqual(completed.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
