"""Regression tests at the public solver and evaluator boundaries."""

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import pickle
import sys
import tracemalloc
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
from packaging.requirements import Requirement
from scipy.optimize import rosen, rosen_der

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # pytest's TOML reader on Python 3.8–3.10

from simsopt_alm import ALMPhysics, ALMSettings, cached_alm_evaluator, minimize_alm
from simsopt_alm import adaptive, sqp
from simsopt_alm.adaptive import AdaptiveALMSettings, minimize_adaptive_alm
from simsopt_alm.continuation import ContinuationStage, StageBudgetExceeded, run_continuation
from simsopt_alm.errors import UnusableEvaluation
from simsopt_alm.sqp import SQPSettings, minimize_boxed_sqp


def quadratic(x):
    return ALMPhysics(float(1 + (x[0] - 2)**2), 2 * (x - 2), [-1.0], ([0.0],))


def constrained_norm_squared(x):
    return ALMPhysics(float(x @ x), 2 * x, [1.0 - x[0]], ([-1.0, 0.0],))


@pytest.mark.parametrize("solver,setting", [
    (minimize_adaptive_alm, "AdaptiveALMSettings.reference_floor"),
    (minimize_boxed_sqp, "SQPSettings.objective_scale_floor"),
])
def test_zero_start_warns_once_and_remains_infeasible(solver, setting):
    with pytest.warns(UserWarning) as caught:
        result = solver([0.0, 0.0], ["lower_bound"], constrained_norm_squared)
    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert caught[0].filename == __file__
    assert str(caught[0].message) == (
        f"Starting objective magnitude 0.0 is at or below the default {setting}=1e-12. "
        "The penalty is scaled by this reference, so constraints may go unenforced. "
        "Set the floor to the objective's natural scale."
    )
    assert not result.success
    assert result.max_violation > 0.5


@pytest.mark.parametrize("solver,settings", [
    (minimize_adaptive_alm, AdaptiveALMSettings()),
    (minimize_boxed_sqp, SQPSettings()),
    (minimize_adaptive_alm, AdaptiveALMSettings(reference_floor=1.0)),
    (minimize_boxed_sqp, SQPSettings(objective_scale_floor=1.0)),
])
def test_start_above_floor_converges_without_warning(solver, settings):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = solver([1.5, 0.0], ["lower_bound"], constrained_norm_squared, settings)
    assert result.success and result.termination_reason == "converged"
    np.testing.assert_allclose(result.x, [1.0, 0.0], rtol=1e-6, atol=0)


@pytest.mark.parametrize("solver,settings", [
    (minimize_adaptive_alm, AdaptiveALMSettings(reference_floor=1.0)),
    (minimize_boxed_sqp, SQPSettings(objective_scale_floor=1.0)),
])
def test_natural_scale_floor_restores_zero_start_convergence(solver, settings):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = solver([0.0, 0.0], ["lower_bound"], constrained_norm_squared, settings)
    assert result.success and result.termination_reason == "converged"
    assert result.max_violation <= settings.feasibility_tol
    np.testing.assert_allclose(result.x, [1.0, 0.0], rtol=1e-6, atol=0)


@pytest.mark.parametrize("solver,settings", [
    (minimize_adaptive_alm, AdaptiveALMSettings(reference_floor=1.0)),
    (minimize_boxed_sqp, SQPSettings(objective_scale_floor=1.0)),
])
def test_start_at_explicit_floor_without_warning(solver, settings):
    def physics(x):
        return ALMPhysics(float(x @ x - 1), 2 * x, [1.0 - x[0]], ([-1.0, 0.0],))

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        solver([0.0, 0.0], ["lower_bound"], physics, settings)


def test_fixed_reference_warning_on_fresh_solve_and_dynamic_resume():
    # An objective exactly at the negative floor exercises the inclusive magnitude test.
    def physics(x):
        return ALMPhysics(-1e-12, [0.0], [-1.0], ([0.0],))

    settings = AdaptiveALMSettings(dynamic_reference=False)
    with pytest.warns(UserWarning, match=r"magnitude 1e-12 .*reference_floor=1e-12"):
        start = minimize_adaptive_alm([0.0], ["inactive"], physics, settings)
    checkpoint = start.checkpoint.to_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fixed = minimize_adaptive_alm([0.0], ["inactive"], physics, settings, resume_from=checkpoint)
        unscaled = minimize_boxed_sqp([0.0], ["inactive"], physics,
                                     SQPSettings(dynamic_objective_scale=False))
    with pytest.warns(UserWarning, match=r"magnitude 1e-12 .*reference_floor=1e-12"):
        dynamic = minimize_adaptive_alm([0.0], ["inactive"], physics, resume_from=checkpoint)
    assert fixed.success and dynamic.success and unscaled.success


def test_hybrid_phase_warnings_point_to_hybrid_caller():
    with pytest.warns(UserWarning) as caught:
        result = sqp.minimize_alm_sqp_hybrid(
            [0.0, 0.0], ["lower_bound"], constrained_norm_squared,
            alm_settings=AdaptiveALMSettings(max_physics_evals=1),
            sqp_settings=SQPSettings(max_physics_evals=1),
        )
    assert result.sqp_result is not None
    assert len(caught) == 2
    assert "AdaptiveALMSettings.reference_floor" in str(caught[0].message)
    assert "SQPSettings.objective_scale_floor" in str(caught[1].message)
    assert all(warning.filename == __file__ for warning in caught)


RECOVERABLE_TRIAL_ERRORS = [
    (solver, error)
    for solver in (minimize_adaptive_alm, minimize_boxed_sqp)
    for error in (UnusableEvaluation, RuntimeError, FloatingPointError)
]


@pytest.mark.parametrize("solver,error", RECOVERABLE_TRIAL_ERRORS)
def test_all_trials_rejected(solver, error):
    calls = 0
    failures = []

    def evaluate(x):
        nonlocal calls
        calls += 1
        if calls > 1:
            failures.append(f"undefined at evaluation {calls}")
            raise error(failures[-1])
        return quadratic(x)

    result = solver([0.0], ["g"], evaluate)
    assert result.termination_reason == "all_trials_rejected"
    assert result.accepted_steps == 0 and not result.success
    assert result.rejected_evaluations == len(failures) > 0
    assert result.last_rejection_message == f"{error.__name__}: {failures[-1]}"
    assert result.message == result.last_rejection_message
    np.testing.assert_array_equal(result.x, [0.0])


def test_all_trials_rejected_after_usable_outer_iteration():
    def make_evaluator():
        broken = [False]

        def evaluate(x):
            if broken[0]:
                raise UnusableEvaluation("solver offline")
            return ALMPhysics(
                float(1 + (x[0] - 2) ** 2),
                2 * (x - 2),
                [x[0] - 1.0],
                ([1.0],),
            )

        def hook(_record):
            broken[0] = True

        return evaluate, hook

    ev_alm, hook_alm = make_evaluator()
    res_alm = minimize_adaptive_alm(
        [0.0],
        ["g"],
        ev_alm,
        AdaptiveALMSettings(inner_maxiter_per_outer=1),
        on_outer_step=hook_alm,
    )
    assert not res_alm.success
    assert res_alm.accepted_steps >= 1
    assert res_alm.rejected_evaluations > 0
    assert res_alm.termination_reason == "all_trials_rejected"
    assert res_alm.last_rejection_message == "UnusableEvaluation: solver offline"

    ev_sqp, hook_sqp = make_evaluator()
    res_sqp = minimize_boxed_sqp(
        [0.0],
        ["g"],
        ev_sqp,
        SQPSettings(),
        on_outer_step=hook_sqp,
    )
    assert not res_sqp.success
    assert res_sqp.accepted_steps >= 1
    assert res_sqp.rejected_evaluations > 0
    assert res_sqp.termination_reason != "all_trials_rejected"
    assert res_sqp.last_rejection_message == "UnusableEvaluation: solver offline"


@pytest.mark.parametrize("solver,error", RECOVERABLE_TRIAL_ERRORS)
def test_solver_recovers_from_one_failed_trial(solver, error):
    calls = 0

    def evaluate(x):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise error("field solve failed")
        return quadratic(x)

    result = solver([0.0], ["g"], evaluate)
    assert result.success and result.termination_reason == "converged"
    assert result.objective == pytest.approx(1.0)
    assert result.rejected_evaluations == 1
    assert result.last_rejection_message == f"{error.__name__}: field solve failed"


@pytest.mark.parametrize("solver,error", [
    (minimize_adaptive_alm, ValueError),
    (minimize_adaptive_alm, TypeError),
    (minimize_boxed_sqp, ValueError),
    (minimize_boxed_sqp, TypeError),
])
def test_unhandled_trial_exception_propagates(solver, error):
    failure = error("field solve failed")
    calls = 0

    def evaluate(x):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise failure
        return quadratic(x)

    with pytest.raises(error) as caught:
        solver([0.0], ["g"], evaluate)
    assert caught.value is failure


@pytest.mark.parametrize("solver", [minimize_adaptive_alm, minimize_boxed_sqp])
@pytest.mark.parametrize("error", [RuntimeError, FloatingPointError, ValueError, UnusableEvaluation])
def test_initial_evaluator_exception_propagates(solver, error):
    failure = error("initial field solve failed")

    def evaluate(x):
        raise failure

    with pytest.raises(error) as caught:
        solver([0.0], ["g"], evaluate)
    assert caught.value is failure


@pytest.mark.parametrize("solver", [minimize_adaptive_alm, minimize_boxed_sqp])
def test_trial_schema_error_propagates(solver):
    def evaluate(x):
        if x[0] != 0:
            return replace(quadratic(x), base_grad=np.zeros(2))
        return quadratic(x)

    with pytest.raises(ValueError, match="base_grad shape"):
        solver([0.0], ["g"], evaluate)


def test_legacy_recovers_from_undefined_point():
    rejected = []

    def evaluate(x):
        if not rejected and x[0] != 0:
            rejected.append(x.copy())
            raise UnusableEvaluation("singular geometry")
        return quadratic(x)

    result = minimize_alm([0.0], ["g"], cached_alm_evaluator(evaluate), ALMSettings(), {})
    assert rejected and result.success
    assert result.objective < quadratic(np.zeros(1)).base_value


@pytest.mark.parametrize("error", [UnusableEvaluation, RuntimeError, FloatingPointError])
def test_recertify_resumed_incumbent(error):
    start = minimize_adaptive_alm([0.0], ["g"], quadratic, AdaptiveALMSettings(max_physics_evals=1))
    checkpoint = replace(start.checkpoint, best_feasible_x=[4.0], best_feasible_objective=0.0)

    def evaluate(x):
        if x[0] == 4.0:
            raise error("old incumbent failed")
        return quadratic(x)

    result = minimize_adaptive_alm([0.0], ["g"], evaluate, resume_from=checkpoint)
    assert result.success and result.objective == pytest.approx(1.0)
    assert result.rejected_evaluations == 1
    assert result.last_rejection_message == f"{error.__name__}: old incumbent failed"


@pytest.mark.parametrize("error", [UnusableEvaluation, RuntimeError, FloatingPointError])
@pytest.mark.parametrize("usable_trial,reason", [
    (False, "all_trials_rejected"),
    (True, "nonfinite_inner_iterate"),
])
def test_certification_rejects_unusable_inner_iterate(monkeypatch, error, usable_trial, reason):
    def evaluate(x):
        if x[0] == 1.0:
            raise error("uncertifiable iterate")
        return quadratic(x)

    def inner_solve(objective, x0, **kwargs):
        if usable_trial:
            objective(np.array([0.5]))
        return SimpleNamespace(x=[1.0])

    monkeypatch.setattr(adaptive, "minimize", inner_solve)
    result = minimize_adaptive_alm([0.0], ["g"], evaluate)
    assert result.termination_reason == reason
    assert result.accepted_steps == 0
    assert result.rejected_evaluations == 1
    assert result.last_rejection_message == f"{error.__name__}: uncertifiable iterate"
    np.testing.assert_array_equal(result.x, [0.0])


def test_only_resumed_incumbent_trial_fails():
    start = minimize_adaptive_alm([0.0], ["g"], quadratic, AdaptiveALMSettings(max_physics_evals=1))
    checkpoint = replace(start.checkpoint, best_feasible_x=[4.0], best_feasible_objective=0.0)
    settings = AdaptiveALMSettings(max_physics_evals=checkpoint.total_physics_evals + 2)

    def evaluate(x):
        if x[0] != 0:
            raise RuntimeError("incumbent failed")
        return quadratic(x)

    result = minimize_adaptive_alm([0.0], ["g"], evaluate, settings, resume_from=checkpoint)
    assert result.termination_reason == "all_trials_rejected"
    assert result.rejected_evaluations == 1
    assert result.message == result.last_rejection_message == "RuntimeError: incumbent failed"


def test_budget_returns_best_evaluated_feasible_trial():
    evaluated = []

    def physics(x):
        evaluated.append((rosen(x), x.copy()))
        return ALMPhysics(rosen(x), rosen_der(x), [-1.0], (np.zeros_like(x),))

    result = minimize_boxed_sqp(
        [-1.2, 1.0] * 3, ["inactive"], physics, SQPSettings(max_physics_evals=10)
    )
    best_objective, best_x = min(evaluated, key=lambda point: point[0])
    assert result.termination_reason == "physics_budget_exhausted"
    assert len(evaluated) == result.n_physics_evals == 10
    assert result.objective == best_objective
    np.testing.assert_array_equal(result.x, best_x)


def test_continuation_records_round_trip():
    stage = ContinuationStage("one", 1, 0.1, metadata={"weights": [2]})
    result = run_continuation([stage], [0.0], lambda *args: dict(
        x=[1.0], objective=1., max_violation=0., n_evals=1, success=True,
        termination_reason="finished", multipliers=[0.0],
    ))
    for snapshot in (deepcopy(result), pickle.loads(pickle.dumps(result))):
        saved = snapshot.stages[0]
        assert saved.stage.metadata == {"weights": [2]}
        with pytest.raises(TypeError):
            saved.stage.metadata["extra"] = 3
        assert not snapshot.x.flags.writeable and not saved.multipliers.flags.writeable
        saved.stage.metadata["weights"].append(5)
        assert stage.metadata["weights"] == [2]
    exported = asdict(result)["stages"][0]["stage"]["metadata"]
    assert isinstance(exported, dict) and exported == {"weights": [2]}


def test_legacy_none_options_use_defaults():
    def solve(options):
        return minimize_alm([0.0], ["g"], cached_alm_evaluator(quadratic), ALMSettings(), options)

    expected = solve({})
    actual = solve(None)
    assert actual.success and actual.nit == expected.nit
    assert actual.objective == expected.objective
    np.testing.assert_array_equal(actual.x, expected.x)


def test_stage_overrun_preserves_completed_results():
    stages = [ContinuationStage(name, 1, 0.1) for name in ("first", "overrun", "unused")]

    def run(stage, x, multipliers, budget):
        return dict(x=x + 1, objective=3., max_violation=0., n_evals=2, success=True,
                    termination_reason="finished")

    with pytest.raises(StageBudgetExceeded) as caught:
        run_continuation(stages, [0.], run, total_eval_budget=3)
    assert caught.value.budget == 1
    assert [s.stage for s in caught.value.stages] == stages[:2]
    assert sum(s.n_evals for s in caught.value.stages) == 4
    np.testing.assert_array_equal(caught.value.stages[-1].x, [2.])


def test_sqp_retry_reuses_certified_center():
    calls = []

    def evaluate(x):
        calls.append(float(x[0]))
        if len(calls) == 2:
            raise UnusableEvaluation("first trial failed")
        return quadratic(x)

    result = minimize_boxed_sqp([0.], ["g"], evaluate, SQPSettings(max_physics_evals=3))
    assert calls.count(0.) == 1
    assert len(calls) == result.n_physics_evals == 3
    assert result.x[0] > 0 and result.objective < 5.


def test_hybrid_retains_only_returned_surrogate_rows(monkeypatch):
    def physics(x):
        return ALMPhysics(float(1 + (x[0]-2)**2), np.r_[2*(x[0]-2), np.zeros(x.size-1)],
                          [-1.], (np.zeros_like(x),),
                          extras={"surrogate_signed_constraint_values": [-2. - abs(x[0])]})

    solve_alm = sqp.minimize_adaptive_alm

    def exercise_many_points(x0, names, evaluate, *args, **kwargs):
        tracemalloc.start()
        try:
            for i in range(1024):
                evaluate(np.full_like(x0, float(i)))
            retained = tracemalloc.take_snapshot().filter_traces(
                [tracemalloc.Filter(True, sqp.__file__)]
            )
            # Keeping all 64-coordinate keys alone would exceed 512 KiB.
            assert sum(stat.size for stat in retained.statistics("filename")) < 65536
        finally:
            tracemalloc.stop()
        return solve_alm(x0, names, evaluate, *args, **kwargs)

    monkeypatch.setattr(sqp, "minimize_adaptive_alm", exercise_many_points)
    result = sqp.minimize_alm_sqp_hybrid(
        np.zeros(64), ["g"], physics, alm_settings=AdaptiveALMSettings(max_physics_evals=1),
        sqp_settings=SQPSettings(max_physics_evals=4), max_physics_evals=5,
    )
    for phase in (result.alm_result, result.sqp_result):
        np.testing.assert_array_equal(phase.surrogate_constraint_values, [-2. - abs(phase.x[0])])
        assert not phase.surrogate_constraint_values.flags.writeable


@pytest.mark.parametrize("solver, keyword", [
    (minimize_adaptive_alm, name) for name in
    ("evaluate_physics", "accepted_callback", "inner_callback", "on_outer_step", "topological_check_fn")
] + [(solver, "inner_callback") for solver in (minimize_boxed_sqp, sqp.minimize_alm_sqp_hybrid)])
def test_noncallable_solver_arguments(solver, keyword):
    args = {"evaluate_physics": quadratic, keyword: 17}
    with pytest.raises(TypeError, match=keyword):
        solver([0.], ["g"], **args)


@pytest.mark.parametrize("keyword", ["run_stage", "prolongate_x"])
def test_noncallable_continuation_arguments(keyword):
    args = {"run_stage": lambda *a: None, keyword: 17}
    with pytest.raises(TypeError, match=keyword):
        run_continuation([ContinuationStage("a", 1, 0.1)], [0.], **args)


def test_jax_extra_supplies_cpu_evaluator():
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as config:
        project = tomllib.load(config)["project"]
    extra = [Requirement(req) for req in project["optional-dependencies"].get("jax", [])]
    assert any(req.name == "jax" and "cpu" in req.extras for req in extra)
    assert all(Requirement(req).name != "jax" for req in project["dependencies"])
