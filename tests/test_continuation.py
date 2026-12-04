"""Essential contract and SIMSOPT integration tests for continuation and gauge."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from simsopt.field import BiotSavart, Coil, Current
from simsopt.geo import CurveXYZFourier

from simsopt_alm import continuation
from simsopt_alm.continuation import (
    ContinuationResult,
    ContinuationStage,
    StageResult,
    anneal_temperature_schedule,
    arclength_variation_curve_objective,
    arclength_variation_value_and_grad,
    prolongate_curve_fourier_coeffs,
    prolongate_fourier_dofs,
    run_continuation,
    transfer_curve_and_current_dofs,
)
from simsopt_alm.signed_constraints import TEMPERATURE_RANGE


def _circle(order, radius=1.0):
    curve = CurveXYZFourier(96, order)
    curve.set("xc(1)", radius)
    curve.set("ys(1)", radius)
    return curve


def _finite_difference(function, point, step=1e-4):
    columns = []
    for perturbation in step * np.eye(point.size):
        delta = perturbation.reshape(point.shape)
        near = function(point + delta) - function(point - delta)
        far = function(point + 2 * delta) - function(point - 2 * delta)
        columns.append((8 * near - far) / (12 * step))
    return np.stack(columns, axis=-1)


def _stage_output(x, *, n_evals=1, success=True, **extra):
    return dict(
        x=x,
        objective=1.5,
        max_violation=0.25,
        n_evals=n_evals,
        success=success,
        termination_reason="converged" if success else "stage failed",
        **extra,
    )


def test_prolongation_preserves_curve_geometry_and_trailing_dofs():
    source = CurveXYZFourier(96, 2)
    source.x = np.arange(-7, 8) / 16
    fine = CurveXYZFourier(96, 5)
    fine.x = prolongate_curve_fourier_coeffs(source.x, 2, 5)
    assert_allclose(fine.gamma(), source.gamma(), rtol=0, atol=1e-14)
    assert_array_equal(fine.x.reshape(3, -1)[:, 5:], 0.0)

    fine.set("xs(3)", 0.125)
    truncated = CurveXYZFourier(96, 2)
    truncated.x = prolongate_curve_fourier_coeffs(fine.x, 5, 2)
    assert_array_equal(truncated.x, source.x)

    curves = np.arange(18, dtype=float).reshape(2, 3, 3)
    currents = np.array([149372.125, -217282.5, -0.0])
    packed = np.concatenate((curves.ravel(), currents))
    mapped = prolongate_fourier_dofs(
        packed, n_curves=2, src_order=1, dst_order=3, n_trailing_dofs=3
    )
    assert mapped[-3:].tobytes() == currents.tobytes()
    assert_array_equal(
        prolongate_fourier_dofs(
            mapped, n_curves=2, src_order=3, dst_order=1, n_trailing_dofs=3
        ),
        packed,
    )


def test_transfer_matches_instances_and_rolls_back_on_error():
    def _model():
        curves = [_circle(2), _circle(2)]
        currents = [Current(0), Current(0)]
        return BiotSavart([Coil(c, i) for c, i in zip(curves, currents)]), curves, currents

    src_m, src_c, src_i = _model()
    dst_m, dst_c, dst_i = _model()
    src_c.sort(key=src_m.dof_indices.__getitem__)
    dst_c.sort(key=dst_m.dof_indices.__getitem__, reverse=True)
    src_c[0].set("xc(0)", 1.2)
    src_i[0].x = np.array([12400.125])
    transfer_curve_and_current_dofs(src_c, dst_c, src_i, dst_i)
    for src, dst in zip(src_c, dst_c):
        assert_allclose(dst.gamma(), src.gamma(), rtol=0, atol=1e-14)
    assert dst_i[0].get_value() == src_i[0].get_value()

    first = SimpleNamespace(order=0, x=np.zeros(3))
    bad_dst = SimpleNamespace(order=0, x=np.zeros(2))
    with pytest.raises(ValueError, match="dst_curves"):
        transfer_curve_and_current_dofs(
            [SimpleNamespace(order=0, x=np.ones(3)), SimpleNamespace(order=0, x=np.ones(3))],
            [first, bad_dst],
        )
    assert_array_equal(first.x, np.zeros(3))


def test_anneal_schedule_geometric_extremes_and_endpoints():
    for start, end, n_stages, expected in (
        (0.125, 0.125 / 16, 5, 0.125 * 0.5 ** np.arange(5)),
        (TEMPERATURE_RANGE[1], TEMPERATURE_RANGE[0], 3, [1e100, 1.0, 1e-100]),
    ):
        sched = anneal_temperature_schedule(start, end, np.int64(n_stages))
        assert sched[0] == start and sched[-1] == end
        assert_allclose(sched, expected, atol=0, rtol=5e-14)
    assert anneal_temperature_schedule(0.031, 0.003, 1) == (0.031,)
    assert anneal_temperature_schedule(0.031, 0.031, 3) == (0.031,) * 3


def test_arclength_variation_grad_scaling_and_hessian_lift():
    tangents = np.array([[0.3, -0.4, 0.5], [0.7, 0.2, -0.4], [-0.2, -0.3, 1.1]])
    for normalized in (True, False):
        val, grad = arclength_variation_value_and_grad(tangents, normalized=normalized)
        fd = _finite_difference(
            lambda x: arclength_variation_value_and_grad(x, normalized=normalized)[0],
            tangents,
        ).reshape(tangents.shape)
        assert_allclose(grad, fd, rtol=0, atol=1e-10)
        assert val > 0.0

    # Extreme scales and uniform-speed exact zero.
    val0, grad0 = arclength_variation_value_and_grad(np.diag([1.0, 2.0, 3.0]))
    for scale in (1e-200, 1e200):
        sv, sg = arclength_variation_value_and_grad(scale * np.diag([1.0, 2.0, 3.0]))
        assert sv == pytest.approx(val0, rel=1e-14)
        assert_allclose(scale * sg, grad0, rtol=1e-14, atol=0)
    uval, ugrad = arclength_variation_value_and_grad(
        np.array([[0, 1, 0], [-1, 0, 0], [0, -1, 0], [1, 0, 0]])
    )
    assert uval == 0.0 and np.all(ugrad == 0.0)

    # SIMSOPT model VJP matches FD and respects fixed/other DOFs.
    curve = _circle(3, radius=0.2)
    curve.set("xc(2)", 0.021)
    curve.set("ys(3)", -0.016)
    curve.fix("xc(0)")
    current = Current(1.0)
    model = BiotSavart([Coil(curve, current)])
    initial = model.x.copy()
    val_m, grad_m = arclength_variation_curve_objective(curve, model)
    start, end = model.dof_indices[current]
    assert val_m > 0.0 and np.all(grad_m[start:end] == 0.0)

    def _val_at(x):
        model.x = x
        return arclength_variation_curve_objective(curve, model)[0]

    try:
        assert_allclose(grad_m, _finite_difference(_val_at, initial), rtol=0, atol=1e-10)
    finally:
        model.x = initial


def test_run_continuation_warm_start_budget_and_failure_control(monkeypatch):
    stages = [
        ContinuationStage("coarse", 2, 0.1, quadpoints=16, max_evals=2),
        ContinuationStage("fine", 5, 0.01, quadpoints=32, max_evals=8),
        ContinuationStage("unfunded", 8, 0.001),
    ]
    ticks = count(0.0, 0.5)
    monkeypatch.setattr(continuation, "time", SimpleNamespace(perf_counter=ticks.__next__))
    init_x = np.r_[_circle(2).x, -1000.0]
    init_u = np.array([0.1, 0.2])

    def _prolong(x, prev, curr):
        return prolongate_fourier_dofs(
            x, n_curves=1, src_order=prev.fourier_order, dst_order=curr.fourier_order,
            n_trailing_dofs=1,
        )

    def _run(stage, x, mults, budget):
        out_x = x.copy()
        out_x[0] += 0.125
        return _stage_output(
            out_x,
            n_evals=budget,
            multipliers=np.array([0.7, 0.9]) if stage.name == "coarse" else None,
        )

    res = run_continuation(
        stages, init_x, _run, prolongate_x=_prolong,
        initial_multipliers=init_u, total_eval_budget=5,
    )
    assert len(res.stages) == 2
    assert res.total_evals == 5 and res.success is False
    assert not res.x.flags.writeable

    # Failure control & zero-eval stage when budget is exhausted.
    s0 = ContinuationStage("s0", 1, 1e-2, max_evals=2)
    s1 = ContinuationStage("s1", 1, 1e-3, max_evals=0)
    res_zero = run_continuation(
        [s0, s1], [0.0], lambda st, x, m, b: _stage_output(x, n_evals=b),
        total_eval_budget=2,
    )
    assert len(res_zero.stages) == 2 and res_zero.success is True
    res_stop = run_continuation(
        [ContinuationStage("a", 1, 0.1), ContinuationStage("b", 1, 0.01)],
        [0.0],
        lambda st, x, m, b: _stage_output(x, success=(st.name == "b")),
        stop_on_stage_failure=True,
    )
    assert len(res_stop.stages) == 1 and res_stop.success is False


def test_continuation_domain_and_type_validation():
    stage = ContinuationStage("coarse", 1, 1e-2, metadata={"k": "v"})
    with pytest.raises(FrozenInstanceError):
        stage.name = "x"
    with pytest.raises(TypeError):
        stage.metadata["k"] = "y"

    bad_calls = [
        lambda: prolongate_curve_fourier_coeffs([True] + [0.0] * 8, 1, 2),
        lambda: prolongate_fourier_dofs(np.zeros(3), n_curves=-1, src_order=0, dst_order=1),
        lambda: transfer_curve_and_current_dofs({object()}, [object()]),
        lambda: transfer_curve_and_current_dofs([_circle(1)], []),
        lambda: anneal_temperature_schedule(1.0, 2.0, 2),
        lambda: anneal_temperature_schedule(True, 0.5, 2),
        lambda: anneal_temperature_schedule(1.0, 0.5, 0),
        lambda: anneal_temperature_schedule(1.0, 1.0, 2**63),
        lambda: arclength_variation_value_and_grad(np.zeros((2, 3))),
        lambda: arclength_variation_value_and_grad(np.ones((1, 3))),
        lambda: replace(stage, fourier_order=-1),
        lambda: replace(stage, temperature=1e101),
        lambda: StageResult(stage, [0.0], 1.0, -0.1, None, 1, 0.1, True, "ok"),
        lambda: StageResult(stage, [0.0], 1.0, 0.0, [-1.0], 1, 0.1, True, "ok"),
        lambda: ContinuationResult([0.0], 1.0, -1.0, True, 0, 0.0, ()),
        lambda: run_continuation([], [0.0], lambda *a: None),
        lambda: run_continuation([stage], [np.nan], lambda *a: None),
        lambda: run_continuation([stage], [0.0], lambda *a: _stage_output([0.0], n_evals=5), total_eval_budget=2),
        lambda: run_continuation([stage], [0.0], lambda *a: None, initial_multipliers=[-1.0]),
        lambda: run_continuation({0: stage}, [0.0], lambda *a: None),
    ]
    for fn in bad_calls:
        with pytest.raises(ValueError):
            fn()
