"""Contract and SIMSOPT integration tests for Fourier continuation and its gauge."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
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
    """Fourth-order centered differences for scalar or vector outputs."""
    columns = []
    for perturbation in step * np.eye(point.size):
        delta = perturbation.reshape(point.shape)
        near = function(point + delta) - function(point - delta)
        far = function(point + 2 * delta) - function(point - 2 * delta)
        columns.append((8 * near - far) / (12 * step))
    return np.stack(columns, axis=-1)


def test_fourier_prolongation_preserves_real_curve_geometry():
    source = CurveXYZFourier(96, 2)
    source.x = np.arange(-7, 8) / 16
    middle = CurveXYZFourier(96, 5)
    fine = CurveXYZFourier(96, 10)
    middle.x = prolongate_curve_fourier_coeffs(source.x, 2, 5)
    fine.x = prolongate_curve_fourier_coeffs(middle.x, 5, 10)
    for curve in (middle, fine):
        error = np.max(np.abs(curve.gamma() - source.gamma()))
        print(f"Order 2 -> {curve.order} max sampled geometry error: {error:.16g}")
        assert error <= 1e-14
        coeffs = curve.x.reshape(3, -1)
        assert_array_equal(coeffs[:, :5], source.x.reshape(3, -1))
        assert_array_equal(coeffs[:, 5:], 0.0)

    # Make the discarded modes nonzero before checking truncation.
    middle.set("xs(3)", 0.125)
    middle.set("yc(4)", -0.25)
    middle.set("zs(5)", 0.5)
    truncated = CurveXYZFourier(96, 2)
    truncated.x = prolongate_curve_fourier_coeffs(middle.x, 5, 2)
    assert_array_equal(truncated.x, source.x)
    assert_allclose(truncated.gamma(), source.gamma(), rtol=0, atol=1e-14)


def test_packed_prolongation_preserves_order_and_trailing_currents():
    curves = np.arange(18, dtype=float).reshape(2, 3, 3)
    currents = np.array([149372.125, -217282.5, -0.0])
    x = np.concatenate((curves.ravel(), currents))
    mapped = prolongate_fourier_dofs(
        x, n_curves=2, src_order=1, dst_order=3, n_trailing_dofs=3
    )
    coeffs = mapped[:-3].reshape(2, 3, 7)
    assert_array_equal(coeffs[:, :, :3], curves)
    assert_array_equal(coeffs[:, :, 3:], 0.0)
    assert mapped[-3:].tobytes() == currents.tobytes()
    assert_array_equal(
        prolongate_fourier_dofs(
            mapped, n_curves=2, src_order=3, dst_order=1, n_trailing_dofs=3
        ),
        x,
    )
    assert_array_equal(
        prolongate_fourier_dofs(
            currents, n_curves=0, src_order=0, dst_order=2, n_trailing_dofs=3
        ),
        currents,
    )
    assert_array_equal(
        prolongate_curve_fourier_coeffs(np.array([1, 2, 3]), 0, 1),
        [1, 0, 0, 2, 0, 0, 3, 0, 0],
    )


@pytest.mark.parametrize(
    "coeffs,src_order,dst_order",
    [
        (np.zeros(3), -1, 0), (np.zeros(3), 0, 1.5), (np.zeros(3), False, 0),
        (np.zeros(4), 0, 1), (np.zeros((3, 1)), 0, 1), ([0, 0, np.nan], 0, 1),
        (np.array([0, 0, 1j]), 0, 1),
    ],
)
def test_invalid_curve_prolongation(coeffs, src_order, dst_order):
    with pytest.raises(ValueError):
        prolongate_curve_fourier_coeffs(coeffs, src_order, dst_order)


@pytest.mark.parametrize(
    "x,n_curves,n_trailing_dofs",
    [
        (np.zeros(3), -1, 0), (np.zeros(3), 1.5, 0), (np.zeros(3), 1, -1),
        (np.zeros(3), 1, 1), (np.zeros((3, 1)), 1, 0), ([0, 0, 0, np.inf], 1, 1),
    ],
)
def test_invalid_packed_prolongation(x, n_curves, n_trailing_dofs):
    with pytest.raises(ValueError):
        prolongate_fourier_dofs(
            x, n_curves=n_curves, src_order=0, dst_order=2,
            n_trailing_dofs=n_trailing_dofs,
        )


def _two_coil_model():
    curves = [_circle(2), _circle(2)]
    currents = [Current(0), Current(0)]
    model = BiotSavart([Coil(curve, current) for curve, current in zip(curves, currents)])
    return model, curves, currents


def test_transfer_preserves_physical_pairs_with_permuted_model_dofs():
    source, src_curves, src_currents = _two_coil_model()
    destination, dst_curves, dst_currents = _two_coil_model()
    # Give the physical coil labels opposite orders in the two global vectors,
    # regardless of the SIMSOPT object IDs assigned by other tests.
    src_curves.sort(key=source.dof_indices.__getitem__)
    src_currents.sort(key=source.dof_indices.__getitem__)
    dst_curves.sort(key=destination.dof_indices.__getitem__, reverse=True)
    dst_currents.sort(key=destination.dof_indices.__getitem__, reverse=True)
    src_curves[0].set("xc(0)", 1.2)
    src_curves[1].set("yc(2)", -0.15)
    src_currents[0].x = np.array([12400.125])
    src_currents[1].x = np.array([-8250.5])

    destination.x = source.x
    assert_array_equal(dst_curves[0].x, src_curves[1].x)
    assert dst_currents[0].get_value() == src_currents[1].get_value()

    transfer_curve_and_current_dofs(src_curves, dst_curves, src_currents, dst_currents)
    for src, dst in zip(src_curves, dst_curves):
        assert_array_equal(dst.x, src.x)
        assert_allclose(dst.gamma(), src.gamma(), rtol=0, atol=1e-14)
    for src, dst in zip(src_currents, dst_currents):
        assert dst.get_value() == src.get_value()

    finer_curves = [CurveXYZFourier(96, 5), CurveXYZFourier(96, 10)]
    transfer_curve_and_current_dofs(src_curves, finer_curves)
    for src, dst in zip(src_curves, finer_curves):
        assert_allclose(dst.gamma(), src.gamma(), rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    "src_order,dst_x,src_current,dst_current,match",
    [
        (0, np.zeros((3, 1)), [1], [0], "dst_curves"),
        (0, np.zeros(2), [1], [0], "dst_curves"),
        (0, [0, np.inf, 0], [1], [0], "dst_curves"),
        (1, np.zeros(3), [1], [0], "coeffs"),
        (0, np.zeros(3), [np.nan], [0], "src_currents"),
        (0, np.zeros(3), [1], [np.inf], "dst_currents"),
        (0, np.zeros(3), [1, 2], [0], "dst_currents"),
    ],
)
def test_invalid_transfer_leaves_destinations_untouched(
    src_order, dst_x, src_current, dst_current, match
):
    first_curve = SimpleNamespace(order=0, x=np.zeros(3))
    bad_pair = SimpleNamespace(order=src_order, x=np.ones(3))
    destination_curve = SimpleNamespace(order=0, x=np.array(dst_x))
    destination_current = SimpleNamespace(x=np.array(dst_current))
    with pytest.raises(ValueError, match=match):
        transfer_curve_and_current_dofs(
            [SimpleNamespace(order=0, x=np.ones(3)), bad_pair],
            [first_curve, destination_curve],
            [SimpleNamespace(x=np.array(src_current))],
            [destination_current],
        )
    assert_array_equal(first_curve.x, np.zeros(3))
    assert_array_equal(destination_curve.x, dst_x)
    assert_array_equal(destination_current.x, dst_current)


def test_transfer_rejects_unequal_counts():
    with pytest.raises(ValueError, match="curves.*same length"):
        transfer_curve_and_current_dofs([_circle(1)], [])
    with pytest.raises(ValueError, match="currents.*same length"):
        transfer_curve_and_current_dofs([], [], [Current(1)], [])


@pytest.mark.parametrize(
    "start,end,n_stages,expected",
    [
        (0.125, 0.125 / 16, 5, 0.125 * 0.5 ** np.arange(5)),
        (1e-50, 1e-90, 5, [1e-50, 1e-60, 1e-70, 1e-80, 1e-90]),
        (TEMPERATURE_RANGE[1], TEMPERATURE_RANGE[0], 3, [1e100, 1.0, 1e-100]),
    ],
)
def test_anneal_geometric_schedule_has_exact_endpoints(start, end, n_stages, expected):
    temperatures = anneal_temperature_schedule(start, end, np.int64(n_stages))
    assert isinstance(temperatures, tuple)
    assert temperatures[0] == start
    assert temperatures[-1] == end
    assert np.all(np.diff(temperatures) < 0)
    assert_allclose(temperatures, expected, atol=0, rtol=5e-14)


def test_anneal_single_stage_and_exact_constant_schedule():
    assert anneal_temperature_schedule(0.031, 0.003, 1) == (0.031,)
    for temperature in (*TEMPERATURE_RANGE, 0.031):
        assert anneal_temperature_schedule(temperature, temperature, 5) == (temperature,) * 5


def test_anneal_stays_within_adjacent_float_endpoints():
    start = TEMPERATURE_RANGE[1]
    end = np.nextafter(start, 0)
    temperatures = anneal_temperature_schedule(start, end, 4)
    assert temperatures[0] == start
    assert temperatures[-1] == end
    assert set(temperatures) == {start, end}
    assert np.all(np.diff(temperatures) <= 0)


@pytest.mark.parametrize(
    "start,end,count",
    [
        (0.0, 0.0, 1), (1, -1, 2), (np.inf, 1, 2), (1, np.nan, 2),
        (1e101, 1, 2), (1, 1e-101, 2), (None, 1, 2), (1, 2, 1),
        (np.complex128(1 + 1j), 1, 2),
        (1, 0.5, 0), (1, 0.5, -1), (1, 0.5, 2.0), (1, 0.5, True),
    ],
)
def test_anneal_rejects_invalid_temperatures_and_counts(start, end, count):
    with pytest.raises(ValueError):
        anneal_temperature_schedule(start, end, count)


@pytest.mark.parametrize("normalized", [True, False])
def test_tangent_gradient_matches_finite_differences(normalized):
    tangents = np.array([[0.3, -0.4, 0.5], [0.7, 0.2, -0.4], [-0.2, -0.3, 1.1]])
    value, gradient = arclength_variation_value_and_grad(tangents, normalized=normalized)
    speeds = np.linalg.norm(tangents, axis=1)
    expected = 0.5 * speeds.var()
    if normalized:
        expected /= speeds.mean() ** 2
    assert value == pytest.approx(expected, rel=1e-14)
    fd = _finite_difference(
        lambda x: arclength_variation_value_and_grad(x, normalized=normalized)[0], tangents
    ).reshape(tangents.shape)
    error = np.max(np.abs(gradient - fd))
    print(f"Sample gradient max absolute error ({normalized=}): {error:.16g}")
    assert error <= 1e-10


@pytest.mark.parametrize("normalized", [True, False])
def test_uniform_circle_has_zero_value_and_gradient(normalized):
    cardinal_tangents = np.array([[0, 1, 0], [-1, 0, 0], [0, -1, 0], [1, 0, 0]])
    value, grad = arclength_variation_value_and_grad(cardinal_tangents, normalized=normalized)
    assert value == 0.0
    assert_array_equal(grad, np.zeros_like(cardinal_tangents))

    circle = _circle(2)
    value, grad = arclength_variation_curve_objective(circle, circle, normalized=normalized)
    assert value < 1e-28
    assert_allclose(grad, 0.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_normalized_gauge_is_stable_at_extreme_tangent_scales(scale):
    tangents = np.diag([1.0, 2.0, 3.0])
    value, gradient = arclength_variation_value_and_grad(tangents)
    scaled_value, scaled_gradient = arclength_variation_value_and_grad(scale * tangents)
    assert scaled_value == pytest.approx(value, rel=1e-14)
    assert_allclose(scale * scaled_gradient, gradient, rtol=1e-14, atol=0)


def test_nearly_uniform_gauge_resolves_positive_variance():
    delta = 2.0 ** -30
    tangents = np.diag([1.0 - delta, 1.0, 1.0 + delta])
    value, _ = arclength_variation_value_and_grad(tangents)
    assert value == pytest.approx(delta**2 / 3, rel=1e-14, abs=0)


@pytest.mark.parametrize(
    "tangents",
    [
        np.zeros((3, 3)), [[1, 0, 0], [0, 0, 0]], [[1, 0, 0], [np.nan, 0, 0]],
        [[1, 0, 0], [np.inf, 0, 0]], np.ones(3), np.ones((3, 2)),
        np.ones((1, 3)), np.empty((0, 3)),
    ],
)
def test_arclength_variation_rejects_invalid_tangents(tangents):
    with pytest.raises(ValueError, match="gammadash"):
        arclength_variation_value_and_grad(tangents)


@pytest.mark.parametrize("normalized", [True, False])
def test_curve_objective_vjp_matches_finite_differences_on_model(normalized):
    curve = _circle(3, radius=0.2)
    curve.set("xc(2)", 0.021)
    curve.set("ys(3)", -0.016)
    curve.set("zc(1)", 0.025)
    curve.fix("xc(0)")
    current = Current(1.0)
    model = BiotSavart([Coil(curve, current)])
    initial = model.x
    start, end = model.dof_indices[current]

    def value_at(x):
        model.x = x
        return arclength_variation_curve_objective(curve, model, normalized=normalized)[0]

    initial_value, gradient = arclength_variation_curve_objective(
        curve, model, normalized=normalized
    )
    assert initial_value > 0.0
    assert_array_equal(gradient[start:end], 0.0)
    try:
        fd = _finite_difference(value_at, initial)
    finally:
        model.x = initial
    error = np.max(np.abs(gradient - fd))
    print(f"SIMSOPT model gradient max absolute error ({normalized=}): {error:.16g}")
    assert error <= 1e-10


def test_arclength_gauge_lifts_speed_changing_tangential_hessian_modes():
    order = 8
    curve = _circle(order)
    initial = curve.x
    gamma = curve.gamma().copy()
    radial = gamma[:, :2]
    # At the unit circle, the Hessian of mean squared distance to its image
    # (with a factor 1/2) is J.T @ J. Its residuals are radius - 1 and z.
    basis = curve.dgamma_by_dcoeff()
    radial_jac = np.einsum("qi,qij->qj", radial, basis[:, :2, :])
    vertical_jac = basis[:, 2, :]
    shape_hessian = (radial_jac.T @ radial_jac + vertical_jac.T @ vertical_jac) / len(gamma)
    base_eigenvalues, base_vectors = np.linalg.eigh(shape_hessian)
    zero_modes = np.abs(base_eigenvalues) < 1e-12
    assert np.count_nonzero(zero_modes) == 2 * order - 1
    nullspace = base_vectors[:, zero_modes]

    def gauge_gradient(x):
        curve.x = x
        return arclength_variation_curve_objective(curve, curve)[1]

    try:
        gauge_hessian = _finite_difference(gauge_gradient, initial)
    finally:
        curve.x = initial
    assert_allclose(gauge_hessian, gauge_hessian.T, rtol=0, atol=1e-8)
    gauge_hessian = 0.5 * (gauge_hessian + gauge_hessian.T)

    # The constant phase generator is gamma'(t)/(2 pi). Its coefficient
    # direction has xs(1)=-1 and yc(1)=1 on this circle.
    phase = np.zeros_like(initial)
    phase[1] = -1
    phase[2 * order + 1 + 2] = 1
    phase /= np.linalg.norm(phase)
    assert_allclose(shape_hessian @ phase, 0.0, rtol=0, atol=1e-12)
    assert_allclose(gauge_hessian @ phase, 0.0, rtol=0, atol=1e-9)

    restricted = np.linalg.eigvalsh(nullspace.T @ gauge_hessian @ nullspace)
    lifted = np.linalg.eigvalsh(shape_hessian + gauge_hessian)
    print(
        f"Hessian zero modes: {zero_modes.sum()} -> {np.count_nonzero(np.abs(lifted) < 1e-9)}. "
        f"Smallest eigenvalue excluding phase: {base_eigenvalues[1]:.16g} -> {lifted[1]:.16g}. "
        f"Weakest lift within the original nullspace: {restricted[1]:.16g}."
    )
    assert abs(restricted[0]) < 1e-9
    assert restricted[1] > 0.1
    assert abs(lifted[0]) < 1e-9
    assert lifted[1] > 0.01


def _stage_output(x, *, n_evals=1, success=True, **extra):
    return dict(
        x=x, objective=1.5, max_violation=0.25, n_evals=n_evals, success=success,
        termination_reason="converged" if success else "stage failed", **extra,
    )


@pytest.mark.parametrize("extra_stage", [False, True])
def test_continuation_warm_starts_and_spends_exact_budget(monkeypatch, extra_stage):
    stages = [
        ContinuationStage("coarse", 2, 0.1, quadpoints=16, max_evals=2),
        ContinuationStage("middle", 5, 0.01, quadpoints=32, max_evals=8),
        ContinuationStage("fine", 10, 0.001, quadpoints=64),
    ]
    if extra_stage:
        stages.append(ContinuationStage("unfunded", 12, 0.0001))
    ticks = iter([0.0, 0.5, 1.0, 1.75, 2.5, 3.0, 4.25, 5.0])
    monkeypatch.setattr(continuation, "time", SimpleNamespace(perf_counter=ticks.__next__))
    initial_curve = _circle(2).x
    initial_x = np.r_[initial_curve, -25106.125]
    initial_multipliers = np.array([0.1, 0.2])
    updated_multipliers = np.array([0.7, 0.9])
    outputs = []
    calls = []
    transfers = []

    def prolongate(x, previous, current):
        transfers.append((previous, current))
        assert_array_equal(x, outputs[-1])
        return prolongate_fourier_dofs(
            x, n_curves=1, src_order=previous.fourier_order, dst_order=current.fourier_order,
            n_trailing_dofs=1,
        )

    def run_stage(stage, x, multipliers, budget):
        index = len(calls)
        calls.append(stage)
        assert stage is stages[index]
        assert budget == [2, 5, 2][index]
        assert_array_equal(multipliers, initial_multipliers if index == 0 else [0.7, 0.9])
        source_blocks = initial_curve.reshape(3, 5).copy()
        source_blocks[0, 0] += 0.125 * index
        blocks = x[:-1].reshape(3, 2 * stage.fourier_order + 1)
        assert_array_equal(blocks[:, :5], source_blocks)
        assert_array_equal(blocks[:, 5:], 0.0)
        assert x[-1] == initial_x[-1]
        output_x = x.copy()
        output_x[0] += 0.125
        outputs.append(output_x)
        output = _stage_output(output_x, n_evals=[2, 3, 2][index])
        if index == 0:
            return StageResult(stage, **output, elapsed_s=99, multipliers=updated_multipliers)
        if index == 1:
            return SimpleNamespace(**output)
        return dict(output, multipliers=np.array([1.1, 1.2]))

    result = run_continuation(
        stages, initial_x, run_stage, prolongate_x=prolongate,
        initial_multipliers=initial_multipliers, total_eval_budget=7,
    )
    assert calls == stages[:3]
    assert transfers == [(stages[0], stages[1]), (stages[1], stages[2])]
    assert result.total_evals == 7
    assert result.total_elapsed_s == 5.0
    assert result.success is (not extra_stage)
    assert result.objective == 1.5
    assert result.max_violation == 0.25
    assert tuple(record.stage for record in result.stages) == tuple(stages[:3])
    assert [record.elapsed_s for record in result.stages] == [0.5, 0.75, 1.25]
    assert [record.n_evals for record in result.stages] == [2, 3, 2]
    assert result.stages[1].multipliers is None
    assert_array_equal(result.stages[-1].multipliers, [1.1, 1.2])
    assert_array_equal(result.x, outputs[-1])
    assert_array_equal(result.x, result.stages[-1].x)
    outputs[-1][0] = 999.0
    updated_multipliers[0] = 999.0
    assert result.x[0] == 0.375
    assert result.stages[-1].x[0] == 0.375
    assert_array_equal(result.stages[0].multipliers, [0.7, 0.9])
    for array in (result.x, *(record.x for record in result.stages),
                  result.stages[0].multipliers, result.stages[-1].multipliers):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


@pytest.mark.parametrize("stop_on_failure", [True, False])
def test_continuation_stage_failure_control(stop_on_failure):
    stages = [ContinuationStage("coarse", 2, 0.1), ContinuationStage("fine", 2, 0.01)]
    calls = []

    def run_stage(stage, x, multipliers, budget):
        index = len(calls)
        calls.append(stage)
        assert budget is None
        assert multipliers is None
        assert_array_equal(x, [index])
        return _stage_output(x + 1, success=np.bool_(index > 0))

    result = run_continuation(stages, [0.0], run_stage, stop_on_stage_failure=stop_on_failure)
    expected_count = 1 if stop_on_failure else 2
    assert calls == stages[:expected_count]
    assert result.total_evals == expected_count
    assert result.success is (not stop_on_failure)
    assert_array_equal(result.x, [expected_count])
    assert result.stages[0].termination_reason == "stage failed"


@pytest.mark.parametrize("local_cap,global_cap", [(1, 5), (5, 1), (0, None)])
def test_continuation_detects_overspending(local_cap, global_cap):
    stage = ContinuationStage("overspender", 0, 1, max_evals=local_cap)

    def run_stage(stage, x, multipliers, budget):
        return _stage_output(x, n_evals=budget + 1)

    with pytest.raises(ValueError, match="overspender.*spent.*budget"):
        run_continuation([stage], [0.0], run_stage, total_eval_budget=global_cap)


@pytest.mark.parametrize(
    "field,value",
    [
        ("name", ""), ("fourier_order", -1), ("fourier_order", 2.5),
        ("temperature", 1e101), ("quadpoints", 0), ("quadpoints", 2.0),
        ("max_evals", -1), ("metadata", None), ("metadata", {1: "bad key"}),
    ],
)
def test_continuation_stage_rejects_invalid_fields(field, value):
    stage = ContinuationStage("coarse", 0, 1)
    with pytest.raises(ValueError):
        replace(stage, **{field: value})


def test_continuation_stage_freezes_metadata_snapshot():
    metadata = {"solver": "example"}
    stage = ContinuationStage("coarse", 0, 1, metadata=metadata)
    metadata["solver"] = "changed"
    assert stage.metadata["solver"] == "example"
    with pytest.raises(TypeError):
        stage.metadata["solver"] = "changed"
    with pytest.raises(FrozenInstanceError):
        stage.name = "changed"


@pytest.mark.parametrize(
    "kwarg,value,match",
    [
        ("stages", [], "stages"), ("stages", [object()], "ContinuationStage"),
        ("stages", None, "stages"), ("x0", [np.nan], "x0"), ("x0", [[1]], "x0"),
        ("run_stage", None, "run_stage"), ("prolongate_x", 1, "prolongate_x"),
        ("initial_multipliers", [np.inf], "initial_multipliers"),
        ("initial_multipliers", [[1]], "initial_multipliers"),
        ("total_eval_budget", 0, "total_eval_budget"),
        ("total_eval_budget", -1, "total_eval_budget"),
        ("total_eval_budget", 1.5, "total_eval_budget"),
        ("stop_on_stage_failure", "false", "stop_on_stage_failure"),
    ],
)
def test_continuation_rejects_invalid_arguments_before_running(kwarg, value, match):
    def unexpected(*args):
        pytest.fail("run_stage was called with invalid driver inputs")

    kwargs = dict(stages=[ContinuationStage("coarse", 0, 1)], x0=[0.0], run_stage=unexpected)
    kwargs[kwarg] = value
    with pytest.raises(ValueError, match=match):
        run_continuation(**kwargs)


@pytest.mark.parametrize("x", [[np.inf], [[1]]])
def test_continuation_validates_prolongated_start(x):
    stage = ContinuationStage("coarse", 0, 1)
    with pytest.raises(ValueError, match="prolongate_x result"):
        run_continuation(
            [stage, stage], [0.0], lambda *args: _stage_output(args[1]),
            prolongate_x=lambda *_: x,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("x", [np.inf]), ("objective", np.nan), ("max_violation", np.inf),
        ("objective", object()), ("max_violation", np.array([0.1])),
        ("multipliers", [[1]]), ("n_evals", -1), ("n_evals", 1.5),
        ("success", "true"), ("termination_reason", 0), ("termination_reason", None),
    ],
)
def test_continuation_validates_callback_results(field, value):
    stage = ContinuationStage("coarse", 0, 1)
    outcome = _stage_output([0.0])
    outcome[field] = value
    with pytest.raises(ValueError, match=field):
        run_continuation([stage], [0.0], lambda *args: outcome)


def test_transfer_with_temporary_dofs_property_does_not_collide():
    class _TempDofsCurve:
        def __init__(self, order, x):
            self.order = order
            self.x = np.array(x, dtype=float)

        @property
        def dofs(self):
            return object()

    srcs = [_TempDofsCurve(1, np.arange(9, dtype=float)), _TempDofsCurve(1, np.arange(9, dtype=float) + 1.0)]
    dsts = [_TempDofsCurve(1, np.zeros(9)), _TempDofsCurve(1, np.zeros(9))]
    transfer_curve_and_current_dofs(srcs, dsts)
    assert_array_equal(dsts[0].x, srcs[0].x)
    assert_array_equal(dsts[1].x, srcs[1].x)


def test_continuation_domain_guards_and_zero_eval_stage():
    stage = ContinuationStage("s0", 1, 1e-2)
    with pytest.raises(ValueError, match="max_violation"):
        StageResult(stage, np.array([0.0]), 1.0, -0.1, None, 1, 0.1, True, "ok")
    with pytest.raises(ValueError, match="multipliers"):
        StageResult(stage, np.array([0.0]), 1.0, 0.0, np.array([-1.0]), 1, 0.1, True, "ok")
    with pytest.raises(ValueError, match="objective"):
        StageResult(stage, np.array([0.0]), True, 0.0, None, 1, 0.1, True, "ok")
    with pytest.raises(ValueError, match="max_violation"):
        ContinuationResult(np.array([0.0]), 1.0, -1.0, True, 0, 0.0, ())
    with pytest.raises(ValueError, match="temperature"):
        anneal_temperature_schedule(True, True, 2)
    with pytest.raises(ValueError, match="temperature"):
        anneal_temperature_schedule("1e-2", "1e-3", 2)
    with pytest.raises(ValueError, match="initial_multipliers"):
        run_continuation([stage], [0.0], lambda *a: None, initial_multipliers=[-1.0])

    cr = ContinuationResult(np.array([0.0]), 1.0, 0.0, np.bool_(True), 0, 0.0, ())
    assert cr.success is True

    s0 = ContinuationStage("s0", 1, 1e-2, max_evals=2)
    s1 = ContinuationStage("s1", 1, 1e-3, max_evals=0)
    res = run_continuation(
        [s0, s1],
        [0.0],
        lambda st, x, m, b: _stage_output(x, n_evals=b),
        total_eval_budget=2,
    )
    assert len(res.stages) == 2
    assert res.success is True
    assert res.total_evals == 2

    # Reject mixed boolean vectors and unordered sets/mappings on sequences.
    with pytest.raises(ValueError):
        prolongate_curve_fourier_coeffs([True] + [0.0] * 8, 1, 2)
    with pytest.raises(ValueError):
        transfer_curve_and_current_dofs({object()}, [object()])
    with pytest.raises(ValueError):
        transfer_curve_and_current_dofs([object()], {object(): 1})

    class _HashableStage(ContinuationStage):
        __hash__ = object.__hash__

    with pytest.raises(ValueError):
        run_continuation(
            {_HashableStage("coarse", 1, 1e-2), _HashableStage("fine", 2, 1e-3)},
            [0.0],
            lambda st, x, m, b: _stage_output(x),
        )
    with pytest.raises(ValueError):
        run_continuation(
            {_HashableStage("coarse", 1, 1e-2): 1},
            [0.0],
            lambda st, x, m, b: _stage_output(x),
        )
