"""Optional damping of PHR multiplier decreases in the ALM dual update.

``_handle_alm_dual_update_transition`` applies
``lambda_new = min(max(0, lambda + rho * g), multiplier_max)`` per row and,
with ``ALMSettings.multiplier_decay_damping`` theta in (0, 1), moves a
decreasing row only theta of the way to that PHR value. The unit cases call
the transition directly with stand-in carriers; the loop case checks the
same rule through ``minimize_alm`` and the history recorder.
"""

import unittest
from types import SimpleNamespace

import numpy as np

from simsopt_alm import (
    ALMPhysics,
    ALMSettings,
    cached_alm_evaluator,
    minimize_alm,
)
from simsopt_alm._src.loop.outer import (
    _handle_alm_dual_update_transition,
    _require_alm_multipliers_within_cap,
)
from simsopt_alm.history import ALMHistoryRecorder


def _settings(**kwargs):
    values = dict(penalty_scale=2.0, penalty_max=1.0e6, feasibility_tol=1.0e-8,
                  stationarity_tol=1.0e-8, multiplier_max=10.0)
    values.update(kwargs)
    return ALMSettings(**values)


def _run_state(prev):
    return SimpleNamespace(
        multipliers=np.asarray(prev, dtype=float),
        update_feasibility_tol=1.0e-8,
        update_stationarity_tol=1.0e-8,
    )


def _measured(signal, penalty):
    return SimpleNamespace(
        routing_state=SimpleNamespace(
            signal_state=SimpleNamespace(
                preferred_dual_update_values=np.array(signal, dtype=float)
            )
        ),
        penalty=penalty,
    )


def _dual_update(prev, signal, penalty, **kwargs):
    return _handle_alm_dual_update_transition(
        _run_state(prev), _measured(signal, penalty), _settings(**kwargs)
    )


class AlmMultiplierDampingUnitTests(unittest.TestCase):
    def test_damping_caps_only_the_decrease(self):
        # PHR: max(0, 0.8 + 2.0 * (-1.0)) = 0; damping keeps half of
        # 0.8 - 0 = 0.8.
        damped = _dual_update(
            [0.8], [-1.0], 2.0, multiplier_decay_damping=0.5
        ).multipliers
        np.testing.assert_array_equal(damped, np.array([0.4]))

        # PHR: 0.8 + 2.0 * 0.5 = 1.8, an increase: bitwise unchanged.
        undamped_increase = _dual_update([0.8], [0.5], 2.0).multipliers
        damped_increase = _dual_update(
            [0.8], [0.5], 2.0, multiplier_decay_damping=0.5
        ).multipliers
        np.testing.assert_array_equal(undamped_increase, np.array([1.8]))
        np.testing.assert_array_equal(damped_increase, np.array([1.8]))
        self.assertEqual(damped_increase.tobytes(), undamped_increase.tobytes())

    def test_input_multipliers_are_not_mutated_and_the_result_is_owned(self):
        prev = np.array([2.0])
        result = _dual_update(
            prev, [-1.0], 2.0, multiplier_decay_damping=0.5
        ).multipliers

        np.testing.assert_array_equal(prev, np.array([2.0]))
        self.assertFalse(np.shares_memory(result, prev))
        result[0] = 99.0
        np.testing.assert_array_equal(prev, np.array([2.0]))

    def test_a_damped_increase_still_reports_the_cap(self):
        update = _dual_update(
            [0.8], [1.0], 2.0, multiplier_decay_damping=0.5, multiplier_max=1.0
        )

        # PHR: 0.8 + 2.0 * 1.0 = 2.8, capped at 1.0; the cap binds.
        np.testing.assert_array_equal(update.multipliers, np.array([1.0]))
        self.assertTrue(update.multiplier_cap_binding)
        self.assertEqual(update.multiplier_cap_binding_indices, [0])

    def test_cap_binding_keeps_strict_greater_than_meaning(self):
        update = _dual_update(
            [1.0], [0.0], 2.0, multiplier_decay_damping=0.5, multiplier_max=1.0
        )

        # PHR: 1.0 + 2.0 * 0.0 = 1.0, equal to the cap: no binding.
        np.testing.assert_array_equal(update.multipliers, np.array([1.0]))
        self.assertFalse(update.multiplier_cap_binding)
        self.assertEqual(update.multiplier_cap_binding_indices, [])

    def test_a_damped_decrease_near_the_cap_stays_within_it(self):
        cap = 7.272676196725957
        theta = 0.17236462291736326
        one_ulp_down = float(np.nextafter(cap, 0.0))
        settings = _settings(
            multiplier_max=cap, multiplier_decay_damping=theta
        )

        update = _handle_alm_dual_update_transition(
            _run_state([cap]),
            _measured([one_ulp_down - cap], 1.0),
            settings,
        )

        self.assertLessEqual(float(update.multipliers[0]), cap)
        self.assertFalse(update.multiplier_cap_binding)
        self.assertEqual(update.multiplier_cap_binding_indices, [])
        _require_alm_multipliers_within_cap(
            update.multipliers, settings, label="resume check"
        )

    def test_invalid_damping_settings_are_rejected(self):
        for value in (
            0, 0.0, -0.1, 1.1, 1.5, float("nan"), float("inf"),
            float("-inf"), True, np.bool_(False), "0.5",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ALMSettings(multiplier_decay_damping=value)

    def test_boundary_damping_values(self):
        self.assertIsNone(ALMSettings().multiplier_decay_damping)
        self.assertIsNone(ALMSettings(multiplier_decay_damping=1.0).multiplier_decay_damping)
        self.assertEqual(
            ALMSettings(multiplier_decay_damping=1.0), ALMSettings()
        )
        self.assertEqual(
            ALMSettings(multiplier_decay_damping=0.25).multiplier_decay_damping,
            0.25,
        )

    def test_fixed_damping_cases(self):
        cases = (
            # PHR = max(0, 1.0 + 2.0 * (-0.75)) = max(0, -0.5) = 0.
            # Decrease: 1.0 + 0.5 * (0 - 1.0) = 0.5.
            (1.0, -0.75, 2.0, 0.5, 10.0, 0.5),
            # PHR = 4.0 + 1.0 * (-0.5) = 3.5.
            # Decrease: 4.0 + 0.25 * (3.5 - 4.0) = 4.0 - 0.125 = 3.875.
            (4.0, -0.5, 1.0, 0.25, 10.0, 3.875),
            # PHR = max(0, 2.0 + 5.0 * (-1.0)) = max(0, -3.0) = 0.
            # Decrease: 2.0 + 0.5 * (0 - 2.0) = 1.0.
            (2.0, -1.0, 5.0, 0.5, 10.0, 1.0),
            # PHR = 3.0 + 2.0 * 0.5 = 4.0, an increase: unchanged.
            (3.0, 0.5, 2.0, 0.5, 10.0, 4.0),
            # PHR = 6.0 + 2.0 * 1.0 = 8.0, capped at 5.0. Since 5.0 < 6.0,
            # damping gives 6.0 + 0.5 * (5.0 - 6.0) = 5.5, then the cap
            # clips it to 5.0.
            (6.0, 1.0, 2.0, 0.5, 5.0, 5.0),
        )
        for prev, signal, penalty, theta, cap, expected in cases:
            with self.subTest(prev=prev, signal=signal, penalty=penalty, theta=theta):
                update = _dual_update(
                    [prev],
                    [signal],
                    penalty,
                    multiplier_decay_damping=theta,
                    multiplier_max=cap,
                )
                np.testing.assert_array_equal(
                    update.multipliers, np.array([expected])
                )


class AlmMultiplierDampingPropertyTests(unittest.TestCase):
    def test_random_updates_keep_every_damped_row_within_its_bounds(self):
        rng = np.random.default_rng(7)
        checked = 0
        while checked < 10_000:
            rows = int(rng.integers(1, 7))
            prev = rng.uniform(0.0, 20.0, size=rows)
            signal = rng.uniform(-20.0, 20.0, size=rows)
            penalty = float(10.0 ** rng.uniform(-3.0, 3.0))
            theta = float(rng.uniform(1.0e-3, 1.0 - 1.0e-3))
            cap = (
                None
                if rng.random() < 0.5
                else float(rng.uniform(0.5, 30.0))
            )
            if cap is not None and np.any(prev > cap):
                continue
            checked += 1

            undamped = _dual_update(
                prev, signal, penalty, multiplier_max=cap
            )
            damped = _dual_update(
                prev,
                signal,
                penalty,
                multiplier_max=cap,
                multiplier_decay_damping=theta,
            )
            new = np.asarray(undamped.multipliers, dtype=float)
            damped_new = np.asarray(damped.multipliers, dtype=float)
            increases = new >= prev
            decreases = ~increases

            np.testing.assert_array_equal(damped_new[increases], new[increases])
            if np.any(decreases):
                self.assertTrue(np.all(damped_new[decreases] >= 0.0))
                self.assertTrue(np.all(damped_new[decreases] <= prev[decreases]))
                slack = 2.0 * np.spacing(np.maximum(prev[decreases], 1.0))
                self.assertTrue(
                    np.all(damped_new[decreases] >= new[decreases] - slack)
                )
            if cap is not None:
                self.assertTrue(np.all(damped_new <= cap))
            self.assertEqual(
                damped.multiplier_cap_binding, undamped.multiplier_cap_binding
            )
            self.assertEqual(
                damped.multiplier_cap_binding_indices,
                undamped.multiplier_cap_binding_indices,
            )


_ROW0_TARGET = -2.0
_ROW1_TARGET = 1.0


def _loop_physics(x):
    x = np.asarray(x, dtype=float)
    return ALMPhysics(
        base_value=0.5
        * ((x[0] - _ROW0_TARGET) ** 2 + (x[1] - _ROW1_TARGET) ** 2),
        base_grad=np.array([x[0] - _ROW0_TARGET, x[1] - _ROW1_TARGET]),
        # Row 0 is violated at the start (x0 = 1) and its target is feasible,
        # so the iterate moves past it into the inactive region; row 1 stays
        # violated at its target (1 > 0).
        constraint_values=np.array([x[0], x[1]]),
        constraint_grads=(
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
        ),
    )


def _run_loop(theta):
    events = []
    recorder = ALMHistoryRecorder(None)

    def record(event):
        events.append(event)
        recorder.record(event)

    settings = _settings(
        max_outer_iterations=3,
        max_subproblem_continuations=0,
        penalty_init=0.01,
        penalty_max=None,
        multiplier_max=None,
        trust_radius_init=0.5,
        multiplier_decay_damping=theta,
    )
    result = minimize_alm(
        np.array([1.0, 1.4]),
        ["row0", "row1"],
        cached_alm_evaluator(_loop_physics),
        settings,
        {"maxiter": 100, "maxcor": 10, "ftol": 1e-14, "gtol": 1e-10},
        on_outer_step=record,
    )
    return result, events, recorder


def _zero_phr_updates(events):
    """Events whose dual update leaves row 0 at undamped PHR value zero."""
    zero_updates = []
    for event in events:
        if event.dual_update is None:
            continue
        prev = np.asarray(event.measured.multipliers, dtype=float)
        signal = np.asarray(
            event.measured.routing_state.signal_state.preferred_dual_update_values,
            dtype=float,
        )
        undamped = np.maximum(0.0, prev + float(event.measured.penalty) * signal)
        if undamped[0] == 0.0:
            zero_updates.append((event, prev, undamped))
    return zero_updates


class AlmMultiplierDampingLoopTests(unittest.TestCase):
    def test_a_zero_phr_decrease_moves_half_way_through_minimize_alm(self):
        _damped_result, damped_events, damped_recorder = _run_loop(0.5)
        _undamped_result, undamped_events, undamped_recorder = _run_loop(None)

        damped_zero = _zero_phr_updates(damped_events)
        undamped_zero = _zero_phr_updates(undamped_events)
        self.assertTrue(damped_zero)
        self.assertTrue(undamped_zero)

        first_start = damped_events[0].start
        self.assertGreater(
            float(
                first_start.routing_state.signal_state.preferred_dual_update_values[0]
            ),
            0.0,
        )
        self.assertLess(
            float(
                damped_zero[0][0].measured.routing_state.signal_state
                .preferred_dual_update_values[0]
            ),
            0.0,
        )
        for _event, prev, _undamped in damped_zero:
            post = np.asarray(
                _event.dual_update.multipliers, dtype=float
            )
            # prev + 0.5 * (0 - prev) is exact in float64.
            self.assertEqual(float(post[0]), 0.5 * float(prev[0]))

        for _event, prev, undamped in undamped_zero:
            post = np.asarray(_event.dual_update.multipliers, dtype=float)
            self.assertEqual(float(post[0]), 0.0)

        # Row 1 stays active: every dual update leaves it at a positive
        # undamped PHR value.
        for event in damped_events + undamped_events:
            if event.dual_update is None:
                continue
            signal = np.asarray(
                event.measured.routing_state.signal_state.preferred_dual_update_values,
                dtype=float,
            )
            prev = np.asarray(event.measured.multipliers, dtype=float)
            undamped = np.maximum(
                0.0, prev + float(event.measured.penalty) * signal
            )
            self.assertGreater(float(undamped[1]), 0.0)

        # The history entries line up with the events and carry the same
        # pre- and post-update multipliers.
        for history, events in (
            (damped_recorder.history(), damped_events),
            (undamped_recorder.history(), undamped_events),
        ):
            self.assertEqual(len(history), len(events))
            for entry, event in zip(history, events):
                self.assertEqual(
                    entry["multipliers"],
                    [float(value) for value in event.measured.multipliers],
                )
                if event.dual_update is not None:
                    self.assertEqual(
                        entry["post_update_multipliers"],
                        [float(value) for value in event.dual_update.multipliers],
                    )


if __name__ == "__main__":
    unittest.main()
