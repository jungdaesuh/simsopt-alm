"""``trust_radius_max`` caps every trust-radius growth and validates its floor.

Growth without a maximum must multiply exactly as the solver did before the
field existed; a maximum is a ceiling only, so a radius already above it is
left where the growth rule puts it. The 0.2.0 pickle literals below pin the
saved format: their instances lack the two new attributes, so lookups fall
back to the dataclass defaults.
"""

import dataclasses
import pickle
import unittest

import numpy as np

from simsopt_alm import (
    ALMSettings,
    augmented_inequality_objective,
    minimize_alm,
)

_PICKLE_0_2_0_DEFAULT = b'\x80\x04\x95\t\x02\x00\x00\x00\x00\x00\x00\x8c\x0bsimsopt_alm\x94\x8c\x0bALMSettings\x94\x93\x94)\x81\x94}\x94(\x8c\x14max_outer_iterations\x94K\n\x8c\x1cmax_subproblem_continuations\x94K\x14\x8c\x0cpenalty_init\x94G?\xf0\x00\x00\x00\x00\x00\x00\x8c\rpenalty_scale\x94G@$\x00\x00\x00\x00\x00\x00\x8c\x0bpenalty_max\x94GA\x97\xd7\x84\x00\x00\x00\x00\x8c\x0ffeasibility_tol\x94G>\xb0\xc6\xf7\xa0\xb5\xed\x8d\x8c\x10stationarity_tol\x94G>\xb0\xc6\xf7\xa0\xb5\xed\x8d\x8c\x11trust_radius_init\x94N\x8c\x10trust_radius_min\x94G?\x1a6\xe2\xeb\x1cC-\x8c\x13trust_radius_shrink\x94G?\xe0\x00\x00\x00\x00\x00\x00\x8c\x11trust_radius_grow\x94G?\xf8\x00\x00\x00\x00\x00\x00\x8c\x12max_inner_attempts\x94K\x04\x8c\x1crelaxed_feasibility_gate_cap\x94G?\x84z\xe1G\xae\x14{\x8c\x0emultiplier_max\x94GA.\x84\x80\x00\x00\x00\x00\x8c\x13history_max_entries\x94M\x00\x02\x8c\x1bcontinue_on_signal_mismatch\x94\x89\x8c\x1fpenalty_sufficient_decrease_tau\x94G?\xe0\x00\x00\x00\x00\x00\x00ub.'
_PICKLE_0_2_0_CUSTOM = b'\x80\x04\x95\x11\x02\x00\x00\x00\x00\x00\x00\x8c\x0bsimsopt_alm\x94\x8c\x0bALMSettings\x94\x93\x94)\x81\x94}\x94(\x8c\x14max_outer_iterations\x94K\n\x8c\x1cmax_subproblem_continuations\x94K\x14\x8c\x0cpenalty_init\x94G@\x00\x00\x00\x00\x00\x00\x00\x8c\rpenalty_scale\x94G@$\x00\x00\x00\x00\x00\x00\x8c\x0bpenalty_max\x94GA\x97\xd7\x84\x00\x00\x00\x00\x8c\x0ffeasibility_tol\x94G>\xb0\xc6\xf7\xa0\xb5\xed\x8d\x8c\x10stationarity_tol\x94G>\xb0\xc6\xf7\xa0\xb5\xed\x8d\x8c\x11trust_radius_init\x94G?\xa9\x99\x99\x99\x99\x99\x9a\x8c\x10trust_radius_min\x94G?\x1a6\xe2\xeb\x1cC-\x8c\x13trust_radius_shrink\x94G?\xe0\x00\x00\x00\x00\x00\x00\x8c\x11trust_radius_grow\x94G?\xf8\x00\x00\x00\x00\x00\x00\x8c\x12max_inner_attempts\x94K\x04\x8c\x1crelaxed_feasibility_gate_cap\x94G?\x84z\xe1G\xae\x14{\x8c\x0emultiplier_max\x94GA.\x84\x80\x00\x00\x00\x00\x8c\x13history_max_entries\x94M\x00\x02\x8c\x1bcontinue_on_signal_mismatch\x94\x89\x8c\x1fpenalty_sufficient_decrease_tau\x94G?\xe0\x00\x00\x00\x00\x00\x00ub.'

_FIELD_ORDER_0_2_0 = (
    "max_outer_iterations",
    "max_subproblem_continuations",
    "penalty_init",
    "penalty_scale",
    "penalty_max",
    "feasibility_tol",
    "stationarity_tol",
    "trust_radius_init",
    "trust_radius_min",
    "trust_radius_shrink",
    "trust_radius_grow",
    "max_inner_attempts",
    "relaxed_feasibility_gate_cap",
    "multiplier_max",
    "history_max_entries",
    "continue_on_signal_mismatch",
    "penalty_sufficient_decrease_tau",
)


class AlmTrustRadiusMaxConstructionTests(unittest.TestCase):
    def test_maximum_below_minimum_or_initial_radius_is_rejected(self):
        for kwargs, values in (
            (
                {"trust_radius_min": 1e-2, "trust_radius_max": 1e-3},
                ("0.001", "0.01", "None"),
            ),
            (
                {"trust_radius_init": 2.0, "trust_radius_max": 1.0},
                ("1.0", "0.0001", "2.0"),
            ),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError) as caught:
                    ALMSettings(**kwargs)
                message = str(caught.exception)
                for value in values:
                    self.assertIn(value, message)

    def test_maximum_equal_to_the_floor_is_accepted(self):
        settings = ALMSettings(
            trust_radius_min=0.25,
            trust_radius_init=0.5,
            trust_radius_max=0.5,
        )
        self.assertEqual(settings.trust_radius_max, 0.5)

    def test_maximum_rejects_nonpositive_nonfinite_boolean_and_text(self):
        for bad in (
            0.0,
            -1.0,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            np.bool_(False),
            "1.0",
        ):
            with self.subTest(value=bad):
                with self.assertRaises(ValueError):
                    ALMSettings(trust_radius_max=bad)

    def test_maximum_without_initial_radius_constructs(self):
        settings = ALMSettings(trust_radius_init=None, trust_radius_max=0.5)
        self.assertEqual(settings.trust_radius_max, 0.5)

    def test_new_fields_default_to_none_and_asdict_rebuilds(self):
        settings = ALMSettings()
        self.assertIsNone(settings.trust_radius_max)
        self.assertIsNone(settings.multiplier_decay_damping)
        self.assertEqual(settings, ALMSettings(**dataclasses.asdict(settings)))

    def test_0_2_0_pickles_load_with_the_new_fields_at_their_defaults(self):
        default = pickle.loads(_PICKLE_0_2_0_DEFAULT)
        custom = pickle.loads(_PICKLE_0_2_0_CUSTOM)
        self.assertEqual(default, ALMSettings())
        self.assertEqual(custom, ALMSettings(trust_radius_init=0.05, penalty_init=2.0))
        for settings in (default, custom):
            self.assertIsNone(settings.trust_radius_max)
            self.assertIsNone(settings.multiplier_decay_damping)

    def test_field_order_keeps_the_0_2_0_fields_and_appends_the_new_ones(self):
        names = tuple(field.name for field in dataclasses.fields(ALMSettings))
        self.assertEqual(names[:-2], _FIELD_ORDER_0_2_0)
        self.assertEqual(
            names[-2:], ("trust_radius_max", "multiplier_decay_damping")
        )


class AlmTrustRadiusMaxGrowthTests(unittest.TestCase):
    def test_growth_is_capped(self):
        settings = ALMSettings(trust_radius_init=1.0, trust_radius_max=1.2)
        self.assertEqual(settings.grown_trust_radius(1.0), 1.2)
        self.assertEqual(settings.grown_trust_radius(0.5), 0.75)
        self.assertEqual(ALMSettings().grown_trust_radius(1.0), 1.5)

    def test_uncapped_growth_equals_the_plain_product_bitwise(self):
        rng = np.random.default_rng(12345)
        radii = 10.0 ** rng.uniform(-8.0, 3.0, size=1000)
        grows = rng.uniform(np.nextafter(1.0, 2.0), 4.0, size=20)
        for grow in grows:
            settings = ALMSettings(trust_radius_grow=float(grow))
            for radius in radii:
                with self.subTest(radius=radius, grow=grow):
                    self.assertEqual(
                        settings.grown_trust_radius(float(radius)),
                        float(radius) * float(grow),
                    )

    def test_capped_growth_never_exceeds_the_cap_and_equals_the_minimum(self):
        rng = np.random.default_rng(12345)
        radii = 10.0 ** rng.uniform(-8.0, 3.0, size=1000)
        grows = rng.uniform(np.nextafter(1.0, 2.0), 4.0, size=1000)
        caps = 1e-4 * 10.0 ** rng.uniform(0.0, 7.0, size=1000)
        for radius, grow, cap in zip(radii, grows, caps):
            settings = ALMSettings(
                trust_radius_grow=float(grow), trust_radius_max=float(cap)
            )
            with self.subTest(radius=radius, grow=grow, cap=cap):
                grown = settings.grown_trust_radius(float(radius))
                self.assertLessEqual(grown, float(cap))
                self.assertEqual(grown, min(float(radius) * float(grow), float(cap)))

    def test_cross_check_accepts_exactly_the_valid_caps(self):
        rng = np.random.default_rng(12345)
        minima = 1e-4 * 10.0 ** rng.uniform(0.0, 4.0, size=1000)
        inits = 1e-4 * 10.0 ** rng.uniform(0.0, 4.0, size=1000)
        caps = 1e-4 * 10.0 ** rng.uniform(0.0, 7.0, size=1000)
        init_is_none = rng.random(1000) < 0.5
        for minimum, init, cap, use_none in zip(minima, inits, caps, init_is_none):
            init_value = None if use_none else float(init)
            floor = max(float(minimum), init_value or float(minimum))
            accepted = float(cap) >= floor
            kwargs = {
                "trust_radius_min": float(minimum),
                "trust_radius_init": init_value,
                "trust_radius_max": float(cap),
            }
            with self.subTest(kwargs=kwargs, accepted=accepted):
                if accepted:
                    self.assertEqual(ALMSettings(**kwargs).trust_radius_max, float(cap))
                else:
                    with self.assertRaises(ValueError):
                        ALMSettings(**kwargs)

    def test_resume_rejects_trust_radius_exceeding_max_or_mismatched_presence(self):
        class _Stop(Exception):
            pass

        boundaries = []
        seen = []

        def obj(x, lam, penalty):
            seen.append(x.copy())
            return augmented_inequality_objective(
                float(x @ x), 2.0 * x, [-1.0], [[0.0, 0.0]], lam, penalty
            )

        def on_boundary(boundary):
            boundaries.append(boundary)
            raise _Stop()

        with self.assertRaises(_Stop):
            minimize_alm(
                np.array([30.0, 30.0]),
                ["inactive"],
                obj,
                ALMSettings(
                    max_outer_iterations=3,
                    max_subproblem_continuations=0,
                    trust_radius_init=6.0,
                    trust_radius_max=12.0,
                ),
                {"maxiter": 1},
                dof_scale=np.ones(2),
                on_outer_boundary=on_boundary,
            )
        saved = boundaries[0]
        self.assertEqual(saved.state.trust_radius, 9.0)

        # Resuming with a tighter trust_radius_max=4.0 must fail before any eval.
        seen.clear()
        with self.assertRaisesRegex(ValueError, "trust_radius_max"):
            minimize_alm(
                saved.state.x,
                ["inactive"],
                obj,
                ALMSettings(
                    max_outer_iterations=3,
                    max_subproblem_continuations=0,
                    trust_radius_init=1.0,
                    trust_radius_max=4.0,
                ),
                {"maxiter": 1},
                dof_scale=np.ones(2),
                resume_from=saved,
            )
        self.assertEqual(seen, [])

        # Resuming with trust_radius_init=None when boundary carries a radius must fail.
        with self.assertRaisesRegex(ValueError, "trust_radius_init is None"):
            minimize_alm(
                saved.state.x,
                ["inactive"],
                obj,
                ALMSettings(max_outer_iterations=3, trust_radius_init=None),
                {"maxiter": 1},
                resume_from=saved,
            )
        self.assertEqual(seen, [])

        # Resuming with a boundary whose trust_radius is None under active trust box must fail.
        null_radius_boundary = dataclasses.replace(
            saved, state=dataclasses.replace(saved.state, trust_radius=None)
        )
        with self.assertRaisesRegex(ValueError, "must be provided"):
            minimize_alm(
                saved.state.x,
                ["inactive"],
                obj,
                ALMSettings(
                    max_outer_iterations=3,
                    trust_radius_init=1.0,
                    trust_radius_max=4.0,
                ),
                {"maxiter": 1},
                dof_scale=np.ones(2),
                resume_from=null_radius_boundary,
            )
        self.assertEqual(seen, [])


if __name__ == "__main__":
    unittest.main()
