"""Check the solved-table probability calculation and its verified switches."""

import unittest

import numpy as np

from src.cliff_trap_boundary_c_theory import (
    _enumeration_check,
    _interval_mass,
    _population_gaps,
    _verify_decision_lattice,
    one_head_conditions,
)


class BoundaryCTheoryTests(unittest.TestCase):
    def test_conditional_probability_excludes_unsupported_actions(self):
        n = 4
        log_factorials = np.r_[0., np.log(np.arange(1, n + 1)).cumsum()]
        support = (1 - .5 ** 4) * .5 ** 7
        no_events = one_head_conditions(n, 0, log_factorials)
        all_events = one_head_conditions(n, 4, log_factorials)
        for loss in ("huber_1", "huber_20", "mse"):
            self.assertAlmostEqual(no_events[f"{loss}_advance"], support)
            self.assertEqual(no_events[f"{loss}_safe"], 0.)
            self.assertAlmostEqual(all_events[f"{loss}_safe"], support)
            self.assertEqual(all_events[f"{loss}_advance"], 0.)
        self.assertEqual(no_events["joint_mse_safe_huber_1_advance"], 0.)
        self.assertEqual(all_events["joint_mse_safe_huber_1_advance"], 0.)

    def test_integer_intervals_are_strict_and_clip_outside_support(self):
        masses = np.array([.125, .375, .375, .125])
        np.testing.assert_array_equal(
            _interval_mass(masses, np.array([-5, 1, 2, 4]), np.array([-1, 2, 5, 6])),
            [0., .75, .50, 0.],
        )

    def test_analytic_thresholds_and_population_changes(self):
        lattice = _verify_decision_lattice(3200)
        self.assertAlmostEqual(lattice["mse"]["probability_switch"], .0090943838, places=9)
        self.assertAlmostEqual(lattice["huber_1"]["probability_switch"], .1186296934, places=9)
        self.assertEqual(lattice["huber_20"], lattice["mse"])
        rows = {row["loss"]: row for row in _population_gaps()}
        self.assertAlmostEqual(rows["huber_1"]["p020_minus_p005"], -.0035551149)
        self.assertAlmostEqual(rows["mse"]["p020_minus_p005"], -.1520864523)
        self.assertEqual(rows["huber_20"]["p020_minus_p005"], rows["mse"]["p020_minus_p005"])

    def test_closed_form_matches_independent_hazard_mask_enumeration(self):
        checks = _enumeration_check()
        self.assertEqual(checks["conditional_cases"], 27)
        self.assertLess(checks["maximum_absolute_error"], 1e-12)
        self.assertGreaterEqual(checks["actual_size_conditional_cases"], 12)
        self.assertLess(checks["actual_size_maximum_absolute_error"], 1e-10)
