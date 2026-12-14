from pathlib import Path
import unittest

import numpy as np

from src.cliff_trap_boundary_b_design import (
    head_probabilities,
    ideal_q,
    mean_start_switch,
    run_design_checks,
    start_gaps,
)
from src.cliff_trap_boundary_numeric import solve_backup


class CliffTrapBoundaryBDesignTests(unittest.TestCase):
    def test_fast_q_matches_independent_numeric_backup(self):
        probabilities = np.array([[0.0, 0.0075, 0.0091], [0.02, 0.5, 1.0]])
        for cutoff in (None, 1.0, 6.5, 6.7, 20.0):
            with self.subTest(cutoff=cutoff):
                q = ideal_q(probabilities, cutoff)
                self.assertEqual(q.shape, (2, 3, 5, 2))
                for index in np.ndindex(probabilities.shape):
                    np.testing.assert_allclose(
                        q[index], solve_backup(probabilities[index], cutoff).q, atol=3e-10, rtol=0,
                    )
                np.testing.assert_allclose(
                    start_gaps(probabilities, cutoff), q[..., 0, 1] - q[..., 0, 0],
                    atol=2e-15, rtol=0,
                )

    def test_missing_head_is_never_treated_as_zero_probability(self):
        rates = head_probabilities(np.array([0, 0, 2]), np.array([0, 4, 4]))
        np.testing.assert_array_equal(rates, [np.nan, 0.0, 0.5])
        self.assertTrue(np.isnan(ideal_q(rates, 1.0)[0, :4]).all())
        self.assertTrue(np.isnan(mean_start_switch(rates)))
        for events, visits in (([1], [0]), ([-1], [2]), ([0], [-1]), ([0.5], [2])):
            with self.subTest(events=events, visits=visits), self.assertRaises(ValueError):
                head_probabilities(events, visits)

    def test_switches_zero_the_batched_mean_and_leave_no_crossing_undefined(self):
        rates = np.array([[0.02, 0.02], [0.017, 0.024], [0.0, 0.0]])
        switches = mean_start_switch(rates)
        self.assertAlmostEqual(switches[0], 6.5952471206, places=8)
        self.assertTrue(np.isnan(switches[2]))
        for row, switch in zip(rates[:2], switches[:2]):
            self.assertGreater(start_gaps(row, switch - 1e-6).mean(), 0.0)
            self.assertLess(start_gaps(row, switch + 1e-6).mean(), 0.0)
            self.assertAlmostEqual(start_gaps(row, switch).mean(), 0.0, places=10)

    def test_design_checks_recover_archived_and_independent_mask_results(self):
        archive = Path(__file__).resolve().parents[1] / "results/fixed_replay/cliff_trap_v1"
        checked = run_design_checks(archive)
        self.assertAlmostEqual(checked["archived_constructed"]["masked_switch"], 5.44117, places=4)
        self.assertEqual(checked["natural_mse_summary"], {
            "datasets": 20, "pooled_defined": 20, "masked_defined": 20,
            "pooled_matches": 17, "masked_matches": 19,
        })
        simulation = checked["mask_simulation"]
        self.assertEqual(simulation["defined_switches"], 100_000)
        self.assertEqual(simulation["zero_exposure_heads"], 0)
        self.assertAlmostEqual(simulation["switch_quantiles"]["0.5"], 5.86, delta=0.02)
        self.assertAlmostEqual(simulation["target_interval_fraction_all"], 0.05, delta=0.003)


if __name__ == "__main__":
    unittest.main()
