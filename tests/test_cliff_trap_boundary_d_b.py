"""Focused tests for the 04D observed-grid diagnostics."""

import unittest

from src.cliff_trap_boundary_d_b import _gap_spread, leave_one_block_out


class BoundaryAuditTests(unittest.TestCase):
    def test_influence_resamples_independent_complete_pairs(self):
        rows = [{"block": 5, "change": 1.}, {"block": 7, "change": -1.}, {"block": 9, "change": 6.}]
        influence = leave_one_block_out(rows, "change")
        self.assertEqual([row["omitted_block"] for row in influence], [5, 7, 9])
        self.assertEqual([row["mean_without_block"] for row in influence], [2.5, 3.5, 0.])
        self.assertEqual([row["influence_on_mean"] for row in influence], [-.5, -1.5, 2.])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            leave_one_block_out(rows + rows[:1], "change")
        with self.assertRaisesRegex(ValueError, "at least two"):
            leave_one_block_out(rows[:1], "change")

    def test_absolute_gap_error_separates_signed_cancellation(self):
        rows = [{"fitted_gap": gap, "fitted_action": int(gap > 0), "pooled_gap": .0,
                 "pooled_action": 0, "masked_gap": .25, "masked_action": 1} for gap in [-.5, .5]]
        spread = _gap_spread(rows)
        self.assertEqual(spread["blocks"], 2)
        self.assertEqual(spread["fitted_advances"], 1)
        self.assertEqual(spread["pooled_fitting_signed_error_mean"], 0.)
        self.assertEqual(spread["pooled_fitting_absolute_error_mean"], .5)
        self.assertEqual(spread["masked_fitting_signed_error_mean"], -.25)
        self.assertEqual(spread["masked_fitting_absolute_error_mean"], .5)


if __name__ == "__main__":
    unittest.main()
