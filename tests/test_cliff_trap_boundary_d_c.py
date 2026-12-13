"""Targeted tests for the training-free 04D audit."""

from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.cliff_trap_boundary_c_metrics import _greedy
from src.cliff_trap_boundary_d_c import _compare_csv, _joint_head_masks, _summarize_cells


class CliffTrap04DArchiveTests(unittest.TestCase):
    def test_split_vote_with_exact_fitted_tie_chooses_safe(self):
        q = np.zeros((10, 5, 2), dtype=np.float32)
        q[:5, 0, 1] = 1
        q[5:, 0, 1] = -1
        gap, policy, head_advances = _greedy(q, 0.)
        self.assertEqual(gap, 0.)
        self.assertEqual(policy[0], 0)
        self.assertEqual(head_advances.sum(), 5)
        self.assertEqual(np.count_nonzero(head_advances == policy[0]), 5)

    def test_coverage_and_wrong_and_covered_have_different_denominators(self):
        base = {
            "architecture": "dqn", "variant": "huber1", "p": .020, "N": 3200, "updates": 3000,
            "gap": .005, "policy_loss": .685798, "one_action_regret": .138383,
            "mean_head_abs_gap_error": .020, "max_empirical_backup_residual": .050,
            "max_empirical_score_residual": .040, "action": 1, "masked_action": 1, "oracle_wrong": True,
            "covered_unanimous": False, "wrong_unanimous": False,
        }
        first = {**base, "confidence": .9, "advance_votes": 9, "support_votes": 9,
                 "covered_ge9": True, "wrong_ge9": True}
        second = {**base, "confidence": .5, "advance_votes": 5, "support_votes": 5,
                  "covered_ge9": False, "wrong_ge9": False}
        (cell,), votes = _summarize_cells([first, second])
        self.assertEqual(cell["wrong_among_covered_ge9"], 1.)
        self.assertEqual(cell["wrong_and_covered_ge9"], .5)
        self.assertEqual(cell["coverage_ge9"], .5)
        self.assertIsNone(cell["wrong_among_covered_unanimous"])
        self.assertEqual(sum(row["count"] for row in votes if row["measure"] == "support_votes"), 2)

    def test_integer_mask_integral_matches_enumeration_excluding_both_ties(self):
        n, lower, upper = 8, Fraction(1, 5), Fraction(1, 2)
        for k in range(n + 1):
            expected = sum(
                lower < Fraction(sum(mask[:k]), sum(mask)) < upper
                for mask in product((0, 1), repeat=n) if sum(mask)
            )
            with self.subTest(k=k):
                self.assertEqual(_joint_head_masks(n, k, lower, upper), expected)

    def test_duplicate_checkpoint_cannot_replace_a_different_endpoint(self):
        with TemporaryDirectory() as directory:
            original, rebuilt = (Path(directory) / name for name in ("original.csv", "rebuilt.csv"))
            original.write_text("job_id,updates,gap\nfit,750,0.1\nfit,750,0.1\n", encoding="utf-8")
            rebuilt.write_text("job_id,updates,gap\nfit,750,0.1\nfit,3000,0.1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                _compare_csv(original, rebuilt, ("job_id", "updates"))


if __name__ == "__main__":
    unittest.main()
