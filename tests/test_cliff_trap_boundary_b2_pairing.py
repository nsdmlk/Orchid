"""Checks for 04B2's training-free pairing comparisons."""

import unittest

import numpy as np

from src.cliff_trap_boundary_b2_pairing import (
    cross_mismatch_counts,
    ordered_grid,
    permutation_test,
    summarize_predictions,
)


class PairingAuditTests(unittest.TestCase):
    def test_profile_pairing_preserves_cutoff_order_and_lower_tail_ties(self):
        actions = np.array([[0, 1], [1, 0]])
        mismatch = cross_mismatch_counts(actions, actions)
        np.testing.assert_array_equal(mismatch, [[0, 2], [2, 0]])
        result = permutation_test(mismatch, 2, seed=1234, resamples=100)
        self.assertEqual(result["diagonal_error"], 0.0)
        self.assertEqual(result["off_diagonal_minus_diagonal"], 1.0)
        self.assertEqual(result["permuted_less"], 0)
        self.assertGreater(result["permuted_equal"], 0)
        self.assertEqual(result["lower_tail_p_value"], (1 + result["permuted_equal"]) / 101)

    def test_all_safe_has_zero_gain_under_every_reassignment(self):
        masks = np.array([[0, 1, 1], [1, 1, 1], [0, 0, 0]])
        fitted = np.zeros_like(masks)
        result = permutation_test(cross_mismatch_counts(fitted, masks), 3, seed=3, resamples=100)
        self.assertEqual(result["diagonal_error"], 5 / 9)
        self.assertEqual(result["off_diagonal_minus_diagonal"], 0)
        self.assertEqual(result["permuted_equal"], 100)
        self.assertEqual(result["lower_tail_p_value"], 1)

    def test_scores_measure_direction_and_give_positive_credit_for_fewer_misses(self):
        actions = np.array([
            [0, 1, 0, 1, 0, 1],
            [0, 1, 0, 0, 0, 1],
            [1, 1, 0, 1, 0, 1],
            [1, 0, 1, 0, 0, 1],
        ])
        result = summarize_predictions(actions)
        self.assertEqual(result["masked_wins_over_pooled"], 3)
        self.assertEqual(result["masked_losses_to_pooled"], 1)
        self.assertEqual(result["pooled_minus_masked"], 0.5)
        self.assertEqual(result["pooled_advance_fitted_safe"], 2)
        self.assertEqual(result["pooled_safe_fitted_advance"], 1)
        self.assertEqual(result["masked_advance_pooled_safe"], 1)
        self.assertEqual(result["masked_safe_pooled_advance"], 3)
        self.assertEqual(result["always_safe_misses"], 2)
        self.assertEqual(result["always_advance_misses"], 2)

    def test_duplicate_block_cutoff_is_rejected(self):
        row = {"architecture": "dqn", "block": 0, "huber_delta": 5.0}
        with self.assertRaisesRegex(ValueError, "duplicate primary block/cutoff"):
            ordered_grid([{**row, "job_id": "one"}, {**row, "job_id": "two"}], "dqn")
