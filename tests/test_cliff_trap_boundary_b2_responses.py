"""Focused tests for the exploratory 04B2 paired gap diagnostics."""

from __future__ import annotations

import unittest

import numpy as np

from src.cliff_trap_boundary_b2_responses import _paired_endpoints, paired_gap, summarize_pairs


def endpoint(gap: float, ideal: float, cutoff: float, block: int = 0) -> dict:
    return {
        "architecture": "dqn", "block": block, "data_seed": 100 + block,
        "replay_seed": 200 + block, "model_seed": 300 + block, "dataset_id": f"dataset-{block}",
        "job_id": f"controlled-{block}-{cutoff}", "updates": 3000,
        "arm": "controlled", "mask_design": "controlled", "huber_delta": cutoff,
        "fitted_gap": gap, "fitted_action": int(gap > 0), "masked_gap": ideal, "pooled_gap": ideal,
    }


class PairedResponseTests(unittest.TestCase):
    def test_response_follows_ideal_without_an_action_switch(self):
        before = endpoint(-.050, .001, 6.5)
        after = endpoint(-.052, -.001, 6.7)

        response = paired_gap(before, after, 1e-10)
        summary = summarize_pairs([response])

        self.assertAlmostEqual(response["fitted_change"], -.002)
        self.assertAlmostEqual(response["ideal_change"], -.002)
        self.assertAlmostEqual(response["response_error"], 0)
        self.assertAlmostEqual(response["before_signed_gap_error"], -.051)
        self.assertAlmostEqual(response["after_signed_gap_error"], -.051)
        self.assertAlmostEqual(response["endpoint_error_cancellation_fraction"], 1)
        self.assertTrue(response["same_fitted_action"])
        self.assertEqual(summary["down_when_same_action"], 1)
        self.assertEqual(summary["follows_nonzero_ideal_direction_when_same_action"], 1)

    def test_same_direction_is_distinct_from_correct_response_magnitude(self):
        first = endpoint(.020, .001, 6.5)
        second = endpoint(-.020, -.001, 6.7)

        response = paired_gap(first, second, 1e-10)

        self.assertTrue(response["advance_to_safe"])
        self.assertFalse(response["safe_to_advance"])
        self.assertTrue(response["follows_nonzero_ideal_direction"])
        self.assertAlmostEqual(response["response_error"], -.038)
        self.assertEqual(response["endpoint_error_cancellation"], 0)

    def test_fitted_gap_uses_exact_sign_and_bootstrap_resamples_pairs(self):
        near_zero = paired_gap(endpoint(-1e-12, 0, 6.5), endpoint(1e-12, 0, 6.7), 1e-10)
        other = paired_gap(endpoint(.002, 0, 6.5, 1), endpoint(-.002, 0, 6.7, 1), 1e-10)
        block_draws = np.array([[0, 0], [1, 1]])

        summary = summarize_pairs([near_zero, other], block_draws)

        self.assertTrue(near_zero["safe_to_advance"])
        self.assertIsNone(near_zero["follows_nonzero_ideal_direction"])
        self.assertAlmostEqual(summary["mean_fitted_change_ci95_low"], -.0039)
        self.assertAlmostEqual(summary["mean_fitted_change_ci95_high"], -.0001)
        self.assertEqual(summary["safe_to_advance"], 1)
        self.assertEqual(summary["advance_to_safe"], 1)

    def test_duplicate_pair_endpoint_is_rejected_before_subtracting(self):
        row = endpoint(.02, -.00001, 6.5)

        with self.assertRaisesRegex(ValueError, "duplicate response endpoint"):
            _paired_endpoints([row, {**row, "job_id": "other-id"}])


if __name__ == "__main__":
    unittest.main()
