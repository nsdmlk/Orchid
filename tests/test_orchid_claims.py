"""Synthetic edge cases for the offline evidence checker."""

import unittest

import numpy as np

from scripts.check_orchid_evidence import action_support, coverage, endpoint, indexed, paired, policies


class ClaimEvidenceTests(unittest.TestCase):
    def test_float32_ties_and_chosen_action_support(self):
        q = np.zeros((10, 2), dtype=np.float32)
        q[0, 1] = 10
        q[1:8, 0] = 1
        action, votes, gap = action_support(q)
        self.assertEqual((action, votes), (1, 1))
        self.assertEqual(gap.dtype, np.float32)
        action, votes, gap = action_support(np.zeros_like(q))
        self.assertEqual((action, votes, gap), (0, 10, 0))

    def test_empty_conditional_denominator_and_policy_regret(self):
        q = np.zeros((10, 4, 2), dtype=np.float32)
        q[:5, :, 1] = 1
        q[5:, :, 0] = .5
        result = endpoint(q, policies(.02))
        self.assertTrue(result["wrong"])
        self.assertGreater(result["loss"], result["regret"])
        numbers = coverage([result])
        self.assertEqual(numbers["10"]["joint_error"], 0)
        self.assertIsNone(numbers["10"]["conditional_error"])

    def test_paired_unanimity_uses_one_block_per_observation(self):
        result = paired([True, False, True, False], [False, False, True, True],
                        {"bootstrap_seed": 57, "bootstrap_replicates": 100})
        self.assertEqual([result[name] for name in ("both", "left_only", "right_only", "neither")], [1, 1, 1, 1])
        self.assertEqual(result["difference"], 0)
        self.assertEqual(result["exact_mcnemar"], 1)
        with self.assertRaisesRegex(ValueError, "incomplete pair"):
            paired([True], [], {})

    def test_duplicate_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            indexed([{"request": "a"}, {"request": "a"}], "request")
