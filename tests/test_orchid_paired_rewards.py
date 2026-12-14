import unittest

import numpy as np

from scripts.check_orchid_paired_rewards import bitwise, event_loss_error, policy_values


class PairedRewardChecks(unittest.TestCase):
    def test_loss_difference_uses_all_active_entries_and_accepts_empty_batch(self):
        losses = np.array([[1.375, 8.875], [2.0, 2.0], [0.0, 0.0]])
        active, events = np.array([8, 4, 0]), np.array([2, 0, 0])
        report = event_loss_error(losses, active, events)
        self.assertLess(report["maximum_deviation"], 1e-7)
        losses[0, 1] += .01
        with self.assertRaisesRegex(ValueError, "forward-error bound"):
            event_loss_error(losses, active, events)

    def test_common_policy_values_use_same_transition_matrix(self):
        low, high, average = (policy_values(cost) for cost in (10, 40, 25))
        self.assertEqual(len(average), 16)
        for policy in average:
            np.testing.assert_allclose(average[policy], (low[policy] + high[policy]) / 2, atol=1e-12, rtol=0)
        self.assertGreater(low["1111"][0], low["0000"][0])
        self.assertLess(high["1111"][0], high["0000"][0])
        self.assertLess(average["1111"][0], average["0000"][0])

    def test_bitwise_equality_distinguishes_signed_zeros(self):
        zeros = np.array([0.0], dtype=np.float32)
        self.assertTrue(np.array_equal(zeros, -zeros))
        self.assertFalse(bitwise(zeros, -zeros))
