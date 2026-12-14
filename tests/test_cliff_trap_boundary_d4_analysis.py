"""04D4 replay-only analysis checks."""

import unittest

import numpy as np

from src.cliff_trap_boundary_d4_analysis import _compare_baseline, _policy_score, fitted_case
from src.cliff_trap_boundary_d4_oracle import true_policy_oracles


class PairedReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracles, _ = true_policy_oracles()
        cls.support = np.ones(10, dtype=np.bool_)
        cls.ideal = np.zeros((10, 4, 2), dtype=np.float64)

    def test_fitted_exact_ties_and_ideal_tolerance_are_distinct(self):
        q = np.zeros((10, 5, 2), dtype=np.float32)
        tied = fitted_case(q, self.ideal, self.support, self.oracles[40])
        self.assertEqual(tied["policy"], "0000")
        self.assertTrue(tied["correct_start"])
        self.assertTrue(tied["unanimous"])
        self.assertEqual(tied["support_votes"], 10)
        q[:, 0, 1] = 5e-11
        ideal = self.ideal.copy()
        ideal[:, 0, 1] = 5e-11
        separated = fitted_case(q, ideal, self.support, self.oracles[40])
        self.assertEqual(separated["action"], "advance")
        self.assertEqual(separated["masked_ideal_action"], "safe")
        self.assertEqual(separated["gap"], float(q[:, 0, 1].mean(dtype=np.float32)))

    def test_mean_q_chooses_action_and_votes_measure_support(self):
        q = np.zeros((10, 5, 2), dtype=np.float32)
        q[:6, 0, 0] = 1
        q[6:, 0, 1] = 10
        result = fitted_case(q, self.ideal, self.support, self.oracles[10])
        self.assertEqual(result["action"], "advance")
        self.assertEqual(result["support_votes"], 4)
        self.assertFalse(result["unanimous"])
        self.assertEqual(result["policy"], "1000")
        self.assertTrue(result["correct_start"])
        self.assertGreater(result["whole_policy_loss"], 0)
        self.assertEqual(_policy_score("1111", self.oracles[10])["whole_policy_loss"], 0)
        self.assertAlmostEqual(_policy_score("1111", self.oracles[40])["whole_policy_loss"], .404355, places=6)

    def test_archival_signed_zero_does_not_count_as_bitwise_parity(self):
        checkpoints, window = [750, 1000, 3000], np.arange(2501, 3001)
        snapshots = np.zeros((1, 3, 10, 4, 2), dtype=np.float32)
        start = np.zeros((1, 500, 10, 2), dtype=np.float32)
        archived = {"updates": np.asarray([checkpoints]), "trace_updates": window[None],
                    "q_samples": snapshots, "target_q_samples": snapshots,
                    "online_start_q": start, "target_start_q": start}
        paired_q = np.zeros((2, 3, 10, 5, 2), dtype=np.float32)
        paired_start = np.zeros((2, 500, 10, 2), dtype=np.float32)
        traced = {"checkpoint_updates": np.asarray(checkpoints), "trace_updates": window,
                  "online_q": paired_q.copy(), "target_q": paired_q,
                  "online_start_q": paired_start, "target_start_q": paired_start}
        traced["online_q"][0, 1, 0, 0, 0] = -0.0
        rows = _compare_baseline(traced, archived, 0, checkpoints)
        self.assertEqual(len(rows), 8)
        mismatch, = [row for row in rows if not row["bitwise_equal"]]
        self.assertEqual(mismatch["window"], "step_1000")
        self.assertEqual(mismatch["signed_zero_differences"], 1)
        self.assertTrue(mismatch["numerically_equal"])


if __name__ == "__main__":
    unittest.main()
