import unittest

import numpy as np

from src.envs.tabular_mdps import make_cliff_trap
from src.fixed_replay_eval import evaluate_policy, verify_policy_loss


class FixedReplayEvaluationTest(unittest.TestCase):
    def test_same_greedy_policy_is_scored_against_each_true_game(self):
        q_samples = np.zeros((10, 5, 2))
        q_samples[:, :4, 1] = 1.0
        for probability, correct in ((0.005, True), (0.02, False)):
            with self.subTest(probability=probability):
                mdp = make_cliff_trap(catastrophe_prob=probability, loss_distribution="constant")
                metrics, audit = evaluate_policy(q_samples, mdp)
                self.assertEqual(metrics["start_action"], 1)
                self.assertEqual(metrics["start_advance_votes"], 10)
                self.assertEqual(metrics["start_confidence"], 1.0)
                self.assertEqual(metrics["start_correct"], correct)
                self.assertEqual(metrics["policy_value_loss"] > 0.0, not correct)
                verify_policy_loss(mdp, audit["chosen_actions"], metrics["policy_value_loss"])

    def test_policy_loss_accounts_for_a_later_greedy_error(self):
        mdp = make_cliff_trap(catastrophe_prob=0.005, loss_distribution="constant")
        q_samples = np.zeros((10, 5, 2))
        q_samples[:, [0, 2, 3], 1] = 1.0
        metrics, audit = evaluate_policy(q_samples, mdp)
        self.assertTrue(metrics["start_correct"])
        self.assertAlmostEqual(metrics["start_action_regret"], 0.0)
        self.assertGreater(metrics["policy_value_loss"], 0.0)
        self.assertAlmostEqual(metrics["greedy_start_value"], 0.95 * 0.2 / (1 - 0.95 ** 2))
        verify_policy_loss(mdp, audit["chosen_actions"], metrics["policy_value_loss"])

    def test_vote_fraction_follows_the_action_with_the_highest_mean_q(self):
        mdp = make_cliff_trap(loss_distribution="constant")
        q_samples = np.zeros((10, 5, 2))
        q_samples[:3, 0, 0] = 3.0
        q_samples[3:, 0, 1] = 1.0
        metrics, audit = evaluate_policy(q_samples, mdp)
        self.assertEqual(metrics["start_action"], 0)
        self.assertEqual(metrics["start_safe_votes"], 3)
        self.assertEqual(metrics["start_advance_votes"], 7)
        self.assertEqual(metrics["start_confidence"], 0.3)
        np.testing.assert_array_equal(audit["q_samples"], q_samples)


if __name__ == "__main__":
    unittest.main()
