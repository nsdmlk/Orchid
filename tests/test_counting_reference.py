from itertools import product
from pathlib import Path
import unittest

import numpy as np

from scripts.run_cliff_trap_counting_reference import compare_archive
from src.counting_reference import CliffTrapMechanics, predict, score, start_switch
from src.counting_reference_fixed import load_fixed
from src.counting_reference_online import load_online
from src.oracle import solve_mdp_value_iteration


def _linear_policy_value(actions, probability, mechanics):
    """Build the active-state Bellman system directly for a fixed policy."""
    states = mechanics.corridor_length
    system = np.eye(states)
    rewards = np.zeros(states)
    for state, action in enumerate(actions):
        if action == 0:
            system[state, 0] -= mechanics.gamma
            rewards[state] = mechanics.safe_reward
        elif state < states - 1:
            system[state, state + 1] -= mechanics.gamma
        else:
            system[state, 0] -= mechanics.gamma * (1 - probability)
            rewards[state] = (
                (1 - probability) * mechanics.success_reward
                - probability * mechanics.catastrophe_mean
            )
    return np.linalg.solve(system, rewards)[0]


class CountingReferenceTests(unittest.TestCase):
    def test_zero_exposures_abstain_and_zero_events_after_exposure_estimate_zero(self):
        mechanics = CliffTrapMechanics()
        unobserved = predict(0, 0, mechanics)
        self.assertTrue(unobserved.abstained)
        self.assertIsNone(unobserved.p_hat)
        self.assertIsNone(unobserved.start_action)
        self.assertIsNone(score(unobserved, 0.02, mechanics))

        observed = predict(0, 200, mechanics)
        self.assertFalse(observed.abstained)
        self.assertEqual(observed.p_hat, 0.0)
        self.assertEqual(observed.policy, (1, 1, 1, 1))

    def test_invalid_counts_are_rejected(self):
        for k, N in ((1, 0), (2, 1), (0, -1), (-1, 2), (1.0, 2), (True, 2)):
            with self.subTest(k=k, N=N), self.assertRaises(ValueError):
                predict(k, N, CliffTrapMechanics())

    def test_closed_form_boundary_and_both_sides_match_the_exact_solver(self):
        mechanics = CliffTrapMechanics()
        self.assertAlmostEqual(start_switch(mechanics), 0.009094383784571813, places=14)
        for count, expected in ((90, 1), (92, 0)):
            prediction = predict(count, 10_000, mechanics)
            with self.subTest(probability=prediction.p_hat):
                self.assertEqual(prediction.start_action, expected)
                start_values = [
                    _linear_policy_value((action,) * 4, prediction.p_hat, mechanics)
                    for action in (0, 1)
                ]
                self.assertEqual(np.argmax(start_values), expected)
                game = mechanics.make_game(prediction.p_hat)
                oracle = solve_mdp_value_iteration(game.P, game.R_mean, game.gamma, game.terminal_mask)
                np.testing.assert_array_equal(oracle.opt_action_mask[0], np.arange(2) == expected)

    def test_start_ties_choose_safe_and_both_choices_score_as_correct(self):
        mechanics = CliffTrapMechanics(
            corridor_length=1, gamma=0.5, safe_reward=1.0, success_reward=3.0, catastrophe_mean=2.0
        )
        self.assertAlmostEqual(start_switch(mechanics), 1 / 3)
        self.assertEqual(predict(1, 3, mechanics).start_action, 0)
        # A positive advance advantage inside the numerical tolerance still picks safe.
        self.assertEqual(predict(999_999_999, 3_000_000_000, mechanics).start_action, 0)
        strictly_advancing = predict(999_999, 3_000_000, mechanics)
        self.assertEqual(strictly_advancing.start_action, 1)
        self.assertTrue(score(strictly_advancing, 1 / 3, mechanics).start_correct)
        self.assertTrue(score(predict(1, 3, mechanics), 1 / 3, mechanics).start_correct)

    def test_scoring_at_a_different_probability_keeps_the_policy_fixed(self):
        mechanics = CliffTrapMechanics()
        prediction = predict(8, 800, mechanics)
        self.assertEqual(prediction.p_hat, 0.01)
        # Later states still favor advancing in the estimated game.
        self.assertEqual(prediction.policy, (0, 1, 1, 1))

        low = score(prediction, 0.005, mechanics)
        high = score(prediction, 0.02, mechanics)
        self.assertEqual(prediction, predict(8, 800, mechanics))
        self.assertFalse(low.start_correct)
        self.assertTrue(high.start_correct)
        self.assertAlmostEqual(low.policy_start_value, high.policy_start_value)
        self.assertGreater(low.policy_value_loss, low.start_action_regret)
        self.assertAlmostEqual(high.policy_value_loss, 0.0)

    def test_policy_loss_matches_an_independent_linear_solve(self):
        mechanics = CliffTrapMechanics()
        prediction = predict(0, 200, mechanics)
        result = score(prediction, 0.02, mechanics)
        optimal = max(
            _linear_policy_value(actions, 0.02, mechanics)
            for actions in product((0, 1), repeat=mechanics.corridor_length)
        )
        chosen = _linear_policy_value(prediction.policy, 0.02, mechanics)
        self.assertAlmostEqual(result.policy_start_value, chosen, places=12)
        self.assertAlmostEqual(result.policy_value_loss, optimal - chosen, places=12)
        self.assertGreater(result.policy_value_loss, result.start_action_regret)


class CountingArchiveTests(unittest.TestCase):
    results = Path(__file__).resolve().parents[1] / "results"

    def test_online_pilot_collapses_weightings_and_matches_final_counts(self):
        archive = load_online(self.results / "cliff_trap_pilot")
        predictions, scores, comparisons = compare_archive(archive)
        self.assertEqual((len(predictions), len(scores), len(comparisons)), (144, 144, 144))
        final = [row for row in scores if row["is_final"]]
        covered = [row for row in final if not row["abstained"]]
        self.assertEqual((len(final), len(covered)), (48, 40))
        self.assertEqual(sum(row["reference_start_correct"] for row in covered), 39)

    def test_fixed_replay_keeps_one_prediction_per_dataset_and_scores_both_constructed_games(self):
        archive = load_fixed(self.results / "fixed_replay" / "cliff_trap_v1")
        predictions, scores, comparisons = compare_archive(archive)
        self.assertEqual((len(predictions), len(scores), len(comparisons)), (24, 28, 84))
        natural = [row for row in scores if row["arm"] == "natural"]
        self.assertEqual(len({row["history_id"] for row in natural}), 20)
        self.assertEqual(sum(row["reference_start_correct"] for row in natural), 16)
        constructed = [row for row in comparisons if row["arm"] == "constructed" and row["k"] == 8]
        self.assertEqual(len(constructed), 6)
        self.assertEqual({row["reference_policy"] for row in constructed}, {"[0, 1, 1, 1]"})
        self.assertEqual({row["learner_start_action"] for row in constructed}, {1})
        self.assertEqual(
            {(row["evaluation_probability"], row["reference_start_correct"]) for row in constructed},
            {(0.005, False), (0.02, True)},
        )


if __name__ == "__main__":
    unittest.main()
