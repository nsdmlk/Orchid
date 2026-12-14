import unittest

import numpy as np

from src.cliff_trap_boundary_numeric import (
    BACKUP_TOLERANCE,
    enumerate_expected_return,
    linear_policy_values,
    solve_backup,
)
from src.envs.tabular_mdps import make_cliff_trap
from src.oracle import solve_mdp_value_iteration


class CliffTrapBoundaryNumericTests(unittest.TestCase):
    def test_returned_values_satisfy_the_clipped_score_equations(self):
        p, cutoff = 0.02, 1.0
        solution = solve_backup(p, cutoff)
        q, values = solution.q, solution.values
        gamma = 0.95
        # The safe actions always reset. The first three advances are deterministic.
        safe_score = np.clip(0.2 + gamma * values[0] - q[:4, 0], -cutoff, cutoff)
        advance_score = np.clip(gamma * values[1:4] - q[:3, 1], -cutoff, cutoff)
        targets = np.array([1.0 + gamma * values[0], -10.0])
        hazard_score = np.array([1.0 - p, p]) @ np.clip(targets - q[3, 1], -cutoff, cutoff)
        self.assertEqual(q.dtype, np.float64)
        self.assertLessEqual(np.max(np.abs([*safe_score, *advance_score, hazard_score])),
                             BACKUP_TOLERANCE)
        self.assertLessEqual(solution.bellman_residual, BACKUP_TOLERANCE)
        self.assertLessEqual(solution.score_residual, BACKUP_TOLERANCE)
        np.testing.assert_array_equal(q[-1], 0.0)

    def test_bracketing_selects_midpoint_of_the_nonunique_zero_interval(self):
        game = make_cliff_trap(
            corridor_length=1, gamma=0.0, catastrophe_prob=0.5, loss_distribution="constant"
        )
        result = solve_backup(0.5, 1.0, game=game)
        self.assertAlmostEqual(result.q[0, 1], -4.5, places=12)
        self.assertEqual(result.policy[0], 0)

    def test_zero_events_give_the_same_solution_for_each_loss(self):
        reference = solve_backup(0.0, None)
        self.assertEqual(reference.policy[0], 1)
        for cutoff in (0.25, 1.0, 20.0):
            with self.subTest(cutoff=cutoff):
                np.testing.assert_array_equal(solve_backup(0.0, cutoff).q, reference.q)

    def test_anchors_and_mse_limit(self):
        for p in np.linspace(0.0, 0.16, 9):
            with self.subTest(p=p):
                game = make_cliff_trap(catastrophe_prob=p, loss_distribution="constant")
                exact_q, exact_values = enumerate_expected_return(game)
                mse = solve_backup(p, None)
                wide = solve_backup(p, 20.0)
                for prediction in (mse, wide):
                    np.testing.assert_allclose(prediction.q, exact_q, rtol=0, atol=2e-10)
                    np.testing.assert_allclose(prediction.values, exact_values, rtol=0, atol=2e-10)

        for p, cutoff, action in (
            (0.005, None, 1), (0.005, 1.0, 1), (0.005, 20.0, 1),
            (0.020, None, 0), (0.020, 1.0, 1), (0.020, 20.0, 0),
        ):
            with self.subTest(p=p, cutoff=cutoff):
                self.assertEqual(solve_backup(p, cutoff).policy[0], action)

    def test_both_sides_of_the_probability_and_cutoff_switches(self):
        for cutoff, probability in ((None, 0.009094384), (20.0, 0.009094384), (1.0, 0.118629693)):
            with self.subTest(cutoff=cutoff):
                self.assertLess(abs(solve_backup(probability, cutoff).start_gap), 1e-8)
                self.assertGreater(solve_backup(probability - 1e-6, cutoff).start_gap, 0.0)
                self.assertLess(solve_backup(probability + 1e-6, cutoff).start_gap, 0.0)
        self.assertLess(abs(solve_backup(0.02, 6.595247).start_gap), 1e-8)
        self.assertGreater(solve_backup(0.02, 6.595237).start_gap, 0.0)
        self.assertLess(solve_backup(0.02, 6.595257).start_gap, 0.0)

    def test_expected_return_oracle_matches_repository_value_iteration(self):
        for p in (0.005, 0.009094383784571813, 0.02, 0.16):
            with self.subTest(p=p):
                game = make_cliff_trap(catastrophe_prob=p, loss_distribution="constant")
                q, values = enumerate_expected_return(game)
                oracle = solve_mdp_value_iteration(game.P, game.R_mean, game.gamma, game.terminal_mask)
                np.testing.assert_allclose(q, oracle.q_star, rtol=0, atol=2e-9)
                np.testing.assert_allclose(values, oracle.v_star, rtol=0, atol=2e-9)
                np.testing.assert_allclose(
                    linear_policy_values(game, np.argmax(q, axis=1)), values, rtol=0, atol=1e-13,
                )
                self.assertEqual(linear_policy_values(game, np.zeros(4, dtype=int))[-1], 0.0)


if __name__ == "__main__":
    unittest.main()
