"""Focused tests for the training-free anchor handoff."""

import unittest
from itertools import product

import numpy as np

from src.cliff_trap_boundary_b2_handoff import _returns, _score, _unique_index
from src.cliff_trap_boundary_numeric import enumerate_expected_return, linear_policy_values
from src.envs.tabular_mdps import make_cliff_trap


class BoundaryB2HandoffTests(unittest.TestCase):
    def test_renewal_matches_linear_solves_for_all_anchor_policies(self):
        environment = dict(corridor_length=4, gamma=0.95, safe_reward=0.2, success_reward=1.0,
                           catastrophe_mean=10.0, loss_distribution="constant")
        anchors = (0.005, 0.020)
        renewal = _returns(anchors, environment)
        for p in anchors:
            with self.subTest(p=p):
                game = make_cliff_trap(**environment, catastrophe_prob=p)
                optimal_q, optimal_v = enumerate_expected_return(game)
                for actions in product((0, 1), repeat=4):
                    policy = np.array(actions)
                    action, correct, regret, loss, value = _score(policy, renewal[p])
                    expected_value = linear_policy_values(game, policy)[0]
                    expected_regret = optimal_v[0] - optimal_q[0, actions[0]]
                    self.assertEqual(action, actions[0])
                    self.assertEqual(correct, expected_regret <= 1e-8)
                    self.assertAlmostEqual(value, expected_value, places=13)
                    self.assertAlmostEqual(regret, expected_regret, places=13)
                    self.assertAlmostEqual(loss, optimal_v[0] - expected_value, places=13)

    def test_duplicate_join_key_is_rejected(self):
        rows = [("run", 3000, "learned"), ("run", 3000, "masked"), ("run", 3000, "learned")]
        with self.assertRaisesRegex(ValueError, "duplicate natural score key"):
            _unique_index(rows, tuple, "natural score")
