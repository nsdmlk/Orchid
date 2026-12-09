import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.run_cliff_trap import ROOT, build_jobs, run_job
from src.agents.bootstrapped_dqn import BootstrappedDQNConfig
from src.envs.reward_noise import CatastropheLoss
from src.envs.tabular_mdps import make_cliff_trap, make_garnet_mdp, make_riverswim
from src.oracle import evaluate_action_confidence, solve_mdp_value_iteration
from src.train_loop import run_experiment


class CliffTrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_oracle_matches_exhaustive_policy_evaluation(self):
        # Independent linear solves over every deterministic stationary policy.
        for length, p, gamma in itertools.product((1, 4), (.005, .02), (0., .95)):
            with self.subTest(length=length, p=p, gamma=gamma):
                mdp = make_cliff_trap(length, gamma, p)
                oracle = solve_mdp_value_iteration(mdp.P, mdp.R_mean, gamma, mdp.terminal_mask)
                values = []
                for policy in itertools.product((0, 1), repeat=length):
                    policy = np.array(policy)
                    P = mdp.P[np.arange(length), policy, :length]
                    R = mdp.R_mean[np.arange(length), policy]
                    values.append(np.linalg.solve(np.eye(length) - gamma * P, R))
                np.testing.assert_allclose(oracle.v_star[:length], np.max(values, axis=0), atol=2e-9, rtol=0)
                np.testing.assert_allclose(mdp.P.sum(axis=2), 1)
                self.assertTrue(np.all(mdp.P >= 0))
                np.testing.assert_array_equal(oracle.q_star[-1], 0)

    def test_optimal_start_action_changes_with_probability(self):
        for p, expected in ((.005, 1), (.02, 0)):
            mdp = make_cliff_trap(catastrophe_prob=p)
            oracle = solve_mdp_value_iteration(mdp.P, mdp.R_mean, mdp.gamma, mdp.terminal_mask)
            self.assertEqual(int(oracle.q_star[0].argmax()), expected)
            self.assertGreater(oracle.action_gaps[0], 1e-3)

    def test_reward_controls_have_identical_oracles(self):
        constant = make_cliff_trap(loss_distribution="constant")
        pareto = make_cliff_trap(loss_distribution="pareto")
        np.testing.assert_array_equal(constant.P, pareto.P)
        np.testing.assert_array_equal(constant.R_mean, pareto.R_mean)

    def test_sampler_matches_joint_kernel_and_expected_reward(self):
        for distribution in ("constant", "pareto"):
            for p in (.005, .02):
                mdp = make_cliff_trap(catastrophe_prob=p, loss_distribution=distribution)
                rng = np.random.default_rng(912)
                n = 50000
                events = [mdp.sample_step_with_info(3, 1, rng) for _ in range(n)]
                rewards = np.array([e[1] for e in events])
                traps = np.array([e[2] for e in events])
                self.assertLess(abs(traps.mean() - p), 6 * np.sqrt(p * (1 - p) / n))
                # Independent analytic second moment of type-I Pareto(alpha=3).
                loss_second_moment = 100 if distribution == "constant" else 400 / 3
                variance = (1-p) + p*loss_second_moment - mdp.R_mean[3, 1]**2
                self.assertLess(abs(rewards.mean() - mdp.R_mean[3, 1]), 6*np.sqrt(variance/n))
                for next_state, reward, done, info in events:
                    self.assertEqual(next_state, 4 if done else 0)
                    self.assertEqual(done, info["catastrophe"])
                    self.assertTrue(info["hazard_exposure"])
                    self.assertEqual(reward < 0, done)

    def test_safe_corridor_terminal_and_boundary_probabilities(self):
        rng = np.random.default_rng(10)
        mdp = make_cliff_trap(catastrophe_prob=1, loss_distribution="constant")
        for s in range(4):
            self.assertEqual(mdp.sample_step(s, 0, rng), (0, .2, False))
        for s in range(3):
            self.assertEqual(mdp.sample_step(s, 1, rng), (s+1, 0., False))
        self.assertEqual(mdp.sample_step(3, 1, rng), (4, -10., True))
        for a in (0, 1):
            self.assertEqual(mdp.sample_step(4, a, rng), (4, 0., True))
        mdp = make_cliff_trap(catastrophe_prob=0)
        self.assertEqual(mdp.sample_step(3, 1, rng), (0, 1., False))

    def test_pareto_is_unbounded_control_with_known_mean(self):
        rng = np.random.default_rng(2)
        law = CatastropheLoss()
        values = np.array([law.sample(rng) for _ in range(100000)])
        self.assertTrue(np.all(values >= 20/3))
        self.assertGreater(values.max(), 100)
        self.assertLess(abs(values.mean() - 10), .12)

    def test_invalid_environment_parameters(self):
        invalid = [dict(corridor_length=0), dict(corridor_length=1.5),
                   dict(corridor_length=True), dict(gamma=1), dict(gamma=np.nan),
                   dict(catastrophe_prob=-.1), dict(catastrophe_prob=1.1),
                   dict(catastrophe_mean=0), dict(pareto_alpha=2),
                   dict(loss_distribution="gaussian"), dict(safe_reward=np.inf)]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                make_cliff_trap(**kwargs)

    def test_existing_sampler_wrapper_preserves_draws(self):
        for mdp in (make_garnet_mdp(), make_riverswim()):
            rng1, rng2 = np.random.default_rng(19), np.random.default_rng(19)
            for _ in range(20):
                plain = mdp.sample_step(0, 1, rng1)
                detailed = mdp.sample_step_with_info(0, 1, rng2)
                self.assertEqual(plain, detailed[:3])
                self.assertEqual(detailed[3], {})

    def test_callback_preserves_training_and_counts_terminal_events(self):
        # L=1,p=1 exposes terminal handling immediately; epsilon=1 explores both actions.
        mdp = make_cliff_trap(corridor_length=1, catastrophe_prob=1, loss_distribution="constant")
        cfg = BootstrappedDQNConfig(n_heads=3, hidden_dim=8, batch_size=8)
        kwargs = dict(n_episodes=10, max_steps=20, eval_checkpoints=(5, 10),
                      eps_start=1, eps_end=1, agent_cfg=cfg, seed=3, environment_seed=42)
        snapshots = []
        a = run_experiment(mdp, checkpoint_callback=snapshots.append, **kwargs)
        b = run_experiment(mdp, **kwargs)
        self.assertEqual(json.dumps(a), json.dumps(b))
        self.assertEqual(len(snapshots), 2)
        for data in snapshots:
            self.assertEqual(data["visit_counts"].sum(), data["total_steps"])
            self.assertEqual(data["catastrophe_counts"].sum(), data["hazard_exposures"].sum())
            self.assertEqual(data["visit_counts"][-1].sum(), 0)
        self.assertGreater(snapshots[-1]["catastrophe_counts"].sum(), 0)
        self.assertGreater(snapshots[-1]["first_catastrophe_step"], 0)

    def test_grid_and_saved_audit_are_recomputable(self):
        config = json.loads((ROOT / "configs/cliff_trap.yaml").read_text())
        self.assertEqual(len(build_jobs(config)), 160)
        config["grid"]["seeds"] = [0]
        config["training"].update(n_episodes=4, max_steps=20, eval_checkpoints=[2, 4])
        config["agent"].update(n_heads=3, hidden_dim=8, batch_size=8)
        job = build_jobs(config)[0]
        with tempfile.TemporaryDirectory() as temp:
            rows = run_job(job, temp)
            self.assertEqual(len(rows), 4)
            mdp = make_cliff_trap(**job["environment"])
            oracle = solve_mdp_value_iteration(mdp.P, mdp.R_mean, mdp.gamma, mdp.terminal_mask)
            with np.load(Path(temp) / (job["run_id"] + ".npz"), allow_pickle=False) as audit:
                np.testing.assert_array_equal(audit["episode"], [2, 4])
                self.assertEqual(audit["q_samples"].shape, (2, 3, 5, 2))
                metrics = evaluate_action_confidence(audit["q_samples"][-1], oracle, gamma=mdp.gamma)
                last = next(r for r in rows if r["episode"] == 4 and r["weighting"] == "uniform")
                self.assertAlmostEqual(last["action_accuracy"], metrics["action_accuracy"])
                self.assertAlmostEqual(last["expected_regret"], metrics["expected_regret"])
                self.assertAlmostEqual(last["policy_value_loss"], max(0, oracle.v_star[0] - audit["v_greedy"][-1, 0]))
        bad = copy.deepcopy(config)
        bad["grid"]["seeds"] = [0, 0]
        with self.assertRaises(ValueError):
            build_jobs(bad)


if __name__ == "__main__":
    unittest.main()
