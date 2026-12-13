import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.agents.bootstrapped_dqn import BootstrappedDQNAgent, BootstrappedDQNConfig
from src.cliff_trap_boundary_b_train import TrainCondition, train_replay_group, verify_paired_training
from src.fixed_replay import FixedReplaySchedule, generate_cliff_trap_dataset, make_replay_schedule


class BoundaryTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.config = BootstrappedDQNConfig(n_heads=3, hidden_dim=7, batch_size=8, grad_clip=0.05)
        self.dataset = generate_cliff_trap_dataset(
            {"corridor_length": 2}, hazard_visits=12, other_visits=3, data_seed=91, catastrophe_count=3,
        )
        self.schedule = make_replay_schedule(
            self.dataset.size, replay_seed=57, n_heads=self.config.n_heads,
            mask_prob=self.config.mask_prob, batch_size=self.config.batch_size, updates=6,
        )

    def _train(self, conditions, schedule=None):
        return train_replay_group(
            self.dataset, self.schedule if schedule is None else schedule, self.config,
            gamma=0.95, model_seed=18, conditions=conditions,
        ).results

    def _batch(self, indices):
        return tuple(torch.from_numpy(column[indices]) for column in self.dataset.transitions) + (
            torch.from_numpy(self.schedule.masks[indices].T),
        )

    def test_both_architectures_consume_the_same_batches_and_start_from_both_dqn_components(self):
        conditions = [
            TrainCondition("dqn", "dqn", "huber", 1.0, (2, 4), tail_updates=3),
            TrainCondition("table", "table", "mse", 1.0, (2, 4)),
        ]
        original = BootstrappedDQNAgent.update_batch
        consumed = []

        def observe(agent, batch, **kwargs):
            consumed.append(tuple(tensor.detach().clone() for tensor in batch))
            return original(agent, batch, **kwargs)

        with patch.object(BootstrappedDQNAgent, "update_batch", new=observe):
            results = self._train(conditions)

        self.assertEqual(len(consumed), 8)
        for step, indices in enumerate(self.schedule.minibatch_indices[:4]):
            for first, second, expected in zip(consumed[step], consumed[step + 4], self._batch(indices)):
                torch.testing.assert_close(first, expected, rtol=0, atol=0)
                torch.testing.assert_close(second, expected, rtol=0, atol=0)

        dqn, table = results["dqn"], results["table"]
        verify_paired_training(dqn, table)
        np.testing.assert_array_equal(dqn.initial_trainable_q_samples + dqn.prior_q_samples, dqn.initial_q_samples)
        self.assertFalse(np.array_equal(table.prior_q_samples[0], table.prior_q_samples[1]))
        self.assertGreater(table.checkpoints[4].gradient_clip_updates, 0)
        self.assertIsNone(table.checkpoints[4].linear_residuals)
        self.assertGreater(dqn.checkpoints[4].linear_residuals, 0)
        self.assertEqual(dqn.checkpoints[4].tracked_residuals, dqn.checkpoints[4].replay["hazard_head_draws"].sum())
        np.testing.assert_array_equal(dqn.start_gap_updates, [2, 3, 4])
        self.assertEqual(table.start_gaps.size, 0)

    def test_dqn_uses_the_original_update_and_continuation_preserves_the_prefix(self):
        short = TrainCondition("dqn", "dqn", "huber", 1.0, (2, 4))
        extended = TrainCondition("dqn", "dqn", "huber", 1.0, (2, 4, 6))
        initial_run = self._train([short])["dqn"]
        continued = self._train([extended])["dqn"]
        verify_paired_training(initial_run, continued)

        agent = BootstrappedDQNAgent(3, 2, 0.95, self.config, seed=18, device="cpu")
        for step, indices in enumerate(self.schedule.minibatch_indices, start=1):
            agent.update_batch(self._batch(indices))
            if step in continued.checkpoints:
                expected = agent.predict_q_samples(np.arange(3))
                np.testing.assert_array_equal(continued.checkpoints[step].q_samples, expected)
        np.testing.assert_array_equal(initial_run.checkpoints[4].q_samples, continued.checkpoints[4].q_samples)

        changed_indices = self.schedule.minibatch_indices.copy()
        changed_indices[0, 0] = (changed_indices[0, 0] + 1) % self.dataset.size
        broken = FixedReplaySchedule(self.schedule.masks.copy(), changed_indices)
        mismatched_run = self._train([short], broken)["dqn"]
        with self.assertRaisesRegex(ValueError, "different replay prefixes"):
            verify_paired_training(initial_run, mismatched_run)

    def test_direct_table_update_matches_double_dqn_with_original_mse_and_gradient_clipping(self):
        condition = TrainCondition("table", "table", "mse", 1.0, (1,))
        result = self._train([condition])["table"]
        snapshot = result.checkpoints[1]
        prior = torch.tensor(result.prior_q_samples)
        trainable = torch.tensor(result.initial_trainable_q_samples, requires_grad=True)
        initial = trainable.detach().clone()
        optimizer = torch.optim.Adam([trainable], lr=self.config.lr)
        states, actions, reward, next_states, terminated, mask = self._batch(self.schedule.minibatch_indices[0])
        heads = torch.arange(self.config.n_heads)[:, None]
        q = trainable + prior
        predicted = q[heads, states, actions]
        next_actions = q.detach()[:, next_states].argmax(dim=2)
        target = reward + 0.95 * (1 - terminated) * (initial + prior)[heads, next_states, next_actions]
        (((predicted - target) ** 2 * mask).sum() / (mask.sum() + 1e-8)).backward()
        preclip = torch.nn.utils.clip_grad_norm_([trainable], self.config.grad_clip)
        optimizer.step()
        tau = self.config.target_tau
        np.testing.assert_allclose(snapshot.q_samples, (trainable + prior).detach().numpy(), atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            snapshot.target_q_samples, ((1 - tau) * initial + tau * trainable + prior).detach().numpy(),
            atol=1e-7, rtol=0,
        )
        self.assertAlmostEqual(snapshot.gradient_norm_max, float(preclip))
        self.assertEqual(snapshot.gradient_clip_updates, int(preclip > self.config.grad_clip))
