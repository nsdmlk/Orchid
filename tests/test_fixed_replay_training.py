from collections import defaultdict
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.run_cliff_trap_fixed_replay import train_variants
from src.agents.bootstrapped_dqn import BootstrappedDQNAgent, BootstrappedDQNConfig
from src.fixed_replay import generate_cliff_trap_dataset, make_replay_schedule


class FixedReplayTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_paired_learners_receive_the_same_initialization_and_scheduled_batches(self):
        config = BootstrappedDQNConfig(hidden_dim=8, batch_size=8)
        dataset = generate_cliff_trap_dataset(
            {"loss_distribution": "constant"}, hazard_visits=32, other_visits=4,
            data_seed=73, catastrophe_count=4,
        )
        schedule = make_replay_schedule(
            dataset.size, replay_seed=1234, n_heads=config.n_heads, mask_prob=config.mask_prob,
            batch_size=config.batch_size, updates=4,
        )
        initial_parameters = {}
        actual_batches = defaultdict(list)
        update_batch = BootstrappedDQNAgent.update_batch

        def observe(agent, batch, **kwargs):
            variant = (agent.cfg.loss_type, agent.cfg.huber_delta)
            if variant not in initial_parameters:
                initial_parameters[variant] = {
                    name: value.detach().clone() for name, value in agent.online.state_dict().items()
                }
            actual_batches[variant].append(tuple(value.detach().clone() for value in batch))
            return update_batch(agent, batch, **kwargs)

        with patch.object(BootstrappedDQNAgent, "update_batch", new=observe):
            train_variants(dataset, schedule, config, gamma=0.95, model_seed=7)

        self.assertEqual(set(actual_batches), {("huber", 1.0), ("huber", 20.0), ("mse", 1.0)})
        reference = initial_parameters["huber", 1.0]
        self.assertFalse(torch.equal(reference["trainable.w1"][0], reference["trainable.w1"][1]))
        self.assertFalse(torch.equal(reference["prior.w1"][0], reference["prior.w1"][1]))
        self.assertFalse(np.array_equal(schedule.masks[:, 0], schedule.masks[:, 1]))
        for variant, batches in actual_batches.items():
            for name, parameter in initial_parameters[variant].items():
                torch.testing.assert_close(parameter, reference[name], rtol=0, atol=0)
            self.assertEqual(len(batches), len(schedule.minibatch_indices))
            for batch, indices in zip(batches, schedule.minibatch_indices):
                expected = (
                    dataset.states[indices],
                    dataset.actions[indices],
                    dataset.rewards[indices],
                    dataset.next_states[indices],
                    dataset.terminated[indices],
                    schedule.masks[indices].T,
                )
                self.assertEqual(len(batch), len(expected))
                for actual, array in zip(batch, expected):
                    np.testing.assert_array_equal(actual.numpy(), array)

    def test_huber_cutoffs_match_quadratic_scale_and_track_masked_residuals(self):
        results = {}
        for delta in (1.0, 20.0):
            agent = BootstrappedDQNAgent(
                n_states=5, n_actions=2, gamma=0.95, device="cpu",
                cfg=BootstrappedDQNConfig(
                    n_heads=2, hidden_dim=4, prior_scale=0.0, lr=0.0, huber_delta=delta,
                ),
            )
            with torch.no_grad():
                for parameter in agent.online.trainable.parameters():
                    parameter.zero_()
            batch = (
                torch.tensor([3, 3, 2]),
                torch.tensor([1, 1, 1]),
                torch.tensor([0.5, -10.0, -10.0]),
                torch.tensor([4, 4, 4]),
                torch.ones(3),
                torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
            )
            small_residual_batch = (*batch[:5], torch.tensor([[1.0, 0.0, 0.0]] * 2))
            self.assertEqual(agent.update_batch(small_residual_batch).loss, 0.125)
            results[delta] = agent.update_batch(batch, track_state_action=(3, 1))

        narrow, wide = results[1.0], results[20.0]
        self.assertEqual(narrow.tracked_residuals, 3)
        self.assertEqual(wide.tracked_residuals, 3)
        self.assertEqual(narrow.linear_residuals, 1)
        self.assertEqual(wide.linear_residuals, 0)
        self.assertAlmostEqual(narrow.loss, (0.125 + 9.5) / 2)
        self.assertAlmostEqual(wide.loss, (0.125 + 50.0) / 2)
