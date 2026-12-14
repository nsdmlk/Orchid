"""Checks against the original Arm A update on a disjoint synthetic replay fixture."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.cliff_trap_boundary_b_train import TrainCondition, _build_agent, _replay_buffer
from src.cliff_trap_boundary_c_inputs import BASE_CONFIG, ENVIRONMENT, CReplay
from src.cliff_trap_boundary_d4_trace import (
    COMPONENTS, NonfiniteTrace, UpdateProbe, _adam, _check_initial_state, _frozen, _parameters,
    _rng_states, compare_archive, compare_named, train_pair,
)
from src.fixed_replay import FixedReplaySchedule, generate_cliff_trap_dataset


FIXTURE_SEED = 2700430106
MODEL_SEED = 2700430107


def _fixture(*, event_count=1, keep=True, draws=(0, 1, 2, 3), active_non_event=True):
    dataset = generate_cliff_trap_dataset(
        {**ENVIRONMENT, "catastrophe_prob": 0.0}, hazard_visits=8, other_visits=2,
        data_seed=FIXTURE_SEED, catastrophe_count=event_count,
    )
    nonterminal = np.flatnonzero(~dataset.catastrophe_mask)[:3]
    event_rows = np.flatnonzero(dataset.catastrophe_mask)
    chosen = np.r_[event_rows, nonterminal] if event_count else np.arange(4)
    indices = np.asarray([chosen[list(draws)], chosen[[1, 2, 3, 3]], chosen[[0, 1, 0, 3]]])
    masks = np.ones((dataset.size, 2), dtype=np.float32) if active_non_event else np.zeros(
        (dataset.size, 2), dtype=np.float32,
    )
    masks[event_rows] = (int(keep), 0)
    schedule = FixedReplaySchedule(masks, indices)
    ids = np.arange(dataset.size, dtype=np.int64) + 1301
    rewards = dataset.rewards.copy()
    rewards[dataset.catastrophe_mask] = -40
    return CReplay(dataset, schedule, ids), CReplay(replace(dataset, rewards=rewards), schedule, ids)


class PenaltyTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = replace(BASE_CONFIG, n_heads=2, hidden_dim=8, batch_size=4, grad_clip=.02)

    def _build(self, cutoff=1):
        condition = TrainCondition("test", "dqn", "huber", cutoff, (1, 3))
        return _build_agent(5, ENVIRONMENT["gamma"], self.config, condition, MODEL_SEED)

    def _compare(self, left, right):
        self.assertTrue(compare_named(left, right).bitwise)

    def test_traced_updates_match_untraced_parameters_gradients_adam_rng_and_snapshot_timing(self):
        source, twin = _fixture()
        replay = _replay_buffer(source.dataset, source.schedule)
        traced, _ = self._build()
        original, initial = self._build()
        rng_state = _rng_states((traced, original), (replay,))
        save_online, save_target = [], []
        for step, indices in enumerate(source.schedule.minibatch_indices, start=1):
            batch = replay.batch(indices, original.device)
            with UpdateProbe().installed() as probe:
                observed = probe.run(traced, batch)
            ordinary = original.update_batch(batch, track_state_action=(3, 1))
            self.assertEqual(observed.loss, ordinary.loss)
            for name in ("online", "target"):
                self._compare(_parameters(getattr(traced, name)), _parameters(getattr(original, name)))
            self._compare(observed.post_clip_gradient,
                          {name: parameter.grad.numpy() for name, parameter in original.online.trainable.named_parameters()})
            self._compare(observed.post_clip_gradient, {name: gradient * np.float32(observed.clip_coefficient)
                                                       for name, gradient in observed.raw_gradient.items()})
            self._compare(_adam(traced, step), _adam(original, step))
            self.assertEqual(rng_state, _rng_states((traced, original), (replay,)))
            with torch.no_grad():
                save_online.append(original.online(torch.arange(5)).numpy())
                save_target.append(original.target(torch.arange(5)).numpy())

        pair, metadata = train_pair(source, twin, MODEL_SEED, 1, checkpoints=(1, 3), trace_start=2, config=self.config)
        self.assertTrue(metadata["rng_unchanged"])
        np.testing.assert_array_equal(pair["trace_updates"], [2, 3])
        np.testing.assert_array_equal(pair["checkpoint_updates"], [1, 3])
        self._compare({"q": pair["online_q"][0]}, {"q": np.asarray(save_online)[[0, 2]]})
        self._compare({"q": pair["target_q"][0]}, {"q": np.asarray(save_target)[[0, 2]]})
        self._compare({"q": pair["online_start_q"][0]}, {"q": np.asarray(save_online)[1:, :, 0]})
        self._compare({"q": pair["target_start_q"][0]}, {"q": np.asarray(save_target)[1:, :, 0]})
        archive = {**initial, "q_samples": np.asarray(save_online)[[0, 2], :, :4],
                   "target_q_samples": np.asarray(save_target)[[0, 2], :, :4], "updates": np.asarray([1, 3]),
                   "trace_updates": np.asarray([2, 3]), "online_start_q": np.asarray(save_online)[1:, :, 0],
                   "target_start_q": np.asarray(save_target)[1:, :, 0]}
        self.assertTrue(compare_archive(pair, archive)["bitwise_equal"])
        archive["online_start_q"][0, 0, 0] = np.nextafter(archive["online_start_q"][0, 0, 0], np.float32(np.inf))
        self.assertFalse(compare_archive(pair, archive)["bitwise_equal"])
        self.assertTrue(pair["step_bitwise_equal"].all())

    def test_events_masks_repeats_reductions_and_wider_control(self):
        source, twin = _fixture()
        narrow, small = train_pair(source, twin, MODEL_SEED, 1, checkpoints=(1, 3), trace_start=1, config=self.config)
        wide, large = train_pair(source, twin, MODEL_SEED, 64, checkpoints=(1, 3), trace_start=1, config=self.config)
        events = narrow["events"]
        np.testing.assert_array_equal(events["step"], [1, 3, 3])
        np.testing.assert_array_equal(events["head"], [0, 0, 0])
        np.testing.assert_array_equal(events["target10"], [-10] * 3)
        np.testing.assert_array_equal(events["target40"], [-40] * 3)
        np.testing.assert_array_equal(events["derivative10"], [1] * 3)
        np.testing.assert_array_equal(events["derivative40"], [1] * 3)
        self.assertEqual(small["head_exposure"][0]["distinct_trained_event_rows"], 1)
        self.assertIsNone(small["head_exposure"][1]["first_active_step"])
        self.assertNotEqual(narrow["step_loss"][0, 0], narrow["step_loss"][0, 1])
        np.testing.assert_array_equal(events["weighted10"], events["weighted40"])
        entries = narrow["step_active_entries"][events["step"] - 1].astype(np.float32)
        np.testing.assert_array_equal(events["weighted10"], events["derivative10"] / entries)
        self.assertTrue(narrow["step_bitwise_equal"].all())
        self.assertEqual(large["first_mismatch"]["raw_gradient"]["step"], 1)
        self.assertEqual(large["first_mismatch"]["adam"]["step"], 1)
        self.assertTrue(wide["step_gradient_clipped"][0].all())
        self.assertNotEqual(*wide["step_clip_coefficient"][0])
        np.testing.assert_array_equal(wide["step_in_quadratic"], np.broadcast_to(
            wide["step_active_entries"][:, None], wide["step_in_quadratic"].shape,
        ))
        self.assertNotEqual(small["observed_prefix_sha256"]["10"], small["observed_prefix_sha256"]["40"])
        self.assertEqual(small["observed_reward_independent_sha256"]["10"],
                         small["observed_reward_independent_sha256"]["40"])

    def test_zero_events_zero_activations_and_zero_denominator(self):
        for event_count, keep, active in ((0, False, True), (1, False, True), (1, False, False)):
            with self.subTest(event_count=event_count, active_non_event=active):
                source, twin = _fixture(event_count=event_count, keep=keep, active_non_event=active)
                arrays, metadata = train_pair(
                    source, twin, MODEL_SEED, 64, checkpoints=(1, 3), trace_start=1, config=self.config,
                )
                self.assertEqual(arrays["events"].size, 0)
                self.assertEqual(int(arrays["step_catastrophe_rows"].sum()), event_count * 3)
                self.assertEqual(arrays["step_active_entries"].sum() > 0, active)
                self.assertTrue(arrays["step_bitwise_equal"].all())
                for head in metadata["head_exposure"]:
                    self.assertIsNone(head["min_margin_c10"])
                    self.assertEqual(head["sufficient_penalty_lower_bound"], 0)
                if not active:
                    np.testing.assert_array_equal(arrays["step_loss"], np.zeros((3, 2)))

    def test_unsaturated_terminal_and_both_sides_of_positive_and_negative_kinks(self):
        source, twin = _fixture()
        replays = [_replay_buffer(s.dataset, s.schedule) for s in (source, twin)]
        for q, expected in ((-8.75, 1), (-9., 1), (-9.25, .75), (-10.75, -.75), (-11., -1), (-11.25, -1)):
            with self.subTest(q=q):
                states = []
                for replay in replays:
                    agent, _ = self._build()
                    with torch.no_grad():
                        for network in (agent.online, agent.target):
                            for parameter in network.parameters():
                                parameter.zero_()
                        agent.online.trainable.b3[..., 1] = q
                        agent.target.trainable.b3[..., 1] = 1000
                    with UpdateProbe().installed() as probe:
                        states.append(probe.run(agent, replay.batch(source.schedule.minibatch_indices[0], agent.device)))
                self.assertEqual(states[0].q[0, 0], q)
                self.assertEqual(states[0].target[0, 0], -10)
                self.assertEqual(states[1].target[0, 0], -40)
                self.assertEqual(states[0].derivative[0, 0], expected)
                self.assertEqual(states[1].derivative[0, 0], 1)
                self.assertEqual(states[0].weighted_derivative[1, 0], 0)

    def test_signed_zero_is_distinguished_from_numeric_difference_and_rejects_nonfinite(self):
        zero = compare_named({"x": np.asarray([-0., 1.])}, {"x": np.asarray([0., 1.])})
        self.assertFalse(zero.bitwise)
        self.assertTrue(zero.numerical)
        self.assertEqual(zero.signed_zeros, 1)
        self.assertTrue(zero.first["signed_zero"])
        self.assertEqual(zero.max_abs, 0)
        with self.assertRaises(NonfiniteTrace):
            compare_named({"x": np.asarray([np.inf])}, {"x": np.asarray([np.inf])})

    def test_isolation_alias_detection_and_partial_nonfinite_evidence(self):
        first, initial = self._build()
        with self.assertRaisesRegex(ValueError, "state aliases"):
            _check_initial_state((first, first), (initial, initial))
        twin, _ = self._build()
        with torch.no_grad():
            before = _frozen(twin)
            first.online.prior.b3.add_(2)
            self.assertFalse(compare_named(_frozen(first), before).bitwise)

        source10, source40 = _fixture()
        original_run = UpdateProbe.run
        calls = 0

        def fail_on_third_update(probe, agent, batch):
            nonlocal calls
            calls += 1
            if calls == 5:
                raise NonfiniteTrace("injected nonfinite trace")
            return original_run(probe, agent, batch)

        with patch.object(UpdateProbe, "run", new=fail_on_third_update):
            arrays, metadata = train_pair(
                source10, source40, MODEL_SEED, 1, checkpoints=(1, 3), trace_start=3, config=self.config,
            )
        self.assertEqual(metadata["status"], "partial_failure")
        self.assertEqual(metadata["failure"], {"step": 3, "cost": 10, "reason": "injected nonfinite trace"})
        np.testing.assert_array_equal(arrays["step_updates"], [1, 2])
        np.testing.assert_array_equal(arrays["checkpoint_updates"], [1])
        self.assertEqual(arrays["trace_updates"].size, 0)
        self.assertEqual(arrays["step_bitwise_equal"].shape, (2, len(COMPONENTS)))


if __name__ == "__main__":
    unittest.main()
