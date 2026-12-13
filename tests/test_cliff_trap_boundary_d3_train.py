"""Checks of traced execution and fixed-label regression."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.run_cliff_trap_boundary_b import _expected_consumption
from src.cliff_trap_boundary_b_train import TrainCondition, _build_agent, _replay_buffer, train_replay_group
from src.cliff_trap_boundary_c_inputs import BASE_CONFIG, ENVIRONMENT, CReplay, describe
from src.cliff_trap_boundary_d3_design import LABEL_SCORE_ATOL, labels, plan
from src.cliff_trap_boundary_d3_train import (
    INITIAL, TRACE_NAMES, StartTrace, _assert_gradient_ownership, _direct_update,
    files, fit, fit_arrays, inspect, label_scores,
)
from src.fixed_replay import FixedReplaySchedule, _sha256, generate_cliff_trap_dataset, make_replay_schedule


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        base, _ = plan(smoke=True)
        cls.model_seed = base[0]["model_seed"]
        dataset = generate_cliff_trap_dataset(
            {**ENVIRONMENT, "catastrophe_prob": .02}, hazard_visits=320, other_visits=80,
            data_seed=base[0]["data_seed"],
        )
        schedule = make_replay_schedule(
            dataset.size, replay_seed=base[0]["replay_seed"], n_heads=10,
            mask_prob=.5, batch_size=64, updates=40,
        )
        cls.source = CReplay(dataset, schedule, np.arange(dataset.size))
        cls.job = {"job_id": "unit-smoke", "dataset_id": "unit-data", "arm": "A", "variant": "huber1",
                   "checkpoints": [7, 20, 40], "trace_start": 21}
        cls.label_q, cls.supported = labels(cls.source, "huber1")

    def test_trace_index_ema_and_old_prediction(self):
        initial = np.full((10, 2), 2., dtype=np.float32)
        trace = StartTrace(initial, 19, 40, tau=.05)
        with self.assertRaisesRegex(ValueError, "completed optimizer step"):
            trace.record(2, initial, initial)
        history = [initial]
        ema = initial.copy()
        for step in range(1, 41):
            value = np.full_like(initial, step * 3)
            history.append(value)
            trace.record(step, value, -value)
            ema = np.float32(.95) * ema + np.float32(.05) * value
            if step >= 19:
                index = step - 19
                for key, expected in zip(
                    TRACE_NAMES, (value, -value, ema, history[step - 19]), strict=True,
                ):
                    np.testing.assert_array_equal(trace.values[key][index], expected)

    def test_trace_leaves_standard_predictions_batches_and_rng_unchanged(self):
        traced, traced_meta = fit_arrays(
            self.source, self.job, self.model_seed, self.label_q, self.supported, verify_rng=True,
        )
        silent, silent_meta = fit_arrays(
            self.source, self.job, self.model_seed, self.label_q, self.supported, trace=False, verify_rng=True,
        )
        original = train_replay_group(
            self.source.dataset, self.source.schedule, BASE_CONFIG, gamma=ENVIRONMENT["gamma"],
            model_seed=self.model_seed,
            conditions=[TrainCondition("reference", "dqn", "huber", 1., tuple(self.job["checkpoints"]))],
        ).results["reference"]
        self.assertEqual(traced_meta, silent_meta)
        self.assertEqual(traced_meta["observed_prefix_sha256"],
                         _expected_consumption(self.source, self.job["checkpoints"]))
        for key, value in silent.items():
            np.testing.assert_array_equal(traced[key], value, err_msg=key)
        for saved, trace in (("q_samples", "online_start_q"), ("target_q_samples", "target_start_q")):
            expected = np.stack([getattr(c, saved)[:, :4] for c in original.checkpoints.values()])
            np.testing.assert_array_equal(traced[saved], expected)
            np.testing.assert_array_equal(traced[trace][-1], expected[-1, :, 0])
        np.testing.assert_array_equal(traced["trace_updates"], np.arange(21, 41))

    def test_direct_update_detaches_labels_and_updates_target_after_adam(self):
        agent, initial = _build_agent(5, ENVIRONMENT["gamma"], BASE_CONFIG,
                                      TrainCondition("direct", "dqn", "huber", 1., (1,)), self.model_seed)
        batch = _replay_buffer(self.source.dataset, self.source.schedule).batch(
            self.source.schedule.minibatch_indices[0], agent.device,
        )
        q = torch.as_tensor(self.label_q.copy(), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "detached"):
            _direct_update(agent, batch, q.clone().requires_grad_(True))
        before = tuple(p.detach().clone() for p in agent.target.trainable.parameters())
        original_label = q.clone()
        _direct_update(agent, batch, q)
        _assert_gradient_ownership(agent)
        torch.testing.assert_close(q, original_label, atol=0, rtol=0)
        self.assertTrue(any(not torch.equal(b, p) for b, p in zip(before, agent.online.trainable.parameters())))
        for old, target, online in zip(before, agent.target.trainable.parameters(),
                                       agent.online.trainable.parameters(), strict=True):
            expected = old.mul(.95).add(.05 * online.detach())
            torch.testing.assert_close(target, expected, atol=0, rtol=0)
        for network in (agent.online, agent.target):
            with torch.no_grad():
                np.testing.assert_array_equal(network.prior(torch.eye(5)).numpy(), initial["prior_q_samples"])
        np.testing.assert_array_equal(initial["initial_q_samples"], initial["initial_target_q_samples"])
        self.assertLessEqual(np.abs(label_scores(
            self.source, self.label_q, self.supported, ENVIRONMENT["gamma"],
        )).max(), LABEL_SCORE_ATOL)

    def test_unsupported_head_prevents_direct_fit_but_keeps_standard_fit(self):
        dataset = self.source.dataset
        mask = self.source.schedule.masks.copy()
        mask[(dataset.states == 0) & (dataset.actions == 0), 0] = 0
        source = CReplay(dataset, FixedReplaySchedule(mask, self.source.schedule.minibatch_indices),
                         self.source.row_ids)
        q, support = labels(source, "huber1")
        self.assertFalse(support[0])
        self.assertTrue(support[1:].all())
        self.assertTrue(np.isnan(q[0]).all())
        arrays, direct = fit_arrays(source, {**self.job, "arm": "D"}, self.model_seed, q, support)
        self.assertEqual(direct["status"], "unsupported")
        self.assertEqual(direct["optimizer_steps"], 0)
        self.assertNotIn("q_samples", arrays)
        _, standard = fit_arrays(source, self.job, self.model_seed, q, support, trace=False)
        self.assertEqual(standard["status"], "completed")

    def test_valid_shard_reuse_and_corrupt_marker_or_payload(self):
        _, initialized = _build_agent(
            5, ENVIRONMENT["gamma"], BASE_CONFIG, TrainCondition("marker", "dqn", "huber", 1., (1,)),
            self.model_seed,
        )
        dataset = {**describe(self.source), "dataset_id": self.job["dataset_id"], "model_seed": self.model_seed,
                   "initial_sha256": {key: _sha256(initialized[key]) for key in INITIAL},
                   "consumed_prefix_sha256": _expected_consumption(self.source, self.job["checkpoints"])}
        digest = "0" * 64
        with tempfile.TemporaryDirectory() as temporary, patch(
            "src.cliff_trap_boundary_d3_train.replay", return_value=self.source,
        ):
            root = Path(temporary)
            (root / "shards").mkdir()
            payload, marker = files(root, self.job)
            self.assertIsNone(inspect(root, self.job, dataset, digest))
            done = fit(root, self.job, dataset, digest)
            self.assertEqual(inspect(root, self.job, dataset, digest), done)
            with self.assertRaises(FileExistsError):
                fit(root, self.job, dataset, digest)
            marker.write_text("{}")
            with self.assertRaisesRegex(ValueError, "invalid shard"):
                inspect(root, self.job, dataset, digest)
            payload.write_bytes(b"not a numeric NPZ")
            bad_digest = hashlib.sha256(payload.read_bytes()).hexdigest()
            marker.write_text(json.dumps({**done, "result_sha256": bad_digest}))
            with self.assertRaisesRegex(ValueError, "invalid shard"):
                inspect(root, self.job, dataset, digest)
            marker.unlink()
            self.assertIsNone(inspect(root, self.job, dataset, digest))
