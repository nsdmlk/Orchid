import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from src.cliff_trap_boundary_b_design import ideal_q
from src.cliff_trap_boundary_c_metrics import (
    ARCHITECTURES, VARIANTS, _describe_cells, _expected_replay_counts, _greedy, _strict_evidence, analyze_metrics,
)


class CliffTrapCMetricsTests(unittest.TestCase):
    def test_mean_q_decides_even_when_a_majority_votes_the_other_way(self):
        q = np.zeros((10, 5, 2), dtype=np.float32)
        q[:6, 0, 1] = .3
        q[6:, 0, 1] = -1.0
        gap, policy, votes = _greedy(q, 0.0)
        self.assertLess(gap, 0.0)
        self.assertEqual(policy[0], 0)
        self.assertEqual(votes.sum(), 6)

    def test_strict_joint_evidence_excludes_mse_ties_and_unsupported_heads(self):
        mse, huber = np.full(10, -.001), np.full(10, .001)
        supported = np.ones(10, dtype=bool)
        evidence = _strict_evidence(mse, huber, supported, 1e-10)
        self.assertTrue(evidence["all_ten_strict_joint_ideal"])
        mse[0] = 0
        evidence = _strict_evidence(mse, huber, supported, 1e-10)
        self.assertTrue(evidence["all_ten_joint_ideal"])
        self.assertFalse(evidence["all_ten_strict_joint_ideal"])
        supported[1] = False
        evidence = _strict_evidence(mse, huber, supported, 1e-10)
        self.assertFalse(evidence["all_ten_joint_ideal"])

    def test_no_covered_decisions_leaves_conditional_error_undefined(self):
        row = {"action": 1, "confidence": .5, "oracle_wrong": True,
               "covered_unanimous": False, "wrong_unanimous": False, "covered_ge9": False, "wrong_ge9": False}
        result, = _describe_cells([row], ())
        self.assertEqual(result["coverage_ge9"], 0.)
        self.assertEqual(result["joint_wrong_ge9"], 0.)
        self.assertIsNone(result["conditional_wrong_ge9"])

    def test_repeated_and_masked_out_events_do_not_count_as_extra_unique_events(self):
        hazard = np.array([1, 1, 0], dtype=bool)
        event = np.array([1, 0, 0], dtype=bool)
        masks = np.array([[1, 0], [0, 1], [1, 1]])
        source = SimpleNamespace(
            dataset=SimpleNamespace(size=3, hazard_mask=hazard, catastrophe_mask=event),
            schedule=SimpleNamespace(masks=masks, minibatch_indices=np.array([[0, 0, 1, 2], [0, 1, 2, 2]])),
        )
        observed = _expected_replay_counts(source, 1)
        np.testing.assert_array_equal(observed["head_event_replay_count"], [2, 0])
        np.testing.assert_array_equal(observed["head_unique_event_trained"], [1, 0])
        np.testing.assert_array_equal(observed["head_hazard_replay_count"], [2, 1])
        np.testing.assert_array_equal(observed["head_unique_hazard_trained"], [1, 1])
        np.testing.assert_array_equal(observed["head_replay_count"], [3, 2])
        self.assertEqual(observed["replay_count"], 4)

    def test_saved_dataset_supports_the_joint_ideal_and_unanimously_wrong_huber(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "shards").mkdir()
            support = np.full((4, 2, 10), 100)
            support[3, 1] = 400
            retained = np.full(10, 8)
            dataset = {
                "dataset_id": "tiny-test", "base_block": 0, "pair_id": None, "p": .020, "N": 800,
                "event_count": 16, "head_support": support.tolist(), "head_event_count": retained.tolist(),
                "head_hazard_count": support[3, 1].tolist(),
            }
            jobs, forecasts = [], []
            for variant, cutoff in zip(VARIANTS, (1, 20, None), strict=True):
                q = ideal_q(.020, cutoff)
                forecasts.append(q)
                for arch in ARCHITECTURES:
                    job_id = f"{variant}-{arch}"
                    jobs.append({"job_id": job_id, "dataset_id": "tiny-test", "variant": variant,
                                 "architecture": arch, "checkpoints": [750]})
                    np.savez(root / "shards" / f"{job_id}.npz",
                             updates=[750], q_samples=np.tile(q.astype(np.float32), (1, 10, 1, 1)),
                             head_pair_support=support, head_hazard_count=support[3, 1], head_event_count=retained,
                             head_hazard_replay_count=np.full((1, 10), 8), head_event_replay_count=np.full((1, 10), 3),
                             head_replay_count=np.full((1, 10), 16), head_unique_hazard_trained=np.full((1, 10), 5),
                             head_unique_event_trained=np.full((1, 10), 2), hazard_replay_count=[20],
                             event_replay_count=[5], replay_count=[750 * 64],
                             backup_residuals=np.zeros((1, 10, 4, 2)), backup_scores=np.zeros((1, 10, 4, 2)))
            (root / "protocol.json").write_text(json.dumps({"datasets": [dataset], "jobs": jobs}))
            cfg = {"environment": {"corridor_length": 4, "gamma": .95, "safe_reward": .2, "success_reward": 1.,
                                   "catastrophe_mean": 10., "loss_distribution": "constant"}}
            (root / "resolved_config.json").write_text(json.dumps(cfg))
            np.savez(root / "forecasts.npz", dataset_id=["tiny-test"] * 3, variant=VARIANTS,
                     pooled_q=np.stack(forecasts), masked_q=np.repeat(np.stack(forecasts)[:, None], 10, axis=1))
            draw_counts = {
                "head_hazard_replay_count": np.full(10, 8), "head_event_replay_count": np.full(10, 3),
                "head_replay_count": np.full(10, 16), "head_unique_hazard_trained": np.full(10, 5),
                "head_unique_event_trained": np.full(10, 2), "hazard_replay_count": 20,
                "event_replay_count": 5, "replay_count": 750 * 64,
            }
            with patch("src.cliff_trap_boundary_c_metrics.replay"), patch(
                "src.cliff_trap_boundary_c_metrics._expected_replay_counts", return_value=draw_counts,
            ):
                endpoints, summary = analyze_metrics(root)
            self.assertEqual(len(endpoints), 6)
            dqn = next(r for r in endpoints if r["architecture"] == "dqn" and r["variant"] == "huber1")
            self.assertTrue(dqn["wrong_unanimous"])
            self.assertAlmostEqual(dqn["policy_loss"], .685798109487)
            for cell in summary["evidence_cells"]:
                self.assertEqual(cell["datasets_joint_ideal_and_fitted_huber1_wrong_unanimous"], 1)
                self.assertEqual(cell["fitted_huber1_wrong_unanimous_given_all_heads_trained_catastrophe"], 1.)
                self.assertEqual(cell["paired_fitted_huber20_advance_given_joint_ideal"], 0.)
            with (root / "analysis/per_head_start.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 60)
