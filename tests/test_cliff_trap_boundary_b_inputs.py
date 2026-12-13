"""Check study cardinality and coupled replay before fitting."""

from pathlib import Path
import unittest

import numpy as np

from scripts.run_cliff_trap_boundary_b import _expected_consumption
from src.cliff_trap_boundary_b_inputs import (
    EXPECTED_COUNTS, assert_coupling, describe_input, generate_input, input_plan,
)
from src.cliff_trap_boundary_b_train import TrainCondition, train_replay_group
from src.agents.bootstrapped_dqn import BootstrappedDQNConfig


ARCHIVE = Path(__file__).resolve().parents[1] / "results/fixed_replay/cliff_trap_v1"


class BoundaryBInputTests(unittest.TestCase):
    def test_grid_and_coupled_inputs(self):
        jobs = input_plan(ARCHIVE)
        self.assertEqual(len(jobs), 1020)
        for arch in ("dqn", "table"):
            for arm, count in EXPECTED_COUNTS.items():
                self.assertEqual(sum(j["architecture"] == arch and j["arm"] == arm for j in jobs), count)
            self.assertEqual(sum(j["architecture"] == arch and j["max_updates"] == 12000
                                 for j in jobs), 6)
        selected = [job for job in jobs if job["architecture"] == "dqn" and job["block"] == 0
                    and job["loss_type"] == "huber"
                    and (job["huber_delta"] == 6.5 or job["arm"] in ("event_count", "natural"))]
        datasets, schedules = {}, {}
        raw = {}
        for job in selected:
            replay = generate_input(job, datasets, schedules)
            job.update(describe_input(replay, job["checkpoints"]))
            raw[job["job_id"]] = replay
        coupling = assert_coupling(selected, datasets)
        self.assertTrue(coupling["nested_event_positions"])
        ordinary, controlled = (next(j for j in selected if j["arm"] == arm)
                                for arm in ("primary", "controlled"))
        self.assertEqual(ordinary["batch_prefix_sha256"], controlled["batch_prefix_sha256"])
        self.assertEqual(ordinary["dataset_sha256"], controlled["dataset_sha256"])
        self.assertEqual(controlled["head_event_count"], [8] * 10)
        self.assertEqual(controlled["head_hazard_count"], [400] * 10)
        self.assertNotEqual(ordinary["mask_sha256"], controlled["mask_sha256"])
        original_replay = raw[ordinary["job_id"]]
        controlled_replay = raw[controlled["job_id"]]
        other = ~original_replay.dataset.hazard_mask
        np.testing.assert_array_equal(original_replay.schedule.masks[other], controlled_replay.schedule.masks[other])
        controlled["batch_prefix_sha256"]["12000"] = "broken"
        with self.assertRaisesRegex(ValueError, "broken schedule prefix"):
            assert_coupling(selected, datasets)

    def test_expected_digest_matches_arrays_received_by_learner(self):
        job = input_plan(ARCHIVE, smoke=True)[0]
        job["max_updates"] = 2
        replay = generate_input(job)
        training = train_replay_group(
            replay.dataset, replay.schedule, BootstrappedDQNConfig(), gamma=.95,
            model_seed=job["model_seed"],
            conditions=[TrainCondition("smoke", "table", "huber", 6.5, (1, 2))],
        )
        self.assertEqual(_expected_consumption(replay, [1, 2]), {
            str(n): snap.prefix_sha256 for n, snap in training.results["smoke"].checkpoints.items()
        })
