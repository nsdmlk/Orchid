"""Check nested data identities and uninterrupted continuation prefixes."""

from dataclasses import replace
import unittest

import numpy as np
import torch

from scripts.run_cliff_trap_boundary_b import _expected_consumption
from scripts.run_cliff_trap_boundary_c import _unique_used
from src.cliff_trap_boundary_b_train import TrainCondition, train_replay_group
from src.cliff_trap_boundary_c_inputs import BASE_CONFIG, P_LOW, P_HIGH, plan, replay, verify_design


class CliffTrapCDesignTests(unittest.TestCase):
    def test_production_grid_and_pair_ids(self):
        datasets, jobs = plan()
        self.assertEqual(len(datasets), 90)
        for arch in ("dqn", "table"):
            fits = [job for job in jobs if job["architecture"] == arch]
            self.assertEqual(len(fits), 270)
            self.assertEqual(sum(job["checkpoints"][-1] == 12000 for job in fits), 90)
            self.assertEqual(sum(job["checkpoints"][-1] for job in fits), 1_620_000)
        self.assertEqual(sum(row["p"] == P_HIGH for row in datasets), 60)
        self.assertEqual(sum(row["p"] == P_LOW for row in datasets), 30)
        self.assertEqual(sum(row["pair_id"] is not None for row in datasets), 60)

    def test_actual_data_and_schedule_pairing(self):
        datasets, _ = plan(smoke=True)
        outputs = verify_design(datasets)
        self.assertEqual(outputs["cross_hazard_pairs"], 3)
        self.assertEqual(outputs["nested_dataset_comparisons"], 4)
        for row in datasets:
            alt = replay(row)
            self.assertEqual(4 * alt.dataset.size, 11 * row["N"])
        bad = [dict(row) for row in datasets]
        bad[1]["mask_seed"] ^= 1
        with self.assertRaises((AssertionError, ValueError)):
            verify_design(bad)

    def test_short_and_extended_fits_have_same_prefix_and_replay_proof(self):
        torch.set_num_threads(1)
        datasets, _ = plan(smoke=True)
        source = replay(datasets[0])
        config = replace(BASE_CONFIG, hidden_dim=8)
        for arch in ("dqn", "table"):
            conditions = [TrainCondition("short", arch, "huber", 1., (1, 2)),
                          TrainCondition("extended", arch, "huber", 1., (1, 2, 3, 4))]
            trained = train_replay_group(source.dataset, source.schedule, config, gamma=.95,
                                         model_seed=datasets[0]["model_seed"], conditions=conditions).results
            long = trained["extended"]
            np.testing.assert_array_equal(trained["short"].checkpoints[2].q_samples, long.checkpoints[2].q_samples)
            self.assertEqual(_expected_consumption(source, [1, 2, 3, 4]),
                             {str(step): snap.prefix_sha256 for step, snap in long.checkpoints.items()})
            hazard, events = _unique_used(source, 4)
            self.assertTrue((hazard >= events).all())
            self.assertTrue((events <= long.checkpoints[4].replay["catastrophe_head_draws"]).all())
