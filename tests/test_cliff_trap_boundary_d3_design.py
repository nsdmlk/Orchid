"""Verify the prospective 04D3 design without any optimizer steps."""

from __future__ import annotations

import hashlib
import json
from math import comb
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.cliff_trap_boundary_c_inputs import CReplay, verify_design
from src.cliff_trap_boundary_d3_design import (
    BOOTSTRAP_REPLICATES, CHECKPOINTS, CONFIG_FILES, POWER_SCENARIOS, TRACE_START,
    dry_run, freeze, label_score_residuals, labels, load_protocol, p_mcnemar, plan,
    planning_power, replay,
)
from src.fixed_replay import FixedReplaySchedule


class PlanningTests(unittest.TestCase):
    def test_power_matches_unconditional_trinomial_enumeration(self):
        self.assertEqual(p_mcnemar(0, 0), 1.0)
        self.assertEqual(p_mcnemar(4, 4), 1.0)
        self.assertEqual(p_mcnemar(0, 6), .03125)
        self.assertEqual(p_mcnemar(6, 0), .03125)
        self.assertEqual(planning_power(40, 0, 0), 0.0)
        for n in (20, 40):
            for plus, minus in POWER_SCENARIOS:
                expected = 0.0
                for a in range(n + 1):
                    for b in range(n - a + 1):
                        if p_mcnemar(a, b) <= .05:
                            expected += (comb(n, a) * comb(n - a, b) * plus**a * minus**b
                                         * (1 - plus - minus)**(n - a - b))
                self.assertAlmostEqual(planning_power(n, plus, minus), expected, places=13)
        self.assertAlmostEqual(planning_power(20, .35, .05), .455, places=3)
        self.assertAlmostEqual(planning_power(40, .35, .05), .863, places=3)

    def test_production_allocation_and_development_disjointness(self):
        datasets, jobs = plan()
        smoke_datasets, smoke_jobs = plan(smoke=True)
        self.assertEqual((len(datasets), len(jobs)), (50, 120))
        self.assertEqual((len(smoke_datasets), len(smoke_jobs)), (2, 5))
        self.assertEqual(len({j["job_id"] for j in jobs + smoke_jobs}), 125)
        self.assertEqual(
            {(.020, i) for i in range(40)} | {(.005, i) for i in range(10)},
            {(row["p"], row["base_block"]) for row in datasets},
        )
        direct = [j for j in jobs if j["arm"] == "D"]
        self.assertEqual({j["base_block"] for j in direct}, set(range(20)))
        self.assertTrue(all(j["variant"] == "huber1" and "-p0.020" in j["dataset_id"] for j in direct))
        self.assertTrue(all(j["checkpoints"] == list(CHECKPOINTS) and j["trace_start"] == TRACE_START for j in jobs))
        fresh = {value for row in datasets for key, value in row.items() if key.endswith("_seed")}
        dev = {value for row in smoke_datasets for key, value in row.items() if key.endswith("_seed")}
        self.assertEqual((len(fresh), len(dev)), (200, 5))
        self.assertTrue(fresh.isdisjoint(dev))
        self.assertEqual(plan(), (datasets, jobs))
        counts = dry_run()
        self.assertEqual((counts["standard_fits"], counts["direct_fits"], counts["optimizer_steps"]), (100, 20, 360_000))

    def test_actual_paired_replay_and_support(self):
        records = plan(smoke=True)[0]
        self.assertEqual(verify_design(records)["cross_hazard_pairs"], 1)
        high, low = map(replay, records)
        for source in (high, low):
            self.assertEqual(source.dataset.size, 8800)
            self.assertEqual(int(source.dataset.hazard_mask.sum()), 3200)
        np.testing.assert_array_equal(high.schedule.masks, low.schedule.masks)
        np.testing.assert_array_equal(high.schedule.minibatch_indices, low.schedule.minibatch_indices)
        self.assertFalse(np.any(low.dataset.catastrophe_mask & ~high.dataset.catastrophe_mask))
        masks = high.schedule.masks.copy()
        masks[high.dataset.states == 0, 0] = 0
        partial = CReplay(high.dataset, FixedReplaySchedule(masks, high.schedule.minibatch_indices), high.row_ids)
        q, supported = labels(partial, "huber1")
        self.assertFalse(supported[0])
        self.assertTrue(supported[1:].all())
        self.assertTrue(np.isnan(q[0]).all())
        residuals = label_score_residuals(partial, q, supported, 1.0)
        self.assertTrue(np.isnan(residuals[0]).all())
        self.assertTrue(np.isfinite(residuals[1:]).all())
        incorrect = q.copy()
        incorrect[1, 0, 0] += .1
        with self.assertRaisesRegex(ValueError, "clipped-score"):
            label_score_residuals(partial, incorrect, supported, 1.0)


class FreezeTests(unittest.TestCase):
    def test_existing_directory_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "prior-study.txt"
            sentinel.write_text("unchanged", encoding="ascii")
            with self.assertRaises(FileExistsError):
                freeze(root, smoke=True)
            self.assertEqual(sentinel.read_text(encoding="ascii"), "unchanged")

    def test_protocol_and_config_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "smoke"
            protocol = freeze(root, smoke=True)
            self.assertEqual(load_protocol(root), protocol)
            self.assertEqual(set(protocol["config_sha256"]), set(CONFIG_FILES))
            self.assertEqual(protocol["analysis"]["bootstrap_replicates"], BOOTSTRAP_REPLICATES)
            self.assertEqual(protocol["design_verification"]["sizes"], [8800])
            self.assertFalse(protocol["prior_missing_files"])
            self.assertTrue(all(not Path(name).is_absolute() for name in protocol["source_sha256"]))
            cfg = root / "resolved_config.json"
            original_cfg = cfg.read_bytes()
            cfg.write_bytes(original_cfg + b"\n")
            with self.assertRaisesRegex(ValueError, "frozen input changed"):
                load_protocol(root)
            cfg.write_bytes(original_cfg)
            protocol["jobs"][0]["checkpoints"] = [1, 2, 3]
            altered = json.dumps(protocol).encode("utf-8")
            (root / "protocol.json").write_bytes(altered)
            with self.assertRaisesRegex(ValueError, "protocol checksum"):
                load_protocol(root)
            digest = hashlib.sha256(altered).hexdigest()
            (root / "protocol.sha256").write_text(f"{digest}  protocol.json\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "frozen cohort"):
                load_protocol(root)


if __name__ == "__main__":
    unittest.main()
