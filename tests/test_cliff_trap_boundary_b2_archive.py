"""Focused checks of the frozen decision rule and archive key joins."""

import unittest

import numpy as np

from src.cliff_trap_boundary_b2_archive import require_keys, start_decision, unique_index


class BoundaryB2ArchiveTests(unittest.TestCase):
    def test_duplicate_job_checkpoint_is_rejected(self):
        rows = [{"job_id": "same", "updates": 3000}, {"job_id": "same", "updates": 3000}]
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            unique_index(rows, lambda row: (row["job_id"], row["updates"]), "checkpoints")

    def test_extra_and_missing_checkpoint_are_both_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 missing, 1 extra"):
            require_keys({("a", 1000), ("b", 3000)}, {("a", 1000), ("a", 3000)}, "checkpoints")

    def test_near_zero_action_uses_appropriate_tie_rule(self):
        fitted = np.ones((10, 5, 2), dtype=np.float32)
        self.assertEqual(start_decision(fitted, 0.0)["action"], 0)
        self.assertEqual(start_decision(fitted, 0.0)["safe_votes"], 10)
        fitted[:, 0, 1] = np.nextafter(np.float32(1), np.float32(2))
        self.assertEqual(start_decision(fitted, 0.0)["action"], 1)

        empirical = np.zeros((10, 5, 2), dtype=np.float64)
        empirical[:, 0, 1] = 5e-11
        self.assertEqual(start_decision(empirical, 1e-10)["action"], 0)
        self.assertEqual(start_decision(empirical, 1e-10)["advance_votes"], 0)
        self.assertEqual(start_decision(empirical, 0.0)["action"], 1)
