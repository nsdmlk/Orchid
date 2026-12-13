"""Regression checks for companion audit joins and exposure denominators."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.cliff_trap_boundary_d_companion import (
    _comparison_summary, _evidence_group, _index, _input_hashes,
)


class TestBoundaryDCompanion(unittest.TestCase):
    def test_rejects_duplicate_game_without_merging_distinct_games(self):
        low = {"history_id": "same_fit", "p": .005}
        high = {"history_id": "same_fit", "p": .02}
        self.assertEqual(len(_index([low, high], ("history_id", "p"))), 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _index([low, high, low], ("history_id", "p"))

    def test_zero_events_and_zero_exposure_keep_distinct_denominators(self):
        abstention = {
            "abstained": True, "k": 0, "N": 0, "reference_start_correct": None,
            "reference_policy_value_loss": None, "learner_start_correct": False, "learner_policy_value_loss": 1.0,
        }
        covered = {
            "abstained": False, "k": 0, "N": 30, "reference_start_correct": True,
            "reference_policy_value_loss": 0.0, "learner_start_correct": True, "learner_policy_value_loss": 0.0,
        }
        self.assertNotEqual(_evidence_group(abstention), _evidence_group(covered))
        self.assertIsNone(_comparison_summary([abstention])["learner_mean_policy_loss_covered"])
        result = _comparison_summary([abstention, covered])
        self.assertEqual(result["abstentions"], 1)
        self.assertEqual(result["covered"], 1)
        self.assertEqual(result["zero_events_after_visits"], 1)
        self.assertEqual(result["reference_correct_covered"], 1)
        self.assertEqual(result["learner_mean_policy_loss_covered"], 0.0)
        self.assertEqual(result["learner_mean_policy_loss_all"], 0.5)

    def test_audited_hash_resolves_against_explicit_archive_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive_file = root / "evaluations.csv"
            archive_file.write_bytes(b"archive\n")
            key = "results/fixed_replay/cliff_trap_v1/evaluations.csv"
            audit = {"archive_sha256": {key: sha256(archive_file.read_bytes()).hexdigest()}}
            rows = _input_hashes({"fixed": (root, [archive_file])}, audit)
            self.assertEqual(rows[0]["relative_path"], "evaluations.csv")
            self.assertTrue(rows[0]["verified_against_04a"])
            archive_file.write_bytes(b"changed\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                _input_hashes({"fixed": (root, [archive_file])}, audit)


if __name__ == "__main__":
    unittest.main()
