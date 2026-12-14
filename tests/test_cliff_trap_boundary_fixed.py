import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from src.cliff_trap_boundary_fixed import INPUT_FILES, run_fixed


ARCHIVE = Path(__file__).resolve().parents[1] / "results/fixed_replay/cliff_trap_v1"


class FixedReplayBoundaryTests(unittest.TestCase):
    def test_archived_predictions_are_counted_once_per_learner(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            result = run_fixed(ARCHIVE, output)
            self.assertEqual(result["verified_datasets"], 24)
            self.assertEqual(result["verified_replay_schedules"], 24)
            self.assertEqual(result["masked_heads_with_undefined_solution"], 0)
            mse = result["start_agreement"]["natural"]["mse"]
            self.assertEqual((mse["masked_start_matches"], mse["masked_defined"]), (19, 20))
            lead = result["constructed_8_of_800_mse"]
            self.assertEqual((lead["masked_start_action"], lead["masked_start_advance_votes"]), (0, 6))
            self.assertEqual((lead["learned_start_action"], lead["learned_start_advance_votes"]), (1, 7))
            self.assertLess(lead["masked_start_gap"], 0)
            self.assertGreater(lead["learned_start_gap"], 0)

            with (output / "fixed_start_comparisons.csv").open(newline="") as file:
                constructed = [row["run_id"] for row in csv.DictReader(file) if row["arm"] == "constructed"]
            self.assertEqual(len(constructed), 12)
            self.assertEqual(len(set(constructed)), 12)
            with (output / "fixed_true_game_scores.csv").open(newline="") as file:
                shown = {(row["run_id"], float(row["evaluation_probability"])) for row in csv.DictReader(file)
                         if row["arm"] == "constructed"}
            self.assertEqual(shown, {(run_id, p) for run_id in constructed for p in (0.005, 0.02)})

    def test_modified_dataset_and_schedule_hashes_are_rejected(self):
        with TemporaryDirectory() as directory:
            copied = Path(directory)
            for name in INPUT_FILES[1:]:
                shutil.copyfile(ARCHIVE / name, copied / name)
            for field in ("dataset_sha256", "schedule_sha256"):
                with self.subTest(field=field):
                    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
                    manifest["completed_datasets"][0][field] = "0" * 64
                    (copied / "manifest.json").write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, f"regenerated {field}"):
                        run_fixed(copied, copied)


if __name__ == "__main__":
    unittest.main()
