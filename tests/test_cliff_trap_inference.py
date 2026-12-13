import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.run_cliff_trap import ROOT, build_jobs, run_job
from scripts.verify_cliff_trap_inference import verify_model_artifact


class CliffTrapInferenceTests(unittest.TestCase):
    def test_opt_in_weights_restore_final_predictions_without_changing_training(self):
        config = json.loads((ROOT / "configs/cliff_trap.yaml").read_text())
        config["grid"]["seeds"] = [0]
        config["training"].update(n_episodes=4, max_steps=10, eval_checkpoints=[2, 4])
        config["agent"].update(n_heads=3, hidden_dim=8, batch_size=8)
        job = build_jobs(config)[0]
        run_id = job["run_id"]
        with TemporaryDirectory() as directory:
            original = Path(directory) / "original"
            original.mkdir()
            export = Path(directory) / "export"
            export.mkdir()
            original_rows = run_job(job, str(original))
            export_rows = run_job({**job, "save_inference": True}, str(export))

            self.assertEqual(sorted(path.name for path in original.iterdir()), [f"{run_id}.npz"])
            self.assertEqual(json.dumps(original_rows), json.dumps(export_rows))
            with (
                np.load(original / f"{run_id}.npz", allow_pickle=False) as first,
                np.load(export / f"{run_id}.npz", allow_pickle=False) as second,
            ):
                self.assertEqual(first.files, second.files)
                for field in first.files:
                    np.testing.assert_array_equal(first[field], second[field])

            verification = verify_model_artifact(export, job)
            self.assertTrue(verification["q_bitwise_equal"])
            self.assertEqual(verification["q_max_abs_difference"], 0.0)
            self.assertGreater(verification["online_training_wall_seconds"], 0.0)
            with (export / f"{run_id}.pt").open("ab") as file:
                file.write(b"altered")
            with self.assertRaisesRegex(ValueError, "weights_sha256"):
                verify_model_artifact(export, job)
