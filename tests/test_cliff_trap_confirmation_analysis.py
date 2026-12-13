import csv
import json
from pathlib import Path
import unittest

from scripts.analyze_cliff_trap_confirmation import _archived_run, paired_interval, summarize


PILOT = Path(__file__).resolve().parents[1] / "results" / "cliff_trap_pilot"


def _checkpoint(seed, loss, policy, confidence, value_loss):
    return {
        "panel": "confirmation80", "run_id": f"{loss}_{seed}", "seed": seed,
        "environment_seed": 123 + seed, "episode": 1000, "catastrophe_prob": 0.02,
        "loss_distribution": "constant", "mode": "passive", "loss": loss,
        "start_action": policy[0], "active_policy": json.dumps(policy),
        "start_correct": policy[0] == 0, "n_heads": 10, "start_confidence": confidence,
        "start_advance_votes": round(10 * (confidence if policy[0] else 1 - confidence)),
        "start_safe_votes": round(10 * (1 - confidence if policy[0] else confidence)),
        "start_high_confidence": confidence >= 0.9, "start_action_regret": 0.0,
        "policy_value_loss": value_loss, "hazard_exposures": 30, "catastrophes_seen": 1,
    }


class ConfirmationAnalysisTests(unittest.TestCase):
    def test_pairs_preserve_sign_switches_downstream_and_undefined_rates(self):
        rows = [
            _checkpoint(1002, "huber1", [0, 1, 1, 1], 0.7, 0.0),
            _checkpoint(1000, "huber1", [1, 1, 1, 1], 0.9, 0.6),
            _checkpoint(1001, "huber1", [0, 1, 1, 1], 0.6, 0.0),
            _checkpoint(1002, "mse", [0, 0, 1, 1], 0.5, 0.0),
            _checkpoint(1000, "mse", [0, 0, 1, 1], 0.8, 0.0),
            _checkpoint(1001, "mse", [1, 0, 1, 1], 0.7, 0.2),
        ]
        cells, pairs, comparisons = summarize(rows, bootstrap_resamples=200)

        self.assertEqual([row["seed"] for row in pairs], [1000, 1001, 1002])
        self.assertEqual([row["policy_value_loss_difference"] for row in pairs], [0.6, -0.2, 0.0])
        summary = comparisons[0]
        self.assertEqual(summary["endpoint"], "primary")
        self.assertEqual(summary["right_safe_to_left_advance_n"], 1)
        self.assertEqual(summary["right_advance_to_left_safe_n"], 1)
        self.assertEqual(summary["shared_start_downstream_disagreement_n"], 1)
        self.assertEqual(summary["shared_start_confidence_disagreement_n"], 1)
        self.assertEqual(summary["left_coverage_90_denom"], 3)
        self.assertEqual(summary["left_high_conf_error_90_n"], 1)
        self.assertEqual(summary["left_high_conf_error_90_denom"], 1)
        self.assertEqual(summary["left_high_conf_error_90_rate"], 1.0)
        self.assertEqual(summary["right_coverage_90_n"], 0)
        self.assertEqual(summary["right_high_conf_error_90_denom"], 0)
        self.assertIsNone(summary["right_high_conf_error_90_rate"])
        self.assertEqual(cells[0]["start_head_votes_n"], 30)

    def test_seed_bootstrap_handles_single_seed_and_is_reproducible(self):
        self.assertEqual(paired_interval([0.23], seed=12, resamples=100), (0.23, 0.23))
        lo, hi = paired_interval([-0.2, 0.6, 0.0], seed=9, resamples=1000)
        self.assertLess(lo, (0.6 - 0.2) / 3)
        self.assertGreater(hi, (0.6 - 0.2) / 3)
        self.assertEqual((lo, hi), paired_interval([-0.2, 0.6, 0.0], seed=9, resamples=1000))

    def test_original_pilot_overlap_is_reported_as_a_distinct_cohort(self):
        rows = [
            {**_checkpoint(seed, loss, [0, 1, 1, 1], 0.8, 0.0), "panel": "original160"}
            for seed in range(10) for loss in ("huber1", "mse")
        ]
        _, _, comparisons = summarize(rows, bootstrap_resamples=20)
        self.assertEqual(
            {row["cohort"]: row["paired_seed_n"] for row in comparisons},
            {"original_all": 10, "original_pilot_overlap_0_2": 3, "original_seeds_3_9": 7},
        )
        self.assertEqual({row["endpoint"] for row in comparisons}, {"original"})

    def test_audit_recomputes_start_metrics_from_pilot_archive(self):
        job = json.loads((PILOT / "manifest.json").read_text())["jobs"][0]
        run_id = job["run_id"]
        archive = PILOT / f"{run_id}.npz"
        with (PILOT / "metrics.csv").open(newline="") as stream:
            metrics = [row for row in csv.DictReader(stream) if row["run_id"] == run_id]

        checkpoints = _archived_run(job, "pilot", archive, metrics)
        self.assertEqual([row["episode"] for row in checkpoints], [50, 100, 200])
        self.assertEqual(len(json.loads(checkpoints[-1]["active_policy"])), 4)
        self.assertEqual(
            checkpoints[-1]["start_safe_votes"] + checkpoints[-1]["start_advance_votes"], 10
        )

        metrics[0]["start_action"] = str(1 - int(metrics[0]["start_action"]))
        with self.assertRaisesRegex(ValueError, "start_action mismatch"):
            _archived_run(job, "pilot", archive, metrics)


if __name__ == "__main__":
    unittest.main()
