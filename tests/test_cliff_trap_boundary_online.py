import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.cliff_trap_boundary_online import exact_binomial_interval, run_online


ROOT = Path(__file__).resolve().parents[1] / "results"


class CliffTrapBoundaryOnlineTests(unittest.TestCase):
    def test_exact_binomial_interval_includes_trial_endpoints(self):
        lower, upper = exact_binomial_interval(10, 10)
        self.assertAlmostEqual(lower, 0.025 ** 0.1)
        self.assertEqual(upper, 1.0)
        self.assertEqual(exact_binomial_interval(0, 10)[0], 0.0)
        self.assertAlmostEqual(exact_binomial_interval(0, 10)[1], 1.0 - lower)
        self.assertAlmostEqual(exact_binomial_interval(5, 10)[0], 0.18708602844739855)

    def test_saved_online_reconstructs_pairs_and_separates_vote_thresholds(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = run_online(
                ROOT / "confirmation/cliff_trap_v1", ROOT / "counting_reference/cliff_trap_v1", output,
            )
            self.assertEqual((result["runs"], result["decisions"], result["metric_rows"]), (260, 1560, 3120))
            self.assertEqual(result["fresh_final_runs"], 100)
            primary = result["primary"]
            self.assertEqual(primary["mse_safe_to_huber1_advance_n"], 10)
            self.assertEqual(primary["bootstrap_lower"], primary["bootstrap_upper"])
            self.assertEqual(primary["bootstrap_upper"], primary["mean_policy_value_loss_difference"])
            self.assertAlmostEqual(primary["bootstrap_lower"], 0.6857981095)
            with (output / "online_primary_pairs.csv").open(newline="", encoding="utf-8") as file:
                pairs = list(csv.DictReader(file))
            self.assertEqual([int(row["seed"]) for row in pairs], list(range(1000, 1010)))
            huber = next(
                cell for cell in result["fresh_cells"]
                if cell["catastrophe_prob"] == 0.020 and cell["loss"] == "huber1"
            )
            self.assertEqual(huber["errors_with_at_least_9_votes_n"], 10)
            self.assertEqual(huber["errors_with_10_votes_n"], 7)
            original = next(row for row in result["exploratory_counting"] if row["cohort"] == "original")
            self.assertEqual((original["histories_n"], original["coverage_n"], original["abstentions_n"]),
                             (160, 128, 32))

    def test_missing_optional_counting_keeps_the_online_reconciliation(self):
        missing_code = ModuleNotFoundError(name="src.counting_reference")
        with (
            TemporaryDirectory() as temporary,
            patch("src.cliff_trap_boundary_online._counting_rows", side_effect=missing_code),
        ):
            output = Path(temporary)
            missing_archive = output / "absent_counting_archive"
            result = run_online(ROOT / "confirmation/cliff_trap_v1", missing_archive, output)
            self.assertEqual(result["runs"], 260)
            self.assertEqual(result["missing_counting_code"], "src/counting_reference.py")
            self.assertEqual(result["missing_archived_pilot_counting_inputs"], [
                str(missing_archive / "learner_comparisons.csv"), str(missing_archive / "summary.csv"),
            ])
            self.assertTrue((output / "online_primary_pairs.csv").is_file())
            self.assertFalse((output / "online_counting_final.csv").exists())
