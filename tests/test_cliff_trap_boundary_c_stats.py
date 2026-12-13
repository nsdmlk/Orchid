"""Check paired 04C inference and enforce provenance for hazard comparisons."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.cliff_trap_boundary_c_stats import (
    ARCHITECTURES, BASE_BLOCKS, HIGH, LONG_BLOCKS, LONG_ENDPOINTS, LOW,
    NORMAL_ENDPOINTS, SIZES, VARIANTS, _verify_hazard_pair, analyze_contrasts,
    paired_binary_interval,
)


def _synthetic_grid() -> tuple[list[dict], dict]:
    datasets, rows = [], []
    for p, blocks in BASE_BLOCKS.items():
        for n in SIZES:
            for block in blocks:
                dataset_id = f"p{p:g}-n{n}-b{block:02d}"
                identity = {
                    "dataset_id": dataset_id, "base_block": block,
                    "p": p, "N": n, "pair_id": f"base-{block}" if block < 10 else None,
                }
                datasets.append({
                    **identity, "dataset_sha256": dataset_id,
                    "data_seed": block, "mask_seed": block + 20, "model_seed": block + 40,
                    "row_order_seed": block + 60, "replay_seed": block + 80,
                    "row_order_sha256": f"rows{n}-{block}", "mask_sha256": f"masks{n}-{block}",
                    "batch_prefix_sha256": {str(u): f"batches{n}-{block}-{u}"
                                            for u in NORMAL_ENDPOINTS + LONG_ENDPOINTS},
                })
                for architecture in ARCHITECTURES:
                    for variant in VARIANTS:
                        endpoints = NORMAL_ENDPOINTS
                        if block in LONG_BLOCKS[p] and variant != "mse":
                            endpoints += LONG_ENDPOINTS
                        job = f"{dataset_id}-{architecture}-{variant}"
                        for u in endpoints:
                            wrong = architecture == "dqn" and variant == "huber1" and p == HIGH
                            action = int(p == LOW or wrong)
                            gap = .01 if p == LOW else .006 if action else -.15
                            rows.append({
                                **identity, "job_id": job, "updates": u, "architecture": architecture,
                                "variant": variant, "gap": gap, "action": action, "confidence": 1.,
                                "wrong_unanimous": wrong, "oracle_wrong": wrong, "event_count": round(p*n),
                                "masked_gap": .02 if p == LOW else .015 if variant == "huber1" else -.13,
                                "pooled_gap": .02 if p == LOW else .014 if variant == "huber1" else -.13,
                                "masked_action": int(p == LOW or variant == "huber1"),
                                "policy_loss": .685 if wrong else 0., "one_action_regret": .138 if wrong else 0.,
                            })
    return rows, {"analysis": {"bootstrap_seed": 9, "bootstrap_replicates": 200, "ideal_tie_atol": 1e-10},
                  "datasets": datasets}


class CliffTrap04CStatsTests(unittest.TestCase):
    def test_collapsed_bootstrap_keeps_conservative_exact_bound(self):
        n = 20
        sample = np.tile(np.arange(n), (100, 1))
        result = paired_binary_interval(np.ones(n), np.zeros(n), sample)
        self.assertEqual(result["left_only_event"], n)
        self.assertEqual(result["difference"], 1)
        self.assertEqual(result["paired_bootstrap95_low"], 1)
        self.assertAlmostEqual(result["conservative95_low"], 2 * (.0125 ** (1 / n)) - 1)
        self.assertEqual(result["conservative95_high"], 1)

    def test_paired_draws_preserve_binary_sign(self):
        n = 4
        sample = np.asarray([[0, 1, 2, 3], [1, 1, 1, 1], [2, 2, 2, 2]])
        result = paired_binary_interval(np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), sample)
        self.assertEqual((result["both_event"], result["left_only_event"],
                          result["right_only_event"], result["neither_event"]), (1, 1, 1, 1))
        self.assertEqual(result["difference"], 0.)
        self.assertAlmostEqual(result["paired_bootstrap95_low"], -.95)
        self.assertAlmostEqual(result["paired_bootstrap95_high"], .95)
        self.assertIsNone(result["conservative95_low"])

    def test_same_pair_id_with_unmatched_batch_is_not_a_pair(self):
        rows, protocol = _synthetic_grid()
        low_fit = next(row for row in rows if row["base_block"] == 0 and row["p"] == LOW)
        high_fit = next(row for row in rows if row["base_block"] == 0 and row["p"] == HIGH)
        lookup = {d["dataset_id"]: d for d in protocol["datasets"]}
        lower, higher = (lookup[row["dataset_id"]] for row in (low_fit, high_fit))
        higher["batch_prefix_sha256"]["3000"] = "broken"
        with self.assertRaisesRegex(ValueError, "unverified cross-hazard pairing"):
            _verify_hazard_pair(lower, higher, low_fit, high_fit, 3000)

    def test_full_grid_and_equal_expected_draws_have_correct_denominators(self):
        rows, protocol = _synthetic_grid()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = analyze_contrasts(rows, protocol, output)
            self.assertEqual(result["primary"]["blocks"], 20)
            self.assertEqual(result["primary"]["difference"], 1.)
            self.assertEqual(result["key_growth"]["blocks"], 20)
            self.assertEqual(result["key_growth"]["difference"], 0.)
            self.assertTrue((output / "hazard_pairs.csv").exists())
            matched = [row for row in result["budget_cells"] if row["view"] == "equal_expected_draws"]
            self.assertEqual({row["blocks"] for row in matched}, {5, 10})
            self.assertEqual(len({row["expected_replay_draws_per_row"] for row in matched}), 1)
            first = next(row for row in result["hazard_sensitivity"] if row["updates"] == 3000)
            self.assertEqual(first["paired_blocks"], 10)
            self.assertEqual(first["same_action"], 10)
            self.assertEqual(first["negative_with_same_action"], 10)
            self.assertAlmostEqual(first["population_ideal_gap_change"], -.003555115)
            with self.assertRaisesRegex(ValueError, "duplicate fitted endpoint"):
                analyze_contrasts([*rows, rows[0]], protocol, output)
