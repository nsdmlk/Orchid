"""Check the frozen paired readout rules without running production fits."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.cliff_trap_boundary_d3_analysis import _action_pair, _dict_index, _window_metrics
from src.cliff_trap_boundary_d3_design import p_mcnemar, planning_power
from src.cliff_trap_boundary_d3_metrics import (
    bootstrap_blocks, contrast, coverage, endpoint_metrics, ideal_start, pair_blocks,
    policy_oracles, start_metrics,
)
from src.cliff_trap_boundary_d3_train import TRACE_NAMES
from src.cliff_trap_boundary_c_inputs import ENVIRONMENT


class ReadoutRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.oracles, cls.oracle_rows = policy_oracles(ENVIRONMENT, [.005, .02])

    def test_ties_and_support_for_the_ensemble_choice(self):
        values = np.zeros((3, 10, 2), dtype=np.float32)
        values[1, :5, 1] = 1
        values[1, 5:, 0] = 1
        values[2, :5, 1] = 2
        values[2, 5:, 0] = 1
        metrics = start_metrics(values, np.zeros(10), self.oracles[.02])
        np.testing.assert_array_equal(metrics["action"], [0, 0, 1])
        np.testing.assert_array_equal(metrics["support_votes"], [10, 5, 5])
        np.testing.assert_array_equal(metrics["wrong"], [False, False, True])
        np.testing.assert_array_equal(metrics["advance_votes"], [0, 5, 5])
        np.testing.assert_array_equal(metrics["correct_unanimous"], [True, False, False])
        with self.assertRaises(ValueError):
            start_metrics(values.astype(np.float64), np.zeros(10), self.oracles[.02])

    def test_ideal_tolerance_and_missing_support(self):
        q = np.zeros((10, 4, 2), dtype=np.float64)
        supported = np.ones(10, dtype=np.bool_)
        q[0, 0, 1] = 1e-10
        q[1, 0, 1] = 2e-10
        supported[2] = False
        q[2] = np.nan
        gap, choice = ideal_start(q, supported)
        np.testing.assert_array_equal(choice[:3], [0., 1., np.nan])
        self.assertTrue(np.isnan(gap[2]))
        values = np.zeros((10, 4, 2), dtype=np.float32)
        fallback, _ = endpoint_metrics(values, q, supported, gap, self.oracles[.02])
        self.assertEqual(fallback["label_supported_heads"], 9)
        q[:] = np.nan
        supported[:] = False
        gap, _ = ideal_start(q, supported)
        fallback, _ = endpoint_metrics(values, q, supported, gap, self.oracles[.02])
        self.assertIsNone(fallback["head_gap_mae"])
        self.assertIsNone(fallback["mean_active_q_mae"])
        self.assertEqual(fallback["action"], 0)

    def test_whole_policy_loss_separate_from_start_regret(self):
        self.assertEqual(len(self.oracle_rows), 32)
        q = np.zeros((10, 4, 2), dtype=np.float32)
        q[:, 0, 1] = 1
        outcome, _ = endpoint_metrics(q, q.astype(np.float64), np.ones(10, dtype=bool), np.ones(10),
                                      self.oracles[.02])
        self.assertEqual(outcome["policy"], "1000")
        self.assertTrue(outcome["wrong"])
        self.assertGreater(outcome["policy_loss"], outcome["start_action_regret"])
        self.assertAlmostEqual(outcome["policy_value"], self.oracles[.02].values_by_policy["1000"])

    def test_duration_and_adjacent_flips(self):
        values = np.zeros((4, 10, 2), dtype=np.float32)
        values[[1, 3], :, 1] = 1
        outcome = _window_metrics(start_metrics(values, np.zeros(10), self.oracles[.02]), 3000, 2997)
        self.assertEqual(outcome["wrong_unanimous"], .5)
        self.assertEqual(outcome["last_minus_window_wrong_unanimous"], .5)
        self.assertEqual(outcome["flips"], 3)
        self.assertEqual(outcome["flip_denominator"], 3)
        self.assertEqual(outcome["flip_rate"], 1.)
        self.assertEqual(len(TRACE_NAMES), 4)

    def test_zero_coverage_is_an_undefined_conditional(self):
        rows = [{"unanimous": False, "wrong_unanimous": False, "correct_unanimous": False}]
        report = coverage(rows, "unanimous")
        self.assertEqual(report["unanimous_coverage"], 0)
        self.assertEqual(report["unanimous_joint_wrong_rate"], 0)
        self.assertIsNone(report["unanimous_conditional_error"])


class CompleteBlockAnalysis(unittest.TestCase):
    def test_exact_discordance_power(self):
        self.assertEqual(p_mcnemar(0, 0), 1.)
        self.assertEqual(p_mcnemar(6, 0), .03125)
        self.assertEqual(p_mcnemar(0, 6), .03125)
        self.assertEqual(p_mcnemar(2, 6), .2890625)
        self.assertAlmostEqual(planning_power(20, .35, .05), .455, places=3)
        self.assertAlmostEqual(planning_power(40, .35, .05), .863, places=3)

    def test_direction_and_complete_block_resampling(self):
        idx = bootstrap_blocks([2, 11, 21], 541948, 1000)
        np.testing.assert_array_equal(idx, bootstrap_blocks([2, 11, 21], 541948, 1000))
        outcomes = contrast([1, 1, 0], [0, 1, 0], idx, binary=True)
        reverse = contrast([0, 1, 0], [1, 1, 0], idx, binary=True)
        self.assertEqual(outcomes["difference"], -reverse["difference"])
        self.assertEqual(outcomes["left_only_event"], reverse["right_only_event"])
        with self.assertRaises(ValueError):
            bootstrap_blocks([2, 2, 21], 541948, 1000)
        with self.assertRaises(ValueError):
            bootstrap_blocks([11, 2, 21], 541948, 1000)
        empty = contrast([0, 0, 0], [0, 0, 0], idx, binary=True)
        self.assertTrue(empty["paired_bootstrap_collapsed"])
        self.assertLess(empty["conservative95_low"], 0)
        self.assertGreater(empty["conservative95_high"], 0)
        partly_undefined = contrast([0, None, 0], [0, 0, 0], idx)
        self.assertEqual(partly_undefined["defined_pairs"], 2)
        self.assertIsNone(partly_undefined["paired_bootstrap95_low"])

    def test_pairing_rejects_duplicates_and_incomplete_input(self):
        rows = [{"base_block": 2}, {"base_block": 11}]
        ordered = pair_blocks(rows, rows[::-1])
        self.assertEqual(ordered, list(zip(rows, rows, strict=True)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pair_blocks(rows, rows[:1] * 2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pair_blocks(rows, rows[1:])
        with self.assertRaises(ValueError):
            _dict_index(rows[:1] * 2, "base_block")

    def test_action_flip_names_use_left_minus_right(self):
        advance = {"action": 1, "wrong": True}
        safe = {"action": 0, "wrong": False}
        self.assertTrue(_action_pair(advance, safe)["safe_to_advance"])
        self.assertTrue(_action_pair(safe, advance)["advance_to_safe"])

    def test_prediction_loader_rejects_bad_hash_before_npz_decode(self):
        from src.cliff_trap_boundary_d3_analysis import _load_packed

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "verification.json").write_text('{"predictions_sha256":"incorrect"}', encoding="utf-8")
            predictions = root / "predictions.npz"
            predictions.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "digest"):
                _load_packed(predictions, {}, {}, "")


if __name__ == "__main__":
    unittest.main()
