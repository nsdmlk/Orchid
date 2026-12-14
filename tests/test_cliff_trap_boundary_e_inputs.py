"""Integrity checks for recovered 04B inputs and saved 04D4 saturation evidence."""

from pathlib import Path
import unittest

import numpy as np

from src.cliff_trap_boundary_e_inputs import (
    N_ROWS,
    _consumed_counts,
    _matches,
    audit_inputs,
    audit_saturation,
    canonical_event_rows,
)


ROOT = Path(__file__).resolve().parents[1]


class ArchivedInputTests(unittest.TestCase):
    def test_forced_event_column_order_and_nested_masks(self):
        events, rows, permutation = canonical_event_rows(1777729524, 8)
        large_events, large_rows, other_permutation = canonical_event_rows(1777729524, 16)
        np.testing.assert_array_equal(events, [1660, 1824, 2140, 1983, 2023, 1436, 2094, 1470])
        np.testing.assert_array_equal(rows, [1675, 1826, 1482, 670, 1499, 89, 1409, 1660])
        np.testing.assert_array_equal(permutation[rows], events)
        np.testing.assert_array_equal(large_events[:8], events)
        np.testing.assert_array_equal(large_rows[:8], rows)
        np.testing.assert_array_equal(permutation, other_permutation)
        self.assertFalse(np.all(np.diff(rows) > 0))
        self.assertEqual(canonical_event_rows(1777729524, 0)[1].size, 0)
        with self.assertRaises(ValueError):
            canonical_event_rows(1777729524, 801)

    def test_selection_rejects_other_arms_masks_orders_and_counts(self):
        row = dict(arm="event_count", block=0, mask_design="ordinary", order="", requested_count="8")
        self.assertTrue(_matches(row))
        self.assertTrue(_matches({**row, "order": None}))
        for changes in ({"arm": "primary"}, {"mask_design": "controlled"}, {"order": "original"},
                        {"requested_count": "80"}, {"block": "10"}):
            self.assertFalse(_matches({**row, **changes}), changes)

    def test_consumed_counts_keep_repeated_rows_and_head_masks(self):
        states = np.zeros(N_ROWS, dtype=np.int64)
        actions = np.zeros_like(states)
        terminated = np.zeros_like(states)
        masks = np.zeros((N_ROWS, 2), dtype=np.float32)
        states[3:5], actions[3:5] = 3, 1
        terminated[4] = 1
        masks[[0, 3, 4]] = ([1, 1], [0, 1], [1, 0])
        consumed = _consumed_counts(dict(states=states, actions=actions, terminated=terminated, masks=masks),
                                    np.array([[4, 3, 4], [0, 4, 0]], dtype=np.int64))
        np.testing.assert_array_equal(consumed["head_event_replay_count"], [3, 0])
        np.testing.assert_array_equal(consumed["head_hazard_replay_count"], [3, 1])
        np.testing.assert_array_equal(consumed["head_replay_count"], [5, 3])
        self.assertEqual(consumed["replay_count"], 6)
        self.assertEqual(consumed["hazard_replay_count"], 4)

    def test_rebuild_selected_04b_inputs_and_verify_all_controls(self):
        blocks, evidence = audit_inputs(ROOT)
        self.assertEqual(set(blocks), {(b, k) for b in range(10) for k in (8, 16)})
        self.assertEqual(evidence["provenance"]["controls_per_architecture"], {"dqn": 60, "table": 60})
        self.assertEqual(len(evidence["control_summary"]), 12)
        np.testing.assert_array_equal(blocks[0, 8].event_mask.sum(axis=-1), [1, 4, 6, 2, 1, 3, 6, 6, 4, 3])
        self.assertEqual(evidence["datasets"][0]["consumed_prefix_sha256"]["3000"],
                         "7665975f41778fde6118ce550c2566b42dd5b47a08ea28e2bb1dc2630f4f269c")
        for block in range(10):
            smaller, larger = blocks[block, 8], blocks[block, 16]
            np.testing.assert_array_equal(smaller.event_mask, larger.event_mask[:, :8])
            np.testing.assert_array_equal(smaller.hazard_counts, larger.hazard_counts)
            np.testing.assert_array_equal(smaller.supported, True)
            np.testing.assert_array_equal(larger.supported, True)
        for row in evidence["controls"]:
            self.assertIn(row["huber_delta"], (1.0, 20.0, None))
            self.assertEqual(row["evaluation_p"], row["k"] / 800)
            self.assertEqual(row["online_action"], int(row["online_policy"][0]))
            self.assertEqual(row["target_action"], int(row["target_policy"][0]))

    def test_saved_04d4_saturation_margin(self):
        report = audit_saturation(ROOT)
        self.assertEqual(report["pairs"], 10)
        self.assertEqual(report["active_entries"], 19091)
        self.assertAlmostEqual(report["min_margin_c10"], 8.810625672340393, places=12)
        self.assertAlmostEqual(report["min_margin_c20_over_3"], 5.47729233900706, places=12)
        self.assertAlmostEqual(report["sufficient_severity"], 1.189374327659607, places=12)
        self.assertEqual(min(report["blocks"], key=lambda r: r["min_margin_c10"])["block"], 2)


if __name__ == "__main__":
    unittest.main()
