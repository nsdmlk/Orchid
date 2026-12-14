"""Replay substitution, input integrity, and checked resume for 04D4."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.run_cliff_trap_boundary_b import file_sha256, write_json, write_npz
from scripts.run_cliff_trap_boundary_d4 import _run_all
from src.cliff_trap_boundary_d4_inputs import checked_pair, pair_plan, rebuilt_pair, smoke_record, substitute


class PairedInputsTests(unittest.TestCase):
    def test_substitution_is_reversible_and_only_changes_terminal_rewards(self):
        original, changed, checks = rebuilt_pair(smoke_record([]), (12, 24, 40), archived=False)
        self.assertGreater(checks["event_count"], 0)
        self.assertGreater(checks["event_rows_drawn"]["40"], 0)
        np.testing.assert_array_equal(original.dataset.rewards != changed.dataset.rewards,
                                      original.dataset.catastrophe_mask)
        self.assertFalse(np.shares_memory(original.dataset.rewards, changed.dataset.rewards))
        self.assertEqual(changed.dataset.rewards.dtype, original.dataset.rewards.dtype)
        self.assertIs(changed.schedule, original.schedule)
        self.assertIs(changed.row_ids, original.row_ids)
        self.assertFalse(original.row_ids.flags.writeable)
        self.assertFalse(original.dataset.rewards.flags.writeable)
        self.assertNotEqual(checks["expected_prefix_sha256"]["10"], checks["expected_prefix_sha256"]["40"])
        self.assertEqual(checks["expected_reward_independent_sha256"]["10"],
                         checks["expected_reward_independent_sha256"]["40"])
        self.assertEqual(substitute(changed, -40, -10).dataset.sha256, original.dataset.sha256)
        with self.assertRaisesRegex(ValueError, "constant-loss"):
            substitute(changed, -10, -40)

    def test_zero_event_input_keeps_full_and_consumption_hashes(self):
        record = {**smoke_record([]), "p": 0.}
        _, _, checks = rebuilt_pair(record, (12, 24, 40), archived=False)
        self.assertEqual(checks["event_count"], 0)
        for field in ("full_transition_sha256", "expected_prefix_sha256"):
            self.assertEqual(checks[field]["10"], checks[field]["40"])

    def test_receive_resume_and_detect_tamper_without_launching_a_fit(self):
        block = {"base_block": 99, "checks": {"frozen": True}}
        pairs = pair_plan([block], (1,), 1)
        protocol, digest = {"blocks": [block], "pairs": pairs}, "a" * 64
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pair in pairs:
                saved = root / "pairs" / pair["pair_id"]
                saved.mkdir(parents=True)
                write_npz(saved / "trace.npz", data=np.array([0]))
                write_json(saved / "metadata.json", {
                    **pair, "input_checks": block["checks"], "status": "completed", "wall_seconds": 1.,
                })
                write_json(saved / "receipt.json", {
                    "pair_id": pair["pair_id"], "protocol_sha256": digest, "freeze_commit": None,
                    "metadata_sha256": file_sha256(saved / "metadata.json"),
                    "trace_sha256": file_sha256(saved / "trace.npz"),
                })
            with patch("scripts.run_cliff_trap_boundary_d4.ProcessPoolExecutor") as pool:
                report = _run_all(root, protocol, digest, None, 1)
                pool.assert_not_called()
            self.assertTrue(all(row["checked_resume"] for row in report["pairs"]))
            with self.assertRaisesRegex(ValueError, "receipt"):
                checked_pair(saved, protocol_sha256="b" * 64, freeze_commit=None)
            with (saved / "trace.npz").open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "receipt"):
                _run_all(root, protocol, digest, None, 1)
