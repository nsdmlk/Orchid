"""Independent policy and clipped-backup verification for the paired-cost study."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.cliff_trap_boundary_c_inputs import CReplay
from src.cliff_trap_boundary_d4_oracle import (
    A, COSTS, C_SWITCH, D_SWITCH_AT_40, GAMMA, IDEAL_ATOL, P, S, ideal_policy, solve_ideal,
    solve_masked_ideal, tie_score, true_policy_oracles, verify_transitions, write_oracle_evidence,
)
from src.fixed_replay import FixedReplaySchedule, generate_cliff_trap_dataset


class CliffTrapPenaltyOracleTests(unittest.TestCase):
    def fixture(self, events: int) -> CReplay:
        settings = {"catastrophe_prob": .123, "loss_distribution": "constant"}
        dataset = generate_cliff_trap_dataset(settings, hazard_visits=8, other_visits=2,
                                              data_seed=404123, catastrophe_count=events)
        masks = np.ones((dataset.size, 4), dtype=np.float32)
        masks[(dataset.states == 1) & (dataset.actions == 0), 1] = 0
        masks[dataset.catastrophe_mask, 2] = 0
        masks[dataset.hazard_mask, 3] = 0
        schedule = FixedReplaySchedule(masks, np.zeros((1, 1), dtype=np.int64))
        return CReplay(dataset, schedule, np.arange(dataset.size))

    def test_all_true_policies_reset_termination_and_tie(self):
        oracles, rows = true_policy_oracles()
        for cost in oracles:
            self.assertEqual(len(oracles[cost].values_by_policy), 16)
            self.assertAlmostEqual(oracles[cost].values_by_policy["0000"], S)
        self.assertEqual(len(rows), 80)
        self.assertAlmostEqual(C_SWITCH, 22.1193760023)
        self.assertAlmostEqual(oracles[C_SWITCH].values_by_policy["1111"], S, places=11)
        for key, reference in zip(COSTS, (4.2740690468, 3.5956453885), strict=True):
            self.assertAlmostEqual(oracles[key].values_by_policy["1111"], reference, places=9)
        self.assertEqual(verify_transitions()["checked_sampler_paths"], 40)
        self.assertEqual(ideal_policy(solve_ideal(C_SWITCH, P, None).q)[0], "0")

    def test_population_cutoffs_and_reported_ties(self):
        self.assertAlmostEqual(tie_score(C_SWITCH, P, None), 0., places=14)
        self.assertAlmostEqual(tie_score(40., P, D_SWITCH_AT_40), 0., places=14)
        self.assertEqual(solve_ideal(40., P, D_SWITCH_AT_40).policy[0], "0")
        self.assertEqual(solve_ideal(40., P, D_SWITCH_AT_40 - 1e-4).policy[0], "1")
        self.assertEqual(solve_ideal(40., P, D_SWITCH_AT_40 + 1e-4).policy[0], "0")
        np.testing.assert_array_equal(solve_ideal(10., P, 1.).q, solve_ideal(40., P, 1.).q)
        for cost in COSTS:
            np.testing.assert_array_equal(solve_ideal(cost, P, 64.).q, solve_ideal(cost, P, None).q)
        self.assertEqual(solve_ideal(40., P, 20.).policy[0], "1")
        q = np.zeros((4, 2), dtype=np.float64)
        q[0, 1] = IDEAL_ATOL
        self.assertEqual(ideal_policy(q), "0000")

    def test_flat_root_and_exact_action_maximization(self):
        self.assertEqual(tie_score(40., .5, A / 2), 0.)
        flat = solve_ideal(40., .5, A / 2)
        self.assertAlmostEqual(flat.q[3, 1], (1 + GAMMA * S - 40.) / 2.)
        self.assertEqual(flat.policy, "0000")
        # Maximization must permit advance followed by an intermediate safe reset.
        intermediate_safe = solve_ideal(40., .02, 20.)
        self.assertEqual(intermediate_safe.policy, "0011")
        self.assertEqual(intermediate_safe.q[0, 1], GAMMA * intermediate_safe.q[1, 0])

    def test_unique_retained_frequency_missing_pairs_and_no_event(self):
        source = self.fixture(events=2)
        small, large = (solve_masked_ideal(source, cost, 64.) for cost in COSTS)
        np.testing.assert_array_equal(small.supported, [True, False, True, False])
        np.testing.assert_array_equal(small.hazard_counts, [8, 8, 6, 0])
        np.testing.assert_array_equal(small.event_counts, [2, 2, 0, 0])
        np.testing.assert_array_equal(small.q[0], solve_ideal(10., .25, 64.).q)
        self.assertFalse(np.array_equal(small.q[0], large.q[0]))
        self.assertTrue(np.isnan(small.q[[1, 3]]).all())
        np.testing.assert_array_equal(large.q[2], small.q[2])
        no_event = self.fixture(events=0)
        np.testing.assert_array_equal(solve_masked_ideal(no_event, 10., 64.).q,
                                      solve_masked_ideal(no_event, 40., 64.).q)

    def test_packaged_ideal_arrays_keep_block_axes_and_unsupported_heads(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            evidence = write_oracle_evidence(root, {7: self.fixture(events=1)}, production=False)
            self.assertFalse(evidence["all_masked_ensembles_supported"])
            self.assertEqual(evidence["optimizer_steps"], 0)
            with np.load(root / "masked_ideal_q.npz", allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["block"], [7])
                np.testing.assert_array_equal(arrays["cutoff"], [1., 20., 64., np.inf])
                self.assertEqual(arrays["q"].shape, (1, 2, 4, 4, 4, 2))
                self.assertTrue(np.isnan(arrays["q"][0, :, :, 1]).all())


if __name__ == "__main__":
    unittest.main()
