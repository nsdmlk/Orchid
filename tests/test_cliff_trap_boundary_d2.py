"""Focused tests for precision, archive identity, and block-level contrasts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.run_cliff_trap_boundary_d2 import compare_tables, sha256
from src.agents.bootstrapped_dqn import BootstrappedQNet
from src.cliff_trap_boundary_c_metrics import META
from src.cliff_trap_boundary_d2_controls import route_empirical_values
from src.cliff_trap_boundary_d2_pairs import (
    _head_geometry, _head_identity, _interval, _share, _synthetic_readout,
)
from src.cliff_trap_boundary_d2_readouts import (
    EXPOSURE_COUNTS, _read_endpoint, empirical_gaps, fitted_readout,
    normalized_hazard_weights, solve_policies,
)
from src.cliff_trap_boundary_d2_report import figure_data
from src.envs.tabular_mdps import make_cliff_trap


def fixture():
    game = make_cliff_trap(catastrophe_prob=.02)
    oracle = solve_policies(game)
    online = np.zeros((10, 5, 2), dtype=np.float32)
    online[:, :4, 1] = np.arange(1, 11)[:, None] / 8
    target = online[:, :, ::-1].copy()
    ideal = online.astype(np.float64) * .5
    fitted, gaps = fitted_readout(online, oracle)
    masked = empirical_gaps(ideal, np.ones(10, dtype=bool))
    saved = dict(zip(META, ("b00-p0.020-n3200", 0, "cross-b00-n3200", .02, 3200, 64), strict=True))
    saved.update(architecture="dqn", variant="huber1", job_id="example", updates=3000,
                 num_support_heads=10, **fitted, masked_gap=float(masked.mean()), masked_action=1,
                 mean_head_abs_gap_error=float(np.abs(gaps - masked).mean()))
    heads = [
        {key: str(value) for key, value in dict(head=i, fully_supported=True, gap=float(gap),
                                               action=int(gap > 0), masked_gap=float(masked[i]),
                                               masked_action=int(masked[i] > 0),
                                               gap_error=float(gap - masked[i]),
                                               **dict.fromkeys(EXPOSURE_COUNTS, 1)).items()}
        for i, gap in enumerate(gaps)
    ]
    return online, target, ideal, oracle, {key: str(value) for key, value in saved.items()}, heads


class SavedReadoutTests(unittest.TestCase):
    def test_float32_exact_tie_and_split_votes(self):
        q = np.zeros((10, 5, 2), dtype=np.float32)
        q[:5, 0, 1] = 1
        q[5:, 0, 0] = 1
        result, _ = fitted_readout(q, solve_policies(make_cliff_trap(catastrophe_prob=.02)))
        self.assertEqual((result["action"], result["advance_votes"], result["support_votes"]), (0, 5, 5))
        self.assertEqual(result["gap"], 0)
        self.assertFalse(result["covered_ge9"])
        q.fill(0)
        result, _ = fitted_readout(q, solve_policies(make_cliff_trap(catastrophe_prob=.02)))
        self.assertEqual((result["action"], result["advance_votes"], result["support_votes"]), (0, 0, 10))

    def test_substantial_policy_loss_and_one_action_regret_are_distinct(self):
        online, target, _, oracle, _, _ = fixture()
        first, _ = fitted_readout(online, oracle)
        second, _ = fitted_readout(target, oracle)
        self.assertEqual(len(oracle.values_by_policy), 16)
        self.assertGreater(first["policy_loss"], first["one_action_regret"])
        self.assertAlmostEqual(first["policy_loss"], 0.68579810949)
        self.assertAlmostEqual(second["policy_loss"], 0, places=13)
        self.assertFalse(second["oracle_wrong"])

    def test_online_archive_rejects_swapped_networks_and_reordered_heads(self):
        o, t, empirical, oracle, saved, heads = fixture()
        row, _ = _read_endpoint({"online": o, "target": t}, empirical, oracle, saved, heads)
        self.assertEqual((row["online_action"], row["target_action"]), (1, 0))
        for online, target, matches in ((t, o, heads), (o, t, heads[::-1]), (o[::-1], t, heads)):
            with self.subTest(case=(online is o, target is t, matches is heads)):
                with self.assertRaises((ValueError, AssertionError)):
                    _read_endpoint({"online": online, "target": target}, empirical, oracle, saved, matches)

    def test_unsupported_head_remains_in_array_and_is_excluded_from_error(self):
        _, _, table, _, _, _ = fixture()
        support = np.arange(10) != 4
        table[~support, :4] = np.nan
        empirical = empirical_gaps(table, support)
        self.assertTrue(np.isnan(empirical[4]))
        fitted = np.linspace(-.1, .3, 10)
        geometry = _head_geometry(fitted, empirical)
        self.assertEqual(geometry["geometry_supported_heads"], 9)
        self.assertAlmostEqual(geometry["head_gap_error_mse"], np.mean((fitted[support] - empirical[support])**2))
        self.assertAlmostEqual(geometry["head_gap_error_mse"], geometry["head_gap_error_mean_squared"]
                               + geometry["head_gap_error_centered_variance"])
        self.assertIsNone(_head_geometry(fitted, np.full(10, np.nan))["head_gap_error_mse"])

    def test_batch_weights_use_global_active_head_rows(self):
        masks = np.array([[[True, True], [True, False]], [[True, False], [False, False]],
                          [[False, False], [False, False]]])
        hazard = np.ones((3, 2), dtype=bool)
        event = np.array([[True, False], [False, True], [False, True]])
        e, h, totals = normalized_hazard_weights(masks, hazard, event)
        np.testing.assert_array_equal(totals, [3, 1, 0])
        np.testing.assert_allclose(e, [1 / 3, 1 / 3])
        np.testing.assert_allclose(h, [1 + 2 / 3, 1 / 3])

    def test_head_joins_reject_duplicate_or_missing_identity(self):
        rows = [{"job_id": "j", "updates": 3000, "head": i} for i in range(10)]
        endpoint = {("j", 3000): {}}
        self.assertEqual(_head_identity(rows[::-1], endpoint)[("j", 3000, 3)], rows[3])
        for bad in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                _head_identity(bad, endpoint)

    def test_exploratory_bootstrap_and_raw_counts_reverse_together(self):
        online = [False, False, True, True]
        target = [True, True, False, True]
        draws = np.random.default_rng(541948).integers(0, 4, (20000, 4))
        forward = _interval("wrong_unanimous", online, target, draws)
        backward = _interval("wrong_unanimous", target, online, draws)
        self.assertEqual(forward["target_minus_online"], .25)
        self.assertEqual(backward["target_minus_online"], -.25)
        self.assertEqual(forward["target_only_event"], backward["online_only_event"])
        self.assertEqual(forward["paired_bootstrap95_low"], -backward["paired_bootstrap95_high"])
        collapsed = _interval("wrong_unanimous", online, online, draws)
        self.assertTrue(collapsed["paired_bootstrap_collapsed"])
        self.assertLess(collapsed["conservative95_low"], 0)
        self.assertGreater(collapsed["conservative95_high"], 0)
        self.assertIsNone(_share(0, 0))
        self.assertEqual(_share(0, 3), 0.)

    def test_arithmetic_hybrids_change_only_requested_component(self):
        online = np.r_[-1., -1., np.ones(8)]
        target = np.full(10, .125)
        self.assertEqual(_synthetic_readout(online, target)["hybrid_support_votes"], 10)
        self.assertEqual(_synthetic_readout(target, online)["hybrid_support_votes"], 8)
        even = np.r_[-np.ones(5), np.ones(5)]
        self.assertEqual(_synthetic_readout(even, even)["hybrid_action"], 0)
        self.assertEqual(_synthetic_readout(even, even)["hybrid_support_votes"], 5)

    def test_one_hot_capacity_uses_exact_forward_and_preserves_frozen_prior(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            net = BootstrappedQNet(10, 5, 2, hidden_dim=8, prior_scale=1)
        target = np.arange(100, dtype=np.float64).reshape(10, 5, 2) / 17
        supported = np.arange(10) != 3
        target[~supported] = np.nan
        prior = [t.detach().clone() for t in net.prior.parameters()]
        output, _ = route_empirical_values(net, target, 4, supported)
        np.testing.assert_allclose(output[supported, :4], target[supported, :4], atol=5e-7, rtol=0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(prior, net.prior.parameters(), strict=True)))
        self.assertEqual(int(torch.count_nonzero(net.trainable.w1[:, -1, :])), 0)
        self.assertEqual(int(torch.count_nonzero(net.trainable.b3)), 0)

    def test_regeneration_detects_changed_or_missing_numeric_tables(self):
        with TemporaryDirectory() as path:
            prior = Path(path)
            path = prior / "matched.csv"
            path.write_text("block,gap\n0,.1\n", encoding="utf-8")
            before = sha256(path)
            self.assertTrue(compare_tables(prior, {path.name: before})["identical"])
            mismatch = compare_tables(prior, {path.name: "changed", "missing.csv": before})
            self.assertFalse(mismatch["identical"])
            self.assertEqual(mismatch["changed"], [path.name])
            self.assertEqual(mismatch["missing"], ["missing.csv"])

    def test_duplicate_primary_block_is_rejected_before_plotting(self):
        with self.assertRaisesRegex(ValueError, "20 independent primary blocks"):
            figure_data([{"base_block": 0}] * 20, [])


if __name__ == "__main__":
    unittest.main()
