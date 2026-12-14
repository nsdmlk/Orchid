"""Determinism, identity and conditional probability checks for 04E."""

from itertools import product
import unittest

import numpy as np

from src.cliff_trap_boundary_e_simulation import (
    REFERENCE_SEED,
    InputLists,
    Paired,
    Readout,
    _across_blocks,
    _coupled_fixed_lists,
    _losses,
    _natural_lists,
    _paired,
    _poisson_with_uncertainty,
    _streams,
    _summarize,
    clopper_pearson,
    poisson_binomial,
)


class TestCliffTrapBoundaryESimulation(unittest.TestCase):
    def test_reference_calls_and_isolated_streams(self):
        reference = np.random.default_rng(REFERENCE_SEED)
        independent = np.random.default_rng(REFERENCE_SEED)
        control = _streams()
        checked = _streams()
        _losses(checked['random_list_severities'][0], (29, 16))
        for _ in range(10):
            np.testing.assert_array_equal(_losses(reference, (20, 8)), (20 / 3) * (1 + independent.pareto(3, (20, 8))))
        for purpose in ('archived_nested_extension', 'natural_severities', 'fixed_list_severities'):
            for block in (0, 9):
                np.testing.assert_array_equal(_losses(checked[purpose][block], (5, 8)),
                                              _losses(control[purpose][block], (5, 8)))
        np.testing.assert_array_equal(_losses(checked['random_list_severities'][9], (5, 8)),
                                      _losses(control['random_list_severities'][9], (5, 8)))

    def test_mask_and_severity_identity_at_nested_counts(self):
        families = list(_coupled_fixed_lists(_streams(), 0, 20, True))
        (low_k, low, low_pooled, _), (high_k, high, high_pooled, _) = families
        self.assertEqual((low_k, high_k), (8, 16))
        np.testing.assert_array_equal(low.severities, high.severities[:, :8])
        np.testing.assert_array_equal(low.retained, high.retained[..., :8])
        np.testing.assert_array_equal(low.supported, high.supported)
        np.testing.assert_array_equal(low.successes, high.successes + high.retained[..., 8:].sum(axis=-1))
        np.testing.assert_array_equal(low.severities, low_pooled.severities)
        np.testing.assert_array_equal(high.severities, high_pooled.severities)
        self.assertEqual(low_pooled.successes.item(), 792)
        self.assertEqual(high_pooled.successes.item(), 784)
        _, natural, pooled, counts = _natural_lists(_streams(), 0, 100)
        np.testing.assert_array_equal(pooled.retained.sum(axis=-1)[:, 0], counts)
        np.testing.assert_array_equal(pooled.successes[:, 0] + counts, 800)
        self.assertFalse(np.any(natural.retained & ~pooled.retained))
        self.assertIs(natural.severities, pooled.severities)

    def test_chunking_preserves_all_calls_and_summary(self):
        _, masked, _, _ = next(_coupled_fixed_lists(_streams(), 0, 13, True))
        first = _paired(masked, 14, 1, precision=True)
        second = _paired(masked, 14, 7, precision=True)
        for a, b in ((first.constant, second.constant), (first.pareto, second.pareto)):
            np.testing.assert_array_equal(a.gap, b.gap)
            np.testing.assert_array_equal(a.policy, b.policy)
        np.testing.assert_array_equal(first.head_mean_gap, second.head_mean_gap)
        self.assertEqual(first.precision, second.precision)
        self.assertEqual(_summarize(first, .01), _summarize(second, .01))

    def test_undefined_ensemble_is_not_a_safe_switch_denominator(self):
        lists = InputLists(np.full((3, 1), 10.), np.array([[True], [False]]), np.array([3, 3]),
                           np.array([[True, True], [False, True], [True, True]]))
        output = _summarize(_paired(lists, 14, 1), .01)
        self.assertEqual(output['total_count'], 3)
        self.assertEqual(output['defined_count'], 2)
        self.assertEqual(output['undefined_count'], 1)
        self.assertEqual(output['safe_to_advance_conditional_n'] + output['advance_to_safe_conditional_n'], 2)

    def test_stratified_error_excludes_different_block_rates(self):
        safe = Readout(np.full(4, -1.), np.zeros(4, dtype=int))
        advance = Readout(np.full(4, 1.), np.full(4, 15, dtype=int))
        summary = _across_blocks([Paired(safe, safe, safe.gap, {}), Paired(safe, advance, safe.gap, {})], .01)
        self.assertEqual(summary['safe_to_advance_all_draw_rate'], .5)
        self.assertEqual(summary['safe_to_advance_all_draw_mcse'], 0.)
        self.assertEqual(summary['safe_to_advance_conditional_mcse'], 0.)
        self.assertEqual(summary['delta_gap_mcse'], 0.)
        self.assertGreater(summary['delta_gap_sd'], 0.)
        self.assertGreater(summary['block_safe_to_advance_rate_sd'], 0.)

    def test_exact_binomial_limits_and_poisson_binomial(self):
        self.assertAlmostEqual(clopper_pearson(0, 20_000)[1], 0.0001844269639619267, places=14)
        lo, hi = clopper_pearson(2, 10)
        self.assertAlmostEqual(lo, .02521072632683337, places=13)
        self.assertAlmostEqual(hi, .5560954623076415, places=13)
        probabilities = [.2, .55, 1., 0.]
        all_subsets = np.zeros(5)
        for outcomes in product((0, 1), repeat=4):
            all_subsets[sum(outcomes)] += np.prod([p if x else 1 - p for x, p in zip(outcomes, probabilities)])
        np.testing.assert_allclose(poisson_binomial(probabilities), all_subsets, rtol=1e-14)
        summary = _poisson_with_uncertainty([
            {'safe_to_advance_conditional_rate': .2, 'simultaneous_rate_limits': (.1, .3)},
            {'safe_to_advance_conditional_rate': .4, 'simultaneous_rate_limits': (.2, .8)},
        ])
        self.assertAlmostEqual(summary['mean'], .6)
        self.assertAlmostEqual(summary['mass'], 1.)
        for label, point in summary['probabilities'].items():
            low, high = summary['simultaneous_95_percent_mc_limits'][label]
            self.assertLessEqual(low, point)
            self.assertGreaterEqual(high, point)


if __name__ == '__main__':
    unittest.main()
