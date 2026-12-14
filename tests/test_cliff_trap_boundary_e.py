import unittest

import numpy as np

from src.cliff_trap_boundary_e import (
    A,
    GAMMA,
    IDEAL_TIE_ATOL,
    MINIMUM,
    S,
    Z,
    advances,
    empirical_q,
    ensemble_gap,
    head_mean_q,
    head_q,
    numerical_population_q,
    pareto_cap,
    population_q,
    quadrature_cap,
    retained_means,
    scalar_empirical_q,
    switch_probability,
    tie_score,
    true_policy_values,
    validate_empirical,
)
from src.envs.tabular_mdps import make_cliff_trap


class PopulationPenaltyTests(unittest.TestCase):
    def test_cap_identity_at_join_and_tail(self):
        join = MINIMUM + Z
        for cutoff in (1., join - .01, join, join + .01, 14., 20., 1e8, np.inf):
            with self.subTest(cutoff=cutoff):
                tail = 0. if cutoff <= join else MINIMUM**3 / (2. * (cutoff - Z)**2)
                expected = cutoff if cutoff <= join else Z + 10. - tail
                self.assertAlmostEqual(pareto_cap(Z, cutoff), expected, places=13)
                self.assertAlmostEqual(quadrature_cap(Z, cutoff), expected, places=13)
        self.assertLess(pareto_cap(Z, 20.), 10. + Z)
        self.assertEqual(tie_score(.01, 1., "pareto"), tie_score(.01, 1., "constant"))
        self.assertAlmostEqual(tie_score(.01, 14., "constant"), .99 * A - .14, places=13)

    def test_probability_boundary_and_numeric_roots(self):
        cases = (("constant", .00952251282, -.00584494949),
                 ("pareto", .01027474346, .00081210690))
        for law, expected_tie, expected_gap in cases:
            tie = switch_probability(14., law)
            self.assertAlmostEqual(tie, expected_tie, places=10)
            for probability in (tie - 1e-5, tie, tie + 1e-5, .010):
                with self.subTest(law=law, p=probability):
                    q = population_q(probability, 14., law)
                    other, iterations = numerical_population_q(probability, 14., law)
                    self.assertGreater(iterations, 0)
                    np.testing.assert_allclose(q, other, atol=3e-10, rtol=0.)
                    gap = q[0, 1] - q[0, 0]
                    if probability == .010:
                        self.assertAlmostEqual(gap, expected_gap, places=9)
                    elif probability == tie:
                        self.assertLess(abs(gap), IDEAL_TIE_ATOL)
                        self.assertAlmostEqual(tie_score(probability, 14., law), 0., places=14)
                    else:
                        self.assertEqual(gap > 0., probability < tie)
                        self.assertEqual(gap > 0., tie_score(probability, 14., law) > 0.)

    def test_zero_probability_and_mean_square_limit(self):
        no_event = population_q(0., np.inf, "constant")
        expected_value = GAMMA**3 / (1. - GAMMA**4)
        self.assertAlmostEqual(no_event[0, 1], expected_value, places=13)
        for law in ("constant", "pareto"):
            for cutoff in (1., 14., 20., np.inf):
                np.testing.assert_array_equal(population_q(0., cutoff, law), no_event)
            np.testing.assert_allclose(
                population_q(.01, 1e8, law), population_q(.01, np.inf, law), atol=1e-12, rtol=0.
            )
            one = population_q(.01, 1., law)
            self.assertTrue(advances(one[0, 1] - one[0, 0]))
        for p in (.01, .02):
            np.testing.assert_array_equal(population_q(p, np.inf, "constant"), population_q(p, np.inf, "pareto"))

    def test_midpoint_with_flat_score_crossing_reset_branch(self):
        for law, minimum in (("constant", 10.), ("pareto", MINIMUM)):
            q = population_q(.5, .01, law)
            independent, _ = numerical_population_q(.5, .01, law)
            self.assertAlmostEqual(q[3, 1], (1. + GAMMA * S - minimum) / 2., places=13)
            np.testing.assert_allclose(q, independent, atol=3e-10, rtol=0.)
        q = empirical_q([9., 10.], [[True, True]], [2], .01)[0]
        self.assertAlmostEqual(q, (1. + GAMMA * S - 9.) / 2., places=13)

    def test_all_policy_values_under_each_true_law(self):
        for probability in (0., .01, .02):
            games = [make_cliff_trap(catastrophe_prob=probability, loss_distribution=law)
                     for law in ("constant", "pareto")]
            np.testing.assert_array_equal(games[0].P, games[1].P)
            np.testing.assert_array_equal(games[0].R_mean, games[1].R_mean)
            np.testing.assert_array_equal(games[0].terminal_mask, games[1].terminal_mask)
            a = true_policy_values(probability, "constant")
            b = true_policy_values(probability, "pareto")
            self.assertEqual(a.shape, (16, 4))
            np.testing.assert_array_equal(a, b)
            self.assertAlmostEqual(a[0, 0], S, places=13)
            if probability > 0.:
                self.assertLess(a[8:, 0].max(), a[:8, 0].max())


class EmpiricalPenaltyTests(unittest.TestCase):
    def test_signed_scalar_fallbacks_and_large_events(self):
        self.assertEqual(validate_empirical()["independent_signed_score_cases"], 30)
        self.assertAlmostEqual(scalar_empirical_q([10.], 1, 1.), -2.6, places=13)
        self.assertAlmostEqual(empirical_q([10.], [[True]], [1], 1.)[0], -2.6, places=13)
        self.assertAlmostEqual(empirical_q([10.], [[True]], [0], 1.)[0], -10., places=13)
        self.assertAlmostEqual(empirical_q([1e200], [[True]], [100], 14.)[0],
                               1. + GAMMA * S - .14, places=13)
        self.assertEqual(scalar_empirical_q([1e200, 1e200], 0, np.inf), -1e200)

    def test_support_zero_events_and_undefined_ensemble(self):
        q = empirical_q([8., 12.], [[False, False], [True, False], [False, True]],
                        [5, 0, 3], 14., supported=[True, False, True])
        self.assertAlmostEqual(q[0], 1. / (1. - GAMMA**4), places=13)
        self.assertTrue(np.isnan(q[1]))
        self.assertTrue(np.isfinite(q[2]))
        self.assertTrue(np.isnan(ensemble_gap(q)))
        undefined = empirical_q([], np.empty((1, 0), dtype=bool), [0], 14.)
        self.assertTrue(np.isnan(undefined[0]))
        np.testing.assert_array_equal(advances([-1., 0., IDEAL_TIE_ATOL, IDEAL_TIE_ATOL * 1.01]),
                                      [False, False, False, True])

    def test_masked_broadcast_and_retained_mean_decomposition(self):
        costs = [[7., 9., 20.], [8., 10., 12.]]
        masks = [[True, True, False], [False, True, True], [False, False, False]]
        successes = [110, 140, 100]
        independent = np.array([[8., 14.5, np.nan], [9., 11., np.nan]])
        np.testing.assert_array_equal(retained_means(costs, masks), independent)
        for cutoff in (1., 14., 20., np.inf):
            q = empirical_q(costs, masks, successes, cutoff)
            compressed = head_mean_q(costs, masks, successes, cutoff)
            for draw, severity_list in enumerate(costs):
                for head, mask in enumerate(masks):
                    retained = np.asarray(severity_list)[mask]
                    root = scalar_empirical_q(retained, successes[head], cutoff)
                    self.assertAlmostEqual(q[draw, head], root, places=12)
            if np.isinf(cutoff):
                np.testing.assert_allclose(q, compressed, atol=2e-14, rtol=0.)
            else:
                self.assertTrue(np.all(q + 2e-14 >= compressed))
        start = head_q(q)[..., 0, :].mean(axis=-2)
        np.testing.assert_allclose(ensemble_gap(q), start[:, 1] - start[:, 0], rtol=0., atol=2e-14)

    def test_minimum_severity_is_a_monotone_gap_bound(self):
        masks = [[True, True, False], [True, False, True]]
        lower = empirical_q([MINIMUM] * 3, masks, [380, 420], 14.)
        for events in ([MINIMUM, MINIMUM, 20.], [11., 1e200, 30.], [10.] * 3):
            actual = empirical_q(events, masks, [380, 420], 14.)
            self.assertTrue(np.all(actual <= lower + 2e-14))
            self.assertLessEqual(ensemble_gap(actual), ensemble_gap(lower) + 2e-14)

    def test_replay_rounding_and_nonfinite_events(self):
        severity = np.array([9.123456789, 12.234567891])
        masks = [[True, False], [False, True]]
        quantized = severity.astype(np.float32)
        q = empirical_q(quantized, masks, [380, 410], np.inf, safe_reward=np.float32(.2))
        for h, reward in enumerate(quantized):
            self.assertAlmostEqual(q[h], scalar_empirical_q([reward], [380, 410][h], np.inf,
                                                            safe_reward=np.float32(.2)), places=13)
        high = np.array([1e40, 10.])
        with np.errstate(over="ignore"):
            as_replay = high.astype(np.float32)
        overflow = empirical_q(as_replay, masks, [380, 410], 14.)
        self.assertTrue(np.isnan(overflow[0]))
        self.assertTrue(np.isfinite(overflow[1]))
        boundary = np.array([Z + 1e-7, Z + 1e-7])
        self.assertTrue(advances(ensemble_gap(boundary)))
        self.assertFalse(advances(ensemble_gap(boundary, q_dtype=np.float32)))
