"""Small deterministic fixtures for the 04E claim check."""

from math import isclose
import unittest

from scripts.check_orchid_distribution import (
    C_MIN, D, P, TIE_Q, bounded_challenge, cutoff_endpoints, head_comparison,
    ideal, no_shift_probability, poisson_binomial, terminal_cap,
)


class TestOrchidDistribution(unittest.TestCase):
    def test_cutoff_ties_and_strict_sides(self):
        lower, upper = cutoff_endpoints(TIE_Q)
        for cutoff, law in ((lower, "constant"), (upper, "pareto")):
            with self.subTest(law=law):
                def solve(d):
                    return ideal(d, lambda q: terminal_cap(q, d, law), P)["gap"]

                self.assertAlmostEqual(solve(cutoff), 0., places=12)
                self.assertGreater(solve(cutoff - .001), 0.)
                self.assertLess(solve(cutoff + .001), 0.)

    def test_exact_equal_moments_can_reverse_ideal_policy(self):
        first, second = bounded_challenge()["laws"]
        self.assertEqual(first["mean"], second["mean"])
        self.assertEqual(first["variance"], second["variance"])
        self.assertLess(first["gap"], 0.)
        self.assertGreater(second["gap"], 0.)
        self.assertEqual(first["true_oracle_start"], second["true_oracle_start"])

    def test_concat_head_branch_with_common_rate(self):
        mixed = head_comparison([3, 5], [396, 396])
        self.assertLess(mixed["jensen_term"], 0.)
        self.assertAlmostEqual(mixed["ratio_term"], 0.)
        unsupported = [1., 1.]
        with self.assertRaisesRegex(ValueError, "regimes"):
            head_comparison([3, 5], unsupported)

    def test_poisson_binomial_and_zero_threshold(self):
        self.assertEqual(poisson_binomial([0., .5, 1.]), [0., .5, .5, 0.])
        with self.assertRaisesRegex(ValueError, "invalid Bernoulli"):
            poisson_binomial([1.1])
        self.assertTrue(isclose(no_shift_probability([0., C_MIN, 2 * C_MIN]), .125))
        self.assertEqual(terminal_cap(TIE_Q, D, "constant"), D)


if __name__ == "__main__":
    unittest.main()
