import unittest

from src.cliff_trap_boundary import StartBoundary
from src.envs.tabular_mdps import make_cliff_trap


class StartBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.boundary = StartBoundary.from_game(make_cliff_trap(loss_distribution="constant"))

    def test_switch_curve_has_two_saturation_regions_and_a_strict_middle(self):
        a = self.boundary.success_residual
        b = self.boundary.catastrophe_residual_magnitude
        switch = self.boundary.switch_probability
        self.assertEqual(switch(a / 2), 0.5)
        self.assertEqual(switch(a), 0.5)
        self.assertGreater(switch(a), switch(1))
        self.assertGreater(switch(1), switch(b))
        self.assertEqual(switch(b), switch(2 * b))
        self.assertEqual(switch(b), switch(None))

    def test_interior_cutoff_and_expected_return_disagree_at_high_hazard(self):
        p = .02
        cutoff = self.boundary.switch_cutoff(p)
        self.assertEqual(cutoff.regime, "interior")
        self.assertAlmostEqual(cutoff.cutoff, 6.595247, places=6)
        self.assertEqual(self.boundary.start_preference(p, cutoff.cutoff), "tie")
        self.assertEqual(self.boundary.start_preference(p, 1), "advance")
        self.assertEqual(self.boundary.start_preference(p, None), "safe")
        self.assertGreater(self.boundary.tie_score(p, 1), 0)
        self.assertLess(self.boundary.tie_score(p, 20), 0)

    def test_outside_the_interior_and_nonunique_roots(self):
        a = self.boundary.success_residual
        self.assertEqual(self.boundary.switch_cutoff(.005).regime, "always_advance")
        self.assertEqual(self.boundary.switch_cutoff(.75).regime, "always_safe")
        self.assertEqual(self.boundary.switch_cutoff(.5).regime, "nonunique_at_or_below")
        self.assertEqual(self.boundary.switch_cutoff(self.boundary.switch_probability(None)).regime,
                         "tie_at_or_above")
        self.assertEqual(self.boundary.start_preference(.5, a), "root_selection_required")
        self.assertEqual(self.boundary.start_preference(.5, 2 * a), "safe")
        self.assertEqual(self.boundary.start_preference(0, .05), "advance")


if __name__ == "__main__":
    unittest.main()
