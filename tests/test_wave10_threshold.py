"""Independent rational and numerical checks of the frozen predictor threshold."""
from fractions import Fraction as F
from itertools import product
import math
import unittest

from scripts.verify_wave10_threshold import System, advance, bounds, orbit, run


class ThresholdTests(unittest.TestCase):
    def test_midpoint_exact_and_vertical_invariance(self):
        # No linear-system library or rounding in these checks.
        for d, g, s, x in product((F(1001,1000), F(3,2), F(2), F(7)),
                                   (F(-1,2000), F(0), F(1,3)),
                                   (F(-12), F(0), F(7,4)), (F(0), F(4), F(-123))):
            u, v = advance(x, s, d, g)
            mid_x = (x+u)/2
            mid_y = (s+v)/2 + 1-g
            self.assertEqual(d*mid_x+x*mid_y, x)
            self.assertEqual(-x*mid_x+d*mid_y, s+d)
            m, jump, threshold = bounds(d, g, s)
            self.assertLessEqual(abs(v), m)
            self.assertLessEqual(abs(u*u-x*x), jump)
            if g:
                for start in (2*abs(g)-m, m):
                    for p in (-1, max(0, 2/d-1)):
                        self.assertTrue(2*abs(g)-m <= 2*abs(g)+p*start <= m)
                large = F(math.ceil(math.sqrt(threshold))+1)
                u, v = advance(large, s, d, g)
                r, _ = advance(u, v, d, g)
                self.assertLessEqual(abs((r*r-large*large)-8*g), 4*abs(g))

    def test_critical_two_cycle_and_convergence_from_a_shift(self):
        sysdef = System(.2, .02)
        d, c, g = sysdef.coefficients()
        self.assertEqual((c, g), (1., 0.))
        self.assertEqual(advance(-11, 0, d, g), (11, 0))
        example = orbit(sysdef, (-2, -7), 65536, validate=False)
        self.assertAlmostEqual(example["checkpoints"][-1]["y"], 1., places=10)
        self.assertLess(example["peak_energy"], 100.)

    def test_large_amplitude_growth_and_invariant_axis(self):
        sysdef = System(.4, .02)
        r = orbit(sysdef, (0., 1.), 1024, validate=False)
        self.assertEqual(r["mean_increment"], 0.)
        r = orbit(sysdef, (3., 1.), 65536, validate=False)
        self.assertAlmostEqual(r["mean_increment"], r["growth_slope_if_unbounded"], places=7)

    def test_traversing_nominal_step_in_the_actual_cell(self):
        rows = run(steps=256)["cases"]
        self.assertEqual([r["branch"] for r in rows[:3]], ["subcritical", "critical", "supercritical"])
        self.assertAlmostEqual(rows[-1]["growth_slope_if_unbounded"], .004)
        self.assertEqual(rows[1]["checkpoints"][-1]["energy"], 5.)

    def test_subcritical_enclosure_for_mixed_damping_and_large_initial_data(self):
        for h, a, k in ((.1, .02, 10.02), (2., 4., 1.), (1., .3, .1)):
            system = System(h, .01, alpha=a, kappa=k)
            for state in ((1e6, -500.), (0., 2.), (-3., 1200.), (-1e-8, -1.)):
                result = orbit(system, state, 4000, validate=False)
                self.assertEqual(result["branch"], "subcritical")


if __name__ == "__main__":
    unittest.main()
