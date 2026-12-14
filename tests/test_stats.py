import math
import random
import unittest

from autopilot.stats import (Monitor, betainc, binom_cdf, cases_needed, default_bets, lower_bound, upper_bound,
                             zero_error_cases)


def brute_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


class Binomial(unittest.TestCase):
    def test_matches_the_sum(self):
        for k, n, p in [(0, 10, 0.1), (3, 50, 0.05), (20, 400, 0.02), (0, 1, 0.5), (120, 5000, 0.03),
                        (9, 10, 0.9), (499, 1000, 0.5)]:
            with self.subTest(k=k, n=n, p=p):
                self.assertAlmostEqual(binom_cdf(k, n, p), brute_cdf(k, n, p), places=10)

    def test_edges(self):
        self.assertEqual(binom_cdf(-1, 10, 0.3), 0.0)
        self.assertEqual(binom_cdf(10, 10, 0.3), 1.0)
        self.assertEqual(binom_cdf(3, 10, 0.0), 1.0)
        self.assertEqual(binom_cdf(3, 10, 1.0), 0.0)
        self.assertEqual(betainc(2, 3, 0), 0.0)
        self.assertEqual(betainc(2, 3, 1), 1.0)
        with self.assertRaises(ValueError):
            betainc(0, 1, 0.5)

    def test_large_counts_are_quick_and_sane(self):
        p = binom_cdf(1900, 100_000, 0.02)
        self.assertTrue(0 < p < 0.5)


class Bounds(unittest.TestCase):
    def test_upper_bound_is_where_the_tail_hits_delta(self):
        for k, n in [(0, 100), (3, 200), (40, 1000)]:
            ub = upper_bound(k, n, 0.05)
            self.assertAlmostEqual(binom_cdf(k, n, ub), 0.05, places=6)
            self.assertGreater(ub, k / n)

    def test_lower_bound_mirrors_it(self):
        lb = lower_bound(40, 1000, 0.05)
        self.assertLess(lb, 0.04)
        self.assertAlmostEqual(1 - binom_cdf(39, 1000, lb), 0.05, places=6)
        self.assertEqual(lower_bound(0, 100, 0.05), 0.0)
        self.assertEqual(upper_bound(5, 5, 0.05), 1.0)

    def test_zero_error_cases(self):
        n = zero_error_cases(0.02, 0.05)
        self.assertLessEqual((1 - 0.02) ** n, 0.05)
        self.assertGreater((1 - 0.02) ** (n - 1), 0.05)

    def test_cases_needed_passes_and_grows_as_the_margin_shrinks(self):
        a = cases_needed(0.01, 0.03, 0.05)
        b = cases_needed(0.02, 0.03, 0.05)
        self.assertLess(a, b)
        self.assertLessEqual(binom_cdf(math.floor(0.01 * a), a, 0.03), 0.06)
        self.assertIsNone(cases_needed(0.03, 0.03, 0.05))


class MonitorTest(unittest.TestCase):
    def test_rarely_cries_wolf_at_the_target(self):
        rng = random.Random(4)
        alarms = 0
        for _ in range(300):
            mon = Monitor(0.05, 0.05)
            for _ in range(1500):
                if mon.update(rng.random() < 0.05):
                    alarms += 1
                    break
        # Ville: at most 5% ever, even checked after every audit; leave room for chance.
        self.assertLessEqual(alarms / 300, 0.09)

    def test_sounds_when_the_rate_triples(self):
        rng = random.Random(5)
        mon = Monitor(0.02, 0.01)
        for _ in range(5000):
            if mon.update(rng.random() < 0.06):
                break
        self.assertIsNotNone(mon.alarm_at)
        self.assertLess(mon.alarm_at, 2000)

    def test_bets_keep_every_factor_positive(self):
        for target in (0.001, 0.02, 0.3):
            self.assertTrue(all(1 - b * target > 0 for b in default_bets(target)))
        with self.assertRaises(ValueError):
            Monitor(0.5, 0.05, bets=(3,))
        with self.assertRaises(ValueError):
            Monitor(1.5, 0.05)


if __name__ == "__main__":
    unittest.main()
