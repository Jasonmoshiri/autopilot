import random
import tempfile
import unittest
from pathlib import Path

from autopilot.cases import Case, DataError
from autopilot.policy import ALL, Policy, fit, fit_overall, make_grid
from autopilot.simulate import Desk
from autopilot.validate import split_check, truth_check


def cases(spec, segment=None, start=0):
    """spec: list of (confidence, right) pairs."""
    return [Case(str(start + i), c, ok, segment) for i, (c, ok) in enumerate(spec)]


class Grid(unittest.TestCase):
    def test_sorted_unique_and_inside(self):
        g = make_grid()
        self.assertEqual(list(g), sorted(set(g)))
        self.assertGreaterEqual(g[0], 0.5)
        self.assertLessEqual(g[-1], 0.9999)
        with self.assertRaises(ValueError):
            make_grid(1)


class RateMode(unittest.TestCase):
    def test_automates_a_clean_confident_block(self):
        data = cases([(0.99, True)] * 2000 + [(0.6, i % 3 != 0) for i in range(500)])
        for method in ("scout", "bonferroni"):
            with self.subTest(method=method):
                policy, fits = fit(data, target=0.02, method=method)
                self.assertIsNotNone(policy.thresholds[ALL])
                self.assertGreater(policy.thresholds[ALL], 0.6)
                self.assertEqual(policy.route(Case("x", 0.995, True)), "auto")
                self.assertEqual(policy.route(Case("y", 0.61, True)), "person")

    def test_says_when_there_are_too_few_cases(self):
        policy, fits = fit(cases([(0.99, True)] * 40), target=0.02, method="bonferroni")
        self.assertIsNone(policy.thresholds[ALL])
        self.assertIn("too few cases", fits[ALL].reason)

    def test_says_when_the_ai_is_wrong_too_often(self):
        rng = random.Random(0)
        data = cases([(rng.uniform(0.5, 1), rng.random() < 0.7) for _ in range(3000)])
        policy, fits = fit(data, target=0.02, method="bonferroni")
        self.assertIsNone(policy.thresholds[ALL])
        self.assertIn("wrong too often", fits[ALL].reason)

    def test_segments_and_never(self):
        data = (cases([(0.99, True)] * 1500, "easy") + cases([(0.99, i % 5 != 0) for i in range(1500)], "hard", 2000)
                + cases([(0.99, True)] * 800, "vip", 4000))
        policy, fits = fit(data, target=0.03, by_segment=True, segment_column="queue", never=("vip",))
        self.assertIsNotNone(policy.thresholds["easy"])
        self.assertIsNone(policy.thresholds["hard"])
        self.assertNotIn("vip", policy.thresholds)
        self.assertEqual(policy.route(Case("a", 0.999, True, "vip")), "person")
        self.assertEqual(policy.route(Case("b", 0.999, True, "new-queue")), "person")
        self.assertEqual(policy.route(Case("c", 0.999, True, "easy")), "auto")
        with self.assertRaises(DataError):
            fit(data, target=0.03, never=("vip",))

    def test_policy_round_trip(self):
        data = cases([(0.99, True)] * 2000)
        policy, _ = fit(data, target=0.02)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "policy.json"
            policy.save(path)
            back = Policy.load(path)
        self.assertEqual(back.thresholds, policy.thresholds)
        self.assertEqual(back.grid, policy.grid)
        with self.assertRaises(DataError):
            Policy.load(__file__)

    def test_bad_settings(self):
        data = cases([(0.9, True)] * 10)
        for kw in ({"target": 0}, {"target": 1.5}, {"target": 0.02, "delta": 0}, {"target": 0.02, "scout": 1}):
            with self.subTest(**kw), self.assertRaises(DataError):
                fit(data, **kw)


class OverallMode(unittest.TestCase):
    def test_picks_the_loosest_cutoff_that_meets_the_formula(self):
        rng = random.Random(2)
        data = cases([(c, rng.random() < c ** 2) for c in (rng.betavariate(20, 1) for _ in range(4000))])
        grid = make_grid()
        f = fit_overall(data, 0.01, grid, 1.0)
        self.assertIsNotNone(f.threshold)
        i = grid.index(f.threshold)

        def risk(t):
            return (sum(1 for c in data if c.confidence >= t and not c.correct) + 1) / (len(data) + 1)

        self.assertLessEqual(risk(grid[i]), 0.01)
        if i > 0:
            self.assertGreater(risk(grid[i - 1]), 0.01)

    def test_costs_change_the_answer(self):
        rng = random.Random(3)
        base = [(c, rng.random() < c ** 2) for c in (rng.betavariate(20, 1) for _ in range(4000))]
        cheap = cases(base)
        dear = [Case(c.id, c.confidence, c.correct, None, 10.0 if c.confidence < 0.99 else 1.0) for c in cheap]
        t_cheap = fit(cheap, target=0.01, mode="overall")[0].thresholds[ALL]
        t_dear = fit(dear, target=0.05, mode="overall")[0].thresholds[ALL]
        self.assertIsNotNone(t_cheap)
        self.assertIsNotNone(t_dear)
        self.assertGreaterEqual(t_dear, 0.98)
        with self.assertRaises(DataError):
            fit(dear, target=0.05, mode="overall", cost_bound=5)


class Promise(unittest.TestCase):
    """The promise, checked against the made-up desk's exact error rates."""

    def test_rate_promise_holds(self):
        desk = Desk()
        for method in ("scout", "bonferroni"):
            with self.subTest(method=method):
                s = truth_check(desk, lambda cs: fit(cs, target=0.05, method=method)[0], cases=2500, runs=60)
                self.assertGreaterEqual(s.held, 0.9)  # promised 95%; 60 runs leave room for chance
                self.assertGreater(s.share_mean, 0.3)

    def test_overall_promise_holds_on_average(self):
        desk = Desk()
        rng = random.Random(9)
        losses = []
        for _ in range(60):
            policy, _ = fit(desk.draw(2000, rng), target=0.02, mode="overall")
            share, rate = desk.true_policy(policy.thresholds)
            losses.append(share * rate)
        self.assertLessEqual(sum(losses) / len(losses), 0.02)

    def test_exact_truth_matches_a_large_sample(self):
        desk = Desk()
        draw = desk.draw(200_000, random.Random(1))
        above = [c for c in draw if c.confidence >= 0.97]
        share, rate = desk.true_rate(0.97)
        self.assertAlmostEqual(len(above) / len(draw), share, delta=0.005)
        self.assertAlmostEqual(sum(not c.correct for c in above) / len(above), rate, delta=0.003)

    def test_split_check_runs(self):
        desk = Desk()
        data = desk.draw(3000, random.Random(2))
        s = split_check(data, lambda cs: fit(cs, target=0.05)[0], splits=20)
        self.assertEqual(s.splits, 20)
        self.assertIsNotNone(s.rate_mean)
        self.assertGreater(s.share_mean, 0)


if __name__ == "__main__":
    unittest.main()
