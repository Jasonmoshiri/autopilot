"""Find the confidence cut-off above which the AI may act alone.

Two kinds of promise, and they answer different questions:

rate     "Of the cases the AI handles alone, at most `target` are wrong", with
         probability at least 1 - delta over the draw of the past cases. This is
         the Learn-then-Test recipe (Angelopoulos et al., 2021): each cut-off on
         a fixed grid is a hypothesis checked with an exact binomial test.
         - scout (default): 20% of the cases pick the most promising cut-off,
           and the rest test it and each looser one in turn at the full delta,
           stopping at the first failure (fixed-sequence testing).
         - bonferroni: every cut-off is tested on all the cases at delta divided
           by the grid size, and the loosest that passes is kept.

overall  "Across all cases, the expected cost of the AI's unreviewed mistakes is
         at most `target` per case." With no costs, that is mistakes per case.
         This is conformal risk control (Angelopoulos et al., ICLR 2024): the
         loosest cut-off with (n * risk + B) / (n + 1) <= target, where B bounds
         one case's cost.

Both assume the past cases are like the future ones: drawn the same way, from
the same model and the same mix of work. When that stops being true the promise
stops too, which is what the monitor is for.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .cases import Case, DataError
from .stats import _smooth_cdf, binom_cdf, cases_needed, upper_bound, zero_error_cases

MODES = ("rate", "overall")
ALL = "*"
START_BAR = 1 / 50  # scouting: start where the predicted p-value is under delta * START_BAR


def make_grid(size: int = 50, low: float = 0.5, high: float = 0.9999) -> tuple[float, ...]:
    """Cut-offs spaced evenly in log-odds, so there are as many near 0.999 as near 0.6."""
    if size < 2:
        raise ValueError("the grid needs at least 2 cut-offs")
    a, b = math.log(low / (1 - low)), math.log(high / (1 - high))
    points = (round(1 / (1 + math.exp(-(a + (b - a) * i / (size - 1)))), 6) for i in range(size))
    return tuple(sorted(set(points)))


@dataclass
class Point:
    """One cut-off as seen on the past cases."""
    threshold: float
    automated: int
    errors: int
    cost: float
    p_value: float | None = None
    passed: bool = False

    def rate(self) -> float | None:
        return self.errors / self.automated if self.automated else None


@dataclass
class Fit:
    group: str
    n: int
    errors: int
    threshold: float | None
    automated: int
    automated_errors: int
    bound: float | None
    reason: str
    level: float | None
    curve: list[Point] = field(default_factory=list)
    scouted: int = 0

    @property
    def share(self) -> float:
        return self.automated / self.n if self.n else 0.0


class _Sorted:
    """Cases sorted by confidence, highest first, with running totals for quick lookups."""

    def __init__(self, cases: list[Case]):
        ranked = sorted(cases, key=lambda c: -c.confidence)
        self.n = len(ranked)
        self.ascending = [c.confidence for c in reversed(ranked)]
        self.wrong = [0]
        self.cost = [0.0]
        for c in ranked:
            self.wrong.append(self.wrong[-1] + (not c.correct))
            self.cost.append(self.cost[-1] + (0.0 if c.correct else c.cost))

    def at(self, threshold: float) -> tuple[int, int, float]:
        m = self.n - bisect.bisect_left(self.ascending, threshold)
        return m, self.wrong[m], self.cost[m]


def fit_rate(cases: list[Case], target: float, delta: float, grid: tuple[float, ...], group: str = ALL) -> Fit:
    s = _Sorted(cases)
    level = delta / len(grid)
    curve: list[Point] = []
    for t in grid:
        m, k, c = s.at(t)
        p = binom_cdf(k, m, target) if m else 1.0
        curve.append(Point(t, m, k, c, p, p <= level))
    passing = [pt for pt in curve if pt.passed]
    total_errors = s.wrong[-1]
    if passing:
        best = min(passing, key=lambda pt: pt.threshold)
        return Fit(group, s.n, total_errors, best.threshold, best.automated, best.errors,
                   upper_bound(best.errors, best.automated, level), "passed", level, curve)
    return Fit(group, s.n, total_errors, None, 0, 0, None, _why_not(curve, s.n, target, level), level, curve)


def fit_rate_scout(cases: list[Case], target: float, delta: float, grid: tuple[float, ...], group: str = ALL,
                   scout: float = 0.2, seed: int = 0) -> Fit:
    """Scout where to start on part of the cases, then test the rest in a fixed order.

    A random share of the cases (`scout`) is used only to choose the first
    cut-off to test (see START_BAR). The other cases then test that
    cut-off and each looser one after it, each at the full delta, stopping at the
    first that fails (fixed-sequence testing). The order is settled before the
    test cases are looked at, so no correction for testing many cut-offs is
    needed. On the made-up desk this hands the AI more of the work than testing
    every cut-off with a Bonferroni correction, at the same promise (README).
    """
    import random

    order = cases[:]
    random.Random(seed).shuffle(order)
    k = int(len(order) * scout)
    a, b = _Sorted(order[:k]), _Sorted(order[k:])
    # Start at the strictest cut-off the scouting cases say is comfortably safe: its
    # predicted p-value clears delta / 50. Testing from there downwards loses nothing
    # a looser start would have kept, and a start on the edge would fail at once.
    # If none looks that safe, start at the most promising one.
    predicted = []
    for t in grid:
        m, e, _ = a.at(t)
        expected = m * b.n / a.n if a.n else 0
        predicted.append(_smooth_cdf(e / m * expected, expected, target) if m else 1.0)
    safe = [i for i, p in enumerate(predicted) if p <= delta * START_BAR]
    start = max(safe) if safe else min(range(len(grid)), key=lambda i: (predicted[i], -i))
    curve: list[Point] = []
    for t in grid:
        m, e, c = b.at(t)
        curve.append(Point(t, m, e, c, binom_cdf(e, m, target) if m else 1.0, False))
    best: Point | None = None
    for i in range(start, -1, -1):
        if curve[i].p_value <= delta:
            curve[i].passed = True
            best = curve[i]
        else:
            break
    total_errors = a.wrong[-1] + b.wrong[-1]
    if best is not None:
        return Fit(group, len(cases), total_errors, best.threshold, best.automated, best.errors,
                   None, "passed", delta, curve, scouted=a.n)
    reason = _why_not(curve, b.n, target, delta, scale=len(cases) / b.n if b.n else 1.0)
    return Fit(group, len(cases), total_errors, None, 0, 0, None, reason, delta, curve, scouted=a.n)


def _why_not(curve: list[Point], n: int, target: float, level: float, scale: float = 1.0) -> str:
    """Why nothing passed, and roughly how many past cases would change that."""
    need0 = zero_error_cases(target, level)
    if n < need0:
        need0 = math.ceil(need0 * scale)
        n = round(n * scale)
        return (f"too few cases: even with no mistakes at all, {need0} are needed to show an error rate "
                f"under {target:.1%}, and there are {n}")
    best: tuple[int, Point] | None = None
    floor = max(30, round(0.02 * n))  # a rate from a handful of cases says nothing about what's needed
    for pt in curve:
        r = pt.rate()
        if r is None or r >= target or pt.automated < floor:
            continue
        need = cases_needed(r, target, level)
        if need is None or need <= pt.automated:
            continue
        total = math.ceil(need * n / pt.automated * scale)
        if best is None or total < best[0]:
            best = (total, pt)
    if best is None:
        return (f"the AI is wrong too often: no cut-off on the grid with at least {floor} cases above it "
                f"gets under {target:.1%} on these cases")
    total, pt = best
    return (f"not enough evidence yet: above {pt.threshold:.3f} the AI was wrong on {pt.errors} of "
            f"{pt.automated} cases ({pt.rate():.2%}); about {total:,} past cases in all would be needed "
            f"to promise under {target:.1%} if that holds")


def fit_overall(cases: list[Case], target: float, grid: tuple[float, ...], bound: float, group: str = ALL) -> Fit:
    s = _Sorted(cases)
    curve: list[Point] = []
    chosen: Point | None = None
    for t in grid:
        m, k, c = s.at(t)
        ok = (c + bound) / (s.n + 1) <= target
        curve.append(Point(t, m, k, c, None, ok))
        if ok and chosen is None:
            chosen = curve[-1]
    total_errors = s.wrong[-1]
    if chosen is not None:
        return Fit(group, s.n, total_errors, chosen.threshold, chosen.automated, chosen.errors, None,
                   "passed", None, curve)
    need = math.ceil(bound / target - 1)
    reason = (f"too few cases: at least {need} are needed for a limit of {target:g} per case"
              if s.n < need else
              f"the AI's mistakes cost too much: no cut-off on the grid stays under {target:g} per case")
    return Fit(group, s.n, total_errors, None, 0, 0, None, reason, None, curve)


@dataclass
class Policy:
    mode: str
    target: float
    delta: float | None
    grid: tuple[float, ...]
    thresholds: dict[str, float | None]
    method: str = "scout"
    segment_column: str | None = None
    by_segment: bool = False
    cost_bound: float | None = None
    never: tuple[str, ...] = ()
    cases: int = 0
    created: str = ""
    version: str = __version__

    def route(self, case: Case) -> str:
        """'auto' if the AI may act alone on this case, else 'person'."""
        if case.confidence is None or (case.segment is not None and case.segment in self.never):
            return "person"
        if self.by_segment:
            t = self.thresholds.get(case.segment) if case.segment is not None else None
        else:
            t = self.thresholds.get(ALL)
        return "auto" if t is not None and case.confidence >= t else "person"

    def to_json(self) -> str:
        data = asdict(self)
        data["grid"] = list(self.grid)
        data["never"] = list(self.never)
        return json.dumps(data, indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            data["grid"] = tuple(data["grid"])
            data["never"] = tuple(data.get("never", ()))
            return cls(**data)
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise DataError(f"{path}: not a policy file written by autopilot ({e})") from None


METHODS = ("scout", "bonferroni")


def fit(
    cases: list[Case],
    *,
    target: float,
    mode: str = "rate",
    method: str = "scout",
    delta: float = 0.05,
    grid: tuple[float, ...] | None = None,
    by_segment: bool = False,
    segment_column: str | None = None,
    never: tuple[str, ...] = (),
    cost_bound: float | None = None,
    scout: float = 0.2,
) -> tuple[Policy, dict[str, Fit]]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if target <= 0:
        raise DataError("the target must be above 0")
    if mode == "rate" and target >= 1:
        raise DataError("the target error rate must be under 100%")
    if mode == "rate" and not 0 < delta < 1:
        raise DataError("delta must be between 0 and 1")
    if not 0 < scout < 1:
        raise DataError("the scouting share must be between 0 and 1")
    if never and not segment_column:
        raise DataError("never-automate segments need a segment column")
    usable = [c for c in cases if c.confidence is not None
              and not (c.segment is not None and c.segment in never)]
    if not usable:
        raise DataError("no cases to fit: none has a confidence outside the never-automate segments")
    grid = grid or make_grid()
    bound = cost_bound if cost_bound is not None else max(c.cost for c in usable)
    if mode == "overall" and bound <= 0:
        raise DataError("every case costs 0, so there is nothing to limit")
    if mode == "overall" and any(c.cost > bound for c in usable):
        raise DataError(f"a case costs more than the cost bound {bound:g}")

    if by_segment:
        groups: dict[str, list[Case]] = {}
        for c in usable:
            if c.segment is not None:
                groups.setdefault(c.segment, []).append(c)
        if not groups:
            raise DataError("no segments to fit: no case has a segment")
    else:
        groups = {ALL: usable}

    fits: dict[str, Fit] = {}
    for name, members in sorted(groups.items()):
        if mode == "overall":
            fits[name] = fit_overall(members, target, grid, bound, name)
            continue
        share = delta / len(groups)  # each segment gets an equal share, so all the promises hold together
        if method == "scout":
            fits[name] = fit_rate_scout(members, target, share, grid, name, scout)
        else:
            fits[name] = fit_rate(members, target, share, grid, name)

    policy = Policy(
        mode=mode,
        target=target,
        delta=delta if mode == "rate" else None,
        grid=grid,
        thresholds={k: f.threshold for k, f in fits.items()},
        method=method if mode == "rate" else "crc",
        segment_column=segment_column,
        by_segment=by_segment,
        cost_bound=bound if mode == "overall" else None,
        never=tuple(never),
        cases=len(usable),
        created=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return policy, fits
