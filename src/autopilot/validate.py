"""Check the promise, two ways.

On your own cases: split them at random many times, fit on one half, and count
the mistakes on the other half. The held-out half is itself a sample, so in a
few splits its error rate lands above the target by chance even when the true
rate is below it; the summary says how often and by how much.

On the made-up desk: draw fresh past cases many times, fit, and compare with the
true error rate, which the desk knows exactly. This is the clean test of the
promise, because no sampling noise sits on the judging side.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass

from .cases import Case
from .policy import Policy
from .simulate import Desk


@dataclass
class SplitSummary:
    splits: int
    calibration: int
    held_out: int
    mode: str
    target: float
    share_mean: float
    rate_mean: float | None
    rate_p95: float | None
    within: float | None
    cost_mean: float
    empty: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _measure(policy: Policy, cases: list[Case]) -> tuple[int, int, float]:
    auto = [c for c in cases if policy.route(c) == "auto"]
    wrong = sum(not c.correct for c in auto)
    cost = sum(c.cost for c in auto if not c.correct)
    return len(auto), wrong, cost


def split_check(
    cases: list[Case],
    fit_policy: Callable[[list[Case]], Policy],
    *,
    splits: int = 1000,
    calibration: float = 0.5,
    seed: int = 0,
) -> SplitSummary:
    rng = random.Random(seed)
    usable = [c for c in cases if c.confidence is not None]
    n_cal = int(len(usable) * calibration)
    shares, rates, costs = [], [], []
    policy = None
    empty = 0
    for _ in range(splits):
        order = usable[:]
        rng.shuffle(order)
        cal, test = order[:n_cal], order[n_cal:]
        policy = fit_policy(cal)
        m, k, c = _measure(policy, test)
        shares.append(m / len(test))
        costs.append(c / len(test))
        if m:
            rates.append(k / m)
        else:
            empty += 1
    assert policy is not None
    within = None
    if policy.mode == "rate" and rates:
        within = sum(r <= policy.target for r in rates) / len(rates)
    return SplitSummary(
        splits=splits,
        calibration=n_cal,
        held_out=len(usable) - n_cal,
        mode=policy.mode,
        target=policy.target,
        share_mean=statistics.fmean(shares),
        rate_mean=statistics.fmean(rates) if rates else None,
        rate_p95=sorted(rates)[int(0.95 * (len(rates) - 1))] if rates else None,
        within=within,
        cost_mean=statistics.fmean(costs),
        empty=empty,
    )


@dataclass
class TruthSummary:
    runs: int
    cases: int
    target: float
    delta: float
    held: float          # share of runs whose true error rate is at or under the target
    share_mean: float    # true share handled alone, averaged over runs
    rate_mean: float
    rate_worst: float
    nothing: int         # runs that automated nothing

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def truth_check(
    desk: Desk,
    fit_policy: Callable[[list[Case]], Policy],
    *,
    cases: int,
    runs: int = 1000,
    seed: int = 1,
) -> TruthSummary:
    rng = random.Random(seed)
    held = 0
    shares, rates = [], []
    nothing = 0
    policy = None
    for _ in range(runs):
        policy = fit_policy(desk.draw(cases, rng))
        share, rate = desk.true_policy(policy.thresholds)
        if share == 0:
            nothing += 1
        held += rate <= policy.target + 1e-12
        shares.append(share)
        rates.append(rate)
    assert policy is not None
    return TruthSummary(
        runs=runs,
        cases=cases,
        target=policy.target,
        delta=policy.delta or 0.0,
        held=held / runs,
        share_mean=statistics.fmean(shares),
        rate_mean=statistics.fmean(rates),
        rate_worst=max(rates),
        nothing=nothing,
    )
