"""Exact binomial tails, confidence bounds and a betting test for monitoring.

Everything here is plain Python. The binomial tail goes through the regularized
incomplete beta function, so a tail over 100,000 cases costs the same as one over 10.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

_TINY = 1e-300


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, 20001):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > _TINY else _TINY)
        c = 1.0 + aa / c
        c = c if abs(c) > _TINY else _TINY
        step = d * c
        h *= step
        if abs(step - 1.0) < 1e-15:
            return h
    raise ArithmeticError(f"incomplete beta did not converge for a={a}, b={b}, x={x}")


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return betainc(n - k, k + 1, 1.0 - p)


def upper_bound(errors: int, n: int, delta: float) -> float:
    """Clopper-Pearson upper bound: the true rate is below it with probability 1 - delta."""
    if n <= 0 or errors >= n:
        return 1.0
    lo, hi = errors / n, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if binom_cdf(errors, n, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def lower_bound(errors: int, n: int, delta: float) -> float:
    """Clopper-Pearson lower bound: the true rate is above it with probability 1 - delta."""
    if n <= 0 or errors <= 0:
        return 0.0
    return 1.0 - upper_bound(n - errors, n, delta)


def zero_error_cases(rate: float, level: float) -> int:
    """Fewest cases, all correct, that show the error rate is below `rate` at `level`."""
    return math.ceil(math.log(level) / math.log1p(-rate))


def _smooth_cdf(k: float, n: float, p: float) -> float:
    """P(X <= k) with k and n allowed to be fractional, through the incomplete beta."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return betainc(n - k, k + 1, 1.0 - p)


def cases_needed(observed: float, rate: float, level: float, cap: int = 100_000_000) -> int | None:
    """About how many cases at an observed error rate would pass the test at `level`.

    Returns None when the observed rate is not below the target, since then no
    amount of data passes. The error count is kept fractional (observed * m), so
    the answer rises smoothly instead of jumping with each rounded error.
    """
    if observed >= rate:
        return None

    def passes(m: int) -> bool:
        return _smooth_cdf(observed * m, m, rate) <= level

    hi = max(1, zero_error_cases(rate, level))
    while not passes(hi):
        hi *= 2
        if hi > cap:
            return None
    lo = hi // 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if passes(mid):
            hi = mid
        else:
            lo = mid
    return hi


def default_bets(target: float) -> tuple[float, ...]:
    """Bet sizes for the monitor. Each keeps a correct case from losing more than half the stake."""
    limit = 0.5 / target
    bets = tuple(b for b in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256) if b <= limit)
    return bets or (limit,)


class Monitor:
    """Anytime-valid test that the error rate is at or below a target.

    It averages several betting martingales, prod(1 + b * (x - target)), one per bet
    size b, where x is 1 for a wrong case. While the true rate is at or below the
    target the average is a nonnegative supermartingale, so by Ville's inequality it
    ever reaches 1/delta with probability at most delta. It may be checked after
    every case, with no penalty for looking often.
    """

    def __init__(self, target: float, delta: float, bets: Sequence[float] | None = None):
        if not 0 < target < 1:
            raise ValueError("target must be between 0 and 1")
        if not 0 < delta < 1:
            raise ValueError("delta must be between 0 and 1")
        self.target = target
        self.delta = delta
        self.bets = tuple(bets) if bets else default_bets(target)
        if any(b <= 0 or 1 - b * target <= 0 for b in self.bets):
            raise ValueError("each bet must be positive and below 1/target")
        self._logs = [0.0] * len(self.bets)
        self.seen = 0
        self.errors = 0
        self.alarm_at: int | None = None

    @property
    def evidence(self) -> float:
        top = max(self._logs)
        return math.exp(top) * sum(math.exp(v - top) for v in self._logs) / len(self._logs)

    @property
    def threshold(self) -> float:
        return 1.0 / self.delta

    def update(self, wrong: bool) -> bool:
        x = 1.0 if wrong else 0.0
        self.seen += 1
        self.errors += int(wrong)
        for j, b in enumerate(self.bets):
            self._logs[j] += math.log1p(b * (x - self.target))
        if self.alarm_at is None and self.evidence >= self.threshold:
            self.alarm_at = self.seen
        return self.alarm_at is not None

    def feed(self, outcomes: Iterable[bool]) -> "Monitor":
        for wrong in outcomes:
            self.update(wrong)
        return self
