"""A made-up support desk whose AI is overconfident in known ways.

Every ticket has a hidden quality s. The AI states s as its confidence, but it is
right only with probability s ** g, where g differs by queue: close to 1 means
honest, larger means overconfident. Because the truth is known, the true error
rate above any cut-off can be computed exactly, which is how the promise is
checked against reality rather than against another sample.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path

from .cases import Case


@dataclass(frozen=True)
class Queue:
    name: str
    share: float
    a: float          # Beta(a, b) spread of stated confidence
    b: float
    g: float          # P(right) = confidence ** g
    intents: tuple[str, ...]


DESK: tuple[Queue, ...] = (
    Queue("cards", 0.30, 28.0, 1.0, 1.5,
          ("card_lost", "card_declined", "card_not_arrived", "pin_reset", "card_limit")),
    Queue("payments", 0.25, 22.0, 1.0, 2.4,
          ("transfer_pending", "refund_status", "wrong_amount", "direct_debit", "payment_reversed")),
    Queue("account", 0.20, 35.0, 1.0, 1.15,
          ("address_change", "statement_request", "close_account", "login_help")),
    Queue("lending", 0.15, 16.0, 1.0, 2.8,
          ("loan_rate", "repayment_date", "overdraft_limit")),
    Queue("fraud", 0.10, 30.0, 1.0, 9.0,
          ("unknown_charge", "phishing_report", "account_takeover")),
)


class Desk:
    def __init__(self, queues: tuple[Queue, ...] = DESK):
        total = sum(q.share for q in queues)
        self.queues = tuple(Queue(q.name, q.share / total, q.a, q.b, q.g, q.intents) for q in queues)

    def draw(self, n: int, rng: random.Random, start: int = 1) -> list[Case]:
        cases = []
        weights = [q.share for q in self.queues]
        all_intents = [i for q in self.queues for i in q.intents]
        for k in range(n):
            q = rng.choices(self.queues, weights)[0]
            s = rng.betavariate(q.a, q.b)
            conf = round(s, 4)
            right = rng.random() < s ** q.g
            truth = rng.choice(q.intents)
            if right:
                guess = truth
            else:
                pool = [i for i in (q.intents if rng.random() < 0.7 else all_intents) if i != truth]
                guess = rng.choice(pool or [i for i in all_intents if i != truth] or ["other"])
            cases.append(Case(f"T-{start + k:06d}", conf, right, q.name, 1.0, guess, truth))
        return cases

    # The exact truth. With s ~ Beta(a, 1) the density is a * s**(a-1), so both
    # integrals below have closed forms; other shapes fall back to Simpson's rule.

    def _mass(self, q: Queue, t: float) -> tuple[float, float]:
        """P(conf >= t) and P(conf >= t and wrong) for one queue."""
        t = min(max(t - 0.00005, 0.0), 1.0)  # stated confidence is rounded to 4 places
        if q.b == 1.0:
            above = 1 - t ** q.a
            right = q.a / (q.a + q.g) * (1 - t ** (q.a + q.g))
            return above, above - right
        steps = 4000
        h = (1 - t) / steps
        norm = math.exp(math.lgamma(q.a + q.b) - math.lgamma(q.a) - math.lgamma(q.b))
        above = wrong = 0.0
        for i in range(steps + 1):
            s = t + i * h
            w = 1 if i in (0, steps) else (4 if i % 2 else 2)
            dens = norm * s ** (q.a - 1) * (1 - s) ** (q.b - 1) if 0 < s < 1 else 0.0
            above += w * dens
            wrong += w * dens * (1 - s ** q.g)
        return above * h / 3, wrong * h / 3

    def true_rate(self, threshold: float | None, segment: str | None = None) -> tuple[float, float]:
        """(share handled alone, error rate among them) under the true distribution."""
        if threshold is None:
            return 0.0, 0.0
        above = wrong = 0.0
        for q in self.queues:
            if segment is not None and q.name != segment:
                continue
            a, w = self._mass(q, threshold)
            share = q.share if segment is None else 1.0
            above += share * a
            wrong += share * w
        return above, (wrong / above if above > 0 else 0.0)

    def true_policy(self, thresholds: dict[str, float | None]) -> tuple[float, float]:
        """(share handled alone, error rate among them) for per-queue or single cut-offs."""
        above = wrong = 0.0
        for q in self.queues:
            t = thresholds.get(q.name, thresholds.get("*"))
            if t is None:
                continue
            a, w = self._mass(q, t)
            above += q.share * a
            wrong += q.share * w
        return above, (wrong / above if above > 0 else 0.0)


def write_csv(cases: list[Case], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["id", "queue", "ai_decision", "human_decision", "confidence"])
        for c in cases:
            out.writerow([c.id, c.segment, c.ai, c.human, f"{c.confidence:.4f}"])
