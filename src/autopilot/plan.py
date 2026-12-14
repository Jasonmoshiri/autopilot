"""Put a rollout plan together: the cut-off, what it means, how sure we are, and how to watch it."""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from functools import partial

from . import __version__
from .cases import Case, Dataset
from .policy import ALL, Fit, Policy, fit
from .stats import Monitor, lower_bound, upper_bound
from .validate import split_check

NAIVE = (0.8, 0.9, 0.95, 0.99)
BINS = (0.0, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0000001)


def audits_to_alarm(target: float, true_rate: float, delta: float, runs: int = 400,
                    cap: int = 20_000, seed: int = 3) -> tuple[int | None, int | None, float]:
    """Median and 90th-percentile audits before the monitor sounds, if the true rate is `true_rate`.

    Also returns the share of runs that sounded within `cap` audits.
    """
    rng = random.Random(seed)
    hits = []
    for _ in range(runs):
        mon = Monitor(target, delta)
        for _ in range(cap):
            if mon.update(rng.random() < true_rate):
                break
        if mon.alarm_at is not None:
            hits.append(mon.alarm_at)
    if not hits:
        return None, None, 0.0
    hits.sort()
    found = len(hits) / runs
    median = hits[len(hits) // 2] if found >= 0.5 else None
    p90 = hits[min(len(hits) - 1, int(0.9 * runs))] if found >= 0.9 else None
    return median, p90, found


def _observed(cases: list[Case], route) -> dict:
    auto = [c for c in cases if route(c) == "auto"]
    wrong = sum(not c.correct for c in auto)
    return {
        "cases": len(cases),
        "automated": len(auto),
        "share": len(auto) / len(cases) if cases else 0.0,
        "errors": wrong,
        "rate": wrong / len(auto) if auto else None,
        "low": lower_bound(wrong, len(auto), 0.025) if auto else None,
        "high": upper_bound(wrong, len(auto), 0.025) if auto else None,
    }


def calibration(cases: list[Case]) -> list[dict]:
    rows = []
    for lo, hi in zip(BINS, BINS[1:]):
        inside = [c for c in cases if c.confidence is not None and lo <= c.confidence < hi]
        if not inside:
            continue
        stated = statistics.fmean(c.confidence for c in inside)
        actual = sum(c.correct for c in inside) / len(inside)
        rows.append({"low": lo, "high": min(hi, 1.0), "cases": len(inside), "stated": stated,
                     "actual": actual, "gap": stated - actual})
    return rows


def build(
    data: Dataset,
    *,
    target: float,
    mode: str = "rate",
    method: str = "scout",
    delta: float = 0.05,
    by_segment: bool = False,
    never: tuple[str, ...] = (),
    cost_bound: float | None = None,
    splits: int = 1000,
    audit_rate: float = 0.05,
    monitor_delta: float = 0.01,
    per_day: float | None = None,
) -> tuple[Policy, dict]:
    cases = [c for c in data.cases if c.confidence is not None]
    seg_col = data.columns.get("segment")
    fitter = partial(fit, target=target, mode=mode, method=method, delta=delta, by_segment=by_segment,
                     segment_column=seg_col, never=never, cost_bound=cost_bound)
    policy, fits = fitter(cases)

    past = _observed(cases, policy.route)
    naive = []
    for t in NAIVE:
        row = _observed(cases, lambda c, t=t: "auto" if c.confidence >= t else "person")
        row["threshold"] = t
        naive.append(row)

    curve = []
    pooled = Policy(mode, target, delta, policy.grid, {ALL: None})
    for t in policy.grid:
        pooled.thresholds = {ALL: t}
        row = _observed(cases, pooled.route)
        curve.append({"threshold": t, "share": row["share"], "rate": row["rate"], "automated": row["automated"],
                      "errors": row["errors"]})

    segments = []
    if seg_col:
        names = sorted({c.segment for c in cases if c.segment is not None})
        for name in names:
            members = [c for c in cases if c.segment == name]
            row = _observed(members, policy.route)
            f: Fit | None = fits.get(name) if by_segment else None
            row.update({
                "segment": name,
                "threshold": policy.thresholds.get(name) if by_segment else policy.thresholds.get(ALL),
                "never": name in never,
                "reason": None if name in never else (f.reason if f and f.threshold is None else None),
                "accuracy": sum(c.correct for c in members) / len(members),
            })
            segments.append(row)

    to_people = Counter(c.ai or "(no label)" for c in cases if policy.route(c) == "person")
    validation = split_check(cases, lambda part: fitter(part)[0], splits=splits) if splits else None

    audit = None
    if mode == "rate":
        median, p90, found = audits_to_alarm(target, 2 * target, monitor_delta)
        audit = {"rate": audit_rate, "delta": monitor_delta, "double": 2 * target,
                 "median": median, "p90": p90, "found": found,
                 "false_alarm": monitor_delta, "per_day": per_day}
        if per_day and past["share"] > 0 and median:
            audited_per_day = per_day * past["share"] * audit_rate
            audit["median_days"] = median / audited_per_day if audited_per_day else None

    plan = {
        "autopilot": __version__,
        "source": data.source,
        "columns": data.columns,
        "notes": data.notes,
        "settings": {"target": target, "mode": mode, "method": policy.method, "delta": policy.delta,
                     "by_segment": by_segment, "never": list(never), "cost_bound": policy.cost_bound,
                     "grid": len(policy.grid)},
        "policy": {"thresholds": policy.thresholds, "created": policy.created},
        "fits": {k: {"n": f.n, "threshold": f.threshold, "automated": f.automated, "errors": f.automated_errors,
                     "bound": f.bound, "reason": f.reason, "scouted": f.scouted} for k, f in fits.items()},
        "past": past,
        "overall_accuracy": sum(c.correct for c in cases) / len(cases),
        "naive": naive,
        "curve": curve,
        "segments": segments,
        "calibration": calibration(cases),
        "to_people": to_people.most_common(12),
        "people_total": sum(to_people.values()),
        "validation": validation.to_dict() if validation else None,
        "audit": audit,
    }
    return policy, plan


def headline(plan: dict) -> str:
    s, p = plan["settings"], plan["past"]
    if p["automated"] == 0:
        reasons = [f["reason"] for f in plan["fits"].values() if f["threshold"] is None]
        return "The AI can't act alone yet: " + (reasons[0] if reasons else "nothing passed")
    if s["mode"] == "rate":
        return (f"The AI can handle {p['share']:.0%} of cases alone, with at most {s['target']:.1%} of those wrong "
                f"({1000 * s['target']:.0f} per 1,000), promised with {1 - s['delta']:.0%} confidence.")
    if s["cost_bound"] == 1:
        return (f"The AI can handle {p['share']:.0%} of cases alone, with at most {s['target']:g} unreviewed "
                f"mistakes per case on average across all cases ({1000 * s['target']:g} per 1,000).")
    return (f"The AI can handle {p['share']:.0%} of cases alone, with the expected cost of its unreviewed "
            f"mistakes at most {s['target']:g} per case across all cases.")


def round_dict(x):
    """Floats rounded for printing and JSON, NaN-free."""
    if isinstance(x, float):
        return None if math.isnan(x) else round(x, 6)
    if isinstance(x, dict):
        return {k: round_dict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [round_dict(v) for v in x]
    return x

