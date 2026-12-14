"""autopilot command line: plan, route, monitor, sample, verify."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from functools import partial
from pathlib import Path

from . import __version__
from .cases import DataError, load
from .plan import build, headline, round_dict
from .policy import METHODS, Policy, fit, make_grid
from .report import _rows, markdown, page
from .simulate import Desk, write_csv
from .stats import Monitor
from .validate import truth_check


def share(text: str) -> float:
    """'3%', '0.03' and '3' all mean three percent."""
    t = text.strip()
    try:
        x = float(t.rstrip("%"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number or a percentage") from None
    if t.endswith("%") or x >= 1:
        x /= 100
    if not 0 < x < 1:
        raise argparse.ArgumentTypeError(f"{text!r} must be between 0 and 100%")
    return x


def _plain(text: str) -> str:
    return text.replace("≥", ">=").replace("–", "-")


def _columns(p: argparse.ArgumentParser, segment: bool = True) -> None:
    g = p.add_argument_group("columns (found by common names when not given)")
    g.add_argument("--confidence", metavar="COL", help="the AI's confidence, 0 to 1 or a percentage")
    g.add_argument("--correct", metavar="COL", help="1 if the AI was right, 0 if not")
    g.add_argument("--ai", metavar="COL", help="the AI's answer, compared with --human when there's no --correct")
    g.add_argument("--human", metavar="COL", help="the person's decision")
    g.add_argument("--id", metavar="COL", help="a case id, carried into the output")
    if segment:
        g.add_argument("--segment", metavar="COL", help="a column that splits the work, such as queue or product")
    g.add_argument("--cost", metavar="COL", help="what a wrong case costs (for --overall)")


def _load(a: argparse.Namespace, need_confidence: bool = True):
    return load(a.cases, confidence=a.confidence, correct=a.correct, ai=a.ai, human=a.human,
                segment=getattr(a, "segment", None), cost=a.cost, id=a.id, need_confidence=need_confidence)


def cmd_plan(a: argparse.Namespace) -> int:
    data = _load(a)
    if (a.by_segment or a.never) and not a.segment:
        raise DataError("--by-segment and --never need --segment COLUMN")
    target = a.target
    if a.overall and a.cost:
        target = float(a.target_raw.rstrip("%"))
    never = tuple(x.strip() for x in a.never.split(",") if x.strip()) if a.never else ()
    policy, plan = build(data, target=target, mode="overall" if a.overall else "rate", method=a.method,
                         delta=a.delta, by_segment=a.by_segment, never=never, cost_bound=a.cost_bound,
                         splits=a.splits, audit_rate=a.audit_rate, per_day=a.per_day)
    plan = round_dict(plan)
    policy.save(a.policy)
    Path(a.md).write_text(markdown(plan), encoding="utf-8")
    Path(a.html).write_text(page(plan), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(_plain(headline(plan)))
    print()
    for k, v in _rows(plan):
        print(f"  {k + ':':40s} {_plain(v)}")
    v = plan["validation"]
    if v and v["mode"] == "rate" and v["rate_mean"] is not None:
        print(f"  {'Held-out check (' + format(v['splits'], ',') + ' splits):':40s} "
              f"{100 * v['share_mean']:.1f}% alone, {100 * v['rate_mean']:.2f}% wrong on average")
    for n in plan["notes"]:
        print(f"  note: {n}")
    print()
    print(f"wrote {a.policy}, {a.md}, {a.html}" + (f", {a.json}" if a.json else ""))
    return 0


def cmd_route(a: argparse.Namespace) -> int:
    policy = Policy.load(a.policy)
    if policy.by_segment or policy.never:
        a.segment = a.segment or policy.segment_column
    data = _load_unlabelled(a)
    counts = {"auto": 0, "person": 0}
    out = open(a.out, "w", newline="", encoding="utf-8") if a.out else None
    try:
        writer = csv.writer(out if out else sys.stdout)
        writer.writerow(["id", "route", "confidence"] + (["segment"] if policy.segment_column else []))
        for c in data.cases:
            r = policy.route(c)
            counts[r] += 1
            if out or a.print:
                writer.writerow([c.id, r, c.confidence] + ([c.segment] if policy.segment_column else []))
    finally:
        if out:
            out.close()
    total = sum(counts.values())
    print(f"{counts['auto']:,} of {total:,} cases to the AI alone ({100 * counts['auto'] / total:.1f}%), "
          f"{counts['person']:,} to people" + (f"; wrote {a.out}" if a.out else ""), file=sys.stderr)
    return 0


def _load_unlabelled(a: argparse.Namespace):
    """New cases have no right-or-wrong yet; give the loader a stand-in column."""
    from .cases import Case, Dataset, pick_columns, read_rows
    rows = read_rows(a.cases)
    if not rows:
        raise DataError(f"{a.cases}: no cases")
    header = list(dict.fromkeys(k for row in rows for k in row))
    cols = pick_columns(header, {"confidence": a.confidence, "id": a.id, "segment": a.segment})
    if "confidence" not in cols:
        raise DataError(f"{a.cases}: no confidence column; name it with --confidence")
    cases = []
    for n, row in enumerate(rows, 1):
        try:
            text = str(row[cols["confidence"]]).strip()
            conf = float(text.rstrip("%"))
        except (KeyError, ValueError):
            raise DataError(f"{a.cases} case {n}: confidence is missing or not a number") from None
        if text.endswith("%") or conf > 1:
            conf /= 100
        seg = row.get(cols["segment"]) if "segment" in cols else None
        cid = str(row.get(cols["id"])) if "id" in cols else str(n)
        cases.append(Case(cid, conf, True, None if seg in (None, "") else str(seg)))
    return Dataset(cases, Path(a.cases).name, cols)


def cmd_monitor(a: argparse.Namespace) -> int:
    policy = Policy.load(a.policy)
    if policy.mode != "rate":
        raise DataError("monitor watches an error-rate promise; this policy limits mistakes per case")
    data = _load(a, need_confidence=False)
    mon = Monitor(policy.target, a.delta)
    for c in data.cases:
        mon.update(not c.correct)
    rate = mon.errors / mon.seen if mon.seen else 0.0
    print(f"{mon.seen:,} audited cases, {mon.errors:,} wrong ({100 * rate:.2f}%); "
          f"target {100 * policy.target:.1f}%")
    print(f"evidence against the target: {mon.evidence:,.2f} (alarm at {mon.threshold:,.0f})")
    if mon.alarm_at is not None:
        print(f"ALARM: the error rate is above {100 * policy.target:.1f}% (first clear at audit {mon.alarm_at:,}). "
              "Send everything to people and run the plan again.")
        return 2
    print("no sign the error rate is above the target")
    return 0


def cmd_sample(a: argparse.Namespace) -> int:
    cases = Desk().draw(a.cases, random.Random(a.seed))
    write_csv(cases, a.out)
    print(f"wrote {a.cases:,} made-up cases to {a.out}")
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    desk = Desk()
    fitter = partial(fit, target=a.target, method=a.method, delta=a.delta, by_segment=a.by_segment,
                     segment_column="queue")
    print(f"{a.runs:,} runs: draw {a.cases:,} made-up past cases, fit, compare with the desk's true error rate")
    s = truth_check(desk, lambda cs: fitter(cs)[0], cases=a.cases, runs=a.runs, seed=a.seed)
    print(f"  promise kept in {100 * s.held:.1f}% of runs (promised: at least {100 * (1 - a.delta):.0f}%)")
    print(f"  true share handled alone: {100 * s.share_mean:.1f}% on average")
    print(f"  true error among those: {100 * s.rate_mean:.2f}% on average, {100 * s.rate_worst:.2f}% at worst")
    print(f"  runs that automated nothing: {s.nothing:,}")
    best = min((t for t in make_grid() if desk.true_rate(t)[1] <= a.target), default=None)
    if best is not None and not a.by_segment:
        sh, r = desk.true_rate(best)
        print(f"  best single cut-off, knowing the truth: {best:.4f} ({100 * sh:.1f}% alone, {100 * r:.2f}% wrong)")
    return 0 if s.held >= 1 - a.delta - 0.02 else 1


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="autopilot", description=(
        "How much can the AI do alone, and how often will it be wrong? Give it past cases; get a "
        "cut-off with a promise, a rollout report, and a monitor."))
    ap.add_argument("--version", action="version", version=f"autopilot {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="find the cut-off and write the rollout report")
    p.add_argument("cases", help="past cases: CSV, TSV, JSON Lines or JSON")
    p.add_argument("--target", required=True, help="most errors allowed, e.g. 3%% (with --overall --cost, a cost per case)")
    p.add_argument("--overall", action="store_true",
                   help="limit mistakes per case over all cases, instead of the error rate among cases handled alone")
    p.add_argument("--method", choices=METHODS, default="scout", help="how cut-offs are tested (default: scout)")
    p.add_argument("--delta", type=share, default=0.05, help="chance the promise fails (default 5%%)")
    p.add_argument("--by-segment", action="store_true", help="a cut-off per segment")
    p.add_argument("--never", metavar="A,B", help="segments that always go to people")
    p.add_argument("--cost-bound", type=float, help="most one case can cost (default: the highest in the file)")
    p.add_argument("--splits", type=int, default=1000, help="held-out splits to check (default 1000; 0 to skip)")
    p.add_argument("--audit-rate", type=share, default=0.05, help="share of the AI's cases a person checks (default 5%%)")
    p.add_argument("--per-day", type=float, help="cases a day, to put the monitor in days")
    p.add_argument("--policy", default="policy.json")
    p.add_argument("--md", default="rollout.md")
    p.add_argument("--html", default="rollout.html")
    p.add_argument("--json", help="also write every number as JSON")
    _columns(p)
    p.set_defaults(run=cmd_plan)

    r = sub.add_parser("route", help="send new cases to the AI or to people with a saved policy")
    r.add_argument("policy")
    r.add_argument("cases")
    r.add_argument("--out", help="write id,route as CSV here (default: counts only)")
    r.add_argument("--print", action="store_true", help="print id,route to the screen")
    rg = r.add_argument_group("columns (found by common names when not given)")
    rg.add_argument("--confidence", metavar="COL")
    rg.add_argument("--id", metavar="COL")
    rg.add_argument("--segment", metavar="COL", help="default: the column the policy was fitted with")
    r.set_defaults(run=cmd_route)

    m = sub.add_parser("monitor", help="check audited cases for a rising error rate (exit code 2 on alarm)")
    m.add_argument("policy")
    m.add_argument("cases", help="audits of cases the AI handled alone, oldest first")
    m.add_argument("--delta", type=share, default=0.01, help="chance of a false alarm, ever (default 1%%)")
    _columns(m, segment=False)
    m.set_defaults(run=cmd_monitor)

    s = sub.add_parser("sample", help="write a made-up support desk's past cases")
    s.add_argument("--cases", type=int, default=5000)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", default="support-desk.csv")
    s.set_defaults(run=cmd_sample)

    v = sub.add_parser("verify", help="check the promise against the made-up desk's true error rates")
    v.add_argument("--target", type=share, default=0.03)
    v.add_argument("--cases", type=int, default=5000)
    v.add_argument("--runs", type=int, default=1000)
    v.add_argument("--method", choices=METHODS, default="scout")
    v.add_argument("--delta", type=share, default=0.05)
    v.add_argument("--by-segment", action="store_true")
    v.add_argument("--seed", type=int, default=1)
    v.set_defaults(run=cmd_verify)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = parser()
    a = ap.parse_args(argv)
    if a.command == "plan":
        a.target_raw = a.target
        if not (a.overall and a.cost):
            try:
                a.target = share(a.target)
            except argparse.ArgumentTypeError as e:
                ap.error(f"--target: {e}")
    try:
        return a.run(a)
    except DataError as e:
        print(f"autopilot: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"autopilot: {e}", file=sys.stderr)
        return 1
