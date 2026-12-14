"""Write the rollout plan as Markdown (for a pull request or wiki) and as one offline HTML page."""

from __future__ import annotations

import html
import json
import math

from .plan import headline


def _pct(x: float | None, places: int = 1) -> str:
    return "–" if x is None else f"{100 * x:.{places}f}%"


def _cell(x: object) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def _n(x: int) -> str:
    return f"{x:,}"


def _range(row: dict) -> str:
    if row["rate"] is None:
        return "–"
    return f"{_pct(row['rate'])} ({_pct(row['low'])} to {_pct(row['high'])})"


def _promise(plan: dict) -> str:
    s = plan["settings"]
    if s["mode"] == "rate":
        return f"at most {_pct(s['target'])} wrong among cases handled alone, with {1 - s['delta']:.0%} confidence"
    if s["cost_bound"] == 1:
        return f"at most {s['target']:g} unreviewed mistakes per case, on average over all cases"
    return f"expected cost of unreviewed mistakes at most {s['target']:g} per case, over all cases"


def _cutoff(plan: dict) -> str:
    th = plan["policy"]["thresholds"]
    if "*" in th:
        return "nothing: every case goes to a person" if th["*"] is None else f"confidence ≥ {th['*']:.4f}"
    parts = [f"{k} ≥ {v:.4f}" if v is not None else f"{k}: people only" for k, v in th.items()]
    return "; ".join(parts)


def _rows(plan: dict) -> list[tuple[str, str]]:
    p = plan["past"]
    s = plan["settings"]
    rows = [
        ("Past cases", f"{_n(p['cases'])} (the AI was right on {_pct(plan['overall_accuracy'])})"),
        ("Cut-off", _cutoff(plan)),
        ("Handled alone", f"{_n(p['automated'])} ({_pct(p['share'])})"),
        ("Wrong among those, on the past cases", f"{_n(p['errors'])}, {_range(p)}" if p["automated"] else "–"),
        ("Promise", _promise(plan)),
    ]
    if s["mode"] == "rate":
        seen = "–" if p["rate"] is None else f"{1000 * p['rate']:.0f} on the past cases"
        rows.append(("Mistakes per 1,000 handled alone", f"at most {1000 * s['target']:.0f} ({seen})"))
    rows.append(("Sent to people", f"{_n(p['cases'] - p['automated'])} ({_pct(1 - p['share'])})"))
    return rows


def _method_line(plan: dict) -> str:
    s = plan["settings"]
    if s["mode"] == "overall":
        return ("Method: conformal risk control on a grid of "
                f"{s['grid']} cut-offs; one case costs at most {s['cost_bound']:g}.")
    how = ("a fifth of the cases chose where to start, the rest tested each cut-off in turn"
           if s["method"] == "scout" else f"every one of {s['grid']} cut-offs tested, with a Bonferroni correction")
    seg = " Each segment has its own cut-off, and the promises hold together." if s["by_segment"] else ""
    return f"Method: Learn-then-Test with exact binomial tests ({how}).{seg}"


def markdown(plan: dict) -> str:
    out = [f"# Rollout plan: {plan['source']}", "", f"**{headline(plan)}**", "", "| | |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in _rows(plan)]
    out += ["", _method_line(plan), ""]

    out += ["## Why not just trust the confidence?", "",
            "| Rule | Handled alone | Wrong among those (95% range) |", "|---|---:|---:|"]
    for r in plan["naive"]:
        out.append(f"| confidence ≥ {r['threshold']:.2f} | {_pct(r['share'])} | {_range(r)} |")
    p = plan["past"]
    out.append(f"| **autopilot** | **{_pct(p['share'])}** | **{_range(p)}** |")
    out.append("")

    if plan["segments"]:
        out += ["## By segment", "", "| Segment | Cases | AI right | Cut-off | Handled alone | Wrong among those |",
                "|---|---:|---:|---|---:|---:|"]
        for r in plan["segments"]:
            cut = ("never automated" if r["never"] else
                   "people only" if r["threshold"] is None else f"≥ {r['threshold']:.4f}")
            out.append(f"| {_cell(r['segment'])} | {_n(r['cases'])} | {_pct(r['accuracy'])} | {cut} | "
                       f"{_pct(r['share'])} | {_range(r)} |")
        reasons = [(r["segment"], r["reason"]) for r in plan["segments"] if r["reason"]]
        warn = over_target(plan)
        if reasons or warn:
            out.append("")
            out += [f"- **{name}**: {why}" for name, why in reasons]
            out += [f"- **Warning**, {_over_note(r, plan['settings']['target'])}" for r in warn]
        out.append("")

    out += ["## How sure the AI says it is, against how often it's right", "",
            "| Stated confidence | Cases | Average stated | Actually right | Gap |", "|---|---:|---:|---:|---:|"]
    for r in plan["calibration"]:
        out.append(f"| {r['low']:.3f} to {r['high']:.3f} | {_n(r['cases'])} | {_pct(r['stated'])} | "
                   f"{_pct(r['actual'])} | {100 * r['gap']:+.1f} pts |")
    out.append("")

    v = plan["validation"]
    if v:
        out += ["## Checked on held-out cases", "",
                f"{v['splits']:,} random splits: fit on {v['calibration']:,} cases, count mistakes on the other "
                f"{v['held_out']:,}.", ""]
        if v["mode"] == "rate":
            out += [f"- Handled alone: {_pct(v['share_mean'])} on average.",
                    f"- Wrong among those: {_pct(v['rate_mean'])} on average, {_pct(v['rate_p95'])} at the 95th "
                    f"percentile; at or under the target in {_pct(v['within'], 0)} of splits that automated anything."
                    if v["rate_mean"] is not None else "- No split automated anything.",
                    f"- Splits that automated nothing: {v['empty']:,}.",
                    "- The held-out half is a sample too, so some splits land over the target by chance even when "
                    "the true rate is under it."]
        else:
            out += [f"- Handled alone: {_pct(v['share_mean'])} on average.",
                    f"- Unreviewed mistakes per case: {v['cost_mean']:.4f} on average (target {v['target']:g})."]
        out.append("")

    a = plan["audit"]
    if a:
        out += ["## Watching it after launch", ""]
        out.append(f"Have a person check {_pct(a['rate'], 0)} of the cases the AI handled alone, picked at random, "
                   "and feed the results to `autopilot monitor`. It may be checked after every audit.")
        if a["median"]:
            line = (f"If the true error rate doubles to {_pct(a['double'])}, the alarm sounds after about "
                    f"{_n(a['median'])} audits (90% of the time within {_n(a['p90'])})" if a["p90"] else
                    f"If the true error rate doubles to {_pct(a['double'])}, the alarm sounds after about "
                    f"{_n(a['median'])} audits")
            if a.get("median_days"):
                line += f", about {a['median_days']:.0f} days at {a['per_day']:,.0f} cases a day"
            out.append(line + ".")
        out.append(f"While the rate is at or under the target, the chance of a false alarm, ever, is at most "
                   f"{_pct(a['false_alarm'], 0)}. Run the plan again when the model, the prompt or the mix of "
                   "cases changes.")
        out.append("")

    if plan["to_people"]:
        out += ["## What goes to people", "", "| AI's answer | Cases |", "|---|---:|"]
        out += [f"| {_cell(k)} | {_n(v)} |" for k, v in plan["to_people"]]
        out.append("")
    if plan["notes"]:
        out += ["## Notes", ""] + [f"- {n}" for n in plan["notes"]] + [""]
    out.append(f"*autopilot {plan['autopilot']}*")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- HTML

def _nice_max(x: float) -> float:
    if x <= 0:
        return 0.01
    exp = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if m * exp >= x:
            return m * exp
    return 10 * exp


def _tick(v: float, step: float) -> str:
    places = 0 if abs(round(100 * step) - 100 * step) < 1e-9 else 1
    return f"{100 * v:.{places}f}%"


def over_target(plan: dict) -> list[dict]:
    """Segments whose past error rate, under a single shared cut-off, is above the target."""
    s = plan["settings"]
    if s["mode"] != "rate" or s["by_segment"]:
        return []
    return [r for r in plan["segments"] if r["rate"] is not None and r["rate"] > s["target"] and r["automated"]]


def _over_note(r: dict, target: float) -> str:
    return (f"{r['segment']}: {_pct(r['rate'])} of the cases handled alone were wrong, above the {_pct(target)} "
            "target. The promise covers all cases together, so a weak segment can hide behind strong ones; "
            "add --by-segment to hold each segment to the target on its own.")


def chart(plan: dict) -> str:
    """The trade-off: share handled alone against the error rate among them, one point per cut-off."""
    pts = [r for r in plan["curve"] if r["rate"] is not None and r["automated"] > 0]
    if len(pts) < 2:
        return ""
    s, p = plan["settings"], plan["past"]
    target = s["target"] if s["mode"] == "rate" else None
    W, H, L, R, T, B = 680, 320, 56, 24, 20, 44
    pw, ph = W - L - R, H - T - B
    top = _nice_max(max(max(r["rate"] for r in pts), (target or 0) * 1.6) * 1.05)
    x = lambda v: L + v * pw
    y = lambda v: T + ph - (v / top) * ph
    e = html.escape
    g = []
    step = top / 4
    for i in range(5):
        v = i * step
        g.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                 f'<text class="tick" x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{_tick(v, step)}</text>')
    for i in range(5):
        v = i / 4
        anchor = "start" if i == 0 else ("end" if i == 4 else "middle")
        g.append(f'<text class="tick" x="{x(v):.1f}" y="{T + ph + 18}" text-anchor="{anchor}">{100 * v:.0f}%</text>')
    g.append(f'<line class="axis" x1="{L}" x2="{L + pw}" y1="{T + ph}" y2="{T + ph}"/>')
    g.append(f'<text class="title" x="{L + pw / 2}" y="{H - 6}" text-anchor="middle">Share of cases the AI handles alone</text>')
    g.append(f'<text class="title" x="14" y="{T + ph / 2}" text-anchor="middle" transform="rotate(-90 14 {T + ph / 2})">Wrong among those</text>')
    if target is not None:
        g.append(f'<line class="ref" x1="{L}" x2="{L + pw}" y1="{y(target):.1f}" y2="{y(target):.1f}"/>'
                 f'<text class="reflabel" x="{L + pw}" y="{y(target) - 6:.1f}" text-anchor="end">target {_pct(target)}</text>')
    ordered = sorted(pts, key=lambda r: r["share"])
    path = " ".join(f"{'M' if i == 0 else 'L'}{x(r['share']):.1f},{y(r['rate']):.1f}" for i, r in enumerate(ordered))
    g.append(f'<path class="line" d="{path}"/>')
    naive = next((r for r in plan["naive"] if r["threshold"] == 0.9 and r["rate"] is not None), None)
    if naive:
        nx, ny = x(naive["share"]), y(naive["rate"])
        anchor = "end" if nx > L + pw * 0.6 else "start"
        dx = -10 if anchor == "end" else 10
        g.append(f'<circle class="naive" cx="{nx:.1f}" cy="{ny:.1f}" r="5"/>'
                 f'<text class="label" x="{nx + dx:.1f}" y="{ny - 8:.1f}" text-anchor="{anchor}">'
                 f'trust ≥ 0.90: {_pct(naive["rate"])} wrong</text>')
    if p["automated"] and p["rate"] is not None:
        cx, cy = x(p["share"]), y(p["rate"])
        anchor = "end" if cx > L + pw * 0.6 else "start"
        dx = -12 if anchor == "end" else 12
        g.append(f'<circle class="pick" cx="{cx:.1f}" cy="{cy:.1f}" r="5"/>'
                 f'<text class="label strong" x="{cx + dx:.1f}" y="{cy + 18:.1f}" text-anchor="{anchor}">'
                 f'autopilot: {_pct(p["share"], 0)} alone, {_pct(p["rate"])} wrong</text>')
    for r in pts:
        tip = (f"cut-off {r['threshold']:.4f}: {_pct(r['share'])} alone, {_pct(r['rate'])} wrong "
               f"({_n(r['errors'])} of {_n(r['automated'])})")
        g.append(f'<circle class="hit" cx="{x(r["share"]):.1f}" cy="{y(r["rate"]):.1f}" r="9"><title>{e(tip)}</title></circle>')
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Share handled alone against error rate, '
            f'one point per cut-off">{"".join(g)}</svg>')


CSS = """
:root{color-scheme:light;--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;
--axis:#c2c2c2;--ring:rgba(11,11,11,.10);--series:#257de0;--good:#006c10;--warn:#8a5a00}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){color-scheme:dark;--page:#0b0b0b;
--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--ring:rgba(255,255,255,.10);
--series:#338ced;--good:#53c556;--warn:#f2b84b}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:920px;margin:0 auto;padding:32px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:34px 0 10px}
.lead{font-size:18px;font-weight:600;margin:14px 0 20px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:16px 18px;margin:12px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--ink2);font-weight:600;font-size:13px}td.n,th.n{text-align:right}
tr.us td{font-weight:650}.kv td:first-child{color:var(--ink2);width:34%}
.muted{color:var(--ink2);font-size:13px}.over{color:var(--warn)}.ok{color:var(--good)}
svg{width:100%;height:auto;display:block}
svg .grid{stroke:var(--grid);stroke-width:1}svg .axis{stroke:var(--axis);stroke-width:1}
svg .tick,svg .title{fill:var(--ink2);font-size:12px}svg .title{font-size:12.5px}
svg .line{fill:none;stroke:var(--series);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
svg .ref{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}
svg .reflabel,svg .label{fill:var(--ink2);font-size:12px}svg .label.strong{fill:var(--ink);font-weight:600}
svg .pick{fill:var(--series);stroke:var(--surface);stroke-width:2}
svg .naive{fill:var(--surface);stroke:var(--ink2);stroke-width:2}
svg .hit{fill:transparent;stroke:none}svg .hit:hover{fill:var(--series);fill-opacity:.18}
details summary{cursor:pointer;color:var(--ink2);font-size:13px;margin-top:8px}
code{font-size:13px}
"""


def _table(head: list[str], rows: list[list[str]], numeric: set[int], highlight: int | None = None) -> str:
    th = "".join(f'<th class="n">{h}</th>' if i in numeric else f"<th>{h}</th>" for i, h in enumerate(head))
    body = []
    for j, r in enumerate(rows):
        cls = ' class="us"' if j == highlight else ""
        tds = "".join(f'<td class="n">{c}</td>' if i in numeric else f"<td>{c}</td>" for i, c in enumerate(r))
        body.append(f"<tr{cls}>{tds}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def page(plan: dict) -> str:
    e = html.escape
    s, p = plan["settings"], plan["past"]
    parts = [f"<h1>Rollout plan: {e(plan['source'])}</h1>",
             f'<p class="lead">{e(headline(plan))}</p>',
             '<div class="card"><table class="kv"><tbody>' +
             "".join(f"<tr><td>{e(k)}</td><td>{e(v)}</td></tr>" for k, v in _rows(plan)) +
             f'</tbody></table><p class="muted">{e(_method_line(plan))}</p></div>']

    svg = chart(plan)
    if svg:
        curve_rows = [[f"{r['threshold']:.4f}", _n(r["automated"]), _pct(r["share"]), _n(r["errors"]), _pct(r["rate"])]
                      for r in plan["curve"] if r["automated"]]
        parts += ["<h2>The trade-off</h2>",
                  '<div class="card">' + svg +
                  '<p class="muted">Each point is one cut-off, measured on the past cases. Hover a point for its '
                  'numbers. Points below the dashed line looked fine on these cases, but only the ones that passed '
                  'the test carry the promise.</p>'
                  "<details><summary>Table view</summary>" +
                  _table(["Cut-off", "Handled alone", "Share", "Wrong", "Rate"], curve_rows, {1, 2, 3, 4}) +
                  "</details></div>"]

    naive_rows = [[f"confidence ≥ {r['threshold']:.2f}", _pct(r["share"]), e(_range(r))] for r in plan["naive"]]
    naive_rows.append(["autopilot", _pct(p["share"]), e(_range(p))])
    parts += ["<h2>Why not just trust the confidence?</h2>",
              '<div class="card">' + _table(["Rule", "Handled alone", "Wrong among those (95% range)"],
                                            naive_rows, {1, 2}, highlight=len(naive_rows) - 1) + "</div>"]

    if plan["segments"]:
        rows = []
        for r in plan["segments"]:
            cut = ("never automated" if r["never"] else
                   "people only" if r["threshold"] is None else f"≥ {r['threshold']:.4f}")
            rows.append([e(r["segment"]), _n(r["cases"]), _pct(r["accuracy"]), cut, _pct(r["share"]), e(_range(r))])
        notes = "".join(f"<li><b>{e(r['segment'])}</b>: {e(r['reason'])}</li>" for r in plan["segments"] if r["reason"])
        notes += "".join(f'<li class="over">{e(_over_note(r, s["target"]))}</li>' for r in over_target(plan))
        parts += ["<h2>By segment</h2>", '<div class="card">' +
                  _table(["Segment", "Cases", "AI right", "Cut-off", "Handled alone", "Wrong among those"], rows,
                         {1, 2, 4, 5}) + (f'<ul class="muted">{notes}</ul>' if notes else "") + "</div>"]

    cal = [[f"{r['low']:.3f} to {r['high']:.3f}", _n(r["cases"]), _pct(r["stated"]), _pct(r["actual"]),
            f'<span class="{"over" if r["gap"] > 0.01 else "ok"}">{100 * r["gap"]:+.1f} pts</span>']
           for r in plan["calibration"]]
    parts += ["<h2>How sure the AI says it is, against how often it's right</h2>",
              '<div class="card">' + _table(["Stated confidence", "Cases", "Average stated", "Actually right", "Gap"],
                                            cal, {1, 2, 3, 4}) +
              '<p class="muted">A positive gap means the AI is surer than it should be. autopilot does not need the '
              "confidence to be honest, only to rank cases from safer to riskier.</p></div>"]

    md = markdown(plan)
    for title in ("## Checked on held-out cases", "## Watching it after launch"):
        if title in md:
            block = md.split(title, 1)[1].split("\n## ", 1)[0].strip()
            items = []
            for line in block.splitlines():
                line = line.strip()
                if not line:
                    continue
                text = e(line[2:] if line.startswith("- ") else line).replace("`", "")
                items.append(f"<li>{text}</li>" if line.startswith("- ") else f"<p>{text}</p>")
            body = "".join(items)
            body = body.replace("</p><li>", "</p><ul><li>", 1) if "<li>" in body else body
            if "<ul>" in body:
                body += "</ul>"
            parts += [f"<h2>{e(title[3:])}</h2>", f'<div class="card">{body}</div>']

    if plan["to_people"]:
        rows = [[e(str(k)), _n(v)] for k, v in plan["to_people"]]
        parts += ["<h2>What goes to people</h2>",
                  f'<div class="card">{_table(["AI answer", "Cases"], rows, {1})}'
                  f'<p class="muted">{_n(plan["people_total"])} cases in all; the {len(rows)} most common answers shown.</p></div>']
    if plan["notes"]:
        parts += ['<p class="muted">' + "<br>".join(e(n) for n in plan["notes"]) + "</p>"]
    parts.append(f'<p class="muted">autopilot {e(plan["autopilot"])}</p>')
    data = json.dumps(plan, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return ("<!DOCTYPE html><html lang=en><head><meta charset=utf-8>"
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="darkreader-lock">'
            f"<title>Rollout plan: {e(plan['source'])}</title><style>{CSS}</style></head><body><main>"
            + "".join(parts) +
            f'</main><script type="application/json" id="plan">{data}</script></body></html>\n')
