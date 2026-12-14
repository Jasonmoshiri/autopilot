# autopilot

[![tests](https://github.com/Jasonmoshiri/autopilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Jasonmoshiri/autopilot/actions/workflows/ci.yml)

**Before you let an AI act alone: how much can it handle, and how often will it be wrong?**

Teams are letting AI answer tickets, route claims and approve invoices on its own. Someone has to sign off on how much it may do without a person, and today that number usually comes from a demo and a hunch. autopilot turns the decisions you already have into that sign-off. You give it past cases: what the AI said, what a person decided, and how sure the AI was. It finds the confidence cut-off above which the AI may act alone, backs that cut-off with a statistical promise ("at most 3% of those wrong, with 95% confidence"), and writes the rollout report a manager can approve. After launch, it watches a small sample of audits and raises an alarm when the error rate drifts above the promise.

![The rollout report for the made-up support desk](docs/report.png)

## What you get

- **A cut-off with a promise.** Not "the model is 92% accurate", but "it can handle 35% of cases alone, and at most 3% of those will be wrong". Where the data can't back any promise, it says so and how many more past cases it would take.
- **The case against trusting the confidence.** Most models are surer than they should be. The report shows how often the AI is really right at each level it claims, and what the obvious rule ("act when it's 90% sure") would have cost.
- **A cut-off per queue, product or customer tier** with `--by-segment`, so a weak queue can't hide behind strong ones. Segments that must always see a person go in `--never`.
- **Mistakes that cost different amounts.** `--overall --cost refund_amount` limits the expected cost of unreviewed mistakes per case instead of their count.
- **A policy file and a router.** `policy.json` holds the cut-offs; `autopilot route` sends new cases to the AI or to a person with it.
- **A monitor that can be checked after every audit.** `autopilot monitor` exits with code 2 when audits show the error rate has risen above the promise. Checking after every audit costs nothing: the false-alarm chance is fixed in advance, however often you look.

Plain Python 3.11 or newer, no dependencies, works offline. The report is one HTML file with no JavaScript, plus the same report in Markdown for a pull request or wiki.

## Try it

```console
pip install "autopilot @ git+https://github.com/Jasonmoshiri/autopilot"
```

The repo ships a made-up support desk: 5,000 past tickets in five queues, with the AI's answer, the person's decision and the AI's confidence ([samples/](samples/)).

```console
autopilot plan samples/support-desk.csv --target 3% --segment queue --per-day 400
```

```text
The AI can handle 35% of cases alone, with at most 3.0% of those wrong (30 per 1,000), promised with 95% confidence.

  Past cases:                              5,000 (the AI was right on 91.5%)
  Cut-off:                                 confidence >= 0.9843
  Handled alone:                           1,730 (34.6%)
  Wrong among those, on the past cases:    32, 1.8% (1.3% to 2.6%)
  Promise:                                 at most 3.0% wrong among cases handled alone, with 95% confidence
  Mistakes per 1,000 handled alone:        at most 30 (18 on the past cases)
  Sent to people:                          3,270 (65.4%)
  Held-out check (1,000 splits):           33.7% alone, 1.84% wrong on average
  note: right or wrong comes from comparing 'ai_decision' with 'human_decision', ignoring case and spacing

wrote policy.json, rollout.md, rollout.html
```

Then route new cases and watch the audits:

```console
autopilot route policy.json new-tickets.csv --out routed.csv
autopilot monitor policy.json audits.csv
```

### Your own cases

A CSV, TSV, JSON Lines or JSON file with one row per past case. autopilot finds the columns by their usual names, or you name them:

| What | Flag | Found automatically as |
|---|---|---|
| How sure the AI was, 0 to 1 or a percentage | `--confidence` | confidence, score, probability, … |
| Whether the AI was right, 1/0 or yes/no | `--correct` | correct, is_correct, match, … |
| Or: the AI's answer and the person's decision | `--ai`, `--human` | prediction, ai_decision / label, human_decision, … |
| A segment: queue, product, region | `--segment` | (only when named) |
| What a mistake costs | `--cost` | (only when named) |

The confidence doesn't have to be honest, only to rank cases from safer to riskier. A log-probability squashed to 0..1, a verifier's score or a vote share all work.

## How the promise works

autopilot can make two promises, and they answer different questions.

| | Promise | Method |
|---|---|---|
| default | Of the cases the AI handles alone, at most *target* are wrong, with probability 1 − *delta* | Learn-then-Test ([Angelopoulos et al., 2021](https://arxiv.org/abs/2110.01052)) with exact binomial tests |
| `--overall` | Across all cases, unreviewed mistakes (or their cost) average at most *target* per case | Conformal risk control ([Angelopoulos et al., ICLR 2024](https://arxiv.org/abs/2208.02814)) |

For the default promise, every cut-off on a fixed grid is a hypothesis: "above this cut-off, the AI is wrong more than 3% of the time". A cut-off may be used only if an exact binomial test rejects that. There are two ways to share the 5% risk across the grid:

- **scout** (the default) sets a fifth of the cases aside to choose where to start: the strictest cut-off that already looks comfortably safe. The other four fifths then test that cut-off and each looser one in turn, each at the full 5%, and stop at the first that fails. The order is fixed before the testing cases are looked at, so no correction is needed.
- **bonferroni** tests every cut-off on all the cases at 5% divided by the number of cut-offs, and keeps the loosest that passes. It's simpler, and it keeps the promise with room to spare, but it automates less.

With `--by-segment`, each segment gets an equal share of the 5%, so the promises hold for all segments at once.

Both promises rest on one assumption: the past cases are like the future ones. They must come from the same model, the same prompt and the same mix of work, and be a fair sample rather than the cases someone chose to review. The monitor exists because that assumption wears out.

## Results

These results come from the made-up desk, where the true error rate above any cut-off is known exactly ([simulate.py](src/autopilot/simulate.py)). That is what makes it a fair test of the promise itself: real data would judge the promise against another noisy sample. Each run below draws 5,000 fresh past cases, fits a cut-off for a 3% target, and checks it against the truth. Reproduce any row with `autopilot verify` (under 20 seconds).

| 1,000 runs, 5,000 past cases each, target 3% | Promise kept | Share handled alone (true) | True error among those, average |
|---|---:|---:|---:|
| scout (default) | 95.9% of runs | 36.0% | 2.02% |
| bonferroni | 99.9% | 29.2% | 1.59% |
| scout, a cut-off per queue | 99.6% | 14.3% | 1.19% |
| best single cut-off, knowing the truth | – | 45.0% | 2.58% |

- The promise is 95%, and scout keeps it in 95.9% of runs: it uses almost all of its allowance, and that is where its extra automation comes from. Bonferroni gives up 7 points of automation to keep the promise 99.9% of the time.
- A cut-off per queue costs automation at this size: five queues split the evidence five ways, and the fraud queue never earns a cut-off. With one shared cut-off, though, the fraud queue runs at 4.8% wrong while the desk as a whole stays under 3%. The report flags exactly that.
- The obvious rule does badly on this desk. "Act when the AI is at least 90% sure" hands it 93% of the work at 7.2% wrong, more than twice the target:

| Rule, on the sample desk | Handled alone | Wrong among those (95% range) |
|---|---:|---:|
| confidence ≥ 0.80 | 99.5% | 8.3% (7.5% to 9.1%) |
| confidence ≥ 0.90 | 93.1% | 7.2% (6.5% to 8.0%) |
| confidence ≥ 0.95 | 73.7% | 4.7% (4.1% to 5.5%) |
| confidence ≥ 0.99 | 23.8% | 1.1% (0.6% to 1.9%) |
| **autopilot** | **34.6%** | **1.8% (1.3% to 2.6%)** |

For the monitor at 400 tickets a day, with 5% of the AI's cases audited: if the true error rate doubles to 6%, the alarm sounds after about 442 audits, or 64 days (90% of the time within 896 audits). The false-alarm chance stays at 1% however long it runs. Auditing more makes it faster.

## What it does not do

- It doesn't make the AI better. It tells you how far to trust the AI you have, and the report shows where that trust runs out.
- It can't promise anything about cases unlike the past ones. A new product line, a new model version or a reworded prompt means a new plan.
- It needs enough past cases. At a 3% target and 95% confidence, a desk like the sample needs a few thousand before anything passes. With fewer, the plan says nothing passed and roughly how many cases would change that.
- The rate promise is about the cases handled alone as a group, not each case. A segment that matters on its own needs `--by-segment` or `--never`.

## Development

```console
git clone https://github.com/Jasonmoshiri/autopilot && cd autopilot
python -m unittest discover -s tests -v          # with PYTHONPATH=src, or after pip install -e .
autopilot verify --target 3% --runs 1000         # the promise against the desk's exact truth
autopilot sample --cases 5000 --seed 7 --out samples/support-desk.csv   # rebuild the sample
```

The tests check the binomial tails against brute-force sums, the monitor's false-alarm rate when the error rate sits right at the target, both promises against the desk's exact truth, the loader's error messages, and the commands end to end. They run in about four seconds.

An [Agent Skill](skills/rollout-plan/SKILL.md) is included, so a coding agent can run a rollout plan on a team's decision log and explain the result.

## How it's built

I ship software by directing AI coding agents and owning its correctness. autopilot was built with Claude Code. The statistics come from the published papers linked above. Every design choice, such as scout over Bonferroni, where scouting starts and how much to set aside, was measured against the made-up desk's exact truth before it was kept.

## License

MIT
