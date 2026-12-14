---
name: rollout-plan
description: Decide how much of a task an AI may do without a person, from a log of past cases. Use when someone asks what share of tickets, claims, invoices or other decisions can be automated, at what error rate, or wants a sign-off report or a monitor for an AI that acts alone.
---

# Rollout plan with autopilot

Use the `autopilot` command line (`pip install "autopilot @ git+https://github.com/Jasonmoshiri/autopilot"`).

## 1. Get the past cases into one file

One row per past case: the AI's confidence and either a right/wrong column or the AI's answer next to the person's decision. CSV, TSV, JSON Lines or JSON. Leave out personal fields that aren't needed; autopilot uses only the columns it is told about.

Check before going further:
- The cases are a fair sample of the work, not only the ones someone chose to review.
- They all come from the same model and prompt that will run in production.
- There are at least a few thousand. With fewer, expect the plan to say nothing passed.

## 2. Plan

```console
autopilot plan cases.csv --target 3% [--segment queue] [--by-segment] [--never fraud] [--per-day 400]
```

- `--target` is the most errors allowed among cases the AI handles alone. Ask the owner of the process for it; don't pick it yourself.
- Add `--segment` whenever there's a natural split (queue, product, region). The report then warns when one segment runs over the target under a shared cut-off. Use `--by-segment` to hold each segment to the target on its own.
- If mistakes cost very different amounts, use `--overall --cost COLUMN --target AMOUNT_PER_CASE`.

## 3. Explain the result

Read `rollout.md` and report, in plain words:
- the headline (share handled alone, the promise, mistakes per 1,000);
- the "Why not just trust the confidence?" table: what the obvious rule would have cost;
- any segment warning, and any segment left to people with its reason;
- the monitor plan: the audit rate and how long a doubling of the error rate takes to show.

Never describe the promise as covering each case, or as holding after the model, prompt or mix of work changes.

## 4. After launch

Audit a random sample of the AI's cases and run `autopilot monitor policy.json audits.csv` after each batch. Exit code 2 means the error rate is above the promise: send everything to people and run the plan again.
