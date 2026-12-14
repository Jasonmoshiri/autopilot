# Sample data

`support-desk.csv` is made up. It holds 5,000 tickets from an imaginary bank's support desk, in five queues (cards, payments, account, lending, fraud). For each ticket it gives the AI's answer, a person's decision and the AI's stated confidence. No real customer, company or model is behind it.

The desk is built to behave like a real overconfident model:
- each queue is overconfident by a different amount;
- the fraud queue is the worst: right only 78% of the time while claiming over 95%.

Because it is simulated, the true error rate above any cut-off is known exactly. `autopilot verify` uses that to test the promise against the truth. The generator is in [simulate.py](../src/autopilot/simulate.py). To rebuild the file:

```console
autopilot sample --cases 5000 --seed 7 --out samples/support-desk.csv
```
