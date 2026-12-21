# What was known before the study began

Committed on the first evening, before any rule was written, any threshold chosen,
or any study data generated. It exists so that nothing in this repository can later
be presented as a discovery when it was in fact already known.

## Why this file exists

Choosing a data source responsibly means looking at the data first: checking the
licence, checking it still downloads, and checking it can support the rules the
project intends to test. That inspection produced numbers. Those numbers are prior
knowledge, and prior knowledge that is not written down tends to get re-presented
later as a result.

So everything learned during source selection is recorded here, in full, before the
study dataset exists.

## The scouting sample

Not the study dataset. A throwaway run, deleted afterwards, used only to decide
whether this generator was worth building on.

| | |
| --- | --- |
| Generator | `github.com/namebrandon/Sparkov_Data_Generation`, commit `b5eb45c` |
| Command | `datagen.py -n 300 -seed 11 -o out_big 01-01-2020 12-31-2020` |
| Rows | 262,082 |
| Accounts | 299 |
| Period | 2020-01-01 to 2020-12-31, 366 days |
| Fraud rows | 2,827 (1.079%) |

The study dataset uses a **different seed and a different, later date window**, so no
threshold in this repository is fitted to the rows above.

## What the scouting sample showed

### Per-rule separation

| Rule family | Fraud | Legitimate | Verdict |
| --- | --- | --- | --- |
| Amount | median 422.07 | median 43.55 | strong |
| Hour of day | 84.5% in 22:00–03:59 | 23.2% | strong |
| New merchant category for the card | 25.9% of rows | 1.2% | strong, confounded by history length |
| Velocity, prior 1 h | mean 0.91 | mean 0.34 | weak |
| Velocity, prior 24 h | mean 3.76 | mean 4.10 | none, and inverted |
| Distance from home | p50 78.8 km, p95 119.5 | p50 78.9 km, p95 121.0 | **none** |

### Amount by merchant category

Fraud amounts run high in 10 of 14 categories and **low** in `grocery_net`
(21.27 against a legitimate median of 63.98). Three categories show no separation at
all. A rule scored against each category's own norm therefore needs to be two-sided,
not a single upper threshold.

### Indicative rule performance

Measured on the scouting sample, at transaction level, with 299 accounts over 366 days:

```
amount > 300                     precision 25.3%   recall 64.2%    66 alerts/1k accounts/day
|z| vs category norm > 12        precision 37.9%   recall 47.0%    32 alerts/1k accounts/day
amount > 300 AND hour 22-03      precision 55.1%   recall 52.8%    25 alerts/1k accounts/day
```

These are the numbers that justified building the project: a combined rule set beats a
single amount threshold at a lower alert budget, so the backtest has something real to
measure. They are **not** results. They are the prior.

## Known before the study: why the distance rule cannot work

This is not an empirical observation that might change with another seed. It is a
property of the generator's source code.

In `datagen_transaction.py`, lines 58–67, the merchant coordinate is drawn uniformly
within a radius of the customer's **home address**:

```python
# not traveling, so use 1 decimial degree (~70mile) radius around home address
rad = 1
if is_traveling:
    rad = (float(travel_max) / 100) * 1.43
merch_lat  = fake.coordinate(center=float(cust_lat),  radius=rad)
merch_long = fake.coordinate(center=float(cust_long), radius=rad)
```

The wider radius is unreachable, because `profile_weights.py` line 220 hard-codes:

```python
is_traveling = False
```

The commented-out lines directly above it show the travel logic was disabled
deliberately. There is no `is_fraud` branch anywhere in this code path: fraudulent and
legitimate merchant locations are drawn from the same distribution, around the same
point, with the same radius.

The distance-from-home rule is therefore expected to score at chance. It is kept in the
rule set anyway, and its null result is published, because a backtester that quietly
drops the rules its data cannot support is not measuring honestly.

## Known before the study: how fraud is placed in time

From `datagen_transaction.py`, lines 128–147:

- `fraud_flag = random.randint(0,100)`, and fraud is generated when `fraud_flag < 99`
  — so roughly **98% of cards are compromised exactly once**.
- `fraud_interval = random.randint(1,1)` — each compromise is a **single-day window**.
- `rand_interval = random.randint(1, total_days - 7)` — that window is placed
  **uniformly at random** across the whole period.

Two consequences, both known in advance:

1. Fraud arrives in **bursts on one card-day**, not as scattered single transactions.
   Account-day is therefore the evaluation unit that matches how the data is built, and
   results are reported at both transaction and account-day level.
2. Fraud is uniform in time while legitimate volume is **not** — the generator weights
   30 November to 31 December at 200 and January to February at 75. The fraud *rate*
   therefore falls across the year as an artefact of rising legitimate volume, with no
   change in fraud behaviour at all. In the scouting sample it fell from 1.886% in
   January to 0.472% in December.

Because of (2), precision on a later holdout period will drop even if the rules are
working exactly as well as before. Every precision figure in this repository is
therefore published next to its **lift** (precision divided by the base rate for the
same period) and next to that base rate, so a reader can tell "the rules got worse"
apart from "fraud got rarer".

## What this prior does not cover

No threshold, no feature definition, no model coefficient and no combination rule has
been chosen at the time of writing. The figures above are distributional summaries and
two arithmetic combinations of raw columns. The rule set, its thresholds, the
challenger model and the holdout decision rule are all still to be written.
