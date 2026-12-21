# Fraud rule backtester

Fraud teams run rule sets nobody has costed. A rule gets added after an
incident, a threshold gets nudged, and no one can say what any single rule
catches or what it costs in false alerts. This tool measures that, honestly:
per-rule precision and recall with confidence intervals, one shared alert
budget split between competing rules, a shadow-mode diff for any change, and a
holdout that was sealed until the method was frozen.

## The result

**Six rules were written. Costing them against a fixed alert budget left two
amount rules. That set lost to a one-line amount threshold by 1.4 points of
case recall, 95% interval [0.4, 2.6], on the pre-registered test.**

The product here is the measurement: a pre-registered test that can say no,
including to my own rules.

| at 25 alerts per 1,000 accounts per day | case recall | alerts actually spent |
| --- | --- | --- |
| `amount >= 592.42` — one line | **85.5%** (81.8–88.5) | 28.5 per 1k/day |
| logistic regression | 84.8% (81.1–87.8) | 15.7 per 1k/day |
| the two frozen rules | 84.1% (80.3–87.2) | 26.5 per 1k/day |

Paired bootstrap over 862 accounts, 10,000 replicates:

| comparison | difference | 95% interval | verdict |
| --- | --- | --- | --- |
| baseline − rules | +1.4% | [+0.4%, +2.6%] | **baseline wins** |
| baseline − logistic | +0.7% | [−0.5%, +2.0%] | tie |
| logistic − rules | +0.7% | [−0.7%, +2.1%] | tie |

The pre-registration, written before the holdout was opened, predicted a tie
and said why: once the rules were costed, the two that survived were both
amount rules, so the set was close to a re-derivation of the baseline it was
being tested against. It came out slightly worse than that. Nothing was
re-fitted in response.

**Secondary:** the logistic regression matched the baseline on recall (a tie)
while spending **45% fewer alerts** — 15.7 against 28.5 per 1,000 accounts per
day, at lift 91× against 51×. A budget-rematched comparison, in which the
baseline and the model are retuned to spend exactly what the rules spent, puts
the model first at 88.9% — but that retuning **picks thresholds using holdout
rows**, so it is a diagnostic for whether the budget gap explains the result,
not a result. It decides nothing, and it was written after the primary number
was known.

## The holdout was opened twice

Not a footnote. The pre-registration says the holdout is evaluated once; it was
evaluated twice.

After the first run, a secondary row looked wrong — the frozen rules were
spending 40.4 alerts per 1,000 accounts per day at a budget they had been tuned
to 10. That led to two bugs in `src/allocate.py`, both in how a threshold is
*recorded* rather than how alerts are chosen: a partial purchase re-derived its
position by scanning for unpaid rows that were already in the union, and a
binary rule reported itself as "on" when it had never been funded.

The fix moved the budget-25 threshold for one rule from 12.746323 to 12.930310.
The holdout had to be scored again.

**What changed: nine alerts.** 4,209 became 4,200. Case recall, every interval
and every verdict are unchanged.

The first run was committed in full before the second was run, and is kept at
[`data/holdout_run1_superseded.json`](data/holdout_run1_superseded.json). The
disclosure is in
[docs/PREREGISTRATION.md](docs/PREREGISTRATION.md#addendum--the-holdout-was-opened-twice).
`allocate.py` now asserts the invariant that was violated: the rows a recorded
threshold admits must be exactly the rows that were paid for.

No threshold, weight, rule set or decision rule was changed in response to a
holdout number. But a second look at a sealed holdout is a real cost, and the
fix being a bug fix does not refund it.

## The data is synthetic

Every transaction comes from [Sparkov](https://github.com/namebrandon/Sparkov_Data_Generation),
an MIT-licensed generator (Copyright © 2016-2022 Brandon Harris), run locally
at a pinned commit from a fixed seed. 1,692,761 transactions, 998 accounts,
2023–2024. No Kaggle account, no API key, no manual download.

**What this can show:** that the machinery is right — point-in-time features
that provably do not leak, intervals computed properly, an alert budget that
behaves as claimed, and a measurement discipline that survives contact with a
holdout.

**What it cannot show:** anything about real fraud. Three limitations matter
most, and all three are properties of the generator rather than of fraud:

1. **Fraud amounts are capped, which is the opposite of real fraud.** The
   largest fraudulent transaction is 1,377.60; the largest legitimate one is
   24,322.36. Above about 1,500 there is no fraud at all. In reality the
   biggest transactions carry more risk, not less — so an amount threshold is
   flattered here in a way it would not be in production.
2. **A card's first fortnight is never scored.** Three rules compare a
   transaction against the card's own past and none may fire until it has 30
   prior transactions. That silences exactly the window where real programmes
   see application fraud and takeover on newly issued cards.
3. **Distance from home is null by construction.** The generator draws every
   merchant coordinate uniformly around the cardholder's home with no regard to
   fraud, and the "travelling" branch is hard-disabled. Measured AUC 0.5070
   (0.4997–0.5142). The rule was kept and its null published rather than
   quietly dropped.

The full list is in [docs/LIMITATIONS.md](docs/LIMITATIONS.md) — thirteen
entries, written as they were found rather than at the end.

## What I would tell a fraud team

- **Compare to a one-line baseline before anything else.** A single amount
  threshold beat a tuned rule set here, and tied a logistic regression. If a
  new model or rule cannot beat one line of code at the same alert volume, that
  is the finding — and it is cheaper to learn on day one than after a quarter
  of engineering.
- **Cost the rule set at a fixed alert budget before adding to it.** Rules do
  not get a budget each; the queue has one size and every rule competes for it.
  Switching off one rule here removed 56% of the alert queue and lost **zero**
  fraud cases. Nobody would have guessed that from the rule's own precision.
- **Report lift, not only precision, whenever the base rate can move.** This
  holdout's precision fell from 24.8% to 24.1% while its lift *rose* from 48.7×
  to 54.0×, because fraud got rarer, not because the rules got worse. Precision
  alone would have read as degradation.

## How it works

Six rules in [`rules.toml`](rules.toml), each one point-in-time feature against
one threshold, with the reasoning written beside it. The engine is about sixty
lines.

**The signal audit runs first.** Before a single rule is written, every rule
family is tested for whether this data can support it at all — a backtester
that reports a carefully tuned threshold for a rule its data cannot support is
reporting noise with a confidence interval around it. Two of the seven families
came back as measured nulls.

| rule family | AUC (95%) | verdict |
| --- | --- | --- |
| amount vs the card's own history | 0.896 (0.890–0.901) | strong |
| amount vs the merchant category's norm | 0.881 (0.876–0.887) | strong |
| unusual hour for this cardholder | 0.671 (0.664–0.678) | moderate |
| velocity, 1 hour | 0.644 (0.637–0.652) | weak |
| new merchant category for this card | 0.627 (0.620–0.635) | weak |
| velocity, 24 hours | 0.505 (0.498–0.512) | **null** |
| distance from home | 0.507 (0.500–0.514) | **null** |

**One budget, split between rules.** `allocate.py` gives the whole set one
queue and repeatedly buys the cheapest fraud, charging each rule only for rows
it *adds* to the union, so a rule that re-flags what others already caught is
funded freely and gains nothing. Given all six rules at any budget tested, it
funds two.

**Shadow mode** answers the question a team asks out loud. Switching off the
hour rule, against the untuned set:

```
                            before      after     change
alerts                     255,538    113,212   -142,326
alerts per 1k accts/day      542.0      240.1     -301.8
precision                     2.0%       4.4%      +2.4%
fraud cases caught           1,220      1,220          0
```

**Account-day, not just transaction.** A team works cases, not rows. If any
alert fires on a card on a day it was being defrauded, the case opens and the
rest of the burst is found. Both units are reported throughout.

## Reproducing

```sh
make reproduce
```

Python 3.11+. No API keys, no accounts, no third-party packages in the
analysis — Faker and numpy are the generator's own dependencies and live in a
throwaway virtualenv under `vendor/`.

The steps run in the order the study was built, and that order *is* the method:

| step | command | what it does |
| --- | --- | --- |
| 1 | `make data` | fetch the pinned generator, generate, load to SQLite |
| 2 | `make describe` | class balance, fraud shape, power check on the split |
| 3 | `make audit` | can this data support each rule family at all? |
| 4 | `make baselines` | B0, the single amount threshold, at a grid of budgets |
| 5 | `make rules` | per-rule metrics, with the leak check |
| 6 | `make sweep sets` | threshold sweep; three candidate sets; freeze the winner |
| 7 | `make shadow` | the diff for one change |
| 8 | `make challenger holdout` | fit and freeze C1, then open the holdout once |

`docs/PREREGISTRATION.md` is committed in a commit *before* the one that scores
the holdout. That ordering is visible in `git log` and is what makes the sealed
-holdout claim checkable rather than asserted.

Generation is reproducible, which took work: the generator's own `datagen.py`
seeds only Faker, leaves `random` and `numpy.random` untouched and runs across
a process pool, so the same seed produced 1,740,062 rows one run and 1,751,181
the next. `src/sparkov_driver.py` calls the same upstream functions in one
process with every stream seeded, modifying nothing upstream; three full-scale
runs now agree byte for byte, and `data/manifest.json` carries a SHA-256 over
the generated bytes so the claim can be checked rather than believed.

## Checks that are part of the method

- **Leak check.** Every point-in-time feature is re-derived the slow, obvious
  way for 11,206 rows across all 862 accounts — 78,442 comparisons — by code
  that shares no logic with the fast path, so it cannot inherit its mistakes.
- **Split guard.** Any module not on a short allow-list raises if it asks for
  holdout rows, including by asking for the whole series, and the guard looks
  past plumbing modules to find the real caller.
- **Allocator invariant.** The rows a recorded threshold admits must be exactly
  the rows that were paid for. This assertion exists because its violation is
  what caused the second holdout look.
- **Set sanity.** An allocated rule set can never score below its own best
  single rule. The first allocator did, which is how a real bug was caught
  rather than published.

## Layout

```
rules.toml                 the rule set — read this first
src/                       stdlib only; see the table above for the order
docs/PRIOR-KNOWLEDGE.md    what was known before the study began
docs/PREREGISTRATION.md    the frozen method, the decision rule, the addendum
docs/LIMITATIONS.md        thirteen entries, dated by the evening found
data/*.json                every published figure, machine-readable
```

## Licence

MIT. The generator is separately MIT, Copyright © 2016-2022 Brandon Harris, and
is fetched rather than vendored.
