# Pre-registration

Written and committed **before** the holdout period (2024-07-01 to 2024-12-31)
was evaluated for the first time. Nothing below was chosen after seeing a
holdout number.

The holdout has been counted — rows, accounts, base rate — for the power check
described in `docs/PRIOR-KNOWLEDGE.md`. No rule, threshold, feature or model
has been scored against it.

## Frozen artefacts

| What | Where | Value |
| --- | --- | --- |
| Train/holdout boundary | `src/split.py` | `TRAIN_END = 2024-06-30` |
| Account eligibility | `src/ingest.py` | decided on training rows only; 136 of 998 accounts excluded |
| Merchant-category norms | `data/category_norms.json` | fitted on training rows, unlabelled |
| Chosen rule set | `data/frozen_rules.json` | set C — `amount_vs_own_history`, `amount_vs_category_norm`, `new_merchant_category` |
| Frozen thresholds | `data/frozen_rules.json` | `amt_robust_z_customer > 11.068706`, `amt_robust_z_category > 12.746323`; `new_merchant_category` unfunded at this budget — **the second value was later corrected to 12.930310, see the addendum** |
| Decision budget | `src/compare_sets.py` | 25 alerts per 1,000 accounts per day |
| Warm-up | `src/features.py` | 30 prior transactions |

Replaying the frozen thresholds on training costs 25.2 alerts per 1,000
accounts per day — slightly above the 25 target, because each threshold is
snapped outward to a tie boundary so that it describes a deployable rule. The
thresholds are the artefact; 25.2 is what they actually cost.

## How the rule set was chosen

Three candidate sets were compared at matched budgets of 10, 25 and 50 alerts
per 1,000 accounts per day, with a shared budget split between each set's rules
by the allocator in `src/allocate.py`. The stated selection rule was:

> Choose the set with the highest account-day recall at a budget of 25 alerts
> per 1,000 accounts per day. If a simpler set's Wilson 95% interval overlaps
> the best set's, prefer the simpler set. Ties go to fewer rules, never to more.

All three sets scored **identically** at all three budgets, because the
allocator never funds the other three rules at any budget tested. Set C won on
simplicity. The three dropped rules are not being judged harshly — they are
outbid: every alert they would raise is one the funded rules would rather spend
elsewhere.

## The primary comparison

**One** comparison decides this study. Everything else is secondary and is
labelled as such wherever it is reported.

> **Primary: account-day (case) recall on the holdout, at the budget of 25
> alerts per 1,000 accounts per day, between three methods — the frozen rule
> set, B0 (single amount threshold), and C1 (logistic regression).**

Budgets of 10 and 50 are **secondary**. Transaction-level metrics are
**secondary**. A secondary result cannot overturn the primary one, and will not
be presented as if it could.

### The test, and what counts as a tie

A paired bootstrap over **accounts**, because accounts are the independent unit
here: an account's transactions and its single fraud burst move together, so
resampling transactions would treat one compromise as many.

1. Resample the holdout's accounts with replacement, 10,000 times, using a
   fixed seed recorded in the results file.
2. In each replicate, compute each method's case recall over the resampled
   accounts — the same resampled accounts for every method, which is what makes
   it paired.
3. For each pair of methods, take the 2.5th and 97.5th percentiles of the
   per-replicate difference in case recall.

> **A beats B only if the 95% percentile interval of (recall A − recall B)
> excludes zero and the point estimate favours A. Otherwise the result is a
> tie.**

A tie or a loss is the published finding. Nothing is re-fitted, re-featurised,
re-thresholded or re-chosen in response to a holdout number.

This supersedes the earlier non-overlapping-Wilson-intervals rule; see the
revision note at the end. Wilson intervals are still reported for every rate,
but they are descriptive. Comparing two methods by whether their separate
intervals overlap is the wrong test — it ignores that both are measured on the
same accounts and is needlessly conservative.

## Thresholds are fixed from training, and budgets are allowed to differ

Every threshold is chosen on training rows and applied to the holdout
unchanged:

| Method | Threshold, fixed on training |
| --- | --- |
| Frozen rules | `amt_robust_z_customer > 11.068706`, `amt_robust_z_category > 12.746323` (corrected to 12.930310; see the addendum) |
| B0 | `amount >= 592.42` — the value that spends 25.0 per 1,000 accounts per day on training |
| C1 | score threshold set on training to spend 25 per 1,000 accounts per day |

On the holdout, **each method spends whatever its fixed threshold happens to
cost**, and that realised budget is reported for each. They will not be
identical: holdout traffic is not training traffic, and a threshold that bought
25 alerts per 1,000 accounts per day in one period need not in another.

If the realised budgets differ, a **budget-rematched** comparison is reported as
**secondary** — each method retuned to spend the same amount on the holdout.
That retuning uses holdout rows to pick thresholds, which is exactly the thing
the primary comparison exists to avoid, so it can only ever be a diagnostic for
whether a budget gap explains a result. It cannot decide anything.

## What will be measured

- **Primary:** case recall at budget 25, paired bootstrap, as above.
- Secondary: case recall at budgets 10 and 50; transaction-level precision,
  recall and lift; the budget-rematched comparison if budgets diverge.
- **Lift beside every precision**, with the period's base rate printed next to
  it. This matters more on the holdout than anywhere else: the holdout runs
  July to December and therefore contains **December**, the generator's
  high-volume month, where legitimate volume roughly doubles and the base rate
  falls to 0.283% against 0.528% in other months. Precision will fall for that
  reason alone. Lift is what separates a worse rule from a rarer fraud.
- The alert budget each method actually realises, against the 25 it was tuned
  to.
- The git commit hash of this file, recorded in the results file, so the
  version of the pre-registration that the run was held to is identifiable
  rather than asserted.

## Declared in advance

- The holdout is evaluated **once**.
- `distance_from_home` is a **measured null** (AUC 0.5070, interval 0.4997–0.5142)
  and the generator's source shows why it must be. It is reported, not fixed,
  and it is not in the frozen set.
- `velocity_24h` was measured as a null in the audit and was never built into
  the rule set.
- C1 is fitted on training rows only, using the same six point-in-time features
  the rules use, and frozen to `data/frozen_model.json` with a content-only
  digest before the holdout is opened.
- **Expected outcome, stated beforehand:** the rule set and B0 are expected to
  tie. At a budget of 25 on training they are already indistinguishable — B0
  reaches 24.8% precision and 47.5% transaction recall, the allocated rule set
  24.8% and 47.4%. The honest expected headline is that two of the three
  funded rules are amount rules, so the set is close to a re-derivation of the
  baseline it is being tested against. C1 is expected to beat both at the looser
  budgets and tie at the tight one.

## Robustness checks, declared now

All secondary.

1. Repeat the headline with the 136 excluded accounts **kept**, to show the
   exclusion does not drive the result.
2. Repeat at budgets of 10 and 50 as well as 25, to show the conclusion is not
   an artefact of one budget.
3. Report each method's realised holdout budget against its training budget,
   so any drift in what the thresholds cost is visible rather than hidden.
4. The budget-rematched comparison, if realised budgets diverge.

---

## Revision note — 21 December 2026, before any holdout scoring

This file was first committed as `3e8ca3aa334261e6795997d39391567b71278e76`.
It was revised once, in the commit that contains this note. At the time of the
revision no holdout row had been scored by anything: `evaluate_holdout.py` did
not exist, and `git log` shows it first appearing afterwards.

What changed:

- **A single primary comparison was named** — case recall at budget 25 — with
  budgets 10 and 50 and all transaction-level metrics demoted to secondary.
  The first version listed several comparisons without ranking them, which
  would have left room to lead with whichever one looked best.
- **The test changed** from "Wilson 95% intervals do not overlap" to a paired
  bootstrap over accounts, with the tie condition stated as an interval on the
  *difference*. Non-overlap of two separate intervals is the wrong comparison
  for two methods measured on the same accounts.
- **Budget divergence was addressed explicitly**: thresholds are fixed from
  training, each method's realised holdout budget is reported, and any
  budget-rematched comparison is secondary and labelled as a diagnostic,
  because rematching requires choosing thresholds on holdout rows.
- **The December effect was called out** as the reason lift is printed beside
  every precision on the holdout.
- **The commit hash of this file** is now required in the results file.

The original text is in git history at the hash above. It is superseded rather
than hidden, so that what was promised beforehand, and when it changed, stays
checkable.

---

## Addendum — the holdout was opened twice

The pre-registration says the holdout is evaluated once. It was evaluated
twice. This section records why, and what the first run said, so that the
second cannot quietly replace it.

**What happened.** The holdout was opened against the frozen artefacts. A
secondary row looked wrong: at a budget of 10 the frozen rules were spending
40.4 alerts per 1,000 accounts per day, four times what they were tuned to.
Investigating that found two bugs in `allocate.py`, both in how a threshold is
*recorded* rather than how alerts are chosen:

1. When the budget ran out partway through a segment, the ladder position was
   re-derived afterwards by walking forward looking for unpaid rows. By then
   every row just bought was in the union, so the walk skipped past them and
   stopped about twice as far down. At a budget of 10 it recorded a threshold
   admitting 9,430 rows when 4,715 had been paid for.
2. A binary rule reported its nominal threshold even when it had never been
   funded, so `new_merchant_category` was written as "on" into allocations
   that had not bought it, switching an unpaid rule on downstream.

Bug 2 never reached the primary comparison: `compare_sets.py` filtered unfunded
rules out when writing `data/frozen_rules.json`. Bug 1 did reach it, slightly —
the recorded budget-25 threshold for `amount_vs_category_norm` moved from
12.746323 to 12.930310 once fixed.

`allocate.py` now asserts the invariant that was violated: the rows a recorded
threshold admits must be exactly the rows that were paid for.

**The first run's primary result, in full**, scored against the buggy
thresholds, 10,000 bootstrap replicates, seed 20261221:

| | case recall |
| --- | --- |
| B0 amount | 85.45% |
| C1 logistic | 84.76% |
| frozen rules | 84.06% |

| comparison | difference | 95% interval | verdict |
| --- | --- | --- | --- |
| B0 − frozen rules | +1.39% | [+0.44%, +2.56%] | B0 wins |
| B0 − C1 | +0.69% | [−0.47%, +1.95%] | tie |
| C1 − frozen rules | +0.69% | [−0.68%, +2.06%] | tie |

Realised budgets: frozen rules 26.5, B0 28.5, C1 15.7 alerts per 1,000 accounts
per day.

It is kept at `data/holdout_run1_superseded.json`.

**What was not done.** No threshold, weight, feature, rule set or decision rule
was changed in response to any holdout number. The only change was to the code
that writes a threshold down, and it was found by checking a number that was
internally inconsistent, not by checking whether a result was favourable. The
second run uses the same decision rule, the same budget, the same test and the
same seed.

**The second run's primary result is the same.** B0 85.5%, C1 84.8%, frozen
rules 84.1%; B0 beats the rules by +1.4% with a 95% interval of [+0.4%,
+2.6%]; the other two pairs tie. The corrected threshold moved nine alerts.
Whatever else the double opening cost, it did not change the answer.

**One further disclosure.** The budget-rematched diagnostic was declared in
this file before the holdout was opened, but had not been written. It was
implemented and run after the primary result was known. Nothing about it
chooses a method or a threshold -- it retunes B0 and C1 on holdout rows to
spend what the rules spent, which is why it was labelled a diagnostic rather
than a comparison in the first place -- but it was written by someone who had
already seen the primary, and that is worth knowing.

**How to read this.** A second look at a holdout is a real cost and is not
waved away by the fix being a bug fix — the opportunity to see the answer
before correcting the method is exactly what a sealed holdout exists to
remove. The two runs are published side by side. If they disagree, trust
neither without a fresh period.
