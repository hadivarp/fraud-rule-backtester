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
| Frozen thresholds | `data/frozen_rules.json` | `amt_robust_z_customer > 11.068706`, `amt_robust_z_category > 12.746323`; `new_merchant_category` unfunded at this budget |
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

## The decision rule for the holdout

Two comparisons, both at a **matched budget**, both decided by the same test.

> **C1 (logistic regression) beats the frozen rule set only if its account-day
> recall on the holdout is higher AND the Wilson 95% intervals do not overlap.
> Otherwise it is a tie and the rules stand.**
>
> **The frozen rule set beats B0 (single amount threshold) only on the same
> test.**
>
> A tie or a loss is the published finding. Nothing is re-fitted, re-featurised,
> re-thresholded or re-chosen in response to a holdout number.

Matched budget means: B0 and C1 are each given the alert budget the frozen rule
set actually spends on the holdout, not the 25 it was tuned to. The frozen
thresholds are applied unchanged, so the realised holdout budget is whatever
those thresholds cost on holdout traffic; B0 and C1 are then tuned on
**training** rows to spend that same amount.

## What will be measured

- Primary: account-day recall at the matched budget, with Wilson 95% intervals.
- Secondary: transaction-level recall, precision and lift, same budget.
- **Lift beside every precision**, with the period's base rate printed. The
  base rate falls 12% from training to holdout for reasons unrelated to rule
  quality, so precision alone cannot be compared across the two.
- The alert budget actually realised, not the one targeted.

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

1. Repeat the headline with the 136 excluded accounts **kept**, to show the
   exclusion does not drive the result.
2. Repeat at budgets of 10 and 50 as well as 25, to show the conclusion is not
   an artefact of one budget.
3. Report the frozen set's realised holdout budget against its training budget,
   so any drift in what the thresholds cost is visible rather than hidden.
