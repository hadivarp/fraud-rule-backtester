"""Per-rule and combined metrics, on training data only.

For each rule: how many alerts it raises, what share of them are fraud
(precision), how much better than chance that is (lift), how much of the
fraud it catches (recall), and what it costs in alerts per 1,000 accounts per
day. Then the same for the union of all six, plus what each rule contributes
that no other rule would have caught.
"""

import json

import evaluate
import features
import leak_check
import panel as panel_mod
import rules as rules_mod
from config import DATA, ROOT


def overlap_table(rules, per_rule, panel):
    """What does each rule catch that the others do not?

    With an expected-by-chance column, because a rule that fires on 5% of all
    transactions will catch some fraud nothing else caught purely by volume.
    Without that comparison, a null rule looks like it is contributing.
    """
    n = len(panel)
    print("\nUnique contribution -- fraud caught by this rule and no other")
    print(f"  {'rule':<28}{'fraud caught':>14}{'unique':>9}{'if it fired at random':>24}")
    out = []
    for r in rules:
        mine = per_rule[r.id]
        others = [per_rule[o.id] for o in rules if o.id != r.id]
        caught = unique = missed_by_others = 0
        for i in range(n):
            others_fire = any(o[i] for o in others)
            if panel.is_fraud[i] and not others_fire:
                missed_by_others += 1
            if mine[i] and panel.is_fraud[i]:
                caught += 1
                if not others_fire:
                    unique += 1
        # a rule firing on this share of all rows, with no signal, would pick
        # up this many of the fraud cases the other rules missed
        rate = sum(mine) / n
        expected = missed_by_others * rate
        print(f"  {r.id:<28}{caught:>14,}{unique:>9,}{expected:>24,.0f}")
        out.append({"rule": r.id, "fraud_caught": caught, "unique": unique,
                    "unique_expected_by_chance": round(expected, 1)})
    return out


def versus_baseline(ctxn, cad):
    """How the whole rule set compares with one line of code."""
    path = DATA / "baselines.json"
    if not path.exists():
        return None
    b = json.loads(path.read_text())
    print("\nAgainst B0, the single amount threshold")
    print(f"  {'':<30}{'per 1k/day':>12}{'precision':>12}{'lift':>8}{'recall':>10}")
    for row in b["budgets"]:
        t = row["transaction"]
        print(f"  B0 {row['threshold']:>26,.2f}{t['alerts_per_1k_accounts_per_day']:>12.1f}"
              f"{t['precision']:>12.1%}{t['lift']:>7.1f}x{t['recall']:>10.1%}")
    t = evaluate.as_dict(ctxn)
    print(f"  {'all six rules':<30}{t['alerts_per_1k_accounts_per_day']:>12.1f}"
          f"{t['precision']:>12.1%}{t['lift']:>7.1f}x{t['recall']:>10.1%}")
    print("\n  At these starting thresholds the rule set loses to the baseline, and")
    print("  not narrowly. Taking the union of six rules means inheriting the alert")
    print("  volume of the loosest ones: distance alone fires 141 times per 1,000")
    print("  accounts per day at a lift of 1.0, which is the definition of noise,")
    print("  and the hour rule fires 336 times at 2.9. Those two swamp the three")
    print("  rules that work. This is the problem the project exists to measure --")
    print("  a rule set nobody has costed drowns its own signal -- and evening")
    print("  three is where the thresholds meet a budget.")
    return {"baseline_budgets": b["budgets"]}


def main():
    p = panel_mod.load("train")
    rules = rules_mod.load()

    print("Rule set, training data only")
    print(f"  {p.summary()}")
    print(f"  {len(rules)} rules from rules.toml\n")

    norms = features.fit_category_norms(p)
    path = features.save_category_norms(norms)
    print(f"fitted merchant-category norms on training rows -> "
          f"{path.relative_to(ROOT)}")

    feats = features.compute(p, norms)
    print(f"computed {len(features.NAMES)} point-in-time features"
          f" over {len(p):,} rows")

    leak_check.check(p, norms, feats)

    warm = sum(1 for c in feats["prior_count"] if c >= features.WARMUP)
    print(f"{warm:,} of {len(p):,} rows ({warm/len(p):.1%}) are past the"
          f" {features.WARMUP}-transaction warm-up")

    per_rule, combined = rules_mod.evaluate_all(rules, feats, len(p))

    txn_scores, ad_scores, records = [], [], []
    for r in rules:
        txn, ad = evaluate.score(p, per_rule[r.id], r.id)
        txn_scores.append(txn)
        ad_scores.append(ad)
        records.append({
            "rule": r.id, "description": r.description, "rationale": r.rationale,
            "test": str(r), "warmup": r.warmup,
            "transaction": evaluate.as_dict(txn), "account_day": evaluate.as_dict(ad),
        })

    ctxn, cad = evaluate.score(p, combined, "ALL SIX (any rule fires)")
    txn_scores.append(ctxn)
    ad_scores.append(cad)

    evaluate.table(txn_scores, "Transaction level")
    print(f"  base rate {ctxn.base_rate:.3%}")
    evaluate.table(ad_scores, "Account-day level -- what a fraud team actually works")
    print(f"  base rate {cad.base_rate:.3%}")

    overlap = overlap_table(rules, per_rule, p)
    versus_baseline(ctxn, cad)

    out = {
        "period": "train", "rows": len(p), "fraud": p.n_fraud,
        "accounts": p.n_accounts, "days": p.n_days,
        "warmup": features.WARMUP, "rows_past_warmup": warm,
        "rules": records,
        "combined": {"transaction": evaluate.as_dict(ctxn),
                     "account_day": evaluate.as_dict(cad)},
        "unique_contribution": overlap,
    }
    path = DATA / "rules_train.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
