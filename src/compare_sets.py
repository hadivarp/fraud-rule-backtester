"""Which rules to keep, decided at matched budgets on training data.

Three candidate sets, each given the *same* alert budget and allowed to split
it between its own rules however the allocator says is best. Comparing sets at
different alert volumes would say nothing: any set looks better if it is
allowed to alert more.

  A  all six rules
  B  without distance_from_home, the one measured null in the set
  C  the three rules the allocator funds most when given all six

Set C is defined by the allocation rather than by taste, so the choice is
reproducible: run the allocator on all six at each budget, total how much of
the budget each rule is given across all three, and keep the top three. It is
summed across budgets rather than taken at one, because at a tight budget the
allocator funds only two rules and "the best three" would then be decided by
a coin toss between rules it gave nothing to.

The selection rule, fixed here and copied into docs/PREREGISTRATION.md before
the holdout is opened:

    Choose the set with the highest account-day recall at a budget of 25
    alerts per 1,000 accounts per day. If a simpler set's Wilson 95% interval
    overlaps the best set's, prefer the simpler set -- fewer rules, same
    measured performance. Ties go to fewer rules, never to more.
"""

import json

import allocate
import evaluate
import features
import prepare
import rules as rules_mod
from config import DATA, ROOT
from stats import overlaps

BUDGETS = [10, 25, 50]
DECISION_BUDGET = 25
NULL_RULE = "distance_from_home"


def pick_best_three(rules, feats, p):
    """The three rules the all-six allocation spends the most on."""
    totals = {r.id: 0 for r in rules}
    per_budget = {}
    for b in BUDGETS:
        result = allocate.allocate(rules, feats, p, allocate.budget_to_alerts(b, p))
        per_budget[b] = dict(result["funded_rows"])
        for r in rules:
            totals[r.id] += result["funded_rows"][r.id]
    ranked = sorted(rules, key=lambda r: totals[r.id], reverse=True)
    return [r.id for r in ranked[:3]], totals, per_budget


def score_set(rules, feats, p, budget, label):
    target = allocate.budget_to_alerts(budget, p)
    result = allocate.allocate(rules, feats, p, target)
    txn, ad = evaluate.score(p, result["flags"], label)
    return result, txn, ad


def main():
    p, norms, feats = prepare.training()
    all_rules = rules_mod.load()
    by_id = {r.id: r for r in all_rules}

    print("Rule-set comparison at matched budgets, training data only")
    print(f"  {p.summary()}")
    print(f"  budget denominator: {p.n_accounts:,} accounts x {p.n_days} days")

    best_three, totals, per_budget = pick_best_three(all_rules, feats, p)
    print(f"\nWhat the allocator funds, given all six rules:")
    print(f"  {'rule':<28}" + "".join(f"{'@' + str(b):>12}" for b in BUDGETS) + f"{'total':>12}")
    for r in all_rules:
        cells = "".join(f"{per_budget[b][r.id]:>12,}" for b in BUDGETS)
        print(f"  {r.id:<28}{cells}{totals[r.id]:>12,}")
    print("\n  Rules the allocator never funds are not being judged harshly -- they")
    print("  are being outbid. Every alert they would raise is one the funded rules")
    print("  would rather spend elsewhere.")
    print(f"\n  Set C is therefore: {', '.join(best_three)}")

    sets = {
        "A all six": [r for r in all_rules],
        "B without the null": [r for r in all_rules if r.id != NULL_RULE],
        "C best three": [by_id[i] for i in best_three],
    }

    out = {"period": "train", "accounts": p.n_accounts, "days": p.n_days,
           "decision_budget": DECISION_BUDGET, "sets": {}, "comparisons": []}

    for budget in BUDGETS:
        print(f"\n{'=' * 78}")
        print(f"Budget {budget} alerts per 1,000 accounts per day"
              f"  ({allocate.budget_to_alerts(budget, p):,} alerts)")
        txn_rows, ad_rows = [], []
        for label, rs in sets.items():
            result, txn, ad = score_set(rs, feats, p, budget, label)
            txn_rows.append(txn)
            ad_rows.append(ad)
            out["sets"].setdefault(label, {})[str(budget)] = {
                "rules": [r.id for r in rs],
                "thresholds": {k: (None if v in (float("inf"), float("-inf")) else round(v, 4))
                               for k, v in result["thresholds"].items()},
                "funded_rows": result["funded_rows"],
                "spent": result["spent"],
                "transaction": evaluate.as_dict(txn),
                "account_day": evaluate.as_dict(ad),
            }
        evaluate.table(txn_rows, "  Transaction level")
        evaluate.table(ad_rows, "  Account-day level")

    # ---- the decision -------------------------------------------------------
    print(f"\n{'=' * 78}")
    print(f"Decision, at {DECISION_BUDGET} alerts per 1,000 accounts per day")
    scored = {}
    for label, rs in sets.items():
        _, txn, ad = score_set(rs, feats, p, DECISION_BUDGET, label)
        scored[label] = ad
        r, lo, hi = ad.recall
        print(f"  {label:<22} account-day recall {r:6.1%} ({lo:.1%}-{hi:.1%})"
              f"   lift {ad.lift:5.1f}x   {len(rs)} rules")

    order = sorted(scored, key=lambda k: scored[k].recall[0], reverse=True)
    top = order[0]
    chosen = top
    for label in order[1:]:
        simpler = len(sets[label]) < len(sets[chosen])
        if simpler and overlaps(scored[label].recall, scored[top].recall):
            chosen = label
    print(f"\n  Best recall: {top}. Chosen under the stated rule: {chosen}.")
    if chosen != top:
        print(f"  {chosen} has fewer rules and its interval overlaps {top}'s, so the")
        print("  simpler set wins. Dropping a rule that buys nothing measurable is")
        print("  not a cost -- it is one fewer threshold to defend and maintain.")

    # ---- freeze -------------------------------------------------------------
    chosen_rules = sets[chosen]
    target = allocate.budget_to_alerts(DECISION_BUDGET, p)
    result = allocate.allocate(chosen_rules, feats, p, target)
    txn, ad = evaluate.score(p, result["flags"], chosen)
    frozen = {
        "chosen_set": chosen,
        "rules": [r.id for r in chosen_rules],
        "decision_budget": DECISION_BUDGET,
        "target_alerts": target,
        "spent": result["spent"],
        "thresholds": {
            r.id: ("on" if r.op == "==" else result["thresholds"][r.id])
            for r in chosen_rules if result["funded_rows"][r.id] > 0
        },
        "unfunded": [r.id for r in chosen_rules if result["funded_rows"][r.id] == 0],
        "marginal_precision": allocate.marginal_precision_at_stop(result, chosen_rules, p),
        "allocator_training": {"transaction": evaluate.as_dict(txn),
                               "account_day": evaluate.as_dict(ad)},
        "category_norms": "data/category_norms.json",
    }

    # Replaying the frozen thresholds is not quite the allocator's own row set:
    # each threshold is snapped outward to a tie boundary, so the deployed rule
    # admits a few more rows than the allocator paid for. What evening four
    # applies to the holdout is the thresholds, so the thresholds are what gets
    # scored here -- the realised budget, not the target.
    replay = [r for r in chosen_rules if r.id in frozen["thresholds"]]
    for r in replay:
        if r.op != "==":
            r.threshold = float(frozen["thresholds"][r.id])
    _, replay_flags = rules_mod.evaluate_all(replay, feats, len(p))
    r_txn, r_ad = evaluate.score(p, replay_flags, "frozen thresholds replayed")
    frozen["training"] = {"transaction": evaluate.as_dict(r_txn),
                          "account_day": evaluate.as_dict(r_ad)}
    print(f"\n  replaying the frozen thresholds costs"
          f" {r_txn.budget:.1f} per 1k/day against a target of {DECISION_BUDGET}"
          f" ({r_txn.alerts:,} alerts against {target:,})")
    path = DATA / "frozen_rules.json"
    path.write_text(json.dumps(frozen, indent=2, default=str) + "\n")
    print(f"\nfroze the chosen set and its thresholds -> {path.relative_to(ROOT)}")
    for rid, t in frozen["thresholds"].items():
        print(f"  {rid:<28}{t}")

    out["decision"] = {"chosen": chosen, "best_recall": top,
                       "frozen": frozen["thresholds"]}
    path = DATA / "set_comparison.json"
    path.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
