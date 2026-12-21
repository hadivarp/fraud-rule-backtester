"""Threshold sweep: what each rule buys, at every price.

For each rule, walk its threshold from strictest to loosest and record what
the alert queue looks like at each point. The x-axis is the alert budget --
alerts per 1,000 accounts per day -- rather than the threshold itself,
because the threshold is in whatever units the feature happens to use and the
budget is the thing a team can actually choose.

This is each rule on its own. Several rules sharing one budget is a different
question, and allocate.py answers it.
"""

import json

import allocate
import evaluate
import prepare
import rules as rules_mod
from config import DATA, ROOT

# Where to report each rule, in alerts per 1,000 accounts per day.
BUDGETS = [5, 10, 25, 50, 100]
CURVE_POINTS = 60


def curve(rule, feats, p):
    """Cumulative alerts and fraud caught as the threshold loosens."""
    values = feats[rule.feature]
    prior = feats["prior_count"]
    n = len(p)
    if rule.op == "==":
        order = [i for i in range(n)
                 if prior[i] >= rule.warmup and values[i] == rule.threshold]
    else:
        order = [i for i in range(n) if prior[i] >= rule.warmup]
        order.sort(key=values.__getitem__, reverse=True)

    denom = p.n_accounts * p.n_days / 1000
    points = []
    step = max(len(order) // CURVE_POINTS, 1)
    caught = 0
    for k, i in enumerate(order, start=1):
        caught += p.is_fraud[i]
        if k % step and k != len(order):
            continue
        points.append({
            "alerts": k,
            "threshold": (rule.threshold if rule.op == "=="
                          else float(values[order[k - 1]])),
            "budget": round(k / denom, 3),
            "precision": round(caught / k, 6),
            "recall": round(caught / p.n_fraud, 6),
            "lift": round((caught / k) / p.base_rate, 3),
        })
    return order, points


def at_budget(rule, order, values, p, budget):
    """Score this rule alone, tuned as close to this budget as a threshold allows.

    Snapped down to a tie boundary: a threshold admits every row sharing a
    value, so for an integer feature like velocity_1h most budgets are simply
    not reachable. Reporting the realised budget rather than the requested one
    keeps "matched budget" comparisons honest.
    """
    target = int(round(budget * p.n_accounts * p.n_days / 1000))
    if target <= 0 or not order:
        return None
    k = min(target, len(order))
    if rule.op != "==":
        snapped = allocate.snap_to_tie(order, values, k)
        # prefer the boundary at or below the budget; fall back to the next one
        v = values[order[k - 1]]
        down = k
        while down > 0 and values[order[down - 1]] == v:
            down -= 1
        k = down if down > 0 else snapped
    take = order[:k]
    flags = bytearray(len(p))
    for i in take:
        flags[i] = 1
    txn, ad = evaluate.score(p, flags, rule.id)
    return txn, ad, len(take)


def main():
    p, norms, feats = prepare.training()
    rules = rules_mod.load()
    print("Threshold sweep, each rule on its own, training data only")
    print(f"  {p.summary()}\n")

    out = {"period": "train", "accounts": p.n_accounts, "days": p.n_days,
           "base_rate": round(p.base_rate, 6), "budgets": BUDGETS, "rules": []}

    for r in rules:
        order, points = curve(r, feats, p)
        ceiling = round(len(order) / (p.n_accounts * p.n_days / 1000), 1)
        print(f"{r.id}  ({r.feature} {r.op} threshold)")
        if r.op == "==":
            pt = points[-1]
            print(f"  binary rule -- no threshold to sweep. Fires on {pt['alerts']:,}"
                  f" rows, {pt['budget']:.1f} per 1k/day,"
                  f" precision {pt['precision']:.1%}, lift {pt['lift']:.1f}x,"
                  f" recall {pt['recall']:.1%}")
        else:
            print(f"  {'budget':>8}{'threshold':>13}{'precision':>12}"
                  f"{'lift':>8}{'recall':>10}{'budget':>19}")
            for b in BUDGETS:
                if b > ceiling:
                    print(f"  {b:>8}  cannot reach -- rule tops out at"
                          f" {ceiling:.1f} per 1k/day")
                    continue
                got = at_budget(r, order, feats[r.feature], p, b)
                if got is None or got[2] == 0:
                    print(f"  {b:>8}  no reachable threshold at this budget")
                    continue
                txn, ad, k = got
                thr = float(feats[r.feature][order[k - 1]])
                print(f"  {b:>8}{thr:>13,.2f}{txn.precision[0]:>12.1%}"
                      f"{txn.lift:>7.1f}x{txn.recall[0]:>10.1%}"
                      f"{txn.budget:>12.1f} actual")
        out["rules"].append({"rule": r.id, "feature": r.feature, "op": r.op,
                             "warmup": r.warmup, "max_budget": ceiling,
                             "curve": points})
        print()

    path = DATA / "sweep.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
