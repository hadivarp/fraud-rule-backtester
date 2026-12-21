"""B0: the single amount threshold.

One line of code -- flag any transaction above a fixed amount. Every rule, rule
set and model in this project has to beat it at the same alert budget, or the
honest report is that it did not.

Scored on training data only, at a grid of alert budgets rather than a grid of
thresholds, because a budget is the thing a fraud team actually fixes: an
alert queue has a size, and the question is what you get for it.
"""

import json

import evaluate
import panel as panel_mod
from config import DATA, ROOT

# Alerts per 1,000 accounts per day. The low end is a hand-review queue; the
# high end is closer to an automated-decline tier.
BUDGETS = [5, 10, 25, 50, 100]


def threshold_for_budget(amounts, budget, n_accounts, n_days):
    """Smallest amount threshold whose alert count fits the budget."""
    target = int(round(budget * n_accounts * n_days / 1000))
    if target <= 0:
        return float("inf"), 0
    ordered = sorted(amounts, reverse=True)
    if target >= len(ordered):
        return 0.0, len(ordered)
    cut = ordered[target - 1]
    # every row at exactly `cut` fires too, so the realised count can exceed
    # the target; report what actually happens rather than the intention
    realised = sum(1 for a in amounts if a >= cut)
    return cut, realised


def main():
    p = panel_mod.load("train")
    print("Baseline B0: flag any transaction above a fixed amount")
    print(f"  {p.summary()}")
    print(f"  budget denominator: {p.n_accounts:,} accounts x {p.n_days} days"
          f" = {p.n_accounts * p.n_days:,} account-days\n")

    out = {"period": "train", "rows": len(p), "fraud": p.n_fraud,
           "accounts": p.n_accounts, "days": p.n_days, "budgets": []}

    txn_scores, ad_scores = [], []
    for budget in BUDGETS:
        cut, realised = threshold_for_budget(p.amt, budget, p.n_accounts, p.n_days)
        flags = [1 if a >= cut else 0 for a in p.amt]
        txn, ad = evaluate.score(p, flags, f"amount >= {cut:,.2f}")
        txn_scores.append(txn)
        ad_scores.append(ad)
        out["budgets"].append({
            "target_budget": budget, "threshold": round(cut, 2),
            "realised_alerts": realised,
            "transaction": evaluate.as_dict(txn),
            "account_day": evaluate.as_dict(ad),
        })

    evaluate.table(txn_scores, "Transaction level")
    print(f"  base rate {txn_scores[0].base_rate:.3%}")
    evaluate.table(ad_scores, "Account-day level -- what a fraud team actually works")
    print(f"  base rate {ad_scores[0].base_rate:.3%}")

    print("Account-day recall runs well above transaction recall throughout, because")
    print("the generator puts each compromise in a single-day burst: catching one")
    print("transaction of a burst opens the case for all of them.")

    out["amount_bands"] = amount_bands(p)
    out["fraud_amount_max"] = round(max(a for a, y in zip(p.amt, p.is_fraud) if y), 2)
    out["legit_amount_max"] = round(max(a for a, y in zip(p.amt, p.is_fraud) if not y), 2)

    path = DATA / "baselines.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")


BANDS = [(0, 100), (100, 200), (200, 350), (350, 600), (600, 800),
         (800, 1000), (1000, 1200), (1200, 1500), (1500, 2000), (2000, None)]


def amount_bands(p):
    """Why B0's precision is not monotonic in its threshold."""
    rows = []
    for lo, hi in BANDS:
        n = f = 0
        for a, y in zip(p.amt, p.is_fraud):
            if a >= lo and (hi is None or a < hi):
                n += 1
                f += y
        rows.append({"lo": lo, "hi": hi, "rows": n, "fraud": f,
                     "fraud_share": round(f / n, 6) if n else 0.0})

    fraud_max = max(a for a, y in zip(p.amt, p.is_fraud) if y)
    legit_max = max(a for a, y in zip(p.amt, p.is_fraud) if not y)

    print("\nWhy B0's precision is not monotonic in its threshold")
    print(f"  {'band':<18}{'rows':>10}{'fraud':>8}{'fraud share':>13}")
    for r in rows:
        band = f"{r['lo']:,}-{r['hi']:,}" if r["hi"] else f"{r['lo']:,}+"
        print(f"  {band:<18}{r['rows']:>10,}{r['fraud']:>8,}{r['fraud_share']:>13.2%}")
    print(f"\n  The largest fraudulent transaction in training is {fraud_max:,.2f}."
          f" The largest")
    print(f"  legitimate one is {legit_max:,.2f}. Above about 1,500 there is no fraud at")
    print("  all, only big-ticket legitimate spending, so raising the threshold past")
    print("  the fraud band makes the rule worse rather than stricter. That is why B0")
    print("  scores worse at a budget of 5 than at 10.")
    print("\n  Note this is the opposite of real card fraud, where the largest")
    print("  transactions carry more risk, not less. It follows from the generator")
    print("  drawing fraud amounts from per-category gamma distributions with bounded")
    print("  means, and it is recorded in docs/LIMITATIONS.md as a shape this data")
    print("  gets wrong. A one-sided 'amount above X' rule is a poor fit here; the")
    print("  two-sided category-norm rule exists because of it.")
    return rows


if __name__ == "__main__":
    main()
