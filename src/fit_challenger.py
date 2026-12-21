"""Fit C1 on training rows and freeze it.

The challenger gets exactly what the rules get: the same six point-in-time
features, the same training period, the same warm-up. If it wins, it wins on
how it combines them, not on better information.

Its score threshold is chosen here, on training, to spend the pre-registered
budget of 25 alerts per 1,000 accounts per day. That threshold is frozen with
the weights. On the holdout it spends whatever it spends.
"""

import json

import evaluate
import features
import model
import prepare
import rules as rules_mod
from config import DATA, ROOT

BUDGET = 25
SECONDARY_BUDGETS = [10, 50]


def columns_for(feats):
    return [feats[name] for name in features.NAMES]


def threshold_for_budget(scores, budget, p):
    """Score threshold that spends this budget on this period."""
    target = int(round(budget * p.n_accounts * p.n_days / 1000))
    ordered = sorted(scores, reverse=True)
    if target >= len(ordered):
        return float("-inf")
    return ordered[target - 1]


def main():
    p, norms, feats = prepare.training()
    print("Challenger C1: logistic regression on the same six features")
    print(f"  {p.summary()}")

    cols = columns_for(feats)
    w, b, std = model.fit(cols, p.is_fraud)
    s = model.scores(cols, w, b, std)

    print("\n  standardised coefficients")
    for name, weight in sorted(zip(features.NAMES, w), key=lambda t: -abs(t[1])):
        print(f"    {name:<28}{weight:+8.4f}")
    print(f"    {'bias':<28}{b:+8.4f}")

    thresholds = {}
    for budget in [BUDGET] + SECONDARY_BUDGETS:
        t = threshold_for_budget(s, budget, p)
        flags = [1 if v >= t else 0 for v in s]
        txn, ad = evaluate.score(p, flags, f"C1 @ {budget}")
        thresholds[str(budget)] = t
        tag = "PRIMARY" if budget == BUDGET else "secondary"
        print(f"\n  budget {budget} ({tag}): threshold {t:.6f}")
        print(f"    transaction  precision {txn.precision[0]:.1%}"
              f"  lift {txn.lift:.1f}x  recall {txn.recall[0]:.1%}"
              f"  {txn.budget:.1f} per 1k/day")
        print(f"    account-day  precision {ad.precision[0]:.1%}"
              f"  lift {ad.lift:.1f}x  recall {ad.recall[0]:.1%}")

    payload = {
        "features": features.NAMES,
        "weights": w,
        "bias": b,
        "means": std.means,
        "sds": std.sds,
        "thresholds": thresholds,
        "primary_budget": BUDGET,
        "warmup": features.WARMUP,
        "trained_on": {"period": "train", "rows": len(p),
                       "accounts": p.n_accounts, "days": p.n_days,
                       "fraud": p.n_fraud},
    }
    payload["digest"] = model.digest(payload)

    path = DATA / "frozen_model.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nfroze C1 -> {path.relative_to(ROOT)}")
    print(f"  content digest sha256 {payload['digest'][:32]}")
    print("  (over the model's content only -- no timestamp, so re-running"
          " identical code reproduces the same digest)")


if __name__ == "__main__":
    main()
