"""Open the holdout, once, against artefacts frozen beforehand.

Nothing here chooses anything. Every threshold, weight and norm is read from
disk, having been fixed on training rows in earlier commits:

    data/category_norms.json   merchant-category norms
    data/frozen_rules.json     the chosen rule set and its thresholds
    data/frozen_model.json     C1's weights and its score threshold
    data/baselines.json        B0's threshold at each budget

The primary comparison is the one named in docs/PREREGISTRATION.md: case
recall at a budget of 25 alerts per 1,000 accounts per day, between the frozen
rules, B0 and C1, tested by a paired bootstrap over accounts. Everything else
printed below is secondary and says so.

Features are computed over the **whole series** and only holdout rows are
scored. That is not a leak: a feature for a holdout row still uses only rows
before it. It is what a production system would have -- on 1 July it knows
what the card did in January -- and the alternative, restarting every card's
history at the split, would hand the holdout an artificial disadvantage.
"""

import json
import subprocess

import evaluate
import features
import model
import panel as panel_mod
import prepare
import rules as rules_mod
import split
from config import DATA, ROOT
from stats import paired_bootstrap

PRIMARY_BUDGET = 25
SECONDARY_BUDGETS = [10, 50]


def preregistration_commit():
    """The commit this run is held to."""
    out = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", "docs/PREREGISTRATION.md"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def holdout_slice(eligible_only=True):
    """Full-series panel and features; the mask selecting holdout rows."""
    whole = panel_mod.load("all", eligible_only=eligible_only)
    norms = features.load_category_norms()          # frozen, never refitted
    feats = features.compute(whole, norms)
    cut = panel_mod._day_number(split.HOLDOUT_START) - panel_mod._day_number(whole.date_min)
    mask = [d >= cut for d in whole.day]
    sub, keep = whole.subset(mask)
    sub_feats = {name: [col[i] for i in keep] for name, col in feats.items()}
    return sub, sub_feats


def rule_flags(sub, sub_feats, thresholds):
    """The frozen rule set, applied unchanged."""
    all_rules = {r.id: r for r in rules_mod.load()}
    active = []
    for rid, t in thresholds.items():
        r = all_rules[rid]
        if r.op != "==":
            r.threshold = float(t)
        active.append(r)
    _, combined = rules_mod.evaluate_all(active, sub_feats, len(sub))
    return combined, [r.id for r in active]


def b0_flags(sub, threshold):
    return [1 if a >= threshold else 0 for a in sub.amt]


def c1_flags(sub, sub_feats, frozen, budget_key):
    cols = [sub_feats[name] for name in frozen["features"]]
    std = model.Standardiser(frozen["means"], frozen["sds"])
    s = model.scores(cols, frozen["weights"], frozen["bias"], std)
    t = frozen["thresholds"][budget_key]
    return [1 if v >= t else 0 for v in s], s


def per_account_cases(sub, flag_sets):
    """For the bootstrap: fraud account-days and catches, per account."""
    accounts = sorted(set(sub.acct))
    index = {a: i for i, a in enumerate(accounts)}
    fraud_days = [0] * len(accounts)
    caught = {name: [0] * len(accounts) for name in flag_sets}

    seen = {}
    for row, (a, d, y) in enumerate(zip(sub.acct, sub.day, sub.is_fraud)):
        if not y:
            continue
        key = (a, d)
        if key not in seen:
            seen[key] = set()
            fraud_days[index[a]] += 1
        for name, flags in flag_sets.items():
            if flags[row] and name not in seen[key]:
                seen[key].add(name)
                caught[name][index[a]] += 1
    return fraud_days, caught


def score_all(sub, flag_sets, label):
    rows_txn, rows_ad, out = [], [], {}
    for name, flags in flag_sets.items():
        txn, ad = evaluate.score(sub, flags, name)
        rows_txn.append(txn)
        rows_ad.append(ad)
        out[name] = {"transaction": evaluate.as_dict(txn),
                     "account_day": evaluate.as_dict(ad)}
    evaluate.table(rows_txn, f"  {label} -- transaction level (secondary)")
    print(f"    base rate {rows_txn[0].base_rate:.3%}")
    evaluate.table(rows_ad, f"  {label} -- account-day level")
    print(f"    base rate {rows_ad[0].base_rate:.3%}")
    return out


def main():
    prereg = preregistration_commit()
    frozen_rules_doc = json.loads((DATA / "frozen_rules.json").read_text())
    frozen_model = json.loads((DATA / "frozen_model.json").read_text())
    baselines = {str(r["target_budget"]): r["threshold"]
                 for r in json.loads((DATA / "baselines.json").read_text())["budgets"]}
    sets_doc = json.loads((DATA / "set_comparison.json").read_text())

    print("Holdout evaluation -- opened once, against frozen artefacts")
    print(f"  pre-registration commit {prereg}")
    print(f"  frozen model digest     {frozen_model['digest'][:32]}")
    print(f"  frozen rule thresholds  "
          f"{ {k: round(float(v), 4) for k, v in frozen_rules_doc['thresholds'].items()} }")
    print(f"  B0 threshold            {baselines['25']}")

    sub, sub_feats = holdout_slice()
    print(f"\n  {sub.summary()}")

    results = {
        "preregistration_commit": prereg,
        "frozen_model_digest": frozen_model["digest"],
        "frozen_rule_thresholds": frozen_rules_doc["thresholds"],
        "b0_thresholds": baselines,
        "holdout": {"rows": len(sub), "accounts": sub.n_accounts,
                    "days": sub.n_days, "fraud_rows": sub.n_fraud,
                    "base_rate": round(sub.base_rate, 6),
                    "date_min": split.HOLDOUT_START},
        "primary_budget": PRIMARY_BUDGET,
        "bootstrap": {"replicates": 10_000, "seed": 20261221,
                      "unit": "account"},
    }

    # ---- PRIMARY ------------------------------------------------------------
    rules_f, active = rule_flags(sub, sub_feats, frozen_rules_doc["thresholds"])
    b0_f = b0_flags(sub, baselines["25"])
    c1_f, _ = c1_flags(sub, sub_feats, frozen_model, "25")
    flag_sets = {"frozen rules": rules_f, "B0 amount": b0_f, "C1 logistic": c1_f}

    print(f"\n{'=' * 78}")
    print(f"PRIMARY: budget {PRIMARY_BUDGET}, case recall, thresholds fixed on training")
    results["primary"] = score_all(sub, flag_sets, "primary")

    print("\n  Budget actually spent on the holdout, against the 25 each was tuned to:")
    for name in flag_sets:
        spent = results["primary"][name]["transaction"]["alerts_per_1k_accounts_per_day"]
        print(f"    {name:<16}{spent:>8.1f} per 1,000 accounts per day")

    fraud_days, caught = per_account_cases(sub, flag_sets)
    point, pairs = paired_bootstrap(fraud_days, caught)
    print(f"\n  Paired bootstrap over {len(fraud_days)} accounts,"
          f" 10,000 replicates, seed 20261221")
    for name, rec in sorted(point.items(), key=lambda t: -t[1]):
        print(f"    {name:<16}case recall {rec:6.1%}")
    print()
    for pair, d in pairs.items():
        print(f"    {pair:<34}{d['difference']:+7.1%}"
              f"  95% [{d['lo']:+.1%}, {d['hi']:+.1%}]   {d['verdict']}")
    results["primary_bootstrap"] = {"point_recall": point, "pairs": pairs}

    # ---- SECONDARY: other budgets -------------------------------------------
    print(f"\n{'=' * 78}")
    print("SECONDARY: budgets 10 and 50, thresholds fixed on training")
    results["secondary_budgets"] = {}
    for budget in SECONDARY_BUDGETS:
        key = str(budget)
        thresholds = sets_doc["sets"]["C best three"][key]["thresholds"]
        thresholds = {k: v for k, v in thresholds.items() if v is not None}
        if not thresholds:
            print(f"\n  budget {budget}: the frozen set funds no rule here; skipped")
            continue
        r_f, _ = rule_flags(sub, sub_feats, thresholds)
        sets_flags = {"frozen rules": r_f,
                      "B0 amount": b0_flags(sub, baselines[key]),
                      "C1 logistic": c1_flags(sub, sub_feats, frozen_model, key)[0]}
        print(f"\n  budget {budget}")
        results["secondary_budgets"][key] = score_all(sub, sets_flags, f"budget {budget}")
        fd, ct = per_account_cases(sub, sets_flags)
        pt, pr = paired_bootstrap(fd, ct, replicates=2000)
        for pair, d in pr.items():
            print(f"    {pair:<34}{d['difference']:+7.1%}"
                  f"  95% [{d['lo']:+.1%}, {d['hi']:+.1%}]   {d['verdict']}")
        results["secondary_budgets"][key]["bootstrap"] = {"point": pt, "pairs": pr}

    # ---- SECONDARY: budget-rematched -----------------------------------------
    # Declared in the pre-registration. The frozen rules spend 26.5 per 1,000
    # accounts per day on the holdout, B0 spends 28.5 and C1 only 15.7, so the
    # primary is not a like-for-like trade. Here B0 and C1 are retuned on
    # holdout rows to spend exactly what the rules spend.
    #
    # Retuning on holdout rows is the thing the primary exists to avoid, so
    # this can only ever say whether a budget gap explains a result. It
    # decides nothing.
    print(f"\n{'=' * 78}")
    target = results["primary"]["frozen rules"]["transaction"]["alerts"]
    print(f"SECONDARY (diagnostic): B0 and C1 retuned on holdout rows to spend")
    print(f"the {target:,} alerts the frozen rules actually spent")

    amounts = sorted(sub.amt, reverse=True)
    b0_cut = amounts[min(target, len(amounts)) - 1]
    _, c1_s = c1_flags(sub, sub_feats, frozen_model, "25")
    c1_cut = sorted(c1_s, reverse=True)[min(target, len(c1_s)) - 1]
    rematched = {
        "frozen rules": rules_f,
        "B0 amount": [1 if a >= b0_cut else 0 for a in sub.amt],
        "C1 logistic": [1 if v >= c1_cut else 0 for v in c1_s],
    }
    results["secondary_rematched"] = score_all(sub, rematched, "rematched")
    fd, ct = per_account_cases(sub, rematched)
    pt, pr = paired_bootstrap(fd, ct)
    for name, rec in sorted(pt.items(), key=lambda t: -t[1]):
        print(f"    {name:<16}case recall {rec:6.1%}")
    print()
    for pair, d in pr.items():
        print(f"    {pair:<34}{d['difference']:+7.1%}"
              f"  95% [{d['lo']:+.1%}, {d['hi']:+.1%}]   {d['verdict']}")
    results["secondary_rematched"]["bootstrap"] = {"point": pt, "pairs": pr}

    path = DATA / "holdout_results.json"
    path.write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
