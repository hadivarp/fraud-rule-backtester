"""Shadow mode: what changes if we change one thing?

A fraud team does not ask "what is the F1 of our rule set". It asks "what
happens if we switch off the hour rule", and it needs the answer in alerts
and cases, before anyone touches production.

This prints that answer for one change at a time: how many alerts disappear,
how much fraud goes with them, and what precision, lift and the daily queue
look like on each side. Everything is measured on the same training rows, so
the two columns differ only by the change being tested.

    python3 shadow.py off unusual_hour_for_customer
    python3 shadow.py threshold amount_vs_own_history 6.0
    python3 shadow.py off unusual_hour_for_customer --frozen
"""

import json
import sys

import allocate
import evaluate
import prepare
import rules as rules_mod
from config import DATA, ROOT


def union_flags(rules, feats, n):
    """Flags for a rule set evaluated at the thresholds it carries."""
    per_rule, combined = rules_mod.evaluate_all(rules, feats, n)
    return per_rule, combined


def frozen_rules():
    """The set and thresholds frozen by compare_sets.py."""
    path = DATA / "frozen_rules.json"
    if not path.exists():
        raise SystemExit("data/frozen_rules.json is missing -- run `make sets` first")
    frozen = json.loads(path.read_text())
    all_rules = {r.id: r for r in rules_mod.load()}
    out = []
    for rid in frozen["rules"]:
        r = all_rules[rid]
        t = frozen["thresholds"].get(rid)
        if t is None:
            continue              # unfunded at the frozen budget
        if r.op != "==":
            r.threshold = float(t)
        out.append(r)
    return out, frozen


def diff(before_flags, after_flags, p, label_before, label_after):
    """The two sides, and what moved between them."""
    b_txn, b_ad = evaluate.score(p, before_flags, label_before)
    a_txn, a_ad = evaluate.score(p, after_flags, label_after)

    removed = removed_fraud = added = added_fraud = 0
    for i in range(len(p)):
        if before_flags[i] and not after_flags[i]:
            removed += 1
            removed_fraud += p.is_fraud[i]
        elif after_flags[i] and not before_flags[i]:
            added += 1
            added_fraud += p.is_fraud[i]

    before_days = {a * 100_000 + d for f, a, d in
                   zip(before_flags, p.acct, p.day) if f}
    after_days = {a * 100_000 + d for f, a, d in
                  zip(after_flags, p.acct, p.day) if f}
    fraud_days = p.fraud_account_days()
    lost_cases = len((before_days & fraud_days) - after_days)
    gained_cases = len((after_days & fraud_days) - before_days)

    return {
        "before": {"transaction": evaluate.as_dict(b_txn),
                   "account_day": evaluate.as_dict(b_ad)},
        "after": {"transaction": evaluate.as_dict(a_txn),
                  "account_day": evaluate.as_dict(a_ad)},
        "alerts_removed": removed, "fraud_removed": removed_fraud,
        "alerts_added": added, "fraud_added": added_fraud,
        "cases_lost": lost_cases, "cases_gained": gained_cases,
        "scores": (b_txn, b_ad, a_txn, a_ad),
    }


def report(d, p, headline):
    b_txn, b_ad, a_txn, a_ad = d["scores"]
    print(f"\n{headline}")
    print("=" * len(headline))

    print(f"\n  {'':<26}{'before':>16}{'after':>16}{'change':>14}")
    rows = [
        ("alerts", b_txn.alerts, a_txn.alerts, "{:,.0f}"),
        ("alerts per 1k accts/day", b_txn.budget, a_txn.budget, "{:,.1f}"),
        ("precision", b_txn.precision[0] * 100, a_txn.precision[0] * 100, "{:.1f}%"),
        ("lift", b_txn.lift, a_txn.lift, "{:.1f}x"),
        ("fraud transactions caught", b_txn.tp, a_txn.tp, "{:,.0f}"),
        ("transaction recall", b_txn.recall[0] * 100, a_txn.recall[0] * 100, "{:.1f}%"),
        ("fraud cases caught", b_ad.tp, a_ad.tp, "{:,.0f}"),
        ("account-day recall", b_ad.recall[0] * 100, a_ad.recall[0] * 100, "{:.1f}%"),
    ]
    for name, before, after, fmt in rows:
        delta = after - before
        sign = "+" if delta > 0 else ""
        print(f"  {name:<26}{fmt.format(before):>16}{fmt.format(after):>16}"
              f"{sign + fmt.format(delta):>14}")

    print(f"\n  In plain words")
    if d["alerts_removed"]:
        pct = d["alerts_removed"] / b_txn.alerts if b_txn.alerts else 0
        print(f"    {d['alerts_removed']:,} alerts disappear ({pct:.0%} of the queue).")
        print(f"    {d['fraud_removed']:,} of them were fraud, covering"
              f" {d['cases_lost']:,} fraud cases that nothing else catches.")
        if d["cases_lost"]:
            cost = d["alerts_removed"] / d["cases_lost"]
            print(f"    So those cases were costing {cost:,.0f} alerts each to find.")
        else:
            print("    No case is lost: every one of them is caught by another rule.")
    if d["alerts_added"]:
        print(f"    {d['alerts_added']:,} new alerts appear,"
              f" {d['fraud_added']:,} of them fraud,"
              f" finding {d['cases_gained']:,} cases nothing else caught.")
        if d["cases_gained"]:
            print(f"    That is {d['alerts_added'] / d['cases_gained']:,.0f} extra"
                  f" alerts for each extra case found -- the number to weigh"
                  f" against what a case is worth.")
        else:
            print("    No new case is found: the extra alerts are pure cost.")
    if not d["alerts_removed"] and not d["alerts_added"]:
        print("    Nothing changes at all.")


def main():
    args = sys.argv[1:]
    use_frozen = "--frozen" in args
    args = [a for a in args if a != "--frozen"]
    mode = args[0] if args else "off"
    target = args[1] if len(args) > 1 else "unusual_hour_for_customer"

    p, norms, feats = prepare.training()

    if use_frozen:
        base_rules, frozen = frozen_rules()
        context = (f"the frozen set ({frozen['chosen_set']}) at"
                   f" {frozen['decision_budget']} alerts per 1,000 accounts per day")
    else:
        base_rules = rules_mod.load()
        context = "the rule set as written in rules.toml"

    _, before = union_flags(base_rules, feats, len(p))

    if mode == "off":
        after_rules = [r for r in base_rules if r.id != target]
        if len(after_rules) == len(base_rules):
            print(f"{target} is not in {context}; nothing to switch off.")
            after_rules = base_rules
        headline = f"Shadow: switch off {target}, against {context}"
    elif mode == "threshold":
        new_value = float(args[2])
        after_rules = []
        for r in base_rules:
            if r.id == target:
                r = rules_mod.Rule(r.id, r.description, r.rationale, r.feature,
                                   r.op, new_value, r.warmup)
            after_rules.append(r)
        old = next(r.threshold for r in base_rules if r.id == target)
        headline = (f"Shadow: move {target} from {old:g} to {new_value:g},"
                    f" against {context}")
    else:
        raise SystemExit(f"unknown mode {mode!r}; use 'off' or 'threshold'")

    _, after = union_flags(after_rules, feats, len(p))
    d = diff(before, after, p, "before", "after")
    report(d, p, headline)

    payload = {k: v for k, v in d.items() if k != "scores"}
    payload["mode"] = mode
    payload["target"] = target
    payload["context"] = context
    path = DATA / "shadow.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
