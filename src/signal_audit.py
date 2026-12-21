"""Can this data support each rule family at all?

Run before any rule is written, on training data only. The question is not
"how good is this rule" but the cruder one that has to be answered first: does
the data encode anything for this rule to find? A backtester that reports a
carefully-tuned threshold for a rule its data cannot support is reporting
noise with a confidence interval around it.

Separation is measured as AUC -- the probability that a randomly chosen
fraudulent transaction scores above a randomly chosen legitimate one. 0.5 is
no signal at all. The interval is Hanley-McNeil; where it contains 0.5 the
rule family is a measured null and is published as one.

The features here are deliberately crude streaming proxies, not the rules.
Evening two builds the real point-in-time features and thresholds; this script
exists to say which of them are worth building, and is kept independent of
them so it cannot inherit their assumptions.
"""

import json
import math
from array import array

import panel as panel_mod
from config import DATA, ROOT


# ---------------------------------------------------------------------------
# separation statistic
# ---------------------------------------------------------------------------

def auc_with_ci(scores, labels):
    """Midrank AUC with a Hanley-McNeil 95% interval."""
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        mid = (i + j) / 2 + 1  # 1-based midrank for the tied block
        for k in range(i, j + 1):
            ranks[order[k]] = mid
        i = j + 1

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        return 0.5, 0.5, 0.5
    rank_sum = sum(r for r, y in zip(ranks, labels) if y)
    auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc)
           + (n_pos - 1) * (q1 - auc * auc)
           + (n_neg - 1) * (q2 - auc * auc)) / (n_pos * n_neg)
    se = math.sqrt(max(var, 0.0))
    return auc, max(0.0, auc - 1.96 * se), min(1.0, auc + 1.96 * se)


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


# ---------------------------------------------------------------------------
# streaming proxies, strictly prior-rows-only
# ---------------------------------------------------------------------------

def build_features(p):
    """One pass per feature family, all point-in-time within an account.

    The panel is ordered by (account, timestamp), so an account's history is a
    contiguous run and 'prior rows' means 'rows already seen in this run'.
    """
    n = len(p)
    amt_z = array("f", bytes(4 * n))        # amount against the card's own history
    vel_1h = array("f", bytes(4 * n))       # prior transactions in the last hour
    vel_24h = array("f", bytes(4 * n))      # prior transactions in the last day
    hour_surprise = array("f", bytes(4 * n))  # -log P(this hour | card's history)
    new_cat = array("f", bytes(4 * n))      # 1.0 if the card has not used it before

    # category norms, from training rows, used for the category-norm proxy
    by_cat = {}
    for c, a in zip(p.cat, p.amt):
        by_cat.setdefault(c, []).append(a)
    cat_med = {c: median(v) for c, v in by_cat.items()}
    cat_mad = {c: (median([abs(x - cat_med[c]) for x in v]) or 1.0)
               for c, v in by_cat.items()}
    cat_z = array("f", (abs(a - cat_med[c]) / (1.4826 * cat_mad[c])
                        for c, a in zip(p.cat, p.amt)))

    start = 0
    acct = p.acct
    while start < n:
        end = start
        while end + 1 < n and acct[end + 1] == acct[start]:
            end += 1

        count = 0
        mean = 0.0
        m2 = 0.0
        hours = [0] * 24
        seen_cats = set()
        lo1 = lo24 = start

        for i in range(start, end + 1):
            # --- amount against this card's own prior amounts ---------------
            if count >= 2:
                sd = math.sqrt(m2 / (count - 1))
                amt_z[i] = abs(p.amt[i] - mean) / sd if sd > 1e-9 else 0.0

            # --- velocity: prior transactions inside a trailing window ------
            ts = p.ts[i]
            while p.ts[lo1] < ts - 3600:
                lo1 += 1
            while p.ts[lo24] < ts - 86400:
                lo24 += 1
            vel_1h[i] = i - lo1
            vel_24h[i] = i - lo24

            # --- hour, against this card's own prior hours ------------------
            h = p.hour[i]
            hour_surprise[i] = -math.log((hours[h] + 1) / (count + 24))

            # --- merchant category never used by this card before -----------
            c = p.cat[i]
            new_cat[i] = 0.0 if c in seen_cats else 1.0

            # update history AFTER scoring, so no row sees itself
            count += 1
            delta = p.amt[i] - mean
            mean += delta / count
            m2 += delta * (p.amt[i] - mean)
            hours[h] += 1
            seen_cats.add(c)

        start = end + 1

    return {
        "amount_vs_own_history": amt_z,
        "amount_vs_category_norm": cat_z,
        "velocity_1h": vel_1h,
        "velocity_24h": vel_24h,
        "distance_from_home": p.dist_km,
        "unusual_hour_for_customer": hour_surprise,
        "new_merchant_category": new_cat,
        "amount_raw": p.amt,
    }


DESCRIPTIONS = {
    "amount_vs_own_history": "amount against the card's own prior amounts",
    "amount_vs_category_norm": "amount against the merchant category's norm",
    "velocity_1h": "prior transactions on this card in the last hour",
    "velocity_24h": "prior transactions on this card in the last day",
    "distance_from_home": "kilometres from the cardholder's home",
    "unusual_hour_for_customer": "hour, against this card's own prior hours",
    "new_merchant_category": "category this card has never used before",
    "amount_raw": "raw amount (not a rule; the baseline's feature)",
}


def verdict(auc, lo, hi):
    if lo <= 0.5 <= hi:
        return "NONE -- interval contains 0.5"
    strength = ("strong" if auc >= 0.75 else
                "moderate" if auc >= 0.65 else
                "weak" if auc >= 0.55 else "marginal")
    return strength


def main():
    p = panel_mod.load("train")
    print(f"Signal audit, training data only")
    print(f"  {p.summary()}\n")

    labels = p.is_fraud
    feats = build_features(p)

    print(f"{'rule family':<28}{'AUC':>6} {'95% interval':<16}"
          f"{'fraud med':>11}{'legit med':>11}  verdict")
    print("-" * 94)

    out = {"period": "train", "rows": len(p), "fraud": p.n_fraud, "features": []}
    for name, values in feats.items():
        auc, lo, hi = auc_with_ci(values, labels)
        fm = median([v for v, y in zip(values, labels) if y])
        lm = median([v for v, y in zip(values, labels) if not y])
        v = verdict(auc, lo, hi)
        print(f"{name:<28}{auc:6.3f} ({lo:.3f}-{hi:.3f})  {fm:>10.2f}{lm:>11.2f}  {v}")
        out["features"].append({
            "name": name, "description": DESCRIPTIONS[name],
            "auc": round(auc, 4), "auc_lo": round(lo, 4), "auc_hi": round(hi, 4),
            "fraud_median": round(fm, 4), "legit_median": round(lm, 4),
            "verdict": v,
        })

    dist = next(f for f in out["features"] if f["name"] == "distance_from_home")
    print(f"\ndistance_from_home scores {dist['auc']:.3f} "
          f"({dist['auc_lo']:.3f}-{dist['auc_hi']:.3f}).")
    print("This is not sampling noise. In the generator, every merchant coordinate --")
    print("fraudulent or not -- is drawn uniformly within one decimal degree of the")
    print("cardholder's home (datagen_transaction.py:58-67), and the wider 'travelling'")
    print("radius is unreachable because profile_weights.py:220 hard-codes")
    print("is_traveling = False. There is no is_fraud branch in that code path, so the")
    print("two distributions are the same distribution. The rule is kept in the set and")
    print("its null is published: a backtester that drops the rules its data cannot")
    print("support is not measuring honestly.")

    path = DATA / "signal_audit.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
