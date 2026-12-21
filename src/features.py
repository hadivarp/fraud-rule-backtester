"""Point-in-time features.

Every per-account statistic uses only rows strictly before the transaction
being scored. That is the whole discipline of this file: a feature that sees
its own row, or any later row, turns a backtest into a memory test.

The panel is ordered by (account, timestamp), so an account's history is a
contiguous run and "prior rows" means "rows already walked in this run".
Features are computed in one streaming pass, and `leak_check.py` re-derives
them naively for a sample of accounts and asserts the two agree.

Robust statistics throughout, because transaction amounts are gamma-shaped
with a long tail: a mean and standard deviation over a card's own history are
dragged around by the single largest purchase that card has made.
"""

import json
import math
from array import array
from bisect import bisect_left, insort

from config import DATA

# Prior transactions a card must have before a history-based rule may fire.
# Roughly a fortnight for a median account here. Below this the card's own
# median and spread are too unstable to threshold against, and firing anyway
# would mean alerting on every new card.
WARMUP = 30

# Divisor converting an interquartile range to a standard-deviation-like
# scale for a normal distribution. Used instead of a MAD because the quartiles
# fall out of the running sorted history for free.
IQR_TO_SIGMA = 1.349

# Floor on any scale estimate, in currency units. Without it a card whose
# history is nearly constant produces an unbounded z on its first ordinary
# variation.
SCALE_FLOOR = 5.0

NAMES = [
    "amt_robust_z_customer",
    "amt_robust_z_category",
    "velocity_1h",
    "home_distance_km",
    "hour_surprise",
    "new_merchant_category",
]


# ---------------------------------------------------------------------------
# population statistics, fitted once on training rows
# ---------------------------------------------------------------------------

def fit_category_norms(p):
    """Median and spread of amount per merchant category.

    Fitted on training rows and frozen: `apply` loads these and never
    recomputes, so the holdout is scored against norms it did not influence.

    Fitted over all training rows rather than legitimate ones only. A team
    deriving category norms in production sees unlabelled traffic, and fraud
    is 0.5% of it; using the labels here would make the rule depend on
    knowing the answer. Including fraud nudges each norm slightly upward,
    which makes the rule slightly less sensitive, not more.
    """
    by_cat = {}
    for c, a in zip(p.cat, p.amt):
        by_cat.setdefault(c, []).append(a)
    norms = {}
    for c, values in by_cat.items():
        values.sort()
        n = len(values)
        med = values[n // 2]
        iqr = values[int(0.75 * n)] - values[int(0.25 * n)]
        norms[p.categories[c]] = {
            "median": round(med, 4),
            "scale": round(max(iqr / IQR_TO_SIGMA, SCALE_FLOOR), 4),
            "n": n,
        }
    return norms


def save_category_norms(norms, path=None):
    path = path or DATA / "category_norms.json"
    path.write_text(json.dumps(norms, indent=2, sort_keys=True) + "\n")
    return path


def load_category_norms(path=None):
    path = path or DATA / "category_norms.json"
    if not path.exists():
        raise SystemExit("data/category_norms.json is missing -- run `make rules`")
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# the streaming pass
# ---------------------------------------------------------------------------

def compute(p, norms):
    """Return {feature name: array} plus `prior_count`, all point-in-time."""
    n = len(p)
    out = {name: array("f", bytes(4 * n)) for name in NAMES}
    prior_count = array("i", bytes(4 * n))

    cat_med = array("d", (norms[p.categories[c]]["median"] for c in range(len(p.categories))))
    cat_scale = array("d", (norms[p.categories[c]]["scale"] for c in range(len(p.categories))))

    z_cust = out["amt_robust_z_customer"]
    z_cat = out["amt_robust_z_category"]
    vel = out["velocity_1h"]
    dist = out["home_distance_km"]
    surprise = out["hour_surprise"]
    newcat = out["new_merchant_category"]

    # distance needs no history at all
    for i in range(n):
        dist[i] = p.dist_km[i]

    start = 0
    acct = p.acct
    while start < n:
        end = start
        while end + 1 < n and acct[end + 1] == acct[start]:
            end += 1

        history = []          # this card's prior amounts, kept sorted
        hours = [0] * 24      # this card's prior hours
        seen_cats = set()     # categories this card has used before
        lo1 = start           # left edge of the trailing one-hour window

        for i in range(start, end + 1):
            count = i - start
            prior_count[i] = count
            amt = p.amt[i]

            # --- amount against this card's own prior amounts --------------
            if count >= WARMUP:
                med = history[count // 2]
                q1 = history[int(0.25 * count)]
                q3 = history[int(0.75 * count)]
                scale = max((q3 - q1) / IQR_TO_SIGMA, SCALE_FLOOR)
                z_cust[i] = (amt - med) / scale

            # --- amount against its merchant category's norm ---------------
            c = p.cat[i]
            z_cat[i] = abs(amt - cat_med[c]) / cat_scale[c]

            # --- prior transactions on this card in the last hour ----------
            ts = p.ts[i]
            while p.ts[lo1] < ts - 3600:
                lo1 += 1
            vel[i] = i - lo1

            # --- hour, against this card's own prior hours -----------------
            if count >= WARMUP:
                h = p.hour[i]
                surprise[i] = -math.log((hours[h] + 1) / (count + 24))

            # --- a merchant category this card has never used --------------
            if count >= WARMUP and c not in seen_cats:
                newcat[i] = 1.0

            # history updates happen AFTER scoring, so no row sees itself
            insort(history, amt)
            hours[p.hour[i]] += 1
            seen_cats.add(c)

        start = end + 1

    out["prior_count"] = prior_count
    return out


# ---------------------------------------------------------------------------
# the leak check
# ---------------------------------------------------------------------------

def recompute_naively(p, norms, index):
    """Re-derive every feature for one row from scratch, prior rows only.

    Deliberately written the slow, obvious way -- find this account's earlier
    rows, sort them, compute -- so that it shares no logic with compute() and
    cannot inherit its mistakes.
    """
    acct = p.acct[index]
    lo = index
    while lo > 0 and p.acct[lo - 1] == acct:
        lo -= 1
    prior = list(range(lo, index))
    count = len(prior)

    amt = p.amt[index]
    cat = p.categories[p.cat[index]]
    result = {
        "amt_robust_z_customer": 0.0,
        "amt_robust_z_category": abs(amt - norms[cat]["median"]) / norms[cat]["scale"],
        "velocity_1h": float(sum(1 for j in prior if p.ts[j] >= p.ts[index] - 3600)),
        "home_distance_km": p.dist_km[index],
        "hour_surprise": 0.0,
        "new_merchant_category": 0.0,
        "prior_count": count,
    }
    if count >= WARMUP:
        amounts = sorted(p.amt[j] for j in prior)
        med = amounts[count // 2]
        q1 = amounts[int(0.25 * count)]
        q3 = amounts[int(0.75 * count)]
        scale = max((q3 - q1) / IQR_TO_SIGMA, SCALE_FLOOR)
        result["amt_robust_z_customer"] = (amt - med) / scale

        same_hour = sum(1 for j in prior if p.hour[j] == p.hour[index])
        result["hour_surprise"] = -math.log((same_hour + 1) / (count + 24))

        if all(p.cat[j] != p.cat[index] for j in prior):
            result["new_merchant_category"] = 1.0
    return result
