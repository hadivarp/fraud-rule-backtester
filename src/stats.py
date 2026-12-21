"""Interval arithmetic.

Wilson rather than the normal approximation, because several of the rates here
are small and some denominators are in the hundreds, which is exactly where the
normal approximation produces intervals that run below zero.
"""

import math

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Return (point estimate, low, high) for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def overlaps(a, b):
    """Do two (point, low, high) intervals overlap?"""
    return a[1] <= b[2] and b[1] <= a[2]


def fmt_pct(point, low, high):
    return f"{point:6.1%} ({low:.1%}-{high:.1%})"


def paired_bootstrap(fraud_days, caught, replicates=10_000, seed=20261221):
    """Percentile intervals for differences in case recall between methods.

    Resamples *accounts* with replacement, because the account is the
    independent unit: a card's transactions and its single fraud burst move
    together, so resampling transactions would count one compromise many
    times over. Every method is scored on the same resampled accounts in each
    replicate, which is what makes the comparison paired and is why it is a
    sharper test than asking whether two separately computed intervals
    happen to overlap.

    `fraud_days[a]` is how many compromised account-days account a has.
    `caught[m][a]` is how many of them method m alerted on.
    Returns point recalls, and for each ordered pair the 95% interval of the
    difference.
    """
    import random

    names = list(caught)
    n = len(fraud_days)
    total = sum(fraud_days)
    point = {m: (sum(caught[m]) / total if total else 0.0) for m in names}

    rng = random.Random(seed)
    draws = {(a, b): [] for a in names for b in names if a < b}
    indices = range(n)
    for _ in range(replicates):
        sample = rng.choices(indices, k=n)
        denom = 0
        num = {m: 0 for m in names}
        for i in sample:
            denom += fraud_days[i]
            for m in names:
                num[m] += caught[m][i]
        if not denom:
            continue
        rec = {m: num[m] / denom for m in names}
        for (a, b) in draws:
            draws[(a, b)].append(rec[a] - rec[b])

    out = {}
    for (a, b), vals in draws.items():
        vals.sort()
        lo = vals[int(0.025 * len(vals))]
        hi = vals[int(0.975 * len(vals)) - 1]
        diff = point[a] - point[b]
        out[f"{a} - {b}"] = {
            "difference": round(diff, 6),
            "lo": round(lo, 6), "hi": round(hi, 6),
            "verdict": ("tie" if lo <= 0 <= hi
                        else (f"{a} wins" if diff > 0 else f"{b} wins")),
        }
    return point, out
