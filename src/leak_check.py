"""Assert that no feature can see its own row or any later one.

The streaming pass in features.compute() is fast because it carries state
forward. That is exactly the kind of code that leaks: one update placed before
the scoring line instead of after, and a feature quietly includes the
transaction it is meant to be judging.

So the check does not inspect compute(). It re-derives each feature the slow,
obvious way -- gather this account's earlier rows, sort, compute -- and
asserts the two agree. Written independently, it cannot inherit the same
mistake.

Sampled rather than exhaustive: the naive path is quadratic in an account's
history, so checking all 1.2 million rows would take hours. The sample is
deterministic, covers every account, and is weighted towards rows deep in an
account's history where a leak would actually show up.
"""

import features

TOLERANCE = 1e-5
SAMPLE_PER_ACCOUNT = 12


def sample_indices(p, per_account=SAMPLE_PER_ACCOUNT):
    """Deterministic spread of rows across every account's history."""
    picks = []
    n = len(p)
    start = 0
    while start < n:
        end = start
        while end + 1 < n and p.acct[end + 1] == p.acct[start]:
            end += 1
        length = end - start + 1
        if length > features.WARMUP:
            # spread across the post-warm-up span, where history exists
            lo = start + features.WARMUP
            span = end - lo
            if span > 0:
                step = max(span // per_account, 1)
                picks.extend(range(lo, end + 1, step))
        elif length:
            picks.append(end)
        start = end + 1
    return picks


def check(p, norms, feats, per_account=SAMPLE_PER_ACCOUNT):
    indices = sample_indices(p, per_account)
    mismatches = []
    for i in indices:
        naive = features.recompute_naively(p, norms, i)
        for name, expected in naive.items():
            got = feats[name][i]
            if abs(got - expected) > TOLERANCE * max(1.0, abs(expected)):
                mismatches.append((i, name, expected, got))

    if mismatches:
        print(f"\nLEAK CHECK FAILED on {len(mismatches)} of"
              f" {len(indices) * (len(features.NAMES) + 1):,} comparisons")
        for i, name, expected, got in mismatches[:10]:
            print(f"  row {i} {name}: naive {expected!r} vs streamed {got!r}")
        raise SystemExit("point-in-time features disagree with the naive recomputation")

    print(f"leak check passed: {len(indices):,} rows across {p.n_accounts:,}"
          f" accounts, {len(indices) * (len(features.NAMES) + 1):,} comparisons,"
          f" every feature re-derived from prior rows only")
    return len(indices)
