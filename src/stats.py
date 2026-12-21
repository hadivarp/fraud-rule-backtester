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
