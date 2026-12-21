"""Splitting one alert budget between several rules.

A rule set does not get a budget each. The team gets one queue, and every rule
competes for room in it. Tuning each rule separately to look good on its own
is how a set ends up costing the sum of its loosest members -- which is
exactly what evening two measured.

The allocation rule here is the standard one for spending a fixed budget
across competing sources: keep buying the cheapest fraud. Each rule offers
the next segment of its threshold curve, the steepest segment -- the most
fraud per alert -- is bought, and this repeats until the budget is gone. At
the stopping point every funded rule has roughly the same marginal precision,
the fraud rate of the last alerts it added, because any rule with a better
margin would have been fed instead.

Three details that matter and are easy to get wrong:

*Curves are replaced by their concave envelopes.* See build_envelope. Without
it a rule whose first alerts are unproductive is judged on them and starved,
and the allocated set can score below its own best single rule.

*Overlap is counted once.* A transaction already alerted by another rule
costs nothing to alert on again, so a rule is charged only for rows it adds
to the union. A rule that merely re-flags what others already caught is
therefore funded freely and gains nothing, which is the correct treatment.

*Binary rules are atomic.* `new_merchant_category` has no threshold to walk
down -- it fires or it does not -- so the allocator either buys the whole rule
or none of it. At small budgets it may simply be unaffordable.
"""

import json
from array import array

import evaluate
import rules as rules_mod
from config import DATA

# Resolution of the envelope: candidate stopping points are taken every
# STRIDE rows, snapped outward to a tie boundary. Finer than the budgets being
# matched, coarse enough that a segment's slope is not one row's worth of luck.
STRIDE = 100


def snap_to_tie(order, values, k):
    """Extend k so it lands on a change of feature value.

    A threshold admits every row at or above it. Stopping halfway through a
    block of rows that share a value would describe a rule nobody could
    deploy -- "flag three of the four transactions with velocity 3" -- and
    would make two sets look budget-matched when one of them is cheating on
    ties. It matters most for integer features like velocity_1h, where a
    single value can cover thousands of rows.
    """
    n = len(order)
    if k <= 0 or k >= n:
        return max(0, min(k, n))
    v = values[order[k - 1]]
    while k < n and values[order[k]] == v:
        k += 1
    return k


class Ladder:
    """A rule's rows, ordered by how strongly it fires on them."""

    __slots__ = ("rule", "order", "values", "binary", "pos", "envelope", "vertex")

    def __init__(self, rule, feats, n):
        self.rule = rule
        self.values = feats[rule.feature]
        prior = feats["prior_count"]
        self.binary = rule.op == "=="
        if self.binary:
            self.order = [i for i in range(n)
                          if prior[i] >= rule.warmup and self.values[i] == rule.threshold]
        else:
            eligible = [i for i in range(n) if prior[i] >= rule.warmup]
            eligible.sort(key=self.values.__getitem__, reverse=True)
            self.order = eligible
        self.pos = 0

    def build_envelope(self, fraud, stride):
        """Efficient stopping points for this rule, in decreasing value order.

        Greedy allocation assumes that loosening a threshold gets steadily
        less productive. For several of these rules it does not.
        `amount_vs_category_norm` is two-sided, so its most extreme alerts are
        not fraud at all -- they are the handful of genuinely enormous
        legitimate purchases. Its marginal precision climbs before it falls,
        and a greedy walk that judges the rule by its first slice rejects it
        for the wrong reason: at a budget of 25 the rule alone reaches 23.7%
        precision, while the chunk-walking allocator gave the whole six-rule
        set 14.7%. A set scoring below its own best member is an allocator
        bug, not a finding.

        The fix is the standard one: replace each rule's cumulative
        fraud-against-alerts curve with its upper concave envelope. The
        vertices are real thresholds, the segments between them have
        decreasing slope by construction, and greedy on decreasing slopes is
        optimal. In effect the allocator may now skip a rule's unproductive
        head in one move and buy the useful part beneath it.
        """
        order, values = self.order, self.values
        n = len(order)
        if n == 0:
            self.envelope = [(0, 0)]
            return

        # candidate stopping points: tie boundaries, sampled by stride
        ks = [0]
        k = 0
        while k < n:
            k = snap_to_tie(order, values, min(k + stride, n)) if not self.binary else n
            ks.append(k)
        cum = [0] * len(ks)
        caught = 0
        at = 0
        for j, k in enumerate(ks):
            while at < k:
                caught += fraud[order[at]]
                at += 1
            cum[j] = caught

        hull = []
        for k, f in zip(ks, cum):
            while len(hull) >= 2:
                (k1, f1), (k2, f2) = hull[-2], hull[-1]
                if (f2 - f1) * (k - k2) <= (f - f2) * (k2 - k1):
                    hull.pop()
                else:
                    break
            hull.append((k, f))
        self.envelope = hull
        self.vertex = 0

    def next_segment(self):
        """(rows to add, fraud they contain) for the next envelope segment."""
        if self.vertex + 1 >= len(self.envelope):
            return None
        (k0, f0), (k1, f1) = self.envelope[self.vertex], self.envelope[self.vertex + 1]
        return k1 - k0, f1 - f0

    def threshold_after(self, k):
        """The threshold that admits exactly the first k rows."""
        if self.binary:
            # A binary rule that was never bought is off, not on. Returning
            # its nominal threshold regardless of position once wrote
            # "new_merchant_category: 1.0" into an allocation that had not
            # funded it, which switched an unpaid rule on downstream.
            return self.rule.threshold if k > 0 else float("inf")
        if k <= 0:
            return float("inf")
        if k >= len(self.order):
            return float("-inf")
        # strictly above the first row not admitted
        return float(self.values[self.order[k]])

    def exhausted(self):
        return self.pos >= len(self.order)


def allocate(rules, feats, panel, target_alerts, stride=STRIDE):
    """Spend `target_alerts` across `rules`. Returns thresholds and a trace.

    At each step every rule offers the next segment of its concave envelope.
    The segment with the steepest slope -- the most fraud per alert -- is
    bought. Slopes fall within each rule by construction, so when the budget
    runs out every funded rule has been pushed to roughly the same marginal
    precision, which is what "splitting a budget properly" means.

    A rule is charged only for rows that are not already alerted by another
    rule, so re-flagging what someone else caught is free and worthless.
    """
    n = len(panel)
    fraud = panel.is_fraud
    ladders = {r.id: Ladder(r, feats, n) for r in rules}
    for L in ladders.values():
        L.build_envelope(fraud, stride)
    union = bytearray(n)
    spent = 0
    trace = []

    while spent < target_alerts:
        best = None
        for r in rules:
            L = ladders[r.id]
            seg = L.next_segment()
            if seg is None:
                continue
            width, _seg_fraud = seg
            start = L.envelope[L.vertex][0]
            rows = L.order[start:start + width]
            new = [i for i in rows if not union[i]]
            if not new:
                L.vertex += 1          # free and useless; step over it
                continue
            margin = sum(fraud[i] for i in new) / len(new)
            if best is None or margin > best[0]:
                best = (margin, r.id, new)

        if best is None:
            break

        margin, rule_id, new = best
        L = ladders[rule_id]
        seg_end = L.envelope[L.vertex + 1][0]
        bought = 0
        # Advance the ladder position in step with what is actually paid for.
        # Deriving the position afterwards was the bug: by then every row
        # just bought is in the union, so a walk looking for unpaid rows
        # skips straight past them and lands about twice as far down. At a
        # budget of 10 that recorded a threshold admitting 9,430 rows when
        # 4,715 had been paid for.
        while L.pos < seg_end and spent < target_alerts:
            i = L.order[L.pos]
            L.pos += 1
            if not union[i]:
                union[i] = 1
                spent += 1
                bought += 1
        if L.pos >= seg_end:
            L.vertex += 1
        else:
            # budget ran out inside the segment; keep the threshold deployable
            L.pos = snap_to_tie(L.order, L.values, L.pos)
        trace.append({"rule": rule_id, "marginal_precision": round(margin, 4),
                      "alerts_added": bought, "spent": spent})

    thresholds = {r.id: ladders[r.id].threshold_after(ladders[r.id].pos) for r in rules}
    funded = {r.id: ladders[r.id].pos for r in rules}

    # Invariant: the rows the recorded thresholds admit are exactly the rows
    # that were paid for. Without it a threshold can be written looser than
    # the budget bought, and every comparison downstream silently overspends
    # while still calling itself budget-matched.
    admitted = bytearray(n)
    for r in rules:
        L = ladders[r.id]
        for i in L.order[:L.pos]:
            admitted[i] = 1
    if sum(admitted) != spent:
        raise AssertionError(
            f"allocator recorded thresholds admitting {sum(admitted):,} rows "
            f"but paid for {spent:,} -- the two must agree")

    flags = array("b", union)
    return {"thresholds": thresholds, "funded_rows": funded, "flags": flags,
            "spent": spent, "trace": trace, "ladders": ladders}


def marginal_precision_at_stop(result, rules, panel, window=500):
    """The fraud rate of the last alerts each funded rule bought."""
    out = {}
    fraud = panel.is_fraud
    for r in rules:
        L = result["ladders"][r.id]
        if L.pos == 0:
            out[r.id] = None
            continue
        tail = L.order[max(0, L.pos - window):L.pos]
        out[r.id] = round(sum(fraud[i] for i in tail) / len(tail), 4) if tail else None
    return out


def budget_to_alerts(budget, panel):
    return int(round(budget * panel.n_accounts * panel.n_days / 1000))


def describe(result, rules, panel, budget, label):
    """Print one allocation: who got what, and at what margin."""
    txn, ad = evaluate.score(panel, result["flags"], label)
    margins = marginal_precision_at_stop(result, rules, panel)
    print(f"\n  {label} at a shared budget of {budget} alerts per 1,000"
          f" accounts per day")
    print(f"    {'rule':<28}{'alerts funded':>14}{'threshold':>12}"
          f"{'marginal precision':>21}")
    for r in rules:
        funded = result["funded_rows"][r.id]
        t = result["thresholds"][r.id]
        m = margins[r.id]
        tstr = "--" if funded == 0 else ("on" if r.op == "==" else f"{t:,.2f}")
        mstr = "--" if m is None else f"{m:.1%}"
        print(f"    {r.id:<28}{funded:>14,}{tstr:>12}{mstr:>21}")
    print(f"    {'spent':<28}{result['spent']:>14,}")
    return txn, ad


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
