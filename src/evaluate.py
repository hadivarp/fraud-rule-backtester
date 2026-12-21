"""Scoring: precision, recall, lift and alert budget, with intervals.

Two units, always reported together.

*Transaction level* is what a rule engine emits. *Account-day level* is what a
fraud team works: if any alert fires on a card on a day that card was being
defrauded, the case gets opened and the fraud is found. The generator places
each compromise in a single-day window, so account-day is the unit that matches
how this data is built, and transaction-level recall systematically understates
how much fraud would actually be caught.

Precision is always printed next to **lift** -- precision divided by the base
rate for the same period -- because the base rate here is not stable. Fraud is
placed uniformly in time by the generator while legitimate volume climbs toward
the holidays, so precision falls across the year with no change in rule quality
at all. Lift is what separates "the rules got worse" from "fraud got rarer".
"""

from dataclasses import dataclass

from stats import wilson


@dataclass
class Score:
    label: str
    unit: str
    tp: int
    alerts: int
    positives: int
    n: int
    n_accounts: int
    n_days: int

    @property
    def fp(self):
        return self.alerts - self.tp

    @property
    def base_rate(self):
        return self.positives / self.n if self.n else 0.0

    @property
    def precision(self):
        return wilson(self.tp, self.alerts)

    @property
    def recall(self):
        return wilson(self.tp, self.positives)

    @property
    def lift(self):
        """Precision divided by the base rate. 1.0 means no better than random."""
        br = self.base_rate
        return (self.precision[0] / br) if br else 0.0

    @property
    def budget(self):
        """Alerts per 1,000 accounts per day."""
        denom = self.n_accounts * self.n_days
        return (self.alerts / denom * 1000) if denom else 0.0

    def row(self):
        p, pl, ph = self.precision
        r, rl, rh = self.recall
        return (f"{self.label:<30} {self.alerts:>8,} {p:7.1%} ({pl:.1%}-{ph:.1%})"
                f" {self.lift:7.1f}x {r:7.1%} ({rl:.1%}-{rh:.1%}) {self.budget:9.1f}")


HEADER = (f"{'':<30} {'alerts':>8} {'precision':>22} {'lift':>8}"
          f" {'recall':>22} {'per 1k/day':>10}")


def score(panel, flags, label):
    """Score a 0/1 flag per transaction. Returns (transaction, account-day)."""
    tp = sum(1 for f, y in zip(flags, panel.is_fraud) if f and y)
    alerts = sum(flags)
    txn = Score(label, "transaction", tp, alerts, panel.n_fraud, len(panel),
                panel.n_accounts, panel.n_days)

    alerted_days, fraud_days, observed_days = set(), set(), set()
    for f, y, a, d in zip(flags, panel.is_fraud, panel.acct, panel.day):
        key = a * 100_000 + d
        observed_days.add(key)
        if f:
            alerted_days.add(key)
        if y:
            fraud_days.add(key)

    ad = Score(label, "account-day", len(alerted_days & fraud_days),
               len(alerted_days), len(fraud_days), len(observed_days),
               panel.n_accounts, panel.n_days)
    return txn, ad


def table(scores, title):
    print(f"\n{title}")
    print(HEADER)
    print("-" * len(HEADER))
    for s in scores:
        print(s.row())


def as_dict(s):
    p, pl, ph = s.precision
    r, rl, rh = s.recall
    return {
        "label": s.label, "unit": s.unit,
        "alerts": s.alerts, "tp": s.tp, "fp": s.fp,
        "positives": s.positives, "n": s.n,
        "base_rate": round(s.base_rate, 6),
        "precision": round(p, 6), "precision_lo": round(pl, 6), "precision_hi": round(ph, 6),
        "lift": round(s.lift, 3),
        "recall": round(r, 6), "recall_lo": round(rl, 6), "recall_hi": round(rh, 6),
        "alerts_per_1k_accounts_per_day": round(s.budget, 2),
    }
