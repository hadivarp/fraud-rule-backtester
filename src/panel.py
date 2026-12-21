"""The transaction panel, loaded once into compact arrays.

Every script in this project makes several passes over 1.7 million rows while
sweeping thresholds. Re-querying SQLite for each pass costs more than the
analysis does, so the columns the rules need are loaded once into `array`
buffers: roughly 50 MB for the whole panel, and rows stay in a fixed order so
an index means the same row everywhere.

Rows are ordered by (account, timestamp). Every per-account history feature
built in later evenings depends on that order, so it is asserted, not assumed.
"""

import math
import sqlite3
from array import array

import config
import split


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(a))


class Panel:
    """Parallel arrays, one entry per transaction, ordered by (account, ts)."""

    __slots__ = ("acct", "ts", "day", "hour", "amt", "cat", "is_fraud",
                 "dist_km", "categories", "accounts", "n_days", "period",
                 "date_min", "date_max")

    def __len__(self):
        return len(self.amt)

    @property
    def n_accounts(self):
        return len(self.accounts)

    @property
    def n_fraud(self):
        return sum(self.is_fraud)

    @property
    def base_rate(self):
        return self.n_fraud / len(self) if len(self) else 0.0

    def account_days(self):
        """(account index, day index) for every transaction, as a packed int."""
        return [a * 100_000 + d for a, d in zip(self.acct, self.day)]

    def fraud_account_days(self):
        return {a * 100_000 + d
                for a, d, f in zip(self.acct, self.day, self.is_fraud) if f}

    def subset(self, mask):
        """A new Panel holding only the rows where mask is true.

        Used to score one period of a panel that was loaded whole. Features
        must be computed over the full series so that a card's history
        carries across the train/holdout boundary -- on 1 July a production
        system knows what that card did in January -- but only the rows of
        the period under test may be scored.
        """
        q = Panel()
        q.period = self.period
        keep = [i for i, m in enumerate(mask) if m]
        q.acct = array("i", (self.acct[i] for i in keep))
        q.ts = array("q", (self.ts[i] for i in keep))
        q.day = array("i", (self.day[i] for i in keep))
        q.hour = array("B", (self.hour[i] for i in keep))
        q.amt = array("d", (self.amt[i] for i in keep))
        q.cat = array("B", (self.cat[i] for i in keep))
        q.is_fraud = array("B", (self.is_fraud[i] for i in keep))
        q.dist_km = array("f", (self.dist_km[i] for i in keep))
        q.categories = self.categories
        q.accounts = {a: self.accounts[a] for a in set(q.acct)}
        q.n_days = (max(q.day) - min(q.day) + 1) if keep else 0
        q.date_min, q.date_max = self.date_min, self.date_max
        return q, keep

    def summary(self):
        return (f"{len(self):,} transactions, {self.n_accounts:,} accounts, "
                f"{self.date_min} to {self.date_max} ({self.n_days} days), "
                f"{self.n_fraud:,} fraudulent ({self.base_rate:.3%})")


def load(period="train", where=None, eligible_only=True):
    """Load a period of the panel. `where` overrides the period clause.

    `eligible_only` drops the accounts that have no legitimate transactions at
    all -- a generator artefact documented in ingest.eligibility(). Pass False
    to reproduce the robustness check that keeps them.
    """
    con = sqlite3.connect(config.DB_PATH)
    con.execute("PRAGMA query_only = ON")
    clause = where if where is not None else split.period_where(period, "txn")
    if eligible_only:
        clause += (" AND txn.cc_num IN (SELECT cc_num FROM account"
                   " WHERE eligible = 1)")

    homes = {cc: (lat, lon) for cc, lat, lon in
             con.execute("SELECT cc_num, home_lat, home_long FROM account")}

    p = Panel()
    p.period = period
    p.acct = array("i")
    p.ts = array("q")
    p.day = array("i")
    p.hour = array("B")
    p.amt = array("d")
    p.cat = array("B")
    p.is_fraud = array("B")
    p.dist_km = array("f")

    acct_ix, cat_ix = {}, {}
    day0 = None
    date_min = date_max = None

    rows = con.execute(
        f"SELECT cc_num, ts, trans_date, hour, category, amt, merch_lat,"
        f" merch_long, is_fraud FROM txn WHERE {clause} ORDER BY cc_num, ts"
    )
    prev_key = None
    for cc, ts, date, hour, cat, amt, mlat, mlon, fraud in rows:
        a = acct_ix.setdefault(cc, len(acct_ix))
        c = cat_ix.setdefault(cat, len(cat_ix))
        d = _day_number(date)
        if day0 is None or d < day0:
            day0 = d
        date_min = date if date_min is None or date < date_min else date_min
        date_max = date if date_max is None or date > date_max else date_max

        key = (a, ts)
        if prev_key is not None and key < prev_key:
            raise AssertionError("panel rows are not ordered by (account, ts)")
        prev_key = key

        hlat, hlon = homes[cc]
        p.acct.append(a)
        p.ts.append(ts)
        p.day.append(d)
        p.hour.append(hour)
        p.amt.append(amt)
        p.cat.append(c)
        p.is_fraud.append(1 if fraud else 0)
        p.dist_km.append(haversine_km(hlat, hlon, mlat, mlon))
    con.close()

    p.day = array("i", (d - day0 for d in p.day))
    p.accounts = {v: k for k, v in acct_ix.items()}
    p.categories = {v: k for k, v in cat_ix.items()}
    p.date_min, p.date_max = date_min, date_max
    p.n_days = (max(p.day) - min(p.day) + 1) if len(p.day) else 0
    return p


def _day_number(date):
    y, m, d = int(date[:4]), int(date[5:7]), int(date[8:10])
    # days since 1970-01-01, via the civil-from-days algorithm run backwards
    y -= m <= 2
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468
