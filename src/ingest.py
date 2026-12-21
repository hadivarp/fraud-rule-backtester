"""Load the generated CSVs into SQLite.

The generator writes one wide file per customer profile per chunk, repeating
the cardholder's name, address, job and SSN on every row. None of that is used
by any rule, so it is dropped here rather than carried through the study: the
account table keeps the one cardholder attribute the rules need (home
location), and the transaction table keeps the rest.
"""

import csv
import json
import sqlite3
import sys
from collections import Counter

import config
import split

SCHEMA = """
DROP TABLE IF EXISTS txn;
DROP TABLE IF EXISTS account;

CREATE TABLE account (
    cc_num     TEXT PRIMARY KEY,
    home_lat   REAL NOT NULL,
    home_long  REAL NOT NULL,
    city_pop   INTEGER NOT NULL,
    state      TEXT NOT NULL,
    profile    TEXT NOT NULL,
    -- counts over the TRAINING period only: eligibility is decided there and
    -- applied unchanged to the holdout.
    legit_txns INTEGER NOT NULL DEFAULT 0,
    fraud_txns INTEGER NOT NULL DEFAULT 0,
    -- the same counts over the whole series, kept only so the two can be
    -- compared; nothing decides anything on them.
    legit_txns_all INTEGER NOT NULL DEFAULT 0,
    fraud_txns_all INTEGER NOT NULL DEFAULT 0,
    -- 0 for accounts with no legitimate transactions in training; see the
    -- note in eligibility() below and docs/LIMITATIONS.md.
    eligible   INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE txn (
    trans_num  TEXT NOT NULL,
    cc_num     TEXT NOT NULL,
    ts         INTEGER NOT NULL,
    trans_date TEXT NOT NULL,
    hour       INTEGER NOT NULL,
    category   TEXT NOT NULL,
    amt        REAL NOT NULL,
    merchant   TEXT NOT NULL,
    merch_lat  REAL NOT NULL,
    merch_long REAL NOT NULL,
    is_fraud   INTEGER NOT NULL
);
"""

INDEXES = """
CREATE INDEX txn_cc_ts    ON txn (cc_num, ts);
CREATE INDEX txn_date     ON txn (trans_date);
CREATE INDEX txn_category ON txn (category);
"""

BATCH = 20_000


def rows():
    """Stream every transaction row, yielding (account_tuple, txn_tuple)."""
    files = sorted(config.RAW.glob("*.csv"))
    if not files:
        raise SystemExit("no CSVs in data/raw -- run `make data` first")
    for path in files:
        if path.name == "customers.csv":
            continue
        with path.open(newline="") as fh:
            for r in csv.DictReader(fh, delimiter="|"):
                if "is_fraud" not in r:
                    break  # header-only chunk file
                yield (
                    (r["cc_num"], float(r["lat"]), float(r["long"]),
                     int(r["city_pop"]), r["state"], r["profile"]),
                    (r["trans_num"], r["cc_num"], int(r["unix_time"]),
                     r["trans_date"], int(r["trans_time"][:2]), r["category"],
                     float(r["amt"]), r["merchant"], float(r["merch_lat"]),
                     float(r["merch_long"]), int(r["is_fraud"])),
                )


def eligibility(con):
    """Mark accounts that have no legitimate transactions at all.

    Four of the generator's profiles set `avg_transactions_per_day.min` to 0,
    and the per-customer multiplier is drawn once for the entire period:

        num_trans = (end - start).days * np.random.randint(min, max + 1)

    When that draw returns 0 the customer gets zero legitimate transactions
    across the whole two years -- but still receives a fraud burst, because
    fraud is generated from a separate profile whose minimum is 2. The result
    is an account whose every transaction is fraudulent.

    The count matches the arithmetic exactly: every profile with min = 1
    produces none of these, and every profile with min = 0 produces them at
    the predicted rate. The population is sharply bimodal -- an account has
    either no legitimate transactions or several hundred, never a handful.

    These accounts are excluded from the study because they hand every
    history-based rule a signal that cannot exist in reality: a card with no
    genuine use, ever. "This customer has no prior history" would separate the
    classes perfectly, and would be measuring a config value rather than a
    fraud pattern. The rows stay in the database so the exclusion can be
    reversed in one line for the robustness check.

    The decision is made on **training rows only** and the resulting flag is
    applied unchanged to the holdout. An account's eligibility must not depend
    on anything it does after the split date, or the exclusion itself becomes a
    way of looking at the holdout. The whole-series counts are stored next to
    the training counts purely so the two can be compared, and the comparison
    is printed: if the generator's mechanism is what it appears to be, an
    account with no legitimate transactions in training has none anywhere, and
    the two sets agree exactly.
    """
    con.execute("""
        UPDATE account SET
            legit_txns = coalesce((SELECT sum(1 - t.is_fraud) FROM txn t
                                   WHERE t.cc_num = account.cc_num
                                     AND t.trans_date <= ?), 0),
            fraud_txns = coalesce((SELECT sum(t.is_fraud) FROM txn t
                                   WHERE t.cc_num = account.cc_num
                                     AND t.trans_date <= ?), 0),
            legit_txns_all = coalesce((SELECT sum(1 - t.is_fraud) FROM txn t
                                       WHERE t.cc_num = account.cc_num), 0),
            fraud_txns_all = coalesce((SELECT sum(t.is_fraud) FROM txn t
                                       WHERE t.cc_num = account.cc_num), 0)
    """, (split.TRAIN_END, split.TRAIN_END))
    con.execute("UPDATE account SET eligible = (legit_txns > 0)")

    # Would deciding on the whole series have given a different answer?
    disagree = con.execute(
        "SELECT count(*) FROM account WHERE (legit_txns > 0) != (legit_txns_all > 0)"
    ).fetchone()[0]
    print(f"eligibility decided on training rows through {split.TRAIN_END};"
          f" {disagree} account(s) would differ if decided on the whole series")

    excluded, in_train, overall = con.execute(
        "SELECT count(*), coalesce(sum(fraud_txns), 0),"
        " coalesce(sum(fraud_txns_all), 0) FROM account WHERE eligible = 0"
    ).fetchone()
    total = con.execute("SELECT count(*) FROM account").fetchone()[0]
    if excluded:
        print(f"excluded {excluded} of {total} accounts ({excluded/total:.1%}) with no"
              f" legitimate transactions in training, carrying {overall:,} fraudulent"
              f" rows overall ({in_train:,} of them in training)")
        for profile, n in con.execute(
                "SELECT profile, count(*) FROM account WHERE eligible = 0"
                " GROUP BY 1 ORDER BY 2 DESC"):
            print(f"    {profile[:-5]:<32} {n}")


def main():
    config.DB_PATH.unlink(missing_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.executescript(SCHEMA)

    accounts = {}
    batch = []
    n = 0
    for account, txn in rows():
        accounts.setdefault(account[0], account)
        batch.append(txn)
        if len(batch) >= BATCH:
            con.executemany("INSERT INTO txn VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
            n += len(batch)
            batch.clear()
            print(f"\r  {n:,} rows", end="", file=sys.stderr, flush=True)
    if batch:
        con.executemany("INSERT INTO txn VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
        n += len(batch)
    print(f"\r  {n:,} rows", file=sys.stderr)

    con.executemany("INSERT INTO account (cc_num, home_lat, home_long, city_pop,"
                    " state, profile) VALUES (?,?,?,?,?,?)", accounts.values())
    con.executescript(INDEXES)
    eligibility(con)
    con.commit()

    # The generator names transactions with a random md5 and does not check for
    # collisions. Count them rather than assume there are none.
    dupes = con.execute(
        "SELECT count(*) FROM (SELECT trans_num FROM txn"
        " GROUP BY trans_num HAVING count(*) > 1)"
    ).fetchone()[0]

    lo, hi, fraud = con.execute(
        "SELECT min(trans_date), max(trans_date), sum(is_fraud) FROM txn"
    ).fetchone()
    cards = con.execute("SELECT count(*) FROM account").fetchone()[0]
    fraud_cards = con.execute(
        "SELECT count(DISTINCT cc_num) FROM txn WHERE is_fraud = 1"
    ).fetchone()[0]

    print(f"{n:,} transactions, {cards:,} accounts, {lo} to {hi}")
    print(f"{fraud:,} fraudulent rows ({fraud / n:.3%}) on {fraud_cards:,} accounts"
          f" ({fraud_cards / cards:.1%})")
    if dupes:
        print(f"note: {dupes:,} transaction ids occur more than once")

    el_n, el_fraud, el_cards = con.execute(
        "SELECT count(*), sum(t.is_fraud), count(DISTINCT t.cc_num) FROM txn t"
        " JOIN account a ON a.cc_num = t.cc_num WHERE a.eligible = 1"
    ).fetchone()
    print(f"study population: {el_n:,} transactions on {el_cards:,} accounts,"
          f" {el_fraud:,} fraudulent ({el_fraud / el_n:.3%})")

    manifest = json.loads(config.MANIFEST_PATH.read_text())
    manifest.update({
        "rows": n, "accounts": cards, "date_min": lo, "date_max": hi,
        "fraud_rows": fraud, "fraud_rate": round(fraud / n, 6),
        "accounts_with_fraud": fraud_cards,
        "duplicate_trans_num": dupes,
        "eligible_rows": el_n, "eligible_accounts": el_cards,
        "eligible_fraud_rows": el_fraud,
        "eligible_base_rate": round(el_fraud / el_n, 6),
        "excluded_accounts_no_legit_txns": cards - el_cards,
        "db_bytes": config.DB_PATH.stat().st_size,
    })
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    con.close()


if __name__ == "__main__":
    main()
