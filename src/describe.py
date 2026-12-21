"""Class balance, the shape of the fraud, and the power check on the split.

This is the one script other than evaluate_holdout.py permitted to touch
holdout rows, and it is permitted to do exactly one thing with them: count
them. Row counts, account counts and the overall base rate are what justify
the split -- a holdout too small to produce usable intervals is a design fault
worth finding on evening one rather than evening four. No rule, feature,
threshold or model is evaluated here.

That permission is declared in split.py and recorded in
docs/PRIOR-KNOWLEDGE.md.
"""

import json
import sqlite3

import config
import split
from stats import wilson


# Every figure below the "Dataset as generated" block is computed on the study
# population: the accounts that have at least one legitimate transaction. See
# ingest.eligibility() for why the others are excluded.
ELIGIBLE = "cc_num IN (SELECT cc_num FROM account WHERE eligible = 1)"


def q(con, sql, *args):
    return con.execute(sql, args).fetchall()


def main():
    con = sqlite3.connect(config.DB_PATH)
    con.execute("PRAGMA query_only = ON")
    out = {}

    n, accts, lo, hi, fraud = q(con,
        "SELECT count(*), count(DISTINCT cc_num), min(trans_date),"
        " max(trans_date), sum(is_fraud) FROM txn")[0]
    fraud_accts = q(con, "SELECT count(DISTINCT cc_num) FROM txn WHERE is_fraud=1")[0][0]

    print("Dataset as generated")
    print(f"  {n:,} transactions on {accts:,} accounts, {lo} to {hi}")
    print(f"  {fraud:,} fraudulent transactions, base rate {fraud/n:.3%}")
    print(f"  {fraud_accts:,} of {accts:,} accounts compromised ({fraud_accts/accts:.1%})")
    out["as_generated"] = {"rows": n, "accounts": accts, "date_min": lo, "date_max": hi,
                           "fraud_rows": fraud, "base_rate": round(fraud/n, 6),
                           "accounts_with_fraud": fraud_accts}

    # ---- the exclusion ------------------------------------------------------
    ex_accts, ex_rows = q(con,
        "SELECT count(*), coalesce(sum(fraud_txns),0) FROM account WHERE eligible=0")[0]
    en, eaccts, efraud = q(con,
        f"SELECT count(*), count(DISTINCT cc_num), sum(is_fraud) FROM txn"
        f" WHERE {ELIGIBLE}")[0]
    print("\nExcluded from the study")
    print(f"  {ex_accts} accounts ({ex_accts/accts:.1%}) have no legitimate transactions")
    print(f"  at all -- every row on them is fraud ({ex_rows:,} rows). Four generator")
    print("  profiles set avg_transactions_per_day.min to 0 and draw the multiplier")
    print("  once for the whole period, so a zero means the customer never shops,")
    print("  while the fraud burst is generated from a separate profile regardless.")
    print("  Keeping them would let 'this card has no history' separate the classes")
    print("  perfectly, which measures a config value, not a fraud pattern.")
    print(f"\nStudy population")
    print(f"  {en:,} transactions on {eaccts:,} accounts,"
          f" {efraud:,} fraudulent, base rate {efraud/en:.3%}")
    out["excluded"] = {"accounts": ex_accts, "fraud_rows": ex_rows}
    out["study"] = {"rows": en, "accounts": eaccts, "fraud_rows": efraud,
                    "base_rate": round(efraud/en, 6)}

    # ---- how fraud is shaped -------------------------------------------------
    bursts = q(con,
        f"SELECT cc_num, count(DISTINCT trans_date) AS days, count(*) AS rows_"
        f" FROM txn WHERE is_fraud=1 AND {ELIGIBLE} GROUP BY cc_num")
    days_per = sorted(b[1] for b in bursts)
    rows_per = sorted(b[2] for b in bursts)
    fraud_days = q(con,
        f"SELECT count(*) FROM (SELECT cc_num, trans_date FROM txn WHERE is_fraud=1"
        f" AND {ELIGIBLE} GROUP BY cc_num, trans_date)")[0][0]
    print("\nShape of the fraud")
    print(f"  {fraud_days:,} compromised account-days in total")
    print(f"  per compromised account: median {days_per[len(days_per)//2]} day(s),"
          f" max {days_per[-1]}")
    print(f"  per compromised account: median {rows_per[len(rows_per)//2]} fraudulent"
          f" transactions, max {rows_per[-1]}")
    print("  fraud arrives as a burst on one card-day, so account-day is the unit")
    print("  that matches how this data is built.")
    out["fraud_shape"] = {"fraud_account_days": fraud_days,
                          "median_fraud_days_per_account": days_per[len(days_per)//2],
                          "max_fraud_days_per_account": days_per[-1],
                          "median_fraud_rows_per_account": rows_per[len(rows_per)//2]}

    # ---- drift ---------------------------------------------------------------
    print("\nBase rate by month")
    print(f"  {'month':<9}{'transactions':>14}{'fraud':>8}{'rate':>9}")
    months = []
    for month, txns, fr in q(con,
            f"SELECT substr(trans_date,1,7), count(*), sum(is_fraud) FROM txn"
            f" WHERE {ELIGIBLE} GROUP BY 1 ORDER BY 1"):
        print(f"  {month:<9}{txns:>14,}{fr:>8,}{fr/txns:>9.3%}")
        months.append({"month": month, "rows": txns, "fraud": fr,
                       "rate": round(fr/txns, 6)})
    out["by_month"] = months
    dec = [m for m in months if m["month"].endswith("-12")]
    rest = [m for m in months if not m["month"].endswith("-12")]
    dec_rate = sum(m["fraud"] for m in dec) / sum(m["rows"] for m in dec)
    rest_rate = sum(m["fraud"] for m in rest) / sum(m["rows"] for m in rest)
    dec_vol = sum(m["rows"] for m in dec) / len(dec)
    rest_vol = sum(m["rows"] for m in rest) / len(rest)
    print(f"\n  Month to month the rate is noisy rather than trending. The systematic"
          f"\n  component is December: {dec_vol:,.0f} transactions in an average December"
          f"\n  against {rest_vol:,.0f} in other months, and a base rate of {dec_rate:.3%}"
          f" against {rest_rate:.3%}.")
    print("  The generator weights legitimate December volume at 200 against January's")
    print("  75, while placing each compromise uniformly at random in time -- so the")
    print("  December dip is rising legitimate volume, not improving fraud behaviour.")
    print("  That is why every precision figure here is published next to its lift.")
    out["december_effect"] = {"december_rate": round(dec_rate, 6),
                              "other_months_rate": round(rest_rate, 6),
                              "december_rows_per_month": round(dec_vol),
                              "other_rows_per_month": round(rest_vol)}

    # ---- the power check on the split ---------------------------------------
    print(f"\nSplit: train through {split.TRAIN_END}, holdout from {split.HOLDOUT_START}")
    print(f"  {'period':<9}{'transactions':>14}{'accounts':>10}{'days':>7}"
          f"{'fraud':>8}{'rate':>9}{'fraud acct-days':>17}")
    periods = {}
    for name, clause in (("train", split.train_where()),
                         ("holdout", split.holdout_where())):
        rows_, accts_, days_, fr_ = q(con,
            f"SELECT count(*), count(DISTINCT cc_num),"
            f" count(DISTINCT trans_date), sum(is_fraud) FROM txn"
            f" WHERE {clause} AND {ELIGIBLE}")[0]
        fd_ = q(con,
            f"SELECT count(*) FROM (SELECT cc_num, trans_date FROM txn"
            f" WHERE is_fraud=1 AND {clause} AND {ELIGIBLE}"
            f" GROUP BY cc_num, trans_date)")[0][0]
        print(f"  {name:<9}{rows_:>14,}{accts_:>10,}{days_:>7,}{fr_:>8,}"
              f"{fr_/rows_:>9.3%}{fd_:>17,}")
        periods[name] = {"rows": rows_, "accounts": accts_, "days": days_,
                         "fraud_rows": fr_, "base_rate": round(fr_/rows_, 6),
                         "fraud_account_days": fd_}
    out["periods"] = periods
    tb, hb = periods["train"]["base_rate"], periods["holdout"]["base_rate"]
    print(f"\n  The base rate falls from {tb:.3%} in training to {hb:.3%} in the holdout,")
    print(f"  a relative drop of {(tb-hb)/tb:.0%}. A rule whose precision falls by about")
    print("  that much on the holdout has not got worse; its lift is unchanged. Both")
    print("  numbers are published side by side for exactly this reason.")

    # Width of a 95% interval on a recall of 0.5 at the holdout's positive count,
    # which is the question "is the holdout big enough to resolve anything?".
    for unit, pos in (("transaction", periods["holdout"]["fraud_rows"]),
                      ("account-day", periods["holdout"]["fraud_account_days"])):
        _, lo_, hi_ = wilson(pos // 2, pos)
        print(f"  holdout recall of 50% at {unit} level would carry a 95% interval of"
              f" {lo_:.1%}-{hi_:.1%} ({hi_-lo_:.1%} wide)")
        out.setdefault("power", {})[unit] = {
            "positives": pos, "ci_at_recall_50": [round(lo_, 4), round(hi_, 4)]}

    path = config.DATA / "describe.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path.relative_to(config.ROOT)}")
    con.close()


if __name__ == "__main__":
    main()
