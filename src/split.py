"""The train/holdout boundary, and the guard that keeps it.

The dataset runs 2023-01-01 to 2024-12-31. The first eighteen months are the
training period; the final six months are the holdout and are opened once.

The guard is deliberately crude: holdout_where() refuses to return a SQL
clause unless the module asking for it is on a short allow-list. It cannot stop
a determined caller, and is not meant to -- it is there so that reading the
holdout is always a visible, deliberate act rather than something that happens
by accident while iterating on a rule.
"""

import inspect
from pathlib import Path

TRAIN_END = "2024-06-30"      # inclusive
HOLDOUT_START = "2024-07-01"

# describe.py may count holdout rows and compute its base rate -- that is the
# power check that justifies the split, and it is declared in
# docs/PRIOR-KNOWLEDGE.md. It may not score anything.
_MAY_READ_HOLDOUT = {"describe", "evaluate_holdout"}


def train_where(alias="txn"):
    return f"{alias}.trans_date <= '{TRAIN_END}'"


def holdout_where(alias="txn"):
    caller = Path(inspect.stack()[1].filename).stem
    if caller not in _MAY_READ_HOLDOUT:
        raise RuntimeError(
            f"{caller}.py asked for holdout rows. The holdout is opened once, by "
            f"evaluate_holdout.py, against artefacts frozen beforehand. If this "
            f"call is intentional, add the module to _MAY_READ_HOLDOUT in split.py "
            f"-- in a commit, so the decision is on the record."
        )
    return f"{alias}.trans_date >= '{HOLDOUT_START}'"


def period_where(period, alias="txn"):
    if period == "train":
        return train_where(alias)
    if period == "holdout":
        # Re-dispatch so the stack frame the guard inspects is the real caller's.
        caller = Path(inspect.stack()[1].filename).stem
        if caller not in _MAY_READ_HOLDOUT:
            raise RuntimeError(
                f"{caller}.py asked for holdout rows via period_where(). "
                f"See the note in split.py."
            )
        return f"{alias}.trans_date >= '{HOLDOUT_START}'"
    if period == "all":
        return "1 = 1"
    raise ValueError(f"unknown period {period!r}")
