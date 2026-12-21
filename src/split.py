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

# Modules that only pass a request along. The guard looks past them to find
# the script that actually wanted the rows, so that routing a read through
# panel.load() is not a way around it.
_PLUMBING = {"split", "panel"}


def _caller():
    for frame in inspect.stack()[1:]:
        name = Path(frame.filename).stem
        if name not in _PLUMBING:
            return name
    return "unknown"


def train_where(alias="txn"):
    return f"{alias}.trans_date <= '{TRAIN_END}'"


def holdout_where(alias="txn"):
    caller = _caller()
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
        caller = _caller()
        if caller not in _MAY_READ_HOLDOUT:
            raise RuntimeError(
                f"{caller}.py asked for holdout rows via period_where(). "
                f"See the note in split.py."
            )
        return f"{alias}.trans_date >= '{HOLDOUT_START}'"
    if period == "all":
        # "all" includes the holdout, so it is guarded exactly like "holdout".
        # evaluate_holdout.py needs it: features must be computed over the
        # whole series for a card's history to carry across the boundary.
        caller = _caller()
        if caller not in _MAY_READ_HOLDOUT:
            raise RuntimeError(
                f"{caller}.py asked for the whole series, which contains the "
                f"holdout. See the note in split.py."
            )
        return "1 = 1"
    raise ValueError(f"unknown period {period!r}")
