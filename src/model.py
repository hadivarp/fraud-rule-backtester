"""Logistic regression, standard library only.

Mini-batch gradient descent on the log-loss, with features standardised by
their training mean and standard deviation. No regularisation beyond a small
ridge term, because with six features and 1.2 million rows the fit is not
short of data.

Everything needed to score a transaction later -- the standardisation
constants and the weights -- travels together in the saved model, so applying
it to the holdout cannot accidentally restandardise against holdout
statistics.
"""

import json
import math
import random


class Standardiser:
    def __init__(self, means, sds):
        self.means = means
        self.sds = sds

    @classmethod
    def fit(cls, columns):
        means, sds = [], []
        for col in columns:
            n = len(col)
            m = sum(col) / n
            var = sum((x - m) ** 2 for x in col) / max(n - 1, 1)
            means.append(m)
            sds.append(math.sqrt(var) if var > 1e-12 else 1.0)
        return cls(means, sds)

    def row(self, values):
        return [(v - m) / s for v, m, s in zip(values, self.means, self.sds)]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def fit(columns, labels, epochs=8, batch=2048, lr=0.3, ridge=1e-6, seed=7):
    """Return (weights, bias, standardiser). Columns are parallel sequences."""
    std = Standardiser.fit(columns)
    n = len(labels)
    d = len(columns)
    w = [0.0] * d
    b = 0.0

    # Class weighting: fraud is 0.5% of rows, and without it the fit spends
    # all its effort being right about the 99.5%. The weight is the inverse
    # base rate, which is the usual choice and is not tuned.
    pos = sum(labels)
    w_pos = (n - pos) / pos if pos else 1.0

    rng = random.Random(seed)
    order = list(range(n))
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            gw = [0.0] * d
            gb = 0.0
            total = 0.0
            for i in idx:
                x = std.row([col[i] for col in columns])
                y = labels[i]
                weight = w_pos if y else 1.0
                p = sigmoid(sum(wj * xj for wj, xj in zip(w, x)) + b)
                err = (p - y) * weight
                for j in range(d):
                    gw[j] += err * x[j]
                gb += err
                total += weight
            if total == 0:
                continue
            for j in range(d):
                w[j] -= lr * (gw[j] / total + ridge * w[j])
            b -= lr * (gb / total)
    return w, b, std


def scores(columns, w, b, std):
    """Linear scores. Monotonic in probability, so thresholding either is the
    same thing -- the linear form avoids a million exp() calls."""
    out = []
    means, sds = std.means, std.sds
    for i in range(len(columns[0])):
        z = b
        for j, col in enumerate(columns):
            z += w[j] * (col[i] - means[j]) / sds[j]
        out.append(z)
    return out


def digest(payload):
    """A fingerprint over the model's content alone.

    Deliberately excludes the fit timestamp. A digest that changes on every
    re-run of identical code verifies nothing, which is a mistake worth not
    repeating.
    """
    import hashlib
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()
