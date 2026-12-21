"""The rules engine.

Reads rules.toml, evaluates each rule against the computed features, and
returns one flag array per rule plus the combined set. Deliberately small:
the engine is a comparison and an AND with a warm-up gate, and anything
cleverer would make the rules harder to read than the config file that
declares them.
"""

import tomllib
from array import array
from dataclasses import dataclass

import features
from config import ROOT

OPS = {
    ">": lambda v, t: v > t,
    ">=": lambda v, t: v >= t,
    "==": lambda v, t: v == t,
}


@dataclass
class Rule:
    id: str
    description: str
    rationale: str
    feature: str
    op: str
    threshold: float
    warmup: int

    def __str__(self):
        return f"{self.feature} {self.op} {self.threshold:g}"


def load(path=None):
    path = path or ROOT / "rules.toml"
    doc = tomllib.loads(path.read_text())
    rules = []
    for r in doc["rule"]:
        if r["feature"] not in features.NAMES:
            raise SystemExit(f"rule {r['id']}: unknown feature {r['feature']!r}")
        if r["op"] not in OPS:
            raise SystemExit(f"rule {r['id']}: unknown operator {r['op']!r}")
        rules.append(Rule(
            id=r["id"], description=r["description"],
            rationale=" ".join(r["rationale"].split()),
            feature=r["feature"], op=r["op"],
            threshold=float(r["threshold"]), warmup=int(r.get("warmup", 0)),
        ))
    ids = [r.id for r in rules]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate rule ids in rules.toml")
    return rules


def evaluate_rule(rule, feats, n):
    """Flags for one rule: the comparison, gated by the warm-up."""
    values = feats[rule.feature]
    prior = feats["prior_count"]
    test = OPS[rule.op]
    threshold = rule.threshold
    warmup = rule.warmup
    flags = array("b", bytes(n))
    for i in range(n):
        if prior[i] >= warmup and test(values[i], threshold):
            flags[i] = 1
    return flags


def evaluate_all(rules, feats, n):
    """Per-rule flags and the union. A transaction alerts if any rule fires."""
    per_rule = {r.id: evaluate_rule(r, feats, n) for r in rules}
    combined = array("b", bytes(n))
    for flags in per_rule.values():
        for i in range(n):
            if flags[i]:
                combined[i] = 1
    return per_rule, combined
