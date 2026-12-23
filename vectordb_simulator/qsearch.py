"""Vector kinds and scoring of Qdrant's search and query API (formulas fitted to recordings of Qdrant 1.18-1.20).

Kinds: dense (one vector, kept in the core), multi (rows compared by max-sim) and sparse (indices and values).
Scores: every scorer gives (internal, shown): internal is higher-is-better (a distance is negated), shown is what
Qdrant prints. Recommend, discover and context use these formulas, which reproduce every recorded score:
  sigma(x) = 0.5 * (x / (1 + |x|) + 1)
  best_score:  sigma(best positive) if it beats the best negative, else -sigma(best negative)
  sum_scores:  sum(positives) - sum(negatives)
  average_vector: a search with 2 * mean(positives) - mean(negatives)
  discover: rank + sigma(target), rank = sum over pairs of sign(positive - negative)
  context: sum over pairs of x / (1 + |x|) for x = positive - negative - EPSILON when x < 0 (else 0)
  similarities in these formulas are Qdrant's internal scores: a Euclid distance counts as minus its square
  rrf: sum of 1 / (rank + 2) with ranks from 0; dbsf: each list scaled by mean +- 3 sample deviations (0.5 when flat)
"""
from __future__ import annotations

import math
import struct
from array import array

from .core import dot, f32, higher_is_better, l1, l2sq, norm, short32

EPSILON = 1.1920929e-07          # f32::EPSILON


class Sparse:
    __slots__ = ("indices", "values")

    def __init__(self, indices, values):
        pairs = sorted(zip(indices, values))
        self.indices = [i for i, _ in pairs]
        self.values = [f32(float(v)) for _, v in pairs]

    def as_dict(self):
        return {"indices": list(self.indices), "values": [short32(v) for v in self.values]}

    def get(self) -> dict:
        return dict(zip(self.indices, self.values))


def to_datatype(values, datatype):
    """A dense vector as the datatype stores it: float16 rounds to half precision; uint8 truncates and saturates."""
    if datatype == "float16":
        out = []
        for v in values:
            try:
                out.append(struct.unpack("e", struct.pack("e", v))[0])
            except OverflowError:
                out.append(math.inf if v > 0 else -math.inf)
        return out
    if datatype == "uint8":
        return [float(min(255, max(0, int(v)))) for v in values]
    return list(values)


def sigma(x: float) -> float:
    return 0.5 * (x / (1 + abs(x)) + 1)


def unit(v) -> list:
    """The vector at length one, in float32 as Qdrant computes it. Below 16 numbers every step is known (recorded: 48 of 48
    vectors to the last digit); longer ones go through the CPU's vector instructions, whose last digit depends on the CPU."""
    if len(v) >= 16:
        n = f32(norm(v))
        return list(v) if n == 0 else [x * f32(1 / n) for x in v]
    v, total = [f32(x) for x in v], 0.0
    for x in v:
        total = f32(total + f32(x * x))
    n = f32(math.sqrt(total))
    return v if n == 0 else [x / n for x in v]


class Space:
    """What the query side needs to know about one vector name of a collection."""

    def __init__(self, name: str, kind: str, metric: str = "dot", size: int = 0, normalize: bool = True,
                 datatype: str | None = None, idf: bool = False):
        self.name, self.kind, self.metric, self.size = name, kind, metric, size
        self.normalize, self.datatype, self.idf = normalize, datatype, idf

    # ---- preparing vectors -----------------------------------------------------------------------------------
    def prepare_row(self, values) -> array:
        values = to_datatype([float(v) for v in values], self.datatype)
        if self.metric == "cosine" and self.normalize:
            values = unit(values)
        return array("f", values)

    def stored_multi(self, rows) -> list:
        return [self.prepare_row(r) for r in rows]

    # ---- similarity ------------------------------------------------------------------------------------------
    def raw(self, a, b) -> float:
        """The measure Qdrant shows for two prepared dense rows."""
        if self.metric == "cosine":
            if self.normalize:
                return dot(a, b)
            na, nb = norm(a), norm(b)
            return 0.0 if na == 0 or nb == 0 else dot(a, b) / (na * nb)
        if self.metric == "dot":
            return dot(a, b)
        if self.metric == "euclid":
            return math.sqrt(l2sq(a, b))
        return l1(a, b)

    def internal(self, shown: float) -> float:
        return shown if higher_is_better(self.metric) or self.kind == "sparse" else -shown

    def score(self, stored, query, stats=None):
        """(internal, shown) for a stored vector and a prepared query, or None when they share nothing (sparse)."""
        if self.kind == "sparse":
            q = query.get()
            hits = [(i, v) for i, v in zip(stored.indices, stored.values) if i in q]
            if not hits:
                return None
            s = sum(q[i] * v * (stats.idf(self.name, i) if self.idf and stats else 1.0) for i, v in hits)
            return s, s
        if self.kind == "multi":
            rows = query if query and isinstance(query[0], (array, list)) else [query]
            s = 0.0
            for q in rows:
                s += max(self.internal(self.raw(d, q)) for d in stored)
            return s, s if higher_is_better(self.metric) else -s
        shown = self.raw(stored, query)
        return self.internal(shown), shown

    def similarity(self, stored, example, stats=None) -> float:
        """The internal score Qdrant compares examples with (Euclid: minus the squared distance)."""
        if self.kind == "dense" and self.metric == "euclid":
            return -l2sq(stored, example)
        got = self.score(stored, example, stats)
        return got[0] if got is not None else 0.0


class SparseStats:
    """Document frequencies for the idf modifier. Deleted points keep counting (recorded: Qdrant updates these
    statistics only when segments are rebuilt)."""

    def __init__(self):
        self.docs: dict = {}
        self.df: dict = {}
        self.indexed = 0             # sparse vectors with at least one index ever stored (deletes do not lower it)

    def add(self, name: str, vec: Sparse):
        if not vec.indices:                            # recorded: an empty sparse vector is not a document
            return
        self.docs[name] = self.docs.get(name, 0) + 1
        self.indexed += 1
        d = self.df.setdefault(name, {})
        for i in vec.indices:
            d[i] = d.get(i, 0) + 1

    def idf(self, name: str, index: int) -> float:
        n = self.docs.get(name, 0)
        df = self.df.get(name, {}).get(index, 0)
        return math.log((n - df + 0.5) / (df + 0.5) + 1)


def rrf(lists: list) -> dict:
    out: dict = {}
    for ranked in lists:
        for rank, (pid, _) in enumerate(ranked):
            out[pid] = out.get(pid, 0.0) + 1.0 / (rank + 2)
    return out


def dbsf(lists: list) -> dict:
    out: dict = {}
    for ranked in lists:
        scores = [s for _, s in ranked]
        if not scores:
            continue
        mean = sum(scores) / len(scores)
        sd = math.sqrt(sum((s - mean) ** 2 for s in scores) / (len(scores) - 1)) if len(scores) > 1 else 0.0
        for pid, s in ranked:
            v = 0.5 if sd == 0 else (s - (mean - 3 * sd)) / (6 * sd)
            out[pid] = out.get(pid, 0.0) + v
    return out


def rrf_k(lists: list, k: int, weights=None) -> dict:
    """1 / (k - 1 + (rank + 1) / weight) per list (ranks from 0), summed; with weight 1 that is 1 / (k + rank)."""
    out: dict = {}
    for n, ranked in enumerate(lists):
        w = float(weights[n]) if weights else 1.0
        for rank, (pid, _) in enumerate(ranked):
            out[pid] = out.get(pid, 0.0) + 1.0 / (k - 1 + (rank + 1) / w)
    return out


OPERATIONS = ("sum", "mult", "neg", "abs", "div", "sqrt", "pow", "exp", "log10", "ln", "geo_distance", "datetime", "datetime_key",
              "lin_decay", "exp_decay", "gauss_decay")
CONDITIONS = ("key", "is_empty", "is_null", "has_id", "has_vector", "nested", "must", "should", "must_not", "min_should")


def formula_ok(e, version: tuple = (1, 20)) -> bool:
    """Whether Qdrant's parser reads this as an expression."""
    if isinstance(e, bool) or e is None:
        return False
    if isinstance(e, list):
        return len(e) == 1 and formula_ok(e[0], version)
    if not isinstance(e, dict):
        return True
    lists = ("sum", "mult") + (("max", "min") if version >= (1, 19) else ())       # max and min: from 1.19 (recorded)
    for kind in lists:
        if kind in e:
            return isinstance(e[kind], list) and all(formula_ok(x, version) for x in e[kind])
    for kind in ("neg", "abs", "sqrt", "exp", "log10", "ln"):
        if kind in e:
            return formula_ok(e[kind], version)
    return any(k in e for k in OPERATIONS + CONDITIONS)


def check_formula(e):
    """The checks Qdrant makes before running a formula."""
    if isinstance(e, dict):
        for kind in ("lin_decay", "exp_decay", "gauss_decay"):
            if kind in e:
                scale = (e[kind] or {}).get("scale")
                if scale is not None and scale <= 0:
                    shown = str(int(scale)) if scale == int(scale) else str(scale)
                    raise FormulaError(f"Validation failed: Decay scale should be non-zero positive, got {shown}.")
        for kind in ("max", "min"):
            if e.get(kind) == []:
                raise FormulaError(f"Validation failed: `{kind}` needs at least one operand")
        for v in e.values():
            check_formula(v)
    elif isinstance(e, list):
        for v in e:
            check_formula(v)


class FormulaError(Exception):
    pass


def check_numbers(expr, defaults: dict, values_of):
    """Raise for the first number variable that has no number in the payload or the defaults."""
    def names(e):
        if isinstance(e, str) and not e.startswith("$score"):
            yield e
        elif isinstance(e, list):
            for x in e:
                yield from names(x)
        elif isinstance(e, dict) and not ("key" in e or "datetime_key" in e or "geo_distance" in e or "datetime" in e):
            for x in e.values():
                yield from names(x)
    for var in names(expr):
        vals = values_of(var)
        v = vals[0] if vals else defaults.get(var)
        if v is None:
            why = "No value found in a payload nor defaults"
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            why = "Value is not a number"
        else:
            continue
        raise FormulaError(f"Expected number value for {var} in the payload and/or in the formula defaults. "
                           f"Error: {why}")


def formula(expr, scores: list, payload: dict, defaults: dict, matches, values_of, parse_datetime) -> float:
    """Qdrant's formula query, evaluated for one point. `matches(condition)` tells whether a filter condition holds;
    `values_of(key)` gives the payload values at a key."""
    def num(key):
        vals = values_of(key)
        v = vals[0] if vals else defaults.get(key)
        if v is None:
            why = "No value found in a payload nor defaults"
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            why = "Value is not a number"
        else:
            return float(v)
        raise FormulaError(f"Expected number value for {key} in the payload and/or in the formula defaults. "
                           f"Error: {why}")

    def ev(e):
        if isinstance(e, bool):
            return 1.0 if e else 0.0
        if isinstance(e, (int, float)):
            return float(e)
        if isinstance(e, str):
            if e == "$score" or e.startswith("$score["):
                n = 0 if e == "$score" else int(e[7:-1])
                got = scores[n] if n < len(scores) else None
                if got is None:
                    got = defaults.get(e, defaults.get("$score") if n == 0 else None)
                return float(got or 0.0)
            return num(e)
        if isinstance(e, list) and len(e) == 1:           # recorded: read as {"neg": ...}
            return -ev(e[0])
        if not isinstance(e, dict):
            raise FormulaError("bad expression")
        if "max" in e:
            return max(ev(x) for x in e["max"])
        if "min" in e:
            return min(ev(x) for x in e["min"])
        if "sum" in e:
            return sum(ev(x) for x in e["sum"])
        if "mult" in e:
            out = 1.0
            for x in e["mult"]:
                out *= ev(x)
            return out
        if "neg" in e:
            return -ev(e["neg"])
        if "abs" in e:
            return abs(ev(e["abs"]))
        if "div" in e:
            d = e["div"]
            right = ev(d["right"])
            if right == 0:
                return float(d.get("by_zero_default", 0.0)) if d.get("by_zero_default") is not None else math.inf
            return ev(d["left"]) / right
        if "pow" in e:
            return ev(e["pow"]["base"]) ** ev(e["pow"]["exponent"])
        if "sqrt" in e:
            return math.sqrt(ev(e["sqrt"]))
        if "log10" in e:
            return math.log10(ev(e["log10"]))
        if "ln" in e:
            return math.log(ev(e["ln"]))
        if "exp" in e:
            return math.exp(ev(e["exp"]))
        if "datetime" in e:
            return parse_datetime(e["datetime"]) / 1_000_000
        if "datetime_key" in e:
            vals = values_of(e["datetime_key"]) or ([defaults[e["datetime_key"]]] if e["datetime_key"] in defaults
                                                    else [])
            us = parse_datetime(vals[0]) if vals else None
            if us is None:
                raise FormulaError(f"Expected datetime value for {e['datetime_key']} in the payload and/or in the "
                                   "formula defaults. Error: No value found in a payload nor defaults")
            return us / 1_000_000
        for kind in ("lin_decay", "exp_decay", "gauss_decay"):
            if kind in e:
                d = e[kind]
                x = ev(d["x"])
                target = ev(d.get("target", 0.0)) if d.get("target") is not None else 0.0
                scale = float(d.get("scale", 1.0) or 1.0)
                mid = float(d.get("midpoint", 0.5) or 0.5)
                dist = abs(x - target)
                if kind == "lin_decay":
                    return max(0.0, -(1 - mid) / scale * dist + 1)
                if kind == "exp_decay":
                    return math.exp(math.log(mid) / scale * dist)
                return math.exp(math.log(mid) / (scale * scale) * dist * dist)
        if "geo_distance" in e:
            g = e["geo_distance"]
            vals = values_of(g["to"]) or ([defaults[g["to"]]] if g["to"] in defaults else [])
            p = vals[0] if vals else None
            if not isinstance(p, dict):
                raise FormulaError(f"Expected geo point for {g['to']}")
            o = g["origin"]
            r = 6371008.8
            p1, p2 = math.radians(o["lat"]), math.radians(p["lat"])
            dp, dl = p2 - p1, math.radians(p["lon"] - o["lon"])
            a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
            return 2 * r * math.asin(min(1.0, math.sqrt(a)))
        return 1.0 if matches(e) else 0.0

    return ev(expr)
