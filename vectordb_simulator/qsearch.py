"""Vector kinds and scoring of Qdrant's search and query API (formulas fitted to recordings of Qdrant 1.18-1.20).

Kinds: dense (one vector, kept in the core), multi (rows compared by max-sim) and sparse (indices and values).
Scores: every scorer gives (internal, shown): internal is higher-is-better (a distance is negated), shown is what
Qdrant prints. Recommend, discover and context use these formulas, which reproduce every recorded score:
  sigma(x) = 0.5 * (x / (1 + |x|) + 1)
  best_score:  sigma(best positive) if it beats the best negative, else -sigma(best negative)
  sum_scores:  sum(positives) - sum(negatives)
  average_vector: a search with 2 * mean(positives) - mean(negatives)
  discover: rank + sigma(target), rank = sum over pairs of sign(positive - negative)
  context: sum over pairs of min(positive - negative - EPSILON, 0) (cosine compared as (1 + cos) / 2)
  rrf: sum of 1 / (rank + 2) with ranks from 0; dbsf: each list scaled by mean +- 3 sample deviations (0.5 when flat)
"""
from __future__ import annotations

import math
import struct
from array import array

from .core import dot, f32, higher_is_better, l1, l2sq, norm

EPSILON = 1.1920929e-07          # f32::EPSILON


class Sparse:
    __slots__ = ("indices", "values")

    def __init__(self, indices, values):
        pairs = sorted(zip(indices, values))
        self.indices = [i for i, _ in pairs]
        self.values = [f32(float(v)) for _, v in pairs]

    def as_dict(self):
        return {"indices": list(self.indices), "values": list(self.values)}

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
    n = norm(v)
    return list(v) if n == 0 else [x / n for x in v]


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
        got = self.score(stored, example, stats)
        return got[0] if got is not None else 0.0

    def context_similarity(self, stored, example, stats=None) -> float:
        s = self.similarity(stored, example, stats)
        return (1 + s) / 2 if self.metric == "cosine" and self.kind == "dense" else s


class SparseStats:
    """Document frequencies for the idf modifier. Deleted points keep counting (recorded: Qdrant updates these
    statistics only when segments are rebuilt)."""

    def __init__(self):
        self.docs: dict = {}
        self.df: dict = {}

    def add(self, name: str, vec: Sparse):
        self.docs[name] = self.docs.get(name, 0) + 1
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
