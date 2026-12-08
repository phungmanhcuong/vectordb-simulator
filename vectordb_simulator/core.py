"""The in-memory vector store shared by every front (Qdrant, Chroma).

A collection holds points. A point has an id, one vector per named space, and a payload (a JSON object). Vectors are
kept as float32, as the real engines keep them. Search is exact by default: every point is scored and the best k are
returned, which is what the real engines return for collections small enough to be scanned in full. An HNSW graph
(`hnsw.py`) can be switched on per space for larger data; its answers are checked against the exact ones in the tests.

The core knows nothing about any wire format: the fronts turn their requests into these calls, their filter languages
into a predicate `where(point) -> bool`, and the raw measures below into the score or distance they report.
"""
from __future__ import annotations

import math
import struct
from array import array
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .hnsw import HNSW

METRICS = ("cosine", "dot", "euclid", "manhattan")

_sumprod = getattr(math, "sumprod", None)          # Python 3.12+: one C loop, exact accumulation order


def f32(x: float) -> float:
    """The nearest float32 value, as a Python float."""
    return struct.unpack("f", struct.pack("f", x))[0]


def short32(x: float) -> float:
    """The float32 nearest to x, as the shortest decimal that reads back to it (what Rust prints for an f32)."""
    v = f32(x)
    if not math.isfinite(v) or not v:          # NaN, infinities and zeros print as they are
        return v
    for p in range(1, 10):
        s = float(f"{v:.{p}g}")
        if f32(s) == v:
            return s
    return v


def dot(a, b) -> float:
    if _sumprod is not None:
        return _sumprod(a, b)
    return sum(x * y for x, y in zip(a, b))


def l2sq(a, b) -> float:
    s = 0.0
    for x, y in zip(a, b):
        d = x - y
        s += d * d
    return s


def l1(a, b) -> float:
    s = 0.0
    for x, y in zip(a, b):
        s += abs(x - y)
    return s


def norm(a) -> float:
    return math.sqrt(dot(a, a))


def normalized(values) -> array:
    """The vector divided by its length, stored as float32; the zero vector stays as it is."""
    n = norm(values)
    if not n:
        return array("f", values)
    return array("f", (v / n for v in values))


def measure(metric: str, a, b) -> float:
    """The raw measure of two vectors: cosine similarity (vectors already normalised when the space normalises),
    dot product, euclidean distance (not squared) or manhattan distance."""
    if metric == "cosine":
        return dot(a, b)
    if metric == "dot":
        return dot(a, b)
    if metric == "euclid":
        return math.sqrt(l2sq(a, b))
    if metric == "manhattan":
        return l1(a, b)
    raise ValueError(f"unknown metric {metric!r}")


def higher_is_better(metric: str) -> bool:
    return metric in ("cosine", "dot")


class CoreError(Exception):
    """A request the core refuses. Fronts turn it into their own error text and status."""


class NotFound(CoreError):
    pass


class AlreadyExists(CoreError):
    pass


class BadVector(CoreError):
    def __init__(self, message: str, *, space: str = "", expected: int | None = None, got: int | None = None):
        super().__init__(message)
        self.space, self.expected, self.got = space, expected, got


@dataclass
class Space:
    """One named vector space of a collection. `normalize` stores cosine vectors at unit length (Qdrant does;
    Chroma and pgvector keep the vector as given and divide at query time)."""
    dim: int
    metric: str = "cosine"
    normalize: bool = True
    index: str = "exact"                # "exact" or "hnsw"
    m: int = 16
    ef_construct: int = 100
    ef: int = 128
    seed: int = 42
    _graph: HNSW | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.metric not in METRICS:
            raise CoreError(f"unknown metric {self.metric!r}")
        if not isinstance(self.dim, int) or isinstance(self.dim, bool) or self.dim < 1:
            raise CoreError(f"bad dimension {self.dim!r}")

    def prepare(self, values) -> array:
        """The stored form of a vector: float32, unit length for a normalising cosine space."""
        if self.metric == "cosine" and self.normalize:
            return normalized(values)
        return array("f", values)

    def score(self, stored, query) -> float:
        """The raw measure between a stored vector and a prepared query."""
        if self.metric == "cosine" and not self.normalize:
            na, nb = norm(stored), norm(query)
            return 0.0 if not na or not nb else dot(stored, query) / (na * nb)
        return measure(self.metric, stored, query)

    def graph_distance(self, a, b) -> float:
        """Lower is nearer: the order HNSW works in."""
        s = self.score(a, b)
        return -s if higher_is_better(self.metric) else s


@dataclass
class Point:
    id: Any
    vectors: dict          # space name -> array('f')
    payload: dict
    seq: int = 0           # insertion number: the tie-break of last resort


@dataclass
class Hit:
    point: Point
    score: float           # the raw measure (see `measure`)


class Collection:
    def __init__(self, name: str, spaces: dict[str, Space], **config):
        if not spaces:
            raise CoreError("a collection needs at least one vector space")
        self.name, self.spaces, self.config = name, dict(spaces), config
        self.points: dict[Any, Point] = {}
        self._seq = 0
        for space in self.spaces.values():
            if space.index == "hnsw":
                space._graph = HNSW(space.graph_distance, m=space.m, ef_construct=space.ef_construct, seed=space.seed)

    # ---- writing -------------------------------------------------------------------------------------------------
    def check_vector(self, space_name: str, values) -> list:
        space = self.spaces.get(space_name)
        if space is None:
            raise BadVector(f"no vector space {space_name!r}", space=space_name)
        if not isinstance(values, (list, tuple, array)) or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise BadVector("a vector is a list of numbers", space=space_name)
        if len(values) != space.dim:
            raise BadVector(f"expected dim: {space.dim}, got {len(values)}", space=space_name,
                            expected=space.dim, got=len(values))
        if any(math.isnan(v) or math.isinf(v) for v in values):
            raise BadVector("vector values must be finite", space=space_name)
        return [float(v) for v in values]

    def upsert(self, items: Iterable[tuple[Any, dict, dict | None]], *, merge_vectors: bool = False) -> list[Point]:
        """Insert or replace points. Each item is (id, {space: vector}, payload). Every vector is checked before
        anything is written, so a failing batch changes nothing."""
        staged = []
        for pid, vectors, payload in items:
            checked = {name: self.check_vector(name, v) for name, v in (vectors or {}).items()}
            staged.append((pid, checked, payload))
        out = []
        for pid, checked, payload in staged:
            old = self.points.get(pid)
            vectors = dict(old.vectors) if (old is not None and merge_vectors) else {}
            vectors.update({name: self.spaces[name].prepare(v) for name, v in checked.items()})
            if old is not None:
                self._unindex(old)
            self._seq += 1
            point = Point(pid, vectors, _copy(payload) if payload is not None else {}, self._seq if old is None
                          else old.seq)
            self.points[pid] = point
            self._index(point)
            out.append(point)
        return out

    def delete(self, ids: Iterable[Any]) -> int:
        n = 0
        for pid in ids:
            point = self.points.pop(pid, None)
            if point is not None:
                self._unindex(point)
                n += 1
        return n

    def set_payload(self, pid, payload: dict, *, replace: bool = False, key: str | None = None) -> None:
        point = self.points[pid]
        if replace:
            point.payload = _copy(payload)
        elif key:
            target = point.payload.setdefault(key, {})
            if not isinstance(target, dict):
                point.payload[key] = target = {}
            target.update(_copy(payload))
        else:
            point.payload.update(_copy(payload))

    def delete_payload_keys(self, pid, keys: Iterable[str]) -> None:
        point = self.points[pid]
        for k in keys:
            point.payload.pop(k, None)

    def _index(self, point: Point) -> None:
        for name, space in self.spaces.items():
            if space._graph is not None and name in point.vectors:
                space._graph.add(point.id, point.vectors[name])

    def _unindex(self, point: Point) -> None:
        for name, space in self.spaces.items():
            if space._graph is not None and name in point.vectors:
                space._graph.remove(point.id)

    # ---- reading -------------------------------------------------------------------------------------------------
    def get(self, pid):
        return self.points.get(pid)

    def count(self, where: Callable[[Point], bool] | None = None) -> int:
        if where is None:
            return len(self.points)
        return sum(1 for p in self.points.values() if where(p))

    def scan(self, where: Callable[[Point], bool] | None = None, key: Callable[[Point], Any] | None = None) -> list:
        """Every matching point, in `key` order (insertion order without one)."""
        found = [p for p in self.points.values() if where is None or where(p)]
        if key is not None:
            found.sort(key=key)
        return found

    def search(self, query, *, space: str = "", k: int = 10, offset: int = 0,
               where: Callable[[Point], bool] | None = None, exact: bool | None = None,
               tie: Callable[[Point], Any] | None = None, threshold: float | None = None) -> list[Hit]:
        """The k best points (after `offset`) for the query vector, best first. Ties keep `tie` order (insertion
        order without one). `threshold` drops hits worse than it."""
        if space not in self.spaces:
            raise BadVector(f"no vector space {space!r}", space=space)
        sp = self.spaces[space]
        q = sp.prepare(self.check_vector(space, query))
        want = k + offset
        if want <= 0:
            return []
        better = higher_is_better(sp.metric)
        if sp._graph is not None and not exact:
            ids = sp._graph.search(q, want, ef=max(sp.ef, want),
                                   accept=None if where is None else (lambda pid: where(self.points[pid])))
            candidates = [self.points[pid] for pid in ids]
        else:
            candidates = [p for p in self.points.values() if space in p.vectors and (where is None or where(p))]
        hits = [Hit(p, sp.score(p.vectors[space], q)) for p in candidates]
        if threshold is not None:
            hits = [h for h in hits if (h.score >= threshold if better else h.score <= threshold)]
        tie = tie or (lambda p: p.seq)
        hits.sort(key=lambda h: (-h.score if better else h.score, tie(h.point)))
        return hits[offset:want]


class Store:
    """Collections by name."""

    def __init__(self):
        self.collections: dict[str, Collection] = {}

    def create(self, name: str, spaces: dict[str, Space], **config) -> Collection:
        if name in self.collections:
            raise AlreadyExists(name)
        c = self.collections[name] = Collection(name, spaces, **config)
        return c

    def get(self, name: str) -> Collection:
        c = self.collections.get(name)
        if c is None:
            raise NotFound(name)
        return c

    def drop(self, name: str) -> bool:
        return self.collections.pop(name, None) is not None


def _copy(value):
    """A deep copy of a JSON value (payloads must not change when the caller's dict does)."""
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy(v) for v in value]
    return value
