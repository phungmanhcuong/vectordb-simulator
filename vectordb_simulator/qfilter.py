"""Qdrant's filter language and payload paths, compiled into predicates over core points.

A key is a path: "city", "country.name", "countries[].cities[].name", "tags[0]". Arrays on the way are walked through
(each element is tried), so "a.b" also reaches into an array of objects under "a". The values a condition sees are the
leaves found, with arrays at the end flattened one level.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable

_MISSING = object()


def _steps(key: str) -> list:
    out = []
    for part in key.split("."):
        m = re.fullmatch(r"([^\[\]]*)((?:\[\d*\])*)", part)
        name, idx = (m.group(1), m.group(2)) if m else (part, "")
        if name:
            out.append(("key", name))
        for i in re.findall(r"\[(\d*)\]", idx):
            out.append(("all", None) if i == "" else ("at", int(i)))
    return out


def raw_values(payload: dict, key: str) -> list:
    """The values at the path (before flattening the last array); [] when the path is missing."""
    found = [payload]
    for kind, arg in _steps(key):
        nxt = []
        for v in found:
            if kind == "key":
                items = v if isinstance(v, list) else [v]
                for it in items:
                    if isinstance(it, dict) and arg in it:
                        nxt.append(it[arg])
            elif kind == "all":
                if isinstance(v, list):
                    nxt.extend(v)
            elif kind == "at":
                if isinstance(v, list) and 0 <= arg < len(v):
                    nxt.append(v[arg])
        found = nxt
    return found


def values(payload: dict, key: str) -> list:
    """The leaf values at the path: arrays at the end flattened, nulls dropped."""
    out = []
    for v in raw_values(payload, key):
        if isinstance(v, list):
            out.extend(x for x in v if x is not None)
        elif v is not None:
            out.append(v)
    return out


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)) and not (isinstance(v, float) and math.isnan(v))


def _same(a, b) -> bool:
    """Match by value: strings with strings, integers with integers, booleans with booleans."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if _is_int(a) and _is_int(b):
        return a == b
    return False


def _match(cond: dict, vals: list) -> bool:
    if "value" in cond:
        return any(_same(v, cond["value"]) for v in vals)
    if "any" in cond:
        return any(_same(v, x) for v in vals for x in cond["any"])
    if "except" in cond:
        ex = cond["except"]
        return bool(vals) and not any(_same(v, x) for v in vals for x in ex)
    if "text" in cond:
        return any(isinstance(v, str) and cond["text"] in v for v in vals)
    raise NotImplementedError(f"match {list(cond)}")


def _range(cond: dict, vals: list) -> bool:
    def ok(v):
        if not _is_num(v):
            return False
        for op, test in (("gt", lambda a, b: a > b), ("gte", lambda a, b: a >= b), ("lt", lambda a, b: a < b),
                         ("lte", lambda a, b: a <= b)):
            bound = cond.get(op)
            if bound is not None and not test(v, bound):
                return False
        return True
    return any(ok(v) for v in vals)


def _haversine(lat1, lon1, lat2, lon2) -> float:
    r = 6371088.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _geo_points(vals: list) -> list:
    return [v for v in vals if isinstance(v, dict) and _is_num(v.get("lat")) and _is_num(v.get("lon"))]


def _field(cond: dict, payload: dict) -> bool:
    key = cond["key"]
    vals = values(payload, key)
    if "match" in cond:
        return _match(cond["match"], vals)
    if "range" in cond:
        return _range(cond["range"], vals)
    if "values_count" in cond:
        n = sum(len(v) if isinstance(v, list) else (0 if v is None else 1) for v in raw_values(payload, key))
        return _range(cond["values_count"], [n])
    if "geo_radius" in cond:
        g = cond["geo_radius"]
        c = g["center"]
        return any(_haversine(c["lat"], c["lon"], p["lat"], p["lon"]) < g["radius"] for p in _geo_points(vals))
    if "geo_bounding_box" in cond:
        b = cond["geo_bounding_box"]
        tl, br = b["top_left"], b["bottom_right"]
        return any(br["lat"] <= p["lat"] <= tl["lat"] and tl["lon"] <= p["lon"] <= br["lon"] for p in _geo_points(vals))
    if "is_empty" in cond or "is_null" in cond:
        raise NotImplementedError("is_empty / is_null take their own form")
    raise NotImplementedError(f"field condition {sorted(cond)}")


def _condition(cond: dict) -> Callable:
    if "key" in cond:
        return lambda p: _field(cond, p.payload)
    if "is_empty" in cond:
        key = cond["is_empty"]["key"]
        return lambda p: not values(p.payload, key)
    if "is_null" in cond:
        key = cond["is_null"]["key"]
        return lambda p: any(v is None for v in raw_values(p.payload, key))
    if "has_id" in cond:
        from .qdrant import parse_id
        ids = {parse_id(i) for i in cond["has_id"]}
        return lambda p: p.id in ids
    if "has_vector" in cond:
        name = cond["has_vector"]
        return lambda p: name in p.vectors
    if "nested" in cond:
        n = cond["nested"]
        inner = compile_filter(n["filter"])
        key = n["key"]

        class _P:
            def __init__(self, point, payload):
                self.id, self.vectors, self.payload = point.id, point.vectors, payload

        def nested(p):
            items = []
            for v in raw_values(p.payload, key):
                items.extend(v if isinstance(v, list) else [v])
            return any(inner(_P(p, it)) for it in items if isinstance(it, dict))
        return nested
    if any(k in cond for k in ("must", "should", "must_not", "min_should")):
        return compile_filter(cond)
    raise NotImplementedError(f"condition {sorted(cond)}")


def _many(x) -> list:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def compile_filter(f: Any) -> Callable:
    if not f:
        return lambda p: True
    must = [_condition(c) for c in _many(f.get("must"))]
    should = [_condition(c) for c in _many(f.get("should"))]
    must_not = [_condition(c) for c in _many(f.get("must_not"))]
    ms = f.get("min_should")
    min_should = ([_condition(c) for c in _many(ms.get("conditions"))], ms.get("min_count", 1)) if ms else None

    def pred(p) -> bool:
        if not all(c(p) for c in must):
            return False
        if should and not any(c(p) for c in should):
            return False
        if any(c(p) for c in must_not):
            return False
        if min_should and sum(1 for c in min_should[0] if c(p)) < min_should[1]:
            return False
        return True
    return pred


# ---- payload selection and edits -----------------------------------------------------------------------------
def select_payload(payload: dict, spec):
    """The payload as `with_payload` asks for it, or None when it is not to be shown."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return payload
    if isinstance(spec, list):
        return _include(payload, spec)
    if isinstance(spec, dict):
        if "include" in spec:
            return _include(payload, _many(spec["include"]))
        if "exclude" in spec:
            out = {k: v for k, v in payload.items()}
            for key in _many(spec["exclude"]):
                delete_key(out, key, copy=True)
            return out
    return payload


def _include(payload: dict, keys: list) -> dict:
    out: dict = {}
    for key in keys:
        parts = key.split(".")
        src, dst = payload, out
        for i, part in enumerate(parts):
            if not isinstance(src, dict) or part not in src:
                break
            if i == len(parts) - 1:
                dst[part] = src[part]
            else:
                src = src[part]
                dst = dst.setdefault(part, {})
    return out


def delete_key(payload: dict, key: str, copy: bool = False) -> None:
    parts = key.split(".")
    node = payload
    for part in parts[:-1]:
        if not isinstance(node, dict) or not isinstance(node.get(part), dict):
            return
        if copy:
            node[part] = dict(node[part])
        node = node[part]
    if isinstance(node, dict):
        node.pop(parts[-1], None)
