"""Chroma's where and where_document filters (recorded on Chroma 1.3-1.5).

where: {"key": value} is $eq; {"key": {"$eq|$ne|$gt|$gte|$lt|$lte|$in|$nin": ...}}; {"$and": [...]}, {"$or": [...]}.
One key per object at the top level (two keys: "Invalid where clause"). A record without the key matches $ne and
$nin and nothing else. Booleans are not numbers.
where_document: {"$contains"|"$not_contains"|"$regex"|"$not_regex": str}, $and/$or; case-sensitive.
"""
from __future__ import annotations

import re
from typing import Any, Callable


class WhereError(Exception):
    pass


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _eq(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _num(a) and _num(b):
        return a == b
    return type(a) is type(b) and a == b


def _cmp(op: str, have, want) -> bool:
    if not (_num(have) and _num(want)):
        return False
    return {"$gt": have > want, "$gte": have >= want, "$lt": have < want, "$lte": have <= want}[op]


def compile_where(w: Any, version: tuple = (1, 5)) -> Callable[[dict], bool]:
    if not w:
        return lambda md: True
    if not isinstance(w, dict) or len(w) != 1:
        raise _invalid()
    (key, cond), = w.items()
    if key in ("$and", "$or"):
        parts = [compile_where(x, version) for x in cond]
        return (lambda md: all(p(md) for p in parts)) if key == "$and" else (lambda md: any(p(md) for p in parts))
    if not isinstance(cond, dict):
        cond = {"$eq": cond}
    if len(cond) != 1:
        raise _invalid()
    (op, val), = cond.items()
    if op in ("$contains", "$not_contains") and version < (1, 5) and not isinstance(val, str):
        raise _invalid()

    def pred(md: dict) -> bool:
        if key not in md or md[key] is None:
            return op in ("$ne", "$nin", "$not_contains")
        have = md[key]
        if op == "$eq":
            return _eq(have, val)
        if op == "$ne":
            return not _eq(have, val)
        if op == "$in":
            return any(_eq(have, x) for x in val)
        if op == "$nin":
            return not any(_eq(have, x) for x in val)
        if op in ("$gt", "$gte", "$lt", "$lte"):
            return _cmp(op, have, val)
        if op in ("$contains", "$not_contains"):            # membership in an array value (1.5)
            hit = isinstance(have, list) and any(_eq(x, val) for x in have)
            return hit if op == "$contains" else not hit
        raise _invalid()
    return pred


def compile_document(w: Any) -> Callable[[Any], bool]:
    if not w:
        return lambda doc: True
    if not isinstance(w, dict) or len(w) != 1:
        raise _invalid()
    (op, val), = w.items()
    if op in ("$and", "$or"):
        parts = [compile_document(x) for x in val]
        return (lambda d: all(p(d) for p in parts)) if op == "$and" else (lambda d: any(p(d) for p in parts))
    if op == "$contains":
        return lambda d: isinstance(d, str) and val in d
    if op == "$not_contains":
        return lambda d: not (isinstance(d, str) and val in d)
    if op == "$regex":
        rx = re.compile(val)
        return lambda d: isinstance(d, str) and rx.search(d) is not None
    if op == "$not_regex":
        rx = re.compile(val)
        return lambda d: not (isinstance(d, str) and rx.search(d) is not None)
    raise _invalid()


def _invalid():
    from .chroma import invalid
    return invalid("Invalid where clause")
