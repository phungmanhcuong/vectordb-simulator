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
    """a is the stored value, b the operand: an integer value meets a float operand cut to int (recorded)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int) and isinstance(b, float):
        return a == int(b)
    if _num(a) and _num(b):
        return a == b
    return type(a) is type(b) and a == b


def _kind(v) -> str:
    return "bool" if isinstance(v, bool) else type(v).__name__


def _cmp(op: str, have, want) -> bool:
    if not (_num(have) and _num(want)):
        return False
    if isinstance(have, int) and isinstance(want, float):
        want = int(want)                               # recorded: an integer value is compared with the bound cut to int
    return {"$gt": have > want, "$gte": have >= want, "$lt": have < want, "$lte": have <= want}[op]


def compile_where(w: Any, version: tuple = (1, 5)) -> Callable[[dict], bool]:
    if w is None:
        return lambda md: True
    if not w:
        raise _invalid()
    if not isinstance(w, dict) or len(w) != 1:
        raise _invalid()
    (key, cond), = w.items()
    if key.startswith("$") and key not in ("$and", "$or"):
        raise _invalid()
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
    if op in ("$contains", "$not_contains") and not (isinstance(val, (str, bool)) or _num(val)):
        raise _invalid()                               # 1.5: the operand is one scalar, never a list (recorded)
    if op in ("$in", "$nin") and (not isinstance(val, list) or not val or len({_kind(x) for x in val}) > 1):
        raise _invalid()
    if op in ("$gt", "$gte", "$lt", "$lte") and not _num(val):
        raise _invalid()
    if op in ("$eq", "$ne") and not (isinstance(val, (str, bool)) or _num(val)):
        raise _invalid()
    if op not in ("$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin", "$contains", "$not_contains"):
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
        if op in ("$contains", "$not_contains"):            # membership in an array value (1.5), type-strict
            hit = isinstance(have, list) and any(type(x) is type(val) and x == val for x in have)
            return hit if op == "$contains" else not hit
        raise _invalid()
    return pred


def compile_document(w: Any) -> Callable[[Any], bool]:
    if w is None:
        return lambda doc: True
    if not isinstance(w, dict) or len(w) != 1:
        raise _invalid_document()
    (op, val), = w.items()
    if op in ("$contains", "$not_contains", "$regex", "$not_regex") and not isinstance(val, str):
        raise _invalid_document()
    if op in ("$and", "$or"):
        if not isinstance(val, list):
            raise _invalid_document()
        parts = [compile_document(x) for x in val]          # an empty $or matches nothing, an empty $and everything
        return (lambda d: all(p(d) for p in parts)) if op == "$and" else (lambda d: any(p(d) for p in parts))
    if op == "$contains":
        return lambda d: isinstance(d, str) and val in d
    if op == "$not_contains":
        return lambda d: not (isinstance(d, str) and val in d)
    if op in ("$regex", "$not_regex"):
        rx = _compile(val)
    if op == "$regex":
        return lambda d: isinstance(d, str) and rx.search(d) is not None
    if op == "$not_regex":
        return lambda d: not (isinstance(d, str) and rx.search(d) is not None)
    raise _invalid_document()


def _invalid():
    from .chroma import invalid
    return invalid("Invalid where clause")


def _invalid_document():
    from .chroma import invalid
    return invalid("Invalid where document clause")


def _compile(pattern: str):
    """Python's regex, with the error Chroma's Rust regex crate gives for a pattern it cannot read."""
    from .chroma import invalid
    m = re.search(r"\\[1-9]", pattern)
    if m:                                              # the Rust regex crate has no backreferences
        raise invalid(f"Regex syntax errror: regex parse error:\n    {pattern}\n    {' ' * m.start()}^^\n"
                      "error: backreferences are not supported")
    m = re.search(r"\(\?<?[=!]", pattern)
    if m:
        width = 4 if pattern[m.start() + 2] == "<" else 3
        raise invalid(f"Regex syntax errror: regex parse error:\n    {pattern}\n    {' ' * m.start()}{'^' * width}\n"
                      "error: look-around, including look-ahead and look-behind, is not supported")
    try:
        return re.compile(pattern)
    except re.error as e:
        from .chroma import invalid
        what = {"unterminated character set": "unclosed character class", "missing ), unterminated subpattern":
                "unclosed group", "nothing to repeat": "repetition operator missing expression"}
        msg = next((v for k, v in what.items() if str(e.msg).startswith(k)), str(e.msg))
        pos = e.pos or 0
        raise invalid(f"Regex syntax errror: regex parse error:\n    {pattern}\n    {' ' * pos}^\nerror: {msg}") from None
