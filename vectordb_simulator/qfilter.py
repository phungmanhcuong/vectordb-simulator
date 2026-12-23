"""Qdrant's filter language and payload paths, compiled into predicates over core points.

Key paths (as recorded on real Qdrant 1.18-1.20): "a.b" walks objects only; arrays are entered only with "[]"
("a[].b") or an index ("a[0]"). The values a condition sees are the leaves found, an array at the end giving its
elements. Filters are checked the way Qdrant reads them: a condition that does not parse is a format error reported at
the end of the "filter" value; a filter that parses but breaks a rule is a validation error (422) with its path.
"""
from __future__ import annotations

import datetime
import math
import re
import unicodedata
import uuid
from typing import Any, Callable

from .stem import stem


class FilterError(Exception):
    """kind: "format" (400, the caller adds the position) or "validation" (422, `path` is inside the filter)."""

    def __init__(self, kind: str, message: str, path: str = ""):
        super().__init__(message)
        self.kind, self.message, self.path = kind, message, path


# ---- paths ---------------------------------------------------------------------------------------------------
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
    """The values at the path before an array at the end is opened; [] when the path is missing."""
    found = [payload]
    for kind, arg in _steps(key):
        nxt = []
        for v in found:
            if kind == "key":
                if isinstance(v, dict) and arg in v:
                    nxt.append(v[arg])
            elif kind == "all":
                if isinstance(v, list):
                    nxt.extend(v)
            elif isinstance(v, list) and 0 <= arg < len(v):
                nxt.append(v[arg])
        found = nxt
    return found


def values(payload: dict, key: str) -> list:
    """The leaf values at the path: an array at the end gives its elements; nulls are dropped."""
    out = []
    for v in raw_values(payload, key):
        if isinstance(v, list):
            out.extend(x for x in v if x is not None)
        elif v is not None:
            out.append(v)
    return out


# ---- datetimes -----------------------------------------------------------------------------------------------
_DT = re.compile(r"(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?)?"
                 r"\s*(Z|z|[+-]\d{2}:?\d{2})?")


def parse_datetime(text: str) -> int | None:
    """Microseconds since the epoch for the RFC 3339 forms Qdrant reads (a date alone is midnight UTC; no zone is
    UTC), or None."""
    if not isinstance(text, str):
        return None
    m = _DT.fullmatch(text.strip())
    if not m:
        return None
    y, mo, d, h, mi, s, frac, zone = m.groups()
    try:
        base = datetime.datetime(int(y), int(mo), int(d), int(h or 0), int(mi or 0), int(s or 0),
                                 tzinfo=datetime.timezone.utc)
    except ValueError:
        return None
    micros = int((frac or "0").ljust(6, "0")[:6])
    offset = 0
    if zone and zone not in ("Z", "z"):
        sign = -1 if zone[0] == "-" else 1
        digits = zone[1:].replace(":", "")
        offset = sign * (int(digits[:2]) * 60 + int(digits[2:]))
    epoch = int((base - datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)).total_seconds())
    return (epoch - offset * 60) * 1_000_000 + micros


# ---- numbers as Rust prints them -----------------------------------------------------------------------------
def rust_num(x) -> str:
    if isinstance(x, float) and x == int(x) and abs(x) < 1e16:
        return str(int(x))
    return str(x)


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


# ---- reading a filter (the checks Qdrant's parser makes) -------------------------------------------------------
_COND_MSG = ("Expected some form of condition, which can be a field condition (like {\"key\": ..., \"match\": ... }), "
             "or some other mentioned in the documentation: "
             "https://qdrant.tech/documentation/concepts/filtering/#filtering-conditions")
_FIELD_KINDS = ("match", "range", "geo_radius", "geo_bounding_box", "geo_polygon", "values_count", "is_empty",
                "is_null", "datetime_range")


def _match_kind(m) -> str:
    """The MatchInterface variant serde picks (the first that fits), or raise."""
    if isinstance(m, dict):
        if "value" in m and (isinstance(m["value"], (str, bool)) or _is_int(m["value"])):
            return "value"
        if isinstance(m.get("text"), str):
            return "text"
        if isinstance(m.get("text_any"), str):
            return "text_any"
        if isinstance(m.get("phrase"), str):
            return "phrase"
        for k in ("any", "except"):
            xs = m.get(k)
            if isinstance(xs, list) and (all(isinstance(x, str) for x in xs) or all(_is_int(x) for x in xs)):
                return k
    raise FilterError("format", "data did not match any variant of untagged enum MatchInterface")


def _check_geo_point(p):
    lat, lon = p.get("lat"), p.get("lon")
    if not (_is_num(lat) and _is_num(lon)):
        raise FilterError("format", "data did not match any variant of untagged enum GeoPoint")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise FilterError("format", f"Wrong format of GeoPoint payload: expected `lat` = {rust_num(lat)} within "
                                    f"[-90;90] and `lon` = {rust_num(lon)} within [-180;180]")


def _check_ring(ring):
    pts = (ring or {}).get("points") or []
    for p in pts:
        _check_geo_point(p)
    if len(pts) < 4:
        raise FilterError("format", f"Validation failed: polygon invalid, the size must be at least 4, got {len(pts)}")
    if (pts[0].get("lat"), pts[0].get("lon")) != (pts[-1].get("lat"), pts[-1].get("lon")):
        raise FilterError("format", "Validation failed: polygon invalid, the first and the last points should be the "
                                    "same to form a closed line")


def _check_range(r):
    if not isinstance(r, dict):
        raise FilterError("format", "data did not match any variant of untagged enum RangeInterface")
    bounds = [r[k] for k in ("gt", "gte", "lt", "lte") if r.get(k) is not None]
    if all(_is_num(b) for b in bounds):
        return "number"
    for b in bounds:
        if not isinstance(b, str) or parse_datetime(b) is None:
            raise FilterError("format", f"'{b}' does not match accepted datetime format (RFC3339). "
                                        "Example: 2014-01-01T00:00:00Z")
    return "datetime"


def _check_field(c: dict, path: str):
    if not any(k in c for k in _FIELD_KINDS):
        raise FilterError("validation", "Validation error: At least one field condition must be specified [{}]",
                          path + ".__all__")
    if "match" in c:
        _match_kind(c["match"])
    if "range" in c:
        _check_range(c["range"])
    if "values_count" in c:
        for k in ("gt", "gte", "lt", "lte"):
            v = (c["values_count"] or {}).get(k)
            if v is not None and (not _is_int(v) or v < 0):
                raise FilterError("format", f"Invalid value integer `{v}`. Expected usize" if _is_int(v)
                                  else "invalid type: expected usize")
    if "geo_radius" in c:
        _check_geo_point((c["geo_radius"] or {}).get("center") or {})
    if "geo_bounding_box" in c:
        b = c["geo_bounding_box"] or {}
        _check_geo_point(b.get("top_left") or {})
        _check_geo_point(b.get("bottom_right") or {})
    if "geo_polygon" in c:
        g = c["geo_polygon"] or {}
        _check_ring(g.get("exterior"))
        for ring in g.get("interiors") or []:
            _check_ring(ring)


def check_filter(f: Any, path: str = "filter", version: tuple = (1, 20)):
    """Raise FilterError for a filter real Qdrant refuses."""
    if f is None:
        return
    if not isinstance(f, dict):
        raise FilterError("format", "invalid type: expected struct Filter")
    for clause in ("must", "should", "must_not"):
        items = f.get(clause)
        if items is None:
            continue
        many = isinstance(items, list)
        for n, c in enumerate(items if many else [items]):
            _check_condition(c, f"{path}.{clause}[{n}]" if many else f"{path}.{clause}", version)
    ms = f.get("min_should")
    if ms is not None:
        for n, c in enumerate(ms.get("conditions") or []):
            _check_condition(c, f"{path}.min_should.conditions[{n}]", version)
        if ms.get("min_count", 1) == 0 and version >= (1, 19):        # 1.18 takes 0 (every point matches)
            raise FilterError("validation", "min_count must be greater than 0", path + ".min_should.min_count")


def _check_condition(c, path: str, version: tuple = (1, 20)):
    if not isinstance(c, dict):
        raise FilterError("format", _COND_MSG)
    if "key" in c:
        _check_field(c, path)
        return
    if "has_id" in c:
        ids = c["has_id"]
        from .qdrant import QError, parse_id
        try:
            [parse_id(i) for i in ids]
        except (QError, TypeError):
            raise FilterError("format", _COND_MSG) from None
        return
    if "nested" in c:
        check_filter((c["nested"] or {}).get("filter"), path + ".nested.filter", version)
        return
    if "is_empty" in c or "is_null" in c or "has_vector" in c:
        return
    if any(k in c for k in ("must", "should", "must_not", "min_should")):
        check_filter(c, path, version)
        return
    raise FilterError("format", _COND_MSG)


# ---- running a filter ----------------------------------------------------------------------------------------
STOPWORDS_EN = frozenset("""i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she
her hers herself it its itself they them their theirs themselves what which who whom this that these those am is are was
were be been being have has had having do does did doing a an the and but if or because as until while of at by for with
about against between into through during before after above below to from up down in out on off over under again
further then once here there when where why how all any both each few more most other some such no nor not only own same
so than too very s t can will just don should now d ll m o re ve y ain aren couldn didn doesn hadn hasn haven isn ma
mightn mustn needn shan shouldn wasn weren won wouldn""".split())
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]+")


def _stopwords(params: dict) -> set:
    sw = params.get("stopwords")
    out: set = set()
    langs = [sw] if isinstance(sw, str) else (sw or {}).get("languages", []) if isinstance(sw, dict) else []
    if any(str(lang).lower() in ("english", "en") for lang in langs):
        out |= STOPWORDS_EN
    if isinstance(sw, dict):
        out |= {str(w).lower() for w in sw.get("custom", [])}
    return out


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _words(text: str, params: dict) -> list:
    t = text.lower() if params.get("lowercase", True) else text
    if params.get("ascii_folding"):
        t = _fold(t)
    words = t.split() if params.get("tokenizer", "word") == "whitespace" else re.findall(r"\w+", t)
    stop = _stopwords(params)
    if stop:
        words = [w for w in words if w.lower() not in stop]
    st = params.get("stemmer")
    if isinstance(st, dict) and str(st.get("language", "")).lower() in ("english", "en"):
        words = [stem(w) for w in words]
    return words


def tokens(text: str, params: dict | None = None) -> list:
    """The tokens a full-text index keeps for a document value, in order (prefix tokenizer: every prefix)."""
    params = params or {}
    lo, hi = params.get("min_token_len"), params.get("max_token_len")
    words = _words(text, params)
    if params.get("tokenizer") == "multilingual":      # CJK: every substring of a run (dictionary segmentation
        extra = []                                     # finds words inside it; this finds them all)
        for w in words:
            for run in _CJK.findall(w):
                extra += [run[i:j] for i in range(len(run)) for j in range(i + 1, min(len(run), i + 8) + 1)]
        words = words + extra
    if params.get("tokenizer") == "prefix":
        out = []
        for w in words:
            for n in range(lo or 1, min(len(w), hi or len(w)) + 1):
                out.append(w[:n])
        return out
    return [w for w in words if (lo is None or len(w) >= lo) and (hi is None or len(w) <= hi)]


def query_tokens(text: str, params: dict | None = None) -> list:
    """The tokens of a query string (prefix tokenizer: each word cut to max_token_len, not expanded)."""
    params = params or {}
    lo, hi = params.get("min_token_len"), params.get("max_token_len")
    words = _words(text, params)
    if params.get("tokenizer") == "prefix":
        return [w[:hi] if hi else w for w in words if lo is None or len(w) >= lo]
    return [w for w in words if (lo is None or len(w) >= lo) and (hi is None or len(w) <= hi)]


def _consecutive(want: list, have: list) -> bool:
    n = len(want)
    return n > 0 and any(have[i:i + n] == want for i in range(len(have) - n + 1))


def _is_uuid(v) -> bool:
    try:
        uuid.UUID(v)
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def _canon_uuid(v):
    try:
        return str(uuid.UUID(v)) if isinstance(v, str) else v
    except ValueError:
        return v


def _match(cond: dict, vals: list, text_params, version: tuple = (1, 20), index: dict | None = None) -> bool:
    kind = _match_kind(cond)
    itype = (index or {}).get("data_type")
    if itype == "uuid" and kind in ("value", "any", "except"):
        if kind == "except":                           # only values the index holds take part
            vals = [v for v in vals if _canon_uuid(v) != v or _is_uuid(v)]
        vals = [_canon_uuid(v) for v in vals]
        cond = {k: ([_canon_uuid(x) for x in v] if isinstance(v, list) else _canon_uuid(v)) for k, v in cond.items()}
    if itype == "integer" and kind in ("value", "any", "except"):
        vals = [int(v) if isinstance(v, float) and v == int(v) else v for v in vals]
        if kind == "except":
            vals = [v for v in vals if _is_int(v)]
    if itype == "keyword" and kind == "except":
        vals = [v for v in vals if isinstance(v, str)]
    if kind == "value":
        return any(_same(v, cond["value"]) for v in vals)
    if kind == "any":
        return any(_same(v, x) for v in vals for x in cond["any"])
    if kind == "except":
        return any(not any(_same(v, x) for x in cond["except"]) for v in vals)
    texts = [v for v in vals if isinstance(v, str)]
    if text_params is None and version < (1, 19):        # 1.18 without a text index: case-sensitive substrings
        if kind == "text_any":
            return any(w in v for v in texts for w in cond["text_any"].split())
        return any(cond[kind] in v for v in texts)
    if kind in ("text", "text_any"):
        want = set(query_tokens(cond[kind], text_params))
        if text_params is not None:                    # an index holds the tokens of all values of the key together
            groups = [set().union(*[set(tokens(v, text_params)) for v in texts])] if texts else []
        else:                                          # without one, each value is matched on its own
            groups = [set(tokens(v, text_params)) for v in texts]
        if kind == "text":
            return bool(want) and any(want <= g for g in groups)
        return any(want & g for g in groups)
    if text_params is not None and not text_params.get("phrase_matching"):
        return False                                       # an index without phrase_matching finds no phrase
    want = query_tokens(cond["phrase"], text_params)
    return any(_consecutive(want, tokens(v, text_params)) for v in texts)


def _range(cond: dict, vals: list) -> bool:
    kind = _check_range(cond)
    if kind == "datetime":
        vals = [parse_datetime(v) for v in vals if isinstance(v, str)]
        cond = {k: parse_datetime(b) for k, b in cond.items() if isinstance(b, str)}

    def ok(v):
        if v is None or not _is_num(v):
            return False
        for op, test in (("gt", lambda a, b: a > b), ("gte", lambda a, b: a >= b), ("lt", lambda a, b: a < b),
                         ("lte", lambda a, b: a <= b)):
            bound = cond.get(op)
            if bound is not None and not test(v, bound):
                return False
        return True
    return any(ok(v) for v in vals)


def _haversine(lat1, lon1, lat2, lon2) -> float:
    r = 6371008.8                                     # mean Earth radius (IUGG), as the geo crate
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _geo_points(vals: list) -> list:
    return [v for v in vals if isinstance(v, dict) and _is_num(v.get("lat")) and _is_num(v.get("lon"))]


def _in_box(b: dict, p: dict) -> bool:
    tl, br = b["top_left"], b["bottom_right"]
    if not (br["lat"] < p["lat"] < tl["lat"]):
        return False
    if tl["lon"] <= br["lon"]:
        return tl["lon"] < p["lon"] < br["lon"]
    return p["lon"] > tl["lon"] or p["lon"] < br["lon"]          # the box crosses the antimeridian


def _in_ring(ring: dict, p: dict) -> bool:
    pts = ring["points"]
    x, y, inside = p["lon"], p["lat"], False
    for a, b in zip(pts, pts[1:]):
        if (a["lat"] > y) != (b["lat"] > y):
            cross = a["lon"] + (y - a["lat"]) * (b["lon"] - a["lon"]) / (b["lat"] - a["lat"])
            if x < cross:
                inside = not inside
    return inside


def _field(cond: dict, payload: dict, indexes: dict, version: tuple = (1, 20)) -> bool:
    key = cond["key"]
    vals = values(payload, key)
    if "match" in cond:
        index = indexes.get(key) or {}
        text_params = (index.get("params") or {"type": "text"}) if index.get("data_type") == "text" else None
        return _match(cond["match"], vals, text_params, version, index)
    if "range" in cond:
        index = indexes.get(key) or {}
        if index.get("data_type") == "integer" and (index.get("params") or {}).get("range", True) is not False:
            vals = [v for v in vals if _is_int(v) or isinstance(v, float) and v == int(v)]     # the index holds integers only
        return _range(cond["range"], vals)
    if "values_count" in cond:
        found = raw_values(payload, key)
        if not found and version < (1, 19):                    # 1.18: a missing key has no count at all
            return False
        n = sum(len(v) if isinstance(v, list) else (0 if v is None else 1) for v in found)
        return _range(cond["values_count"], [n])
    if "geo_radius" in cond:
        g = cond["geo_radius"]
        c = g["center"]
        return any(_haversine(c["lat"], c["lon"], p["lat"], p["lon"]) < g["radius"] for p in _geo_points(vals))
    if "geo_bounding_box" in cond:
        return any(_in_box(cond["geo_bounding_box"], p) for p in _geo_points(vals))
    if "geo_polygon" in cond:
        g = cond["geo_polygon"]
        return any(_in_ring(g["exterior"], p) and not any(_in_ring(r, p) for r in g.get("interiors") or [])
                   for p in _geo_points(vals))
    if "is_empty" in cond:
        return _is_empty(payload, cond["is_empty"]["key"])
    if "is_null" in cond:
        return _is_null(payload, cond["is_null"]["key"], version, cond["is_null"]["key"] in indexes)
    raise NotImplementedError(f"field condition {sorted(cond)}")


def _is_empty(payload, key) -> bool:
    return all(v is None or v == [] for v in raw_values(payload, key))


def _is_null(payload, key, version: tuple = (1, 20), indexed: bool = False) -> bool:
    """Explicit null; an array holding a null too from 1.19 (on 1.18 only when the key has an index)."""
    arrays = version >= (1, 19) or indexed
    return any(v is None or (arrays and isinstance(v, list) and None in v) for v in raw_values(payload, key))


def _condition(cond: dict, indexes: dict, version: tuple = (1, 20)) -> Callable:
    if "key" in cond:
        return lambda p: _field(cond, p.payload, indexes, version)
    if "is_empty" in cond:
        key = cond["is_empty"]["key"]
        return lambda p: _is_empty(p.payload, key)
    if "is_null" in cond:
        key = cond["is_null"]["key"]
        return lambda p: _is_null(p.payload, key, version, key in indexes)
    if "has_id" in cond:
        from .qdrant import parse_id
        ids = {parse_id(i) for i in cond["has_id"]}
        return lambda p: p.id in ids
    if "has_vector" in cond:
        name = cond["has_vector"]
        return lambda p: name in p.vectors
    if "nested" in cond:
        n = cond["nested"]
        inner = compile_filter(n["filter"], indexes, version)
        key = n["key"].removesuffix("[]")

        class _P:
            def __init__(self, point, payload):
                self.id, self.vectors, self.payload = point.id, point.vectors, payload

        def nested(p):
            items = []
            for v in raw_values(p.payload, key):           # only arrays: a single object is not nested
                if isinstance(v, list):
                    items.extend(v)
            return any(inner(_P(p, it)) for it in items if isinstance(it, dict))
        return nested
    if any(k in cond for k in ("must", "should", "must_not", "min_should")):
        return compile_filter(cond, indexes, version)
    raise NotImplementedError(f"condition {sorted(cond)}")


def _many(x) -> list:
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def compile_filter(f: Any, indexes: dict | None = None, version: tuple = (1, 20)) -> Callable:
    if not f:
        return lambda p: True
    indexes = indexes or {}
    must = [_condition(c, indexes, version) for c in _many(f.get("must"))]
    should = [_condition(c, indexes, version) for c in _many(f.get("should"))]
    must_not = [_condition(c, indexes, version) for c in _many(f.get("must_not"))]
    ms = f.get("min_should")
    min_should = ([_condition(c, indexes, version) for c in _many(ms.get("conditions"))], ms.get("min_count", 1)) \
        if ms else None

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
        return _deep(payload)                          # a copy: later writes must not change an answer given
    if isinstance(spec, list):
        return _include(payload, spec)
    if isinstance(spec, dict):
        if "include" in spec:
            return _include(payload, _many(spec["include"]))
        if "exclude" in spec:
            out = _deep(payload)
            for key in _many(spec["exclude"]):
                if not any(kind == "at" for kind, _ in _steps(key)):       # recorded: an index in a selector is ignored
                    delete_key(out, key)
            return out
    return payload


def _deep(v):
    if isinstance(v, dict):
        return {k: _deep(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_deep(x) for x in v]
    return v


_NOTHING = object()


def _project(v, steps):
    """The part of v the path keeps, or _NOTHING. Arrays met without [] keep nothing inside (recorded: "arr": [])."""
    if not steps or not isinstance(v, (dict, list)):   # a plain value on the way stays as it is (recorded)
        return _deep(v)
    (kind, arg), rest = steps[0], steps[1:]
    if isinstance(v, dict):
        return {arg: _project(v[arg], rest)} if kind == "key" and arg in v else {}
    if kind == "all":
        return [_project(e, rest) for e in v]
    return []                                          # recorded: an index in a selector keeps nothing


def _merge(dst, src):
    if isinstance(dst, dict) and isinstance(src, dict):
        for k, v in src.items():
            dst[k] = _merge(dst[k], v) if k in dst else v
        return dst
    return src


def _include(payload: dict, keys: list) -> dict:
    out: dict = {}
    for key in keys:
        got = _project(payload, _steps(key))
        if isinstance(got, dict):
            _merge(out, got)
    return out


def merge(node: dict, value: dict) -> None:
    """set_payload merges like a JSON merge patch: a null value removes the key."""
    for k, v in value.items():
        if v is None:
            node.pop(k, None)
        else:
            node[k] = _deep(v)


def set_at(payload: dict, key: str, value: dict) -> None:
    """set_payload with a key (recorded): objects on the way are created or replace scalars; "a[]" sets into every
    element (a non-object element becomes an object, a non-array becomes []); "a[n]" sets into that element, nothing
    happens when it does not exist."""
    def go(node, steps):
        kind, arg = steps[0]
        rest = steps[1:]
        if kind == "key":
            if not rest:
                if not isinstance(node.get(arg), dict):
                    node[arg] = {}
                merge(node[arg], value)
                return
            if rest[0][0] == "key" and not isinstance(node.get(arg), dict):
                node[arg] = {}
            if rest[0][0] != "key" and not isinstance(node.get(arg), list):
                node[arg] = []
                return
            go(node[arg], rest)
            return
        idxs = range(len(node)) if kind == "all" else ([arg] if 0 <= arg < len(node) else [])
        for i in idxs:
            if not rest:
                if not isinstance(node[i], dict):
                    node[i] = {}
                merge(node[i], value)
            else:
                if rest[0][0] == "key" and not isinstance(node[i], dict):
                    node[i] = {}
                go(node[i], rest)
    go(payload, _steps(key))


def delete_key(payload, key: str) -> None:
    _delete(payload, _steps(key))


def _delete(node, steps):
    if not steps:
        return
    (kind, arg), rest = steps[0], steps[1:]
    if kind == "key":
        if not isinstance(node, dict) or arg not in node:
            return
        if rest:
            _delete(node[arg], rest)
        else:
            del node[arg]
    elif kind == "all":
        if isinstance(node, list):
            if not rest:
                node.clear()                           # recorded: "a[]" empties the array
            for e in node:
                _delete(e, rest)
    elif isinstance(node, list) and 0 <= arg < len(node) and rest:   # an element itself is never removed
        _delete(node[arg], rest)
