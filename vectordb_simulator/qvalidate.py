"""How Qdrant's parser and validator refuse a request body (texts and positions recorded on Qdrant 1.18-1.20).

serde reports a wrongly typed value as "invalid type: <what was found>, expected <what was wanted>". The position
depends on how the body is read: the bodies of the points APIs are buffered first, so their errors are reported at the
end of the body; collection settings and payload index requests are read directly, so a scalar is reported where it
ends. A value that parses but breaks a rule is a validation error (422) listing "field.path: message".
"""
from __future__ import annotations

import json
import math

from . import qsearch


class Format(Exception):
    """A format error; `path` (keys into the body) marks where it is reported, None for the end of the body."""

    def __init__(self, message: str, path=None, at_start: bool = False):
        super().__init__(message)
        self.message, self.path, self.at_start = message, path, at_start


class Invalid(Exception):
    def __init__(self, items: list):
        super().__init__("; ".join(items))
        self.items = items


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def rust_float(x: float) -> str:
    """f64 as Rust prints it: no exponent, shortest digits."""
    if not math.isfinite(x):
        return "NaN" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if x == int(x) and abs(x) < 1e16:
        return str(int(x))
    r = repr(x)
    if "e" not in r:
        return r
    mant, exp = r.split("e")
    exp = int(exp)
    sign = "-" if mant.startswith("-") else ""
    digits = mant.lstrip("-").replace(".", "")
    point = len(mant.lstrip("-").split(".")[0]) + exp
    if point >= len(digits):
        return sign + digits + "0" * (point - len(digits))
    if point <= 0:
        return sign + "0." + "0" * (-point) + digits
    return sign + digits[:point] + "." + digits[point:]


def unexpected(v) -> str:
    """serde's description of a JSON value that has the wrong type."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return f"boolean `{'true' if v else 'false'}`"
    if _is_int(v):
        return f"integer `{v}`"
    if isinstance(v, float):                           # serde shows a float with its decimal point
        text = rust_float(v)
        return f"floating point `{text if ('.' in text or 'e' in text or 'N' in text or 'inf' in text) else text + '.0'}`"
    if isinstance(v, str):
        return f"string {json.dumps(v)}"
    if isinstance(v, list):
        return "sequence"
    return "map"


def content(v) -> str:
    """serde's buffered Content, as it shows inside "value ... is not a valid point ID"."""
    if v is None:
        return "Unit"
    if isinstance(v, bool):
        return "true" if v else "false"
    if _is_int(v):
        return str(v)
    if isinstance(v, float):
        return rust_float(v)
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return "[" + ", ".join(_inner(x) for x in v) + "]"
    return "Map"


def _inner(v) -> str:
    if v is None:
        return "Unit"
    if isinstance(v, bool):
        return f"Bool({'true' if v else 'false'})"
    if _is_int(v):
        return f"U64({v})" if v >= 0 else f"I64({v})"
    if isinstance(v, float):
        return f"F64({rust_float(v)})"
    if isinstance(v, str):
        return f"String({json.dumps(v)})"
    if isinstance(v, list):
        return "Seq([" + ", ".join(_inner(x) for x in v) + "])"
    return "Map"


def id_text(v) -> str:
    if _is_int(v) and v > 2 ** 64 - 1:                 # serde_json reads it as an f64
        return rust_float(float(v))
    return content(v)


# ---- typed fields ----------------------------------------------------------------------------------------------
def usize(v, path=None):
    if _is_int(v):
        if v < 0:
            raise Format(f"invalid value: integer `{v}`, expected usize", path)
        return
    raise Format(f"invalid type: {unexpected(v)}, expected usize", path, at_start=isinstance(v, (list, dict)))


def f32(v, path=None):
    if not _is_num(v):
        raise Format(f"invalid type: {unexpected(v)}, expected f32", path, at_start=isinstance(v, (list, dict)))


def boolean(v, path=None):
    if not isinstance(v, bool):
        raise Format(f"invalid type: {unexpected(v)}, expected a boolean", path, at_start=isinstance(v, (list, dict)))


def string(v, path=None):
    if not isinstance(v, str):
        raise Format(f"invalid type: {unexpected(v)}, expected a string", path, at_start=isinstance(v, (list, dict)))


def with_payload(v):
    def names(x):
        return isinstance(x, list) and all(isinstance(y, str) for y in x)
    ok = isinstance(v, bool) or names(v) or \
        (isinstance(v, dict) and len(v) == 1 and (names(v.get("include")) or names(v.get("exclude"))))
    if not ok:
        raise Format("Expected a boolean, an array of strings, or an object with an include/exclude field")


def with_vector(v):
    if not (isinstance(v, bool) or (isinstance(v, list) and all(isinstance(x, str) for x in v))):
        raise Format("Expected a boolean, or an array of strings")


def point_id(v):
    from .qdrant import QError, parse_id
    try:
        parse_id(v)
    except QError:
        raise Format(f"value {id_text(v)} is not a valid point ID, valid values are either an unsigned integer or a "
                     "UUID") from None


# ---- the points APIs (buffered: errors at the end of the body) ----------------------------------------------------
SEARCHES = ("points/search", "points/query", "points/recommend", "points/discover", "points/search/groups",
            "points/query/groups", "points/recommend/groups")


def check_search_like(b: dict, name: str, prefix: str, depth: str = "", version: tuple = (1, 20)):
    if "limit" in b and b["limit"] is not None:
        usize(b["limit"])
    if "group_size" in b and b["group_size"] is not None:
        g = b["group_size"]
        if not _is_int(g):
            raise Format(f"invalid type: {unexpected(g)}, expected u32")
        if g < 0:
            raise Format(f"invalid value: integer `{g}`, expected u32")
    if "offset" in b and b["offset"] is not None:
        usize(b["offset"])
    if "score_threshold" in b and b["score_threshold"] is not None:
        f32(b["score_threshold"])
    if "with_payload" in b and b["with_payload"] is not None:
        with_payload(b["with_payload"])
    if "with_vector" in b and b["with_vector"] is not None:
        with_vector(b["with_vector"])
    if "group_by" in b:
        string(b["group_by"])
        if b["group_by"] == "":
            raise Format("Invalid json path: ''")
    if "strategy" in b and b["strategy"] not in ("average_vector", "best_score", "sum_scores"):
        raise Format(f"unknown variant `{b['strategy']}`, expected one of `average_vector`, `best_score`, "
                     "`sum_scores`")
    if name == "points/query":
        pre = b.get("prefetch")
        if pre is not None and not isinstance(pre, (list, dict)):
            raise Format(f"invalid type: {unexpected(pre)}, expected "
                         + ("null, an array or a map" if version >= (1, 20) else "null, array or map"))
        for n, p in enumerate(pre if isinstance(pre, list) else [pre] if pre else []):
            if isinstance(p, dict):
                check_search_like(p, name, prefix, f"{depth}prefetch[{n}].", version=version)
        q = b.get("query")
        if isinstance(q, dict) and not _query_ok(q, version):
            raise Format("Expected some form of vector, id, or a type of query")
        if isinstance(q, dict) and "order_by" in q:
            ob = q["order_by"]
            if isinstance(ob, dict) and ob.get("direction") not in (None, "asc", "desc"):
                raise Format("Expected some form of vector, id, or a type of query")


QUERIES = ("nearest", "recommend", "discover", "context", "order_by", "fusion", "rrf", "formula", "sample",
           "relevance_feedback", "indices", "text", "image", "object")


def _query_ok(q: dict, version: tuple) -> bool:
    """Whether Qdrant's parser reads this object as one of its queries."""
    if "formula" in q:
        return qsearch.formula_ok(q["formula"], version)
    if "sample" in q:
        return q["sample"] == "random"
    if "relevance_feedback" in q:
        spec = q["relevance_feedback"]
        naive = (spec.get("strategy") or {}).get("naive") if isinstance(spec, dict) else None
        return isinstance(naive, dict) and all(_is_num(naive.get(k)) for k in "abc") and "target" in spec and \
            isinstance(spec.get("feedback"), list) and all(isinstance(x, dict) and "example" in x and _is_num(x.get("score"))
                                                           for x in spec["feedback"])
    return any(k in q for k in QUERIES)


def two_rows(v):
    """A list of two rows whose first holds only whole numbers from 0 on is read as a sparse vector [indices, values] by the
    query API (recorded on 1.18, 1.19 and 1.20)."""
    if isinstance(v, list) and len(v) == 2 and all(isinstance(r, list) for r in v) and v[0] and \
            all(_is_int(x) and 0 <= x < 2 ** 32 for x in v[0]) and all(_is_num(x) for x in v[1]):
        return {"indices": v[0], "values": v[1]}
    return v


def read_vectors(b):
    """A query body with every vector read as the query API reads it."""
    if not isinstance(b, dict):
        return b
    out = dict(b)
    if isinstance(out.get("searches"), list):
        out["searches"] = [read_vectors(x) for x in out["searches"]]
    if out.get("prefetch"):
        pre = out["prefetch"]
        out["prefetch"] = [read_vectors(x) for x in pre] if isinstance(pre, list) else read_vectors(pre)
    q = two_rows(out.get("query"))
    if isinstance(q, dict):
        q = {k: two_rows(v) if k == "nearest" else v for k, v in q.items()}
        for kind in ("recommend", "discover", "relevance_feedback"):
            if isinstance(q.get(kind), dict):
                q[kind] = {k: two_rows(v) if k == "target" else [two_rows(x) for x in v]
                           if k in ("positive", "negative") and isinstance(v, list) else v for k, v in q[kind].items()}
    if "query" in out:
        out["query"] = q
    return out


def check_points_body(where: str, method: str, b, raw_len: int, version: tuple = (1, 20)):
    """Format errors of the points APIs; raises Format (reported at the end of the body)."""
    if not isinstance(b, dict):
        return
    if where in SEARCHES or where in ("points/search/batch", "points/query/batch", "points/recommend/batch",
                                      "points/discover/batch"):
        bodies = b.get("searches") if where.endswith("/batch") and isinstance(b.get("searches"), list) else [b]
        for one in bodies:
            if isinstance(one, dict):
                check_search_like(one, where.replace("/batch", ""), "", version=version)
    if where == "points/scroll":
        if "limit" in b and b["limit"] is not None:
            usize(b["limit"])
        if b.get("offset") is not None:
            point_id(b["offset"])
        if "with_payload" in b and b["with_payload"] is not None:
            with_payload(b["with_payload"])
        if "with_vector" in b and b["with_vector"] is not None:
            with_vector(b["with_vector"])
        ob = b.get("order_by")
        start = ob.get("start_from") if isinstance(ob, dict) else None
        if ob is not None and not (isinstance(ob, str) or (isinstance(ob, dict) and isinstance(ob.get("key"), str)
                                                            and ob.get("direction") in (None, "asc", "desc")
                                                            and (start is None or _is_num(start)
                                                                 or isinstance(start, str)))):
            raise Format("Expected a string, or an object with a key, direction and/or start_from")
    if where == "points/batch":                        # the whole body is read before any operation runs
        for n, op in enumerate(b["operations"] if isinstance(b.get("operations"), list) else []):
            for kind, at in (("upsert", "points"), ("update_vectors", "points/vectors")):
                if isinstance(op, dict) and isinstance(op.get(kind), dict):
                    try:
                        check_points_body(at, "PUT", op[kind], 0, version)
                    except Format:
                        raise Format("data did not match any variant of untagged enum UpdateOperation",
                                     ["operations", n, None]) from None
    if where in ("points", "points/vectors") and method == "PUT":
        for n, p in enumerate(b["points"] if isinstance(b.get("points"), list) else []):
            for need in ("id", "vector"):
                if isinstance(p, dict) and need not in p:
                    raise Format(f"missing field `{need}`", [] if where == "points" else ["points", n])
        for need in ("ids", "vectors"):
            if isinstance(b.get("batch"), dict) and need not in b["batch"]:
                raise Format(f"missing field `{need}`", [])
    if where == "points" and method == "POST":
        ids = b.get("ids")
        if not isinstance(ids, list):
            raise Format(f"invalid type: {unexpected(ids)}, expected a sequence")
        for i in ids:
            point_id(i)
        if "with_payload" in b and b["with_payload"] is not None:
            with_payload(b["with_payload"])
        if "with_vector" in b and b["with_vector"] is not None:
            with_vector(b["with_vector"])
    if where in ("points/delete", "points/vectors/delete", "points/payload/clear") and "points" in b and \
            not isinstance(b["points"], list) and "filter" not in b:
        raise Format("data did not match any variant of untagged enum PointsSelector", [])
    if where == "points/discover" and isinstance(b.get("target"), list) and b["target"] and \
            isinstance(b["target"][0], list):
        raise Format("data did not match any variant of untagged enum RecommendExample")
    if where == "points/vectors" and method == "PUT":
        for n, p in enumerate(b.get("points") or []):
            vec = p.get("vector") if isinstance(p, dict) else None
            if not _vector_struct_ok(vec):
                raise Format("data did not match any variant of untagged enum VectorStruct",
                             ["points", n, "vector", None])
    if where in ("points/payload", "points/payload/delete", "points/payload/clear") and "points" in b and \
            not isinstance(b["points"], list):
        raise Format(f"invalid type: {unexpected(b['points'])}, expected a sequence", ["points"])
    if where in ("points/payload",) and "payload" in b and not isinstance(b["payload"], dict):
        raise Format(f"invalid type: {unexpected(b['payload'])}, expected a map", ["payload"], at_start=True)


def _row_ok(r) -> bool:
    return isinstance(r, list) and all(_is_num(x) for x in r)


def _one_vector_ok(v) -> bool:
    if isinstance(v, dict):
        idx, vals = v.get("indices"), v.get("values")
        return isinstance(idx, list) and isinstance(vals, list) and all(_is_int(i) and i >= 0 for i in idx) and \
            all(_is_num(x) for x in vals)
    if isinstance(v, list) and v and isinstance(v[0], list):
        return all(_row_ok(r) for r in v)
    return _row_ok(v)


def _vector_struct_ok(vec) -> bool:
    if vec is None:
        return True
    if isinstance(vec, dict) and not ("indices" in vec and "values" in vec):
        return all(_one_vector_ok(x) for x in vec.values())
    return _one_vector_ok(vec)


def upsert_vectors_ok(b: dict) -> bool:
    """False when a point's vector is not any shape Qdrant reads (the upsert answers without a position)."""
    for p in b.get("points") or []:
        if isinstance(p, dict) and (p.get("vector") is None or not _vector_struct_ok(p["vector"])):
            return False
    return True


def check_points_rules(where: str, method: str, b) -> list:
    """Validation (422) of the points APIs: [field: message]."""
    if not isinstance(b, dict):
        return []
    out = []
    if where == "points/scroll" and b.get("limit") == 0:
        out.append("scroll_request.limit: value 0 invalid, must be 1 or larger")
    if where == "points/query":
        pre = b.get("prefetch")
        for n, p in enumerate(pre if isinstance(pre, list) else [pre] if isinstance(pre, dict) else []):
            if isinstance(p, dict) and p.get("limit") == 0:
                out.append(f"internal.prefetch[{n}].limit: value 0 invalid, must be 1 or larger")
        q = b.get("query")
        if isinstance(q, dict) and "indices" in q:
            out += _sparse_rules(q, "internal.query")
        elif isinstance(q, dict) and isinstance(q.get("nearest"), dict) and "indices" in q["nearest"]:
            out += _sparse_rules(q["nearest"], "internal.query.nearest")
        elif isinstance(q, dict) and "relevance_feedback" in q and not q["relevance_feedback"]["feedback"]:
            out.append("internal.query.relevance_feedback.__all__: feedback elements must be non-empty")
        elif isinstance(q, dict) and "relevance_feedback" in q and q["relevance_feedback"]["strategy"]["naive"]["b"] < 0:
            b_ = float(q["relevance_feedback"]["strategy"]["naive"]["b"])
            out.append(f"internal.query.relevance_feedback.strategy.naive.b: value {b_} invalid, must be 0.0 or larger")
        elif isinstance(q, list) and q and isinstance(q[0], list):
            out += _multi_rules(q, "internal.query")
    if where == "points/search":
        v = b.get("vector")
        if isinstance(v, dict) and isinstance(v.get("vector"), dict):
            out += _sparse_rules(v["vector"], "search_request.vector.vector")
    if method == "PUT" and where == "points/vectors":
        pts = b.get("points")
        if isinstance(pts, list) and not pts:
            out.append("points: must specify points to update")
        for n, p in enumerate(pts or []):
            vec = p.get("vector") if isinstance(p, dict) else None
            for name, v in (vec.items() if isinstance(vec, dict) else []):
                if isinstance(v, dict):
                    out += _sparse_rules(v, f"points[{n}].?")
    if method == "POST" and where == "points/vectors/delete":
        names = b.get("vector", b.get("vectors"))
        if isinstance(names, list) and not names:
            out.append("vector: must specify vector names to delete")
    if method == "PUT" and where == "points":
        for n, p in enumerate(b.get("points") or []):
            vec = p.get("vector") if isinstance(p, dict) else None
            if isinstance(vec, list) and vec and isinstance(vec[0], list):
                out += _multi_rules(vec, f"points[{n}].vector")
            for name, v in (vec.items() if isinstance(vec, dict) else []):
                if isinstance(v, dict):
                    out += _sparse_rules(v, f"points[{n}].vector.?")
                elif isinstance(v, list) and v and isinstance(v[0], list):
                    out += _multi_rules(v, f"points[{n}].vector")
    return out


def _sparse_rules(v: dict, path: str) -> list:
    idx, vals = v.get("indices") or [], v.get("values") or []
    if len(idx) != len(vals):
        return [f"{path}.values: Validation error: must be the same length as indices [{{}}]"]
    if len(set(idx)) != len(idx):
        return [f"{path}.indices: Validation error: must be unique [{{}}]"]
    return []


def _multi_rules(rows: list, path: str) -> list:
    first = len(rows[0]) if isinstance(rows[0], list) else None
    for r in rows[1:]:
        if isinstance(r, list) and len(r) != first:
            return [f"{path}.data: all vectors must have the same dimension, found vector with dimension {len(r)}"]
    return []


# ---- collection settings (read directly: scalars reported where they end) -------------------------------------------
USIZE = {"hnsw_config": ("m", "ef_construct", "full_scan_threshold", "max_indexing_threads", "payload_m"),
         "wal_config": ("wal_capacity_mb", "wal_segments_ahead", "wal_retain_closed"),
         "optimizers_config": ("vacuum_min_vector_number", "default_segment_number", "max_segment_size",
                               "memmap_threshold", "indexing_threshold", "flush_interval_sec")}
BOOLS = {"hnsw_config": ("on_disk",)}
SPARSE_DATATYPES = {(1, 18): "`float32`, `uint8`, `float16`, `turbo4`", (1, 19): "`float32`, `uint8`, `float16`, `turbo4`",
                    (1, 20): "`float32`, `uint8`, `float16`, `turbo4`, `turbo8`, `turbo16`"}


def check_collection_body(b: dict, version: tuple, patch: bool = False):
    """Format errors of a collection create or update."""
    for section, keys in USIZE.items():
        sec = b.get(section)
        if isinstance(sec, dict):
            for k in keys:
                if k in sec and sec[k] is not None:
                    usize(sec[k], [section, k])
    for section, keys in BOOLS.items():
        sec = b.get(section)
        if isinstance(sec, dict):
            for k in keys:
                if k in sec and sec[k] is not None:
                    boolean(sec[k], [section, k])
    if patch and isinstance(b.get("vectors"), dict):
        for name, upd in b["vectors"].items():
            if isinstance(upd, dict) and "on_disk" in upd and upd["on_disk"] is not None:
                boolean(upd["on_disk"], ["vectors", name, "on_disk"])
    if "quantization_config" in b and not quantization_ok(b["quantization_config"], patch):
        raise Format("data did not match any variant of untagged enum "
                     + ("QuantizationConfigDiff" if patch else "QuantizationConfig"), ["quantization_config", None])
    sparse = b.get("sparse_vectors")
    if isinstance(sparse, dict):
        for name, cfg in sparse.items():
            if not isinstance(cfg, dict):
                continue
            if "modifier" in cfg and cfg["modifier"] not in ("none", "idf", None):
                raise Format(f"unknown variant `{cfg['modifier']}`, expected `none` or `idf`",
                             ["sparse_vectors", name, "modifier"])
            dt = (cfg.get("index") or {}).get("datatype") if isinstance(cfg.get("index"), dict) else None
            allowed = SPARSE_DATATYPES.get(version, SPARSE_DATATYPES[(1, 20)])
            if dt is not None and f"`{dt}`" not in allowed:
                raise Format(f"unknown variant `{dt}`, expected one of {allowed}",
                             ["sparse_vectors", name, "index", "datatype"])


def quantization_ok(q, patch: bool) -> bool:
    if q is None:
        return True
    if patch and q == "Disabled":
        return True
    if not isinstance(q, dict) or len(q) != 1:
        return False
    (kind, cfg), = q.items()
    if not isinstance(cfg, dict):
        return False
    if "always_ram" in cfg and cfg["always_ram"] is not None and not isinstance(cfg["always_ram"], bool):
        return False
    if kind == "scalar":
        return cfg.get("type") == "int8"
    if kind == "product":
        return cfg.get("compression") in ("x4", "x8", "x16", "x32", "x64")
    return kind == "binary"


def collection_rules(b: dict) -> list:
    out = []
    h, o, w = b.get("hnsw_config") or {}, b.get("optimizers_config") or {}, b.get("wal_config") or {}
    if isinstance(h, dict):
        if _is_int(h.get("ef_construct")) and h["ef_construct"] < 4:
            out.append(f"hnsw_config.ef_construct: value {h['ef_construct']} invalid, must be 4 or larger")
        if _is_int(h.get("full_scan_threshold")) and h["full_scan_threshold"] < 10:
            out.append(f"hnsw_config.full_scan_threshold: value {h['full_scan_threshold']} invalid, must be 10 or "
                       "larger")
    if isinstance(o, dict):
        dt = o.get("deleted_threshold")
        if _is_num(dt) and not 0 <= dt <= 1:
            out.append(f"optimizers_config.deleted_threshold: value {float(dt)!r} invalid, must be from 0.0 to 1.0")
        vm = o.get("vacuum_min_vector_number")
        if _is_int(vm) and vm < 100:
            out.append(f"optimizers_config.vacuum_min_vector_number: value {vm} invalid, must be 100 or larger")
    if isinstance(w, dict) and _is_int(w.get("wal_capacity_mb")) and w["wal_capacity_mb"] < 1:
        out.append(f"wal_config.wal_capacity_mb: value {w['wal_capacity_mb']} invalid, must be 1 or larger")
    q = b.get("quantization_config")
    if isinstance(q, dict) and isinstance(q.get("scalar"), dict):
        qt = q["scalar"].get("quantile")
        if _is_num(qt) and not 0.5 <= qt <= 1:
            from .core import f32 as to32
            out.append(f"quantization_config.scalar.quantile: value {to32(qt)!r} invalid, must be from 0.5 to 1.0")
    return out


# ---- payload indexes ------------------------------------------------------------------------------------------
TYPES = ("keyword", "integer", "float", "bool", "geo", "datetime", "text", "uuid")
TOKENIZERS = ("word", "whitespace", "prefix", "multilingual")


def check_index_body(b: dict):
    if "field_name" not in b:
        raise Format("missing field `field_name`")
    name = b["field_name"]
    if not isinstance(name, str):
        raise Format(f"invalid type: {unexpected(name)}, expected a string", ["field_name"])
    if name == "":
        raise Format("Invalid json path: ''", ["field_name"])
    schema = b.get("field_schema")
    if schema is None:
        return
    def params_ok(sc):
        for k in ("min_token_len", "max_token_len"):
            if k in sc and sc[k] is not None and not (_is_int(sc[k]) and sc[k] >= 0):
                return False
        for k in ("lookup", "range", "is_principal", "on_disk", "lowercase", "is_tenant", "phrase_matching"):
            if k in sc and sc[k] is not None and not isinstance(sc[k], bool):
                return False
        return True
    ok = schema in TYPES if isinstance(schema, str) else (
        isinstance(schema, dict) and schema.get("type") in TYPES and params_ok(schema) and
        (schema.get("type") != "text" or schema.get("tokenizer", "word") in TOKENIZERS))
    if not ok:
        raise Format("data did not match any variant of untagged enum PayloadFieldSchema", ["field_schema", None])


def index_rules(b: dict, version: tuple = (1, 20)) -> list:
    s = b.get("field_schema")
    if not isinstance(s, dict):
        return []
    if version >= (1, 19) and s.get("type") == "text" and _is_int(s.get("min_token_len")) and \
            _is_int(s.get("max_token_len")) and s["min_token_len"] > s["max_token_len"]:
        return ["field_schema.min_token_len: Validation error: min_token_len can't be greater than max_token_len [{}]"]
    if s.get("type") == "integer" and s.get("lookup") is False and s.get("range") is False:
        return ["field_schema.lookup: Validation error: the 'lookup' and 'range' capabilities can't be both "
                "disabled [{}]"]
    return []
