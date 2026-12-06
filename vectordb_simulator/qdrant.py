"""Qdrant's REST API in memory, answering as Qdrant 1.18, 1.19 and 1.20 do (recorded against the real servers).

    from vectordb_simulator.qdrant import Simulator
    sim = Simulator()                         # newest version; Simulator(version="1.18") for an older one
    status, body = sim.request("PUT", "/collections/docs", {"vectors": {"size": 4, "distance": "Cosine"}})

Every answer is the JSON body real Qdrant sends: {"result": ..., "status": "ok", "time": t} or
{"status": {"error": "..."}, "time": t}. A request is handled the way Qdrant does it: the body is read first (format
errors, 400), then validated (422), then run (400 wrong input, 404 not found).
"""
from __future__ import annotations

import datetime
import json
import time
import uuid
from json.decoder import scanstring

from . import qfilter, qsearch
from .core import BadVector, Collection, Space, f32, higher_is_better

VERSIONS = ("1.18", "1.19", "1.20")
DISTANCES = {"Cosine": "cosine", "Dot": "dot", "Euclid": "euclid", "Manhattan": "manhattan"}
MAX_ID = 2 ** 64 - 1


class QError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class NotSimulated(Exception):
    """A request the simulator does not answer (rather than answer it wrongly)."""


def fmt(message: str) -> QError:
    return QError(400, "Format error in JSON body: " + message)


def wrong(message: str) -> QError:
    return QError(400, "Wrong input: " + message)


def not_found(message: str) -> QError:
    return QError(404, "Not found: " + message)


def invalid(field_errors: list) -> QError:
    return QError(422, "Validation error in JSON body: [" + ", ".join(field_errors) + "]")


# ---- numbers as Qdrant prints them -------------------------------------------------------------------------------
def short32(x: float) -> float:
    """The float32 nearest to x, as the shortest decimal that reads back to it (what Rust prints for an f32)."""
    v = f32(x)
    if v != v or v in (float("inf"), float("-inf")) or v == 0.0:
        return v
    for p in range(1, 10):
        s = float(f"{v:.{p}g}")
        if f32(s) == v:
            return s
    return v


# ---- point ids ---------------------------------------------------------------------------------------------------
def parse_id(value):
    """An id as Qdrant reads it: an unsigned 64-bit integer or a UUID in any form the uuid crate reads."""
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_ID:
        return value
    if isinstance(value, str):
        try:
            return str(uuid.UUID(value))
        except ValueError:
            pass
    raise fmt(f"value {_show(value)} is not a valid point ID, valid values are either an unsigned integer or a UUID")


def _show(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value == int(value) and abs(value) < 1e16:
        return repr(value)
    return json.dumps(value)


def id_order(pid):
    """Scroll order: numeric ids first, ascending, then UUIDs by their bytes."""
    return (0, pid, b"") if isinstance(pid, int) else (1, 0, uuid.UUID(pid).bytes)


# ---- where in the JSON text a value ends (serde's "at line 1 column N") ----------------------------------------
def _skip(raw: str, i: int) -> int:
    while i < len(raw) and raw[i] in " \t\r\n":
        i += 1
    return i


def value_end(raw: str, path: list) -> int | None:
    """The 0-based index just after the value at `path` (object keys) in the JSON text, or None."""
    dec = json.JSONDecoder()
    i = _skip(raw, 0)
    for depth, key in enumerate(path):
        if isinstance(key, int):
            if i >= len(raw) or raw[i] != "[":
                return None
            i = _skip(raw, i + 1)
            for _ in range(key):
                _, i = dec.raw_decode(raw, i)
                i = _skip(raw, i)
                i = _skip(raw, i + 1)          # the comma
            if depth == len(path) - 1:
                return dec.raw_decode(raw, i)[1]
            continue
        if i >= len(raw) or raw[i] != "{":
            return None
        i = _skip(raw, i + 1)
        found = False
        while i < len(raw) and raw[i] != "}":
            k, i = scanstring(raw, i + 1)
            i = _skip(raw, i)
            i = _skip(raw, i + 1)          # the colon
            start = i
            _, end = dec.raw_decode(raw, start)
            if k == key:
                if depth == len(path) - 1:
                    return end
                i, found = start, True
                break
            i = _skip(raw, end)
            if i < len(raw) and raw[i] == ",":
                i = _skip(raw, i + 1)
        if not found:
            return None
    return None


def end_column(raw: str) -> str:
    """The position of the last character of the body: where serde reports errors of the request as a whole."""
    lines = raw.split("\n")
    return f" at line {len(lines)} column {len(lines[-1])}"


def column(raw: str, path: list) -> str:
    end = value_end(raw, path)
    if end is None:
        return ""
    line = raw.count("\n", 0, end) + 1
    col = end - (raw.rfind("\n", 0, end) + 1) + 1
    return f" at line {line} column {col}"


# ---- the collection --------------------------------------------------------------------------------------------
class QCollection:
    def __init__(self, name: str, config: dict, vectors: dict, unnamed: bool, sparse: dict | None = None):
        self.name, self.config, self.vectors, self.unnamed = name, config, vectors, unnamed
        self.sparse = dict(sparse or {})
        self.spaces: dict = {}
        for n, v in vectors.items():
            dt = v.get("datatype")
            self.spaces[n] = qsearch.Space(n, "multi" if "multivector_config" in v else "dense",
                                           DISTANCES[v["distance"]], v["size"], normalize=dt != "uint8", datatype=dt)
        for n, v in self.sparse.items():
            self.spaces[n] = qsearch.Space(n, "sparse", "dot", idf=(v or {}).get("modifier") == "idf")
        dense = {n: Space(v["size"], "dot", normalize=False) for n, v in vectors.items()
                 if "multivector_config" not in v}          # stored as given: the front prepares them
        self.core = Collection(name, dense or {"": Space(1, "dot")})
        self.no_vectors = not vectors and not self.sparse
        self.stats = qsearch.SparseStats()
        self.op = 0
        self.versions: dict = {}
        self.payload_schema: dict = {}
        self.created = datetime.datetime.now(datetime.timezone.utc)

    def next_op(self) -> int:
        self.op += 1
        return self.op


class Simulator:
    """Qdrant in memory. `request()` answers in the process."""

    VERSIONS = VERSIONS

    def __init__(self, version: str = "1.20"):
        version = ".".join(str(version).lstrip("v").split(".")[:2])
        if version not in VERSIONS:
            raise ValueError(f"Qdrant {version} is not simulated: choose one of {', '.join(VERSIONS)}")
        self.version = version
        self.collections: dict[str, QCollection] = {}
        self.aliases: dict[str, str] = {}
        self.calls: list = []

    @property
    def major(self) -> tuple:
        return tuple(int(x) for x in self.version.split("."))

    # ---- entry -----------------------------------------------------------------------------------------------
    def request(self, method: str, path: str, body=None) -> tuple:
        started = time.perf_counter()
        self.calls.append((method, path))
        if isinstance(body, (bytes, bytearray)):
            body = body.decode()
        raw = body if isinstance(body, str) else (json.dumps(body) if body is not None else "")
        try:
            data = json.loads(raw) if raw.strip() else None
        except ValueError as e:
            data = None
            parse_error = e
        else:
            parse_error = None
        try:
            if parse_error is not None:
                raise fmt(f"{parse_error.msg} at line {parse_error.lineno} column {parse_error.colno}")
            status, result = self._route(method.upper(), path, data, raw)
            out = {"result": result, "status": "ok"}
        except QError as e:
            status, out = e.status, {"status": {"error": e.message}}
        out["time"] = round(time.perf_counter() - started, 6)
        return status, out

    def _route(self, method: str, path: str, data, raw: str):
        url, _, query = path.partition("?")
        params = dict(p.partition("=")[::2] for p in query.split("&") if p)
        parts = [p for p in url.split("/") if p]
        if parts == ["collections"] and method == "GET":
            return 200, {"collections": [{"name": n} for n in self.collections]}
        if parts == ["aliases"] and method == "GET":
            return 200, {"aliases": [{"alias_name": a, "collection_name": c} for a, c in self.aliases.items()]}
        if parts == ["collections", "aliases"] and method == "POST":
            return 200, self._alias_actions(data)
        if len(parts) < 2 or parts[0] != "collections":
            raise QError(404, "")
        name, rest = parts[1], parts[2:]
        if not rest:
            if method == "PUT":
                return self._create(name, data, raw)
            if method == "GET":
                return 200, self._info(self._get(name))
            if method == "DELETE":
                return 200, self._drop(name)
            if method == "PATCH":
                return 200, self._patch(name, data or {})
        if rest == ["exists"] and method == "GET":
            return 200, {"exists": name in self.collections or name in self.aliases}
        if rest == ["aliases"] and method == "GET":
            self._get(name)
            return 200, {"aliases": [{"alias_name": a, "collection_name": c} for a, c in self.aliases.items()
                                     if c == name]}
        self._check_filters(method, rest, data, raw)
        self._check_limits("/".join(rest), data)
        handler = {
            ("PUT", "points"): self._upsert, ("POST", "points"): self._retrieve,
            ("POST", "points/delete"): self._delete, ("POST", "points/payload"): self._set_payload,
            ("PUT", "points/payload"): self._overwrite_payload, ("POST", "points/payload/delete"): self._delete_keys,
            ("POST", "points/payload/clear"): self._clear_payload, ("POST", "points/scroll"): self._scroll,
            ("POST", "points/count"): self._count, ("POST", "points/search"): self._search,
            ("POST", "points/search/batch"): self._search_batch, ("POST", "points/query"): self._query,
            ("POST", "points/query/batch"): self._query_batch, ("PUT", "points/vectors"): self._update_vectors,
            ("POST", "points/vectors/delete"): self._delete_vectors, ("POST", "points/batch"): self._batch,
            ("PUT", "index"): self._create_index, ("POST", "points/recommend"): self._recommend_endpoint,
            ("POST", "points/recommend/batch"): self._recommend_batch,
            ("POST", "points/discover"): self._discover_endpoint, ("POST", "points/discover/batch"): self._discover_batch,
            ("POST", "points/search/groups"): self._search_groups, ("POST", "points/query/groups"): self._query_groups,
            ("POST", "points/recommend/groups"): self._recommend_groups, ("POST", "facet"): self._facet,
            ("POST", "points/search/matrix/pairs"): self._matrix_pairs,
            ("POST", "points/search/matrix/offsets"): self._matrix_offsets,
        }.get((method, "/".join(rest)))
        if handler is not None:
            return 200, handler(name, data or {}, params, raw)
        if len(rest) == 2 and rest[0] == "points" and method == "GET":
            return 200, self._get_point(name, rest[1])
        if len(rest) == 2 and rest[0] == "index" and method == "DELETE":
            c = self._get(name)
            c.payload_schema.pop(rest[1], None)
            c.next_op()                                # like creating one: two operation ids
            return 200, self._op_result(c, params)
        raise QError(404, "")

    REQUEST_NAMES = {"points/scroll": "scroll_request", "points/count": "count_request",
                     "points/search": "search_request", "points/query": "query_request",
                     "points/delete": "points_selector", "points/search/batch": "search_request",
                     "points/query/batch": "query_request"}

    def _check_limits(self, where: str, data):
        if not isinstance(data, dict):
            return
        if where.endswith("/groups"):
            for k in ("group_size", "limit"):
                if data.get(k) == 0:
                    raise invalid([f"search_group_request.group_request.{k}: value 0 invalid, must be 1 or larger"])
            return
        prefix = {"points/search": "search_request", "points/query": "internal",
                  "points/recommend": "recommend_request", "points/discover": "discover_request"}.get(where)
        if prefix and data.get("limit") == 0:
            raise invalid([f"{prefix}.limit: value 0 invalid, must be 1 or larger"])

    def _check_filters(self, method, rest, data, raw):
        if not isinstance(data, dict):
            return
        where = "/".join(rest)
        bodies = [(data, ["filter"])]
        if isinstance(data.get("searches"), list):
            bodies = [(s, ["searches", n, "filter"]) for n, s in enumerate(data["searches"]) if isinstance(s, dict)]
        for body, path in bodies:
            try:
                qfilter.check_filter(body.get("filter"), version=self.major)
            except qfilter.FilterError as e:
                if e.kind == "format":
                    raise fmt(e.message + column(raw, path)) from None
                raise invalid([f"{self.REQUEST_NAMES.get(where, 'request')}.{e.path}: {e.message}"]) from None

    # ---- collections -----------------------------------------------------------------------------------------
    def _get(self, name: str) -> QCollection:
        real = self.aliases.get(name, name)
        c = self.collections.get(real)
        if c is None:
            raise not_found(f"Collection `{name}` doesn't exist!")
        return c

    def _create(self, name: str, data, raw: str):
        data = data if isinstance(data, dict) else {}
        vectors = data.get("vectors", {})
        parsed = self._vectors_config(vectors)
        if parsed is None:
            raise fmt("data did not match any variant of untagged enum VectorsConfig" + column(raw, ["vectors"]))
        ef = (data.get("hnsw_config") or {}).get("ef_construct")
        if isinstance(ef, int) and ef < 4:
            raise invalid([f"hnsw_config.ef_construct: value {ef} invalid, must be 4 or larger"])
        if name in self.collections:
            raise QError(409, f"Wrong input: Collection `{name}` already exists!")
        cfg, unnamed = parsed
        if data.get("sparse_vectors") and not cfg:
            unnamed = False
        c = QCollection(name, data, cfg, unnamed, data.get("sparse_vectors"))
        self.collections[name] = c
        return 200, True

    @staticmethod
    def _one_params(v):
        if not isinstance(v, dict) or "size" not in v or "distance" not in v:
            return None
        size = v["size"]
        if not isinstance(size, int) or isinstance(size, bool) or size < 1 or v["distance"] not in DISTANCES:
            return None
        return {"size": size, "distance": v["distance"],
                **{k: x for k, x in v.items() if k not in ("size", "distance")}}

    def _vectors_config(self, vectors):
        one = self._one_params(vectors)
        if one is not None:
            return {"": one}, True
        if not isinstance(vectors, dict):
            return None
        out = {}
        for k, v in vectors.items():
            p = self._one_params(v)
            if p is None:
                return None
            out[k] = p
        return out, False

    def _patch(self, name: str, data: dict) -> bool:
        c = self._get(name)
        cfg = c.config
        for k in ("optimizers_config", "hnsw_config", "wal_config"):
            if isinstance(data.get(k), dict):
                cfg[k] = {**(cfg.get(k) or {}), **data[k]}
        for k, v in (data.get("params") or {}).items():
            cfg[k] = v
        if "quantization_config" in data:
            cfg["quantization_config"] = data["quantization_config"]
        for vname, upd in (data.get("vectors") or {}).items():
            if vname not in c.vectors:
                raise wrong(f"Not existing vector name error: {vname}")
            for k, v in (upd or {}).items():
                old = c.vectors[vname].get(k)
                c.vectors[vname][k] = {**old, **v} if isinstance(old, dict) and isinstance(v, dict) else v
        for sname, upd in (data.get("sparse_vectors") or {}).items():
            c.sparse[sname] = {**(c.sparse.get(sname) or {}), **(upd or {})}
        if any(k in data for k in ("optimizers_config", "hnsw_config", "vectors")):
            c.patched = True
        return True

    def _info(self, c: QCollection) -> dict:
        cfg = c.config
        if c.unnamed:
            vectors = dict(c.vectors[""])
        else:
            vectors = {n: dict(v) for n, v in c.vectors.items()}
        hnsw = {"m": 16, "ef_construct": 100, "full_scan_threshold": 10000, "max_indexing_threads": 0,
                "on_disk": False, **(cfg.get("hnsw_config") or {})}
        opt = {"deleted_threshold": 0.2, "vacuum_min_vector_number": 1000, "default_segment_number": 0,
               "max_segment_size": None, "memmap_threshold": None, "indexing_threshold": 10000,
               "flush_interval_sec": 5, "max_optimization_threads": None, "prevent_unoptimized": None,
               **(cfg.get("optimizers_config") or {})}
        wal = {"wal_capacity_mb": 32, "wal_segments_ahead": 0, "wal_retain_closed": 1, **(cfg.get("wal_config") or {})}
        params = {"vectors": vectors, "shard_number": cfg.get("shard_number", 1),
                  "replication_factor": cfg.get("replication_factor", 1),
                  "write_consistency_factor": cfg.get("write_consistency_factor", 1),
                  "on_disk_payload": cfg.get("on_disk_payload", True)}
        if c.sparse:
            params["sparse_vectors"] = {k: dict(v or {}) for k, v in c.sparse.items()}
        segments = (cfg.get("optimizers_config") or {}).get("default_segment_number") or 4
        status = "green"
        if getattr(c, "patched", False):
            if self.major >= (1, 19):
                segments = min(segments, 3)
            else:
                status = "yellow"
        out = {"status": status, "optimizer_status": "ok", "indexed_vectors_count": 0,
               "points_count": len(c.core.points), "segments_count": segments,
               "config": {"params": params, "hnsw_config": hnsw, "optimizer_config": opt, "wal_config": wal,
                          "quantization_config": cfg.get("quantization_config")},
               "payload_schema": {k: {**v, "points": self._indexed_points(c, k, v.get("data_type"))}
                                  for k, v in c.payload_schema.items()},
               "update_queue": {"length": 0}}
        if self.major >= (1, 20):
            out["created_at"] = c.created.strftime("%Y-%m-%dT%H:%M:%S.") + f"{c.created.microsecond // 1000:03d}Z"
        return out

    @staticmethod
    def _indexed_points(c: QCollection, key: str, kind) -> int:
        """Points with at least one value of the index's type under the key."""
        def fits(v):
            if kind in ("keyword", "text"):
                return isinstance(v, str)
            if kind == "integer":
                return isinstance(v, int) and not isinstance(v, bool)
            if kind == "float":
                return isinstance(v, (int, float)) and not isinstance(v, bool)
            if kind == "bool":
                return isinstance(v, bool)
            if kind == "geo":
                return isinstance(v, dict) and "lat" in v and "lon" in v
            if kind == "datetime":
                return qfilter.parse_datetime(v) is not None
            if kind == "uuid":
                try:
                    uuid.UUID(v)
                    return True
                except (ValueError, TypeError, AttributeError):
                    return False
            return True
        return sum(1 for p in c.core.points.values() if any(fits(v) for v in qfilter.values(p.payload, key)))

    def _drop(self, name: str) -> bool:
        if name not in self.collections:
            return False
        del self.collections[name]
        for a in [a for a, n in self.aliases.items() if n == name]:
            del self.aliases[a]
        return True

    def _alias_actions(self, data) -> bool:
        actions = (data or {}).get("actions", [])
        staged = dict(self.aliases)
        for act in actions:
            if "create_alias" in act:
                a = act["create_alias"]
                if a["collection_name"] not in self.collections:
                    raise not_found(f"Collection `{a['collection_name']}` does not exist" if self.major >= (1, 19)
                                    else f"Collection `{a['collection_name']}` doesn't exist!")
                staged[a["alias_name"]] = a["collection_name"]
            elif "delete_alias" in act:
                staged.pop(act["delete_alias"]["alias_name"], None)      # a missing alias is not an error
            elif "rename_alias" in act:
                a = act["rename_alias"]
                if a["old_alias_name"] not in staged:
                    raise not_found(f"Alias {a['old_alias_name']} does not exist" + ("" if self.major >= (1, 19) else "s!"))
                staged[a["new_alias_name"]] = staged.pop(a["old_alias_name"])
            else:
                raise NotSimulated(f"alias action {list(act)}")
        self.aliases = staged
        return True

    # ---- writing points --------------------------------------------------------------------------------------
    def _op_result(self, c: QCollection, params: dict, op: int | None = None) -> dict:
        op = c.next_op() if op is None else op
        return {"operation_id": op, "status": "completed" if params.get("wait") == "true" else "acknowledged"}

    def _point_vectors(self, c: QCollection, vector, where: str) -> dict:
        """The vectors of one point as {space: list}, checked against the collection."""
        if vector is None:
            return {}
        if isinstance(vector, list):
            if not vector:
                raise invalid([f"{where}.vector: dense vector must not be empty"])
            if not c.unnamed:
                raise wrong("Not existing vector name error: ")
            return {"": vector}
        if isinstance(vector, dict):
            if c.unnamed and set(vector) - {""}:
                raise wrong(f"Not existing vector name error: {next(k for k in vector if k)}")
            for k, v in vector.items():
                if isinstance(v, list) and not v:
                    raise invalid([f"{where}.vector.{k}: dense vector must not be empty"])
                if k not in c.spaces:
                    raise wrong(f"Not existing vector name error: {k}")
            return dict(vector)
        raise fmt("data did not match any variant of untagged enum VectorStruct")

    def _check_dims(self, c: QCollection, vectors: dict):
        self._stored(c, vectors)

    def _stored(self, c: QCollection, vectors: dict) -> tuple:
        """({dense name: stored row}, {multi or sparse name: stored value}), every vector checked."""
        dense, special = {}, {}
        for k, v in vectors.items():
            sp = c.spaces[k]
            if sp.kind == "sparse":
                if not isinstance(v, dict):
                    raise wrong(f"Conversion between sparse and regular vectors failed for vector {k}")
                special[k] = qsearch.Sparse(v.get("indices", []), v.get("values", []))
                continue
            if isinstance(v, dict):
                raise wrong(f"Conversion between sparse and regular vectors failed for vector {k}")
            rows = v if v and isinstance(v[0], list) else [v]
            for r in rows:
                if len(r) != sp.size:
                    raise wrong(f"Vector dimension error: expected dim: {sp.size}, got {len(r)}")
            if sp.kind == "multi":
                special[k] = sp.stored_multi(rows)
            elif len(rows) > 1 or (v and isinstance(v[0], list)):
                raise wrong(f"Conversion between multi and regular vectors failed for vector {k}")
            else:
                dense[k] = list(sp.prepare_row(rows[0]))
        return dense, special

    def _parse_points(self, c: QCollection, data: dict) -> list:
        if "points" in data:
            raw_points = data["points"]
            items = []
            for p in raw_points:
                items.append((p.get("id"), p.get("vector"), p.get("payload")))
            label = "points[{}].vector"
        elif "batch" in data:
            b = data["batch"]
            ids, vecs, pays = b.get("ids", []), b.get("vectors"), b.get("payloads")
            columns = list(vecs.values()) if isinstance(vecs, dict) else [vecs]
            for col in columns:
                if isinstance(col, list) and any(x is None for x in col):
                    raise fmt("data did not match any variant of untagged enum BatchVectorStruct")
                if isinstance(col, list) and len(col) != len(ids):
                    raise invalid([f"batch.batch: number of ids and vectors must be equal ({len(ids)} != {len(col)})"])
            if isinstance(pays, list) and len(pays) != len(ids):
                raise invalid([f"batch.batch: number of ids and payloads must be equal ({len(ids)} != {len(pays)})"])
            if isinstance(vecs, dict):
                vecs = [{k: v[i] for k, v in vecs.items()} for i in range(len(ids))]
            items = [(i, (vecs or [None] * len(ids))[n], (pays or [None] * len(ids))[n]) for n, i in enumerate(ids)]
            label = "batch.vectors[{}]"
        else:
            raise fmt("data did not match any variant of untagged enum PointInsertOperations")
        ids = [parse_id(i) for i, _, _ in items]
        errors = []
        for n, (_, v, _) in enumerate(items):
            if isinstance(v, list) and not v:
                errors.append(label.format(n) + ".vector: dense vector must not be empty")
        if errors:
            raise invalid(errors)
        out = []
        for n, (pid, (_, v, pay)) in enumerate(zip(ids, items)):
            vectors = self._point_vectors(c, v, label.format(n))
            self._check_dims(c, vectors)
            out.append((pid, vectors, pay if isinstance(pay, dict) else {}))
        return out

    def _upsert(self, name, data, params, raw):
        c = self._get(name)
        items = self._parse_points(c, data)
        staged = [(pid, *self._stored(c, vectors), pay) for pid, vectors, pay in items]
        try:
            c.core.upsert([(pid, dense, pay) for pid, dense, _, pay in staged])
        except BadVector as e:
            raise wrong(f"Vector dimension error: expected dim: {e.expected}, got {e.got}") from None
        for pid, _, special, _ in staged:
            c.core.points[pid].vectors.update(special)
            for k, v in special.items():
                if isinstance(v, qsearch.Sparse):
                    c.stats.add(k, v)
        op = c.next_op()
        for pid, _, _ in items:
            c.versions[pid] = op
        return self._op_result(c, params, op)

    def _selected_ids(self, c: QCollection, data: dict) -> list:
        if "points" in data:
            return [pid for pid in (parse_id(i) for i in data["points"]) if pid in c.core.points]
        if "filter" in data:
            pred = qfilter.compile_filter(data["filter"], c.payload_schema, self.major)
            return [p.id for p in c.core.points.values() if pred(p)]
        raise fmt("data did not match any variant of untagged enum PointsSelector")

    def _touch(self, c: QCollection, ids: list, op: int):
        for pid in ids:
            c.versions[pid] = op

    def _delete(self, name, data, params, raw):
        c = self._get(name)
        ids = self._selected_ids(c, data)
        c.core.delete(ids)
        for pid in ids:
            c.versions.pop(pid, None)
        return self._op_result(c, params)

    def _payload_targets(self, c: QCollection, data: dict) -> tuple:
        """(points that exist, the first id that does not). Real Qdrant changes the points that exist and then
        answers 404 for the first missing one; the operation id is used either way."""
        if "points" in data:
            ids = [parse_id(i) for i in data["points"]]
            missing = next((pid for pid in ids if pid not in c.core.points), None)
            return [pid for pid in ids if pid in c.core.points], missing
        return self._selected_ids(c, data), None

    def _finish(self, c: QCollection, params: dict, ids: list, missing) -> dict:
        res = self._op_result(c, params)
        self._touch(c, ids, res["operation_id"])
        if missing is not None:
            raise not_found(f"No point with id {missing} found")
        return res

    def _set_payload(self, name, data, params, raw):
        c = self._get(name)
        ids, missing = self._payload_targets(c, data)
        for pid in ids:
            if data.get("key"):
                qfilter.set_at(c.core.points[pid].payload, data["key"], data.get("payload") or {})
            else:
                c.core.set_payload(pid, data.get("payload") or {})
        return self._finish(c, params, ids, missing)

    def _overwrite_payload(self, name, data, params, raw):
        c = self._get(name)
        ids, missing = self._payload_targets(c, data)
        for pid in ids:
            c.core.set_payload(pid, data.get("payload") or {}, replace=True)
        return self._finish(c, params, ids, missing)

    def _delete_keys(self, name, data, params, raw):
        c = self._get(name)
        ids, missing = self._payload_targets(c, data)
        for pid in ids:
            for key in data.get("keys", []):
                qfilter.delete_key(c.core.points[pid].payload, key)
        return self._finish(c, params, ids, missing)

    def _clear_payload(self, name, data, params, raw):
        c = self._get(name)
        ids, missing = self._payload_targets(c, data)
        for pid in ids:
            c.core.points[pid].payload = {}
        return self._finish(c, params, ids, missing)

    def _update_vectors(self, name, data, params, raw):
        c = self._get(name)
        staged, missing = [], None
        for n, p in enumerate(data.get("points", [])):
            pid = parse_id(p.get("id"))
            if pid not in c.core.points:
                missing = pid if missing is None else missing
                continue
            vectors = self._point_vectors(c, p.get("vector"), f"points[{n}].vector")
            self._check_dims(c, vectors)
            staged.append((pid, vectors))
        for pid, vectors in staged:
            old = c.core.points[pid]
            dense, special = self._stored(c, vectors)
            c.core.upsert([(pid, dense, old.payload)], merge_vectors=True)
            c.core.points[pid].vectors.update(special)
        return self._finish(c, params, [pid for pid, _ in staged], missing)

    def _delete_vectors(self, name, data, params, raw):
        c = self._get(name)
        if "points" in data:
            ids = [parse_id(i) for i in data["points"]]
            missing = next((pid for pid in ids if pid not in c.core.points), None)
            ids = [pid for pid in ids if pid in c.core.points]
        else:
            ids, missing = self._selected_ids(c, data), None
        names = data.get("vector", data.get("vectors", []))
        for n in names:
            if n not in c.spaces:
                raise wrong(f"Not existing vector name error: {n}")
        for pid in ids:
            p = c.core.points[pid]
            for n in names:
                p.vectors.pop(n, None)
        return self._finish(c, params, ids, missing)

    def _batch(self, name, data, params, raw):
        out = []
        for op in data.get("operations", []):
            (kind, body), = op.items()
            fn = {"upsert": self._upsert, "delete": self._delete, "set_payload": self._set_payload,
                  "overwrite_payload": self._overwrite_payload, "delete_payload": self._delete_keys,
                  "clear_payload": self._clear_payload, "update_vectors": self._update_vectors,
                  "delete_vectors": self._delete_vectors}.get(kind)
            if fn is None:
                raise NotSimulated(f"batch operation {kind}")
            out.append(fn(name, body, params, ""))
        return out

    def _create_index(self, name, data, params, raw):
        c = self._get(name)
        schema = data.get("field_schema")
        kind = schema if isinstance(schema, str) else (schema or {}).get("type")
        shown = dict(schema) if isinstance(schema, dict) else None
        if shown is not None and kind == "integer":
            shown.setdefault("is_principal", None)
        c.payload_schema[data.get("field_name")] = {"data_type": kind, **({"params": shown} if shown else {})}
        c.next_op()                                    # recorded: creating an index takes two operation ids
        return self._op_result(c, params)

    # ---- reading points --------------------------------------------------------------------------------------
    def _render(self, c: QCollection, point, *, with_payload, with_vector, score=None, version=None) -> dict:
        out = {"id": point.id}
        if version is not None:
            out["version"] = version
        if score is not None:
            out["score"] = score
        payload = qfilter.select_payload(point.payload, with_payload)
        if payload is not None:
            out["payload"] = payload
        vec = self._render_vectors(c, point, with_vector)
        if vec is not None:
            out["vector"] = vec
        return out

    @staticmethod
    def _render_vectors(c: QCollection, point, with_vector):
        if with_vector is None or with_vector is False:
            return None
        if c.no_vectors:
            return {}

        def show(n, v):
            kind = c.spaces[n].kind
            if kind == "sparse":
                return v.as_dict()
            if kind == "multi":
                return [[short32(x) for x in r] for r in v]
            return [short32(x) for x in v]
        if c.unnamed and not c.sparse:
            v = point.vectors.get("")
            return show("", v) if v is not None else {}
        names = list(c.spaces) if with_vector is True else with_vector
        return {n: show(n, point.vectors[n]) for n in names if n in point.vectors and n in c.spaces}

    def _get_point(self, name, raw_id):
        c = self._get(name)
        try:
            pid = parse_id(int(raw_id) if raw_id.isdigit() else raw_id)
        except QError:
            raise wrong(f'Can not recognize "{raw_id}" as point id') from None
        p = c.core.points.get(pid)
        if p is None:
            raise not_found(f"Point with id {raw_id} does not exists!")
        return self._render(c, p, with_payload=True, with_vector=True)

    def _retrieve(self, name, data, params, raw):
        c = self._get(name)
        ids = [parse_id(i) for i in data.get("ids", [])]
        out, seen = [], set()
        for pid in ids:
            p = c.core.points.get(pid)
            if p is not None and pid not in seen:
                seen.add(pid)
                out.append(self._render(c, p, with_payload=data.get("with_payload", False),
                                        with_vector=data.get("with_vector", False)))
        return out

    def _scroll(self, name, data, params, raw):
        c = self._get(name)
        pred = qfilter.compile_filter(data.get("filter"), c.payload_schema, self.major)
        limit = data.get("limit", 10)
        if data.get("order_by") is not None:
            return self._scroll_ordered(c, data, pred, limit)
        pts = sorted((p for p in c.core.points.values() if pred(p)), key=lambda p: id_order(p.id))
        if data.get("offset") is not None:
            start = id_order(parse_id(data["offset"]))
            pts = [p for p in pts if id_order(p.id) >= start]
        page, rest = pts[:limit], pts[limit:]
        return {"points": [self._render(c, p, with_payload=data.get("with_payload", True),
                                        with_vector=data.get("with_vector", False)) for p in page],
                "next_page_offset": rest[0].id if rest else None}

    def _scroll_ordered(self, c: QCollection, data: dict, pred, limit: int) -> dict:
        ob = data["order_by"]
        key = ob if isinstance(ob, str) else ob.get("key")
        index = c.payload_schema.get(key) or {}
        kind = index.get("data_type")
        if kind not in ("integer", "float", "datetime"):
            raise wrong(f"No range index for `order_by` key: `{key}`. Please create one to use `order_by`. Check "
                        "https://qdrant.tech/documentation/concepts/indexing/#payload-index to see which payload schemas "
                        "support Range conditions")
        if data.get("offset") is not None:
            raise wrong("Cannot use an `offset` when using `order_by`. The alternative for paging is to use "
                        "`order_by.start_from` and a filter to exclude the IDs that you've already seen for the "
                        "`order_by.start_from` value")

        rows = self._ordered_rows(c, data, pred)
        out = []
        for ov, p in rows[:limit]:
            item = self._render(c, p, with_payload=data.get("with_payload", True),
                                with_vector=data.get("with_vector", False))
            item["order_value"] = ov
            out.append(item)
        return {"points": out, "next_page_offset": None}

    def _ordered_rows(self, c: QCollection, data: dict, pred) -> list:
        ob = data["order_by"]
        ob = {"key": ob} if isinstance(ob, str) else ob
        key, desc = ob.get("key"), ob.get("direction", "asc") == "desc"
        kind = (c.payload_schema.get(key) or {}).get("data_type")

        def value_of(v):
            if kind == "datetime":
                return qfilter.parse_datetime(v) if isinstance(v, str) else None
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            if kind == "integer":
                return v if isinstance(v, int) else None
            return float(v)
        rows = []
        for p in c.core.points.values():
            if not pred(p):
                continue
            for v in qfilter.values(p.payload, key):
                ov = value_of(v)
                if ov is not None:
                    rows.append((ov, p))
        start = ob.get("start_from")
        if start is not None:
            s = qfilter.parse_datetime(start) if isinstance(start, str) else start
            rows = [r for r in rows if (r[0] <= s if desc else r[0] >= s)]
        rows.sort(key=lambda r: (-r[0] if desc else r[0], id_order(r[1].id)))
        return rows

    def _count(self, name, data, params, raw):
        c = self._get(name)
        return {"count": c.core.count(qfilter.compile_filter(data.get("filter"), c.payload_schema, self.major))}

    # ---- searching -------------------------------------------------------------------------------------------
    def _space(self, c: QCollection, name) -> qsearch.Space:
        sp = c.spaces.get("" if name is None else name)
        if sp is None:
            raise wrong(f"Not existing vector name error: {name or ''}")
        return sp

    def _prepare(self, sp: qsearch.Space, value):
        """A query value for a space: a dense row, multi rows or a sparse vector."""
        if sp.kind == "sparse":
            if not isinstance(value, dict):
                raise wrong(f"Conversion between sparse and regular vectors failed for vector {sp.name}")
            return qsearch.Sparse(value.get("indices", []), value.get("values", []))
        if isinstance(value, dict):
            raise wrong(f"Conversion between sparse and regular vectors failed for vector {sp.name}")
        if not isinstance(value, list):
            raise NotSimulated(f"query value {type(value).__name__}")
        rows = value if value and isinstance(value[0], list) else [value]
        for r in rows:
            if len(r) != sp.size:
                raise wrong(f"Vector dimension error: expected dim: {sp.size}, got {len(r)}")
        if len(rows) > 1 or (value and isinstance(value[0], list)):
            if sp.kind != "multi":
                raise wrong(f"Conversion between multi and regular vectors failed for vector {sp.name}")
            return [sp.prepare_row(r) for r in rows]
        return sp.prepare_row(rows[0])

    def _lookup(self, lookup) -> QCollection:
        name = lookup.get("collection") if isinstance(lookup, dict) else lookup
        real = self.aliases.get(name, name)
        c = self.collections.get(real)
        if c is None:
            raise not_found(f"Collection {name} not found")
        return c

    def _example(self, c: QCollection, sp: qsearch.Space, ex, lookup):
        """(prepared vector, id to leave out of the results or None) for a vector or a point id."""
        if isinstance(ex, (list, dict)):
            return self._prepare(sp, ex), None
        pid = parse_id(ex)
        src, name = c, sp.name
        if lookup:
            src = self._lookup(lookup)
            name = lookup.get("vector", sp.name) if isinstance(lookup, dict) else sp.name
            name = name if name is not None else ""
        p = src.core.points.get(pid)
        if p is None:
            raise not_found(f"No point with id {pid} found")
        if name not in p.vectors:
            raise wrong(f"Vector {name or 'default'} not found in point {pid}")
        return p.vectors[name], (None if lookup else pid)

    def _rank(self, c: QCollection, sp: qsearch.Space, query, q: dict, *, exclude=(), candidates=None,
              scorer=None, limit=True) -> list:
        """Scored points, best first: [(point, shown score)], after filter, threshold, offset and limit."""
        pred = qfilter.compile_filter(q.get("filter"), c.payload_schema, self.major)
        rows = []
        for p in (candidates if candidates is not None else list(c.core.points.values())):
            if p.id in exclude or not pred(p):
                continue
            if scorer is not None:
                got = scorer(p)
            else:
                stored = p.vectors.get(sp.name)
                got = sp.score(stored, query, c.stats) if stored is not None else None
            if got is not None:
                rows.append((got[0], got[1], p))
        rows.sort(key=lambda r: (-r[0], id_order(r[2].id)))
        t = q.get("score_threshold")
        if t is not None:
            similar = scorer is not None or sp.kind == "sparse" or higher_is_better(sp.metric)
            rows = [r for r in rows if (r[1] > t if similar else r[1] < t)]
        if limit:
            off = q.get("offset") or 0
            rows = rows[off:off + q.get("limit", 10)]
        return [(p, short32(s)) for _, s, p in rows]

    def _hit(self, c: QCollection, q: dict, p, score, version=None, payload_default=False) -> dict:
        return self._render(c, p, with_payload=q.get("with_payload", payload_default),
                            with_vector=q.get("with_vector", False), score=score,
                            version=c.versions.get(p.id, 0) if version is None else version)

    def _search_vector(self, c: QCollection, vector, raw: str):
        if isinstance(vector, dict) and "vector" in vector:
            sp = self._space(c, vector.get("name"))
            value = vector["vector"]
        else:
            sp = self._space(c, "")
            value = vector
        if isinstance(value, list) and value and isinstance(value[0], list):
            raise fmt("data did not match any variant of untagged enum NamedVectorStruct" + end_column(raw))
        return sp, self._prepare(sp, value)

    def _search(self, name, data, params, raw):
        c = self._get(name)
        sp, qv = self._search_vector(c, data.get("vector"), raw)
        return [self._hit(c, data, p, s) for p, s in self._rank(c, sp, qv, data)]

    def _search_batch(self, name, data, params, raw):
        c = self._get(name)
        out = []
        for s in data.get("searches", []):
            sp, qv = self._search_vector(c, s.get("vector"), raw)
            out.append([self._hit(c, s, p, sc) for p, sc in self._rank(c, sp, qv, s)])
        return out

    def _query_hits(self, c: QCollection, q: dict) -> list:
        out = []
        for row in self._run_query(c, q):
            hit = self._hit(c, q, row[0], row[1], row[2])
            if len(row) > 3:
                hit["order_value"] = row[3]
            out.append(hit)
        return out

    def _query(self, name, data, params, raw):
        c = self._get(name)
        return {"points": self._query_hits(c, data)}

    def _query_batch(self, name, data, params, raw):
        c = self._get(name)
        return [{"points": self._query_hits(c, q)} for q in data.get("searches", [])]

    def _run_query(self, c: QCollection, q: dict, candidates=None, limit=True) -> list:
        """[(point, score, version or None)] for one query of the query API, prefetches first."""
        lists = None
        pre = q.get("prefetch")
        if pre:
            lists = [self._run_query(c, p, candidates) for p in (pre if isinstance(pre, list) else [pre])]
            pool: dict = {}
            for found in lists:
                for p, *_ in found:
                    pool.setdefault(p.id, p)
            candidates = list(pool.values())
        query = q.get("query")
        using, lookup = q.get("using"), q.get("lookup_from")
        if isinstance(query, dict) and "nearest" in query:
            query = query["nearest"]
        if isinstance(query, dict) and ("fusion" in query or "rrf" in query):
            ranked = [[(r[0].id, r[1]) for r in found] for found in (lists or [])]
            if "rrf" in query:
                fused = qsearch.rrf_k(ranked, int((query["rrf"] or {}).get("k", 2)))
            else:
                fused = (qsearch.rrf if query["fusion"] == "rrf" else qsearch.dbsf)(ranked)
            byid = {p.id: p for p in candidates or []}
            scored = {pid: (s, s) for pid, s in fused.items()}
            return [(p, s, None) for p, s in self._rank(c, None, None, q, candidates=[byid[i] for i in scored],
                                                         scorer=lambda p: scored[p.id], limit=limit)]
        if isinstance(query, dict) and "formula" in query:
            prior = {r[0].id: r[1] for found in (lists or []) for r in found}
            defaults = query.get("defaults") or {}

            def scorer(p):
                pred = None

                def matches(cond):
                    nonlocal pred
                    return qfilter.compile_filter({"must": [cond]}, c.payload_schema, self.major)(p)
                try:
                    s = qsearch.formula(query["formula"], prior.get(p.id, 0.0), p.payload, defaults, matches,
                                        lambda k: qfilter.values(p.payload, k), qfilter.parse_datetime)
                except qsearch.FormulaError as e:
                    raise wrong(str(e)) from None
                return s, s
            return [(p, s, None) for p, s in self._rank(c, None, None, q, candidates=candidates or [],
                                                         scorer=scorer, limit=limit)]
        if query is None:
            if candidates is not None:
                rows = [(r[0], r[1]) for found in lists for r in found]
                return [(p, s, None) for p, s in rows][:q.get("limit", 10)]
            pred = qfilter.compile_filter(q.get("filter"), c.payload_schema, self.major)
            pts = sorted((p for p in c.core.points.values() if pred(p)), key=lambda p: id_order(p.id))
            off = q.get("offset") or 0
            return [(p, 1.0, 0) for p in pts[off:off + q.get("limit", 10)]]
        if isinstance(query, dict) and "order_by" in query:
            ob = query["order_by"]
            key = ob if isinstance(ob, str) else ob.get("key")
            if (c.payload_schema.get(key) or {}).get("data_type") not in ("integer", "float", "datetime"):
                raise wrong(f"No range index for `order_by` key: `{key}`. Please create one to use `order_by`. "
                            "Check https://qdrant.tech/documentation/concepts/indexing/#payload-index to see which "
                            "payload schemas support Range conditions")
            fake = {**q, "order_by": ob, "with_payload": True}
            pred = qfilter.compile_filter(q.get("filter"), c.payload_schema, self.major)
            rows = self._ordered_rows(c, fake, pred)
            off = q.get("offset") or 0
            return [(p, 1.0, 0, ov) for ov, p in rows[off:off + q.get("limit", 10)]]
        sp = self._space(c, using)
        if isinstance(query, dict) and "recommend" in query:
            return self._recommend(c, sp, query["recommend"], q, lookup, candidates, limit)
        if isinstance(query, dict) and ("discover" in query or "context" in query):
            return self._discover(c, sp, query, q, lookup, candidates, limit)
        if isinstance(query, dict) and not ("indices" in query and sp.kind == "sparse"):
            raise NotSimulated(f"query {sorted(query)}")
        vec, leave_out = self._example(c, sp, query, lookup)
        exclude = {leave_out} if leave_out is not None else set()
        return [(p, s, None) for p, s in self._rank(c, sp, vec, q, exclude=exclude, candidates=candidates,
                                                     limit=limit)]

    def _examples(self, c, sp, items, lookup):
        vecs, ids = [], set()
        for ex in items or []:
            v, pid = self._example(c, sp, ex, lookup)
            vecs.append(v)
            if pid is not None:
                ids.add(pid)
        return vecs, ids

    def _recommend(self, c, sp, rec: dict, q: dict, lookup, candidates, limit) -> list:
        strategy = rec.get("strategy", "average_vector")
        pos, pids = self._examples(c, sp, rec.get("positive"), lookup)
        neg, nids = self._examples(c, sp, rec.get("negative"), lookup)
        exclude = pids | nids
        if strategy == "average_vector":
            if not pos:
                raise wrong(("Validation failed: " if self.major >= (1, 19) else "")
                            + "Positive vectors should not be empty with `average` strategy")
            avg = [sum(col) / len(pos) for col in zip(*pos)]
            if neg:
                avg_n = [sum(col) / len(neg) for col in zip(*neg)]
                avg = [2 * a - b for a, b in zip(avg, avg_n)]
            qv = sp.prepare_row(avg) if sp.kind == "dense" else avg
            return [(p, s, None) for p, s in self._rank(c, sp, qv, q, exclude=exclude, candidates=candidates,
                                                         limit=limit)]

        def scorer(p):
            stored = p.vectors.get(sp.name)
            if stored is None:
                return None
            ps = [sp.similarity(stored, e, c.stats) for e in pos]
            ns = [sp.similarity(stored, e, c.stats) for e in neg]
            if strategy == "sum_scores":
                s = sum(ps) - sum(ns)
            elif not ps or (ns and max(ns) >= max(ps)):
                s = -qsearch.sigma(max(ns))
            else:
                s = qsearch.sigma(max(ps))
            return s, s
        return [(p, s, None) for p, s in self._rank(c, sp, None, q, exclude=exclude, candidates=candidates,
                                                     scorer=scorer, limit=limit)]

    def _discover(self, c, sp, query: dict, q: dict, lookup, candidates, limit) -> list:
        spec = query.get("discover") or {}
        pairs_raw = spec.get("context", []) if "discover" in query else query.get("context", [])
        pairs_raw = pairs_raw if isinstance(pairs_raw, list) else [pairs_raw]
        exclude, pairs = set(), []
        for pair in pairs_raw:
            (pv, pid), (nv, nid) = self._example(c, sp, pair["positive"], lookup), \
                self._example(c, sp, pair["negative"], lookup)
            exclude |= {i for i in (pid, nid) if i is not None}
            pairs.append((pv, nv))
        target = None
        if "discover" in query:
            target, tid = self._example(c, sp, spec.get("target"), lookup)
            if tid is not None:
                exclude.add(tid)

        def scorer(p):
            stored = p.vectors.get(sp.name)
            if stored is None:
                return None
            if target is None:
                s = sum(min(sp.context_similarity(stored, a, c.stats) - sp.context_similarity(stored, b, c.stats)
                            - qsearch.EPSILON, 0.0) for a, b in pairs)
                return s, s
            rank = 0
            for a, b in pairs:
                d = sp.similarity(stored, a, c.stats) - sp.similarity(stored, b, c.stats)
                rank += (d > 0) - (d < 0)
            s = rank + qsearch.sigma(sp.similarity(stored, target, c.stats))
            return s, s
        return [(p, s, None) for p, s in self._rank(c, sp, None, q, exclude=exclude, candidates=candidates,
                                                     scorer=scorer, limit=limit)]

    # ---- the older endpoints ------------------------------------------------------------------------------------
    @staticmethod
    def _as_recommend(r: dict) -> dict:
        q = {k: v for k, v in r.items() if k not in ("positive", "negative", "strategy")}
        q["query"] = {"recommend": {"positive": r.get("positive", []), "negative": r.get("negative", []),
                                    "strategy": r.get("strategy", "average_vector")}}
        return q

    @staticmethod
    def _as_discover(r: dict) -> dict:
        q = {k: v for k, v in r.items() if k not in ("target", "context")}
        if r.get("target") is not None:
            q["query"] = {"discover": {"target": r["target"], "context": r.get("context", [])}}
        else:
            q["query"] = {"context": r.get("context", [])}
        return q

    def _recommend_endpoint(self, name, data, params, raw):
        c = self._get(name)
        q = self._as_recommend(data)
        return [self._hit(c, q, r[0], r[1]) for r in self._run_query(c, q)]

    def _recommend_batch(self, name, data, params, raw):
        c = self._get(name)
        out = []
        for r in data.get("searches", []):
            q = self._as_recommend(r)
            out.append([self._hit(c, q, r[0], r[1]) for r in self._run_query(c, q)])
        return out

    def _discover_endpoint(self, name, data, params, raw):
        c = self._get(name)
        q = self._as_discover(data)
        return [self._hit(c, q, r[0], r[1]) for r in self._run_query(c, q)]

    def _discover_batch(self, name, data, params, raw):
        c = self._get(name)
        out = []
        for r in data.get("searches", []):
            q = self._as_discover(r)
            out.append([self._hit(c, q, r[0], r[1]) for r in self._run_query(c, q)])
        return out

    # ---- groups --------------------------------------------------------------------------------------------------
    def _grouped(self, c: QCollection, q: dict, rows: list) -> dict:
        key, size, most = q.get("group_by"), q.get("group_size", 3), q.get("limit", 10)
        groups: dict = {}
        for p, s, v, *_ in rows:
            seen = set()
            for val in qfilter.values(p.payload, key):
                if isinstance(val, bool) or not isinstance(val, (str, int)):
                    continue
                k = (isinstance(val, str), val)
                if k in seen:
                    continue
                seen.add(k)
                g = groups.get(k)
                if g is None:
                    if len(groups) >= most:
                        continue
                    g = groups[k] = {"hits": [], "id": val}
                if len(g["hits"]) < size:
                    g["hits"].append(self._hit(c, q, p, s, v))
        out = list(groups.values())
        lookup = q.get("with_lookup")
        if lookup:
            spec = {"collection": lookup} if isinstance(lookup, str) else lookup
            other = self._lookup(spec)
            for g in out:
                try:
                    pid = parse_id(g["id"])
                except QError:
                    continue
                p = other.core.points.get(pid)
                if p is not None:
                    g["lookup"] = self._render(other, p, with_payload=spec.get("with_payload", True),
                                               with_vector=spec.get("with_vector", spec.get("with_vectors", False)))
        return {"groups": out}

    def _search_groups(self, name, data, params, raw):
        c = self._get(name)
        sp, qv = self._search_vector(c, data.get("vector"), raw)
        rows = [(p, s, None) for p, s in self._rank(c, sp, qv, data, limit=False)]
        return self._grouped(c, data, rows)

    def _query_groups(self, name, data, params, raw):
        c = self._get(name)
        return self._grouped(c, data, self._run_query(c, data, limit=False))

    def _recommend_groups(self, name, data, params, raw):
        c = self._get(name)
        q = self._as_recommend(data)
        return self._grouped(c, data, self._run_query(c, q, limit=False))

    # ---- facets and the distance matrix ------------------------------------------------------------------------
    def _facet(self, name, data, params, raw):
        c = self._get(name)
        key = data.get("key")
        kind = (c.payload_schema.get(key) or {}).get("data_type")
        if kind not in ("keyword", "integer", "bool", "uuid"):
            raise wrong(f"No appropriate index for faceting: `{key}`. Please create one to facet on this field. Check "
                        "https://qdrant.tech/documentation/concepts/indexing/#payload-index to see which payload schemas "
                        "support Match conditions")
        pred = qfilter.compile_filter(data.get("filter"), c.payload_schema, self.major)
        counts: dict = {}
        for p in c.core.points.values():
            if not pred(p):
                continue
            seen = set()
            for v in qfilter.values(p.payload, key):
                fits = {"keyword": isinstance(v, str), "uuid": isinstance(v, str), "bool": isinstance(v, bool),
                        "integer": isinstance(v, int) and not isinstance(v, bool)}[kind]
                k = (type(v).__name__, v)
                if fits and k not in seen:
                    seen.add(k)
                    counts[k] = counts.get(k, 0) + 1
        hits = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][1]))
        return {"hits": [{"value": k[1], "count": n} for k, n in hits[:data.get("limit", 10)]]}

    def _matrix(self, c: QCollection, data: dict) -> tuple:
        sp = self._space(c, data.get("using"))
        pred = qfilter.compile_filter(data.get("filter"), c.payload_schema, self.major)
        pts = sorted((p for p in c.core.points.values() if pred(p) and sp.name in p.vectors),
                     key=lambda p: id_order(p.id))[:data.get("sample", 10)]
        limit = data.get("limit", 3)
        rows = []
        for a in pts:
            scored = []
            for b in pts:
                if b is a:
                    continue
                got = sp.score(b.vectors[sp.name], a.vectors[sp.name], c.stats)
                if got is not None:
                    scored.append((got[0], got[1], b))
            scored.sort(key=lambda r: (-r[0], id_order(r[2].id)))
            rows.append((a, [(b, short32(s)) for _, s, b in scored[:limit]]))
        return pts, rows

    def _matrix_pairs(self, name, data, params, raw):
        c = self._get(name)
        _, rows = self._matrix(c, data)
        return {"pairs": [{"a": a.id, "b": b.id, "score": s} for a, near in rows for b, s in near]}

    def _matrix_offsets(self, name, data, params, raw):
        c = self._get(name)
        pts, rows = self._matrix(c, data)
        at = {p.id: n for n, p in enumerate(pts)}
        out = {"offsets_row": [], "offsets_col": [], "scores": [], "ids": [p.id for p in pts]}
        for a, near in rows:
            for b, s in near:
                out["offsets_row"].append(at[a.id])
                out["offsets_col"].append(at[b.id])
                out["scores"].append(s)
        return out
