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

from . import qfilter
from .core import BadVector, Collection, Space, f32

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


def column(raw: str, path: list) -> str:
    end = value_end(raw, path)
    if end is None:
        return ""
    line = raw.count("\n", 0, end) + 1
    col = end - (raw.rfind("\n", 0, end) + 1) + 1
    return f" at line {line} column {col}"


# ---- the collection --------------------------------------------------------------------------------------------
class QCollection:
    def __init__(self, name: str, config: dict, vectors: dict, unnamed: bool):
        self.name, self.config, self.vectors, self.unnamed = name, config, vectors, unnamed
        spaces = {n: Space(v["size"], DISTANCES[v["distance"]]) for n, v in vectors.items()}
        self.core = Collection(name, spaces or {"": Space(1, "dot")})
        self.no_vectors = not spaces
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
                raise NotSimulated("updating a collection's parameters")
        if rest == ["exists"] and method == "GET":
            return 200, {"exists": name in self.collections or name in self.aliases}
        if rest == ["aliases"] and method == "GET":
            self._get(name)
            return 200, {"aliases": [{"alias_name": a, "collection_name": c} for a, c in self.aliases.items()
                                     if c == name]}
        self._check_filters(method, rest, data, raw)
        handler = {
            ("PUT", "points"): self._upsert, ("POST", "points"): self._retrieve,
            ("POST", "points/delete"): self._delete, ("POST", "points/payload"): self._set_payload,
            ("PUT", "points/payload"): self._overwrite_payload, ("POST", "points/payload/delete"): self._delete_keys,
            ("POST", "points/payload/clear"): self._clear_payload, ("POST", "points/scroll"): self._scroll,
            ("POST", "points/count"): self._count, ("POST", "points/search"): self._search,
            ("POST", "points/search/batch"): self._search_batch, ("POST", "points/query"): self._query,
            ("POST", "points/query/batch"): self._query_batch, ("PUT", "points/vectors"): self._update_vectors,
            ("POST", "points/vectors/delete"): self._delete_vectors, ("POST", "points/batch"): self._batch,
            ("PUT", "index"): self._create_index,
        }.get((method, "/".join(rest)))
        if handler is not None:
            return 200, handler(name, data or {}, params, raw)
        if len(rest) == 2 and rest[0] == "points" and method == "GET":
            return 200, self._get_point(name, rest[1])
        if len(rest) == 2 and rest[0] == "index" and method == "DELETE":
            c = self._get(name)
            c.payload_schema.pop(rest[1], None)
            return 200, self._op_result(c, params)
        raise QError(404, "")

    REQUEST_NAMES = {"points/scroll": "scroll_request", "points/count": "count_request",
                     "points/search": "search_request", "points/query": "query_request",
                     "points/delete": "points_selector", "points/search/batch": "search_request",
                     "points/query/batch": "query_request"}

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
        if name in self.collections:
            raise QError(409, f"Wrong input: Collection `{name}` already exists!")
        cfg, unnamed = parsed
        c = QCollection(name, data, cfg, unnamed)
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
        out = {"status": "green", "optimizer_status": "ok", "indexed_vectors_count": 0,
               "points_count": len(c.core.points), "segments_count": 4,
               "config": {"params": params, "hnsw_config": hnsw, "optimizer_config": opt, "wal_config": wal,
                          "quantization_config": cfg.get("quantization_config")},
               "payload_schema": {k: {**v, "points": self._indexed_points(c, k)} for k, v in c.payload_schema.items()},
               "update_queue": {"length": 0}}
        if self.major >= (1, 20):
            out["created_at"] = c.created.strftime("%Y-%m-%dT%H:%M:%S.") + f"{c.created.microsecond // 1000:03d}Z"
        return out

    @staticmethod
    def _indexed_points(c: QCollection, key: str) -> int:
        return sum(1 for p in c.core.points.values() if qfilter.values(p.payload, key))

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
                    raise not_found(f"Collection `{a['collection_name']}` doesn't exist!")
                staged[a["alias_name"]] = a["collection_name"]
            elif "delete_alias" in act:
                a = act["delete_alias"]["alias_name"]
                if a not in staged:
                    raise not_found(f"Alias {a} does not exists!")
                del staged[a]
            elif "rename_alias" in act:
                a = act["rename_alias"]
                if a["old_alias_name"] not in staged:
                    raise not_found(f"Alias {a['old_alias_name']} does not exists!")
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
                if k not in c.vectors:
                    raise wrong(f"Not existing vector name error: {k}")
                if not isinstance(v, list):
                    raise NotSimulated("sparse and multi vectors")
            return dict(vector)
        raise fmt("data did not match any variant of untagged enum VectorStruct")

    def _check_dims(self, c: QCollection, vectors: dict):
        for k, v in vectors.items():
            size = c.vectors[k]["size"]
            if len(v) != size:
                raise wrong(f"Vector dimension error: expected dim: {size}, got {len(v)}")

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
        if c.no_vectors:
            items = [(pid, {}, pay) for pid, _, pay in items]
        try:
            c.core.upsert(items)
        except BadVector as e:
            raise wrong(f"Vector dimension error: expected dim: {e.expected}, got {e.got}") from None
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
            c.core.upsert([(pid, vectors, old.payload)], merge_vectors=True)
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
            if n not in c.vectors:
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
        c.payload_schema[data.get("field_name")] = {"data_type": kind,
                                                    **({"params": schema} if isinstance(schema, dict) else {})}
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
        if c.unnamed:
            v = point.vectors.get("")
            return [short32(x) for x in v] if v is not None else {}
        names = c.vectors if with_vector is True else with_vector
        return {n: [short32(x) for x in point.vectors[n]] for n in names if n in point.vectors}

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
        ob = {"key": ob} if isinstance(ob, str) else ob
        key, desc = ob.get("key"), ob.get("direction", "asc") == "desc"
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
        out = []
        for ov, p in rows[:limit]:
            item = self._render(c, p, with_payload=data.get("with_payload", True),
                                with_vector=data.get("with_vector", False))
            item["order_value"] = ov
            out.append(item)
        return {"points": out, "next_page_offset": None}

    def _count(self, name, data, params, raw):
        c = self._get(name)
        return {"count": c.core.count(qfilter.compile_filter(data.get("filter"), c.payload_schema, self.major))}

    def _space_and_vector(self, c: QCollection, vector, using=None):
        if isinstance(vector, dict) and "vector" in vector:
            using, vector = vector.get("name"), vector["vector"]
        space = using if using is not None else ""
        if space not in c.vectors:
            raise wrong(f"Not existing vector name error: {space}")
        if not isinstance(vector, list):
            raise NotSimulated("sparse and multi vector queries")
        size = c.vectors[space]["size"]
        if len(vector) != size:
            raise wrong(f"Vector dimension error: expected dim: {size}, got {len(vector)}")
        return space, vector

    def _hits(self, c: QCollection, space, vector, data, exclude=None):
        pred = qfilter.compile_filter(data.get("filter"), c.payload_schema, self.major)
        where = pred if exclude is None else (lambda p: p.id != exclude and pred(p))
        metric = DISTANCES[c.vectors[space]["distance"]]
        threshold = data.get("score_threshold")
        del metric
        hits = c.core.search(vector, space=space, k=data.get("limit", 10), offset=data.get("offset") or 0,
                             where=where, tie=lambda p: id_order(p.id), threshold=threshold)
        out = []
        for h in hits:
            score = short32(h.score)
            out.append(self._render(c, h.point, with_payload=data.get("with_payload", False),
                                    with_vector=data.get("with_vector", False), score=score,
                                    version=c.versions.get(h.point.id, 0)))
        return out

    def _search(self, name, data, params, raw):
        c = self._get(name)
        space, vector = self._space_and_vector(c, data.get("vector"))
        return self._hits(c, space, vector, data)

    def _search_batch(self, name, data, params, raw):
        c = self._get(name)
        out = []
        for s in data.get("searches", []):
            space, vector = self._space_and_vector(c, s.get("vector"))
            out.append(self._hits(c, space, vector, s))
        return out

    def _query(self, name, data, params, raw):
        c = self._get(name)
        return {"points": self._query_points(c, data)}

    def _query_batch(self, name, data, params, raw):
        c = self._get(name)
        return [{"points": self._query_points(c, q)} for q in data.get("searches", [])]

    def _query_points(self, c: QCollection, data: dict) -> list:
        if data.get("prefetch"):
            raise NotSimulated("prefetch")
        q = data.get("query")
        if isinstance(q, dict):
            if "nearest" in q:
                q = q["nearest"]
            else:
                raise NotSimulated(f"query {list(q)}")
        using = data.get("using")
        if q is None:
            pred = qfilter.compile_filter(data.get("filter"), c.payload_schema, self.major)
            pts = sorted((p for p in c.core.points.values() if pred(p)), key=lambda p: id_order(p.id))
            off, limit = data.get("offset") or 0, data.get("limit", 10)
            return [self._render(c, p, with_payload=data.get("with_payload", False),
                                 with_vector=data.get("with_vector", False), score=1.0, version=0)
                    for p in pts[off:off + limit]]
        exclude = None
        if not isinstance(q, list):
            pid = parse_id(q)
            p = c.core.points.get(pid)
            if p is None:
                raise not_found(f"No point with id {pid} found")
            space = using if using is not None else ""
            if space not in p.vectors:
                raise wrong(f"Not existing vector name error: {space}")
            q, exclude = list(p.vectors[space]), pid
        space, vector = self._space_and_vector(c, q, using)
        return self._hits(c, space, vector, data, exclude=exclude)
