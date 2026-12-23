"""Chroma's HTTP API (v2) in memory, answering as Chroma 1.3, 1.4 and 1.5 do (recorded against the real servers).

    from vectordb_simulator.chroma import Simulator
    sim = Simulator()                                     # newest version; Simulator(version="1.3") for an older one
    D = "/api/v2/tenants/default_tenant/databases/default_database"
    status, col = sim.request("POST", D + "/collections", {"name": "docs"})
    sim.request("POST", f"{D}/collections/{col['id']}/add", {"ids": ["a"], "embeddings": [[1, 0]]})

Records keep their insertion order (Chroma's offset ids): `get` returns them in that order whatever order the ids
were asked in. Distances: l2 is the squared euclidean distance, cosine is 1 - cos, ip is 1 - dot.
"""
from __future__ import annotations

import base64
import copy
import http.client
import json
import math
import re
import struct
import time
import uuid

from .core import Collection, Space, f32, short32
from .persist import Persistent
from .qvalidate import unexpected

VERSIONS = ("1.3", "1.4", "1.5")
NAME_RE = re.compile(r"[a-zA-Z0-9](?:[a-zA-Z0-9._-]{1,510})[a-zA-Z0-9]")
SPACES = ("l2", "cosine", "ip")


class CError(Exception):
    def __init__(self, status: int, error: str, message: str):
        super().__init__(message)
        self.status, self.error, self.message = status, error, message


def invalid(message: str) -> CError:
    return CError(400, "InvalidArgumentError", message)


_B64 = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")


def _from_base64(text: str) -> list:
    """An embedding sent as base64 of little-endian float32 (what chromadb clients send when the server says it
    reads them), with the Rust base64 crate's errors (recorded on 1.3-1.5)."""
    body = text.rstrip("=")
    for i, ch in enumerate(body):
        if ch not in _B64:
            raise invalid(f"Invalid base64 string: Invalid symbol {ord(ch)}, offset {i}.")
    if len(text) % 4 or len(text) - len(body) > 2:
        raise invalid("Invalid base64 string: Invalid padding")
    raw = base64.b64decode(text)
    if len(raw) % 4:
        raise invalid(f"Invalid byte length: {len(raw)} bytes cannot be converted to f32 values (must be divisible by 4)")
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def missing(message: str) -> CError:
    return CError(404, "NotFoundError", message)


def unparsable(message: str) -> CError:
    return CError(422, "ChromaError", "Failed to deserialize the JSON body into the target type: " + message)


def _hnsw(space: str, cfg: dict) -> dict:
    return {"space": space, "ef_construction": cfg.get("ef_construction", 100), "ef_search": cfg.get("ef_search", 100),
            "max_neighbors": cfg.get("max_neighbors", 16), "resize_factor": cfg.get("resize_factor", 1.2),
            "sync_threshold": cfg.get("sync_threshold", 1000)}


def _schema(space: str, h: dict) -> dict:
    """The schema Chroma 1.3-1.5 shows for a collection (num_threads is the server's CPU count: 8 where recorded)."""
    hnsw = {"ef_construction": h["ef_construction"], "max_neighbors": h["max_neighbors"], "ef_search": h["ef_search"],
            "num_threads": h.get("num_threads", 8), "batch_size": h.get("batch_size", 100),
            "sync_threshold": h["sync_threshold"], "resize_factor": h["resize_factor"]}
    return {"defaults": {
        "string": {"fts_index": {"enabled": False, "config": {}}, "string_inverted_index": {"enabled": True, "config": {}}},
        "float_list": {"vector_index": {"enabled": False, "config": {"space": space, "hnsw": dict(hnsw)}}},
        "sparse_vector": {"sparse_vector_index": {"enabled": False, "config": {"embedding_function": {"type": "unknown"},
                                                                              "bm25": False}}},
        "int": {"int_inverted_index": {"enabled": True, "config": {}}},
        "float": {"float_inverted_index": {"enabled": True, "config": {}}},
        "bool": {"bool_inverted_index": {"enabled": True, "config": {}}}},
        "keys": {"#document": {"string": {"fts_index": {"enabled": True, "config": {}},
                                          "string_inverted_index": {"enabled": False, "config": {}}}},
                 "#embedding": {"float_list": {"vector_index": {"enabled": True, "config": {
                     "space": space, "source_key": "#document", "hnsw": dict(hnsw)}}}}}}




class Record:
    __slots__ = ("id", "embedding", "document", "metadata", "uri")

    def __init__(self, rid, embedding, document, metadata, uri):
        self.id, self.embedding, self.document, self.metadata, self.uri = rid, embedding, document, metadata, uri


class CCollection:
    def __init__(self, name: str, database: str, tenant: str, metadata, space: str, hnsw: dict, cid: str = "",
                 created: int = 0):
        self.id = cid or str(uuid.uuid4())
        self.created = created
        self.name, self.database, self.tenant, self.metadata = name, database, tenant, metadata
        self.space, self.hnsw = space, hnsw
        self.records: dict[str, Record] = {}            # insertion order = Chroma's offset order
        self.key_types: dict = {}                       # metadata key -> value types seen (shown in the schema)
        self.dimension: int | None = None
        self.core: Collection | None = None

    def view(self) -> dict:
        h = _hnsw(self.space, self.hnsw)
        full = {**h, **{k: self.hnsw[k] for k in ("num_threads", "batch_size") if k in self.hnsw}}
        schema = _schema(self.space, full)
        for key, types in self.key_types.items():      # every metadata key seen gets its inverted indexes
            entry = {}
            for typ in ("string", "int", "float", "bool"):
                if typ in types:
                    entry[typ] = ({"fts_index": {"enabled": False, "config": {}},
                                   "string_inverted_index": {"enabled": True, "config": {}}} if typ == "string"
                                  else {f"{typ}_inverted_index": {"enabled": True, "config": {}}})
            schema["keys"][key] = entry
        return {"id": self.id, "name": self.name,
                "configuration_json": {"hnsw": h, "spann": None, "embedding_function": None},
                "schema": schema, "metadata": copy.deepcopy(self.metadata),
                "dimension": self.dimension, "tenant": self.tenant, "database": self.database,
                "log_position": 0, "version": 0}

    def distance(self, a, b, filtered: bool = False) -> float:
        """In float32 arithmetic, as Chroma computes it. Cosine: through the index, unit vectors then 1 - dot; a
        filtered query (where, where_document, ids) is answered by brute force, 1 - dot / (|a| |b|) on the vectors as
        they are (both fitted on every recording: 586 of 592 scenarios, the rest random paging and a 1.5 crash)."""
        if self.space == "cosine" and filtered:
            a, b = [f32(x) for x in a], [f32(x) for x in b]
            s = 0.0
            for x, y in zip(a, b):
                s = f32(s + x * y)
            na, nb = _norm32(a), _norm32(b)
            return f32(1.0 - f32(s / f32(na * nb))) if na and nb else 1.0
        if self.space == "l2":
            s = 0.0
            for x, y in zip(a, b):
                d = f32(x - y)
                s = f32(s + f32(d * d))
            return s
        if self.space == "cosine":
            a, b = _unit32(a), _unit32(b)
            s = 0.0
            for x, y in zip(a, b):                     # fused multiply-add: one rounding per step (best fit)
                s = f32(s + x * y)
            return f32(1.0 - s)
        s = 0.0
        for x, y in zip(a, b):
            s = f32(s + f32(x * y))
        return f32(1.0 - s)


class Simulator(Persistent):
    VERSIONS = VERSIONS

    def __init__(self, version: str = "1.5", path=None, snapshot_every: int = 1000):
        """version: "1.3", "1.4" or "1.5". path: a folder that keeps the state across restarts (see persist.py);
        without one the state lives in memory only."""
        version = ".".join(str(version).split(".")[:2])
        if version not in VERSIONS:
            raise ValueError(f"Chroma {version} is not simulated: choose one of {', '.join(VERSIONS)}")
        self.version = version
        self.databases: dict = {("default_tenant", "default_database"): {"id": str(uuid.uuid4()), "collections": {}}}
        self.calls: list = []
        self._order = 0                                 # creation order of the collections (lists use it)
        if path is not None:
            self._open_store(path, snapshot_every)

    @property
    def major(self) -> tuple:
        return tuple(int(x) for x in self.version.split("."))

    def _service(self, method: str, path: str, data, raw: str):
        """The routes a client calls besides the data: heartbeat, version, identity, checks, tenants, the old v1 API
        (recorded: the same on 1.3, 1.4 and 1.5)."""
        if path.startswith("/api/v1/"):
            raise CError(410, "Unimplemented", "The v1 API is deprecated. Please use /v2 apis")
        if method == "GET":
            fixed = {"/api/v2/version": "1.0.0",
                     "/api/v2/auth/identity": {"user_id": "", "tenant": "default_tenant",
                                               "databases": ["default_database"]},
                     "/api/v2/pre-flight-checks": {"max_batch_size": 5461, "supports_base64_encoding": True},
                     "/api/v2/healthcheck": {"is_executor_ready": True, "is_log_client_ready": True}}
            if path in fixed:
                return 200, copy.deepcopy(fixed[path])
            if path == "/api/v2/heartbeat":
                return 200, {"nanosecond heartbeat": time.time_ns()}
        tenants = self.__dict__.setdefault("tenants", {"default_tenant"})
        if path == "/api/v2/tenants" and method == "POST":
            name = data.get("name") if isinstance(data, dict) else None
            if not isinstance(data, dict) or "name" not in data:
                raise unparsable(f"missing field `name` at line 1 column {len(raw)}")
            if not isinstance(name, str):
                raise unparsable(f"name: invalid type: {unexpected(name)}, expected a string at line 1 column "
                                 f"{len(raw) - 1}")
            if name in tenants:
                raise CError(409, "ChromaError", f"Tenant [{name}] already exists")
            tenants.add(name)
            return 200, {}
        m = re.fullmatch(r"/api/v2/tenants/([^/]+)", path)
        if m and method == "GET":
            if m.group(1) not in tenants:
                raise missing(f"Tenant [{m.group(1)}] not found")
            return 200, {"name": m.group(1), "resource_name": None}
        return None

    # ---- entry -----------------------------------------------------------------------------------------------
    def _handle(self, method: str, path: str, body=None) -> tuple:
        self.calls.append((method, path))
        if isinstance(body, (bytes, bytearray)):
            body = body.decode()
        if isinstance(body, str) and method.upper() in ("POST", "PUT"):
            try:
                json.loads(body)
            except ValueError:
                return 415, {"error": "ChromaError", "message": "Expected request with `Content-Type: application/json`"}
        raw = body if isinstance(body, str) else (json.dumps(body) if body is not None else "")
        try:
            try:
                data = json.loads(raw) if raw.strip() else None
            except ValueError as e:
                raise unparsable(f"{e.msg} at line {e.lineno} column {e.colno}") from None
            return self._route(method.upper(), path, data, raw)
        except CError as e:
            return e.status, {"error": e.error, "message": e.message}

    def _route(self, method: str, full_path: str, data, raw: str):
        path, _, query = full_path.partition("?")
        params = dict(x.partition("=")[::2] for x in query.split("&") if x)
        service = self._service(method, path, data, raw)
        if service is not None:
            return service
        m = re.fullmatch(r"/api/v2/tenants/([^/]+)/databases", path)
        if m and method == "POST":
            return self._create_db(m.group(1), data)
        m = re.fullmatch(r"/api/v2/tenants/([^/]+)/databases/([^/]+)(?:/(.*))?", path)
        if not m:
            raise missing(f"no route for {method} {path}")
        tenant, dbname, rest = m.group(1), m.group(2), m.group(3) or ""
        if not rest:
            if method == "GET":
                db = self._db(tenant, dbname, sure=True)
                return 200, {"id": db["id"], "name": dbname, "tenant": tenant}
            if method == "DELETE":
                self._db(tenant, dbname)
                del self.databases[(tenant, dbname)]
                return 200, {}
        if rest in ("collections", "collections_count") and method == "GET" and (tenant, dbname) not in self.databases:
            return 200, [] if rest == "collections" else 0     # recorded: a missing database lists as empty
        if rest == "collections" and method == "POST" and (tenant, dbname) not in self.databases:
            raise invalid(f"Database [{dbname}] does not exist")
        db = self.databases.get((tenant, dbname)) or {"id": None, "collections": {}}   # collections of a missing
        if not rest.startswith("collections"):                                       # database simply do not exist
            db = self._db(tenant, dbname)
        if rest == "collections":
            if method == "POST":
                if not isinstance(data, dict):
                    check_types("create", data, raw)
                return 200, self._create(db, tenant, dbname, data or {})
            if method == "GET":
                found = sorted(db["collections"].values(), key=lambda c: c.id)    # measured: Chroma lists by id
                for k in ("limit", "offset"):
                    if k in params and not params[k].isdigit():
                        raise invalid(f"Failed to deserialize query string: {k}: invalid digit found in string")
                off = int(params.get("offset", 0) or 0)
                lim = params.get("limit")
                found = found[off:] if lim is None else found[off:off + int(lim)]
                return 200, [c.view() for c in found]
        if rest == "collections_count" and method == "GET":
            return 200, len(db["collections"])
        parts = rest.split("/")
        if parts[0] != "collections" or len(parts) < 2:
            raise missing(f"no route for {method} {path}")
        key, action = parts[1], "/".join(parts[2:])
        if not action:
            if method == "GET":
                return 200, self._by_name(db, key).view()
            if method == "DELETE":
                c = self._by_name(db, key)
                del db["collections"][c.name]
                return 200, {}
            if method == "PUT":
                check_types("modify", data, raw)
                return 200, self._modify(db, self._by_id(db, key), data or {})
        if method in ("PUT", "POST"):
            kind = {"add": "records", "upsert": "records", "update": "records", "get": "get", "query": "query",
                    "delete": "delete", "": "modify"}.get(action)
            if kind:
                check_types(kind, data, raw, action)
        c = self._by_id(db, key)
        if (method, action) == ("POST", "search"):
            self._check_search(data if isinstance(data, dict) else {}, raw)
            raise CError(501, "ChromaError", "Error executing plan: Not implemented: Search operation is not implemented "
                                             "for local executor")
        handler = {("POST", "add"): self._add, ("POST", "upsert"): self._upsert, ("POST", "update"): self._update,
                   ("POST", "delete"): self._delete, ("POST", "get"): self._get, ("POST", "query"): self._query,
                   ("GET", "count"): lambda c, d, r: (200, len(c.records))}.get((method, action))
        if handler is None:
            raise missing(f"no route for {method} {path}")
        return handler(c, data if isinstance(data, dict) else {}, raw)

    # ---- databases and collections ----------------------------------------------------------------------------
    RANKS = ("$abs", "$div", "$exp", "$knn", "$log", "$max", "$min", "$mul", "$sub", "$sum", "$val")

    def _check_search(self, data: dict, raw: str):
        if "searches" not in data:
            raise unparsable("missing field `searches`" + _end(raw))
        for n, s in enumerate(data.get("searches") or []):
            rank = s.get("rank") if isinstance(s, dict) else None
            for op in (rank if isinstance(rank, dict) else {}):
                if op not in self.RANKS:
                    raise unparsable(f"searches[{n}].rank: unknown variant `{op}`, expected one of "
                                     + ", ".join(f"`{r}`" for r in self.RANKS)
                                     + f" at line 1 column {_value_start(raw, ['searches', n, 'rank'], op)}")

    def _db(self, tenant: str, name: str, sure: bool = False) -> dict:
        db = self.databases.get((tenant, name))
        if db is None:
            raise missing(f"Database [{name}] not found" + (". Are you sure it exists?" if sure else ""))
        return db

    def _create_db(self, tenant: str, data) -> tuple:
        name = (data or {}).get("name")
        if (tenant, name) in self.databases:
            raise CError(409, "ChromaError", f"Database [{name}] already exists")
        self.databases[(tenant, name)] = {"id": self._fresh("uuid"), "collections": {}}
        return 200, {}

    def _by_name(self, db: dict, name: str) -> CCollection:
        c = db["collections"].get(name)
        if c is None:
            raise missing(f"Collection [{name}] does not exist")
        return c

    def _by_id(self, db: dict, cid: str) -> CCollection:
        try:
            u = uuid.UUID(cid)
        except ValueError:
            raise invalid("Collection ID is not a valid UUIDv4") from None
        for c in db["collections"].values():
            if c.id == str(u):
                return c
        raise missing(f"Collection [{cid}] does not exist.")

    @staticmethod
    def _check_name(name, field: str = "name"):
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            raise invalid(f"Validation error: {field}: Expected a name containing 3-512 characters from [a-zA-Z0-9._-], "
                          f"starting and ending with a character in [a-zA-Z0-9]. Got: {name}")
        if ".." in name:
            raise invalid(f"Validation error: {field}: Expected a name that does not contains two consecutive periods "
                          f"(..). Got {name}")
        if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", name) and all(int(x) <= 255 for x in name.split(".")):
            raise invalid(f"Validation error: {field}: Expected a name that is not a valid ip address. Got {name}")

    def _create(self, db: dict, tenant: str, dbname: str, data: dict) -> dict:
        check_types("create", data, raw_body(data))
        name = data.get("name")
        self._check_name(name)
        if name in db["collections"]:
            if data.get("get_or_create"):
                return db["collections"][name].view()
            raise CError(409, "ChromaError", f"Collection [{name}] already exists")
        metadata = data.get("metadata")
        raw = raw_body(data)
        for key, val in (metadata or {}).items() if isinstance(metadata, dict) else []:
            if not self._metadata_value_ok(val) or val is None:
                raise unparsable(f"metadata.{key}: data did not match any variant of untagged enum MetadataValue at "
                                 f"line 1 column {_meta_column(raw, ['metadata', key])}")
        if metadata == {}:
            raise invalid("Validation error: metadata: Metadata cannot be empty")
        if self.major >= (1, 5) and isinstance(metadata, dict) and any(isinstance(v, list) for v in metadata.values()):
            # recorded twice on 1.5.9 (fresh servers): an array in a collection's metadata makes the server drop the
            # connection without an answer; nothing is created and the server goes on
            raise http.client.RemoteDisconnected("Remote end closed connection without response")
        given = isinstance(data.get("configuration"), dict) and data["configuration"].get("hnsw") is not None
        cfg = ((data.get("configuration") or {}).get("hnsw") or {}) if isinstance(data.get("configuration"), dict) else {}
        cfg = dict(cfg)
        if "space" in cfg and cfg["space"] not in SPACES:
            raise unparsable(f"configuration.hnsw.space: unknown variant `{cfg['space']}`, expected one of `l2`, "
                             f"`cosine`, `ip` at line 1 column {_value_end(raw_body(data), ['configuration', 'hnsw', 'space'])}")
        legacy = {"hnsw:construction_ef": "ef_construction", "hnsw:search_ef": "ef_search", "hnsw:M": "max_neighbors",
                  "hnsw:sync_threshold": "sync_threshold", "hnsw:resize_factor": "resize_factor",
                  "hnsw:batch_size": "batch_size", "hnsw:num_threads": "num_threads"}
        if not given:                                  # the legacy keys count only without a configuration
            hk = {k: v for k, v in (metadata or {}).items() if k.startswith("hnsw:")}
            ints = ("hnsw:construction_ef", "hnsw:search_ef", "hnsw:M", "hnsw:batch_size", "hnsw:num_threads",
                    "hnsw:sync_threshold")
            bad = (hk.get("hnsw:space", "l2") not in SPACES
                   or any(k not in ints + ("hnsw:space", "hnsw:resize_factor") for k in hk)
                   or any(k in hk and not (isinstance(hk[k], int) and not isinstance(hk[k], bool) and hk[k] >= 0)
                          for k in ints)
                   or ("hnsw:resize_factor" in hk and not isinstance(hk["hnsw:resize_factor"], (int, float))))
            if bad:
                raise invalid("Failed to parse hnsw parameters from segment metadata")
            for k, field in legacy.items():
                if k in (metadata or {}):
                    cfg[field] = metadata[k]
            if "hnsw:space" in (metadata or {}):
                cfg["space"] = metadata["hnsw:space"]
        space = cfg.get("space") or "l2"
        self._order += 1
        c = CCollection(name, dbname, tenant, metadata, space, cfg, self._fresh("uuid"), self._order)
        db["collections"][name] = c
        return c.view()

    def _modify(self, db: dict, c: CCollection, data: dict) -> dict:
        new = data.get("new_name")
        raw = raw_body(data)
        for key, val in (data.get("new_metadata") or {}).items() if isinstance(data.get("new_metadata"), dict) else []:
            if not self._metadata_value_ok(val):
                raise unparsable(f"new_metadata.{key}: data did not match any variant of untagged enum "
                                 f"UpdateMetadataValue at line 1 column {_meta_column(raw, ['new_metadata', key])}")
        if data.get("new_metadata") == {}:
            raise invalid("Validation error: new_metadata: Metadata cannot be empty")
        if new is not None and new != c.name:
            self._check_name(new, "new_name")
            if new in db["collections"]:
                raise CError(500, "InternalError", "Database error: error returned from database: (code: 2067) UNIQUE "
                                                   "constraint failed: collections.name, collections.database_id")
            del db["collections"][c.name]
            c.name = new
            db["collections"][new] = c
        if data.get("new_metadata") is not None:
            c.metadata = data["new_metadata"]
        hnsw = ((data.get("new_configuration") or {}).get("hnsw") or {}) \
            if isinstance(data.get("new_configuration"), dict) else {}
        mutable = ("ef_search", "max_neighbors", "num_threads", "resize_factor", "sync_threshold", "batch_size")
        for k in hnsw:
            if k not in mutable:
                raise unparsable(f"new_configuration.hnsw.{k}: unknown field `{k}`, expected one of "
                                 + ", ".join(f"`{m}`" for m in mutable)
                                 + f" at line 1 column {_value_start(raw_body(data), ['new_configuration', 'hnsw'], k)}")
        for k in mutable:
            if k in hnsw:
                c.hnsw[k] = hnsw[k]
        return {}

    # ---- writing records ----------------------------------------------------------------------------------------
    def _columns(self, data: dict, raw: str, need_embeddings: bool, nulls: bool = True,
                 kind: str = "MetadataValue") -> list:
        ids = data.get("ids")
        if ids is None:
            raise unparsable("missing field `ids`" + _end(raw))
        for i, x in enumerate(ids):
            if not isinstance(x, str):
                raise unparsable(f"ids[{i}]: invalid type: {unexpected(x)}, expected a string at line 1 column "
                                 f"{_value_end(raw, ['ids', i])}")
        n = len(ids)
        cols = {k: data.get(k) for k in ("embeddings", "documents", "metadatas", "uris")}
        for col in ("documents", "uris"):
            for i, d in enumerate(cols[col] or []):
                if d is not None and not isinstance(d, str):
                    raise unparsable(f"{col}[{i}]: invalid type: {unexpected(d)}, expected a string at line 1 column "
                                     f"{_value_end(raw, [col, i])}")
        emb = cols["embeddings"]
        if isinstance(emb, list) and emb and all(isinstance(row, str) for row in emb):
            emb = cols["embeddings"] = [_from_base64(row) for row in emb]     # the clients' packed float32 form
        if emb is not None and not (isinstance(emb, list) and all(
                isinstance(row, list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in row)
                for row in emb)):
            enum = "UpdateEmbeddingsPayload" if not need_embeddings else "EmbeddingsPayload"
            raise unparsable(f"embeddings: data did not match any variant of untagged enum {enum} at line 1 "
                             f"column {_meta_column(raw, ['embeddings'])}")
        if need_embeddings and cols["embeddings"] is None and "embeddings" not in data:
            raise unparsable("missing field `embeddings`" + _end(raw))
        for k, v in cols.items():
            if v is not None and len(v) != n:
                raise invalid("Inconsistent number of IDs, embeddings, documents, URIs and metadatas")
        if "" in ids:
            raise invalid("Empty ID, ID must have at least one character")
        for i, md in enumerate(cols["metadatas"] or []):
            if md is not None and not isinstance(md, dict):
                raise unparsable(f"metadatas[{i}]: invalid type: {unexpected(md)}, expected a map at line 1 column "
                                 f"{_value_end(raw, ['metadatas', i])}")
            for key, val in (md or {}).items():
                if not self._metadata_value_ok(val) or (val is None and not nulls):
                    raise unparsable(f"metadatas[{i}].{key}: data did not match any variant of untagged enum "
                                     f"{kind} at line 1 column {_meta_column(raw, ['metadatas', i, key])}")
        for i, md in enumerate(cols["metadatas"] or []):
            if isinstance(md, dict) and any(k == "" or k.startswith("$") for k in md):
                raise invalid(f"Validation error: metadatas: Invalid metadata at index {i}")
        if cols["metadatas"] is not None:                # empty arrays are not kept
            cols["metadatas"] = [None if md is None else ({k: v for k, v in md.items() if v != []} or None)
                                 for md in cols["metadatas"]]
        return [(ids[i], *(cols[k][i] if cols[k] is not None else None for k in
                           ("embeddings", "documents", "metadatas", "uris"))) for i in range(n)]

    def _metadata_value_ok(self, val) -> bool:
        if val is None or isinstance(val, (str, int, float, bool)):
            return True
        if isinstance(val, list) and self.major >= (1, 5):          # 1.5: arrays of one scalar type
            kinds = {bool if isinstance(v, bool) else (float if isinstance(v, (int, float)) else type(v)) for v in val}
            return all(isinstance(v, (str, int, float, bool)) for v in val) and len(kinds) <= 1
        return False

    def _check_dim(self, c: CCollection, rows: list):
        if any(emb is not None and len(emb) == 0 for _, emb, *_ in rows):
            raise invalid("Validation error: embeddings: Each embedding must have at least 1 dimension")
        sizes = {len(emb) for _, emb, *_ in rows if emb is not None}
        if len(sizes) > 1:
            raise invalid("Inconsistent dimensions in provided embeddings")
        for _, emb, *_ in rows:
            if emb is None:
                continue
            if c.dimension is not None and len(emb) != c.dimension:
                raise invalid(f"Collection expecting embedding with dimension of {c.dimension}, got {len(emb)}")

    def _set_dim(self, c: CCollection, rows: list):
        for _, emb, *_ in rows:
            if emb is not None and c.dimension is None:
                c.dimension = len(emb)
                c.core = Collection(c.name, {"": Space(c.dimension, "dot", normalize=False)})

    def _store(self, c: CCollection, rid, emb, doc, md, uri, old: Record | None = None):
        for key, val in (md or {}).items():
            for v in (val if isinstance(val, list) else [val]):
                typ = "bool" if isinstance(v, bool) else "int" if isinstance(v, int) else "float" \
                    if isinstance(v, float) else "string" if isinstance(v, str) else None
                if typ:
                    c.key_types.setdefault(key, set()).add(typ)
        vec = None
        if emb is not None:
            c.core.upsert([(rid, {"": emb}, None)])
            vec = list(c.core.points[rid].vectors[""])
        if old is None:
            c.records[rid] = Record(rid, vec, doc, md, uri)
            return
        if emb is not None:
            old.embedding = vec
        if doc is not None:
            old.document = doc
        if uri is not None:
            old.uri = uri
        if md is not None:
            merged = dict(old.metadata or {})
            for k, v in md.items():
                if v is None:
                    merged.pop(k, None)
                else:
                    merged[k] = v
            old.metadata = merged or None

    def _add(self, c: CCollection, data: dict, raw: str):
        rows = self._columns(data, raw, True, nulls=False)   # add takes no null values (update uses them to delete)
        self._check_dim(c, rows)
        self._set_dim(c, rows)
        self._check_dim(c, rows)                       # a batch that disagrees with its own first row
        for rid, emb, doc, md, uri in rows:
            if rid not in c.records:                   # an id that exists (also earlier in this batch) is skipped
                self._store(c, rid, emb, doc, md, uri)
        return 201, {}

    def _upsert(self, c: CCollection, data: dict, raw: str):
        rows = self._columns(data, raw, True, kind="UpdateMetadataValue" if self.major < (1, 5) else "MetadataValue")
        self._check_dim(c, rows)
        self._set_dim(c, rows)
        for rid, emb, doc, md, uri in rows:
            old = c.records.get(rid)
            if old is None:
                self._store(c, rid, emb, doc, md, uri)
            else:
                self._store(c, rid, emb, doc, md, uri, old)
        return 200, {}

    def _update(self, c: CCollection, data: dict, raw: str):
        rows = self._columns(data, raw, False, kind="UpdateMetadataValue" if self.major < (1, 5) else "MetadataValue")
        self._check_dim(c, rows)
        for rid, emb, doc, md, uri in rows:
            old = c.records.get(rid)
            if old is not None:                        # missing ids are ignored
                self._store(c, rid, emb, doc, md, uri, old)
        return 200, {}

    def _delete(self, c: CCollection, data: dict, raw: str):
        ids, where, wdoc = data.get("ids"), data.get("where"), data.get("where_document")
        pred = self._predicate(where, wdoc)
        if ids == [] and where is None and wdoc is None:
            raise invalid("Validation error: ids, where: Either ids or where must be specified")
        if ids is None and where is None and wdoc is None:
            gone = []                                  # recorded: a delete that selects nothing deletes nothing
        else:
            gone = [r.id for r in c.records.values() if (ids is None or r.id in ids) and pred(r)]
        for rid in gone:
            del c.records[rid]
            if c.core is not None:
                c.core.delete([rid])
        if self.major < (1, 5):
            return 200, {}
        return 200, {"deleted": len(ids) if ids is not None and where is None and wdoc is None else len(gone)}

    # ---- reading records ----------------------------------------------------------------------------------------
    def _predicate(self, where, wdoc):
        from . import cfilter
        w = cfilter.compile_where(where, self.major)
        d = cfilter.compile_document(wdoc)
        return lambda r: w(r.metadata or {}) and d(r.document)

    @staticmethod
    def _shown(rec: Record, col: str, c: "CCollection" = None):
        if col == "embeddings":
            if rec.embedding is None:
                return None
            if c is not None and c.space == "cosine":   # kept as unit vector and norm: back in float32 arithmetic
                n = _norm32(rec.embedding)
                inv = f32(1 / n) if n else 0.0
                return [short32(f32(f32(v * inv) * n)) if n else v for v in rec.embedding]
            return [short32(x) for x in rec.embedding]
        if col == "metadatas":                         # Chroma keeps the uri inside the metadata
            if rec.metadata:
                return copy.deepcopy(rec.metadata)
            return {} if rec.uri is not None else None
        return {"documents": rec.document, "uris": rec.uri}[col]

    @staticmethod
    def _check_include(data: dict, raw: str):
        for i, x in enumerate(data.get("include") or []):
            if x not in ("distances", "documents", "embeddings", "metadatas", "uris"):
                raise unparsable(f"include[{i}]: unknown variant `{x}`, expected one of `distances`, `documents`, "
                                 f"`embeddings`, `metadatas`, `uris` at line 1 column {_value_end(raw, ['include', i])}")

    def _get(self, c: CCollection, data: dict, raw: str):
        self._check_include(data, raw)
        include = data.get("include", ["documents", "metadatas"])
        pred = self._predicate(data.get("where"), data.get("where_document"))
        ids = data.get("ids")
        rows = [r for r in c.records.values() if (ids is None or r.id in ids) and pred(r)]
        off = data.get("offset") or 0
        rows = rows[off:] if data.get("limit") is None else rows[off:off + data["limit"]]
        out = {"ids": [r.id for r in rows]}
        for col in ("embeddings", "documents", "uris", "metadatas"):
            out[col] = [self._shown(r, col, c) for r in rows] if col in include else None
        out["include"] = include
        return 200, out

    def _query(self, c: CCollection, data: dict, raw: str):
        if "query_embeddings" not in data:
            raise unparsable("missing field `query_embeddings`" + _end(raw))
        self._check_include(data, raw)
        include = data.get("include", ["documents", "metadatas", "distances"])
        n = data.get("n_results")
        n = 10 if n is None else n
        if not (isinstance(n, int) and not isinstance(n, bool)) or n < 0:
            what = f"invalid value: integer `{n}`" if isinstance(n, int) and not isinstance(n, bool) else \
                f"invalid type: {unexpected(n)}"
            raise unparsable(f"n_results: {what}, expected u32 at line 1 column {_value_end(raw, ['n_results'])}")
        pred = self._predicate(data.get("where"), data.get("where_document"))
        ids = data.get("ids")
        if ids is not None and any(i not in c.records for i in ids) and data.get("where") is None and \
                data.get("where_document") is None:     # recorded: only an unfiltered query fails on a missing id
            raise CError(500, "InternalError", "Error executing plan: Internal error: Error finding id")
        qs = data["query_embeddings"]
        if len({len(q) for q in qs}) > 1:
            raise invalid("Inconsistent dimensions in provided embeddings")
        for q in qs:
            if c.dimension is not None and len(q) != c.dimension:
                raise invalid(f"Collection expecting embedding with dimension of {c.dimension}, got {len(q)}")
        out = {k: [] for k in ("ids", "embeddings", "documents", "uris", "metadatas", "distances")}
        for q in qs:
            q32 = list(Space(len(q), "dot", normalize=False).prepare(q))
            cand = [r for r in c.records.values() if r.embedding is not None and (ids is None or r.id in ids)
                    and pred(r)]
            filtered = any(data.get(k) is not None for k in ("where", "where_document", "ids"))
            scored = sorted(((c.distance(r.embedding, q32, filtered), i, r) for i, r in enumerate(cand)),
                            key=lambda x: x[:2])
            top = scored[:n]
            out["ids"].append([r.id for _, _, r in top])
            out["distances"].append([short32(d) for d, _, _ in top])
            for col in ("embeddings", "documents", "uris", "metadatas"):
                out[col].append([self._shown(r, col, c) for _, _, r in top])
        for col in ("embeddings", "documents", "uris", "metadatas", "distances"):
            if col not in include:
                out[col] = None
        out["include"] = include
        return 200, out


def _value_end(raw: str, path: list) -> int:
    from .qdrant import value_end
    end = value_end(raw, path)
    return end if end is not None else len(raw)


# the typed fields of each request body, in declaration order (serde reports the first one that does not fit)
FIELDS = {
    "create": (("name", "string"), ("configuration", "struct CollectionConfiguration"), ("metadata", "map"),
               ("get_or_create", "bool")),
    "records": (("ids", "strings"), ("embeddings", "embeddings"), ("documents", "nstrings"), ("uris", "nstrings"),
                ("metadatas", "nmaps")),
    "get": (("ids", "strings"), ("limit", "u32"), ("offset", "u32"),
            ("include", "seq")),
    "query": (("ids", "strings"), ("query_embeddings", "vectors"),
              ("n_results", "u32"), ("include", "seq")),
    "delete": (("ids", "strings"),),
    "modify": (("new_name", "string"), ("new_metadata", "map"),
               ("new_configuration", "struct UpdateCollectionConfiguration")),
}
EXPECT = {"string": "a string", "map": "a map", "bool": "a boolean", "u32": "u32", "seq": "a sequence",
          "strings": "a sequence", "nstrings": "a sequence", "nmaps": "a sequence", "vectors": "a sequence"}


STRUCTS = {"create": "CreateCollectionPayload", "records": "AddCollectionRecordsPayload",
           "upsert": "UpsertCollectionRecordsPayload", "update": "UpdateCollectionRecordsPayload",
           "get": "GetRequestPayload", "query": "QueryRequestPayload", "delete": "DeleteCollectionRecordsPayload",
           "modify": "UpdateCollectionPayload"}
REQUIRED = {"create": ("name",), "records": ("ids",), "query": ("query_embeddings",)}


def check_types(kind: str, data, raw: str, action: str = ""):
    """serde's answer for a wrongly typed field: "<path>: invalid type|value: ..., expected ... at line 1 column N".
    A scalar is reported where it ends, a sequence or map just after it opens."""
    if data is None:
        return
    if not isinstance(data, dict):
        if not isinstance(data, list):
            struct = STRUCTS.get(action if kind == "records" and action in ("upsert", "update") else kind)
            raise unparsable(f"invalid type: {unexpected(data)}, expected struct {struct} at line 1 column "
                             f"{len(raw)}")
        if kind in ("get", "query", "delete"):           # these structs are read from a map only
            raise unparsable(f"invalid type: sequence, expected struct {STRUCTS[kind]} at line 1 column 0")
        fields = FIELDS[kind]
        for i, (name, typ) in enumerate(fields):
            if i >= len(data):
                raise unparsable(f"invalid length {len(data)}, expected struct {STRUCTS[kind]} with "
                                 f"{len(fields)} elements at line 1 column {len(raw)}")
            v = data[i]
            ok = {"string": isinstance(v, str), "map": isinstance(v, dict), "bool": isinstance(v, bool)}.get(
                typ, isinstance(v, list))
            if not ok:
                raise unparsable(f"[{i}]: invalid type: {unexpected(v)}, expected {EXPECT.get(typ, 'a sequence')} "
                                 f"at line 1 column {_bad_column(raw, [i], v)}")
        return
    for name in REQUIRED.get(kind, ()):
        if name not in data:
            raise unparsable(f"missing field `{name}`" + _end(raw))
    if kind == "records" and action in ("add", "upsert") and "embeddings" not in data:
        raise unparsable("missing field `embeddings`" + _end(raw))
    for name, typ in FIELDS[kind]:
        if name not in data or (data[name] is None and name not in REQUIRED.get(kind, ())):
            continue
        v = data[name]

        def bad(path, value, expected):
            what = (f"invalid value: integer `{value}`" if isinstance(value, int) and not isinstance(value, bool)
                    and expected == "u32" else f"invalid type: {unexpected(value)}")
            raise unparsable(f"{_path_text(path)}: {what}, expected {expected} at line 1 column "
                             f"{_bad_column(raw, path, value)}")
        if typ == "string" and not isinstance(v, str):
            bad([name], v, "a string")
        if typ == "map" and not isinstance(v, dict):
            bad([name], v, "a map")
        if typ.startswith("struct ") and isinstance(v, list):        # a struct can be read from a sequence
            fields = 3 if typ.endswith("CollectionConfiguration") else 1
            if len(v) < fields:
                raise unparsable(f"{name}: invalid length {len(v)}, expected {typ} with {fields} elements at line 1 "
                                 f"column {_value_end(raw, [name])}")
        elif typ.startswith("struct ") and not isinstance(v, dict):
            bad([name], v, typ)
        if name == "new_configuration" and isinstance(v, dict) and v.get("hnsw") is not None and \
                not isinstance(v["hnsw"], dict):
            bad([name, "hnsw"], v["hnsw"], "struct UpdateHnswConfiguration")
        if name in ("configuration", "new_configuration") and isinstance(v, dict) and isinstance(v.get("hnsw"), dict):
            for k, x in v["hnsw"].items():
                if x is None:
                    continue
                if k in ("ef_search", "ef_construction", "max_neighbors", "num_threads", "sync_threshold",
                         "batch_size") and not (isinstance(x, int) and not isinstance(x, bool) and x >= 0):
                    bad([name, "hnsw", k], x, "usize")
                if k == "resize_factor" and (isinstance(x, bool) or not isinstance(x, (int, float))):
                    bad([name, "hnsw", k], x, "f64")
        if typ == "bool" and not isinstance(v, bool):
            bad([name], v, "a boolean")
        if typ == "u32" and not (isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2 ** 32):
            bad([name], v, "u32")
        if typ in ("seq", "strings", "nstrings", "nmaps", "vectors") and not isinstance(v, list):
            bad([name], v, "a sequence")
        if typ in ("strings", "nstrings"):
            for i, x in enumerate(v):
                if not isinstance(x, str) and not (x is None and typ == "nstrings"):
                    bad([name, i], x, "a string")
        if typ == "seq" and name == "include":
            for i, x in enumerate(v):
                if not isinstance(x, str):
                    raise CError(400, "InvalidArgumentError", "Failed to parse the request body as JSON: "
                                 f"include[{i}]: expected value at line 1 column "
                                 f"{_value_start_col(raw, ['include', i]) + 1}")
        if typ == "vectors":
            for i, row in enumerate(v):
                if not isinstance(row, list):
                    bad([name, i], row, "a sequence")
                for j, x in enumerate(row):
                    if isinstance(x, bool) or not isinstance(x, (int, float)):
                        bad([name, i, j], x, "f32")


def _bad_column(raw: str, path: list, value) -> int:
    """serde stops just inside a sequence or map it did not expect, and at the end of a scalar."""
    if isinstance(value, (list, dict)):
        return _value_start_col(raw, path)
    return _value_end(raw, path)


def _value_start_col(raw: str, path: list) -> int:
    from .qdrant import value_end
    end = value_end(raw, path)
    if end is None:
        return len(raw)
    dec = json.JSONDecoder()
    for i in range(end - 1, -1, -1):
        try:
            _, e = dec.raw_decode(raw, i)
        except ValueError:
            continue
        if e == end and (i == 0 or raw[i - 1] in " :[,"):
            return i                                   # serde's column: the bracket's 0-based index
    return end


def _path_text(path: list) -> str:
    out = ""
    for part in path:
        out += f"[{part}]" if isinstance(part, int) else (("." if out else "") + part)
    return out


def _norm32(v) -> float:
    s = 0.0
    for x in v:
        s = f32(s + f32(x * x))
    return f32(math.sqrt(s))


def _unit32(v) -> list:
    """Chroma's normalisation: multiply by the float32 reciprocal of the float32 norm (fits every recorded value)."""
    n = _norm32(v)
    inv = f32(1 / n) if n else 0.0
    return [f32(x * inv) for x in v] if n else list(v)


def _value_start(raw: str, path: list, key: str) -> int:
    """1-based column just after a key's name inside the object at path (serde reports unknown fields there)."""
    from .qdrant import value_start
    start = value_start(raw, path)
    if start is None:
        return len(raw)
    i = raw.find(json.dumps(key), start)
    return i + len(json.dumps(key)) if i >= 0 else len(raw)


def _meta_column(raw: str, path: list) -> int:
    """serde reports a bad metadata value where it ends, one further when it closes its object."""
    end = _value_end(raw, path)
    rest = raw[end:].lstrip(" \t\r\n")
    return end + 1 if rest.startswith("}") else end


def raw_body(data) -> str:
    return json.dumps(data)


def _end(raw: str) -> str:
    lines = raw.split("\n") if raw else [""]
    return f" at line {len(lines)} column {len(lines[-1])}"
