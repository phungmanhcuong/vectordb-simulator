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

import copy
import itertools
import json
import re
import uuid

from .core import Collection, Space, dot, l2sq, norm, short32

VERSIONS = ("1.3", "1.4", "1.5")
NAME_RE = re.compile(r"[a-zA-Z0-9](?:[a-zA-Z0-9._-]{1,510})[a-zA-Z0-9]")
SPACES = ("l2", "cosine", "ip")


class CError(Exception):
    def __init__(self, status: int, error: str, message: str):
        super().__init__(message)
        self.status, self.error, self.message = status, error, message


def invalid(message: str) -> CError:
    return CError(400, "InvalidArgumentError", message)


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
            "num_threads": 8, "batch_size": 100, "sync_threshold": h["sync_threshold"],
            "resize_factor": h["resize_factor"]}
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


_COUNTER = itertools.count()


class Record:
    __slots__ = ("id", "embedding", "document", "metadata", "uri")

    def __init__(self, rid, embedding, document, metadata, uri):
        self.id, self.embedding, self.document, self.metadata, self.uri = rid, embedding, document, metadata, uri


class CCollection:
    def __init__(self, name: str, database: str, tenant: str, metadata, space: str, hnsw: dict):
        self.id = str(uuid.uuid4())
        self.created = next(_COUNTER)
        self.name, self.database, self.tenant, self.metadata = name, database, tenant, metadata
        self.space, self.hnsw = space, hnsw
        self.records: dict[str, Record] = {}            # insertion order = Chroma's offset order
        self.dimension: int | None = None
        self.core: Collection | None = None

    def view(self) -> dict:
        h = _hnsw(self.space, self.hnsw)
        return {"id": self.id, "name": self.name,
                "configuration_json": {"hnsw": h, "spann": None, "embedding_function": None},
                "schema": _schema(self.space, h), "metadata": copy.deepcopy(self.metadata),
                "dimension": self.dimension, "tenant": self.tenant, "database": self.database,
                "log_position": 0, "version": 0}

    def distance(self, a, b) -> float:
        if self.space == "l2":
            return l2sq(a, b)
        if self.space == "ip":
            return 1.0 - dot(a, b)
        na, nb = norm(a), norm(b)
        return 1.0 - (dot(a, b) / (na * nb) if na and nb else 0.0)


class Simulator:
    VERSIONS = VERSIONS

    def __init__(self, version: str = "1.5"):
        version = ".".join(str(version).split(".")[:2])
        if version not in VERSIONS:
            raise ValueError(f"Chroma {version} is not simulated: choose one of {', '.join(VERSIONS)}")
        self.version = version
        self.databases: dict = {("default_tenant", "default_database"): {"id": str(uuid.uuid4()), "collections": {}}}
        self.calls: list = []

    @property
    def major(self) -> tuple:
        return tuple(int(x) for x in self.version.split("."))

    # ---- entry -----------------------------------------------------------------------------------------------
    def request(self, method: str, path: str, body=None) -> tuple:
        self.calls.append((method, path))
        if isinstance(body, (bytes, bytearray)):
            body = body.decode()
        raw = body if isinstance(body, str) else (json.dumps(body) if body is not None else "")
        try:
            try:
                data = json.loads(raw) if raw.strip() else None
            except ValueError as e:
                raise unparsable(f"{e.msg} at line {e.lineno} column {e.colno}") from None
            return self._route(method.upper(), path.split("?")[0], data, raw)
        except CError as e:
            return e.status, {"error": e.error, "message": e.message}

    def _route(self, method: str, path: str, data, raw: str):
        m = re.fullmatch(r"/api/v2/tenants/([^/]+)/databases", path)
        if m and method == "POST":
            return self._create_db(m.group(1), data)
        m = re.fullmatch(r"/api/v2/tenants/([^/]+)/databases/([^/]+)(?:/(.*))?", path)
        if not m:
            raise missing(f"no route for {method} {path}")
        tenant, dbname, rest = m.group(1), m.group(2), m.group(3) or ""
        if not rest:
            if method == "GET":
                db = self._db(tenant, dbname)
                return 200, {"id": db["id"], "name": dbname, "tenant": tenant}
            if method == "DELETE":
                self._db(tenant, dbname)
                del self.databases[(tenant, dbname)]
                return 200, {}
        db = self._db(tenant, dbname)
        if rest == "collections":
            if method == "POST":
                return 200, self._create(db, tenant, dbname, data or {})
            if method == "GET":
                return 200, [c.view() for c in sorted(db["collections"].values(), key=lambda c: c.created)]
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
                return 200, self._modify(db, self._by_id(db, key), data or {})
        c = self._by_id(db, key)
        if (method, action) == ("POST", "search"):
            raise CError(501, "ChromaError", "Error executing plan: Not implemented: Search operation is not implemented "
                                             "for local executor")
        handler = {("POST", "add"): self._add, ("POST", "upsert"): self._upsert, ("POST", "update"): self._update,
                   ("POST", "delete"): self._delete, ("POST", "get"): self._get, ("POST", "query"): self._query,
                   ("GET", "count"): lambda c, d, r: (200, len(c.records))}.get((method, action))
        if handler is None:
            raise missing(f"no route for {method} {path}")
        return handler(c, data if isinstance(data, dict) else {}, raw)

    # ---- databases and collections ----------------------------------------------------------------------------
    def _db(self, tenant: str, name: str) -> dict:
        db = self.databases.get((tenant, name))
        if db is None:
            raise missing(f"Database [{name}] not found")
        return db

    def _create_db(self, tenant: str, data) -> tuple:
        name = (data or {}).get("name")
        if (tenant, name) in self.databases:
            raise CError(409, "ChromaError", f"Database [{name}] already exists")
        self.databases[(tenant, name)] = {"id": str(uuid.uuid4()), "collections": {}}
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
    def _check_name(name):
        if not isinstance(name, str) or not NAME_RE.fullmatch(name) or ".." in name:
            raise invalid("Validation error: name: Expected a name containing 3-512 characters from [a-zA-Z0-9._-], "
                          f"starting and ending with a character in [a-zA-Z0-9]. Got: {name}")

    def _create(self, db: dict, tenant: str, dbname: str, data: dict) -> dict:
        name = data.get("name")
        self._check_name(name)
        if name in db["collections"]:
            if data.get("get_or_create"):
                return db["collections"][name].view()
            raise CError(409, "ChromaError", f"Collection [{name}] already exists")
        metadata = data.get("metadata")
        cfg = ((data.get("configuration") or {}).get("hnsw") or {}) if isinstance(data.get("configuration"), dict) else {}
        cfg = dict(cfg)
        if "space" in cfg and cfg["space"] not in SPACES:
            raise unparsable(f"configuration.hnsw.space: unknown variant `{cfg['space']}`, expected one of `l2`, "
                             f"`cosine`, `ip` at line 1 column {_value_end(raw_body(data), ['configuration', 'hnsw', 'space'])}")
        legacy = {"hnsw:construction_ef": "ef_construction", "hnsw:search_ef": "ef_search", "hnsw:M": "max_neighbors",
                  "hnsw:sync_threshold": "sync_threshold", "hnsw:resize_factor": "resize_factor"}
        for k, field in legacy.items():
            if k in (metadata or {}) and field not in cfg:
                cfg[field] = metadata[k]
        space = cfg.get("space") or (metadata or {}).get("hnsw:space") or "l2"
        c = CCollection(name, dbname, tenant, metadata, space, cfg)
        db["collections"][name] = c
        return c.view()

    def _modify(self, db: dict, c: CCollection, data: dict) -> dict:
        new = data.get("new_name")
        if new is not None and new != c.name:
            self._check_name(new)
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
        for k in ("ef_search", "num_threads", "batch_size", "sync_threshold", "resize_factor"):
            if k in hnsw:
                c.hnsw[k] = hnsw[k]
        return {}

    # ---- writing records ----------------------------------------------------------------------------------------
    def _columns(self, data: dict, raw: str, need_embeddings: bool) -> list:
        ids = data.get("ids")
        if ids is None:
            raise unparsable("missing field `ids`" + _end(raw))
        n = len(ids)
        cols = {k: data.get(k) for k in ("embeddings", "documents", "metadatas", "uris")}
        if need_embeddings and cols["embeddings"] is None and "embeddings" not in data:
            raise unparsable("missing field `embeddings`" + _end(raw))
        for k, v in cols.items():
            if v is not None and len(v) != n:
                raise invalid("Inconsistent number of IDs, embeddings, documents, URIs and metadatas")
        for i, md in enumerate(cols["metadatas"] or []):
            for key, val in (md or {}).items():
                if not self._metadata_value_ok(val):
                    raise unparsable(f"metadatas[{i}].{key}: data did not match any variant of untagged enum "
                                     f"MetadataValue at line 1 column {_meta_column(raw, ['metadatas', i, key])}")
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
        rows = self._columns(data, raw, True)
        self._check_dim(c, rows)
        self._set_dim(c, rows)
        self._check_dim(c, rows)                       # a batch that disagrees with its own first row
        for rid, emb, doc, md, uri in rows:
            if rid not in c.records:                   # an id that exists (also earlier in this batch) is skipped
                self._store(c, rid, emb, doc, md, uri)
        return 201, {}

    def _upsert(self, c: CCollection, data: dict, raw: str):
        rows = self._columns(data, raw, True)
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
        rows = self._columns(data, raw, False)
        self._check_dim(c, rows)
        for rid, emb, doc, md, uri in rows:
            old = c.records.get(rid)
            if old is not None:                        # missing ids are ignored
                self._store(c, rid, emb, doc, md, uri, old)
        return 200, {}

    def _delete(self, c: CCollection, data: dict, raw: str):
        ids, where, wdoc = data.get("ids"), data.get("where"), data.get("where_document")
        pred = self._predicate(where, wdoc)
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
    def _shown(rec: Record, col: str):
        if col == "embeddings":
            return [short32(x) for x in rec.embedding] if rec.embedding is not None else None
        return {"documents": rec.document, "metadatas": copy.deepcopy(rec.metadata), "uris": rec.uri}[col]

    def _get(self, c: CCollection, data: dict, raw: str):
        include = data.get("include", ["documents", "metadatas"])
        pred = self._predicate(data.get("where"), data.get("where_document"))
        ids = data.get("ids")
        rows = [r for r in c.records.values() if (ids is None or r.id in ids) and pred(r)]
        off = data.get("offset") or 0
        rows = rows[off:] if data.get("limit") is None else rows[off:off + data["limit"]]
        out = {"ids": [r.id for r in rows]}
        for col in ("embeddings", "documents", "uris", "metadatas"):
            out[col] = [self._shown(r, col) for r in rows] if col in include else None
        out["include"] = include
        return 200, out

    def _query(self, c: CCollection, data: dict, raw: str):
        if "query_embeddings" not in data:
            raise unparsable("missing field `query_embeddings`" + _end(raw))
        include = data.get("include", ["documents", "metadatas", "distances"])
        n = data.get("n_results", 10)
        pred = self._predicate(data.get("where"), data.get("where_document"))
        ids = data.get("ids")
        if ids is not None and any(i not in c.records for i in ids):
            raise CError(500, "InternalError", "Error executing plan: Internal error: Error finding id")
        qs = data["query_embeddings"]
        for q in qs:
            if c.dimension is not None and len(q) != c.dimension:
                raise invalid(f"Collection expecting embedding with dimension of {c.dimension}, got {len(q)}")
        out = {k: [] for k in ("ids", "embeddings", "documents", "uris", "metadatas", "distances")}
        for q in qs:
            q32 = list(Space(len(q), "dot", normalize=False).prepare(q))
            cand = [r for r in c.records.values() if r.embedding is not None and (ids is None or r.id in ids)
                    and pred(r)]
            scored = sorted(((c.distance(r.embedding, q32), i, r) for i, r in enumerate(cand)), key=lambda x: x[:2])
            top = scored[:n]
            out["ids"].append([r.id for _, _, r in top])
            out["distances"].append([short32(d) for d, _, _ in top])
            for col in ("embeddings", "documents", "uris", "metadatas"):
                out[col].append([self._shown(r, col) for _, _, r in top])
        for col in ("embeddings", "documents", "uris", "metadatas", "distances"):
            if col not in include:
                out[col] = None
        out["include"] = include
        return 200, out


def _value_end(raw: str, path: list) -> int:
    from .qdrant import value_end
    end = value_end(raw, path)
    return end if end is not None else len(raw)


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
