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
import random
import time
import uuid
from json.decoder import scanstring

from . import qfilter, qsearch, qvalidate
from .core import BadVector, Collection, Space, f32, higher_is_better, short32
from .persist import Persistent
from .server import Text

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


def bad(message: str) -> QError:
    return QError(400, "Bad request: " + message)


def over(name: str, got, most) -> QError:
    g, m = qfilter.rust_num(got), qfilter.rust_num(most)
    return bad(f'Limit exceeded {g} > {m} for "{name}". Help: Reduce the "{name}" parameter to or below {m}.')


def not_found(message: str) -> QError:
    return QError(404, "Not found: " + message)


def invalid(field_errors: list) -> QError:
    return QError(422, "Validation error in JSON body: [" + ", ".join(field_errors) + "]")


# ---- numbers as Qdrant prints them -------------------------------------------------------------------------------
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
    raise fmt(f"value {qvalidate.id_text(value)} is not a valid point ID, valid values are either an unsigned integer "
              "or a UUID")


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


def value_start(raw: str, path: list) -> int | None:
    end = value_end(raw, path)
    if end is None:
        return None
    dec = json.JSONDecoder()
    for i in range(end - 1, -1, -1):          # the value that ends there starts at the first index that decodes to it
        try:
            _, e = dec.raw_decode(raw, i)
        except ValueError:
            continue
        if e == end and raw[i] in "[{":
            return i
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
    def __init__(self, name: str, config: dict, vectors: dict, unnamed: bool, sparse: dict | None = None,
                 created: datetime.datetime | None = None):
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
        self.strict = config.get("strict_mode_config")
        self.facet_seen: dict = {}
        self.op = 0
        self.versions: dict = {}
        self.payload_schema: dict = {}
        self.created = created or datetime.datetime.now(datetime.timezone.utc)

    def remember(self, point):
        """The keyword values an index has seen (they outlive the point, as in Qdrant's index)."""
        for key, idx in self.payload_schema.items():
            if idx.get("data_type") in ("keyword", "integer", "bool", "uuid"):
                for v in qfilter.values(point.payload, key):
                    if isinstance(v, (str, int)):
                        self.facet_seen.setdefault(key, set()).add((type(v).__name__, v))

    def next_op(self) -> int:
        self.op += 1
        return self.op


# the release each version stands for (recorded on the qdrant/qdrant images), and the plain-text health answers
RELEASES = {"1.18": ("1.18.3", "db8fa43fcb6aedec1e739487e17a99731b74590a"),
            "1.19": ("1.19.2", "016542aa5deb6c66380bb137badf73d54f742bde"),
            "1.20": ("1.20.3", "0e7061a7ad2e0660ca7507ad154eb2e95e6f51c6")}
SERVICE_TEXT = {"/healthz": "healthz check passed", "/livez": "healthz check passed", "/readyz": "all shards are ready"}


class Simulator(Persistent):
    """Qdrant in memory. `request()` answers in the process."""

    VERSIONS = VERSIONS

    def __init__(self, version: str = "1.20", path=None, snapshot_every: int = 1000):
        """version: "1.18", "1.19" or "1.20". path: a folder that keeps the state across restarts (see persist.py);
        without one the state lives in memory only."""
        version = ".".join(str(version).lstrip("v").split(".")[:2])
        if version not in VERSIONS:
            raise ValueError(f"Qdrant {version} is not simulated: choose one of {', '.join(VERSIONS)}")
        self.version = version
        self.collections: dict[str, QCollection] = {}
        self.aliases: dict[str, str] = {}
        self.calls: list = []
        self.random = random.Random(0)                 # what {"sample": "random"} draws from; seed it for another order
        if path is not None:
            self._open_store(path, snapshot_every)

    @property
    def major(self) -> tuple:
        return tuple(int(x) for x in self.version.split("."))

    def _cluster_info(self, name: str) -> dict:
        """GET /collections/{name}/cluster on a single node: every shard local and Active (recorded). How real Qdrant
        spreads points over several shards is its own hash; here they go round-robin by insertion order. An alias
        names its collection (recorded)."""
        c = self.collections.get(self.aliases.get(name, name))
        if c is None:
            raise QError(404, f"Not found: Collection `{name}` doesn't exist!")
        shards = max(1, int((c.config or {}).get("shard_number") or 1))
        count = len(c.core.points)
        local = [{"shard_id": i, "points_count": count // shards + (1 if i < count % shards else 0), "state": "Active"}
                 for i in range(shards)]
        return {"peer_id": self.__dict__.setdefault("_peer_id", 2031724328618094), "shard_count": shards,
                "local_shards": local, "remote_shards": [], "shard_transfers": []}

    # ---- entry -----------------------------------------------------------------------------------------------
    def _handle(self, method: str, path: str, body=None) -> tuple:
        started = time.perf_counter()
        self.calls.append((method, path))
        plain = path.split("?", 1)[0].rstrip("/") or "/"
        if method.upper() == "GET" and plain in SERVICE_TEXT:            # health checks answer plain text
            return 200, Text(SERVICE_TEXT[plain])
        if method.upper() == "GET" and plain == "/":
            full, commit = RELEASES[self.version]
            return 200, {"title": "qdrant - vector search engine", "version": full, "commit": commit}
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
        if parts == ["cluster"] and method == "GET":            # a single node, no distributed mode (recorded)
            return 200, {"status": "disabled"}
        if len(parts) == 3 and parts[0] == "collections" and parts[2] == "cluster" and method == "GET":
            return 200, self._cluster_info(parts[1])
        if parts == ["collections"] and method == "GET":
            return 200, {"collections": [{"name": n} for n in self.collections]}
        if parts == ["aliases"] and method == "GET":
            return 200, {"aliases": [{"alias_name": a, "collection_name": c} for a, c in self.aliases.items()]}
        if parts == ["collections", "aliases"] and method == "POST":
            return 200, self._alias_actions(data)
        if len(parts) < 2 or parts[0] != "collections":
            raise QError(404, "")
        name, rest = parts[1], parts[2:]
        if rest[:2] == ["points", "query"]:
            data = qvalidate.read_vectors(data)
        try:
            self._validate(method, rest, data)
        except qvalidate.Format as e:
            raise self._format(e, raw) from None
        except qvalidate.Invalid as e:
            raise invalid(e.items) from None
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
            return 200, {"aliases": [{"alias_name": a, "collection_name": c} for a, c in self.aliases.items()
                                     if c == name]}
        self._check_filters(method, rest, data, raw)
        self._check_limits("/".join(rest), data)
        rules = qvalidate.check_points_rules("/".join(rest), method, data)
        if rules:
            raise invalid(rules)
        if name in self.collections or name in self.aliases:
            c = self._get(name)
            if c.strict and c.strict.get("enabled"):
                self._strict(c, method, "/".join(rest), data if isinstance(data, dict) else {}, params)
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
        if where.startswith("points/search/matrix"):
            if isinstance(data.get("sample"), int) and data["sample"] < 2:
                raise invalid([f"search_request.sample: value {data['sample']} invalid, must be 2 or larger"])
            if data.get("limit") == 0:
                raise invalid(["search_request.limit: value 0 invalid, must be 1 or larger"])
            return
        prefix = {"points/search": "search_request", "points/query": "internal",
                  "points/recommend": "recommend_request", "points/discover": "discover_request"}.get(where)
        if prefix and data.get("limit") == 0:
            raise invalid([f"{prefix}.limit: value 0 invalid, must be 1 or larger"])
        if prefix:
            sel = ((data.get("params") or {}).get("acorn") or {}).get("max_selectivity")
            if isinstance(sel, (int, float)) and not 0 <= sel <= 1:
                raise invalid([f"{prefix}.params.acorn.max_selectivity: value {sel} invalid, must be from 0.0 to 1.0"])
            ov = ((data.get("params") or {}).get("quantization") or {}).get("oversampling")
            if isinstance(ov, (int, float)) and ov < 1:
                raise invalid([f"{prefix}.params.quantization.oversampling: value {ov} invalid, must be 1.0 or larger"])
        q = data.get("query")
        if where == "points/query" and isinstance(q, dict):
            rec = q.get("recommend")
            if isinstance(rec, dict) and not rec.get("positive") and not rec.get("negative"):
                raise invalid(["internal.query.recommend.positives, negatives: Validation error: At least one positive "
                               "or negative vector/id must be provided [{}]"])
            rrf = q.get("rrf")
            if isinstance(rrf, dict) and isinstance(rrf.get("k"), int) and rrf["k"] < 1:
                raise invalid([f"internal.query.rrf.k: value {rrf['k']} invalid, must be 1 or larger"])
            mmr = q.get("mmr")
            if isinstance(mmr, dict) and isinstance(mmr.get("diversity"), (int, float)) and \
                    not 0 <= mmr["diversity"] <= 1:
                shown = repr(f32(mmr["diversity"]))
                raise invalid([f"internal.query.mmr.diversity: value {shown} invalid, must be from 0.0 to 1.0"])

    def _validate(self, method: str, rest: list, data):
        """Format errors first (the parser), then rule errors (422), before the request runs."""
        if not isinstance(data, dict):
            return
        where = "/".join(rest)
        if not rest and method in ("PUT", "PATCH"):
            qvalidate.check_collection_body(data, self.major, patch=method == "PATCH")
            rules = qvalidate.collection_rules(data)
        elif where == "index" and method == "PUT":
            qvalidate.check_index_body(data)
            rules = qvalidate.index_rules(data, self.major)
        else:
            qvalidate.check_points_body(where, method, data, 0, self.major)
            rules = None
        if rules:
            raise qvalidate.Invalid(rules)

    def _format(self, e, raw: str) -> QError:
        if e.path is None:
            where = end_column(raw)
        elif e.path == []:
            where = ""
        elif e.path[-1] is None:
            where = column(raw, e.path[:-1])
        elif e.at_start:
            start = value_start(raw, e.path)
            where = "" if start is None else f" at line 1 column {start}"
        else:
            end = value_end(raw, e.path)
            where = "" if end is None else f" at line 1 column {end}"
        return fmt(e.message + where)

    READS = ("points/search", "points/search/batch", "points/query", "points/query/batch", "points/recommend",
             "points/recommend/batch", "points/discover", "points/discover/batch", "points/search/groups",
             "points/query/groups", "points/recommend/groups", "facet", "points/count", "points/scroll")
    UPDATES = ("points/delete", "points/payload", "points/payload/delete", "points/payload/clear",
               "points/vectors/delete")

    def _strict(self, c: QCollection, method: str, where: str, data: dict, params: dict):
        s = c.strict
        if s.get("max_timeout") is not None and params.get("timeout", "").isdigit() and \
                int(params["timeout"]) > s["max_timeout"]:
            raise over("timeout", int(params["timeout"]), s["max_timeout"])
        if method == "PUT" and where == "points":
            n = len(data.get("points") or (data.get("batch") or {}).get("ids") or [])
            if s.get("upsert_max_batchsize") is not None and n > s["upsert_max_batchsize"]:
                raise over("upsert limit", n, s["upsert_max_batchsize"])
        if method == "PUT" and where in ("points", "points/vectors"):
            for pnt in data.get("points") or []:
                for name, v in (pnt.get("vector") or {}).items() if isinstance(pnt.get("vector"), dict) else []:
                    mv = ((s.get("multivector_config") or {}).get(name) or {}).get("max_vectors")
                    if mv is not None and isinstance(v, list) and v and isinstance(v[0], list) and len(v) > mv:
                        raise bad(f"Multivector '{name}' has a limit of {mv} vectors, but {len(v)} were provided!")
                    ml = ((s.get("sparse_config") or {}).get(name) or {}).get("max_length")
                    if ml is not None and isinstance(v, dict) and len(v.get("indices") or []) > ml:
                        raise bad(f"Sparse vector '{name}' has a limit of {ml} indices, but "
                                  f"{len(v.get('indices') or [])} were provided!")
        bodies = data.get("searches") if isinstance(data.get("searches"), list) else [data]
        if where in self.READS:
            for b in bodies:
                self._strict_search(c, s, b, where)
            for b in bodies:
                self._strict_filter(c, s, b.get("filter"), s.get("unindexed_filtering_retrieve", True))
        if where in self.UPDATES:
            self._strict_filter(c, s, data.get("filter"), s.get("unindexed_filtering_update", True))

    def _strict_search(self, c, s, b: dict, where: str):
        most = s.get("max_query_limit")
        if most is not None and where != "points/count":
            for lim in self._limits(b):
                if lim > most:
                    raise over("limit", lim, most)
        prm = b.get("params") or {}
        if prm.get("exact") and s.get("search_allow_exact") is False:
            raise bad("Exact search disabled!. Help: Set exact=false.")
        if prm.get("hnsw_ef") is not None and s.get("search_max_hnsw_ef") is not None and \
                prm["hnsw_ef"] > s["search_max_hnsw_ef"]:
            raise over("hnsw_ef", prm["hnsw_ef"], s["search_max_hnsw_ef"])
        ov = (prm.get("quantization") or {}).get("oversampling")
        if ov is not None and s.get("search_max_oversampling") is not None and ov > s["search_max_oversampling"]:
            raise over("oversampling", ov, s["search_max_oversampling"])

    def _limits(self, b: dict) -> list:
        out = [b["limit"]] if isinstance(b.get("limit"), int) else []
        pre = b.get("prefetch")
        for p in (pre if isinstance(pre, list) else [pre] if pre else []):
            out += self._limits(p)
        return out

    @staticmethod
    def _conditions(f) -> list:
        out = []
        if not isinstance(f, dict):
            return out
        for clause in ("must", "should", "must_not"):
            items = f.get(clause)
            for c in (items if isinstance(items, list) else [items] if items else []):
                if isinstance(c, dict) and any(k in c for k in ("must", "should", "must_not")):
                    out += Simulator._conditions(c)
                else:
                    out.append(c)
        return out

    def _strict_filter(self, c: QCollection, s: dict, f, unindexed_ok):
        conds = self._conditions(f)
        most = s.get("filter_max_conditions")
        if most is not None and len(conds) > most:
            raise bad(f"Filter condition limit reached ({len(conds)} > {most}). Help: Reduce the amount of conditions "
                      "of your filter.")
        size = s.get("condition_max_size")
        for cond in conds:
            m = cond.get("match") if isinstance(cond, dict) else None
            for k in ("any", "except"):
                if size is not None and isinstance(m, dict) and isinstance(m.get(k), list) and len(m[k]) > size:
                    raise bad(f"Condition size limit reached ({len(m[k])} > {size}). Help: Reduce the size of your "
                              "condition.")
        if unindexed_ok is not False:
            return
        for cond in conds:
            if not isinstance(cond, dict) or "key" not in cond:
                continue
            types = self._index_types(cond)
            have = (c.payload_schema.get(cond["key"]) or {}).get("data_type")
            if types and have not in types:
                raise bad(f'Index required but not found for "{cond["key"]}" of one of the following types: '
                          f'[{", ".join(types)}]. Help: Create an index for this key or use a different filter.')

    @staticmethod
    def _index_types(cond: dict) -> list:
        m = cond.get("match")
        if isinstance(m, dict):
            v = m.get("value", (m.get("any") or m.get("except") or [None])[0] if ("any" in m or "except" in m) else None)
            if "text" in m or "phrase" in m:
                return ["text"]
            if isinstance(v, bool):
                return ["bool"]
            if isinstance(v, int):
                return ["integer"]
            if isinstance(v, str):
                return ["keyword"]
        if "range" in cond:
            r = cond["range"] or {}
            return ["datetime"] if any(isinstance(x, str) for x in r.values()) else ["integer", "float"]
        if any(k in cond for k in ("geo_radius", "geo_bounding_box", "geo_polygon")):
            return ["geo"]
        return []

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
                    raise fmt(e.message + end_column(raw)) from None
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
        for dup in (n for n in (data.get("sparse_vectors") or {}) if n in cfg):
            raise wrong(f"Dense and sparse vector names must be unique - duplicate found with '{dup}'")
        if data.get("sparse_vectors") and not cfg:
            unnamed = False
        c = QCollection(name, data, cfg, unnamed, data.get("sparse_vectors"), self._fresh("now"))
        self.collections[name] = c
        return 200, True

    @staticmethod
    def _one_params(v):
        if not isinstance(v, dict) or "size" not in v or "distance" not in v:
            return None
        size = v["size"]
        if not isinstance(size, int) or isinstance(size, bool) or size < 1 or v["distance"] not in DISTANCES:
            return None
        if v.get("datatype") not in (None, "float32", "uint8", "float16"):
            return None
        mv = v.get("multivector_config")
        if mv is not None and (not isinstance(mv, dict) or mv.get("comparator") != "max_sim"):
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
        for k in ("optimizers_config", "hnsw_config"):         # wal_config cannot change after creation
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
                if k not in ("on_disk", "hnsw_config", "quantization_config"):
                    continue                           # size, distance, datatype, multivector: fixed at creation
                old = c.vectors[vname].get(k)
                c.vectors[vname][k] = {**old, **v} if isinstance(old, dict) and isinstance(v, dict) else v
        for sname, upd in (data.get("sparse_vectors") or {}).items():
            if sname not in c.sparse:
                raise wrong(f"Not existing vector name error: {sname}")
            c.sparse[sname] = {**(c.sparse.get(sname) or {}), **(upd or {})}
        if isinstance(data.get("strict_mode_config"), dict):
            c.strict = {**(c.strict or {}), **data["strict_mode_config"]}
        if "optimizers_config" in data:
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
        out = {"status": status, "optimizer_status": "ok",
               "points_count": len(c.core.points), "segments_count": segments,
               "indexed_vectors_count": c.stats.indexed,
               "config": {"params": params, "hnsw_config": hnsw, "optimizer_config": opt, "wal_config": wal,
                          "quantization_config": cfg.get("quantization_config"),
                          **({"strict_mode_config": c.strict} if c.strict is not None else {})},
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
                if a["alias_name"] in self.collections:
                    raise QError(409, f"Wrong input: Collection `{a['alias_name']}` already exists"
                                 + ("!" if self.major < (1, 19) else ""))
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
                names = [k for k in vector if k]
                raise wrong(f"Not existing vector name error: {names[0] if self.major >= (1, 20) else names[-1]}")
            for k, v in vector.items():
                if isinstance(v, list) and not v:
                    raise invalid([f"{where}.vector.{k}: dense vector must not be empty"])
                if k not in c.spaces:
                    raise wrong(f"Not existing vector name error: {k}")
            return dict(vector)
        raise fmt("data did not match any variant of untagged enum VectorStruct")

    def _check_dims(self, c: QCollection, vectors: dict):
        self._stored(c, vectors)

    def _stored(self, c: QCollection, vectors: dict, named: bool = True) -> tuple:
        """({dense name: stored row}, {multi or sparse name: stored value}), every vector checked."""
        dense, special = {}, {}
        for k, v in vectors.items():
            sp = c.spaces[k]
            if sp.kind == "sparse":
                if not isinstance(v, dict):
                    raise wrong("Conversion between sparse and regular vectors failed")
                special[k] = qsearch.Sparse(v.get("indices", []), v.get("values", []))
                continue
            if isinstance(v, dict):
                raise wrong("Conversion between sparse and regular vectors failed")
            rows = v if v and isinstance(v[0], list) else [v]
            if sp.kind != "multi" and (len(rows) > 1 or (v and isinstance(v[0], list))):
                raise wrong("Conversion between multi and regular vectors failed")
            for r in rows:
                if len(r) != sp.size:
                    suffix = f" for vector '{k}'" if named and k and sp.kind == "dense" else ""
                    raise wrong(f"Vector dimension error: expected dim: {sp.size}, got {len(r)}{suffix}")
            if sp.kind == "multi":
                special[k] = sp.stored_multi(rows)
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
        if not data:
            raise fmt("Invalid PointInsertOperations format")
        if data.get("points") == [] or (isinstance(data.get("batch"), dict) and data["batch"].get("ids") == []):
            raise bad("Empty update request")
        if not qvalidate.upsert_vectors_ok(data):
            raise fmt("data did not match any variant of untagged enum VectorStruct")
        try:
            items = self._parse_points(c, data)
            items = self._conditional(c, data, items)
            staged = [(pid, *self._stored(c, vectors), pay) for pid, vectors, pay in items]
        except QError as e:                            # found while applying: the operation id is used
            if "dimension error" in e.message or "Conversion between" in e.message:
                c.next_op()
            raise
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

    def _conditional(self, c: QCollection, data: dict, items: list) -> list:
        """update_filter: existing points are changed only when they match; update_mode: insert_only keeps existing
        points as they are, update_only adds no new point (recorded on 1.18-1.20)."""
        mode = data.get("update_mode")
        uf = data.get("update_filter")
        pred = qfilter.compile_filter(uf, c.payload_schema, self.major) if uf else None
        out = []
        for item in items:
            old = c.core.points.get(item[0])
            if old is not None and (mode == "insert_only" or (pred is not None and not pred(old))):
                continue
            if old is None and mode == "update_only":
                continue
            out.append(item)
        return out

    def _selected_ids(self, c: QCollection, data: dict) -> list:
        if data.get("points") == []:
            raise bad("Empty update request")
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
        for pid in ids:
            c.remember(c.core.points[pid])
        c.core.delete(ids)
        for pid in ids:
            c.versions.pop(pid, None)
        return self._op_result(c, params)

    def _payload_targets(self, c: QCollection, data: dict) -> tuple:
        """(points that exist, the first id that does not). Real Qdrant changes the points that exist and then
        answers 404 for the first missing one; the operation id is used either way."""
        if data.get("points") == []:
            raise bad("Empty update request")
        if "points" not in data and "filter" not in data:
            raise fmt("Either list of point ids or filter must be provided")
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
        if isinstance(data, dict) and "payload" not in data:        # the body is read before the points (recorded)
            raise fmt("missing field `payload`" + (end_column(raw) if isinstance(raw, str) else ""))
        c = self._get(name)
        ids, missing = self._payload_targets(c, data)
        for pid in ids:
            if data.get("key"):
                qfilter.set_at(c.core.points[pid].payload, data["key"], data.get("payload") or {})
            else:
                qfilter.merge(c.core.points[pid].payload, data.get("payload") or {})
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
        uf = data.get("update_filter")
        pred = qfilter.compile_filter(uf, c.payload_schema, self.major) if uf else None
        for n, p in enumerate(data.get("points", [])):
            pid = parse_id(p.get("id"))
            if pid not in c.core.points:
                missing = pid if missing is None else missing
                continue
            if pred is not None and not pred(c.core.points[pid]):
                continue
            vectors = self._point_vectors(c, p.get("vector"), f"points[{n}].vector")
            self._stored(c, vectors, named=False)
            staged.append((pid, vectors))
        for pid, vectors in staged:
            old = c.core.points[pid]
            dense, special = self._stored(c, vectors)
            c.core.upsert([(pid, dense, old.payload)], merge_vectors=True)
            c.core.points[pid].vectors.update(special)
        return self._finish(c, params, [pid for pid, _ in staged], missing)

    def _delete_vectors(self, name, data, params, raw):
        c = self._get(name)
        if data.get("points") == []:
            raise bad("Empty update request")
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
        most = (c.strict or {}).get("max_payload_index_count") if (c.strict or {}).get("enabled") else None
        if most is not None and data.get("field_name") not in c.payload_schema and len(c.payload_schema) >= most:
            raise bad(f"Collection already has the maximum number of payload indices ({most}). Help: Please delete an "
                      "existing index before creating a new one.")
        schema = data.get("field_schema")
        if schema is None:
            raise bad("Can't auto-detect field type, please specify `field_schema` in the request")
        kind = schema if isinstance(schema, str) else (schema or {}).get("type")
        shown = None
        if isinstance(schema, dict):
            known = {"integer": ("lookup", "range", "is_principal", "on_disk"), "float": ("is_principal", "on_disk"),
                     "datetime": ("is_principal", "on_disk"), "keyword": ("is_tenant", "on_disk"),
                     "uuid": ("is_tenant", "on_disk"), "geo": ("on_disk",), "bool": ("on_disk",),
                     "text": ("tokenizer", "min_token_len", "max_token_len", "lowercase", "on_disk",
                              "phrase_matching", "stopwords", "stemmer", "ascii_folding")}.get(kind, ())
            shown = {"type": kind, **{k: schema[k] for k in schema if k in known}}
            if kind == "integer":
                shown = {"type": kind, "lookup": schema.get("lookup"), "range": schema.get("range"),
                         **{k: schema[k] for k in schema if k in known}}
            if kind in ("integer", "float", "datetime"):
                shown.setdefault("is_principal", None)
        entry = {"data_type": kind, **({"params": shown} if shown else {})}
        if c.payload_schema.get(data.get("field_name")) != entry or self.major < (1, 20):
            c.next_op()                # recorded: two operation ids, one on 1.20 when the same index is made again
        c.payload_schema[data.get("field_name")] = entry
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
        if not self._has_range(c, key):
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

    @staticmethod
    def _has_range(c: QCollection, key) -> bool:
        index = c.payload_schema.get(key) or {}
        if index.get("data_type") not in ("integer", "float", "datetime"):
            return False
        return (index.get("params") or {}).get("range", True) is not False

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

    def _estimate(self, c: QCollection, f) -> int:
        """Qdrant's cardinality estimate (count with exact=false): an indexed match counts exactly, anything else
        is half the points; must multiplies the shares, must_not takes the rest, should adds them up."""
        total = len(c.core.points)
        if total == 0:
            return 0

        def share(cond) -> float:
            if isinstance(cond, dict) and any(k in cond for k in ("must", "should", "must_not")):
                return part(cond)
            if isinstance(cond, dict) and "key" in cond and cond["key"] in c.payload_schema and "match" in cond:
                pred = qfilter.compile_filter({"must": [cond]}, c.payload_schema, self.major)
                return sum(1 for p in c.core.points.values() if pred(p)) / total
            if isinstance(cond, dict) and "has_id" in cond:
                return min(1.0, len(cond["has_id"]) / total)
            return (total // 2) / total

        def many(x):
            return x if isinstance(x, list) else [x] if x else []

        def part(f) -> float:
            s = 1.0
            for cond in many(f.get("must")):
                s *= share(cond)
            for cond in many(f.get("must_not")):
                s *= 1 - share(cond)
            should = many(f.get("should"))
            if should:
                miss = 1.0
                for cond in should:
                    miss *= 1 - share(cond)
                s *= 1 - miss
            return s
        return int(round(part(f) * total)) if f else total

    def _count(self, name, data, params, raw):
        c = self._get(name)
        if data.get("exact") is False:
            return {"count": self._estimate(c, data.get("filter"))}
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
                raise wrong("Conversion between sparse and regular vectors failed")
            return qsearch.Sparse(value.get("indices", []), value.get("values", []))
        if isinstance(value, dict):
            raise wrong("Conversion between sparse and regular vectors failed")
        if not isinstance(value, list):
            raise NotSimulated(f"query value {type(value).__name__}")
        rows = value if value and isinstance(value[0], list) else [value]
        for r in rows:
            if len(r) != sp.size:
                raise wrong(f"Vector dimension error: expected dim: {sp.size}, got {len(r)}")
        if len(rows) > 1 or (value and isinstance(value[0], list)):
            if sp.kind != "multi":
                raise wrong("Conversion between multi and regular vectors failed")
            return [sp.prepare_row(r) for r in rows]
        return sp.prepare_row(rows[0])

    def _lookup(self, lookup) -> QCollection:
        name = lookup.get("collection") if isinstance(lookup, dict) else lookup
        real = self.aliases.get(name, name)
        c = self.collections.get(real)
        if c is None:
            raise not_found(f"Collection {name} not found")
        return c

    def _example(self, c: QCollection, sp: qsearch.Space, ex, lookup, as_given: bool = False):
        """(prepared vector, id to leave out of the results or None) for a vector or a point id."""
        if isinstance(ex, (list, dict)):
            ready = self._prepare(sp, ex)
            return ([f32(x) for x in ex] if as_given and sp.kind == "dense" else ready), None
        pid = parse_id(ex)
        src, name = c, sp.name
        if lookup:
            src = self._lookup(lookup)
            name = lookup.get("vector", sp.name) if isinstance(lookup, dict) else sp.name
            name = name if name is not None else ""
        p = src.core.points.get(pid)
        if p is None:
            raise not_found(f"No point with id {pid} found")
        return p.vectors.get(name), (None if lookup else pid)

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
            parent = q.get("filter")

            def scoped(p):                             # recorded: the outer filter applies inside prefetches too
                if not parent:
                    return p
                own = p.get("filter")
                return {**p, "filter": {"must": [parent] + ([own] if own else [])}}
            lists = [self._run_query(c, scoped(p), candidates) for p in (pre if isinstance(pre, list) else [pre])]
            pool: dict = {}
            for found in lists:
                for p, *_ in found:
                    pool.setdefault(p.id, p)
            candidates = list(pool.values())
        query = q.get("query")
        using, lookup = q.get("using"), q.get("lookup_from")
        mmr = None
        if isinstance(query, dict) and "nearest" in query:
            mmr = query.get("mmr")
            query = query["nearest"]
        if isinstance(query, dict) and ("fusion" in query or "rrf" in query):
            if not lists:
                raise wrong("Validation failed: cannot apply Fusion without prefetches")
            ranked = [[(r[0].id, r[1]) for r in found] for found in (lists or [])]
            if "rrf" in query:
                spec = query["rrf"] or {}
                weights = spec.get("weights")
                if weights is not None and len(weights) != len(ranked):
                    raise wrong(f"Validation failed: RRF weights length ({len(weights)}) does not match number of "
                                f"prefetches ({len(ranked)})")
                fused = qsearch.rrf_k(ranked, int(spec.get("k", 2)), weights)
            else:
                fused = (qsearch.rrf if query["fusion"] == "rrf" else qsearch.dbsf)(ranked)
            byid = {p.id: p for p in candidates or []}
            scored = {pid: (s, s) for pid, s in fused.items()}
            return [(p, s, None) for p, s in self._rank(c, None, None, q, candidates=[byid[i] for i in scored],
                                                         scorer=lambda p: scored[p.id], limit=limit)]
        if isinstance(query, dict) and "formula" in query:
            if not lists:
                raise wrong("Validation failed: cannot apply Formula without prefetches")
            try:
                qsearch.check_formula(query["formula"])
            except qsearch.FormulaError as e:
                raise wrong(str(e)) from None
            per = [{r[0].id: r[1] for r in found} for found in lists]
            defaults = query.get("defaults") or {}
            # which point fails first follows Qdrant's segment order: recorded as numbers first on 1.18 and 1.20
            for p in (candidates or []) if self.major != (1, 19) else []:
                try:
                    qsearch.check_numbers(query["formula"], defaults, lambda k, p=p: qfilter.values(p.payload, k))
                except qsearch.FormulaError as e:
                    raise wrong(str(e)) from None

            def scorer(p):
                pred = None

                def matches(cond):
                    nonlocal pred
                    return qfilter.compile_filter({"must": [cond]}, c.payload_schema, self.major)(p)
                try:
                    s = qsearch.formula(query["formula"], [d.get(p.id) for d in per], p.payload, defaults, matches,
                                        lambda k: qfilter.values(p.payload, k), qfilter.parse_datetime)
                except qsearch.FormulaError as e:
                    raise wrong(str(e)) from None
                return s, s
            return [(p, s, None) for p, s in self._rank(c, None, None, q, candidates=candidates or [],
                                                         scorer=scorer, limit=limit)]
        if query is None:
            if q.get("prefetch"):
                raise bad("A query is needed to merge the prefetches. Can't have prefetches without defining a query.")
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
            if not self._has_range(c, key):
                raise wrong(f"No range index for `order_by` key: `{key}`. Please create one to use `order_by`. "
                            "Check https://qdrant.tech/documentation/concepts/indexing/#payload-index to see which "
                            "payload schemas support Range conditions")
            fake = {**q, "order_by": ob, "with_payload": True}
            pred = qfilter.compile_filter(q.get("filter"), c.payload_schema, self.major)
            if candidates is not None:
                allowed = {p.id for p in candidates}
                base = pred
                pred = lambda p: p.id in allowed and base(p)  # noqa: E731
            rows = self._ordered_rows(c, fake, pred)
            off = q.get("offset") or 0
            return [(p, 1.0, 0, ov) for ov, p in rows[off:off + q.get("limit", 10)]]
        if isinstance(query, dict) and "sample" in query:
            pred = qfilter.compile_filter(q.get("filter"), c.payload_schema, self.major)
            pts = [p for p in (candidates if candidates is not None else c.core.points.values()) if pred(p)]
            self.random.shuffle(pts)
            return [(p, 1.0, 0) for p in pts[:q.get("limit", 10)]]
        sp = self._space(c, using)
        if isinstance(query, dict) and "relevance_feedback" in query:
            return self._feedback(c, sp, query["relevance_feedback"], q, lookup, candidates, limit)
        if isinstance(query, dict) and "recommend" in query:
            return self._recommend(c, sp, query["recommend"], q, lookup, candidates, limit)
        if isinstance(query, dict) and ("discover" in query or "context" in query):
            return self._discover(c, sp, query, q, lookup, candidates, limit)
        if isinstance(query, dict) and "indices" in query and sp.kind != "sparse":
            raise wrong("Conversion between sparse and regular vectors failed")
        if isinstance(query, dict) and not ("indices" in query and sp.kind == "sparse"):
            raise NotSimulated(f"query {sorted(query)}")
        vec, leave_out = self._example(c, sp, query, lookup)
        exclude = {leave_out} if leave_out is not None else set()
        if mmr:
            return self._mmr(c, sp, vec, q, mmr, exclude, candidates)
        return [(p, s, None) for p, s in self._rank(c, sp, vec, q, exclude=exclude, candidates=candidates,
                                                     limit=limit)]

    def _feedback(self, c, sp, spec: dict, q: dict, lookup, candidates, limit) -> list:
        """a * similarity to the target, plus for every two examples (gap of their scores) ** b * c * (how much closer the point
        is to the better one). Fitted on recordings of two, three and four examples."""
        a, b, weight = (float(spec["strategy"]["naive"][k]) for k in "abc")
        target, leave_out = self._example(c, sp, spec["target"], lookup)
        exclude = {leave_out} if leave_out is not None else set()
        examples = []
        for item in spec["feedback"]:
            vec, pid = self._example(c, sp, item["example"], lookup)
            exclude |= {pid} if pid is not None else set()
            if vec is not None:
                examples.append((float(item["score"]), vec))
        examples.sort(key=lambda x: -x[0])

        def scorer(p):
            stored = p.vectors.get(sp.name)
            if stored is None:
                return None
            near = [sp.similarity(stored, v, c.stats) for _, v in examples]
            s = a * sp.similarity(stored, target, c.stats)
            for i, (high, _) in enumerate(examples):
                for j in range(i + 1, len(examples)):
                    if high > examples[j][0]:
                        s += (high - examples[j][0]) ** b * weight * (near[i] - near[j])
            return s, s
        return [(p, s, None) for p, s in self._rank(c, sp, None, q, exclude=exclude, candidates=candidates, scorer=scorer,
                                                     limit=limit)]

    def _mmr(self, c, sp, vec, q: dict, mmr: dict, exclude, candidates) -> list:
        """Maximal marginal relevance: pick the most relevant point, then repeatedly the point with the best
        (1 - diversity) * relevance - diversity * (highest similarity to a point already picked)."""
        div = float(mmr.get("diversity", 0.5))
        pool_size = mmr.get("candidates_limit", q.get("limit", 10))
        pool = self._rank(c, sp, vec, {**q, "limit": pool_size, "offset": 0}, exclude=exclude, candidates=candidates)
        rel = {p.id: sp.internal(s) if sp.kind == "dense" else s for p, s in pool}
        lam = f32(1.0 - f32(div))                      # Qdrant keeps lambda = 1 - diversity, in float32
        picked: list = []
        left = list(pool)                              # Qdrant's IndexSet, in the order of the search
        while left and len(picked) < q.get("limit", 10):
            def value(item):
                p = item[0]
                near = max((sp.similarity(p.vectors[sp.name], o.vectors[sp.name], c.stats) for o, _ in picked),
                           default=None)
                return rel[p.id] if near is None else f32(f32(lam * rel[p.id]) - f32(f32(1.0 - lam) * near))
            scores = [value(item) for item in left]
            top = max(scores)
            at = max(i for i, s in enumerate(scores) if s == top)    # Rust's max_by_key: the last of equal maxima
            picked.append(left[at])
            left[at] = left[-1]                        # IndexSet::swap_remove: the last element takes its place
            left.pop()
        return [(p, s, None) for p, s in picked]

    def _examples(self, c, sp, items, lookup, as_given: bool = False):
        vecs, ids = [], set()
        for ex in items or []:
            v, pid = self._example(c, sp, ex, lookup, as_given)
            if v is not None:                          # a point without this vector does not count
                vecs.append(v)
            if pid is not None:
                ids.add(pid)
        return vecs, ids

    def _recommend(self, c, sp, rec: dict, q: dict, lookup, candidates, limit) -> list:
        strategy = rec.get("strategy", "average_vector")
        plain = strategy == "average_vector"           # vectors of the request go into the average as they are (recorded)
        pos, pids = self._examples(c, sp, rec.get("positive"), lookup, plain)
        neg, nids = self._examples(c, sp, rec.get("negative"), lookup, plain)
        exclude = pids | nids
        if strategy == "average_vector":
            if not pos:
                raise wrong(("Validation failed: " if self.major >= (1, 19) else "")
                            + "Positive vectors should not be empty with `average` strategy")
            if sp.kind != "dense":
                return []                              # recorded: no average of multivectors or sparse vectors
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
                s = 0.0
                for a, b in pairs:
                    x = sp.similarity(stored, a, c.stats) - sp.similarity(stored, b, c.stats) - qsearch.EPSILON
                    if x < 0:
                        s += x / (1 + abs(x))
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
        if not data.get("positive") and data.get("strategy", "average_vector") == "average_vector":
            raise bad("At least one positive vector ID required with this strategy")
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
        if data.get("target") is None and not data.get("context"):
            raise bad("target and/or context_pairs must be specified")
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

    def _in_rounds(self, c: QCollection, data: dict, run) -> list:
        """Qdrant fills groups in rounds: each round asks for limit * group_size results, leaving out the groups that
        are already full, until there are enough groups or nothing new comes (recorded: with fusion, groups found in
        a later round get the scores of that later query)."""
        key, size, most = data.get("group_by"), data.get("group_size", 3), data.get("limit", 10)
        rows, seen, counts = [], set(), {}
        for _ in range(50):
            full = [v for v, n in counts.items() if n >= size]
            f = data.get("filter")
            parts = [f] if f else []
            if full:                                   # Qdrant leaves full groups out with match.except
                parts.append({"key": key, "match": {"except": [v[1] for v in full]}})
            if seen:
                parts.append({"must_not": [{"has_id": sorted(seen, key=id_order)}]})
            f = {"must": parts} if parts else None
            q = {**data, "filter": f, "limit": most * size, "offset": 0}
            got = [r for r in run(q) if r[0].id not in seen]
            if not got:
                break
            for r in got:
                seen.add(r[0].id)
                rows.append(r)
                for val in qfilter.values(r[0].payload, key):
                    if isinstance(val, bool) or not isinstance(val, (str, int)):
                        continue
                    k = (isinstance(val, str), val)
                    if k in counts or len(counts) < most:
                        counts[k] = counts.get(k, 0) + 1
            if len(counts) >= most and all(n >= size for n in counts.values()):
                break
        rows.sort(key=lambda r: -r[1])
        return rows

    def _search_groups(self, name, data, params, raw):
        c = self._get(name)
        sp, qv = self._search_vector(c, data.get("vector"), raw)
        rows = self._in_rounds(c, data, lambda q: [(p, s, None) for p, s in self._rank(c, sp, qv, q)])
        return self._grouped(c, data, rows)

    def _query_groups(self, name, data, params, raw):
        c = self._get(name)
        return self._grouped(c, data, self._in_rounds(c, data, lambda q: self._run_query(c, q)))

    def _recommend_groups(self, name, data, params, raw):
        c = self._get(name)
        q0 = self._as_recommend(data)
        return self._grouped(c, data, self._in_rounds(c, q0, lambda q: self._run_query(c, q)))

    # ---- facets and the distance matrix ------------------------------------------------------------------------
    def _facet(self, name, data, params, raw):
        c = self._get(name)
        key = data.get("key")
        index = c.payload_schema.get(key) or {}
        kind = index.get("data_type")
        if kind not in ("keyword", "integer", "bool", "uuid") or \
                (kind == "integer" and (index.get("params") or {}).get("lookup", True) is False):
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
                if kind == "uuid" and fits:
                    try:
                        v = str(uuid.UUID(v))
                    except ValueError:
                        fits = False
                k = (type(v).__name__, v)
                if fits and k not in seen:
                    seen.add(k)
                    counts[k] = counts.get(k, 0) + 1
        if not data.get("filter"):                     # values of deleted points stay in the index, count 0
            for k in c.facet_seen.get(key, ()):
                counts.setdefault(k, 0)
        hits = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][1]))
        return {"hits": [{"value": k[1], "count": n} for k, n in hits[:data.get("limit", 10)]]}

    def _matrix(self, c: QCollection, data: dict) -> tuple:
        using = data.get("using") or ""
        if using not in c.spaces:
            raise wrong(f"Vector with name `{using}` is not configured in this collection, available names: "
                        + ", ".join(c.spaces))
        sp = c.spaces[using]
        pred = qfilter.compile_filter(data.get("filter"), c.payload_schema, self.major)
        pts = sorted((p for p in c.core.points.values() if pred(p) and sp.name in p.vectors),
                     key=lambda p: id_order(p.id))[:data.get("sample", 10)]
        if len(pts) < 2:
            return [], []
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
