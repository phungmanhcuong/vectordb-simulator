"""Vector database scenarios (Qdrant, Chroma): HTTP requests run against a target; answers recorded, masked, compared.

A scenario: {"name", "service": "qdrant", "resources": {"c1": "collection"}, "steps": [{"method": "PUT",
"path": "/collections/${c1}", "body": {...}}]}. Collection names are placeholders filled with simtest-<run>-<key>; every
path must name a collection of the scenario (or be one of the read-only global paths), so a scenario cannot touch
anything else on the server. Bodies that name collections (alias actions) are checked the same way.
"""
from __future__ import annotations

import json
import re
import uuid

PREFIX = "simtest-"
QDRANT_GLOBAL = {("GET", "/collections"), ("GET", "/aliases"), ("POST", "/collections/aliases")}
HARMLESS = ("nosuch-zz",)


class NotAllowed(Exception):
    pass


def names_for(scenario: dict, run_id: str) -> dict:
    return {k: f"{PREFIX}{run_id}-{k}" for k in scenario.get("resources", {})}


def _ref(answers: list, ref: str):
    """${N.a.b.0} : the value at a path of the answer of step N (N from 0)."""
    n, *path = ref.split(".")
    v = answers[int(n)] if int(n) < len(answers) else None
    for part in path:
        if isinstance(v, list) and part.isdigit():
            v = v[int(part)] if int(part) < len(v) else None
        elif isinstance(v, dict):
            v = v.get(part)
        else:
            v = None
    return v


def fill(value, names: dict, answers: list | None = None):
    if isinstance(value, str):
        if answers is not None:
            whole = re.fullmatch(r"\$\{(\d+(?:\.[A-Za-z0-9_]+)*)\}", value)
            if whole:
                return _ref(answers, whole.group(1))
            value = re.sub(r"\$\{(\d+(?:\.[A-Za-z0-9_]+)*)\}", lambda m: str(_ref(answers, m.group(1))), value)
        return re.sub(r"\$\{([a-z][a-z0-9]{0,5})\}", lambda m: names.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {fill(k, names, answers): fill(v, names, answers) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, names, answers) for v in value]
    return value


CHROMA_DB = re.compile(r"^/api/v2/tenants/default_tenant/databases/([^/]+)(/.*)?$")


def check_chroma(method: str, path: str, body, owned: dict):
    plain = path.split("?")[0]
    mine = tuple(owned.values())
    if (method, plain) == ("POST", "/api/v2/tenants/default_tenant/databases"):
        name = (body or {}).get("name") if isinstance(body, dict) else None
        if not (isinstance(name, str) and (name.startswith(mine) or name in HARMLESS)):
            raise NotAllowed("a database must be one of the scenario's")
        return
    m = CHROMA_DB.match(plain)
    if not m or not (m.group(1).startswith(mine) or m.group(1) in HARMLESS):
        raise NotAllowed(f"path {path!r} is not inside a database of this scenario")


def check_qdrant(method: str, path: str, body, owned: dict):
    plain = path.split("?")[0].rstrip("/") or "/"
    mine = tuple(owned.values())
    if (method, plain) == ("GET", "/cluster"):
        return
    if (method, plain) in QDRANT_GLOBAL:
        if plain == "/collections/aliases":
            raw = json.dumps(body)
            for name in re.findall(r'"(?:collection_name|alias_name|old_alias_name|new_alias_name)"\s*:\s*"([^"]*)"',
                                   raw):
                if not (name.startswith(mine) or name in HARMLESS):
                    raise NotAllowed(f"alias action names {name!r}")
        return
    parts = plain.strip("/").split("/")
    if len(parts) < 2 or parts[0] != "collections" or not (parts[1].startswith(mine) or parts[1] in HARMLESS):
        raise NotAllowed(f"path {path!r} does not name a collection of this scenario")
    if len(parts) > 2 and parts[2] == "cluster" and method == "GET":
        return                                     # GET /collections/{c}/cluster: read-only (vectordb 0.2.0)
    if len(parts) > 2 and parts[2] in ("snapshots", "shards", "cluster"):
        raise NotAllowed(f"{parts[2]} is outside the scenario format")


def run(scenario: dict, send, run_id: str = "") -> dict:
    run_id = run_id or uuid.uuid4().hex[:10]
    owned = names_for(scenario, run_id)
    steps, answers = [], []
    for st in scenario["steps"]:
        method = st["method"].upper()
        path = fill(st["path"], owned, answers)
        body = fill(st.get("body"), owned, answers) if "body" in st else None
        if scenario.get("service", "qdrant") == "qdrant":
            check_qdrant(method, path, body, owned)
        else:
            check_chroma(method, path, body, owned)
        if hasattr(send, "key"):                    # keyed servers: this step's api-key ("admin", "read", "wrong")
            send.key = st.get("key")
        try:
            status, answer = send(method, path, body)
        except Exception as e:  # noqa: BLE001  (a simulator that raises is a result: it counts as a difference)
            status, answer = None, {"crash": type(e).__name__, "message": str(e)[:200]}
        rec = {"method": method, "path": st["path"], "body": st.get("body"), "status": status, "response": answer}
        if st.get("key"):
            rec["key"] = st["key"]
        if status == 200 and method == "POST" and re.search(r"/points/(search|query)(/batch)?$", path.split("?")[0]):
            rec["ties"] = _ties(send, path, body)
        if status == 200 and method == "POST" and scenario.get("service") == "chroma" and path.endswith("/query") \
                and isinstance(body, dict):
            rec["ties"] = _chroma_ties(send, path, body)
        steps.append(rec)
        answers.append(answer)
    return {"name": scenario["name"], "service": scenario.get("service", "qdrant"), "names": owned, "steps": steps}


def _ties(send, path: str, body) -> list:
    """For each search in the step: every point id per score, from the same search asked with offset 0 and a larger
    limit. A tie cut by the limit or the offset may come back with any of these points (real Qdrant picks at
    random), so the comparison needs the whole group."""
    searches = body.get("searches") if isinstance(body, dict) and "searches" in body else [body]
    out = []
    for s in searches:
        if not isinstance(s, dict):
            out.append({})
            continue
        wide = {**s, "offset": 0, "limit": int(s.get("limit", 10) or 10) + int(s.get("offset", 0) or 0) + 100}
        status, answer = send("POST", re.sub(r"/batch$", "", path.split("?")[0]), wide)
        groups: dict = {}
        hits = (answer or {}).get("result") if isinstance(answer, dict) else None
        hits = hits.get("points") if isinstance(hits, dict) else hits
        for h in hits if isinstance(hits, list) else []:
            if isinstance(h, dict) and "score" in h:
                groups.setdefault(_score_key(h["score"]), []).append(h.get("id"))
        out.append({k: sorted(v, key=_canon) for k, v in groups.items()})
    return out


def _chroma_ties(send, path: str, body: dict) -> list:
    """Every id per distance for each query embedding, from the same query with a much larger n_results."""
    wide = {**body, "n_results": int(body.get("n_results", 10) or 10) + 100, "include": ["distances"]}
    status, answer = send("POST", path, wide)
    out = []
    if isinstance(answer, dict) and isinstance(answer.get("ids"), list):
        for ids, ds in zip(answer["ids"], answer.get("distances") or []):
            groups: dict = {}
            for i, d in zip(ids, ds or []):
                groups.setdefault(_score_key(d), []).append(i)
            out.append(groups)
    return out


def _chroma_hits(resp, ties=None):
    """Chroma's column answer of a query as one list of hits per query embedding (score = distance; without
    distances in the answer, the distance each id had in the recorded wide query)."""
    if not isinstance(resp, dict) or not isinstance(resp.get("ids"), list) or not resp["ids"] or \
            not isinstance(resp["ids"][0], list):
        return None
    if not isinstance(resp.get("distances"), list) and not ties:
        return None
    out = []
    for n, ids in enumerate(resp["ids"]):
        hits = []
        known = {}
        for key, members in ((ties or [{}] * len(resp["ids"]))[n] if n < len(ties or []) else {}).items():
            for m in members:
                known[m] = key
        for i, pid in enumerate(ids):
            score = resp["distances"][n][i] if isinstance(resp.get("distances"), list) else known.get(pid, pid)
            h = {"id": pid, "score": score}
            for col in ("embeddings", "documents", "metadatas", "uris"):
                if isinstance(resp.get(col), list):
                    h[col] = resp[col][n][i]
            hits.append(h)
        out.append(hits)
    return out


def _score_key(score) -> str:
    return f"{score:.5g}" if isinstance(score, float) else str(score)


def cleanup_chroma(send, names: dict):
    for n in names.values():
        send("DELETE", f"/api/v2/tenants/default_tenant/databases/{n}", None)


def cleanup_qdrant(send, names: dict):
    status, answer = send("GET", "/aliases", None)
    for a in ((answer or {}).get("result") or {}).get("aliases", []) if isinstance(answer, dict) else []:
        if str(a.get("collection_name", "")).startswith(tuple(names.values())):
            send("POST", "/collections/aliases", {"actions": [{"delete_alias": {"alias_name": a["alias_name"]}}]})
    for n in names.values():
        send("DELETE", "/collections/" + n, None)


VOLATILE = {"time", "created_at", "nanosecond heartbeat", "peer_id"}   # peer_id: random per server
SCORE_KEYS = {"score", "scores", "distances"}
UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def mask(record: dict) -> dict:
    names = {v: "${" + k + "}" for k, v in record["names"].items()}

    uuids: dict = {}

    def text(s: str) -> str:
        for real, ph in sorted(names.items(), key=lambda x: -len(x[0])):
            s = s.replace(real, ph)
        if record.get("service") == "chroma":            # generated ids: numbered in order of first appearance
            s = UUID_RE.sub(lambda m: uuids.setdefault(m.group(0).lower(), f"<uuid-{len(uuids) + 1}>"), s)
        return re.sub(PREFIX + r"[0-9a-f]{10}-", PREFIX + "<run>-", s)

    def walk(v, key=None):
        if isinstance(v, dict):
            return {text(k): ("<" + k + ">" if k in VOLATILE else walk(x, k)) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x, key) for x in v]
        if isinstance(v, str):
            return text(v)
        if isinstance(v, float) and key in SCORE_KEYS:
            return float(f"{v:.5g}")           # float32 scores summed in SIMD lanes: five significant digits
        return v

    return {"name": record["name"], "service": record["service"],
            "steps": [{**s, "response": walk(s["response"])} for s in record["steps"]]}


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True)


def _hit_lists(resp):
    """The lists of scored points in a response, each with the search body it answers (for limit and offset)."""
    if not isinstance(resp, dict):
        return []
    r = resp.get("result")
    if isinstance(r, dict) and isinstance(r.get("points"), list):
        return [("points", r["points"])]
    if isinstance(r, list) and r and all(isinstance(x, list) for x in r):
        return [(i, x) for i, x in enumerate(r)]
    if isinstance(r, list) and r and all(isinstance(x, dict) and "score" in x for x in r):
        return [(None, r)]
    return []


def _groups(hits):
    out = []
    for h in hits:
        if out and out[-1][0] == h.get("score"):
            out[-1][1].append(h)
        else:
            out.append([h.get("score"), [h]])
    return out


def same_hits(a: list, b: list, limit: int, offset: int, ties: dict | None = None, free_cut: bool = False) -> bool:
    """Equal scores come back in any order on real Qdrant (points are spread over segments searched in parallel),
    and which members of a tie survive the limit or the offset is random too. So: the same score sequence; inside a
    tie group the same points in any order; a group cut by the offset (the first) or the limit (the last) may hold
    any points of that score (`ties`, recorded from a wider search), each equal to the real one when both have it."""
    if len(a) != len(b) or [h.get("score") for h in a] != [h.get("score") for h in b]:
        return False
    if not all(isinstance(h, dict) and "score" in h for h in a + b):
        return a == b
    ga, gb = _groups(a), _groups(b)
    for i, ((_, x), (_, y)) in enumerate(zip(ga, gb)):
        cut = (i == 0 and offset > 0) or (i == len(ga) - 1 and len(a) >= limit)
        if not cut:
            if sorted(map(_canon, x)) != sorted(map(_canon, y)):
                return False
            continue
        if free_cut:                       # no wider search exists (distance matrix): a cut tie may hold any point
            continue
        allowed = {_canon(i) for i in (ties or {}).get(_score_key(x[0].get("score")), [h.get("id") for h in x])}
        mine = {_canon(h.get("id")): h for h in x}
        for h in y:
            if _canon(h.get("id")) not in allowed:
                return False
            twin = mine.get(_canon(h.get("id")))
            if twin is not None and _canon(twin) != _canon(h):
                return False
    return True


def _groups_in_order(resp):
    """Groups whose best hits have equal scores come back in any order (recorded twice on 1.20): sort them by
    (best score desc, group id) on both sides."""
    r = resp.get("result") if isinstance(resp, dict) else None
    if isinstance(r, dict) and isinstance(r.get("groups"), list):
        def key(g):
            hits = g.get("hits") or [{}]
            s = hits[0].get("score")
            return (-(s if isinstance(s, (int, float)) else 0), _canon(g.get("id")))
        return {**resp, "result": {**r, "groups": sorted(r["groups"], key=key)}}
    return resp


def _matrix_rows(resp):
    """{a: [{"id": b, "score": s}]} for a distance matrix answer (pairs or offsets), or None."""
    r = resp.get("result") if isinstance(resp, dict) else None
    if not isinstance(r, dict):
        return None
    if isinstance(r.get("pairs"), list):
        pairs = [(x.get("a"), x.get("b"), x.get("score")) for x in r["pairs"]]
    elif isinstance(r.get("offsets_row"), list) and isinstance(r.get("ids"), list):
        ids = r["ids"]
        try:
            pairs = [(ids[i], ids[j], s) for i, j, s in zip(r["offsets_row"], r["offsets_col"], r["scores"])]
        except (IndexError, TypeError):
            return None
    else:
        return None
    rows: dict = {}
    for a, b, s in pairs:
        rows.setdefault(_canon(a), []).append({"id": b, "score": s})
    return rows


def _collection_list(resp):
    """Chroma lists collections in an order that changes from run to run (measured): compare them by name."""
    if isinstance(resp, list) and resp and all(isinstance(x, dict) and "configuration_json" in x for x in resp):
        return sorted(resp, key=lambda x: str(x.get("name")))
    return None


def same_response(a, b, body, ties=None) -> bool:
    if a == b:
        return True
    la, lb = _collection_list(a), _collection_list(b)
    if la is not None and lb is not None:
        return la == lb
    ca, cb = _chroma_hits(a, ties), _chroma_hits(b, ties)
    if ca is not None and cb is not None:
        strip = {k: v for k, v in a.items() if k not in ("ids", "distances", "embeddings", "documents", "metadatas",
                                                        "uris")}
        other = {k: v for k, v in b.items() if k not in ("ids", "distances", "embeddings", "documents", "metadatas",
                                                        "uris")}
        limit = int((body or {}).get("n_results", 10) or 10)
        return strip == other and len(ca) == len(cb) and all(
            same_hits(x, y, limit, 0, (ties or [{}] * len(ca))[n] if n < len(ties or []) else None)
            for n, (x, y) in enumerate(zip(ca, cb)))
    a, b = _groups_in_order(a), _groups_in_order(b)
    if a == b:
        return True
    ma, mb = _matrix_rows(a), _matrix_rows(b)
    if ma is not None and mb is not None:
        limit = int((body or {}).get("limit", 3) or 3)
        extra_a = {k: v for k, v in a["result"].items() if k not in ("pairs", "offsets_row", "offsets_col", "scores")}
        extra_b = {k: v for k, v in b["result"].items() if k not in ("pairs", "offsets_row", "offsets_col", "scores")}
        return extra_a == extra_b and set(ma) == set(mb) and all(
            same_hits(ma[k], mb[k], limit, 0, free_cut=True) for k in ma)
    la, lb = _hit_lists(a), _hit_lists(b)
    if not la or len(la) != len(lb) or not isinstance(b, dict):
        return False
    strip = lambda r: {**r, "result": None}  # noqa: E731
    if _canon(strip(a)) != _canon(strip(b)):
        return False
    body = body if isinstance(body, dict) else {}
    for n, ((key, x), (_, y)) in enumerate(zip(la, lb)):
        q = body
        if isinstance(key, int):
            q = (body.get("searches") or [{}])[key] if key < len(body.get("searches") or []) else {}
        tie = (ties or [])[n] if n < len(ties or []) else None
        if not same_hits(x, y, int(q.get("limit", 10) or 10), int(q.get("offset", 0) or 0), tie):
            return False
    return True


def compare(real: dict, other: dict) -> dict:
    rows = []
    for a, b in zip(real["steps"], other["steps"]):
        same_status = a["status"] == b["status"]
        same = same_status and same_response(a["response"], b["response"], a.get("body"), a.get("ties"))
        rows.append({"outcome": same_status, "values": same})
    return {"name": real["name"], "steps": rows,
            "agrees": all(r["values"] for r in rows) and len(real["steps"]) == len(other["steps"])}
