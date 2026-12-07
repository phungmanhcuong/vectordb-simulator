"""Record what a real Qdrant with API keys answers: record_qdrant_api_key.py http://127.0.0.1:6421 > out.json

The server must run with QDRANT__SERVICE__API_KEY=simtest-secret and QDRANT__SERVICE__READ_ONLY_API_KEY=simtest-read
(tests/fixtures/qdrant_api/api_key_1_20_3.json was made this way on qdrant/qdrant:v1.20.3, 2026-12-07)."""
import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1]
OUT = {}


def call(name, method, path, headers=None, body=None):
    data = json.dumps(body).encode() if body is not None else None
    sent = dict(headers or {})
    if data:
        sent["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=sent)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    try:
        answer = json.loads(raw)
    except ValueError:
        answer = raw.decode()
    if isinstance(answer, dict):
        answer.pop("time", None)
    OUT[name] = {"status": status, "body": answer}


KEY, READ = {"api-key": "simtest-secret"}, {"api-key": "simtest-read"}
call("no_key_list", "GET", "/collections")
call("wrong_key_list", "GET", "/collections", {"api-key": "nope"})
call("key_list", "GET", "/collections", KEY)
call("bearer_list", "GET", "/collections", {"Authorization": "Bearer simtest-secret"})
call("bad_bearer", "GET", "/collections", {"Authorization": "Bearer nope"})
call("readonly_list", "GET", "/collections", READ)
call("readonly_create", "PUT", "/collections/simtest-k1", READ, {"vectors": {"size": 2, "distance": "Dot"}})
call("key_create", "PUT", "/collections/simtest-k1", KEY, {"vectors": {"size": 2, "distance": "Dot"}})
call("readonly_search", "POST", "/collections/simtest-k1/points/search", READ, {"vector": [1, 0], "limit": 1})
call("readonly_upsert", "PUT", "/collections/simtest-k1/points?wait=true", READ, {"points": [{"id": 1, "vector": [1, 0]}]})
call("no_key_root", "GET", "/")
call("no_key_healthz", "GET", "/healthz")
call("no_key_readyz", "GET", "/readyz")
call("key_delete", "DELETE", "/collections/simtest-k1", KEY)
call("cluster", "GET", "/cluster", KEY)
call("collection_cluster_missing", "GET", "/collections/simtest-none/cluster", KEY)
print(json.dumps(OUT, indent=1))
