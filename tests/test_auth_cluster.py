"""API keys and cluster information, against what real Qdrant 1.20.3 answered (tests/fixtures/qdrant_api, recorded
2026-12-07 with tools/record_qdrant_api_key.py: one server with QDRANT__SERVICE__API_KEY=simtest-secret and
READ_ONLY_API_KEY=simtest-read)."""
import json
import urllib.error
import urllib.request
from pathlib import Path

from vectordb_simulator.qdrant import Simulator

FIX = Path(__file__).parent / "fixtures/qdrant_api"


def call(base, method, path, headers=None, body=None):
    data = json.dumps(body).encode() if body is not None else None
    h = dict(headers or {})
    if data:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            st, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        st, raw = e.code, e.read()
    try:
        ans = json.loads(raw)
    except ValueError:
        ans = raw.decode()
    if isinstance(ans, dict):
        ans.pop("time", None)
    return {"status": st, "body": ans}


def test_api_keys_answer_as_recorded():
    real = json.loads((FIX / "api_key_1_20_3.json").read_text())
    server = Simulator(version="1.20").start(api_key="simtest-secret", read_only_api_key="simtest-read")
    try:
        b = server.url
        got = {
            "no_key_list": call(b, "GET", "/collections"),
            "wrong_key_list": call(b, "GET", "/collections", {"api-key": "nope"}),
            "key_list": call(b, "GET", "/collections", {"api-key": "simtest-secret"}),
            "bearer_list": call(b, "GET", "/collections", {"Authorization": "Bearer simtest-secret"}),
            "bad_bearer": call(b, "GET", "/collections", {"Authorization": "Bearer nope"}),
            "readonly_list": call(b, "GET", "/collections", {"api-key": "simtest-read"}),
            "readonly_create": call(b, "PUT", "/collections/simtest-k1", {"api-key": "simtest-read"},
                                    {"vectors": {"size": 2, "distance": "Dot"}}),
            "key_create": call(b, "PUT", "/collections/simtest-k1", {"api-key": "simtest-secret"},
                               {"vectors": {"size": 2, "distance": "Dot"}}),
            "readonly_search": call(b, "POST", "/collections/simtest-k1/points/search", {"api-key": "simtest-read"},
                                    {"vector": [1, 0], "limit": 1}),
            "readonly_upsert": call(b, "PUT", "/collections/simtest-k1/points?wait=true", {"api-key": "simtest-read"},
                                    {"points": [{"id": 1, "vector": [1, 0]}]}),
            "no_key_healthz": call(b, "GET", "/healthz"),
            "no_key_readyz": call(b, "GET", "/readyz"),
            "key_delete": call(b, "DELETE", "/collections/simtest-k1", {"api-key": "simtest-secret"}),
            "cluster": call(b, "GET", "/cluster", {"api-key": "simtest-secret"}),
            "collection_cluster_missing": call(b, "GET", "/collections/simtest-none/cluster", {"api-key": "simtest-secret"}),
        }
        root = call(b, "GET", "/")
    finally:
        server.stop()
    for name, answer in got.items():
        assert answer == real[name], name
    assert root["status"] == 200 and root["body"]["version"] == real["no_key_root"]["body"]["version"]


def test_collection_cluster_info():
    real = json.loads((FIX / "cluster_1_20_3.json").read_text())
    server = Simulator(version="1.20").start()
    try:
        b = server.url
        call(b, "PUT", "/collections/simtest-c1", body={"vectors": {"size": 2, "distance": "Dot"}, "shard_number": 2})
        call(b, "PUT", "/collections/simtest-c1/points?wait=true",
             body={"points": [{"id": i, "vector": [1, i]} for i in range(5)]})
        got = call(b, "GET", "/collections/simtest-c1/cluster")["body"]["result"]
    finally:
        server.stop()
    want = real["collection_cluster"]["body"]["result"]
    assert {k: v for k, v in got.items() if k not in ("peer_id", "local_shards")} == \
        {k: v for k, v in want.items() if k not in ("peer_id", "local_shards")}
    assert [s["shard_id"] for s in got["local_shards"]] == [s["shard_id"] for s in want["local_shards"]]
    assert sum(s["points_count"] for s in got["local_shards"]) == sum(s["points_count"] for s in want["local_shards"])


def test_review_fixes():
    import pytest

    from vectordb_simulator.chroma import Simulator as Chroma
    with pytest.raises(ValueError):
        Simulator().start(api_key="")
    with pytest.raises(ValueError):
        Chroma().start(api_key="x")
    server = Simulator(version="1.20").start(api_key="k", read_only_api_key="r")
    try:
        b = server.url
        assert call(b, "GET", "/collections", {"api-key": "", "Authorization": "Bearer k"})["status"] == 200
        assert call(b, "DELETE", "/healthz")["status"] == 401                  # open for GET only
        assert call(b, "GET", "//collections")["status"] == 401
        call(b, "PUT", "/collections/c", {"api-key": "k"}, {"vectors": {"size": 2, "distance": "Dot"}})
        assert call(b, "POST", "/collections/c/facet", {"api-key": "r"}, {"key": "x"})["status"] != 403
    finally:
        server.stop()
