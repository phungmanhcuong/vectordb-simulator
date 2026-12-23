"""API keys and cluster information, against what real Qdrant 1.20.3 answered (tests/fixtures/qdrant_api, recorded
2026-12-07 with tools/record_qdrant_api_key.py: one server with an admin key and a read-only key).

Written as stories (mockkit): Given / When / Then."""
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from mockkit.story import feature

from vectordb_simulator.chroma import Simulator as Chroma
from vectordb_simulator.qdrant import Simulator

pytestmark = feature("Qdrant API keys and cluster information")

FIX = Path(__file__).parent / "fixtures/qdrant_api"
SPACE = {"vectors": {"size": 2, "distance": "Dot"}}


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


def test_api_keys_answer_as_recorded(story):
    """A server started with keys lets in, refuses and explains exactly as a real Qdrant."""
    story.given("a server with an admin key and a read-only key, and the answers of a real Qdrant 1.20.3")
    real = json.loads((FIX / "api_key_1_20_3.json").read_text())
    admin, read, c1 = {"api-key": "simtest-secret"}, {"api-key": "simtest-read"}, "/collections/simtest-k1"
    with Simulator(version="1.20").start(api_key="simtest-secret", read_only_api_key="simtest-read") as server:
        b = server.url
        with story.when("requests are sent without a key, with a wrong one, with the read-only one and with the admin key"):
            got = {
                "no_key_list": call(b, "GET", "/collections"),
                "wrong_key_list": call(b, "GET", "/collections", {"api-key": "nope"}),
                "key_list": call(b, "GET", "/collections", admin),
                "bearer_list": call(b, "GET", "/collections", {"Authorization": "Bearer simtest-secret"}),
                "bad_bearer": call(b, "GET", "/collections", {"Authorization": "Bearer nope"}),
                "readonly_list": call(b, "GET", "/collections", read),
                "readonly_create": call(b, "PUT", c1, read, SPACE),
                "key_create": call(b, "PUT", c1, admin, SPACE),
                "readonly_search": call(b, "POST", c1 + "/points/search", read, {"vector": [1, 0], "limit": 1}),
                "readonly_upsert": call(b, "PUT", c1 + "/points?wait=true", read,
                                        {"points": [{"id": 1, "vector": [1, 0]}]}),
                "no_key_healthz": call(b, "GET", "/healthz"),
                "no_key_readyz": call(b, "GET", "/readyz"),
                "key_delete": call(b, "DELETE", c1, admin),
                "cluster": call(b, "GET", "/cluster", admin),
                "collection_cluster_missing": call(b, "GET", "/collections/simtest-none/cluster", admin),
            }
            root = call(b, "GET", "/")
    with story.then("every answer is the real one"):
        for name, answer in got.items():
            assert answer == real[name], name
    with story.then("the version is shown without a key"):
        assert root["status"] == 200 and root["body"]["version"] == real["no_key_root"]["body"]["version"]


def test_collection_cluster_info(story):
    """Code that waits for all shards to be active works: the shards are listed as on a single real node."""
    story.given("a collection with two shards and five points, and the answer of a real Qdrant 1.20.3")
    want = json.loads((FIX / "cluster_1_20_3.json").read_text())["collection_cluster"]["body"]["result"]
    with Simulator(version="1.20").start() as server:
        b = server.url
        call(b, "PUT", "/collections/simtest-c1", body={**SPACE, "shard_number": 2})
        call(b, "PUT", "/collections/simtest-c1/points?wait=true",
             body={"points": [{"id": i, "vector": [1, i]} for i in range(5)]})
        with story.when("its cluster information is read") as info:
            info.value = call(b, "GET", "/collections/simtest-c1/cluster")["body"]["result"]
    got = info.value
    with story.then("everything but the node's own id and the split of the points is the real answer"):
        assert {k: v for k, v in got.items() if k not in ("peer_id", "local_shards")} == \
            {k: v for k, v in want.items() if k not in ("peer_id", "local_shards")}
        assert [s["shard_id"] for s in got["local_shards"]] == [s["shard_id"] for s in want["local_shards"]]
    with story.then("the shards together hold all points"):
        assert sum(s["points_count"] for s in got["local_shards"]) == sum(s["points_count"] for s in want["local_shards"])


@pytest.mark.parametrize("sim,key", [(Simulator, ""), (Chroma, "x")], ids=["an empty key", "a key for Chroma"])
def test_a_key_that_would_protect_nothing_is_refused(story, sim, key):
    """A server never starts looking protected when it is not."""
    story.given("a simulator that is not started")
    with story.when(f"it is started with api_key={key!r}") as start:
        sim().start(api_key=key)
    with story.then("it refuses to start"):
        assert start.raised(ValueError)


def test_keys_cover_every_way_in(story):
    """No request gets around the key, and the read-only key can do every read."""
    story.given("a server with an admin key and a read-only key")
    with Simulator(version="1.20").start(api_key="k", read_only_api_key="r") as server:
        b = server.url
        with story.when("unusual requests are sent"):
            bearer = call(b, "GET", "/collections", {"api-key": "", "Authorization": "Bearer k"})
            health = call(b, "DELETE", "/healthz")
            slashes = call(b, "GET", "//collections")
            call(b, "PUT", "/collections/c", {"api-key": "k"}, SPACE)
            facet = call(b, "POST", "/collections/c/facet", {"api-key": "r"}, {"key": "x"})
    with story.then("an empty api-key header falls back to the bearer token"):
        assert bearer["status"] == 200
    with story.then("health checks are open for GET only, and a doubled slash does not get around the key"):
        assert health["status"] == 401 and slashes["status"] == 401
    with story.then("a facet request counts as a read"):
        assert facet["status"] != 403
