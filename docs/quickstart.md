# Quickstart

Every Python block on this page runs in the test suite (`tests/test_docs.py`).

## Install

```bash
pip install "vectordb-simulator @ git+https://github.com/phungmanhcuong/vectordb-simulator@v0.2.0"
```

No dependencies. For the HTTP examples with the official clients: `pip install qdrant-client chromadb-client`.

## Qdrant without HTTP

```python
from vectordb_simulator.qdrant import Simulator

sim = Simulator()                                         # Qdrant 1.20; version="1.18" / "1.19" also
sim.request("PUT", "/collections/docs", {"vectors": {"size": 2, "distance": "Cosine"}})
sim.request("PUT", "/collections/docs/points?wait=true", {"points": [
    {"id": 1, "vector": [1, 0], "payload": {"lang": "en"}}, {"id": 2, "vector": [0, 1], "payload": {"lang": "fr"}}]})
status, body = sim.request("POST", "/collections/docs/points/query", {"query": [1, 0.1], "limit": 1})
assert status == 200 and body["result"]["points"][0]["id"] == 1
```

## Over HTTP, for the official clients or your service

```python
import json
import urllib.request

from vectordb_simulator.qdrant import Simulator

with Simulator().start() as server:                       # a free port on 127.0.0.1
    req = urllib.request.Request(server.url + "/collections/docs", method="PUT",
                                 data=json.dumps({"vectors": {"size": 2, "distance": "Dot"}}).encode(),
                                 headers={"Content-Type": "application/json"})
    assert json.loads(urllib.request.urlopen(req).read())["result"] is True
    # QdrantClient(url=server.url) works the same way
```

## pytest

Installing the package registers four fixtures: `qdrant_server` and `chroma_server` (served over HTTP on a free port,
stopped after the test: `.url`, `.port`, `.sim`), and `qdrant_sim` and `chroma_sim` (in process).

```python
import json
import urllib.request


def test_collection_is_created(qdrant_server):
    req = urllib.request.Request(qdrant_server.url + "/collections/docs", method="PUT",
                                 data=json.dumps({"vectors": {"size": 2, "distance": "Dot"}}).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req)
    status, body = qdrant_server.sim.request("GET", "/collections/docs/exists")
    assert body["result"]["exists"] is True


def test_chroma_heartbeat(chroma_sim):
    status, body = chroma_sim.request("GET", "/api/v2/heartbeat")
    assert status == 200 and "nanosecond heartbeat" in body
```

## API keys

`start(api_key=..., read_only_api_key=...)` (or `serve --api-key ...`) asks for Qdrant's `api-key` header or an
`Authorization: Bearer` token, with the answers real Qdrant 1.20.3 gives (recorded): no key is 401 "Must provide an
API key or an Authorization bearer token", a wrong one 401 "Invalid API key or JWT", the read-only key may search and
read but not write (403). Health checks and `/` need no key.

```python
import urllib.error
import urllib.request

from vectordb_simulator.qdrant import Simulator

with Simulator().start(api_key="s3cret") as server:
    try:
        urllib.request.urlopen(server.url + "/collections")
    except urllib.error.HTTPError as e:
        assert e.code == 401
    ok = urllib.request.Request(server.url + "/collections", headers={"api-key": "s3cret"})
    assert urllib.request.urlopen(ok).status == 200
```

## Next

- Patterns: [recipes](recipes.md). Coming from a container or a mock: [migrating](migrating.md). Questions:
  [FAQ](faq.md). What differs: [limits](limits.md).
