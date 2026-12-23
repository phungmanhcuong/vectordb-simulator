# vectordb-simulator

Vector databases in memory, for tests: no server, no Docker, no network. Every answer is checked against the real
service it imitates, on three versions of each.

| Front | Versions | Covers |
|---|---|---|
| Qdrant REST API | 1.18, 1.19, 1.20 | collections, aliases, points, payloads, filters, search, the query API (recommend, discover, context, fusion, formula, mmr, order_by, relevance feedback, random sample), groups, facets, distance matrix, sparse and multi vectors, strict mode, Qdrant's request validation and error texts |
| Chroma HTTP API v2 | 1.3, 1.4, 1.5 | tenants, databases, collections (configuration, legacy hnsw: keys, rename), add/upsert/update/delete (also base64 embeddings), get and query with where and where_document, array metadata (1.5), Chroma's parser and validation errors |
| pgvector | 0.8.7 on PostgreSQL 15, 16, 17 | in [postgres-simulator](https://github.com/phungmanhcuong/postgres-simulator) 0.4.0 |

Also: a real HTTP server for the official clients, state kept on disk across restarts, and the in-memory core with
exact and HNSW search.

## Qdrant

```python
from vectordb_simulator.qdrant import Simulator

sim = Simulator(version="1.20")          # "1.18", "1.19" or "1.20"
sim.request("PUT", "/collections/docs", {"vectors": {"size": 3, "distance": "Cosine"}})
sim.request("PUT", "/collections/docs/points?wait=true", {"points": [
    {"id": 1, "vector": [0.1, 0.9, 0.0], "payload": {"lang": "en"}},
    {"id": 2, "vector": [0.8, 0.1, 0.1], "payload": {"lang": "fr"}}]})
status, body = sim.request("POST", "/collections/docs/points/query", {
    "query": [0.0, 1.0, 0.0], "limit": 1,
    "filter": {"must": [{"key": "lang", "match": {"value": "en"}}]}})
print(status, body["result"]["points"])   # 200 [{'id': 1, 'version': 1, 'score': 0.9938837}]
```

`request(method, path, body)` returns the status and the JSON body real Qdrant sends, errors included
(`{"status": {"error": "..."}}` with Qdrant's own texts and status codes).

## Chroma

```python
from vectordb_simulator.chroma import Simulator

sim = Simulator(version="1.5")                       # "1.3", "1.4" or "1.5"
D = "/api/v2/tenants/default_tenant/databases/default_database"
_, col = sim.request("POST", D + "/collections", {"name": "docs", "configuration": {"hnsw": {"space": "cosine"}}})
sim.request("POST", f"{D}/collections/{col['id']}/add",
            {"ids": ["a", "b"], "embeddings": [[1, 0], [0, 1]], "documents": ["red apple", "blue sky"]})
status, body = sim.request("POST", f"{D}/collections/{col['id']}/query",
                           {"query_embeddings": [[1, 0.1]], "n_results": 1, "include": ["documents", "distances"]})
print(status, body["ids"], body["distances"])         # 200 [['a']] [[0.0049628615]]
```

## As a real HTTP server

The simulators also answer over HTTP, so the official clients work against them unchanged:

```python
from qdrant_client import QdrantClient
from vectordb_simulator.qdrant import Simulator

with Simulator(version="1.20").start() as server:      # a free port on 127.0.0.1
    client = QdrantClient(url=server.url)
    client.create_collection("docs", vectors_config={"size": 3, "distance": "Cosine"})
```

```bash
vectordb-simulator serve --kind qdrant --port 6333                 # or: python -m vectordb_simulator serve ...
vectordb-simulator serve --kind chroma --port 8000 --version 1.4 --path ./chroma-data
```

`chromadb.HttpClient(host="localhost", port=8000)` works the same way. A qdrant-client and a chromadb-client
workflow (create, upsert/add, filtered queries, scroll/get, payload and metadata updates, deletes, errors) give the very
results they give against real Qdrant 1.18.3, 1.19.2, 1.20.3 and Chroma 1.3.7, 1.4.1, 1.5.9 (`tests/test_clients.py`;
the real results are fixtures). Qdrant's gRPC API is not served.

## Keeping the state on disk

Give a folder and the simulator keeps its state across restarts:

```python
from vectordb_simulator.qdrant import Simulator

sim = Simulator(path="./qdrant-data")     # the same for vectordb_simulator.chroma.Simulator
sim.request("PUT", "/collections/docs", {"vectors": {"size": 3, "distance": "Cosine"}})
sim.close()                               # or the process just stops: the request is already on disk
sim = Simulator(path="./qdrant-data")     # the collection is back
```

Every request that may change the state is written to a journal (and flushed to disk) before its answer is returned;
a snapshot of the whole state is written every `snapshot_every` requests (default 1000) and on `close()`. Reopening
loads the snapshot and replays the journal; a line cut short by a crash is ignored. Ids and times the simulator made
up are kept with each request, so a reopened simulator answers exactly like one that never stopped (tested against a
twin kept in memory, reopening at random points). One process at a time may use a folder.

## The core

```python
from vectordb_simulator import Collection, Space

c = Collection("docs", {"": Space(dim=3, metric="cosine")})
c.upsert([(1, {"": [0.1, 0.9, 0.0]}, {"lang": "en"}), (2, {"": [0.8, 0.1, 0.1]}, {"lang": "fr"})])
best = c.search([0.0, 1.0, 0.0], k=1, where=lambda p: p.payload["lang"] == "en")
print(best[0].point.id, round(best[0].score, 4))      # 1 0.9939
```

## How it is checked

Scenario files (hand-written ones, and hostile ones written by Gemini) are run on the real servers and on the simulator
of each version; every status and body is compared. Each Gemini file was scored once before any fix (`first_runs`),
then fixed. Files of requests the code had not seen show what to expect on your own:

| Front | Gemini round files now (per version) | Held-out Gemini file, first run | Everyday requests, first run |
|---|---|---|---|
| Qdrant 1.18 / 1.19 / 1.20 | 6 files: 39 to 40 of 40 each | 41 of 50 scenarios | 8 of 18 scenarios, 93% of the requests |
| Chroma 1.3 / 1.4 / 1.5 | 6 files: 36 to 40 of 37-40 each | 38 of 40 scenarios | 7 of 8 scenarios, 99% of the requests |

What these runs found was fixed afterwards.

The rest of each file is nondeterminism of the real server (recorded twice to tell) or a limit listed in
[docs/limits.md](docs/limits.md). The tests replay every recording: `pytest -q`.

More: [quickstart and pytest fixtures](docs/quickstart.md) · [recipes](docs/recipes.md) · [migrating](docs/migrating.md) ·
[FAQ](docs/faq.md) · [how it works](docs/how-it-works.md) · [versions](docs/versions.md) · [limits](docs/limits.md) ·
[comparison with other test doubles](docs/comparison.md) · [stories: what the tests check](docs/stories.md) · [changelog](CHANGELOG.md)
