# vectordb-simulator

Vector databases in memory, for tests: no server, no Docker, no network. Every answer is checked against the real
service it imitates, on three versions of each.

| Front | Versions | Status |
|---|---|---|
| Qdrant REST API | 1.18, 1.19, 1.20 | in progress: points, payloads, filters, search, query API (recommend, discover, context, fusion, formula, mmr, order_by), groups, facets, distance matrix, sparse and multi vectors, strict mode, request validation |
| Chroma HTTP API v2 | 1.3, 1.4, 1.5 | in progress: databases, collections (configuration, legacy hnsw: keys, rename), add/upsert/update/delete, get and query with where and where_document, array metadata (1.5), Chroma's parser and validation errors |
| pgvector | 0.8 on PostgreSQL 15, 16, 17 | planned (in postgres-simulator) |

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

## The core

```python
from vectordb_simulator import Collection, Space

c = Collection("docs", {"": Space(dim=3, metric="cosine")})
c.upsert([(1, {"": [0.1, 0.9, 0.0]}, {"lang": "en"}), (2, {"": [0.8, 0.1, 0.1]}, {"lang": "fr"})])
best = c.search([0.0, 1.0, 0.0], k=1, where=lambda p: p.payload["lang"] == "en")
print(best[0].point.id, round(best[0].score, 4))      # 1 0.9939
```

## How it is checked

Scenario files (hand-written ones, and hostile ones written by Gemini) are run on real Qdrant 1.18.3, 1.19.2 and
1.20.3 and on the simulator of each version; every status and body is compared. Each Gemini file was scored once
before any fix (`first_runs`), then fixed. The tests replay all recordings: `pytest -q`. What does not match is in
[docs/limits.md](docs/limits.md).
