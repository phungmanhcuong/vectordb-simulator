# Recipes

Every block runs in the test suite.

## A filtered search with payload indexes (Qdrant)

```python
from vectordb_simulator.qdrant import Simulator

sim = Simulator()
sim.request("PUT", "/collections/items", {"vectors": {"size": 3, "distance": "Cosine"}})
sim.request("PUT", "/collections/items/index?wait=true", {"field_name": "shop", "field_schema": "keyword"})
sim.request("PUT", "/collections/items/points?wait=true", {"points": [
    {"id": i, "vector": [1, i / 10, 0], "payload": {"shop": "a" if i % 2 else "b", "price": i}} for i in range(10)]})
_, body = sim.request("POST", "/collections/items/points/query", {
    "query": [1, 0, 0], "limit": 3, "with_payload": True,
    "filter": {"must": [{"key": "shop", "match": {"value": "a"}}, {"key": "price", "range": {"gte": 3}}]}})
assert [p["payload"]["shop"] for p in body["result"]["points"]] == ["a", "a", "a"]
```

## Paging through everything with scroll

```python
from vectordb_simulator.qdrant import Simulator

sim = Simulator()
sim.request("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Dot"}})
sim.request("PUT", "/collections/c/points?wait=true", {"points": [{"id": i, "vector": [1, 0]} for i in range(25)]})
seen, offset = [], None
while True:
    _, body = sim.request("POST", "/collections/c/points/scroll", {"limit": 10, **({"offset": offset} if offset is not None else {})})
    seen += [p["id"] for p in body["result"]["points"]]
    offset = body["result"]["next_page_offset"]
    if offset is None:
        break
assert seen == list(range(25))
```

## Chroma: add, query with a where filter, delete

```python
from vectordb_simulator.chroma import Simulator

sim = Simulator()
D = "/api/v2/tenants/default_tenant/databases/default_database"
_, col = sim.request("POST", D + "/collections", {"name": "notes"})
C = f"{D}/collections/{col['id']}"
sim.request("POST", C + "/add", {"ids": ["a", "b", "c"], "embeddings": [[1, 0], [0, 1], [1, 1]],
                                 "metadatas": [{"tag": "x"}, {"tag": "y"}, {"tag": "x"}]})
_, out = sim.request("POST", C + "/query", {"query_embeddings": [[1, 0]], "n_results": 2, "where": {"tag": "x"},
                                            "include": ["metadatas"]})
assert out["ids"] == [["a", "c"]]
sim.request("POST", C + "/delete", {"where": {"tag": "y"}})
_, count = sim.request("GET", C + "/count")
assert count == 2
```

## State on disk across test sessions

```python
import tempfile

from vectordb_simulator.qdrant import Simulator

folder = tempfile.mkdtemp()
sim = Simulator(path=folder)
sim.request("PUT", "/collections/keep", {"vectors": {"size": 2, "distance": "Dot"}})
sim.close()
assert Simulator(path=folder).request("GET", "/collections/keep/exists")[1]["result"]["exists"] is True
```

## pgvector

Vector columns in PostgreSQL are simulated by [postgres-simulator](https://github.com/phungmanhcuong/postgres-simulator)
(pgvector 0.8 on PostgreSQL 15 to 17).
