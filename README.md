# vectordb-simulator

Vector databases in memory, for tests. Work in progress: the core store is done; the Qdrant and Chroma fronts are being
built and recorded against the real services (see `CHANGELOG.md`).

```python
from vectordb_simulator import Collection, Space

c = Collection("docs", {"": Space(dim=3, metric="cosine")})
c.upsert([(1, {"": [0.1, 0.9, 0.0]}, {"lang": "en"}), (2, {"": [0.8, 0.1, 0.1]}, {"lang": "fr"})])
best = c.search([0.0, 1.0, 0.0], k=1, where=lambda p: p.payload["lang"] == "en")
print(best[0].point.id, round(best[0].score, 4))      # 1 0.9939
```
