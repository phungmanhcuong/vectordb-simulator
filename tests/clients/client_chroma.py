import json
import sys
import uuid

import chromadb

host, port = sys.argv[1], int(sys.argv[2])
c = chromadb.HttpClient(host=host, port=port)
name = "simtest-" + uuid.uuid4().hex[:8]
out = {}
try:
    out["heartbeat_type"] = type(c.heartbeat()).__name__
    col = c.create_collection(name, metadata={"team": "a"}, configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=["x", "y", "z", "w"], embeddings=[[1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.2, 0.9]],
            documents=["red apple", "blue sky", "red and blue", "green"], metadatas=[{"k": 1}, {"k": 2}, {"k": 1}, None])
    out["count"] = col.count()
    q = col.query(query_embeddings=[[1, 0.1, 0]], n_results=3, where={"k": 1}, include=["documents", "distances", "metadatas"])
    out["query"] = {k: q[k] for k in ("ids", "documents", "distances", "metadatas")}
    g = col.get(where_document={"$contains": "red"}, include=["documents", "metadatas"])
    out["get"] = {k: g[k] for k in ("ids", "documents", "metadatas")}
    col.upsert(ids=["x", "v"], embeddings=[[0, 0, 1], [1, 0, 1]], documents=["new x", "v"])
    col.update(ids=["y"], metadatas=[{"k": 9}])
    col.delete(ids=["z"])
    g = col.get(include=["documents", "metadatas", "embeddings"])
    out["after"] = {"ids": g["ids"], "documents": g["documents"], "metadatas": g["metadatas"],
                    "embeddings": [list(map(float, e)) for e in g["embeddings"]]}
    out["peek"] = col.peek(2)["ids"]
    col.modify(metadata={"team": "b"})
    again = c.get_collection(name)
    out["meta"] = again.metadata
    out["listed"] = len([x.name for x in c.list_collections() if x.name == name])
    out["goc_same_id"] = c.get_or_create_collection(name).id == col.id
    try:
        c.get_collection(name + "-nope")
    except Exception as e:
        out["missing"] = type(e).__name__
    try:
        col.add(ids=["bad"], embeddings=[[1, 2]])
    except Exception as e:
        out["bad_dim"] = [type(e).__name__, str(e)[:120]]
finally:
    c.delete_collection(name)
def mask(v):
    if isinstance(v, dict):
        return {k: mask(x) for k, x in v.items()}
    if isinstance(v, list):
        return [mask(x) for x in v]
    if isinstance(v, float):
        return round(v, 5)
    return v
print(json.dumps(mask(out), indent=1, sort_keys=True, default=str))
