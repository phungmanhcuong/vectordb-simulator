import json
import sys
import uuid

from qdrant_client import QdrantClient
from qdrant_client import models as m

url = sys.argv[1]
c = QdrantClient(url=url, timeout=10, check_compatibility=False)
name = "simtest-" + uuid.uuid4().hex[:8]
out = {}
def rec(key, value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    elif isinstance(value, list):
        value = [v.model_dump(mode="json") if hasattr(v, "model_dump") else v for v in value]
    elif isinstance(value, tuple):
        value = [[v.model_dump(mode="json") if hasattr(v, "model_dump") else v for v in part] if isinstance(part, list) else part for part in value]
    out[key] = value
try:
    rec("exists_before", c.collection_exists(name))
    rec("create", c.create_collection(name, vectors_config=m.VectorParams(size=4, distance=m.Distance.COSINE)))
    rec("upsert", c.upsert(name, points=[m.PointStruct(id=i, vector=[i, 1, -i, 0.5], payload={"tag": "a" if i % 2 else "b", "n": i}) for i in range(1, 21)]))
    rec("index", c.create_payload_index(name, "tag", field_schema=m.PayloadSchemaType.KEYWORD))
    rec("query", c.query_points(name, query=[1, 0.5, 0, 0], limit=3, with_payload=True).points)
    rec("query_filter", c.query_points(name, query=[1, 0.5, 0, 0], limit=3, query_filter=m.Filter(must=[m.FieldCondition(key="tag", match=m.MatchValue(value="b"))])).points)
    rec("count", c.count(name, exact=True))
    rec("scroll", c.scroll(name, limit=5, with_payload=True, with_vectors=False))
    rec("retrieve", c.retrieve(name, ids=[3, 4, 99], with_vectors=True))
    rec("set_payload", c.set_payload(name, payload={"x": 1}, points=[3]))
    rec("delete", c.delete(name, points_selector=m.PointIdsList(points=[4, 5])))
    rec("count_after", c.count(name))
    info = c.get_collection(name).model_dump(mode="json")
    rec("info_status", [info["status"], info["points_count"], info["config"]["params"]["vectors"]])
    rec("exists", c.collection_exists(name))
    rec("missing", None)
    try:
        c.get_collection(name + "-nope")
    except Exception as e:
        out["missing"] = [type(e).__name__, getattr(e, "status_code", None)]
    rec("list", sorted(x.name for x in c.get_collections().collections if x.name == name))
finally:
    rec("drop", c.delete_collection(name))
def mask(v):
    if isinstance(v, dict):
        return {k: mask(x) for k, x in v.items() if k not in ("time",)}
    if isinstance(v, list):
        return [mask(x) for x in v]
    if isinstance(v, float):
        return round(v, 5)
    if isinstance(v, str) and v.startswith("simtest-"):
        return "<name>"
    return v
print(json.dumps(mask(out), indent=1, sort_keys=True))
