# Migrating from a Qdrant or Chroma container, or from mocks

| Before | vectordb-simulator |
|---|---|
| `docker run qdrant/qdrant` in CI, `QdrantClient(url="http://localhost:6333")` | `qdrant_server` fixture (or `Simulator().start()`), `QdrantClient(url=server.url)` |
| `chromadb.HttpClient(host=..., port=8000)` against a container | `chroma_server` fixture, `HttpClient(host=server.host, port=server.port)` |
| `QdrantClient(":memory:")` (qdrant-client's local mode) | the simulator answers with the real server's statuses, errors and scores, which local mode does not |
| `chromadb.EphemeralClient()` | the same HTTP answers as Chroma 1.3 to 1.5 servers, per version |
| a mock that returns fixed search results | real search over the points the test wrote (exact or HNSW) |

What does not move: Qdrant's gRPC API, snapshots, distributed mode and Chroma's `/openapi.json` are not served
([limits](limits.md)); keep a container for tests that need them.
