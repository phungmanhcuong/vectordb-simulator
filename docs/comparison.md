# Choosing a test double for a vector database

| | vectordb-simulator | the real server in a container | qdrant-client local mode (`QdrantClient(":memory:")`) | `chromadb.EphemeralClient()` |
|---|---|---|---|---|
| What answers | a Python model of the server's HTTP API | the server | a Python implementation inside qdrant-client | Chroma's engine inside the `chromadb` package |
| Needs | Python, no dependencies | Docker, a free port, start-up time | qdrant-client | the full `chromadb` package |
| Same answers as the server | measured: recorded scenario files, held-out files scored once (see the README and limits.md) | yes | not compared here | not compared here |
| Error bodies and status codes | the server's, recorded | the server's | the client's own | the engine's |
| Several server versions | Qdrant 1.18-1.20, Chroma 1.3-1.5, one argument | one image per version | the client's version | the package's version |
| Over HTTP to any client | yes (`start()`, `vectordb-simulator serve`) | yes | no (in the client only) | no (in-process) |
| State across restarts | `path=` | a volume | `path=` (local mode on disk) | `PersistentClient` |
| Approximate search (HNSW, quantization) | exact search; HNSW parameters are kept, not used to approximate | real | exact | real |

Use the real server for load, approximate-recall and gRPC tests, and for anything in [limits.md](limits.md). Use the
simulator where a test needs the server's answers, its errors and its versions without a container.
