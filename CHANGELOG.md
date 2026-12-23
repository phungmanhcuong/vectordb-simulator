# Changelog

## [0.3.0] - 2026-12-23

### Added
- Qdrant queries: `relevance_feedback`, `{"sample": "random"}` (seed it with `sim.random.seed(...)`), and `max` and `min` in
  formulas from 1.19 on.
- Two new files of recorded everyday requests, one per server, and one with the rules behind what they found
  (`tests/fixtures`). On their first run 8 of 18 Qdrant and 7 of 8 Chroma scenarios agreed.

### Fixed
- Cosine vectors have the digits real Qdrant stores (every digit below 16 numbers; the last digit of longer ones depends on
  the CPU of the server).
- `recommend` with `average_vector` averages the vectors of a request as they are sent, not at length one.
- A point without `vector` or `id` is a format error and uses no operation number.
- `[[1, 2], [3, 4]]` as a query is read as a sparse vector, as Qdrant reads it.
- Unknown queries and unknown expressions in a formula are refused instead of ignored.
- `range` on a field with an integer index sees whole numbers only.
- `items[]` works as the key of a nested filter and in payload selectors, and empties an array when it is deleted.
- Chroma refuses an empty id.

### Changed
- The tests are stories: [docs/stories.md](docs/stories.md) lists what the simulators are checked to do.
- [docs/limits.md](docs/limits.md) is rewritten from a new check of every entry; entries that no longer hold are gone.

## [0.2.1] - 2026-12-07

### Fixed
- From the held-out file Gemini wrote for 0.2.0's API keys, recorded on Qdrant 1.20.3 started with an admin and a
  read-only key, and scored once on the frozen 0.2.0 (10 of 30 scenarios agreed; now 26): with the read-only key a
  write answers a malformed body (400) first, and for point writes also a missing collection (404) and a wrong
  vector dimension; "Bad request" checks and everything else come after the key (403); an empty batch of
  operations is allowed; refusals carry `time` like every answer; `POST .../points/payload` without `payload` is a
  format error before any point is looked up; `GET /collections/{alias}/cluster` follows the alias.
  `tests/test_qdrant_keys_holdout.py` replays the file through the keyed HTTP server.

## [0.2.0] - 2026-12-07

### Added
- Qdrant API keys on the HTTP server (`start(api_key=..., read_only_api_key=...)`, `serve --api-key`), answering as
  real Qdrant 1.20.3 (recorded: 401 texts, 403 for writes with the read-only key, open health checks).
- `GET /cluster` and `GET /collections/{name}/cluster` (recorded on 1.20.3).
- pytest fixtures `qdrant_server`, `chroma_server`, `qdrant_sim`, `chroma_sim` (`pytest11` entry point).
- Fixed after the Gemini review of the diff (checked in the code): empty API keys are refused; an empty `api-key`
  header falls back to `Authorization: Bearer`; health checks are open for GET only; `//` paths are read as Qdrant's
  router reads them; facet and distance-matrix requests count as reads; API keys apply to Qdrant only; a
  `shard_number` of null or 0 counts as 1.
- Docs: [quickstart](docs/quickstart.md), [recipes](docs/recipes.md), [migrating](docs/migrating.md),
  [FAQ](docs/faq.md); every Python block runs in the tests.

## 0.1.0 - 2026-12-06

- `Simulator().start()` and `vectordb-simulator serve --kind qdrant|chroma [--version] [--port] [--path]`: the
  simulators behind a real HTTP server. qdrant-client 1.20.0 and chromadb-client 1.5.9 workflows give the results the
  real servers give. Qdrant's root and health routes; Chroma's heartbeat, version, identity, pre-flight checks,
  healthcheck, tenants, the 410 of the v1 API, and embeddings sent as base64 (what chromadb clients send).

- `Simulator(path=...)` for Qdrant and Chroma: a snapshot and a journal of the requests that change the state, flushed
  to disk before each answer; reopening restores the state exactly (generated ids and times included), also after a
  crash in the middle of a write.

- Chroma HTTP API v2 front for 1.3, 1.4 and 1.5, recorded against the real servers: databases, collections with
  configuration and legacy hnsw: metadata, records with ids, embeddings, documents, metadatas and uris, get and query
  with where / where_document, array metadata and $contains on 1.5, float32 distances as Chroma computes them, and
  Chroma's parser and validation errors with their positions.

- Qdrant REST API front for 1.18, 1.19 and 1.20, recorded against the real servers: collections, aliases, points
  (dense, named, sparse with idf, multi, float16/uint8), payload writes and key paths, the whole filter language with
  payload indexes (full text with every tokenizer, stemming and stopwords), search, the query API (recommend, discover,
  context, rrf/dbsf, formula, mmr, order_by, prefetch), groups with lookups, facets, the distance matrix, strict mode,
  approximate counts, and request validation with Qdrant's own error texts and positions.

- Core: collections of points with named float32 vector spaces and JSON payloads; cosine (normalised at insert or
  not), dot, euclidean and manhattan; exact search as the reference, with offset, threshold, filters and stable
  tie order; atomic batches; HNSW graphs (seeded, deletes as tombstones, filtered search) checked against exact search.
