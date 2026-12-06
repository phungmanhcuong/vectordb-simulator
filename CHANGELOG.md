# Changelog

## Unreleased

- Qdrant REST API front for 1.18, 1.19 and 1.20, recorded against the real servers: collections, aliases, points
  (dense, named, sparse with idf, multi, float16/uint8), payload writes and key paths, the whole filter language with
  payload indexes (full text with every tokenizer, stemming and stopwords), search, the query API (recommend, discover,
  context, rrf/dbsf, formula, mmr, order_by, prefetch), groups with lookups, facets, the distance matrix, strict mode,
  approximate counts, and request validation with Qdrant's own error texts and positions.

- Core: collections of points with named float32 vector spaces and JSON payloads; cosine (normalised at insert or
  not), dot, euclidean and manhattan; exact search as the reference, with offset, threshold, filters and stable
  tie order; atomic batches; HNSW graphs (seeded, deletes as tombstones, filtered search) checked against exact search.
