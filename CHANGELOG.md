# Changelog

## Unreleased

- Core: collections of points with named float32 vector spaces and JSON payloads; cosine (normalised at insert or
  not), dot, euclidean and manhattan; exact search as the reference, with offset, threshold, filters and stable
  tie order; atomic batches; HNSW graphs (seeded, deletes as tombstones, filtered search) checked against exact search.
