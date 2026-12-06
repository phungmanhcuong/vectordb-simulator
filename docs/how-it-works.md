# How it works

## The core (`vectordb_simulator/core.py`, `hnsw.py`)

- A **collection** holds points: an id, one float32 vector per named space, and a JSON payload (deep-copied in).
- A **space** has a dimension, a metric and a storage rule:

  | metric | raw measure | better | stored vector |
  |---|---|---|---|
  | cosine (`normalize=True`, Qdrant) | dot product of unit vectors | higher | unit length, float32; zero vector stays zero |
  | cosine (`normalize=False`, Chroma) | a·b / (‖a‖‖b‖), 0 for a zero vector | higher | as given, float32 |
  | dot | a·b | higher | as given |
  | euclid | √Σ(a−b)² (not squared) | lower | as given |
  | manhattan | Σ\|a−b\| | lower | as given |

  The fronts turn the raw measure into what their service reports (Chroma: squared L2, 1 − cos, 1 − dot).
- **Search is exact** unless the space asks for HNSW: every matching point is scored and the best `k` after `offset`
  come back, ties in the order the caller gives (insertion order by default). Real Qdrant scans small collections in
  full too (below its full-scan threshold), so for test-sized data exact search is the faithful answer.
- **Batches are atomic**: every vector of an upsert is checked (space, length, finite numbers) before anything is
  written.
- **HNSW** follows Malkov and Yashunin (arXiv:1603.09320), algorithms 1, 2 and 4 as hnswlib implements them: M links
  per layer, 2M on layer 0, seeded levels (the same inserts build the same graph), deletes kept as waypoints, and
  filtered search that walks every node but only collects accepted ones. Tests hold it to recall@10 ≥ 0.95 against
  exact search (measured 1.0 on 1,000 × 16 for all four metrics, with 20% deleted, and with a 10% filter; 0.995 on
  3,000 × 64) and check that a search reads a fraction of the points (504 of 3,000).

## Research leads and what was checked

Two Gemini Neon High research answers (2026-12-06) were read as leads. Checked against the source so far:

- **Qdrant tie order is not by id.** `impl Ord for ScoredPoint` (qdrant v1.20.3, `lib/segment/src/types.rs`)
  compares the score only, so the order of equal scores comes from how results are collected and is measured on the
  real service, not assumed.
- Open leads to be measured in each front's recordings: Qdrant scroll in ascending id order (numbers before UUIDs);
  Chroma `get` in insertion order and distances as squared L2 / 1 − cos / 1 − dot; Chroma keeping duplicate ids in a
  batch as an error; error body shapes and statuses of both.
