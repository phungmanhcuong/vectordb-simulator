# Limits

What the simulator does not do, or does differently from the real service, and why. Everything here was measured
against real servers; nothing is assumed.

## Qdrant (1.18.3, 1.19.2, 1.20.3)

### Real Qdrant is not deterministic here (the comparison allows it)

Measured by recording the same scenario files twice on the same server:

- **Equal scores come back in any order**, and which members of a tie survive `limit` or `offset` changes from run to
  run (points live in several segments searched in parallel). The simulator orders ties by point id. The lab
  compares tied hits as a set, and checks a cut tie against every point of that score (taken from a wider search).
- **Groups whose best hits tie** come back in any order; the simulator orders them by group id.
- **Fusion and MMR over tied candidates** depend on that order too (an RRF score depends on the rank a tie happened
  to get). Results agree when the prefetch lists have no ties.
- **The distance matrix with `sample` below the number of points** samples at random; with `sample` at least the
  number of points it is exact.

### Not simulated

- gRPC (REST only), snapshots, shards, cluster and telemetry endpoints.
- `wait=false`: writes are applied at once; the answer still says `acknowledged`.
- HNSW and quantization change no result: search is exact, which is what Qdrant does below its full-scan threshold
  (10,000 KB of vectors). Index and quantization settings are accepted, validated and shown in collection info.
- Timing: collection `status` is `green` (1.18 reports `yellow` for a moment after a PATCH of optimizer settings; the
  simulator reports it that way only for 1.18 right after such a PATCH), `optimizer_status` is `ok`,
  `segments_count` follows `default_segment_number` (4 by default, 3 after an optimizer PATCH on 1.19+).

### Known differences

- **MMR with exactly equal marginal scores.** When the query is itself a stored vector, every candidate can get the same
  MMR value (relevance and redundancy cancel exactly); real Qdrant then picks by an internal order the simulator does
  not reproduce (1 scenario of 40 in round 2a, and the probe file).
- **CJK text with the multilingual tokenizer.** Real Qdrant segments Chinese and Japanese with dictionaries (it keeps
  "渋谷区" as one word but splits "東京" from "東京都"); the simulator treats every substring of a CJK run as a token,
  so it can find a word that real Qdrant does not (1 scenario of 40 in round 3a).
- **Which point a formula error names** follows Qdrant's segment order: recorded as the missing number first on 1.18
  and 1.20 and the missing datetime first on 1.19; the simulator does the same per version, but another data set can
  fail on a different point first.
- **Approximate counts** (`count` with `exact: false`) follow Qdrant's estimation rules over the whole collection;
  real Qdrant sums estimates per segment, so rounding can differ by one on larger collections.

### Held-out file (scored once, engine c429f28 frozen)

`holdout_h1.json` (50 scenarios written by Gemini, never used for fixing before scoring): **41 of 50 agree on 1.18,
1.19 and 1.20** (steps: status 99.5%, status and body 96.3%). Real 1.20 itself agreed with its own second run on 49 of
50 (fusion over a tie). The misses as scored:

| Scenario | What differed |
|---|---|
| sparse_idf_weighting_and_hybrid_rrf_dbsf | idf weights (3.076 real, 3.9686 simulated): document frequencies counted differently; the fusion step after it is nondeterministic on real Qdrant |
| filter_uuid_bool_indexes_and_index_deletion | facets on a uuid index count case variants of one UUID as one value |
| query_discover_and_pure_context_search | context score of a dissimilar point (-0.41056 real, -0.34826 simulated): the context loss is not the (1 + cos) / 2 fit |
| query_formula_geo_distance_and_datetime_decay | 4th digit of a geo plus datetime formula score (1.0651 real, 1.065 simulated) |
| query_groups_and_search_groups_with_lookup | a group reached through an array of group keys was missing |
| query_batch_and_search_batch_heterogeneous_requests | one search of a mixed query batch |
| error_validation_queries_scroll_and_indexes | recommend with no examples at all is a 422 ("At least one positive or negative vector/id must be provided") |
| payload_array_element_indexing_and_nested_delete | `with_payload: ["items[0].k"]` returns `"items": []` (no array index in payload selectors) |
| strict_mode_max_payload_index_count_and_alias_access | strict mode's `max_payload_index_count` |

Fixes for these are made after the score, with their own new scenario file; the numbers above stay as scored.

## Chroma (1.3.7, 1.4.1, 1.5.9)

### How it is recorded

- **Chroma 1.5 keeps array metadata of deleted collections** and shows it on records of new collections, across
  databases (measured: values from a deleted collection appeared on new records with the same position). Every
  scenario is therefore recorded on a freshly started 1.5 server; the simulator behaves like a fresh server.
- **Collections are listed in an order that changes from run to run** (measured on the same server); the comparison
  checks the list as a set. A page of that list (`limit`, `offset`) can hold different collections run to run.
- **Equal distances** come back in any order, as in Qdrant; handled the same way.

### Known differences

- **Creating a collection with array metadata crashes Chroma 1.5** (the connection closes without an answer); the
  simulator creates the collection.
- **Cosine distances are computed in float32** as Chroma does: unit vectors from the float32 reciprocal of the norm
  and a fused multiply-add sum through the index; 1 - dot / (|a| |b|) for filtered queries (brute force).
- **Chroma 1.4 left out one matching record** of a filtered query right after an upsert (1 scenario of 40 in round
  2a); 1.3 and 1.5 return it, as the simulator does.
- **`/search`** answers 501 on a local Chroma server; the simulator checks the body as Chroma does and answers the
  same 501.
- `num_threads` in a collection's schema is the server's CPU count (8 where recorded); the simulator always says 8.

## Chroma held-out result

The held-out file (40 scenarios written by Gemini, never seen while fixing) was scored once on the frozen engine
5358f15: **38 of 40 on 1.3, 1.4 and 1.5** (steps: outcome 100/100/99.8%, values 99.3/99.3/99.5%). Real 1.5 recorded
twice agreed with itself on 39 of 40 (collection list paging is random). The two rules it found were fixed after the
score was stored: on 1.5 a `$contains` operand must be one scalar, and query embeddings of different lengths answer
"Inconsistent dimensions in provided embeddings". Now 39 or 40 of 40; the rest is the random paging.

## HTTP server

- **Qdrant's gRPC API is not served**, only REST (qdrant-client works with `prefer_grpc=False`, its default).
- `/telemetry`, `/metrics`, snapshots and distributed mode of Qdrant, and Chroma's `/openapi.json`, are not simulated.
  `/cluster` answers a single node (`disabled`) and `/collections/{name}/cluster` lists local, Active shards (recorded);
  how points spread over several shards is Qdrant's hash, here round-robin.
- Qdrant API keys (`api_key=`, `read_only_api_key=`) are checked as recorded on 1.20.3; JWT tokens with claims are not.
- One process per state folder; the server is threaded, requests to one simulator run one at a time.

## What is left, and why it cannot be matched (measured 2026-12-06)

Each remaining difference in the recorded files was checked against the real server again, on fresh collections:

- **Qdrant RRF ties** (two points with the same fused score): real Qdrant 1.20.3 gave two different orders over 12 fresh
  collections (8 and 4 times). The order of equal fused scores is not fixed on the server, so no answer matches every
  run; the simulator gives one of them.
- **Qdrant sparse IDF with hybrid fusion**: the real server answered differently when the same file was recorded twice.
- **Qdrant's order of equal scores**: real Qdrant 1.20.3 returned points with the same score in a different order on
  8 of 8 fresh collections (a collection has 4 segments, merged per search). Where such a tie decides what comes next
  (an MMR pick among equal candidates, a page boundary), no answer matches every run. MMR itself follows Qdrant's code
  (lib/shard/src/query/mmr): float32 lambda = 1 - diversity, the candidates in an IndexSet with swap_remove, the last
  of equal maxima picked.
- **Qdrant's multilingual tokenizer on Japanese and Chinese**: Qdrant 1.20.3 builds charabia 0.10.0 with Greek,
  Hebrew, Thai and Chinese segmentation (jieba) and Chinese normalization, and no Japanese segmenter, so kanji go
  through the Chinese path after a language guess per text. The simulator cuts CJK text into substrings instead; one
  recorded scenario differs (round 3a). Matching it exactly needs that Rust build, which this pure-Python package does
  not ship (decided 2026-12-07).
- **Chroma collection lists are ordered by collection id** (a random UUID; measured: 3 of 3 fresh databases). The
  simulator orders them the same way, but its ids are its own, so a page (`limit`/`offset`) holds other collections
  than the page of a recording.
- **Chroma 1.4, a filtered query right after an upsert**: real 1.4.1 returned three different results over 10 fresh
  runs; the simulator returns the most frequent one (6 of 10).
- **Chroma 1.5 drops the connection** (no answer at all) when a collection is created with an array in its metadata;
  recorded twice, nothing is created. The simulator does the same: a direct call raises
  `http.client.RemoteDisconnected`, the HTTP server closes the connection unanswered.

Cosine distances of Chroma now follow two paths, both fitted on every recording: through the index (unit vectors, then
1 - dot) and, for a filtered query, by brute force (1 - dot / (|a| |b|)).

## API keys: found by the 0.2.0 held-out file and left as they are

With the read-only key, a malformed alias-change or batch body is refused here with 403 before its 400 (the
simulator does not report those bodies' format errors); the `segments_count` of a collection; ties at score 0.0 in a
batch query may come back in another order.
