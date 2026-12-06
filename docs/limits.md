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
