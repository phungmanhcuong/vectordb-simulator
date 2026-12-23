# Limits

What the simulator does not do, or does differently from the real service, and why. Every row was measured against real
servers (Qdrant 1.18.3, 1.19.2, 1.20.3; Chroma 1.3.7, 1.4.1, 1.5.9), last on 2026-12-23.

## Not simulated

| Topic | What happens |
|---|---|
| Qdrant's gRPC API | Only REST is served (`qdrant-client` works with `prefer_grpc=False`, its default) |
| Snapshots, `/telemetry`, `/metrics`, distributed mode; Chroma's `/openapi.json` | Not answered. `/cluster` answers a single node (`disabled`); `/collections/{name}/cluster` lists local, active shards |
| Qdrant JWT tokens with claims | Only `api_key` and `read_only_api_key` are checked |
| Chroma's `/search` | Answers 501, as a local Chroma server does |

## Simulated with a difference

| Topic | Difference |
|---|---|
| `wait=false` | Writes are applied at once; the answer still says `acknowledged` |
| Index and quantization settings | Accepted, checked and shown, without effect: search is exact, which is what Qdrant does below its full-scan threshold (10,000 KB of vectors) |
| Collection `status`, `segments_count` | The optimizer does not run: `green` (except right after an optimizer PATCH on 1.18), 4 segments by default. A real server is `yellow` for a moment after deletes and updates, and its segment count moves |
| Last digit of cosine vectors with 16 numbers or more | Qdrant uses the CPU's vector instructions, so the last float32 digit of a stored vector depends on the machine. Below 16 numbers every digit is the same |
| Scores that are zero up to rounding | `5.96e-08` on a real server can be `2.58e-08` here |
| Approximate counts (`exact: false`) | Real Qdrant sums estimates per segment; rounding can differ by one on larger collections |
| Which point a formula error names | Follows Qdrant's segment order as recorded per version; another data set can fail on a different point first |
| Points per shard | Qdrant spreads them by its own hash, the simulator evenly |
| Chinese and Japanese text with Qdrant's multilingual tokenizer | Qdrant cuts it into dictionary words (jieba); here every substring of a run is a token, so a search can find a text that real Qdrant does not |
| Read-only key and a malformed alias or batch body | Refused with 403; real Qdrant reports the malformed body (400) first |
| `num_threads` in a Chroma collection's schema | The server's CPU count; here always 8 |
| Processes | One per state folder; requests to one simulator run one at a time |

## Where a real server gives no fixed answer

Recorded two or more times on the same server, with different results. The simulator gives one of them, always the same, so
a test does not flicker.

| Topic | Real server | Simulator |
|---|---|---|
| Qdrant: equal scores | Any order (points live in several segments); which of them survive `limit` or `offset` changes too | By point id |
| Qdrant: groups whose best hits tie | Any order | By group id |
| Qdrant: fusion (RRF, DBSF) and MMR over tied candidates | Depends on that order: 8 and 4 of 12 fresh collections gave two different answers | One of them |
| Qdrant: `sample: random`, distance matrix with `sample` below the number of points | Random | Random with a fixed seed (`sim.random.seed(...)`); the matrix is exact from the number of points on |
| Chroma: list of collections | By collection id, which is a random UUID, so a page holds other collections each time | Same rule, own ids |
| Chroma: equal distances | Any order | Insertion order |
| Chroma 1.4: filtered query right after an upsert | Three different results in 10 runs | The most frequent one |
| Chroma 1.5: array metadata of a deleted collection | Shows up on records of new collections | Behaves like a fresh server |

The comparison in the tests takes tied hits as a set, and checks a tie cut by the limit against every point of that score.

## What files written after the code found

These numbers are what to expect on requests that nobody has recorded yet. Each file was scored once on code that had not
seen it. Most of what they found was fixed later, so their scores today say less.

| File | Agreed on the first run | Today |
|---|---|---|
| Qdrant held-out file of 0.1.0 (Gemini) | 41 of 50 scenarios on each version | its 12 rewritten scenarios: 10 / 11 / 11 |
| Qdrant API keys, held-out file of 0.2.0 (Gemini) | 10 of 30 on 1.20 | 26 |
| Qdrant everyday file of 0.3.0 | 8 of 18 scenarios; 198 / 197 / 197 of 212 requests | 18 / 17 / 17 scenarios; 212 / 211 / 211 requests |
| Chroma held-out file of 0.1.0 (Gemini) | 38 of 40 on each version | 39 of 40 |
| Chroma everyday file of 0.3.0 | 7 of 8 scenarios; 101 of 102 requests | 8 of 8 |

A scenario counts only when every request in it agrees. `rules_0_3.json` was written to find out the rules behind the misses,
so its score is no measure of anything unseen.

## What "checked against the real service" covers

The recordings are the scenarios in `tests/fixtures`: what is in them is checked; what is not is the author's reading of the
service. If you find a difference, the most useful report is a scenario that shows it.
