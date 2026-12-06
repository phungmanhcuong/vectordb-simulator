# Versions

`Simulator(version=...)` answers like one release of each server. Every difference below was recorded on the real
servers (qdrant/qdrant 1.18.3, 1.19.2, 1.20.3; chromadb/chroma 1.3.7, 1.4.1, 1.5.9), and each version is tested
against its own recordings (`tests/test_qdrant_real.py`, `tests/test_chroma_real.py`).

## Qdrant 1.18, 1.19, 1.20 (default 1.20)

| What | 1.18 | 1.19 | 1.20 |
|---|---|---|---|
| `GET /` version | 1.18.3 | 1.19.2 | 1.20.3 |
| `created_at` in collection info | – | – | yes |
| `min_should` with `min_count: 0` | taken (every point matches) | refused | refused |
| `match.text` on a field without a text index | case-sensitive substring | tokenized | tokenized |
| text index with `min_token_len > max_token_len` | taken | refused | refused |
| sparse vector datatypes | float32, uint8, float16, turbo4 | same | + turbo8, turbo16 |
| creating the same payload index again | a new operation id | a new operation id | no new operation id |
| unknown vector name in an unnamed collection: the name in the error | the last | the last | the first |
| several error texts (aliases, recommend strategies, `null, an array or a map`) | 1.18 wording | 1.19 wording | 1.20 wording |

## Chroma 1.3, 1.4, 1.5 (default 1.5)

| What | 1.3 | 1.4 | 1.5 |
|---|---|---|---|
| array metadata values (`{"tags": ["a", "b"]}`) and `$contains` / `$not_contains` on them | refused | refused | yes |
| `delete` answer | `{}` | `{}` | `{"deleted": n}` |
| metadata error names in upsert / update | `UpdateMetadataValue` | `UpdateMetadataValue` | `MetadataValue` |
| version, heartbeat, identity, pre-flight checks | the same on every version (`/api/v2/version` is `"1.0.0"`) | | |

What the simulator does not do on any version is in [limits.md](limits.md).
