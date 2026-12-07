# FAQ

## Are scores the same as real Qdrant / Chroma?

For the recorded cases, to the last float32 digit; the comparison is in [versions](versions.md). Ties in score come
back in a random order on the real servers; the simulator gives one order.

## Does qdrant-client's gRPC mode work?

No: REST only (`prefer_grpc=False`, the default).

## Can several processes share one simulator?

Serve it (`vectordb-simulator serve`) and point them at its URL. A folder given with `path=` may be used by one
process at a time.

## Is it thread-safe?

The HTTP server answers on several threads; the simulator underneath is not designed for concurrent writes to one
collection. Tests that write from several threads at once should not expect real Qdrant's ordering.

## Which versions?

Qdrant 1.18, 1.19, 1.20 and Chroma 1.3, 1.4, 1.5 (`version=` on each `Simulator`), the newest by default.

## Does it enforce API keys?

Qdrant's, when you start the server with `api_key=` (and `read_only_api_key=`), as recorded on Qdrant 1.20.3.
