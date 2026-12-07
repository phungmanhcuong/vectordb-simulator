"""The simulators behind a real HTTP server, so that qdrant-client, chromadb.HttpClient or any HTTP code can use them.

In a test::

    from vectordb_simulator.qdrant import Simulator
    server = Simulator().start()          # a free port on 127.0.0.1
    client = QdrantClient(url=server.url)
    ...
    server.stop()

From a shell::

    vectordb-simulator serve --kind qdrant --port 6333 [--version 1.20] [--path ./data]
    vectordb-simulator serve --kind chroma --port 8000 [--version 1.5] [--path ./data]

Qdrant's gRPC API is not served (REST only).
"""
from __future__ import annotations

import argparse
import copy
import http.client
import json
import re
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Text(str):
    """An answer sent as text/plain (Qdrant's health checks), not as JSON."""


OPEN = ("/", "/healthz", "/livez", "/readyz")       # answered without a key (recorded on Qdrant 1.20.3)
READS = re.compile(r"^/collections/[^/]+/(points(/(search|query|scroll|count|recommend|discover)(/batch|/groups|/matrix/"
                   r"(pairs|offsets))?)?|facet)$")


def _refusal(keys: dict, method: str, path: str, headers) -> "tuple | None":
    """Qdrant's API keys (QDRANT__SERVICE__API_KEY, READ_ONLY_API_KEY): the answer for a request a key does not
    allow, or None. Recorded on Qdrant 1.20.3, tests/fixtures/qdrant_api_key.json."""
    plain = "/" + "/".join(x for x in path.split("?", 1)[0].split("/") if x)     # as Qdrant's router reads it
    if not keys.get("api_key") or (plain in OPEN and method in ("GET", "HEAD")):
        return None
    given = headers.get("api-key") or None
    auth = headers.get("Authorization") or ""
    if given is None and auth.lower().startswith("bearer "):
        given = auth[7:].strip() or None
    if given is None:
        return 401, Text("Must provide an API key or an Authorization bearer token")
    if given == keys["api_key"]:
        return None
    if given != keys.get("read_only_api_key"):
        return 401, Text("Invalid API key or JWT")
    reading = method in ("GET", "HEAD") or (method == "POST" and READS.match(plain) is not None)   # search, scroll, get
    return None if reading else (403, {"status": {"error": "Forbidden: Global manage access is required"}, "time": 0.0})


def _dry_run(sim, method: str, path: str, body):
    """The answer the request would get, from a throwaway copy of the state (nothing changes)."""
    from .persist import SKIP
    state = getattr(sim, "_state", None)
    if state is None:
        return None
    clone = object.__new__(type(sim))
    clone.__dict__.update(copy.deepcopy(state()))
    for name in SKIP:
        setattr(clone, name, None if name != "calls" else [])
    try:
        return clone._handle("GET" if method == "HEAD" else method, path, body)
    except Exception:  # noqa: BLE001
        return None


def _forbidden_or_error(sim, method: str, path: str, body, refused: tuple) -> tuple:
    """A write with the read-only key (recorded on 1.20.3): point, payload, vector and index writes and alias
    changes answer their own error first (a malformed body, a missing collection, a wrong dimension); collection
    changes answer only a malformed body first; otherwise 403."""
    plain = "/" + "/".join(x for x in path.split("?", 1)[0].split("/") if x)
    parts = plain.strip("/").split("/")
    dry = _dry_run(sim, method, path, body)
    if dry is None:
        return refused
    if 200 <= dry[0] < 300:                      # an empty batch of operations needs no write access (recorded)
        empty = isinstance(body, (dict, str)) and plain.endswith("/points/batch") and \
            not (json.loads(body) if isinstance(body, str) else body).get("operations")
        return dry if empty else refused
    point_write = len(parts) >= 3 and parts[0] == "collections" and parts[2] == "points"
    message = str(((dry[1] or {}).get("status") or {}).get("error", "")) if isinstance(dry[1], dict) else ""
    early = dry[0] == 400 and message.startswith("Format error")
    if early or (point_write and (dry[0] == 404 or message.startswith("Wrong input"))):
        return dry      # a malformed body first; for point writes also a missing collection and a wrong dimension
                        # ("Bad request: ..." checks come after the key, as on 1.20.3)
    return refused


def _handler(sim, keys=None):
    keys = keys or {}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "vectordb-simulator"

        def log_message(self, *args):          # quiet: tests read their own output
            pass

        def _body(self):
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                parts = []
                while True:
                    size = int(self.rfile.readline().strip().split(b";")[0] or b"0", 16)
                    if size == 0:
                        self.rfile.readline()
                        break
                    parts.append(self.rfile.read(size))
                    self.rfile.readline()
                raw = b"".join(parts)
            else:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
            if not raw:
                return None
            try:
                return raw.decode("utf-8")           # the text itself: error messages point into it
            except UnicodeDecodeError:
                return raw

        def _answer(self):
            method = self.command.upper()
            refused = _refusal(keys, method, self.path, self.headers)
            if refused is not None:
                body = self._body()
                if refused[0] == 403:
                    refused = _forbidden_or_error(sim, method, self.path, body, refused)
                status, out = refused
                self._send(method, status, out)
                return
            try:
                status, out = sim.request("GET" if method == "HEAD" else method, self.path, self._body())
            except http.client.RemoteDisconnected:      # the real server drops this request's connection unanswered
                self.close_connection = True
                return
            except Exception as e:  # noqa: BLE001   (a simulator bug must not kill the server)
                status, out = 500, {"error": "InternalError", "message": f"simulator error: {e!r}"}
            self._send(method, status, out)

        def _send(self, method, status, out):
            if isinstance(out, Text):
                data, kind = out.encode(), "text/plain; charset=utf-8"
            else:
                data, kind = json.dumps(out, separators=(",", ":"), ensure_ascii=False).encode(), "application/json"
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if method != "HEAD":
                self.wfile.write(data)

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = _answer

    return Handler


class Server:
    """A simulator served over HTTP on its own thread; ``url`` is where it listens."""

    def __init__(self, sim, host: str = "127.0.0.1", port: int = 0, api_key: "str | None" = None,
                 read_only_api_key: "str | None" = None):
        self.sim = sim
        if api_key == "" or read_only_api_key == "":
            raise ValueError("an API key may not be empty")
        if read_only_api_key and not api_key:
            raise ValueError("read_only_api_key needs api_key, as on Qdrant")
        if api_key and type(sim).__module__.endswith("chroma"):
            raise ValueError("API keys are simulated for Qdrant only")
        keys = {"api_key": api_key, "read_only_api_key": read_only_api_key}
        self.httpd = ThreadingHTTPServer((host, port), _handler(sim, keys))
        self.httpd.daemon_threads = True
        self.host, self.port = host, self.httpd.server_address[1]
        self.url = f"http://{host}:{self.port}"
        self.thread = None

    def start(self) -> "Server":
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="vectordb-simulator", daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)

    def __enter__(self):
        return self.start() if self.thread is None else self

    def __exit__(self, *exc):
        self.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vectordb-simulator", description="Serve a simulated vector database.")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="answer HTTP requests as Qdrant or Chroma would")
    serve.add_argument("--kind", choices=("qdrant", "chroma"), required=True)
    serve.add_argument("--version", help="Qdrant 1.18, 1.19, 1.20; Chroma 1.3, 1.4, 1.5 (default: the newest)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, help="default: 6333 for Qdrant, 8000 for Chroma")
    serve.add_argument("--path", help="a folder that keeps the state across restarts")
    serve.add_argument("--snapshot-every", type=int, default=1000)
    serve.add_argument("--api-key", help="Qdrant: require this key (api-key header or Authorization: Bearer)")
    serve.add_argument("--read-only-api-key", help="Qdrant: a key that may only read")
    args = parser.parse_args(argv)
    if args.kind == "qdrant":
        from .qdrant import Simulator
    else:
        from .chroma import Simulator
    options = {"path": args.path, "snapshot_every": args.snapshot_every}
    if args.version:
        options["version"] = args.version
    sim = Simulator(**options)
    port = args.port if args.port is not None else (6333 if args.kind == "qdrant" else 8000)
    server = Server(sim, args.host, port, api_key=args.api_key, read_only_api_key=args.read_only_api_key)
    print(f"{args.kind} {sim.version} simulator on {server.url}" + (f", state in {args.path}" if args.path else ""),
          flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    server.start()
    try:
        while not stop.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        sim.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
