"""The simulators behind a real HTTP server: the same answers as a direct call, the service routes clients call first
(recorded on the real servers), text and JSON bodies, concurrency, and the command line with a state folder."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from vectordb_simulator import chroma, qdrant

ROOT = Path(__file__).resolve().parent.parent
D = "/api/v2/tenants/default_tenant/databases/default_database"


def call(url, method="GET", body=None, raw=None, headers=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json",
                                                                          **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


@pytest.mark.parametrize("version,full", [("1.18", "1.18.3"), ("1.19", "1.19.2"), ("1.20", "1.20.3")])
def test_qdrant_service_routes(version, full):
    with qdrant.Simulator(version=version).start() as server:
        status, kind, body = call(server.url + "/")
        assert status == 200 and kind == "application/json"
        assert json.loads(body)["version"] == full and json.loads(body)["title"] == "qdrant - vector search engine"
        for path, text in (("/healthz", "healthz check passed"), ("/livez", "healthz check passed"),
                           ("/readyz", "all shards are ready")):
            assert call(server.url + path) == (200, "text/plain; charset=utf-8", text.encode())


def test_chroma_service_routes():
    with chroma.Simulator().start() as server:
        u = server.url + "/api/v2"
        assert json.loads(call(u + "/version")[2]) == "1.0.0"
        assert isinstance(json.loads(call(u + "/heartbeat")[2])["nanosecond heartbeat"], int)
        assert json.loads(call(u + "/auth/identity")[2]) == {"user_id": "", "tenant": "default_tenant",
                                                            "databases": ["default_database"]}
        assert json.loads(call(u + "/pre-flight-checks")[2]) == {"max_batch_size": 5461, "supports_base64_encoding": True}
        assert call(u + "/tenants", "POST", {"name": "t1"})[0] == 200
        assert call(u + "/tenants", "POST", {"name": "t1"})[0] == 409
        assert json.loads(call(u + "/tenants/t1")[2]) == {"name": "t1", "resource_name": None}
        assert call(u + "/tenants/nope")[0] == 404
        assert call(server.url + "/api/v1/heartbeat")[0] == 410


def test_answers_over_http_are_the_direct_answers():
    direct, served = qdrant.Simulator(), qdrant.Simulator()
    steps = [("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Euclid"}}),
             ("PUT", "/collections/c/points?wait=true", {"points": [{"id": i, "vector": [i, -i]} for i in range(5)]}),
             ("POST", "/collections/c/points/search", {"vector": [1, 1], "limit": 3}),
             ("POST", "/collections/c/points/search", {"vector": [1], "limit": 3}),
             ("GET", "/collections/missing", None)]
    with served.start() as server:
        for method, path, body in steps:
            status, _, raw = call(server.url + path, method, body)
            want_status, want = direct.request(method, path, body)
            got = json.loads(raw)
            got.pop("time", None)
            want = dict(want)
            want.pop("time", None)
            assert (status, got) == (want_status, want)


def test_bodies_reach_the_simulator_as_sent():
    with chroma.Simulator().start() as server:
        status, _, body = call(server.url + D + "/collections", "POST", raw=b'{"name": 5}')
        assert status == 422 and b"line 1 column" in body              # positions point into the text sent
        assert call(server.url + D + "/collections", "POST", raw=b"not json")[0] == 415
        req = urllib.request.Request(server.url + D + "/collections", method="HEAD")
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.status == 200 and r.read() == b""


def test_a_chunked_body_is_read():
    import http.client
    with chroma.Simulator().start() as server:
        conn = http.client.HTTPConnection(server.host, server.port, timeout=10)
        conn.putrequest("POST", D + "/collections")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        for part in (b'{"name": ', b'"chunky"}'):
            conn.send(f"{len(part):x}\r\n".encode() + part + b"\r\n")
        conn.send(b"0\r\n\r\n")
        r = conn.getresponse()
        assert r.status == 200 and json.loads(r.read())["name"] == "chunky"


def test_concurrent_writers_lose_nothing(tmp_path):
    sim = qdrant.Simulator(path=tmp_path)
    with sim.start() as server:
        call(server.url + "/collections/c", "PUT", {"vectors": {"size": 2, "distance": "Dot"}})

        def writer(base):
            for i in range(25):
                call(server.url + "/collections/c/points", "PUT", {"points": [{"id": base + i, "vector": [1, i]}]})
        threads = [threading.Thread(target=writer, args=(k * 100,)) for k in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert json.loads(call(server.url + "/collections/c/points/count", "POST", {})[2])["result"]["count"] == 150
    sim.close()
    assert qdrant.Simulator(path=tmp_path).request("POST", "/collections/c/points/count", {})[1]["result"]["count"] == 150


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(*args):
    proc = subprocess.Popen([sys.executable, "-m", "vectordb_simulator", "serve", *args], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = proc.stdout.readline()
    assert "simulator on http://" in line, proc.stderr.read()
    return proc, line.split(" on ")[1].split(",")[0].strip()


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM")
def test_the_command_line_serves_and_keeps_its_state(tmp_path):
    port = free_port()
    proc, url = serve("--kind", "chroma", "--version", "1.4", "--port", str(port), "--path", str(tmp_path))
    try:
        status, _, body = call(url + D + "/collections", "POST", {"name": "kept"})
        assert status == 200
        cid = json.loads(body)["id"]
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
    proc, url = serve("--kind", "chroma", "--version", "1.4", "--port", str(port), "--path", str(tmp_path))
    try:
        for _ in range(50):
            try:
                status, _, body = call(url + D + "/collections/kept")
                break
            except urllib.error.URLError:
                time.sleep(0.1)
        assert status == 200 and json.loads(body)["id"] == cid
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)


def test_chroma_15_drops_the_connection_on_an_array_in_collection_metadata():
    """Recorded twice on Chroma 1.5.9: no answer at all, nothing created, the server goes on; 1.4 answers 422."""
    import http.client
    body = {"name": "arr_col", "metadata": {"tags": ["x", "y"]}}
    with chroma.Simulator(version="1.5").start() as server:
        with pytest.raises((http.client.RemoteDisconnected, urllib.error.URLError, ConnectionError)):
            call(server.url + D + "/collections", "POST", body)
        assert json.loads(call(server.url + D + "/collections_count")[2]) == 0
    with chroma.Simulator(version="1.4").start() as server:
        assert call(server.url + D + "/collections", "POST", body)[0] == 422
