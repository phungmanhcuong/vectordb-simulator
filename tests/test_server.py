"""The simulators behind a real HTTP server: the same answers as a direct call, the service routes clients call first
(recorded on the real servers), text and JSON bodies, concurrency, and the command line with a state folder.

Written as stories (mockkit): Given / When / Then."""
import http.client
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
from mockkit.story import feature

from vectordb_simulator import chroma, qdrant

pytestmark = feature("The HTTP server")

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
def test_qdrant_service_routes(story, version, full):
    """The first requests a Qdrant client or a health check sends are answered as recorded."""
    story.given(f"a served Qdrant {version} simulator")
    with qdrant.Simulator(version=version).start() as server:
        with story.when("the root page and the health checks are read"):
            status, kind, body = call(server.url + "/")
            health = {path: call(server.url + path) for path in ("/healthz", "/livez", "/readyz")}
    with story.then(f"the root names the release {full}"):
        assert status == 200 and kind == "application/json"
        assert json.loads(body)["version"] == full and json.loads(body)["title"] == "qdrant - vector search engine"
    with story.then("the health checks answer Qdrant's texts"):
        for path, text in (("/healthz", "healthz check passed"), ("/livez", "healthz check passed"),
                           ("/readyz", "all shards are ready")):
            assert health[path] == (200, "text/plain; charset=utf-8", text.encode())


def test_chroma_service_routes(story):
    """The first requests a Chroma client sends are answered as recorded."""
    story.given("a served Chroma simulator")
    with chroma.Simulator().start() as server:
        u = server.url + "/api/v2"
        with story.when("the version, heartbeat, identity, limits and tenants are asked for"):
            version, beat, identity, checks = (json.loads(call(u + p)[2]) for p in (
                "/version", "/heartbeat", "/auth/identity", "/pre-flight-checks"))
            made = [call(u + "/tenants", "POST", {"name": "t1"})[0] for _ in range(2)]
            tenant, nobody = json.loads(call(u + "/tenants/t1")[2]), call(u + "/tenants/nope")[0]
            old = call(server.url + "/api/v1/heartbeat")[0]
    with story.then("they are Chroma's answers"):
        assert version == "1.0.0"
        assert isinstance(beat["nanosecond heartbeat"], int)
        assert identity == {"user_id": "", "tenant": "default_tenant", "databases": ["default_database"]}
        assert checks == {"max_batch_size": 5461, "supports_base64_encoding": True}
    with story.then("a tenant is made once, then refused with 409; an unknown one is 404"):
        assert made == [200, 409]
        assert tenant == {"name": "t1", "resource_name": None}
        assert nobody == 404
    with story.then("the old v1 routes are gone (410)"):
        assert old == 410


def test_answers_over_http_are_the_direct_answers(story):
    """A test may call the simulator directly or over HTTP: the answers are the same."""
    story.given("one simulator called directly and one behind a server")
    direct, served = qdrant.Simulator(), qdrant.Simulator()
    steps = [("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Euclid"}}),
             ("PUT", "/collections/c/points?wait=true", {"points": [{"id": i, "vector": [i, -i]} for i in range(5)]}),
             ("POST", "/collections/c/points/search", {"vector": [1, 1], "limit": 3}),
             ("POST", "/collections/c/points/search", {"vector": [1], "limit": 3}),
             ("GET", "/collections/missing", None)]
    without_time = lambda status, body: (status, {k: v for k, v in body.items() if k != "time"})
    with story.when("both get the same five requests, two of them wrong"):
        with served.start() as server:
            over_http = [call(server.url + path, method, body) for method, path, body in steps]
        in_process = [direct.request(*step) for step in steps]
    with story.then("each pair of answers is the same, apart from the time taken"):
        assert [without_time(s, json.loads(raw)) for s, _, raw in over_http] == [without_time(*a) for a in in_process]


def test_bodies_reach_the_simulator_as_sent(story):
    """Error messages point into the text the client sent, so the text is passed on unchanged."""
    story.given("a served Chroma simulator")
    with chroma.Simulator().start() as server:
        url = server.url + D + "/collections"
        with story.when("a number as name, a body that is no JSON, and a HEAD request are sent"):
            number, text = call(url, "POST", raw=b'{"name": 5}'), call(url, "POST", raw=b"not json")
            head = call(url, "HEAD")
    with story.then("the first is a 422 that names a column, the second a 415"):
        assert number[0] == 422 and b"line 1 column" in number[2]
        assert text[0] == 415
    with story.then("HEAD answers without a body"):
        assert head[0] == 200 and head[2] == b""


def test_a_chunked_body_is_read(story):
    """Clients that send a body in pieces, without its length, work too."""
    story.given("a served Chroma simulator")
    with chroma.Simulator().start() as server:
        with story.when("a new collection is sent in two chunks"):
            conn = http.client.HTTPConnection(server.host, server.port, timeout=10)
            conn.putrequest("POST", D + "/collections")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Transfer-Encoding", "chunked")
            conn.endheaders()
            for part in (b'{"name": ', b'"chunky"}'):
                conn.send(f"{len(part):x}\r\n".encode() + part + b"\r\n")
            conn.send(b"0\r\n\r\n")
            answer = conn.getresponse()
            body = json.loads(answer.read())
            conn.close()
    with story.then("the collection is made with the whole name"):
        assert answer.status == 200 and body["name"] == "chunky"


def test_concurrent_writers_lose_nothing(story, tmp_path):
    """Writes sent at the same time are all kept, in memory and on disk."""
    story.given("a served simulator with a state folder")
    sim = qdrant.Simulator(path=tmp_path)
    count = lambda s: s.request("POST", "/collections/c/points/count", {})[1]["result"]["count"]
    with sim.start() as server:
        call(server.url + "/collections/c", "PUT", {"vectors": {"size": 2, "distance": "Dot"}})

        def writer(base):
            for i in range(25):
                call(server.url + "/collections/c/points", "PUT", {"points": [{"id": base + i, "vector": [1, i]}]})
        with story.when("six threads write 25 points each"):
            threads = [threading.Thread(target=writer, args=(k * 100,)) for k in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
    with story.then("all 150 points are there"):
        assert count(sim) == 150
    with story.then("they are still there after a restart"):
        sim.close()
        assert count(qdrant.Simulator(path=tmp_path)) == 150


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


def stop(proc):
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=10)


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM")
def test_the_command_line_serves_and_keeps_its_state(story, tmp_path):
    """`vectordb-simulator serve --path` can be stopped and started again without losing anything."""
    story.given("a Chroma simulator started from the command line with a state folder, holding one collection")
    args = ("--kind", "chroma", "--version", "1.4", "--port", str(free_port()), "--path", str(tmp_path))
    proc, url = serve(*args)
    try:
        made, _, body = call(url + D + "/collections", "POST", {"name": "kept"})
    finally:
        stop(proc)
    with story.when("it is stopped and started again"):
        proc, url = serve(*args)
        try:
            for _ in range(50):
                try:
                    status, _, again = call(url + D + "/collections/kept")
                    break
                except urllib.error.URLError:
                    time.sleep(0.1)
        finally:
            stop(proc)
    with story.then("the collection is there with the same id"):
        assert made == 200 and status == 200
        assert json.loads(again)["id"] == json.loads(body)["id"]


def test_chroma_15_drops_the_connection_on_an_array_in_collection_metadata(story):
    """Recorded twice on Chroma 1.5.9: no answer at all, nothing created, the server goes on; 1.4 answers 422."""
    story.given("a served Chroma 1.5 and a served Chroma 1.4 simulator")
    body = {"name": "arr_col", "metadata": {"tags": ["x", "y"]}}
    with chroma.Simulator(version="1.5").start() as new, chroma.Simulator(version="1.4").start() as old:
        refused = call(old.url + D + "/collections", "POST", body)[0]
        with story.when("a collection with an array in its metadata is made on 1.5") as make:
            call(new.url + D + "/collections", "POST", body)
        left = json.loads(call(new.url + D + "/collections_count")[2])
    with story.then("the connection is closed without an answer and nothing is made"):
        assert make.raised((http.client.RemoteDisconnected, urllib.error.URLError, ConnectionError))
        assert left == 0
    with story.then("1.4 answered 422"):
        assert refused == 422
