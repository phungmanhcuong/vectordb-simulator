"""The held-out file Gemini wrote for 0.2.0's API keys (2026-12-07): each scenario recorded on a Qdrant 1.20.3 started
with an admin key and a read-only key, and replayed here on the HTTP server started with the same keys; each step
sends the key it names ("admin", "read", "wrong") in the api-key header. Scored once on the frozen 0.2.0: 10 of 30.
The misses left are listed in docs/limits.md.

Written as a story (mockkit): Given / When / Then."""
import json
import urllib.error
import urllib.request
from pathlib import Path

import veclab
from mockkit.story import feature

from vectordb_simulator.qdrant import Simulator

pytestmark = feature("Agreement with real Qdrant")

HERE = Path(__file__).parent / "fixtures/qdrant_keys"
KEYS = {"admin": "sim-admin-key-7f3", "read": "sim-read-key-9c1", "wrong": "not-a-key"}
FLOOR = 0.86


def keyed(base: str):
    def send(method, path, body):
        data, headers = None, {}
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        if send.key:
            headers["api-key"] = KEYS[send.key]
        req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                status, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, raw = e.code, e.read()
        try:
            return status, json.loads(raw) if raw else None
        except ValueError:
            return status, raw.decode(errors="replace")
    send.key = None
    return send


def replay(real, scenarios):
    rows = []
    for r in real:
        with Simulator(version="1.20").start(api_key=KEYS["admin"], read_only_api_key=KEYS["read"]) as server:
            rows.append(veclab.compare(r, veclab.mask(veclab.run(scenarios[r["name"]], keyed(server.url)))))
    return rows


def test_keyed_holdout_agrees_with_real_qdrant(story):
    """Requests with keys end as on a real server that has the same keys."""
    story.given("30 scenarios a real Qdrant 1.20 answered, each request with the admin, the read-only, a wrong or no key")
    scenarios = {s["name"]: s for s in json.loads((HERE / "scenarios.json").read_text())}
    real = json.loads((HERE / "real@1.20.json").read_text())
    with story.when("they are replayed over HTTP on a simulator with the same keys") as rows:
        rows.value = replay(real, scenarios)
    with story.then(f"at least {FLOOR:.0%} of the scenarios agree with the real server"):
        failing = [r["name"] for r in rows.value if not r["agrees"]]
        assert 1 - len(failing) / len(rows.value) >= FLOOR, failing
