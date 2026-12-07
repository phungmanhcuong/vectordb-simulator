"""The held-out file Gemini wrote for 0.2.0's API keys (2026-12-07): each scenario recorded on a Qdrant 1.20.3 started
with an admin key and a read-only key, and replayed here on the HTTP server started with the same keys; each step
sends the key it names ("admin", "read", "wrong") in the api-key header. Scored once on the frozen 0.2.0: 10 of 30.
The misses left are listed in docs/limits.md."""
import json
import urllib.error
import urllib.request
from pathlib import Path

import veclab

from vectordb_simulator.qdrant import Simulator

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


def test_keyed_holdout_agrees_with_real_qdrant():
    scenarios = {s["name"]: s for s in json.loads((HERE / "scenarios.json").read_text())}
    real = json.loads((HERE / "real@1.20.json").read_text())
    rows = []
    for r in real:
        server = Simulator(version="1.20").start(api_key=KEYS["admin"], read_only_api_key=KEYS["read"])
        try:
            rows.append(veclab.compare(r, veclab.mask(veclab.run(scenarios[r["name"]], keyed(server.url)))))
        finally:
            server.stop()
    failing = [r["name"] for r in rows if not r["agrees"]]
    assert 1 - len(failing) / len(rows) >= FLOOR, failing
