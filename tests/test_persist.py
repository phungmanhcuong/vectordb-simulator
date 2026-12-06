"""Simulator(path=...): the state survives a restart, a crash in the middle of a write, and a crash between writing the
snapshot and starting the journal again; a reopened simulator answers exactly like one that never stopped."""
import json
import pickle
import random

import pytest

from vectordb_simulator import chroma, persist, qdrant

D = "/api/v2/tenants/default_tenant/databases/default_database"


def crash(sim):
    """The process dies: nothing is written any more and its lock on the folder goes away (no snapshot)."""
    sim._persist.release()
    sim._persist = None


def masked(answer):
    status, body = answer
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k != "time"}
    return status, body


def test_qdrant_state_survives_a_restart(tmp_path):
    sim = qdrant.Simulator(path=tmp_path)
    sim.request("PUT", "/collections/docs", {"vectors": {"size": 3, "distance": "Cosine"}})
    sim.request("PUT", "/collections/docs/points", {"points": [
        {"id": i, "vector": [i, 1, -i], "payload": {"tag": "a" if i % 2 else "b"}} for i in range(1, 30)]})
    sim.request("POST", "/collections/docs/points/delete", {"points": [3, 4]})
    query = {"vector": [1, 0.5, 0], "limit": 5, "filter": {"must": [{"key": "tag", "match": {"value": "a"}}]},
             "with_payload": True}
    before = masked(sim.request("POST", "/collections/docs/points/search", query))
    count = sim.request("POST", "/collections/docs/points/count", {})
    info = sim.request("GET", "/collections/docs")[1]["result"]
    crash(sim)                                                # no close(): as after a crash
    again = qdrant.Simulator(path=tmp_path)
    assert masked(again.request("POST", "/collections/docs/points/search", query)) == before
    assert again.request("POST", "/collections/docs/points/count", {})[1]["result"] == count[1]["result"]
    assert again.request("GET", "/collections/docs")[1]["result"] == info


def test_chroma_ids_order_and_results_survive_a_restart(tmp_path):
    sim = chroma.Simulator(path=tmp_path)
    _, a = sim.request("POST", D + "/collections", {"name": "first", "configuration": {"hnsw": {"space": "cosine"}}})
    _, b = sim.request("POST", D + "/collections", {"name": "second"})
    sim.request("POST", f"{D}/collections/{a['id']}/add", {"ids": ["x", "y", "z"], "embeddings": [[1, 0], [0, 1], [1, 1]],
                                                          "documents": ["red", "blue", "red blue"]})
    query = {"query_embeddings": [[1, 0.2]], "n_results": 2, "include": ["documents", "distances"]}
    before = sim.request("POST", f"{D}/collections/{a['id']}/query", query)
    crash(sim)
    again = chroma.Simulator(path=tmp_path)
    assert again.request("POST", f"{D}/collections/{a['id']}/query", query) == before
    assert again.request("GET", f"{D}/collections/second")[1]["id"] == b["id"]
    _, c = again.request("POST", D + "/collections", {"name": "third"})        # made after the restart
    listed = again.request("GET", D + "/collections")[1]
    assert [x["id"] for x in listed] == sorted(x["id"] for x in listed)        # Chroma lists by id
    assert c["id"] not in (a["id"], b["id"]) and {x["name"] for x in listed} == {"first", "second", "third"}


def test_a_line_cut_short_by_a_crash_is_ignored(tmp_path):
    sim = qdrant.Simulator(path=tmp_path)
    sim.request("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Dot"}})
    sim.request("PUT", "/collections/c/points", {"points": [{"id": 1, "vector": [1, 2]}]})
    crash(sim)
    with open(tmp_path / "journal.jsonl", "a") as f:
        f.write('1a2b3c4d {"n": 3, "m": "PUT", "p": "/collections/c/points", "b": {"points": [{"id": 2, "vec')
    again = qdrant.Simulator(path=tmp_path)
    assert again.request("POST", "/collections/c/points/count", {})[1]["result"]["count"] == 1
    again.request("PUT", "/collections/c/points", {"points": [{"id": 2, "vector": [3, 4]}]})
    crash(again)
    third = qdrant.Simulator(path=tmp_path)                      # the torn line is gone, the new one is there
    assert third.request("POST", "/collections/c/points/count", {})[1]["result"]["count"] == 2


def test_no_request_is_applied_twice_after_a_crash_between_snapshot_and_journal(tmp_path):
    sim = qdrant.Simulator(path=tmp_path, snapshot_every=1000)
    sim.request("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Dot"}})
    for i in range(5):
        sim.request("PUT", "/collections/c/points", {"points": [{"id": i, "vector": [i, 1]}]})
    journal = (tmp_path / "journal.jsonl").read_text()
    sim.snapshot()                                                # the snapshot now holds all six requests ...
    crash(sim)
    (tmp_path / "journal.jsonl").write_text(journal)              # ... and the crash left the old journal behind
    again = qdrant.Simulator(path=tmp_path)
    nxt = again.request("PUT", "/collections/c/points", {"points": [{"id": 9, "vector": [9, 1]}]})[1]
    ref = qdrant.Simulator()
    ref.request("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Dot"}})
    for i in range(5):
        ref.request("PUT", "/collections/c/points", {"points": [{"id": i, "vector": [i, 1]}]})
    assert nxt["result"]["operation_id"] == ref.request("PUT", "/collections/c/points", {
        "points": [{"id": 9, "vector": [9, 1]}]})[1]["result"]["operation_id"]


def test_a_state_opens_only_as_its_own_version(tmp_path):
    qdrant.Simulator(version="1.19", path=tmp_path).request("PUT", "/collections/c",
                                                            {"vectors": {"size": 2, "distance": "Dot"}})
    with pytest.raises(ValueError):
        qdrant.Simulator(version="1.20", path=tmp_path)


def test_the_snapshot_holds_the_state_and_the_journal_starts_over(tmp_path):
    sim = chroma.Simulator(path=tmp_path, snapshot_every=3)
    for i in range(7):
        sim.request("POST", D + "/collections", {"name": f"c{i}"})
    lines = (tmp_path / "journal.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0].split(" ", 1)[1])["n"] == 7
    with open(tmp_path / "snapshot.pickle", "rb") as f:
        head = json.loads(f.readline())
        state = pickle.load(f)
    assert head["last"] == 6 and head["kind"].endswith("chroma.Simulator") and "calls" not in state


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_reopened_simulator_answers_like_one_that_never_stopped(tmp_path, seed):
    """Random requests, the same on a simulator in memory and on one that is reopened from its folder at random."""
    rng = random.Random(seed)
    ref, sim = qdrant.Simulator(), qdrant.Simulator(path=tmp_path, snapshot_every=rng.choice([2, 5, 50]))
    distance = rng.choice(["Cosine", "Euclid"])
    for s in (ref, sim):
        s.request("PUT", "/collections/c", {"vectors": {"size": 4, "distance": distance}})
    rng = random.Random(seed * 7)
    for step in range(120):
        kind = rng.random()
        if kind < 0.4:
            body = {"points": [{"id": rng.randrange(60), "vector": [rng.uniform(-1, 1) for _ in range(4)],
                                "payload": {"n": rng.randrange(5)}} for _ in range(rng.randrange(1, 4))]}
            call = ("PUT", "/collections/c/points", body)
        elif kind < 0.5:
            call = ("POST", "/collections/c/points/delete", {"points": [rng.randrange(60)]})
        elif kind < 0.6:
            call = ("POST", "/collections/c/points/payload", {"payload": {"m": step}, "points": [rng.randrange(60)]})
        elif kind < 0.9:
            call = ("POST", "/collections/c/points/search", {"vector": [rng.uniform(-1, 1) for _ in range(4)],
                                                              "limit": 5, "with_payload": True,
                                                              "filter": {"must": [{"key": "n", "match": {"value": 2}}]}
                                                              if rng.random() < 0.3 else None})
        else:
            call = ("POST", "/collections/c/points/scroll", {"limit": 100, "with_payload": True})
        assert masked(sim.request(*call)) == masked(ref.request(*call)), f"step {step}: {call[:2]}"
        if rng.random() < 0.1:
            crash(sim)
            sim = qdrant.Simulator(path=tmp_path)


def test_a_second_simulator_cannot_open_a_folder_in_use(tmp_path):
    sim = chroma.Simulator(path=tmp_path)
    with pytest.raises(RuntimeError):
        chroma.Simulator(path=tmp_path)
    sim.close()
    chroma.Simulator(path=tmp_path).close()                      # free again after close()


def test_a_request_that_raises_after_a_change_is_kept(tmp_path, monkeypatch):
    sim = qdrant.Simulator(path=tmp_path)
    sim.request("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Dot"}})
    real = qdrant.Simulator._handle

    def flaky(self, method, path, body=None):
        out = real(self, method, path, body)
        if method == "PUT" and path.endswith("/points"):
            raise RuntimeError("after the change")              # every time: the code is deterministic
        return out
    monkeypatch.setattr(qdrant.Simulator, "_handle", flaky)
    with pytest.raises(RuntimeError):
        sim.request("PUT", "/collections/c/points", {"points": [{"id": 1, "vector": [1, 2]}]})
    crash(sim)
    again = qdrant.Simulator(path=tmp_path)                       # replay raises the same way: accepted
    assert again.request("POST", "/collections/c/points/count", {})[1]["result"]["count"] == 1


def journal_lines(folder):
    return (folder / "journal.jsonl").read_bytes().split(b"\n")[:-1]


def write_lines(folder, lines):
    (folder / "journal.jsonl").write_bytes(b"".join(line + b"\n" for line in lines))


def three_requests(folder):
    sim = qdrant.Simulator(path=folder)
    sim.request("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Dot"}})
    sim.request("PUT", "/collections/c/points", {"points": [{"id": 1, "vector": [1, 2]}]})
    sim.request("PUT", "/collections/c/points", {"points": [{"id": 2, "vector": [3, 4]}]})
    crash(sim)


def test_a_missing_snapshot_next_to_a_journal_is_an_error(tmp_path):
    three_requests(tmp_path)
    (tmp_path / "snapshot.pickle").unlink()
    with pytest.raises(persist.CorruptState):
        qdrant.Simulator(path=tmp_path)
    assert len(journal_lines(tmp_path)) == 3                     # nothing was thrown away


def test_a_damaged_line_before_the_end_stops_the_opening_and_changes_nothing(tmp_path):
    three_requests(tmp_path)
    lines = journal_lines(tmp_path)
    lines[1] = lines[1][:-3] + b"9]}"                            # a changed byte: the checksum no longer fits
    write_lines(tmp_path, lines)
    before = (tmp_path / "journal.jsonl").read_bytes()
    with pytest.raises(persist.CorruptState):
        qdrant.Simulator(path=tmp_path)
    assert (tmp_path / "journal.jsonl").read_bytes() == before
    qdrant.Simulator(path=tmp_path / "other").close()           # and the lock of the folder was let go:
    lines = journal_lines(tmp_path)
    write_lines(tmp_path, lines[:1])
    assert qdrant.Simulator(path=tmp_path).request("GET", "/collections/c")[0] == 200


def test_a_missing_or_repeated_entry_is_an_error(tmp_path):
    three_requests(tmp_path)
    lines = journal_lines(tmp_path)
    write_lines(tmp_path, [lines[0], lines[2]])
    with pytest.raises(persist.CorruptState):
        qdrant.Simulator(path=tmp_path)
    write_lines(tmp_path, [lines[0], lines[1], lines[1], lines[2]])
    with pytest.raises(persist.CorruptState):
        qdrant.Simulator(path=tmp_path)


def test_a_replay_that_behaves_otherwise_is_an_error(tmp_path, monkeypatch):
    three_requests(tmp_path)
    real = qdrant.Simulator._handle

    def other(self, method, path, body=None):
        if self._replaying is not None and path.endswith("/points"):
            raise RuntimeError("the code changed")
        return real(self, method, path, body)
    monkeypatch.setattr(qdrant.Simulator, "_handle", other)
    with pytest.raises(persist.CorruptState):
        qdrant.Simulator(path=tmp_path)


def test_the_journal_keeps_the_body_as_it_was_sent(tmp_path, monkeypatch):
    real = qdrant.Simulator._handle

    def greedy(self, method, path, body=None):
        out = real(self, method, path, body)
        if isinstance(body, dict):
            body.clear()                                         # a handler that empties what it read
        return out
    monkeypatch.setattr(qdrant.Simulator, "_handle", greedy)
    sim = qdrant.Simulator(path=tmp_path)
    sim.request("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Dot"}})
    sim.request("PUT", "/collections/c/points", {"points": [{"id": 1, "vector": [1, 2]}]})
    crash(sim)
    monkeypatch.setattr(qdrant.Simulator, "_handle", real)
    again = qdrant.Simulator(path=tmp_path)
    assert again.request("POST", "/collections/c/points/count", {})[1]["result"]["count"] == 1


def test_bodies_that_are_bytes_come_back_as_bytes_and_other_types_are_refused_first(tmp_path):
    sim = chroma.Simulator(path=tmp_path)
    answer = sim.request("POST", D + "/collections", b"not json")
    with pytest.raises(TypeError):
        sim.request("POST", D + "/collections", {"name": ("a", "tuple")})
    crash(sim)
    again = chroma.Simulator(path=tmp_path)
    assert again.request("POST", D + "/collections", b"not json") == answer
    assert [json.loads(x.split(b" ", 1)[1]).get("bt") for x in journal_lines(tmp_path)] == ["bytes", "bytes"]


def test_a_failed_opening_lets_the_folder_go_and_keeps_the_journal(tmp_path):
    three_requests(tmp_path)
    before = (tmp_path / "journal.jsonl").read_bytes()
    with pytest.raises(ValueError):
        qdrant.Simulator(version="1.18", path=tmp_path)
    with pytest.raises(ValueError):
        chroma.Simulator(path=tmp_path)
    assert (tmp_path / "journal.jsonl").read_bytes() == before
    qdrant.Simulator(path=tmp_path).close()


@pytest.mark.skipif(not hasattr(__import__("os"), "fork"), reason="needs a POSIX process to kill")
@pytest.mark.parametrize("delay", [0.05, 0.15, 0.4])
def test_a_process_killed_mid_write_loses_no_acknowledged_write(tmp_path, delay):
    """A real crash: a child writes points one by one and prints each answer it got; it is killed (SIGKILL) at some
    moment. Reopened, the folder holds every acknowledged point, and at most the one being written."""
    import os
    import signal
    import subprocess
    import sys
    import time
    child = subprocess.Popen([sys.executable, "-c", (
        "import sys\n"
        "from vectordb_simulator import qdrant\n"
        f"sim = qdrant.Simulator(path={str(tmp_path)!r}, snapshot_every=7)\n"
        "sim.request('PUT', '/collections/c', {'vectors': {'size': 8, 'distance': 'Dot'}})\n"
        "i = 0\n"
        "while True:\n"
        "    sim.request('PUT', '/collections/c/points', {'points': [{'id': i, 'vector': [i] * 8}]})\n"
        "    print(i, flush=True)\n"
        "    i += 1\n")], stdout=subprocess.PIPE, text=True,
        cwd=str(__import__("pathlib").Path(__file__).resolve().parent.parent))
    first = child.stdout.readline()                               # it runs: now it is killed at some moment
    time.sleep(delay)
    os.kill(child.pid, signal.SIGKILL)
    child.wait()
    acknowledged = [int(x) for x in (first + child.stdout.read()).split()]
    again = qdrant.Simulator(path=tmp_path)
    count = again.request("POST", "/collections/c/points/count", {})[1]["result"]["count"]
    assert len(acknowledged) <= count <= len(acknowledged) + 1
    assert count > 0
