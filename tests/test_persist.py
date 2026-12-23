"""Simulator(path=...): the state survives a restart, a crash in the middle of a write, and a crash between writing the
snapshot and starting the journal again; a reopened simulator answers exactly like one that never stopped.

Written as stories (mockkit): Given / When / Then."""
import json
import os
import pickle
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from mockkit.story import feature

from vectordb_simulator import chroma, persist, qdrant

pytestmark = feature("State that survives a restart")

D = "/api/v2/tenants/default_tenant/databases/default_database"
C = "/collections/c"


def crash(sim):
    """The process dies: nothing is written any more and its lock on the folder goes away (no snapshot)."""
    sim._persist.release()
    sim._persist = None


def masked(answer):
    status, body = answer
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k != "time"}
    return status, body


def create(sim, size=2, distance="Dot"):
    return sim.request("PUT", C, {"vectors": {"size": size, "distance": distance}})


def put(sim, i, vector):
    return sim.request("PUT", C + "/points", {"points": [{"id": i, "vector": vector}]})


def count(sim):
    return sim.request("POST", C + "/points/count", {})[1]["result"]["count"]


def journal_lines(folder):
    return (folder / "journal.jsonl").read_bytes().split(b"\n")[:-1]


def write_lines(folder, lines):
    (folder / "journal.jsonl").write_bytes(b"".join(line + b"\n" for line in lines))


def three_requests(folder):
    """A folder left by a crash after three writes: a collection and two points."""
    sim = qdrant.Simulator(path=folder)
    create(sim)
    put(sim, 1, [1, 2])
    put(sim, 2, [3, 4])
    crash(sim)


def test_qdrant_state_survives_a_restart(story, tmp_path):
    """After a crash, a Qdrant simulator opened on the same folder gives the same answers."""
    story.given("a collection of 29 points, two of them deleted, and its answers to a search, a count and an info request")
    sim = qdrant.Simulator(path=tmp_path)
    create(sim, 3, "Cosine")
    sim.request("PUT", C + "/points", {"points": [
        {"id": i, "vector": [i, 1, -i], "payload": {"tag": "a" if i % 2 else "b"}} for i in range(1, 30)]})
    sim.request("POST", C + "/points/delete", {"points": [3, 4]})
    query = {"vector": [1, 0.5, 0], "limit": 5, "filter": {"must": [{"key": "tag", "match": {"value": "a"}}]},
             "with_payload": True}

    def answers(s):
        return masked(s.request("POST", C + "/points/search", query)), count(s), s.request("GET", C)[1]["result"]
    before = answers(sim)
    with story.when("the process dies without closing it, and the folder is opened again"):
        crash(sim)
        again = qdrant.Simulator(path=tmp_path)
    with story.then("the three answers are the same"):
        assert answers(again) == before


def test_chroma_ids_order_and_results_survive_a_restart(story, tmp_path):
    """After a crash, a Chroma simulator keeps its collections, their ids and their results."""
    story.given("two collections, one with three records, and the answer to a query")
    sim = chroma.Simulator(path=tmp_path)
    _, a = sim.request("POST", D + "/collections", {"name": "first", "configuration": {"hnsw": {"space": "cosine"}}})
    _, b = sim.request("POST", D + "/collections", {"name": "second"})
    sim.request("POST", f"{D}/collections/{a['id']}/add", {"ids": ["x", "y", "z"], "embeddings": [[1, 0], [0, 1], [1, 1]],
                                                          "documents": ["red", "blue", "red blue"]})
    query = {"query_embeddings": [[1, 0.2]], "n_results": 2, "include": ["documents", "distances"]}
    before = sim.request("POST", f"{D}/collections/{a['id']}/query", query)
    with story.when("the process dies, the folder is opened again and a third collection is made"):
        crash(sim)
        again = chroma.Simulator(path=tmp_path)
        after = again.request("POST", f"{D}/collections/{a['id']}/query", query)
        second = again.request("GET", f"{D}/collections/second")[1]
        _, c = again.request("POST", D + "/collections", {"name": "third"})
        listed = again.request("GET", D + "/collections")[1]
    with story.then("the query answers the same and the collections kept their ids"):
        assert after == before
        assert second["id"] == b["id"]
    with story.then("the new collection has its own id, and the list is in the order of the ids, as Chroma's is"):
        assert c["id"] not in (a["id"], b["id"]) and {x["name"] for x in listed} == {"first", "second", "third"}
        assert [x["id"] for x in listed] == sorted(x["id"] for x in listed)


def test_a_line_cut_short_by_a_crash_is_ignored(story, tmp_path):
    """A write the crash cut in half never happened; everything before it is there and new writes work."""
    story.given("a folder with one point, and a second write of which only half a line reached the disk")
    sim = qdrant.Simulator(path=tmp_path)
    create(sim)
    put(sim, 1, [1, 2])
    crash(sim)
    with open(tmp_path / "journal.jsonl", "a") as f:
        f.write('1a2b3c4d {"n": 3, "m": "PUT", "p": "/collections/c/points", "b": {"points": [{"id": 2, "vec')
    with story.when("the folder is opened, the point is written again, and the folder is opened once more"):
        again = qdrant.Simulator(path=tmp_path)
        first = count(again)
        put(again, 2, [3, 4])
        crash(again)
        second = count(qdrant.Simulator(path=tmp_path))
    with story.then("there is one point at first, and two in the end"):
        assert (first, second) == (1, 2)


def test_no_request_is_applied_twice_after_a_crash_between_snapshot_and_journal(story, tmp_path):
    """A crash between writing the snapshot and emptying the journal does not repeat any write."""
    story.given("a snapshot that holds all six writes, next to a journal that still lists them")
    sim = qdrant.Simulator(path=tmp_path, snapshot_every=1000)
    ref = qdrant.Simulator()
    for s in (sim, ref):
        create(s)
        for i in range(5):
            put(s, i, [i, 1])
    journal = (tmp_path / "journal.jsonl").read_text()
    sim.snapshot()
    crash(sim)
    (tmp_path / "journal.jsonl").write_text(journal)
    with story.when("the folder is opened and a point is written") as write:
        write.value = put(qdrant.Simulator(path=tmp_path), 9, [9, 1])[1]
    with story.then("its operation number is the one a simulator without a crash gives"):
        assert write.value["result"]["operation_id"] == put(ref, 9, [9, 1])[1]["result"]["operation_id"]


def test_a_state_opens_only_as_its_own_version(story, tmp_path):
    """A folder written by one version is not read as another, which would answer differently."""
    story.given("a folder written by a Qdrant 1.19 simulator")
    create(qdrant.Simulator(version="1.19", path=tmp_path))
    with story.when("it is opened as 1.20") as opened:
        qdrant.Simulator(version="1.20", path=tmp_path)
    with story.then("it is refused"):
        assert opened.raised(ValueError)


def test_the_snapshot_holds_the_state_and_the_journal_starts_over(story, tmp_path):
    """The journal does not grow for ever: every few writes it is folded into a snapshot."""
    story.given("a Chroma simulator that takes a snapshot every three writes")
    sim = chroma.Simulator(path=tmp_path, snapshot_every=3)
    with story.when("seven collections are made"):
        for i in range(7):
            sim.request("POST", D + "/collections", {"name": f"c{i}"})
    with story.then("the snapshot holds the first six and the journal only the seventh"):
        lines = (tmp_path / "journal.jsonl").read_text().splitlines()
        assert len(lines) == 1 and json.loads(lines[0].split(" ", 1)[1])["n"] == 7
        with open(tmp_path / "snapshot.pickle", "rb") as f:
            head = json.loads(f.readline())
            state = pickle.load(f)
        assert head["last"] == 6 and head["kind"].endswith("chroma.Simulator") and "calls" not in state


def random_request(rng, step):
    kind = rng.random()
    if kind < 0.4:
        return "PUT", C + "/points", {"points": [
            {"id": rng.randrange(60), "vector": [rng.uniform(-1, 1) for _ in range(4)], "payload": {"n": rng.randrange(5)}}
            for _ in range(rng.randrange(1, 4))]}
    if kind < 0.5:
        return "POST", C + "/points/delete", {"points": [rng.randrange(60)]}
    if kind < 0.6:
        return "POST", C + "/points/payload", {"payload": {"m": step}, "points": [rng.randrange(60)]}
    if kind < 0.9:
        where = {"must": [{"key": "n", "match": {"value": 2}}]} if rng.random() < 0.3 else None
        return "POST", C + "/points/search", {"vector": [rng.uniform(-1, 1) for _ in range(4)], "limit": 5,
                                              "with_payload": True, "filter": where}
    return "POST", C + "/points/scroll", {"limit": 100, "with_payload": True}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_reopened_simulator_answers_like_one_that_never_stopped(story, tmp_path, seed):
    """However often it crashes and is reopened, no answer ever differs."""
    story.given("one simulator in memory and one with a folder, with the same empty collection")
    rng = random.Random(seed)
    ref, sim = qdrant.Simulator(), qdrant.Simulator(path=tmp_path, snapshot_every=rng.choice([2, 5, 50]))
    distance = rng.choice(["Cosine", "Euclid"])
    for s in (ref, sim):
        create(s, 4, distance)
    rng = random.Random(seed * 7)
    different = []
    with story.when("both get the same 120 random requests, and the second crashes and is reopened at random moments"):
        for step in range(120):
            call = random_request(rng, step)
            if masked(sim.request(*call)) != masked(ref.request(*call)):
                different.append((step, call[:2]))
            if rng.random() < 0.1:
                crash(sim)
                sim = qdrant.Simulator(path=tmp_path)
    with story.then("all their answers are the same"):
        assert different == []


def test_a_second_simulator_cannot_open_a_folder_in_use(story, tmp_path):
    """Two processes cannot write to the same folder."""
    story.given("a folder that a simulator has open")
    sim = chroma.Simulator(path=tmp_path)
    with story.when("a second simulator opens it") as second:
        chroma.Simulator(path=tmp_path)
    with story.then("it is refused"):
        assert second.raised(RuntimeError)
    with story.then("the folder is free again once the first is closed"):
        sim.close()
        chroma.Simulator(path=tmp_path).close()


def test_a_request_that_raises_after_a_change_is_kept(story, tmp_path, monkeypatch):
    """What a failing request had already changed is still there after a restart."""
    story.given("a simulator that raises after it has stored a point")
    sim = qdrant.Simulator(path=tmp_path)
    create(sim)
    real = qdrant.Simulator._handle

    def flaky(self, method, path, body=None):
        out = real(self, method, path, body)
        if method == "PUT" and path.endswith("/points"):
            raise RuntimeError("after the change")              # every time: the code is deterministic
        return out
    monkeypatch.setattr(qdrant.Simulator, "_handle", flaky)
    with story.when("a point is written") as write:
        put(sim, 1, [1, 2])
    with story.then("the caller sees the error"):
        assert write.raised(RuntimeError)
    with story.then("the point is there after a restart"):
        crash(sim)
        assert count(qdrant.Simulator(path=tmp_path)) == 1


def test_a_missing_snapshot_next_to_a_journal_is_an_error(story, tmp_path):
    """A folder that lost its snapshot is reported, not opened with half of its state."""
    story.given("a folder with three writes whose snapshot was deleted")
    three_requests(tmp_path)
    (tmp_path / "snapshot.pickle").unlink()
    with story.when("it is opened") as opened:
        qdrant.Simulator(path=tmp_path)
    with story.then("it is refused as damaged, and the journal is left as it was"):
        assert opened.raised(persist.CorruptState)
        assert len(journal_lines(tmp_path)) == 3


def test_a_damaged_line_before_the_end_stops_the_opening_and_changes_nothing(story, tmp_path):
    """Damage in the middle of the journal is reported, and the files are left for a repair."""
    story.given("a journal of three writes with a changed byte in the second")
    three_requests(tmp_path)
    lines = journal_lines(tmp_path)
    lines[1] = lines[1][:-3] + b"9]}"                            # the checksum no longer fits
    write_lines(tmp_path, lines)
    before = (tmp_path / "journal.jsonl").read_bytes()
    with story.when("the folder is opened") as opened:
        qdrant.Simulator(path=tmp_path)
    with story.then("it is refused as damaged and the journal is unchanged"):
        assert opened.raised(persist.CorruptState)
        assert (tmp_path / "journal.jsonl").read_bytes() == before
    with story.then("the folder is not locked: cut back to the good line, it opens"):
        write_lines(tmp_path, journal_lines(tmp_path)[:1])
        assert qdrant.Simulator(path=tmp_path).request("GET", C)[0] == 200


@pytest.mark.parametrize("kept", [[0, 2], [0, 1, 1, 2]], ids=["missing", "repeated"])
def test_a_missing_or_repeated_entry_is_an_error(story, tmp_path, kept):
    """A journal with a gap or a repeated write is reported, not replayed."""
    story.given(f"a journal that holds its lines {kept} of 0, 1, 2")
    three_requests(tmp_path)
    lines = journal_lines(tmp_path)
    write_lines(tmp_path, [lines[i] for i in kept])
    with story.when("the folder is opened") as opened:
        qdrant.Simulator(path=tmp_path)
    with story.then("it is refused as damaged"):
        assert opened.raised(persist.CorruptState)


def test_a_replay_that_behaves_otherwise_is_an_error(story, tmp_path, monkeypatch):
    """If a write that worked fails when it is replayed, the state is not silently different."""
    story.given("a folder with three writes, and code that now fails on writing points")
    three_requests(tmp_path)
    real = qdrant.Simulator._handle

    def other(self, method, path, body=None):
        if self._replaying is not None and path.endswith("/points"):
            raise RuntimeError("the code changed")
        return real(self, method, path, body)
    monkeypatch.setattr(qdrant.Simulator, "_handle", other)
    with story.when("the folder is opened") as opened:
        qdrant.Simulator(path=tmp_path)
    with story.then("it is refused as damaged"):
        assert opened.raised(persist.CorruptState)


def test_the_journal_keeps_the_body_as_it_was_sent(story, tmp_path, monkeypatch):
    """The journal holds what was sent, whatever the simulator does to the body while it works."""
    story.given("a simulator that empties each body after reading it")
    real = qdrant.Simulator._handle

    def greedy(self, method, path, body=None):
        out = real(self, method, path, body)
        if isinstance(body, dict):
            body.clear()
        return out
    monkeypatch.setattr(qdrant.Simulator, "_handle", greedy)
    with story.when("a point is written, the process dies and the folder is opened again"):
        sim = qdrant.Simulator(path=tmp_path)
        create(sim)
        put(sim, 1, [1, 2])
        crash(sim)
        monkeypatch.setattr(qdrant.Simulator, "_handle", real)
        again = qdrant.Simulator(path=tmp_path)
    with story.then("the point is there"):
        assert count(again) == 1


def test_bodies_that_are_bytes_come_back_as_bytes_and_other_types_are_refused_first(story, tmp_path):
    """A body is replayed as the type it was sent in; one that cannot be written down is refused before it runs."""
    story.given("a Chroma simulator with a folder, which refused a body of bytes that is no JSON")
    sim = chroma.Simulator(path=tmp_path)
    answer = sim.request("POST", D + "/collections", b"not json")
    with story.when("a body holding a tuple is sent") as write:
        sim.request("POST", D + "/collections", {"name": ("a", "tuple")})
    with story.then("it is refused with a TypeError"):
        assert write.raised(TypeError)
    with story.then("after a restart the bytes get the same answer, and only they are in the journal"):
        crash(sim)
        again = chroma.Simulator(path=tmp_path)
        assert again.request("POST", D + "/collections", b"not json") == answer
        assert [json.loads(x.split(b" ", 1)[1]).get("bt") for x in journal_lines(tmp_path)] == ["bytes", "bytes"]


@pytest.mark.parametrize("wrong", [lambda path: qdrant.Simulator(version="1.18", path=path), lambda path: chroma.Simulator(path=path)],
                         ids=["another version", "another database"])
def test_a_failed_opening_lets_the_folder_go_and_keeps_the_journal(story, tmp_path, wrong):
    """Opening a folder with the wrong simulator does no harm to it."""
    story.given("a folder with three writes of a Qdrant 1.20 simulator")
    three_requests(tmp_path)
    before = (tmp_path / "journal.jsonl").read_bytes()
    with story.when("the wrong simulator opens it") as opened:
        wrong(tmp_path)
    with story.then("it is refused and the journal is unchanged"):
        assert opened.raised(ValueError)
        assert (tmp_path / "journal.jsonl").read_bytes() == before
    with story.then("the right simulator still opens it"):
        qdrant.Simulator(path=tmp_path).close()


WRITER = """
import sys
from vectordb_simulator import qdrant
sim = qdrant.Simulator(path=sys.argv[1], snapshot_every=7)
sim.request('PUT', '/collections/c', {'vectors': {'size': 8, 'distance': 'Dot'}})
i = 0
while True:
    sim.request('PUT', '/collections/c/points', {'points': [{'id': i, 'vector': [i] * 8}]})
    print(i, flush=True)
    i += 1
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs a POSIX process to kill")
@pytest.mark.parametrize("delay", [0.05, 0.15, 0.4])
def test_a_process_killed_mid_write_loses_no_acknowledged_write(story, tmp_path, delay):
    """After a real kill, every write that was answered is there, and at most the one being written besides."""
    story.given("a process that writes points one by one and prints each one that was answered")
    child = subprocess.Popen([sys.executable, "-c", WRITER, str(tmp_path)], stdout=subprocess.PIPE, text=True,
                             cwd=str(Path(__file__).resolve().parent.parent))
    first = child.stdout.readline()
    with story.when(f"it is killed {delay} s after its first write, and the folder is opened"):
        time.sleep(delay)
        os.kill(child.pid, signal.SIGKILL)
        child.wait()
        acknowledged = [int(x) for x in (first + child.stdout.read()).split()]
        found = count(qdrant.Simulator(path=tmp_path))
    with story.then("all answered points are there, and at most one more"):
        assert len(acknowledged) <= found <= len(acknowledged) + 1
        assert found > 0
