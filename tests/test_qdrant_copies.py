"""An answer is a copy: a later write must not change what an earlier request returned."""
from vectordb_simulator.qdrant import Simulator


def test_answers_do_not_change_after_later_writes():
    sim = Simulator()
    sim.request("PUT", "/collections/c", {"vectors": {"size": 2, "distance": "Dot"}})
    sim.request("PUT", "/collections/c/points?wait=true", {"points": [{"id": 1, "vector": [1, 0], "payload": {"a": [1]}}]})
    _, first = sim.request("POST", "/collections/c/points/scroll", {"limit": 1})
    sim.request("POST", "/collections/c/points/payload?wait=true", {"points": [1], "payload": {"b": 2}})
    sim.request("POST", "/collections/c/points/payload/delete?wait=true", {"points": [1], "keys": ["a"]})
    assert first["result"]["points"][0]["payload"] == {"a": [1]}
