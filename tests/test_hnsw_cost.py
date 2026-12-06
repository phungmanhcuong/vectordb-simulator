"""The graph is used: a search reads far fewer vectors than a full scan."""
import random

from vectordb_simulator import Collection, Space


def test_search_reads_a_fraction_of_the_points():
    rng = random.Random(3)
    c = Collection("c", {"": Space(16, "euclid", index="hnsw", ef=32)})
    c.upsert([(i, {"": [rng.gauss(0, 1) for _ in range(16)]}, None) for i in range(3000)])
    graph = c.spaces[""]._graph
    calls = 0
    real = graph.distance

    def counting(a, b):
        nonlocal calls
        calls += 1
        return real(a, b)

    graph.distance = counting
    for _ in range(10):
        graph.search([rng.gauss(0, 1) for _ in range(16)], 10, ef=32)
    assert calls / 10 < 3000 / 2, calls / 10
