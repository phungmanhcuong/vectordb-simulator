"""The core against exact computation: metrics, float32 storage, ordering, atomic batches, HNSW recall."""
import math
import random

import pytest

from vectordb_simulator import BadVector, Collection, Space
from vectordb_simulator.core import f32, normalized


def make(metric="cosine", dim=4, **kw):
    return Collection("c", {"": Space(dim, metric, **kw)})


def test_float32_storage():
    c = make("dot", 2)
    c.upsert([(1, {"": [0.1, 1 / 3]}, None)])
    stored = list(c.get(1).vectors[""])
    assert stored == [f32(0.1), f32(1 / 3)]
    assert stored[0] != 0.1


def test_cosine_normalises_at_insert_and_scores_by_dot():
    c = make("cosine", 2)
    c.upsert([(1, {"": [3.0, 4.0]}, None)])
    assert list(c.get(1).vectors[""]) == [f32(0.6), f32(0.8)]
    (hit,) = c.search([1.0, 0.0], k=1)
    assert hit.score == pytest.approx(0.6, rel=1e-6)


def test_cosine_without_normalising_keeps_vector():
    c = make("cosine", 2, normalize=False)
    c.upsert([(1, {"": [3.0, 4.0]}, None)])
    assert list(c.get(1).vectors[""]) == [3.0, 4.0]
    assert c.search([2.0, 0.0], k=1)[0].score == pytest.approx(0.6, rel=1e-6)


@pytest.mark.parametrize("metric,expected", [("dot", 11.0), ("euclid", math.sqrt(8)), ("manhattan", 4.0)])
def test_raw_measures(metric, expected):
    c = make(metric, 2)
    c.upsert([(1, {"": [1.0, 2.0]}, None)])
    assert c.search([3.0, 4.0], k=1)[0].score == pytest.approx(expected)


def test_order_best_first_and_ties_in_insertion_order():
    c = make("dot", 2)
    c.upsert([(i, {"": v}, None) for i, v in [(5, [1, 0]), (3, [2, 0]), (9, [1, 0]), (1, [0, 1])]])
    assert [h.point.id for h in c.search([1, 0], k=4)] == [3, 5, 9, 1]
    assert [h.point.id for h in c.search([1, 0], k=4, tie=lambda p: p.id)] == [3, 5, 9, 1]
    assert [h.point.id for h in c.search([1, 0], k=2, offset=1)] == [5, 9]


def test_distance_metrics_sort_ascending_and_threshold():
    c = make("euclid", 1)
    c.upsert([(i, {"": [float(i)]}, None) for i in range(5)])
    assert [h.point.id for h in c.search([0.0], k=3)] == [0, 1, 2]
    assert [h.point.id for h in c.search([0.0], k=5, threshold=1.5)] == [0, 1]
    d = make("dot", 1)
    d.upsert([(i, {"": [float(i)]}, None) for i in range(5)])
    assert [h.point.id for h in d.search([1.0], k=5, threshold=3)] == [4, 3]


def test_filter_and_count():
    c = make("dot", 1)
    c.upsert([(i, {"": [float(i)]}, {"even": i % 2 == 0}) for i in range(10)])
    even = lambda p: p.payload["even"]  # noqa: E731
    assert [h.point.id for h in c.search([1.0], k=3, where=even)] == [8, 6, 4]
    assert c.count(even) == 5 and c.count() == 10


def test_bad_vectors_and_atomic_batch():
    c = make("dot", 2)
    with pytest.raises(BadVector) as e:
        c.upsert([(1, {"": [1, 2]}, None), (2, {"": [1, 2, 3]}, None)])
    assert (e.value.expected, e.value.got) == (2, 3)
    assert c.count() == 0
    for bad in ([1, float("nan")], [1, float("inf")], [1, True], [1, "2"], "ab"):
        with pytest.raises(BadVector):
            c.upsert([(1, {"": bad}, None)])
    with pytest.raises(BadVector):
        c.upsert([(1, {"other": [1, 2]}, None)])


def test_upsert_replaces_keeps_position_and_copies_payload():
    c = make("dot", 1)
    payload = {"tags": ["a"]}
    c.upsert([(1, {"": [1.0]}, payload), (2, {"": [1.0]}, None)])
    payload["tags"].append("b")
    assert c.get(1).payload == {"tags": ["a"]}
    c.upsert([(1, {"": [1.0]}, {"x": 1})])
    assert c.get(1).payload == {"x": 1}
    assert [p.id for p in c.scan()] == [1, 2]
    assert [h.point.id for h in c.search([1.0], k=2)] == [1, 2]


def test_delete_and_payload_edits():
    c = make("dot", 1)
    c.upsert([(i, {"": [1.0]}, {"a": i}) for i in range(3)])
    assert c.delete([0, 7]) == 1 and c.count() == 2
    c.set_payload(1, {"b": 2})
    c.set_payload(1, {"c": 3}, key="nested")
    assert c.get(1).payload == {"a": 1, "b": 2, "nested": {"c": 3}}
    c.delete_payload_keys(1, ["a"])
    c.set_payload(2, {"z": 0}, replace=True)
    assert c.get(1).payload == {"b": 2, "nested": {"c": 3}} and c.get(2).payload == {"z": 0}


def test_normalised_zero_vector_stays_zero():
    assert list(normalized([0.0, 0.0])) == [0.0, 0.0]


def _recall(metric, n, dim, *, deletes=0, keep=None, seed=7, queries=40):
    rng = random.Random(seed)
    data = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
    exact = make(metric, dim)
    graph = make(metric, dim, index="hnsw")
    items = [(i, {"": v}, {"g": i % 10}) for i, v in enumerate(data)]
    exact.upsert(items)
    graph.upsert(items)
    gone = rng.sample(range(n), deletes)
    exact.delete(gone)
    graph.delete(gone)
    where = (lambda p: p.payload["g"] == keep) if keep is not None else None
    got = want = 0
    for _ in range(queries):
        q = [rng.gauss(0, 1) for _ in range(dim)]
        truth = {h.point.id for h in exact.search(q, k=10, where=where)}
        found = {h.point.id for h in graph.search(q, k=10, where=where)}
        assert not found & set(gone)
        got += len(truth & found)
        want += len(truth)
    return got / want


@pytest.mark.parametrize("metric", ["cosine", "euclid", "dot", "manhattan"])
def test_hnsw_recall(metric):
    assert _recall(metric, 1000, 16) >= 0.95


def test_hnsw_recall_with_deletes_and_filter():
    assert _recall("cosine", 1000, 16, deletes=200) >= 0.95
    assert _recall("euclid", 1000, 16, keep=3) >= 0.95


def test_hnsw_same_inserts_same_graph():
    a, b = make("euclid", 3, index="hnsw"), make("euclid", 3, index="hnsw")
    rng = random.Random(1)
    items = [(i, {"": [rng.random() for _ in range(3)]}, None) for i in range(200)]
    a.upsert(items)
    b.upsert(items)
    assert a.spaces[""]._graph.links == b.spaces[""]._graph.links
