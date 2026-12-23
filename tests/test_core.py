"""The engine under both servers, against exact computation: measures, float32 storage, ordering, atomic batches, recall of
the graph index.

Written as stories (mockkit): Given / When / Then."""
import math
import random

import pytest
from mockkit.story import feature

from vectordb_simulator import BadVector, Collection, Space
from vectordb_simulator.core import f32, normalized

pytestmark = feature("The vector engine")


def make(metric="cosine", dim=4, **kw):
    return Collection("c", {"": Space(dim, metric, **kw)})


def ids(hits):
    return [h.point.id for h in hits]


def test_float32_storage(story):
    """A stored number is the float32 a real vector database keeps, not the float64 that was sent."""
    story.given("a collection of two-number vectors")
    c = make("dot", 2)
    with story.when("[0.1, 1/3] is stored"):
        c.upsert([(1, {"": [0.1, 1 / 3]}, None)])
    with story.then("reading it gives the float32 values"):
        stored = list(c.get(1).vectors[""])
        assert stored == [f32(0.1), f32(1 / 3)]
        assert stored[0] != 0.1


def test_cosine_normalises_at_insert_and_scores_by_dot(story):
    """With cosine, vectors are kept at length one, as Qdrant keeps them."""
    story.given("a cosine collection holding [3, 4]")
    c = make("cosine", 2)
    c.upsert([(1, {"": [3.0, 4.0]}, None)])
    with story.when("[1, 0] is searched") as search:
        search.value = c.search([1.0, 0.0], k=1)
    with story.then("the stored vector is [0.6, 0.8] and the score is 0.6"):
        assert list(c.get(1).vectors[""]) == [f32(0.6), f32(0.8)]
        (hit,) = search.value
        assert hit.score == pytest.approx(0.6, rel=1e-6)


def test_cosine_without_normalising_keeps_vector(story):
    """Without normalising, the vector stays as sent and the score is still the cosine, as in Chroma."""
    story.given("a cosine collection that does not normalise, holding [3, 4]")
    c = make("cosine", 2, normalize=False)
    c.upsert([(1, {"": [3.0, 4.0]}, None)])
    with story.when("[2, 0] is searched") as search:
        search.value = c.search([2.0, 0.0], k=1)
    with story.then("the vector is unchanged and the score is 0.6"):
        assert list(c.get(1).vectors[""]) == [3.0, 4.0]
        assert search.value[0].score == pytest.approx(0.6, rel=1e-6)


@pytest.mark.parametrize("metric,expected", [("dot", 11.0), ("euclid", math.sqrt(8)), ("manhattan", 4.0)])
def test_raw_measures(story, metric, expected):
    """Each measure gives its textbook value."""
    story.given(f"a {metric} collection holding [1, 2]")
    c = make(metric, 2)
    c.upsert([(1, {"": [1.0, 2.0]}, None)])
    with story.when("[3, 4] is searched") as search:
        search.value = c.search([3.0, 4.0], k=1)
    with story.then(f"the score is {expected:.4g}"):
        assert search.value[0].score == pytest.approx(expected)


def test_order_best_first_and_ties_in_insertion_order(story):
    """Results are best first; equal scores have one fixed order, so a test does not flicker."""
    story.given("points 5, 3, 9 and 1, where 5 and 9 have the same score")
    c = make("dot", 2)
    c.upsert([(i, {"": v}, None) for i, v in [(5, [1, 0]), (3, [2, 0]), (9, [1, 0]), (1, [0, 1])]])
    with story.when("all are searched, then sorted by id on ties, then only the second and third"):
        plain = ids(c.search([1, 0], k=4))
        by_id = ids(c.search([1, 0], k=4, tie=lambda p: p.id))
        page = ids(c.search([1, 0], k=2, offset=1))
    with story.then("3 is first, and 5 comes before 9 each time"):
        assert plain == [3, 5, 9, 1]
        assert by_id == [3, 5, 9, 1]
        assert page == [5, 9]


def test_distance_metrics_sort_ascending_and_threshold(story):
    """For a distance smaller is better, for a similarity larger; a threshold follows the same direction."""
    story.given("points 0 to 4 on a line, in a euclid and in a dot collection")
    points = [(i, {"": [float(i)]}, None) for i in range(5)]
    c, d = make("euclid", 1), make("dot", 1)
    c.upsert(points)
    d.upsert(points)
    with story.when("both are searched with and without a threshold"):
        nearest, within = ids(c.search([0.0], k=3)), ids(c.search([0.0], k=5, threshold=1.5))
        above = ids(d.search([1.0], k=5, threshold=3))
    with story.then("euclid returns the closest first and drops what is farther than 1.5"):
        assert nearest == [0, 1, 2]
        assert within == [0, 1]
    with story.then("dot returns the largest first and drops what is below 3"):
        assert above == [4, 3]


def test_filter_and_count(story):
    """A filter applies before the limit, so a search returns as many hits as asked for."""
    story.given("ten points, half of them even")
    c = make("dot", 1)
    c.upsert([(i, {"": [float(i)]}, {"even": i % 2 == 0}) for i in range(10)])
    even = lambda p: p.payload["even"]
    with story.when("the best three even points are searched, and points are counted"):
        best = ids(c.search([1.0], k=3, where=even))
        counts = c.count(even), c.count()
    with story.then("they are 8, 6 and 4, and the counts are 5 and 10"):
        assert best == [8, 6, 4]
        assert counts == (5, 10)


def test_a_batch_with_a_bad_vector_stores_nothing(story):
    """A batch is all or nothing: one bad vector and no point is stored."""
    story.given("a collection of two-number vectors")
    c = make("dot", 2)
    with story.when("a batch with one good vector and one of three numbers is stored"):
        with pytest.raises(BadVector) as refused:
            c.upsert([(1, {"": [1, 2]}, None), (2, {"": [1, 2, 3]}, None)])
    with story.then("the error names both sizes"):
        assert (refused.value.expected, refused.value.got) == (2, 3)
    with story.then("the good point was not stored either"):
        assert c.count() == 0


@pytest.mark.parametrize("vectors", [{"": [1, float("nan")]}, {"": [1, float("inf")]}, {"": [1, True]}, {"": [1, "2"]},
                                     {"": "ab"}, {"other": [1, 2]}],
                         ids=["nan", "infinity", "boolean", "text number", "text", "unknown vector name"])
def test_what_is_no_vector_is_refused(story, vectors):
    """Values that cannot be compared are refused when they are written."""
    story.given("a collection of two-number vectors")
    c = make("dot", 2)
    with story.when(f"{vectors} is stored") as write:
        c.upsert([(1, vectors, None)])
    with story.then("it is refused"):
        assert write.raised(BadVector)


def test_upsert_replaces_keeps_position_and_copies_payload(story):
    """Writing a point again replaces it whole; what the caller does to its own payload later has no effect."""
    story.given("points 1 and 2, and a payload the caller changes after storing it")
    c = make("dot", 1)
    payload = {"tags": ["a"]}
    c.upsert([(1, {"": [1.0]}, payload), (2, {"": [1.0]}, None)])
    payload["tags"].append("b")
    kept = c.get(1).payload
    with story.when("point 1 is written again with another payload"):
        c.upsert([(1, {"": [1.0]}, {"x": 1})])
    with story.then("the caller's change was not stored"):
        assert kept == {"tags": ["a"]}
    with story.then("the new payload replaced the old one and the point kept its place"):
        assert c.get(1).payload == {"x": 1}
        assert [p.id for p in c.scan()] == [1, 2]
        assert ids(c.search([1.0], k=2)) == [1, 2]


def test_delete_and_payload_edits(story):
    """Points can be deleted and payloads merged, nested, trimmed and replaced."""
    story.given("points 0, 1 and 2")
    c = make("dot", 1)
    c.upsert([(i, {"": [1.0]}, {"a": i}) for i in range(3)])
    with story.when("0 and an unknown id are deleted, and the payloads of 1 and 2 are edited"):
        deleted = c.delete([0, 7])
        c.set_payload(1, {"b": 2})
        c.set_payload(1, {"c": 3}, key="nested")
        merged = dict(c.get(1).payload)
        c.delete_payload_keys(1, ["a"])
        c.set_payload(2, {"z": 0}, replace=True)
    with story.then("one point was deleted, two are left"):
        assert deleted == 1 and c.count() == 2
    with story.then("each payload edit did what it says"):
        assert merged == {"a": 1, "b": 2, "nested": {"c": 3}}
        assert c.get(1).payload == {"b": 2, "nested": {"c": 3}} and c.get(2).payload == {"z": 0}


def test_normalised_zero_vector_stays_zero(story):
    """A zero vector has no direction: it stays zero and causes no division by zero."""
    story.given("a vector of zeros")
    with story.when("it is normalised") as unit:
        unit.value = normalized([0.0, 0.0])
    with story.then("it is still zeros"):
        assert list(unit.value) == [0.0, 0.0]


def recall(metric, n, dim, *, deletes=0, keep=None, seed=7, queries=40):
    """Share of the ten exact nearest points that the graph index finds, over 40 random queries."""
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
        truth = set(ids(exact.search(q, k=10, where=where)))
        found = set(ids(graph.search(q, k=10, where=where)))
        assert not found & set(gone)
        got += len(truth & found)
        want += len(truth)
    return got / want


@pytest.mark.parametrize("metric,extra", [("cosine", {}), ("euclid", {}), ("dot", {}), ("manhattan", {}),
                                          ("cosine", {"deletes": 200}), ("euclid", {"keep": 3})],
                         ids=["cosine", "euclid", "dot", "manhattan", "after 200 deletes", "with a filter"])
def test_hnsw_recall(story, metric, extra):
    """The graph index finds nearly all of the exact results, also after deletes and with a filter."""
    story.given(f"1000 random points in an exact and in a graph-indexed {metric} collection {extra or ''}".rstrip())
    with story.when("40 random queries ask both for the best ten") as measured:
        measured.value = recall(metric, 1000, 16, **extra)
    with story.then("the graph found at least 95% of them and no deleted point"):
        assert measured.value >= 0.95


def test_hnsw_same_inserts_same_graph(story):
    """The graph index is repeatable: the same writes give the same graph, so a test gives the same result each run."""
    story.given("two empty graph-indexed collections")
    a, b = make("euclid", 3, index="hnsw"), make("euclid", 3, index="hnsw")
    with story.when("the same 200 points are written to both"):
        rng = random.Random(1)
        items = [(i, {"": [rng.random() for _ in range(3)]}, None) for i in range(200)]
        a.upsert(items)
        b.upsert(items)
    with story.then("the links between their points are the same"):
        assert a.spaces[""]._graph.links == b.spaces[""]._graph.links


def test_search_reads_a_fraction_of_the_points(story):
    """The graph index is really used: a search reads far fewer vectors than a full scan."""
    story.given("3000 points in a graph index that counts how many vectors it compares")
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
    with story.when("ten searches run"):
        for _ in range(10):
            graph.search([rng.gauss(0, 1) for _ in range(16)], 10, ef=32)
    with story.then("each compared fewer than half of the points on average"):
        assert calls / 10 < 3000 / 2, calls / 10
