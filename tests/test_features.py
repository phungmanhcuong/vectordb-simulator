"""What 0.3.0 added or corrected, as code meets it.

Written as stories (mockkit): Given / When / Then. These stories also pass against a real Qdrant 1.20.3 and
1.18.3 and a real Chroma 1.5.9, except for the seed of the random sample, which only the simulator has."""
import pytest
from mockkit.story import feature

from vectordb_simulator import chroma, qdrant

pytestmark = feature("Queries, payloads and errors")

D = "/api/v2/tenants/default_tenant/databases/default_database"
SHOP = [{"id": 1, "vector": [1, 0, 0], "payload": {"price": 5, "items": [{"k": "a"}, {"k": "b"}]}},
        {"id": 2, "vector": [0, 1, 0], "payload": {"price": 7.5}},
        {"id": 3, "vector": [0, 0, 1], "payload": {"price": 9}}]


def shop(distance="Cosine", version="1.20"):
    """A simulator with the collection "shop" of three points."""
    sim = qdrant.Simulator(version=version)
    sim.request("PUT", "/collections/shop", {"vectors": {"size": 3, "distance": distance}})
    assert sim.request("PUT", "/collections/shop/points?wait=true", {"points": SHOP})[0] == 200
    return sim


def query(sim, **body):
    status, answer = sim.request("POST", "/collections/shop/points/query", body)
    return answer["result"]["points"] if status == 200 else (status, answer["status"]["error"])


def test_a_random_sample(story):
    """`sample: random` returns matching points in random order; a seed makes the order repeatable in a test."""
    story.given("three points")
    sim = shop()
    with story.when("a random sample of ten is taken twice with the same seed, and once with a filter"):
        samples = []
        for _ in range(2):
            sim.random.seed(4)
            samples.append(query(sim, query={"sample": "random"}, limit=10))
        cheap = query(sim, query={"sample": "random"}, filter={"must": [{"key": "price", "range": {"lt": 6}}]})
    with story.then("every point comes once, with score 1, and the two samples are the same"):
        assert sorted(p["id"] for p in samples[0]) == [1, 2, 3]
        assert {p["score"] for p in samples[0]} == {1.0}
        assert samples[0] == samples[1]
    with story.then("only the matching point passes the filter"):
        assert [p["id"] for p in cheap] == [1]


def test_relevance_feedback(story):
    """`relevance_feedback` moves a search towards the results a user liked and away from the others."""
    story.given("three points, searched with a vector between the first two")
    sim = shop("Dot")
    naive = {"naive": {"a": 1, "b": 1, "c": 1}}
    with story.when("point 3 is rated 0.9 and point 1 is rated 0.4") as found:
        found.value = query(sim, query={"relevance_feedback": {
            "target": [1, 1, 0], "feedback": [{"example": 3, "score": 0.9}, {"example": 1, "score": 0.4}], "strategy": naive}})
    with story.then("the rated points are left out and the rest is scored"):
        assert found.value == [{"id": 2, "version": 1, "score": 1.0}]
    with story.then("a request without any rating is refused as Qdrant refuses it"):
        status, error = query(sim, query={"relevance_feedback": {"target": 1, "feedback": [], "strategy": naive}})
        assert status == 422 and "feedback elements must be non-empty" in error


def test_the_larger_and_the_smaller_of_two_scores(story):
    """A formula can use `max` and `min` from Qdrant 1.19 on."""
    story.given("a search whose scores are 1, 0 and 0, on Qdrant 1.20 and on 1.18")
    ask = {"prefetch": {"query": [1, 0, 0]}, "query": {"formula": {"max": ["$score", 0.5]}}}
    with story.when("the formula max(score, 0.5) is applied"):
        new, old = query(shop(), **ask), query(shop(version="1.18"), **ask)
    with story.then("no score is below 0.5"):
        assert [p["score"] for p in new] == [1.0, 0.5, 0.5]
    with story.then("1.18 does not know it and answers 400"):
        assert old[0] == 400


def test_two_rows_of_whole_numbers_are_read_as_a_sparse_vector(story):
    """A trap of the real query API: [[1, 2], [3, 4]] is not two vectors but indices and values."""
    story.given("a collection of ordinary vectors")
    sim = shop()
    with story.when("the query is [[1, 0, 2], [0, 1, 0]]") as asked:
        asked.value = query(sim, query=[[1, 0, 2], [0, 1, 0]])
    with story.then("Qdrant's own error is returned"):
        assert asked.value == (400, "Wrong input: Conversion between sparse and regular vectors failed")


@pytest.mark.parametrize("point,missing", [({"id": 1}, "vector"), ({"vector": [1, 0, 0]}, "id")])
def test_a_point_without_vector_or_id_is_refused(story, point, missing):
    """A point that lacks a part is a format error, and nothing is written."""
    story.given("a collection of three points")
    sim = shop()
    with story.when(f"the point {point} is written") as write:
        write.value = sim.request("PUT", "/collections/shop/points?wait=true", {"points": [point]})
    with story.then(f"the answer is 400 and names the missing field `{missing}`"):
        status, body = write.value
        assert (status, body["status"]["error"]) == (400, f"Format error in JSON body: missing field `{missing}`")


def test_an_integer_index_sees_whole_numbers_only(story):
    """After an integer index is made, a range filter no longer finds prices such as 7.5, as on a real server."""
    story.given("prices 5, 7.5 and 9, and the points found from 6 on")
    sim = shop()
    ask = {"filter": {"must": [{"key": "price", "range": {"gte": 6}}]}}
    found = lambda: [p["id"] for p in sim.request("POST", "/collections/shop/points/scroll", ask)[1]["result"]["points"]]
    before = found()
    with story.when("the price gets an integer index"):
        sim.request("PUT", "/collections/shop/index?wait=true", {"field_name": "price", "field_schema": "integer"})
    with story.then("7.5 was found before and is not found any more"):
        assert before == [2, 3]
        assert found() == [3]


def test_payload_paths_into_arrays(story):
    """`items[]` names every element of an array: to show one key of each, or to empty the array."""
    story.given("a point whose payload has a list of items")
    sim = shop()
    show = lambda selector: sim.request("POST", "/collections/shop/points/scroll", {
        "limit": 1, "with_payload": selector})[1]["result"]["points"][0]["payload"]
    with story.when("the payload is read with items[].k, then without items[]"):
        keys, without = show(["items[].k"]), show({"exclude": ["items[]"]})
    with story.then("the first shows the key of each item"):
        assert keys == {"items": [{"k": "a"}, {"k": "b"}]}
    with story.then("the second shows the list empty, not missing"):
        assert without == {"price": 5, "items": []}


def test_chroma_refuses_an_empty_id(story):
    """An empty id is a mistake in the data; Chroma refuses it and so does the simulator."""
    story.given("a Chroma collection")
    sim = chroma.Simulator()
    cid = sim.request("POST", D + "/collections", {"name": "docs"})[1]["id"]
    with story.when("a record with the id '' is added") as add:
        add.value = sim.request("POST", f"{D}/collections/{cid}/add", {"ids": [""], "embeddings": [[1, 0]]})
    with story.then("the answer is 400 with Chroma's words"):
        status, body = add.value
        assert (status, body["message"]) == (400, "Empty ID, ID must have at least one character")
