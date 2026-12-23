"""Using the Qdrant simulator from code: a round trip without a server, ids, positions in error messages, copies.

Written as stories (mockkit): Given / When / Then."""
import json

import pytest
from mockkit.story import feature

from vectordb_simulator.qdrant import Simulator, column, id_order, parse_id, short32

pytestmark = feature("Using the Qdrant simulator")


def docs(*points, **vectors):
    """A simulator with one collection, "docs", holding these points."""
    sim = Simulator()
    assert sim.request("PUT", "/collections/docs", {"vectors": {"size": 2, "distance": "Dot", **vectors}})[0] == 200
    if points:
        assert sim.request("PUT", "/collections/docs/points?wait=true", {"points": list(points)})[0] == 200
    return sim


def test_in_process_round_trip(story):
    """Collections, points and searches work through one method call, without a server or a port."""
    story.given("a collection with the point [1, 2]")
    sim = docs({"id": 1, "vector": [1, 2]})
    with story.when("[1, 1] is searched") as search:
        search.value = sim.request("POST", "/collections/docs/points/search", {"vector": [1, 1], "limit": 1})
    with story.then("the answer is Qdrant's: status 200, the point, its version and its score"):
        status, body = search.value
        assert status == 200 and body["result"] == [{"id": 1, "version": 1, "score": 3.0}]


def test_a_body_that_is_no_json_is_refused(story):
    """A broken body gives Qdrant's format error, not a Python exception."""
    story.given("a collection with one point")
    sim = docs({"id": 1, "vector": [1, 2]})
    with story.when("a search body is cut short") as search:
        search.value = sim.request("POST", "/collections/docs/points/search", '{"vector": [1, 1], "limit": ')
    with story.then("the answer is 400 with a format error"):
        status, body = search.value
        assert status == 400 and body["status"]["error"].startswith("Format error in JSON body:")


def test_answers_do_not_change_after_later_writes(story):
    """An answer is a copy: a later write does not change what an earlier request returned."""
    story.given("the answer of a scroll over one point with payload {a: [1]}")
    sim = docs({"id": 1, "vector": [1, 0], "payload": {"a": [1]}})
    _, first = sim.request("POST", "/collections/docs/points/scroll", {"limit": 1})
    with story.when("the point's payload is changed afterwards"):
        sim.request("POST", "/collections/docs/points/payload?wait=true", {"points": [1], "payload": {"b": 2}})
        sim.request("POST", "/collections/docs/points/payload/delete?wait=true", {"points": [1], "keys": ["a"]})
    with story.then("the earlier answer still shows the old payload"):
        assert first["result"]["points"][0]["payload"] == {"a": [1]}


@pytest.mark.parametrize("value,shown", [(0.7071067811865476, 0.70710677), (0.1, 0.1), (1.0, 1.0), (0.0, 0.0)])
def test_scores_are_printed_as_float32(story, value, shown):
    """Numbers in answers have the digits Qdrant prints, so recorded values can be compared as they are."""
    story.given(f"the number {value}")
    with story.when("it is written into an answer") as out:
        out.value = short32(value)
    with story.then(f"it reads {shown}"):
        assert out.value == shown


def test_column_is_where_the_real_parser_stops(story):
    """A format error names the position in the text that was sent."""
    story.given('the body {"vectors": {"size": 4}}')
    raw = json.dumps({"vectors": {"size": 4}})
    with story.when("the end of `vectors` is reported") as where:
        where.value = column(raw, ["vectors"])
    with story.then("it is column 24"):
        assert where.value == " at line 1 column 24"


def test_ids(story):
    """Ids are whole numbers up to 64 bits or UUIDs in any spelling; numbers sort before UUIDs."""
    story.given("a UUID without dashes in capitals, and the largest 64-bit number")
    with story.when("they are read, and a mixed list is sorted"):
        uuid, largest = parse_id("6B9A6B5C1F2E4D3C8B7A1234567890AB"), parse_id(2 ** 64 - 1)
        ordered = sorted([5, "00000000-0000-0000-0000-000000000001", 2], key=id_order)
    with story.then("the UUID is in its usual form and the number is unchanged"):
        assert uuid == "6b9a6b5c-1f2e-4d3c-8b7a-1234567890ab" and largest == 2 ** 64 - 1
    with story.then("numbers come first"):
        assert ordered == [2, 5, "00000000-0000-0000-0000-000000000001"]


@pytest.mark.parametrize("bad", [-1, 2 ** 64, 1.5, True, "abc"])
def test_what_is_no_id_is_refused(story, bad):
    """An id Qdrant would not take is refused here too."""
    story.given(f"the value {bad!r}")
    with story.when("it is read as a point id") as read:
        parse_id(bad)
    with story.then("it is refused"):
        assert read.raised(Exception)


def test_unknown_version_is_refused(story):
    """Asking for a release that was never recorded is an error, not a guess."""
    story.given("the versions that were recorded: 1.18, 1.19 and 1.20")
    with story.when("a simulator of 1.9 is made") as make:
        Simulator(version="1.9")
    with story.then("it is refused"):
        assert make.raised(ValueError)
