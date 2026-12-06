"""Direct checks of the Qdrant front's helpers and in-process use."""
import json

import pytest

from vectordb_simulator.qdrant import Simulator, column, id_order, parse_id, short32


def test_short32_prints_floats_as_rust_prints_f32():
    assert short32(0.7071067811865476) == 0.70710677
    assert short32(0.1) == 0.1 and short32(1.0) == 1.0 and short32(0.0) == 0.0


def test_column_is_where_serde_stops():
    raw = json.dumps({"vectors": {"size": 4}})
    assert column(raw, ["vectors"]) == " at line 1 column 24"


def test_ids():
    assert parse_id("6B9A6B5C1F2E4D3C8B7A1234567890AB") == "6b9a6b5c-1f2e-4d3c-8b7a-1234567890ab"
    assert parse_id(2 ** 64 - 1) == 2 ** 64 - 1
    for bad in (-1, 2 ** 64, 1.5, True, "abc"):
        with pytest.raises(Exception):
            parse_id(bad)
    assert sorted([5, "00000000-0000-0000-0000-000000000001", 2], key=id_order) == \
        [2, 5, "00000000-0000-0000-0000-000000000001"]


def test_unknown_version_is_refused():
    with pytest.raises(ValueError):
        Simulator(version="1.9")


def test_in_process_round_trip():
    sim = Simulator()
    assert sim.request("PUT", "/collections/docs", {"vectors": {"size": 2, "distance": "Dot"}})[0] == 200
    sim.request("PUT", "/collections/docs/points?wait=true", {"points": [{"id": 1, "vector": [1, 2]}]})
    status, body = sim.request("POST", "/collections/docs/points/search", {"vector": [1, 1], "limit": 1})
    assert status == 200 and body["result"] == [{"id": 1, "version": 1, "score": 3.0}]
    status, body = sim.request("POST", "/collections/docs/points/search", '{"vector": [1, 1], "limit": ')
    assert status == 400 and body["status"]["error"].startswith("Format error in JSON body:")
