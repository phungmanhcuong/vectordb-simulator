"""Every Qdrant scenario is replayed in the simulator of each version and compared with what a real Qdrant of that
version answered (1.18.3, 1.19.2 and 1.20.3)."""
import copy

import pytest
import veclab
from conftest import QDRANT_VERSIONS, load, replay_qdrant, scenario_files

# share of scenarios that must agree, per version and file (measured; raise when a fix raises it). Held-out files
# were scored once with the engine frozen: their misses are listed in docs/limits.md.
FLOORS = {
    ("1.18", "base.json"): 1.0,
    ("1.19", "base.json"): 1.0,
    ("1.20", "base.json"): 1.0,
    ("1.18", "gemini_r1a.json"): 1.0,
    ("1.19", "gemini_r1a.json"): 1.0,
    ("1.20", "gemini_r1a.json"): 1.0,
    ("1.18", "gemini_r1b.json"): 1.0,
    ("1.19", "gemini_r1b.json"): 1.0,
    ("1.20", "gemini_r1b.json"): 1.0,
    ("1.18", "probe_r2.json"): 0.75,
    ("1.19", "probe_r2.json"): 0.75,
    ("1.20", "probe_r2.json"): 0.75,
    ("1.18", "gemini_r2a.json"): 0.97,
    ("1.19", "gemini_r2a.json"): 0.97,
    ("1.20", "gemini_r2a.json"): 0.97,
    ("1.18", "gemini_r2b.json"): 1.0,
    ("1.19", "gemini_r2b.json"): 1.0,
    ("1.20", "gemini_r2b.json"): 1.0,
    ("1.18", "probe_r3.json"): 1.0,
    ("1.19", "probe_r3.json"): 1.0,
    ("1.20", "probe_r3.json"): 1.0,
    ("1.18", "gemini_r3a.json"): 0.97,
    ("1.19", "gemini_r3a.json"): 0.97,
    ("1.20", "gemini_r3a.json"): 0.97,
    ("1.18", "gemini_r3b.json"): 1.0,
    ("1.19", "gemini_r3b.json"): 1.0,
    ("1.20", "gemini_r3b.json"): 1.0,
    ("1.18", "after_h1.json"): 0.83,
    ("1.19", "after_h1.json"): 0.91,
    ("1.20", "after_h1.json"): 0.91,
}


@pytest.mark.parametrize("version,name", [(v, n) for v in QDRANT_VERSIONS for n in scenario_files("qdrant")])
def test_scenarios_agree_with_real_qdrant(version, name):
    real = load("qdrant", f"real@{version}", name)
    scenarios = {s["name"]: s for s in load("qdrant", "scenarios", name)}
    rows = [veclab.compare(r, replay_qdrant(scenarios[r["name"]], version)) for r in real]
    failing = [r for r in rows if not r["agrees"]]
    share = 1 - len(failing) / len(rows)
    first = ""
    if failing:
        bad = failing[0]
        i = next((n for n, s in enumerate(bad["steps"]) if not s["values"]), None)
        first = f"; first: {bad['name']} step {i}"
    assert share >= FLOORS.get((version, name), 0.0), \
        f"{version}: {len(failing)} of {len(rows)} scenarios differ from real Qdrant{first}"


def test_the_comparison_can_fail():
    """A simulator answer with one changed id, score or payload in a list of hits is reported as a difference."""
    real = load("qdrant", "real@1.20", "base.json")
    scenarios = {s["name"]: s for s in load("qdrant", "scenarios", "base.json")}
    caught = total = 0
    for r in real:
        sim = replay_qdrant(scenarios[r["name"]], "1.20")
        for i, step in enumerate(r["steps"]):
            res = step["response"].get("result") if isinstance(step["response"], dict) else None
            hits = res.get("points") if isinstance(res, dict) else res
            if not isinstance(hits, list) or not hits or not isinstance(hits[0], dict):
                continue
            for change in ("id", "score", "payload"):
                if change not in hits[0]:
                    continue
                bad = copy.deepcopy(sim)
                target = bad["steps"][i]["response"]["result"]
                target = target["points"] if isinstance(target, dict) else target
                target[0][change] = {"id": 987654, "score": 12345.0, "payload": {"changed": True}}[change]
                total += 1
                caught += not veclab.compare(r, bad)["agrees"]
    assert total >= 20 and caught == total, (caught, total)


def test_ties_in_any_order_but_not_other_points():
    a = [{"id": 1, "score": 1.0}, {"id": 2, "score": 1.0}, {"id": 3, "score": 0.5}]
    b = [{"id": 2, "score": 1.0}, {"id": 1, "score": 1.0}, {"id": 3, "score": 0.5}]
    c = [{"id": 2, "score": 1.0}, {"id": 4, "score": 1.0}, {"id": 3, "score": 0.5}]
    assert veclab.same_hits(a, b, limit=10, offset=0)
    assert not veclab.same_hits(a, c, limit=10, offset=0)
    assert veclab.same_hits(a[:2], c[:2], limit=2, offset=0, ties={"1": [1, 2, 4]})   # cut by the limit: any member
    assert not veclab.same_hits(a[:2], c[:2], limit=2, offset=0, ties={"1": [1, 2]})  # but only a point of that score
