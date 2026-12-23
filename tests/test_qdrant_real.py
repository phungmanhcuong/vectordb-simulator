"""Every Qdrant scenario is replayed in the simulator of each version and compared with what a real Qdrant of that
version answered (1.18.3, 1.19.2 and 1.20.3).

Written as stories (mockkit): Given / When / Then."""
import copy

import pytest
import veclab
from conftest import QDRANT_VERSIONS, load, replay_qdrant, scenario_files
from mockkit.story import feature

pytestmark = feature("Agreement with real Qdrant")

# share of scenarios that must agree, per recording file and version (measured; raise when a fix raises it).
# What still differs, and what each file scored on code that had not seen it, is in docs/limits.md.
SHARES = {
    "after_h1.json": (0.83, 0.91, 0.91),
    "base.json": (1.0, 1.0, 1.0),
    "everyday_0_3.json": (1.0, 0.94, 0.94),
    "gemini_r1a.json": (1.0, 1.0, 1.0),
    "gemini_r1b.json": (1.0, 1.0, 1.0),
    "gemini_r2a.json": (1.0, 1.0, 1.0),
    "gemini_r2b.json": (1.0, 1.0, 1.0),
    "gemini_r3a.json": (0.97, 0.97, 0.97),
    "gemini_r3b.json": (1.0, 1.0, 1.0),
    "probe_r2.json": (0.75, 0.75, 0.75),
    "probe_r3.json": (1.0, 1.0, 1.0),
    "rules_0_3.json": (0.95, 0.95, 0.95),
}


@pytest.mark.parametrize("version,name", [(v, n) for v in QDRANT_VERSIONS for n in scenario_files("qdrant")])
def test_scenarios_agree_with_real_qdrant(story, version, name):
    """The simulator answers the recorded scenarios as a real Qdrant did."""
    story.given(f"the scenarios of {name}, as a real Qdrant {version} answered them")
    real = load("qdrant", f"real@{version}", name)
    scenarios = {s["name"]: s for s in load("qdrant", "scenarios", name)}
    share = SHARES[name][QDRANT_VERSIONS.index(version)]
    with story.when(f"each scenario is replayed on a fresh Qdrant {version} simulator") as rows:
        rows.value = [veclab.compare(r, replay_qdrant(scenarios[r["name"]], version)) for r in real]
    with story.then(f"at least {share:.0%} of the scenarios agree, in every status and value"):
        failing = [(r["name"], next((n for n, s in enumerate(r["steps"]) if not s["values"]), None))
                   for r in rows.value if not r["agrees"]]
        assert 1 - len(failing) / len(rows.value) >= share, \
            f"{version}: {len(failing)} of {len(rows.value)} differ from real Qdrant (scenario, step): {failing}"


def changed_hits(real, sim):
    """Copies of the simulator's recording, each with the id, score or payload of one first hit changed."""
    for i, step in enumerate(real["steps"]):
        res = step["response"].get("result") if isinstance(step["response"], dict) else None
        hits = res.get("points") if isinstance(res, dict) else res
        if not isinstance(hits, list) or not hits or not isinstance(hits[0], dict):
            continue
        for key, value in (("id", 987654), ("score", 12345.0), ("payload", {"changed": True})):
            if key in hits[0]:
                bad = copy.deepcopy(sim)
                target = bad["steps"][i]["response"]["result"]
                (target["points"] if isinstance(target, dict) else target)[0][key] = value
                yield bad


def test_the_comparison_can_fail(story):
    """The comparison is no rubber stamp: one changed id, score or payload is reported."""
    story.given("the base scenarios and the simulator's answers to them")
    scenarios = {s["name"]: s for s in load("qdrant", "scenarios", "base.json")}
    pairs = [(r, replay_qdrant(scenarios[r["name"]], "1.20")) for r in load("qdrant", "real@1.20", "base.json")]
    with story.when("the first hit of one answer is changed, for each answer with hits and each of its fields"):
        noticed = [not veclab.compare(real, bad)["agrees"] for real, sim in pairs for bad in changed_hits(real, sim)]
    with story.then("every one of at least 20 changes is noticed"):
        assert len(noticed) >= 20 and all(noticed), (sum(noticed), len(noticed))


def hits(*pairs):
    return [{"id": i, "score": s} for i, s in pairs]


def test_ties_in_any_order_but_not_other_points(story):
    """Equal scores may come in any order, because a real Qdrant changes it too; another point is still a difference."""
    story.given("a result whose first two points have the same score")
    a = hits((1, 1.0), (2, 1.0), (3, 0.5))
    with story.when("it is compared with the two swapped, and with a fourth point in place of one"):
        swapped = veclab.same_hits(a, hits((2, 1.0), (1, 1.0), (3, 0.5)), limit=10, offset=0)
        other = veclab.same_hits(a, hits((2, 1.0), (4, 1.0), (3, 0.5)), limit=10, offset=0)
        cut = hits((2, 1.0), (4, 1.0))
        cut_known = veclab.same_hits(a[:2], cut, limit=2, offset=0, ties={"1": [1, 2, 4]})
        cut_unknown = veclab.same_hits(a[:2], cut, limit=2, offset=0, ties={"1": [1, 2]})
    with story.then("the swap is equal, the other point is not"):
        assert swapped and not other
    with story.then("where the limit cuts the tie, any point of that score is equal, but only such a point"):
        assert cut_known and not cut_unknown
