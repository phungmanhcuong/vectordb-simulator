"""Every Chroma scenario is replayed in the simulator of each version and compared with what a real Chroma of that
version answered (1.3.7, 1.4.1 and 1.5.9).

Written as a story (mockkit): Given / When / Then."""
import pytest
import veclab
from conftest import CHROMA_VERSIONS, load, replay_chroma, scenario_files
from mockkit.story import feature

pytestmark = feature("Agreement with real Chroma")

# share of scenarios that must agree, per recording file and version (measured; raise when a fix raises it).
# What still differs, and what each file scored on code that had not seen it, is in docs/limits.md.
SHARES = {
    "base.json": (1.0, 1.0, 1.0),
    "everyday_0_3.json": (1.0, 1.0, 1.0),
    "gemini_r1a.json": (1.0, 1.0, 1.0),
    "gemini_r1b.json": (0.95, 0.95, 0.95),
    "gemini_r2a.json": (0.97, 0.97, 0.97),
    "gemini_r2b.json": (0.97, 0.97, 0.97),
    "gemini_r3a.json": (1.0, 1.0, 1.0),
    "gemini_r3b.json": (1.0, 1.0, 1.0),
    "holdout_h1.json": (0.97, 0.97, 0.97),
    "probe_c1.json": (1.0, 1.0, 1.0),
    "probe_c2.json": (1.0, 1.0, 1.0),
}


@pytest.mark.parametrize("version,name", [(v, n) for v in CHROMA_VERSIONS for n in scenario_files("chroma")])
def test_scenarios_agree_with_real_chroma(story, version, name):
    """The simulator answers the recorded scenarios as a real Chroma did."""
    story.given(f"the scenarios of {name}, as a real Chroma {version} answered them")
    real = load("chroma", f"real@{version}", name)
    scenarios = {s["name"]: s for s in load("chroma", "scenarios", name)}
    share = SHARES[name][CHROMA_VERSIONS.index(version)]
    with story.when(f"each scenario is replayed on a fresh Chroma {version} simulator") as rows:
        rows.value = [veclab.compare(r, replay_chroma(scenarios[r["name"]], version)) for r in real]
    with story.then(f"at least {share:.0%} of the scenarios agree, in every status and value"):
        failing = [(r["name"], next((n for n, s in enumerate(r["steps"]) if not s["values"]), None))
                   for r in rows.value if not r["agrees"]]
        assert 1 - len(failing) / len(rows.value) >= share, \
            f"{version}: {len(failing)} of {len(rows.value)} differ from real Chroma (scenario, step): {failing}"
