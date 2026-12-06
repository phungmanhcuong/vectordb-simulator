"""Every Chroma scenario is replayed in the simulator of each version and compared with what a real Chroma of that
version answered (1.3.7, 1.4.1 and 1.5.9)."""
import pytest
import veclab
from conftest import CHROMA_VERSIONS, load, replay_chroma, scenario_files

FLOORS = {
    ("1.3", "base.json"): 1.0,
    ("1.4", "base.json"): 1.0,
    ("1.5", "base.json"): 1.0,
    ("1.3", "probe_c1.json"): 1.0,
    ("1.4", "probe_c1.json"): 1.0,
    ("1.5", "probe_c1.json"): 1.0,
    ("1.3", "gemini_r1a.json"): 1.0,
    ("1.3", "gemini_r1b.json"): 0.95,
    ("1.4", "gemini_r1a.json"): 1.0,
    ("1.4", "gemini_r1b.json"): 0.95,
    ("1.5", "gemini_r1a.json"): 1.0,
    ("1.5", "gemini_r1b.json"): 0.95,
    ("1.3", "probe_c2.json"): 1.0,
    ("1.4", "probe_c2.json"): 1.0,
    ("1.5", "probe_c2.json"): 1.0,
    ("1.3", "gemini_r2b.json"): 0.97,
    ("1.4", "gemini_r2b.json"): 0.97,
    ("1.5", "gemini_r2b.json"): 0.97,
    ("1.3", "gemini_r2a.json"): 0.97,
    ("1.4", "gemini_r2a.json"): 0.97,
    ("1.5", "gemini_r2a.json"): 0.97,
    ("1.3", "gemini_r3b.json"): 1.0,
    ("1.4", "gemini_r3b.json"): 1.0,
    ("1.5", "gemini_r3b.json"): 1.0,
    ("1.3", "gemini_r3a.json"): 0.97,
    ("1.4", "gemini_r3a.json"): 0.97,
    ("1.5", "gemini_r3a.json"): 0.97,
    ("1.3", "holdout_h1.json"): 0.97,
    ("1.4", "holdout_h1.json"): 0.97,
    ("1.5", "holdout_h1.json"): 0.97,
}


@pytest.mark.parametrize("version,name", [(v, n) for v in CHROMA_VERSIONS for n in scenario_files("chroma")])
def test_scenarios_agree_with_real_chroma(version, name):
    real = load("chroma", f"real@{version}", name)
    scenarios = {s["name"]: s for s in load("chroma", "scenarios", name)}
    rows = [veclab.compare(r, replay_chroma(scenarios[r["name"]], version)) for r in real]
    failing = [r for r in rows if not r["agrees"]]
    first = ""
    if failing:
        i = next((n for n, s in enumerate(failing[0]["steps"]) if not s["values"]), None)
        first = f"; first: {failing[0]['name']} step {i}"
    assert 1 - len(failing) / len(rows) >= FLOORS.get((version, name), 0.0), \
        f"{version}: {len(failing)} of {len(rows)} scenarios differ from real Chroma{first}"
