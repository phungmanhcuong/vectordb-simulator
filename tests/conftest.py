import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import veclab  # noqa: E402

from vectordb_simulator import chroma, qdrant  # noqa: E402

FIX = HERE / "fixtures"
QDRANT_VERSIONS = qdrant.VERSIONS
CHROMA_VERSIONS = chroma.VERSIONS


def scenario_files(service: str) -> list:
    return sorted(p.name for p in (FIX / service / "scenarios").glob("*.json"))


def load(service: str, kind: str, name: str) -> list:
    return json.loads((FIX / service / kind / name).read_text())


def replay_qdrant(scenario: dict, version: str) -> dict:
    """Run one scenario in a fresh simulator of a version and return its masked recording."""
    return veclab.mask(veclab.run(scenario, qdrant.Simulator(version=version).request))


def replay_chroma(scenario: dict, version: str) -> dict:
    return veclab.mask(veclab.run(scenario, chroma.Simulator(version=version).request))
