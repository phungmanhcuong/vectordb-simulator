"""The package must be imported after pytest-cov starts, or every module-level line counts as uncovered.

The pytest11 entry point imports the package before pytest-cov starts, so pyproject.toml switches it off for this
repo's own runs. Without that, a change to an import line gets 0 % changed-line coverage in the Sonar job.

Written as a story (mockkit): Given / When / Then."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from mockkit.story import feature

pytestmark = feature("Working on this repository")

ROOT = Path(__file__).resolve().parent.parent


def test_module_level_lines_are_measured(story, tmp_path):
    """Coverage of a change is measured from the first line of a module on."""
    pytest.importorskip("pytest_cov", reason="needs pytest-cov: the Sonar job installs it, the plain tests job does not")
    story.given("this repository's own pytest settings")
    report = tmp_path / "coverage.xml"
    env = {**os.environ, "COVERAGE_FILE": str(tmp_path / ".coverage")}

    with story.when("one test runs with coverage switched on") as run:
        run.value = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--cov=vectordb_simulator",
                                    f"--cov-report=xml:{report}", "tests/test_qdrant_api.py::test_in_process_round_trip"],
                                   cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)

    with story.then("the first line of core.py counts as run"):
        assert run.value.returncode == 0, run.value.stdout[-1500:]
        core = next(c for c in ET.parse(report).iter("class") if c.get("filename").endswith("core.py"))
        first = min(core.iter("line"), key=lambda line: int(line.get("number")))
        assert int(first.get("hits")) > 0, f"core.py line {first.get('number')} ran before coverage started"
