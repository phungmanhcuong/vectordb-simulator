"""The guides run as copied, and their links resolve.

Written as stories (mockkit): Given / When / Then."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from mockkit.story import feature

pytestmark = feature("Documentation")

ROOT = Path(__file__).resolve().parent.parent
GUIDES = ["docs/quickstart.md", "docs/recipes.md"]
PAGES = [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_resolve(story, page):
    """Every link between pages leads somewhere."""
    story.given(f"the page {page.name}")
    with story.when("its relative links are collected") as links:
        links.value = [t for t in re.findall(r"\]\(([^)\s#]+)", page.read_text())
                       if not t.startswith(("http://", "https://", "mailto:"))]
    with story.then("each one names a file that exists"):
        broken = [t for t in links.value if not (page.parent / t).exists()]
        assert broken == [], f"{page.name}: broken links {broken}"


def run_blocks(page, tmp_path):
    """Blocks of one page share a namespace, in order; a block that defines test_ functions is run by pytest."""
    shared: dict = {}
    for i, code in enumerate(re.findall(r"^```python\n(.*?)\n```", (ROOT / page).read_text(), re.S | re.M)):
        if re.search(r"^def test_", code, re.M):
            path = tmp_path / f"test_block_{i}.py"
            path.write_text(code + "\n")
            from conftest import PLUGIN_INSTALLED
            plugin = [] if PLUGIN_INSTALLED else ["-p", "vectordb_simulator.pytest_plugin"]
            run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *plugin, str(path)],
                                 capture_output=True, text=True, cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)})
            assert run.returncode == 0, f"{page} block {i}:\n{run.stdout[-1500:]}"
            continue
        exec(compile(code, f"{page}#block{i}", "exec"), shared)


@pytest.mark.parametrize("page", GUIDES)
def test_every_python_block_runs(story, page, tmp_path):
    """Every Python example in a guide works as copied."""
    story.given(f"the Python blocks of {page}")
    with story.when("they are run in order (test blocks with pytest)") as ran:
        run_blocks(page, tmp_path)
    with story.then("none of them fails"):
        assert not ran.raised(Exception)
