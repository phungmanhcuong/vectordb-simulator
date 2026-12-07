"""The guides run as copied, and their links resolve."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GUIDES = ["docs/quickstart.md", "docs/recipes.md"]
PAGES = [ROOT / "README.md", ROOT / "CHANGELOG.md", *sorted((ROOT / "docs").glob("*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_links_resolve(page):
    for target in re.findall(r"\]\(([^)\s#]+)", page.read_text()):
        if not target.startswith(("http://", "https://", "mailto:")):
            assert (page.parent / target).exists(), f"{page.name}: broken link {target}"


@pytest.mark.parametrize("page", GUIDES)
def test_every_python_block_runs(page, tmp_path):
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
