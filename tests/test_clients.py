"""The real client libraries against the served simulators: a qdrant-client and a chromadb.HttpClient workflow give
the very results they gave against the real servers (recorded in tests/fixtures/clients, qdrant-client 1.20.0 and
chromadb-client 1.5.9 against Qdrant 1.18.3/1.19.2/1.20.3 and Chroma 1.3.7/1.4.1/1.5.9). Skipped without the clients:
pip install qdrant-client chromadb-client.

Written as stories (mockkit): Given / When / Then."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from mockkit.story import feature

from vectordb_simulator import chroma, qdrant

pytestmark = feature("The official Python clients")

HERE = Path(__file__).resolve().parent


def recorded(name):
    return json.loads((HERE / "fixtures" / "clients" / name).read_text())


def run(script, *args):
    return subprocess.run([sys.executable, str(HERE / "clients" / script), *args], capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("version", qdrant.VERSIONS)
def test_qdrant_client_workflow(story, version):
    """Code written with qdrant-client gets the results it gets from a real Qdrant."""
    pytest.importorskip("qdrant_client")
    story.given(f"a served Qdrant {version} simulator")
    with qdrant.Simulator(version=version).start() as server:
        with story.when("a qdrant-client program runs against it") as ran:
            ran.value = run("client_qdrant.py", server.url)
    with story.then(f"it prints what it printed against a real Qdrant {version}"):
        assert ran.value.returncode == 0, ran.value.stderr[-2000:]
        assert json.loads(ran.value.stdout) == recorded(f"qdrant@{version}.json")


@pytest.mark.parametrize("version", chroma.VERSIONS)
def test_chroma_client_workflow(story, version):
    """Code written with chromadb's HttpClient gets the results it gets from a real Chroma."""
    pytest.importorskip("chromadb")
    story.given(f"a served Chroma {version} simulator")
    with chroma.Simulator(version=version).start() as server:
        with story.when("a chromadb program runs against it") as ran:
            ran.value = run("client_chroma.py", server.host, str(server.port))
    with story.then(f"it prints what it printed against a real Chroma {version}"):
        assert ran.value.returncode == 0, ran.value.stderr[-2000:]
        assert json.loads(ran.value.stdout) == recorded(f"chroma@{version}.json")
