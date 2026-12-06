"""The real client libraries against the served simulators: a qdrant-client and a chromadb.HttpClient workflow give
the very results they gave against the real servers (recorded in tests/fixtures/clients, qdrant-client 1.20.0 and
chromadb-client 1.5.9 against Qdrant 1.18.3/1.19.2/1.20.3 and Chroma 1.3.7/1.4.1/1.5.9). Skipped without the clients:
pip install qdrant-client chromadb-client."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from vectordb_simulator import chroma, qdrant

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize("version", ["1.18", "1.19", "1.20"])
def test_qdrant_client_workflow(version):
    pytest.importorskip("qdrant_client")
    with qdrant.Simulator(version=version).start() as server:
        out = subprocess.run([sys.executable, str(HERE / "clients" / "client_qdrant.py"), server.url],
                             capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout) == json.loads((HERE / "fixtures" / "clients" / f"qdrant@{version}.json").read_text())


@pytest.mark.parametrize("version", ["1.3", "1.4", "1.5"])
def test_chroma_client_workflow(version):
    pytest.importorskip("chromadb")
    with chroma.Simulator(version=version).start() as server:
        out = subprocess.run([sys.executable, str(HERE / "clients" / "client_chroma.py"), server.host, str(server.port)],
                             capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout) == json.loads((HERE / "fixtures" / "clients" / f"chroma@{version}.json").read_text())
