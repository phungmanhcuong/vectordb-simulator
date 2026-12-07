"""pytest fixtures, registered through the `pytest11` entry point when vectordb-simulator is installed.

    def test_search(qdrant_server):
        from qdrant_client import QdrantClient
        client = QdrantClient(url=qdrant_server.url)

qdrant_server / chroma_server: a simulator (newest version) served over HTTP on a free port, stopped after the test;
`.url`, `.host`, `.port`, and `.sim` (the simulator, for `sim.request(...)`). qdrant_sim / chroma_sim: the simulator
alone, in process, without HTTP.
"""
import pytest


@pytest.fixture()
def qdrant_sim():
    from .qdrant import Simulator
    return Simulator()


@pytest.fixture()
def chroma_sim():
    from .chroma import Simulator
    return Simulator()


@pytest.fixture()
def qdrant_server(qdrant_sim):
    server = qdrant_sim.start()
    yield server
    server.stop()


@pytest.fixture()
def chroma_server(chroma_sim):
    server = chroma_sim.start()
    yield server
    server.stop()
