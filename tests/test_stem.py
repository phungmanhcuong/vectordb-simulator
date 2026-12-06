"""The Porter2 stemmer against outputs of the reference algorithm (snowballstem.org)."""
import pytest

from vectordb_simulator.stem import stem

CASES = {"jumps": "jump", "jumped": "jump", "jumping": "jump", "caresses": "caress", "ponies": "poni", "ties": "tie",
         "cats": "cat", "generously": "generous", "running": "run", "hopping": "hop", "agreed": "agre",
         "happily": "happili", "relational": "relat", "conditional": "condit", "national": "nation", "foxes": "fox",
         "consigned": "consign", "consigning": "consign", "consignment": "consign", "knightly": "knight",
         "skies": "sky", "dying": "die"}


@pytest.mark.parametrize("word,expected", sorted(CASES.items()))
def test_porter2(word, expected):
    assert stem(word) == expected
