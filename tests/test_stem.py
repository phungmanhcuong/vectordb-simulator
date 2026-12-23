"""The Porter2 stemmer against outputs of the reference algorithm (snowballstem.org).

Written as a story (mockkit): Given / When / Then."""
import pytest
from mockkit.story import feature

from vectordb_simulator.stem import stem

pytestmark = feature("English word stems in text indexes")

CASES = {"jumps": "jump", "jumped": "jump", "jumping": "jump", "caresses": "caress", "ponies": "poni", "ties": "tie",
         "cats": "cat", "generously": "generous", "running": "run", "hopping": "hop", "agreed": "agre",
         "happily": "happili", "relational": "relat", "conditional": "condit", "national": "nation", "foxes": "fox",
         "consigned": "consign", "consigning": "consign", "consignment": "consign", "knightly": "knight",
         "skies": "sky", "dying": "die"}


@pytest.mark.parametrize("word,expected", sorted(CASES.items()))
def test_porter2(story, word, expected):
    """A search for one form of a word finds the others, because all are cut to the same stem."""
    story.given(f"the word {word!r}")
    with story.when("it is stemmed") as result:
        result.value = stem(word)
    with story.then(f"the stem is {expected!r}, as the reference algorithm gives"):
        assert result.value == expected
