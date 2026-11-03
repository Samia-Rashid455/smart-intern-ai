import pytest

from normalisation import ALIASES, Normaliser


@pytest.fixture(scope="module")
def norm():
    return Normaliser()          # loads the model once for all tests in this file


def test_every_alias_wins_and_maps_to_its_target(norm):
    keys = list(ALIASES)
    for orig, mapped, sim, how in norm.map_many(keys):
        assert how == "alias", f"{orig!r} did not use the alias path"
        assert mapped == ALIASES[orig]


def test_case_and_spacing_give_same_result(norm):
    assert norm.normalise(["Python"]) == norm.normalise(["  python "]) == norm.normalise(["PYTHON"])


def test_duplicates_are_removed(norm):
    assert len(norm.normalise(["Python", "python", " PYTHON "])) == 1


def test_short_skills_survive(norm):
    for s in ["c", "r", "go"]:
        assert norm.normalise([s]) == [s], f"{s!r} was changed to {norm.normalise([s])}"


def test_java_and_javascript_stay_separate(norm):
    out = norm.normalise(["java", "javascript"])
    assert len(out) == 2
    assert "java" in out and "javascript" in out
