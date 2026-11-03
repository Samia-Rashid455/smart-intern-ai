import ast
from pathlib import Path

from normalisation import ALIASES

SRC = Path(__file__).resolve().parent.parent / "src" / "normalisation.py"


def _alias_keys_in_source():
    tree = ast.parse(SRC.read_text(encoding="utf8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "ALIASES" for t in node.targets
        ):
            return [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    raise AssertionError("ALIASES not found")


def test_no_duplicate_alias_keys():
    keys = _alias_keys_in_source()
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    assert not dupes, f"duplicate keys: {dupes}"


def test_short_skills_not_aliased_away():
    for s in ["c", "r", "go"]:
        assert s not in ALIASES, f"{s!r} must stay as it is"


def test_java_and_javascript_not_merged():
    assert ALIASES.get("java") != "javascript"
    assert ALIASES.get("javascript") != "java"


def test_alias_keys_are_lowercase_and_trimmed():
    bad = [k for k in ALIASES if k != k.strip().lower()]
    assert not bad, f"keys not lowercase/trimmed: {bad}"
