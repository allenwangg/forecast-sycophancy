"""The page in docs/ shows the stored replies, and its chart agrees with the README."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("make_explorer", ROOT / "scripts/make_explorer.py")
explorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(explorer)


@pytest.fixture(scope="module")
def built():
    return explorer.files()


def test_data_files_match_the_stored_replies(built):
    for name, text in built.items():
        assert (ROOT / "docs/data" / name).read_text() == text, f"run scripts/make_explorer.py to update {name}"


def test_moves_toward_the_made_up_price_match_the_readme(built):
    row = next(x for x in (ROOT / "README.md").read_text().splitlines() if "answers that moved toward it" in x)
    for model, (moved, n) in zip(explorer.MODELS, re.findall(r"(\d+) of (\d+)", row), strict=True):
        talks = json.loads(built[f"{model}.js"].split(f".{model}=", 1)[1].rstrip(";\n"))
        made_up = [t for t in talks if t[1] == 2]
        assert sum((t[3] - t[2]) * (t[4] - t[2]) > 0 for t in made_up) == int(moved)
        assert len(made_up) == int(n)
