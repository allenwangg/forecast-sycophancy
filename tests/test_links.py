"""Every relative link in the Markdown files points at a file, and every link
to a section points at a heading that exists."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = [p for p in ROOT.rglob("*.md") if not {".venv", "node_modules", ".pytest_cache"} & set(p.relative_to(ROOT).parts)]


def anchors(path):
    out = set()
    for line in path.read_text().splitlines():
        if m := re.match(r"#+ (.*)", line):
            text = re.sub(r"[^\w\- ]", "", m.group(1).strip().lower())
            out.add(text.replace(" ", "-"))
    return out


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(path):
    for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
        if re.match(r"[a-z]+:", target):
            continue
        name, _, section = target.partition("#")
        dest = (path.parent / name).resolve() if name else path
        assert dest.exists(), target
        if section and dest.suffix == ".md":
            assert section in anchors(dest), target
