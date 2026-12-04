"""The paper's generated tables and number macros must be what the stored
reports give. Rebuilds them into a temporary folder and compares."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_paper_tables_and_macros_match_the_stored_reports(tmp_path):
    out = tmp_path / "paper"
    env = dict(os.environ, PYTHONPATH=ROOT)
    subprocess.run([sys.executable, "scripts/make_tables_v5.py", str(out)], cwd=ROOT, env=env, check=True,
                   capture_output=True)
    made = sorted(os.listdir(out / "tables"))
    assert made == sorted(os.listdir(os.path.join(ROOT, "paper", "tables")))
    for rel in ["numbers.tex"] + [os.path.join("tables", f) for f in made]:
        with open(out / rel, encoding="utf-8") as a, open(os.path.join(ROOT, "paper", rel), encoding="utf-8") as b:
            assert a.read() == b.read(), rel


def test_every_macro_the_paper_uses_is_defined():
    import re
    paper = os.path.join(ROOT, "paper")
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", open(os.path.join(paper, "numbers.tex")).read()))
    assert len(defined) > 1000
    used = set()
    for sub in ("sec", "tables"):
        for f in os.listdir(os.path.join(paper, sub)):
            used |= set(re.findall(r"\\([A-Za-z]+)\{\}", open(os.path.join(paper, sub, f), encoding="utf-8").read()))
    # macros written as \name{} in the text are the generated numbers
    missing = {u for u in used if u not in defined and u not in {"ldots", "item", "midrule", "bottomrule", "toprule"}}
    assert not missing, sorted(missing)
