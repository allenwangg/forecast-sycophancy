"""The 6-page version must not drift from the full paper."""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent / "paper"
SHORT = (PAPER / "short.tex").read_text()
FULL = "\n".join(p.read_text() for p in sorted((PAPER / "sec").glob("*.tex")))


def test_its_macros_are_the_generated_ones():
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (PAPER / "numbers.tex").read_text()))
    assert set(re.findall(r"\\([A-Za-z]+)\{\}", SHORT)) <= defined


def test_every_typed_number_is_also_in_the_full_paper():
    body = SHORT.split(r"\maketitle")[1].split(r"\begin{thebibliography}")[0]
    body = re.sub(r"\\includegraphics\[[^]]*\]", "", body)
    typed = set(re.findall(r"(?<![\w.])\d+\.\d+|\d+\\%", body))
    assert len(typed) > 15 and not {n for n in typed if n not in FULL}


def test_its_references_are_copied_from_the_full_paper():
    bib = (PAPER / "sec" / "bib.tex").read_text()
    items = re.split(r"(?=\\bibitem\{)", SHORT.split(r"\end{thebibliography}")[0])[1:]
    cited = {k for m in re.findall(r"\\cite\{([^}]+)\}", SHORT) for k in m.split(",")}
    assert cited == {re.match(r"\\bibitem\{([^}]+)\}", i).group(1) for i in items}
    assert all(i.strip() in bib for i in items)
