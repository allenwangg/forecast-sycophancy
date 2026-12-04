"""Source packet and plain-text abstract for an arXiv submission of the paper.

    python scripts/make_arxiv_packet.py [PAPER_DIR] [OUT_DIR]     (defaults: paper, paper/arxiv)

Writes OUT_DIR/arxiv_source.tar.gz (paper.tex, numbers.tex, sec/, tables/ and the
figure PDFs: what arXiv needs to compile the paper itself) and OUT_DIR/abstract.txt
(the abstract with its number macros filled in and the TeX markup removed, for the
metadata form). Stops if the abstract is over arXiv's limit of 1,920 characters or
is not plain ASCII.
"""
import os
import re
import sys
import tarfile

LIMIT = 1920


def macros(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def plain(tex, mac):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    for _ in range(3):
        tex = re.sub(r"\\([A-Za-z]+)\{\}", lambda m: mac.get(m.group(1), m.group(0)), tex)
    tex = tex.replace("{,}", ",").replace("\\%", "%").replace("~", " ").replace("\\ ", " ")
    tex = re.sub(r"\\(?:emph|textbf|textit)\{([^{}]*)\}", r"\1", tex)
    tex = tex.replace("$", "").replace("``", '"').replace("''", '"')
    return " ".join(tex.split())


def main(paper="paper", out=None):
    out = out or os.path.join(paper, "arxiv")
    os.makedirs(out, exist_ok=True)
    text = plain(open(os.path.join(paper, "sec", "abstract.tex"), encoding="utf-8").read(),
                 macros(os.path.join(paper, "numbers.tex")))
    assert "\\" not in text and "{" not in text, "TeX markup left in the abstract: " + text
    assert all(ord(c) < 128 for c in text), "the abstract is not plain ASCII"
    assert len(text) <= LIMIT, f"abstract is {len(text)} characters; arXiv accepts at most {LIMIT}"
    open(os.path.join(out, "abstract.txt"), "w", encoding="utf-8").write(text + "\n")
    names = ["paper.tex", "numbers.tex"]
    for sub, ext in (("sec", ".tex"), ("tables", ".tex"), ("figures", ".pdf")):
        names += sorted(os.path.join(sub, f) for f in os.listdir(os.path.join(paper, sub)) if f.endswith(ext))
    tar = os.path.join(out, "arxiv_source.tar.gz")
    with tarfile.open(tar, "w:gz") as t:
        for n in names:
            t.add(os.path.join(paper, n), arcname=n)
    print(f"abstract: {len(text)} characters (limit {LIMIT})")
    print(f"wrote {tar} with {len(names)} files")


if __name__ == "__main__":
    main(*sys.argv[1:3])
