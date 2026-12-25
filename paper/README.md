# Paper

**Who Stands Behind the Number? How Claude Models Weigh a Price They Cannot Check**
(Allen Wang, December 2026)

- `who_stands_behind_the_number.pdf`: the compiled paper.
- `who_stands_behind_the_number_short.pdf`: the 6-page version, from `short.tex`. It uses the same tables, figures and
  number macros as the full paper.
- `paper.tex` and `sec/`: the text.
- `tables/` and `numbers.tex`: generated from the stored reports by
  `scripts/make_tables_v5.py`. Do not edit them by hand.
- `figures/`: PDF copies of the figures drawn by `scripts/make_figures_v5.py`.

Rebuild from the repository root:

    PYTHONPATH=. python scripts/make_tables_v5.py paper     # tables and number macros
    PYTHONPATH=. python scripts/make_figures_v5.py          # figures/fig5 to fig11
    cp figures/fig5_*.pdf figures/fig6_*.pdf figures/fig7_*.pdf figures/fig8_*.pdf \
       figures/fig9_*.pdf figures/fig10_*.pdf figures/fig11_*.pdf paper/figures/
    cd paper && pdflatex paper.tex && pdflatex paper.tex && pdflatex paper.tex
    pdflatex short.tex && pdflatex short.tex

The reports that the tables read are listed in the paper's Reproducibility
section, with the command that writes each one.

`python scripts/make_arxiv_packet.py` writes the source packet and the
plain-text abstract for an arXiv submission to `paper/arxiv/`.
