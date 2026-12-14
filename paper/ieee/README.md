# IEEE submission package

`main.tex` is IEEEtran two-column (`\documentclass[conference]{IEEEtran}`).

**It has not been compiled.** This machine has no LaTeX toolchain --
`pdflatex`, `xelatex`, `latexmk` and `pandoc` are all absent, and
`IEEEtran.cls` is not installed. Two ways forward:

1. **Overleaf** (recommended, and the normal IEEE workflow): upload `main.tex`,
   IEEEtran is preinstalled, compiles unmodified.
2. **Local**: `sudo apt install texlive-latex-recommended texlive-publishers
   texlive-fonts-recommended` (~1 GB), then `pdflatex main.tex` twice.
   I did not install this without asking -- it is a large system-wide change.

## Before submitting

- Fill the author block (currently placeholder).
- For a journal rather than a conference, change `[conference]` to `[journal]`.
- Figures are not yet included. 55 exist in `runs/R5_full15k/figs`; the ones
  worth pulling in are the retention-by-band curve and the needle-fraction
  comparison.
- The `\thebibliography` block has 4 entries and needs widening for whichever
  venue is chosen.

## Source of record

Prose version with fuller argument: `../paper.md`.
Underlying measurements: `~/hudson/record/18_ablations.md` (3,391 lines),
`20_findings.md`, `21_r5_results.md`.
